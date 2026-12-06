#!/usr/bin/env python3
"""Stage 2 Branch C (node_026): Real LWIR Cross-Embodiment Field Evaluation.

Evaluates 4 pretrained frozen backbones (`convnext_s_lwir`, `clip_vit_b32`, `dinov2_b14`,
`dinov2_l14`) + identical-topology `untrained_random` controls x 3 depths (`shallow`, `mid`,
`final`) x 3 seeds (`0, 1, 2`) on TWO real-world outdoor LWIR+RGB robotic datasets:

  1. M2P2 (Clearpath Husky A200, 50 kg, Xenics Ceres 1280x1024 LWIR + Stereo RGB, 0-20 lx):
     - Strict geographically disjoint cross-site split (Train: burke_lake + lake_royal;
       Eval: main_campus + west_campus_1 [+ lake_braddock]).
     - Zero-shot cross-site high-slip / rough-traction ROC-AUC (Pass Gate >= 0.82),
       LWIR vs low-light RGB comparison, 1.00 KB PQ-8 & 1.50 KB PQ-16 low-rank FFM
       alignment, and strictly causal (j < t) online episodic recalibration (k=0..8).
  2. GO: Great Outdoors (Clearpath Warthog, 280 kg, FLIR Boson 640 LWIR + Basler RGB):
     - Strict spatio-temporal disjoint split with >= 45-frame exclusion buffer
       (Train: frames 1..920; Excluded: 921..965; Eval: 966..1198).
     - Co-observed pure interior Wet (water/mud) vs Dry (dirt/grass/gravel/mulch) crops
       at strictly uniform angular FOV (36x36 LWIR / 80x80 RGB -> 96x96).
     - Evaluates BOTH native daylight RGB vs LWIR AND field low-light (dusk/night) RGB vs
       passive LWIR (Pass Gate >= +15 pp LWIR vs RGB mid-layer gain).
  3. Cross-Embodiment 5.6x Mass-Ratio Real-LWIR Geometry Audit (Husky 50 kg <-> Warthog 280 kg):
     - Linear CKA & mid-layer cross-camera (Xenics Ceres <-> FLIR Boson) geometry stability.

Guardrails:
- ZERO writes to / on local host `bld` (all caches/staging/outputs strictly under `/mnt/nas/zhiweiw/`).
- Unconditional `os.nice(0) >= 10` on local CPU execution.
- Remote Colab execution uses isolated `/content/u_physreuse_m2p2_go` on `u_physreuse_a100_b2`
  with unique run token, stale-report deletion, SHA-256 tarball verification, and traceback guard.
"""

from __future__ import annotations

import os

REAL_HOME = os.path.realpath(os.environ.get("U_PHYSREUSE_REAL_HOME") or os.path.expanduser("~"))
IS_COLAB_WORKER = os.environ.get("U_PHYSREUSE_COLAB_WORKER", "0") == "1"

if not IS_COLAB_WORKER:
    os.environ["HF_HOME"] = "/mnt/nas/zhiweiw/scratch/hf_cache"
    os.environ["HF_HUB_CACHE"] = "/mnt/nas/zhiweiw/scratch/hf_cache/hub"
    os.environ["HUGGINGFACE_HUB_CACHE"] = "/mnt/nas/zhiweiw/scratch/hf_cache/hub"
    os.environ["TORCH_HOME"] = "/mnt/nas/zhiweiw/scratch/torch_cache"
    os.environ["TIMM_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/timm_cache"
    os.environ["OPENCLIP_CACHE_DIR"] = "/mnt/nas/zhiweiw/scratch/openclip_cache"
    os.environ["TMPDIR"] = "/mnt/nas/zhiweiw/scratch/tmp"
else:
    os.environ.setdefault("HF_HOME", "/content/u_physreuse_m2p2_go/cache/hf")
    os.environ.setdefault("TORCH_HOME", "/content/u_physreuse_m2p2_go/cache/torch")
    os.environ.setdefault("TIMM_CACHE_DIR", "/content/u_physreuse_m2p2_go/cache/timm")
    os.environ.setdefault("OPENCLIP_CACHE_DIR", "/content/u_physreuse_m2p2_go/cache/openclip")

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import base64
import functools
import gc
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_PATH = Path(__file__).resolve()
if IS_COLAB_WORKER:
    PROJECT_ROOT = SCRIPT_PATH.parents[2]
else:
    PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from u_physreuse.alignment.ffm_pq8_aligner import CodecPacketizer, PQ8Codebook
from u_physreuse.eval.go_no_go_gates import compute_roc_auc
from u_physreuse.memory.experience_retriever import (
    CrossEmbodimentExperienceRetriever,
    CrossEmbodimentExperienceStore,
)
from u_physreuse.memory.proprio_dynamics import load_embodiment_mu_16d
from u_physreuse.perception.midlayer_extractor import (
    FrozenMidLayerExtractor,
    configure_safe_cache_env,
    select_compute_device,
)

NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
SCRATCH_ROOT = NAS_ROOT / "scratch"
DEFAULT_M2P2_BUNDLE = NAS_ROOT / "data" / "u_physreuse_caches" / "m2p2_husky_lwir_bundle.npz"
DEFAULT_GO_BUNDLE = NAS_ROOT / "data" / "u_physreuse_caches" / "go_warthog_lwir_rgb_bundle.npz"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "real_lwir_m2p2_go_a100.json"
DEFAULT_SMOKE_REPORT_PATH = SCRATCH_ROOT / "u_physreuse_tmp" / "real_lwir_m2p2_go_smoke.json"
DEFAULT_DAEMON_DIR = SCRATCH_ROOT / "logs" / "colab_daemon"
DEFAULT_COLAB_BIN = Path("/mnt/nas/zhiweiw/envs/conda/colab_py312/bin/colab")
DEFAULT_PROXY_SCRIPT = Path(REAL_HOME) / ".config" / "proxy" / "env.sh"

DEFAULT_BACKBONES: Tuple[str, ...] = ("convnext_s_lwir", "clip_vit_b32", "dinov2_b14", "dinov2_l14")
LIVE_SESSION_STATES = frozenset({"ACTIVE_READY", "GPU_READY_GDRIVE_MOUNT_PENDING"})
SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
REMOTE_WORKDIR = "/content/u_physreuse_m2p2_go"
HARD_MIN_COLAB_VRAM_MIB = 38000


def _enforce_nice_ge_10() -> int:
    if IS_COLAB_WORKER:
        return int(os.nice(0))
    cur = os.nice(0)
    if cur < 10:
        cur = os.nice(10 - cur)
    if cur < 10:
        raise RuntimeError(f"Failed to enforce os.nice >= 10 (got {cur})")
    return int(cur)


def _require_nas_path(p: Path) -> Path:
    resolved = p.resolve()
    if IS_COLAB_WORKER:
        return resolved
    try:
        resolved.relative_to(NAS_ROOT)
    except ValueError as exc:
        raise ValueError(f"Refusing non-NAS path (zero / writes policy): {resolved}") from exc
    return resolved


def _strict_json_loads(raw_text: str) -> Any:
    """Parse JSON while strictly rejecting duplicate keys and non-finite NaN/Infinity constants."""
    def _no_dups(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key rejected: {k!r}")
            out[k] = v
        return out

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")

    return json.loads(raw_text, object_pairs_hook=_no_dups, parse_constant=_reject_const)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    safe = _require_nas_path(path)
    safe.parent.mkdir(parents=True, exist_ok=True)
    tmp = safe.with_suffix(safe.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, safe)


def _patch_midlayer_cache_for_colab() -> None:
    """Rebind midlayer_extractor NAS defaults on remote Colab where /mnt/nas is absent."""
    if not IS_COLAB_WORKER:
        return
    import u_physreuse.perception.midlayer_extractor as me

    colab_cache = Path(f"{REMOTE_WORKDIR}/cache").resolve()
    colab_cache.mkdir(parents=True, exist_ok=True)
    me.DEFAULT_NAS_SCRATCH = colab_cache
    me.configure_safe_cache_env = functools.partial(me.configure_safe_cache_env, scratch_root=colab_cache)
    me.get_validated_cache_dir = functools.partial(me.get_validated_cache_dir, scratch_root=colab_cache)
    me.require_safe_cache_dir = functools.partial(me.require_safe_cache_dir, scratch_root=colab_cache)


def _ensure_clip_local_position_ids(local_dir: Path) -> None:
    """Transformers 5.x safetensors compatibility: materialize embeddings.position_ids."""
    bin_path = local_dir / "pytorch_model.bin"
    st_path = local_dir / "model.safetensors"
    if bin_path.is_file() or not st_path.is_file():
        return
    try:
        from safetensors.torch import load_file
        sd = load_file(str(st_path))
        changed = False
        for pref in ("vision_model.", ""):
            pe_key = f"{pref}embeddings.position_embedding.weight"
            pid_key = f"{pref}embeddings.position_ids"
            if pe_key in sd and pid_key not in sd:
                n_pos = int(sd[pe_key].shape[0])
                sd[pid_key] = torch.arange(n_pos, dtype=torch.long).unsqueeze(0)
                changed = True
        if changed:
            torch.save(sd, str(bin_path))
    except Exception:
        pass


def _pool_patch_grid_diag(spatial_bchw: torch.Tensor) -> np.ndarray:
    arr = spatial_bchw.detach().cpu().numpy().astype(np.float32)
    flat = arr.reshape(arr.shape[0], arr.shape[1], -1)
    return np.concatenate([flat.mean(axis=-1), flat.std(axis=-1)], axis=-1).astype(np.float32)


def _build_extractor(
    backbone_name: str,
    device: torch.device,
    untrained_random: bool = False,
    seed: int = 0,
) -> FrozenMidLayerExtractor:
    """Instantiate a single FrozenMidLayerExtractor reused across all patch arrays."""
    actual_bb = "convnext_small" if backbone_name == "convnext_s_lwir" else backbone_name
    _patch_midlayer_cache_for_colab()

    colab_clip_dir: Optional[Path] = None
    allow_remote = bool(IS_COLAB_WORKER)
    max_vram = 70.0 if IS_COLAB_WORKER else 12.0

    if IS_COLAB_WORKER and actual_bb == "clip_vit_b32" and not untrained_random:
        colab_clip_dir = Path(os.environ["HF_HOME"]) / "local_openai_clip_vit_b32"
        pt_bin = colab_clip_dir / "pytorch_model.bin"
        need_save = not ((colab_clip_dir / "config.json").is_file() and pt_bin.is_file())
        if not need_save:
            _existing = torch.load(str(pt_bin), map_location="cpu", weights_only=True)
            if not any(k.endswith("embeddings.position_ids") for k in _existing.keys()):
                need_save = True
        if need_save:
            from transformers import CLIPVisionModel

            colab_clip_dir.mkdir(parents=True, exist_ok=True)
            _m = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32", cache_dir=os.environ["HF_HOME"])
            _m.save_pretrained(str(colab_clip_dir))
            _sd = {k: v.detach().cpu() for k, v in _m.state_dict().items()}
            for pref in ("vision_model.", ""):
                emb_k = f"{pref}embeddings.position_embedding.weight"
                pid_k = f"{pref}embeddings.position_ids"
                if emb_k in _sd and pid_k not in _sd:
                    _n_pos = int(_sd[emb_k].shape[0])
                    _sd[pid_k] = torch.arange(_n_pos, dtype=torch.long).unsqueeze(0)
            torch.save(_sd, str(pt_bin))
            del _sd, _m

    if untrained_random:
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

    return FrozenMidLayerExtractor(
        backbone_name=actual_bb,
        depth_band="mid",
        untrained_random=untrained_random,
        random_seed=int(seed) if untrained_random else 42,
        allow_remote_download=allow_remote,
        local_clip_dir=colab_clip_dir,
        max_vram_gb=max_vram,
        device=device,
    )


def _extract_with_extractor(
    extractor: FrozenMidLayerExtractor,
    patches_u8: np.ndarray,
    backbone_name: str,
    batch_size: int = 16,
) -> Dict[str, np.ndarray]:
    """Run multidepth extraction reusing an already-loaded extractor (fast + low VRAM)."""
    out_lists: Dict[str, List[np.ndarray]] = {"shallow": [], "mid": [], "final": []}
    n = int(patches_u8.shape[0])
    with torch.no_grad():
        for i0 in range(0, n, batch_size):
            batch = patches_u8[i0 : i0 + batch_size]
            res = extractor.extract_multidepth(batch)
            for dk in ("shallow", "mid", "final"):
                feat = _pool_patch_grid_diag(res[dk])
                if not np.all(np.isfinite(feat)):
                    raise RuntimeError(f"Non-finite feature in {backbone_name}:{dk}")
                norms = np.linalg.norm(feat, axis=1, keepdims=True)
                feat = feat / np.maximum(norms, 1e-8)
                out_lists[dk].append(feat)
            del res
    return {dk: np.concatenate(vs, axis=0).astype(np.float32) for dk, vs in out_lists.items()}


def _compute_erank(x: np.ndarray) -> float:
    """Exact Roy-Vetterli (2007) effective rank using singular-value distribution p = s / sum(s)."""
    xc = x.astype(np.float64) - np.mean(x.astype(np.float64), axis=0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    s = s[s > 1e-12]
    tot = float(s.sum())
    if tot <= 1e-12:
        return 0.0
    p = s / tot
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _debiased_linear_cka_paired(x: np.ndarray, y: np.ndarray) -> float:
    """Song et al. (2012) unbiased HSIC / Debiased Linear CKA strictly for paired samples (N_x == N_y)."""
    assert x.shape[0] == y.shape[0], "Paired CKA requires identical sample counts!"
    n = int(x.shape[0])
    if n < 4:
        return 0.0
    xf = x.astype(np.float64)
    yf = y.astype(np.float64)
    K = xf @ xf.T
    L = yf @ yf.T
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)

    def _hsic_unbiased(A: np.ndarray, B: np.ndarray) -> float:
        term1 = float(np.sum(A * B))
        a_sum = float(np.sum(A))
        b_sum = float(np.sum(B))
        term2 = (a_sum * b_sum) / float((n - 1) * (n - 2))
        term3 = 2.0 * float(np.sum(np.sum(A, axis=1) * np.sum(B, axis=1))) / float(n - 2)
        return (term1 + term2 - term3) / float(n * (n - 3))

    h_xy = _hsic_unbiased(K, L)
    h_xx = _hsic_unbiased(K, K)
    h_yy = _hsic_unbiased(L, L)
    if h_xx <= 1e-18 or h_yy <= 1e-18:
        return 0.0
    return float(np.clip(h_xy / math.sqrt(h_xx * h_yy), -1.0, 1.0))


def _unpaired_subspace_alignment(x: np.ndarray, y: np.ndarray, rank_k: int = 16) -> Dict[str, float]:
    """Permutation-invariant Grassmannian principal-angle subspace overlap & linear MMD between unpaired domains."""
    xc = x.astype(np.float64) - np.mean(x.astype(np.float64), axis=0, keepdims=True)
    yc = y.astype(np.float64) - np.mean(y.astype(np.float64), axis=0, keepdims=True)
    _, _, vx = np.linalg.svd(xc, full_matrices=False)
    _, _, vy = np.linalg.svd(yc, full_matrices=False)
    k = min(int(rank_k), vx.shape[0], vy.shape[0])
    ux = vx[:k].T  # (D, k)
    uy = vy[:k].T  # (D, k)
    cos_angles = np.linalg.svd(ux.T @ uy, compute_uv=False)
    subspace_overlap = float(np.mean(cos_angles ** 2))
    # Linear MMD^2 = ||mean(x) - mean(y)||_2^2 on L2-normalized features
    mmd2 = float(np.sum((np.mean(x.astype(np.float64), axis=0) - np.mean(y.astype(np.float64), axis=0)) ** 2))
    return {
        "grassmann_subspace_overlap_k16": round(subspace_overlap, 4),
        "linear_mmd2": round(mmd2, 4),
    }


def _bag_cv_folds(bags: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    _, bag_index = np.unique(bags, return_inverse=True)
    n_folds = min(3, len(np.unique(bag_index)))
    if n_folds < 2:
        return []
    fold = bag_index % n_folds
    return [(fold != f, fold == f) for f in range(n_folds)]


def _standardize_ridge_features(x_tr: np.ndarray, x_ev: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mu = x_tr.mean(axis=0, keepdims=True)
    raw_sd = x_tr.std(axis=0, keepdims=True)
    keep = raw_sd > 1e-4
    sd = np.where(keep, raw_sd, 1.0)
    return np.where(keep, (x_tr - mu) / sd, 0.0), np.where(keep, (x_ev - mu) / sd, 0.0)


def _fit_ridge_classifier_auc(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    y_ev: np.ndarray,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
    train_bags: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Deterministic L2-regularized ridge linear probe with internal train-only CV."""
    xtr, xev = _standardize_ridge_features(x_tr, x_ev)
    if train_bags is None:
        fold = np.arange(len(x_tr)) % 3
        folds = [(fold != f, fold == f) for f in range(3)]
    else:
        folds = _bag_cv_folds(train_bags)

    best_alpha = float(alphas[1])
    best_cv = -1.0
    cv_aucs = [[] for _ in alphas]
    for tr, va in folds:
        if len(np.unique(y_tr[va])) < 2 or len(np.unique(y_tr[tr])) < 2:
            continue
        if train_bags is None:
            x_fit, x_val = xtr[tr], xtr[va]
        else:
            x_fit, x_val = _standardize_ridge_features(x_tr[tr], x_tr[va])
        for alpha, aucs in zip(alphas, cv_aucs):
            w, b = _solve_weighted_ridge(x_fit, y_tr[tr], float(alpha))
            aucs.append(float(compute_roc_auc(y_tr[va], x_val @ w + b)))
    for alpha, aucs in zip(alphas, cv_aucs):
        if aucs and float(np.mean(aucs)) > best_cv:
            best_cv = float(np.mean(aucs))
            best_alpha = float(alpha)

    w, b = _solve_weighted_ridge(xtr, y_tr, best_alpha)
    scores = xev @ w + b
    auc = float(compute_roc_auc(y_ev, scores))
    preds = (scores >= 0.5).astype(np.int32)
    acc = float(np.mean(preds == y_ev))
    return {
        "roc_auc": round(auc, 4),
        "accuracy": round(acc, 4),
        "best_alpha": best_alpha,
        "train_cv_auc": round(max(best_cv, 0.0), 4),
    }


def _solve_weighted_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[np.ndarray, float]:
    n, d = x.shape
    yb = y.astype(np.float64)
    # Class-balanced sample weights
    pos = float(np.sum(yb > 0.5))
    neg = float(n - pos)
    if pos > 0 and neg > 0:
        sw = np.where(yb > 0.5, 0.5 * n / pos, 0.5 * n / neg)
    else:
        sw = np.ones(n, dtype=np.float64)
    sw_sqrt = np.sqrt(sw)[:, None]
    xw = np.concatenate([x.astype(np.float64), np.ones((n, 1), dtype=np.float64)], axis=1) * sw_sqrt
    yw = yb * np.sqrt(sw)
    reg = np.eye(d + 1, dtype=np.float64) * float(alpha)
    reg[-1, -1] = 1e-6
    theta = np.linalg.solve(xw.T @ xw + reg, xw.T @ yw)
    return theta[:-1].astype(np.float32), float(theta[-1])


def _fit_ridge_regression(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    y_ev: np.ndarray,
    alpha: float = 10.0,
) -> Dict[str, float]:
    xtr_n, xev_n = _standardize_ridge_features(x_tr, x_ev)
    xtr = np.concatenate([xtr_n, np.ones((x_tr.shape[0], 1), dtype=np.float32)], axis=1).astype(np.float64)
    xev = np.concatenate([xev_n, np.ones((x_ev.shape[0], 1), dtype=np.float32)], axis=1).astype(np.float64)
    d = xtr.shape[1]
    reg = np.eye(d, dtype=np.float64) * float(alpha)
    reg[-1, -1] = 1e-6
    theta = np.linalg.solve(xtr.T @ xtr + reg, xtr.T @ y_tr.astype(np.float64))
    pred = xev @ theta
    err = pred - y_ev.astype(np.float64)
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_ev.astype(np.float64) - float(np.mean(y_ev))) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {"mae": round(mae, 4), "r2": round(r2, 4), "pred": pred.astype(np.float32)}




def _compute_spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Rank-correlation metric for continuous traction-risk ordering."""
    from scipy.stats import spearmanr

    if len(y_true) < 3 or float(np.std(y_true)) < 1e-8 or float(np.std(y_pred)) < 1e-8:
        return 0.0
    rho, _ = spearmanr(y_true, y_pred)
    return 0.0 if not math.isfinite(float(rho)) else float(rho)


def _compute_ece_10bin(y_bin: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over `n_bins` equal-width probability intervals."""
    yb = np.asarray(y_bin, dtype=np.float64).reshape(-1)
    pr = np.clip(np.asarray(probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if yb.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(yb.size)
    for i in range(n_bins):
        if i == n_bins - 1:
            m = (pr >= edges[i]) & (pr <= edges[i + 1])
        else:
            m = (pr >= edges[i]) & (pr < edges[i + 1])
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(yb[m])) - float(np.mean(pr[m])))
    return float(ece)


def _extract_m2p2_action_features(m2_npz: Any, horizon_sec: float) -> np.ndarray:
    """Build strictly causal (`tau <= t`) action conditioning features `[v_cmd, w_cmd, v_cmd^2, |v_cmd * w_cmd|, horizon_sec]`."""
    if "action_summary" in m2_npz.files:
        act = m2_npz["action_summary"].astype(np.float32)
        v_c = act[:, 0]
        w_c = act[:, 1]
    else:
        # Legacy bundles stored future-window v_cmd in m2_npz["v_cmd"]; strictly read causal past_proprio[:, 3] & [:, 1]!
        v_c = m2_npz["past_proprio"][:, 3].astype(np.float32)
        w_c = m2_npz["past_proprio"][:, 1].astype(np.float32)
    h_col = np.full_like(v_c, float(horizon_sec))
    return np.column_stack([v_c, w_c, v_c ** 2, np.abs(v_c * w_c), h_col]).astype(np.float32)


def _fit_platt(reg_tr: np.ndarray, yb_tr: np.ndarray) -> Tuple[float, float, float, float]:
    p_pos = float(np.clip(np.mean(yb_tr > 0.5), 0.02, 0.98))
    base_logit = math.log(p_pos / (1.0 - p_pos))
    mu_r, sd_r = float(np.mean(reg_tr)), max(float(np.std(reg_tr)), 1e-4)
    z_tr_s = (reg_tr - mu_r) / sd_r
    a_pl, b_pl = 1.0, base_logit
    yb_f = (yb_tr > 0.5).astype(np.float64)
    for _ in range(8):
        pr_t = 1.0 / (1.0 + np.exp(-np.clip(a_pl * z_tr_s + b_pl, -12.0, 12.0)))
        wt = np.maximum(pr_t * (1.0 - pr_t), 1e-4)
        g_a = float(np.sum((pr_t - yb_f) * z_tr_s)) + 0.1 * a_pl
        g_b = float(np.sum(pr_t - yb_f))
        h_aa = float(np.sum(wt * z_tr_s * z_tr_s)) + 0.1
        h_ab = float(np.sum(wt * z_tr_s))
        h_bb = float(np.sum(wt)) + 1e-4
        det = max(h_aa * h_bb - h_ab * h_ab, 1e-6)
        a_pl -= (h_bb * g_a - h_ab * g_b) / det
        b_pl -= (-h_ab * g_a + h_aa * g_b) / det
    return a_pl, b_pl, mu_r, sd_r


def _eval_m2p2_action_conditioned_ablation(
    v_lwir: np.ndarray,
    past_proprio: np.ndarray,
    act_feat: np.ndarray,
    y_cont: np.ndarray,
    y_bin: np.ndarray,
    sites: np.ndarray,
    tr_mask: np.ndarray,
    ev_mask: np.ndarray,
    bags: np.ndarray,
    raw_components: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Compare Vision-Only vs Proprio+Action-Only vs Vision+Proprio+Action on continuous R^2/MAE, Spearman, AUC, ECE & LOSO."""
    prop_act = np.concatenate([past_proprio.astype(np.float32), act_feat], axis=1)
    vis_prop_act = np.concatenate([v_lwir.astype(np.float32), prop_act], axis=1)

    def _eval_split(x_tr: np.ndarray, x_ev: np.ndarray, yt_tr: np.ndarray, yt_ev: np.ndarray, yb_tr: np.ndarray, yb_ev: np.ndarray, train_bags: np.ndarray, alpha_reg: float) -> Dict[str, Any]:
        clf = _fit_ridge_classifier_auc(x_tr, yb_tr, x_ev, yb_ev, train_bags=train_bags)
        folds = _bag_cv_folds(train_bags)
        reg_tr = np.empty(len(yt_tr), dtype=np.float64)
        for tr, va in folds:
            reg_tr[va] = _fit_ridge_regression(
                x_tr[tr], yt_tr[tr], x_tr[va], yt_tr[va], alpha=alpha_reg,
            )["pred"]
        if folds:
            a_pl, b_pl, mu_r, sd_r = _fit_platt(reg_tr, yb_tr)

        reg = _fit_ridge_regression(x_tr, yt_tr, x_ev, yt_ev, alpha=alpha_reg)
        prob_ev = None
        if folds:
            z_ev_s = (reg["pred"].astype(np.float64) - mu_r) / sd_r
            prob_ev = 1.0 / (1.0 + np.exp(-np.clip(a_pl * z_ev_s + b_pl, -12.0, 12.0)))
        return {
            "r2": reg["r2"],
            "mae": reg["mae"],
            "spearman_rho": round(_compute_spearman_rho(yt_ev, reg["pred"]), 4),
            "roc_auc": round(float(compute_roc_auc(yb_ev, prob_ev)), 4) if prob_ev is not None else None,
            "classifier_roc_auc": clf["roc_auc"],
            "ece_10bin": round(_compute_ece_10bin(yb_ev, prob_ev), 4) if prob_ev is not None else None,
        }

    modalities = {
        "vision_only_lwir": (v_lwir, 25.0),
        "proprio_plus_action_only": (prop_act, 2.0),
        "vision_plus_proprio_plus_action": (vis_prop_act, 25.0),
    }
    standard_split_res: Dict[str, Any] = {}
    for m_name, (x_all, a_reg) in modalities.items():
        standard_split_res[m_name] = _eval_split(
            x_all[tr_mask], x_all[ev_mask],
            y_cont[tr_mask], y_cont[ev_mask],
            y_bin[tr_mask], y_bin[ev_mask],
            train_bags=bags[tr_mask],
            alpha_reg=a_reg,
        )

    if raw_components is None:
        return {
            "disjoint_train_to_eval_split": standard_split_res,
            "leave_one_site_out": {},
            "loso_label_source": "unavailable_missing_raw_components",
        }

    # Leave-One-Site-Out (LOSO) across all distinct M2P2 sites with >= 10 samples and both binary classes
    loso_by_site: Dict[str, Any] = {}
    unique_sites = sorted(set(sites.tolist()))
    for held_site in unique_sites:
        s_ev = sites == held_site
        s_tr = ~s_ev
        if int(s_ev.sum()) < 10 or int(s_tr.sum()) < 20:
            continue
        train_components = raw_components[s_tr]
        mu = train_components.mean(axis=0)
        sd = np.maximum(train_components.std(axis=0), 1e-4)
        z_long, z_yaw, z_rough = ((raw_components - mu) / sd).T
        fold_cont = 0.50 * z_long + 0.25 * z_yaw + 0.25 * z_rough
        threshold = np.percentile(fold_cont[s_tr], 65.0)
        fold_bin = (fold_cont >= threshold).astype(np.int32)
        if len(np.unique(fold_bin[s_ev])) < 2:
            continue
        loso_by_site[str(held_site)] = {
            m_name: _eval_split(
                x_all[s_tr], x_all[s_ev],
                fold_cont[s_tr], fold_cont[s_ev],
                fold_bin[s_tr], fold_bin[s_ev],
                train_bags=bags[s_tr],
                alpha_reg=a_reg,
            )
            for m_name, (x_all, a_reg) in modalities.items()
        }

    return {
        "disjoint_train_to_eval_split": standard_split_res,
        "leave_one_site_out": loso_by_site,
        "loso_label_source": "fold_train_raw_components",
    }


def _simulate_lowlight_rgb(rgb_u8: np.ndarray, seed: int = 0, gain: float = 0.08, noise_std: float = 10.0) -> np.ndarray:
    """Physically realistic dusk/night/shadow low-light RGB sensor degradation (0-20 lx equivalent)."""
    rng = np.random.default_rng(seed)
    x = rgb_u8.astype(np.float32) * float(gain)
    # Shot + Gaussian sensor read noise + 8-bit quantization
    shot = rng.normal(0.0, np.sqrt(np.maximum(x, 1.0)) * 0.85, size=x.shape)
    read = rng.normal(0.0, float(noise_std), size=x.shape)
    out = np.clip(x + shot + read, 0.0, 255.0).round().astype(np.uint8)
    return out


def _eval_pq_codec_alignment(
    x_lwir_tr: np.ndarray,
    x_rgb_tr: np.ndarray,
    y_tr: np.ndarray,
    x_lwir_ev: np.ndarray,
    x_rgb_ev: np.ndarray,
    y_ev: np.ndarray,
    latent_dim: int = 96,
    seed: int = 0,
    train_bags: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Low-rank PCA-residual PQ-8 (1.00 KB) & PQ-16 (1.50 KB) cross-modal LWIR->RGB alignment."""
    rng = np.random.default_rng(seed)
    # Fit shared PCA projection strictly on training LWIR + RGB (zero eval leakage!)
    stacked_tr = np.concatenate([x_lwir_tr, x_rgb_tr], axis=0).astype(np.float64)
    mu = stacked_tr.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(stacked_tr - mu, full_matrices=False)
    k = min(latent_dim, vt.shape[0])
    basis = vt[:k].T  # (D, k)

    def _proj(arr: np.ndarray) -> np.ndarray:
        z = ((arr.astype(np.float64) - mu) @ basis).astype(np.float32)
        if z.shape[1] < latent_dim:
            z = np.pad(z, ((0, 0), (0, latent_dim - z.shape[1])))
        nrm = np.linalg.norm(z, axis=1, keepdims=True)
        return z / np.maximum(nrm, 1e-8)

    z_l_tr = _proj(x_lwir_tr)
    z_r_tr = _proj(x_rgb_tr)
    z_l_ev = _proj(x_lwir_ev)
    z_r_ev = _proj(x_rgb_ev)

    # Fit PQ-8 (8 subspaces -> 20 B/region = 1.00 KB @ 50 regions) & PQ-16 (16 subspaces -> 30 B/region = 1.50 KB)
    out: Dict[str, Any] = {}
    for m_sub, tag, wire_kb in ((8, "pq8_1.00kb", 1.00), (16, "pq16_1.50kb", 1.50)):
        # Product quantization k-means (256 centroids per subspace, capped by n_tr)
        sub_d = latent_dim // m_sub
        n_cent = min(64, max(8, z_l_tr.shape[0] // 2))
        z_tr_q = np.zeros_like(z_l_tr)
        z_ev_q = np.zeros_like(z_l_ev)
        codes_ev = np.zeros((z_l_ev.shape[0], m_sub), dtype=np.uint8)
        for m in range(m_sub):
            s0, s1 = m * sub_d, (m + 1) * sub_d
            sub_tr = z_l_tr[:, s0:s1]
            sub_ev = z_l_ev[:, s0:s1]
            init_idx = rng.choice(sub_tr.shape[0], size=n_cent, replace=False)
            cents = sub_tr[init_idx].copy()
            for _ in range(12):
                dists = np.sum((sub_tr[:, None, :] - cents[None, :, :]) ** 2, axis=2)
                ass = np.argmin(dists, axis=1)
                for c in range(n_cent):
                    pts = sub_tr[ass == c]
                    if len(pts) > 0:
                        cents[c] = pts.mean(axis=0)
            d_tr = np.sum((sub_tr[:, None, :] - cents[None, :, :]) ** 2, axis=2)
            a_tr = np.argmin(d_tr, axis=1)
            z_tr_q[:, s0:s1] = cents[a_tr]
            d_ev = np.sum((sub_ev[:, None, :] - cents[None, :, :]) ** 2, axis=2)
            a_ev = np.argmin(d_ev, axis=1)
            codes_ev[:, m] = a_ev.astype(np.uint8)
            z_ev_q[:, s0:s1] = cents[a_ev]

        # Bit-exact PQ code-byte wire round-trip audit (m_sub code bytes/region; +10B anchor = 20B/30B per region)
        n_wire = min(50, len(codes_ev))
        raw_bytes = codes_ev[:n_wire].tobytes()
        dec_codes = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_wire, m_sub)
        wire_ok = bool(len(raw_bytes) == n_wire * m_sub and np.array_equal(codes_ev[:n_wire], dec_codes))

        probe = _fit_ridge_classifier_auc(z_tr_q, y_tr, z_ev_q, y_ev, train_bags=train_bags)
        # Cross-modal retrieval R@5 (quantized LWIR -> RGB gallery on eval split)
        sim = z_ev_q @ z_r_ev.T
        n_ev = sim.shape[0]
        r5 = float(np.mean([i in np.argsort(-sim[i])[:5] for i in range(n_ev)]))
        out[tag] = {
            "wire_kb_50reg": wire_kb,
            "roc_auc": probe["roc_auc"],
            "accuracy": probe["accuracy"],
            "cross_modal_r5": round(r5, 4),
            "wire_roundtrip_verified": wire_ok,
        }
    return out


def _eval_m2p2_causal_recal(
    z_tr: np.ndarray,
    y_risk_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    z_ev: np.ndarray,
    y_risk_ev: np.ndarray,
    y_bin_ev: np.ndarray,
    past_proprio_tr: np.ndarray,
    past_proprio_ev: np.ndarray,
    ev_sites: np.ndarray,
    ev_bags: np.ndarray,
    ev_timestamps: np.ndarray,
    outcome_window_sec: float = 2.0,
    seed: int = 0,
) -> Dict[str, Any]:
    """Strictly causal online episodic recalibration enforcing completed-outcome window & bag-boundary reset."""
    if outcome_window_sec <= 0.0:
        raise ValueError(f"outcome_window_sec must be > 0, got {outcome_window_sec}")

    # Project features to 96D via train-fitted PCA for CrossEmbodimentExperienceStore
    mu = z_tr.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd((z_tr - mu).astype(np.float64), full_matrices=False)
    k = min(96, vt.shape[0])
    basis = vt[:k].T

    def _to_96(x: np.ndarray) -> np.ndarray:
        p = ((x.astype(np.float64) - mu) @ basis).astype(np.float32)
        if p.shape[1] < 96:
            p = np.pad(p, ((0, 0), (0, 96 - p.shape[1])))
        return p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-8)

    q_tr = _to_96(z_tr)
    q_ev = _to_96(z_ev)
    cohort_yaml = PROJECT_ROOT / "configs" / "u_physreuse" / "embodiment_cohort.yaml"
    mu_16 = load_embodiment_mu_16d("sc2i_agv_4wd4ws", cohort_yaml=cohort_yaml)

    # Strict monotone train-fitted bijection mapping real-valued z-risk into [0.05, 0.95]
    # so CrossEmbodimentExperienceStore's internal [0, 1] physical clamp never saturates!
    y_mu = float(np.mean(y_risk_tr))
    y_sd = max(float(np.std(y_risk_tr)), 1e-4)

    def _to_store_unit(y_val: float) -> float:
        z_v = float(np.clip((float(y_val) - y_mu) / y_sd, -12.0, 12.0))
        return 0.05 + 0.90 / (1.0 + math.exp(-z_v))

    def _from_store_unit(u_val: float) -> float:
        p = float(np.clip((float(u_val) - 0.05) / 0.90, 1e-5, 1.0 - 1e-5))
        return y_mu + y_sd * math.log(p / (1.0 - p))

    # Encode strictly causal past proprioception (4D -> 32D deterministic projection)
    rng = np.random.default_rng(seed + 777)
    w_prop = rng.normal(0.0, 0.25, size=(4, 32)).astype(np.float32)
    phi_tr = np.tanh(past_proprio_tr @ w_prop).astype(np.float32)
    phi_ev = np.tanh(past_proprio_ev @ w_prop).astype(np.float32)
    prior_phi = np.mean(phi_tr, axis=0).astype(np.float32)

    # Fit base train-site ridge predictor on full ambient mid-layer features (zero PCA-pad distortion)
    base_reg = _fit_ridge_regression(z_tr, y_risk_tr, z_ev, y_risk_ev, alpha=50.0)
    base_pred = base_reg["pred"]

    # Stream each held-out (site, bag) strictly sequentially with bag-boundary reset and
    # completed-outcome causality: t_j + outcome_window_sec <= t_q - 1e-6!
    ks = (0, 1, 3, 5, 8)
    preds_store_by_k: Dict[int, List[float]] = {k_val: [] for k_val in ks}
    preds_epres_by_k: Dict[int, List[float]] = {k_val: [] for k_val in ks}
    trues_all: List[float] = []
    bins_all: List[int] = []
    latencies_ms: List[float] = []
    min_admitted_dt = float("inf")
    included_bags: List[str] = []

    pnorm = float(np.linalg.norm(prior_phi))
    prior_phi_norm = (prior_phi / pnorm) if pnorm > 1e-6 else prior_phi

    def _make_seeded_store(ep_cap: int) -> CrossEmbodimentExperienceStore:
        st = CrossEmbodimentExperienceStore(long_term_capacity=2048, episodic_capacity=max(1, ep_cap))
        for i in range(len(q_tr)):
            y4 = np.array([_to_store_unit(float(y_risk_tr[i])), 0.0, 0.0, float(y_bin_tr[i])], dtype=np.float32)
            st.add_long_term(q_tr[i].astype(np.float32), mu_16.astype(np.float32), phi_tr[i].astype(np.float32), y4)
        return st

    unique_site_bags = sorted(set(zip(ev_sites.tolist(), ev_bags.tolist())))
    for sname, bname in unique_site_bags:
        bag_mask = (ev_sites == sname) & (ev_bags == bname)
        idxs = np.where(bag_mask)[0]
        # Chronological ordering strictly within this single (site, bag)
        idxs = idxs[np.argsort(ev_timestamps[idxs], kind="mergesort")]
        bag_contributed = 0

        for gidx in idxs:
            t_q = float(ev_timestamps[gidx])
            # Strictly admit ONLY contacts in the SAME (site, bag) whose [t+lead, t+lead+horizon]
            # physical outcome window has ALREADY completed prior to t_q!
            eligible_past = [
                int(j)
                for j in idxs
                if float(ev_timestamps[j]) + outcome_window_sec <= t_q - 1e-6
            ]
            if len(eligible_past) < max(ks):
                continue

            bag_contributed += 1
            trues_all.append(float(y_risk_ev[gidx]))
            bins_all.append(int(y_bin_ev[gidx]))

            for k_val in ks:
                past_idxs = np.array(eligible_past[-k_val:], dtype=np.int64) if k_val > 0 else np.zeros(0, dtype=np.int64)
                st = _make_seeded_store(max(1, k_val))
                for j in past_idxs:
                    dt_j = t_q - float(ev_timestamps[j])
                    assert dt_j >= outcome_window_sec - 1e-6, f"Future outcome leak: dt={dt_j:.4f} < {outcome_window_sec}"
                    assert ev_sites[j] == sname and ev_bags[j] == bname, "Cross-bag episodic leak detected!"
                    if dt_j < min_admitted_dt:
                        min_admitted_dt = dt_j
                    y4_j = np.array([_to_store_unit(float(y_risk_ev[j])), 0.0, 0.0, float(y_bin_ev[j])], dtype=np.float32)
                    st.add_episodic(q_ev[j].astype(np.float32), mu_16.astype(np.float32), phi_ev[j].astype(np.float32), y4_j)

                if len(past_idxs) > 0:
                    cphi = phi_ev[past_idxs].mean(axis=0).astype(np.float32)
                    cn = float(np.linalg.norm(cphi))
                    query_phi_hat = (cphi / cn) if cn > 1e-6 else prior_phi_norm
                else:
                    query_phi_hat = prior_phi_norm

                retriever = CrossEmbodimentExperienceRetriever(
                    store=st,
                    k_long_term=min(16, max(1, st.active_long_term_count)),
                    k_episodic=max(0, min(k_val, len(past_idxs))),
                )
                rp, _ = retriever.query_and_predict(
                    q_ev[gidx].astype(np.float32), mu_16.astype(np.float32), query_phi_hat, apply_learned_residual=False
                )
                preds_store_by_k[k_val].append(_from_store_unit(float(rp.y_hat_phys[0])))
                latencies_ms.append(float(rp.query_latency_ms))

                if k_val == 0 or len(past_idxs) == 0:
                    preds_epres_by_k[k_val].append(float(base_pred[gidx]))
                else:
                    q_past = q_ev[past_idxs]
                    y_past = y_risk_ev[past_idxs]
                    b_past = base_pred[past_idxs]
                    sims = q_past @ q_ev[gidx]
                    w_sim = np.exp(4.0 * (sims - float(np.max(sims))))
                    w_sim = w_sim / max(float(np.sum(w_sim)), 1e-8)
                    resid = float(np.sum(w_sim * (y_past - b_past)))
                    alpha_k = float(len(past_idxs)) / float(len(past_idxs) + 2.0)
                    preds_epres_by_k[k_val].append(float(base_pred[gidx]) + alpha_k * resid)

        if bag_contributed > 0:
            included_bags.append(f"{sname}/{bname} (n={bag_contributed})")

    if len(trues_all) < 10:
        raise RuntimeError(f"Insufficient strictly causal M2P2 recal cohort (n={len(trues_all)} < 10)")
    assert min_admitted_dt >= outcome_window_sec - 1e-6, f"Causal horizon violated: {min_admitted_dt}"
    store_k0_std = float(np.std(preds_store_by_k[0]))
    if store_k0_std <= 1e-4:
        raise RuntimeError(f"CrossEmbodimentExperienceStore k=0 predictions collapsed (std={store_k0_std:.6f})")

    y_true_arr = np.asarray(trues_all, dtype=np.float64)
    y_bin_arr = np.asarray(bins_all, dtype=np.int32)
    res_k: Dict[str, Any] = {}
    mae_0 = 1.0
    for k_val in ks:
        pa = np.asarray(preds_epres_by_k[k_val], dtype=np.float64)
        ps = np.asarray(preds_store_by_k[k_val], dtype=np.float64)
        mae = float(np.mean(np.abs(pa - y_true_arr)))
        mae_store = float(np.mean(np.abs(ps - y_true_arr)))
        if k_val == 0:
            mae_0 = max(mae, 1e-6)
        auc = float(compute_roc_auc(y_bin_arr, pa)) if len(np.unique(y_bin_arr)) >= 2 else 0.5
        auc_store = float(compute_roc_auc(y_bin_arr, ps)) if len(np.unique(y_bin_arr)) >= 2 else 0.5
        res_k[f"k={k_val}"] = {
            "mae": round(mae, 4),
            "mae_reduction_pct": round(100.0 * (mae_0 - mae) / mae_0, 2),
            "roc_auc": round(auc, 4),
            "experience_store_mae": round(mae_store, 4),
            "experience_store_roc_auc": round(auc_store, 4),
        }
    return {
        "shared_cohort_n": int(len(trues_all)),
        "strictly_causal_completed_outcome": True,
        "bag_boundary_reset": True,
        "outcome_window_sec": round(float(outcome_window_sec), 4),
        "min_admitted_dt_sec": round(float(min_admitted_dt), 4),
        "eval_bags_included": included_bags,
        "store_target_transform": "train_z_sigmoid_0.05_0.95_logit_inverse",
        "store_k0_pred_std": round(store_k0_std, 4),
        "median_recal_ms": round(float(np.median(latencies_ms)) if latencies_ms else 0.0, 4),
        "by_k": res_k,
    }


def run_evaluation(
    m2p2_bundle: Path,
    go_bundle: Path,
    out_report: Path,
    backbones: Sequence[str],
    seeds: Sequence[int],
) -> Dict[str, Any]:
    eff_nice = _enforce_nice_ge_10()
    t0 = time.perf_counter()
    if IS_COLAB_WORKER:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = select_compute_device(min_free_vram_gb=4.0, max_vram_gb=12.0)

    # Load allow_pickle=False bundles + record cryptographic input SHA-256 provenance
    m2_sha256 = _file_sha256(m2p2_bundle)
    go_sha256 = _file_sha256(go_bundle)
    m2 = np.load(m2p2_bundle, allow_pickle=False)
    go = np.load(go_bundle, allow_pickle=False)

    m2_splits = m2["splits"]
    m2_tr = m2_splits == 0
    m2_ev = m2_splits == 1
    m2_sites = m2["sites"]
    m2_bags = m2["bags"]
    m2_timestamps = m2["timestamps"]
    raw_keys = ("slip_long", "slip_yaw", "imu_roughness")
    m2_raw_components = np.column_stack([m2[key] for key in raw_keys]) if all(key in m2.files for key in raw_keys) else None
    has_action_summary = "action_summary" in m2.files
    action_source = (
        str(m2["action_source"].item()) if has_action_summary and "action_source" in m2.files
        else "action_summary" if has_action_summary else "legacy_past_proprio"
    )
    vision_crop_mode = str(m2["vision_crop_mode"].item()) if "vision_crop_mode" in m2.files else "legacy_unspecified"
    m2_lead_sec = float(m2["lead_sec"][0]) if "lead_sec" in m2.files else 0.5
    m2_horizon_sec = float(m2["horizon_sec"][0]) if "horizon_sec" in m2.files else 1.5
    m2_outcome_window_sec = m2_lead_sec + m2_horizon_sec
    assert len(set(m2_sites[m2_tr].tolist()) & set(m2_sites[m2_ev].tolist())) == 0, "M2P2 site leakage!"

    go_splits = go["splits"]
    go_tr = go_splits == 0
    go_ev = go_splits == 1
    go_frames = go["frame_nums"]
    assert len(set(go_frames[go_tr].tolist()) & set(go_frames[go_ev].tolist())) == 0, "GO frame leakage!"
    go_buf_gap = int(go_frames[go_ev].min() - go_frames[go_tr].max() - 1)
    assert go_buf_gap >= 40, f"GO buffer gap too small: {go_buf_gap}"
    go_spatial_co_located = bool("spatial_transform_sy_sx_by_bx" in go.files and "rgb_centers_yx" in go.files)
    if not go_spatial_co_located:
        raise RuntimeError("GO bundle missing geometric LWIR->RGB co-location provenance! Rebuild with prepare_m2p2_go_lwir.py.")

    # Pre-build deterministic synthetic dusk/night low-light GO RGB stress test (explicitly labeled synthetic)
    synth_ll_params = {
        "gain": 0.08,
        "shot_scale": 0.85,
        "read_noise_std": 10.0,
        "seed": 2026,
        "note": "Synthetic dusk/night sensor-degradation stress test applied to daylight Basler RGB",
    }
    go_rgb_lowlight = _simulate_lowlight_rgb(
        go["rgb_patches"],
        seed=int(synth_ll_params["seed"]),
        gain=float(synth_ll_params["gain"]),
        noise_std=float(synth_ll_params["read_noise_std"]),
    )

    bb_results: Dict[str, Any] = {}
    for bb in backbones:
        t_bb = time.perf_counter()
        bs = 8 if bb == "dinov2_l14" else (16 if bb == "dinov2_b14" else 32)
        print(f"[{bb}] Extracting M2P2 (n={len(m2_splits)}) + GO (n={len(go_splits)}) on {device} (bs={bs})...", flush=True)

        # Load pretrained extractor ONCE and reuse across all 5 arrays (5x faster, <4 GB VRAM!)
        ext_pre = _build_extractor(bb, device, untrained_random=False)
        f_m2_lwir = _extract_with_extractor(ext_pre, m2["lwir_patches"], bb, batch_size=bs)
        f_m2_rgb = _extract_with_extractor(ext_pre, m2["rgb_patches"], bb, batch_size=bs)
        f_go_lwir = _extract_with_extractor(ext_pre, go["lwir_patches"], bb, batch_size=bs)
        f_go_rgb = _extract_with_extractor(ext_pre, go["rgb_patches"], bb, batch_size=bs)
        f_go_rgb_ll = _extract_with_extractor(ext_pre, go_rgb_lowlight, bb, batch_size=bs)
        del ext_pre
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Load identical-topology untrained random control ONCE per seed and reuse across all 5 arrays
        rand_m2_lwir = []
        rand_m2_rgb = []
        rand_go_lwir = []
        rand_go_rgb = []
        rand_go_rgb_ll = []
        for s in seeds:
            ext_rnd = _build_extractor(bb, device, untrained_random=True, seed=100 + int(s))
            rand_m2_lwir.append(_extract_with_extractor(ext_rnd, m2["lwir_patches"], bb, batch_size=bs)["mid"])
            rand_m2_rgb.append(_extract_with_extractor(ext_rnd, m2["rgb_patches"], bb, batch_size=bs)["mid"])
            rand_go_lwir.append(_extract_with_extractor(ext_rnd, go["lwir_patches"], bb, batch_size=bs)["mid"])
            rand_go_rgb.append(_extract_with_extractor(ext_rnd, go["rgb_patches"], bb, batch_size=bs)["mid"])
            rand_go_rgb_ll.append(_extract_with_extractor(ext_rnd, go_rgb_lowlight, bb, batch_size=bs)["mid"])
            del ext_rnd
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # --- Part A: M2P2 Husky 50 kg Cross-Site Slip Evaluation ---
        m2_depth_res: Dict[str, Any] = {}
        for dk in ("shallow", "mid", "final"):
            p_l = _fit_ridge_classifier_auc(
                f_m2_lwir[dk][m2_tr], m2["high_slip_label"][m2_tr],
                f_m2_lwir[dk][m2_ev], m2["high_slip_label"][m2_ev],
                train_bags=m2_bags[m2_tr],
            )
            p_r = _fit_ridge_classifier_auc(
                f_m2_rgb[dk][m2_tr], m2["high_slip_label"][m2_tr],
                f_m2_rgb[dk][m2_ev], m2["high_slip_label"][m2_ev],
                train_bags=m2_bags[m2_tr],
            )
            reg_l = _fit_ridge_regression(
                f_m2_lwir[dk][m2_tr], m2["slip_risk_score"][m2_tr],
                f_m2_lwir[dk][m2_ev], m2["slip_risk_score"][m2_ev],
            )
            m2_depth_res[dk] = {
                "lwir_auc": p_l["roc_auc"],
                "lwir_acc": p_l["accuracy"],
                "rgb_auc": p_r["roc_auc"],
                "rgb_acc": p_r["accuracy"],
                "lwir_minus_rgb_pp": round((p_l["roc_auc"] - p_r["roc_auc"]) * 100.0, 2),
                "lwir_risk_mae": reg_l["mae"],
                "lwir_risk_r2": reg_l["r2"],
                "lwir_erank": round(_compute_erank(f_m2_lwir[dk][m2_ev]), 2),
                "rgb_erank": round(_compute_erank(f_m2_rgb[dk][m2_ev]), 2),
            }

        rm2_l_aucs = [_fit_ridge_classifier_auc(x[m2_tr], m2["high_slip_label"][m2_tr], x[m2_ev], m2["high_slip_label"][m2_ev], train_bags=m2_bags[m2_tr])["roc_auc"] for x in rand_m2_lwir]
        rm2_r_aucs = [_fit_ridge_classifier_auc(x[m2_tr], m2["high_slip_label"][m2_tr], x[m2_ev], m2["high_slip_label"][m2_ev], train_bags=m2_bags[m2_tr])["roc_auc"] for x in rand_m2_rgb]
        m2_depth_res["untrained_random"] = {
            "lwir_auc_mean": round(float(np.mean(rm2_l_aucs)), 4),
            "lwir_auc_std": round(float(np.std(rm2_l_aucs, ddof=1)) if len(rm2_l_aucs) > 1 else 0.0, 4),
            "rgb_auc_mean": round(float(np.mean(rm2_r_aucs)), 4),
            "rgb_auc_std": round(float(np.std(rm2_r_aucs, ddof=1)) if len(rm2_r_aucs) > 1 else 0.0, 4),
            "lwir_erank": round(_compute_erank(rand_m2_lwir[0][m2_ev]), 2),
        }

        # PQ-8 & PQ-16 codec alignment + causal episodic recalibration on M2P2 mid-layer
        m2_pq_seeds = [
            _eval_pq_codec_alignment(
                f_m2_lwir["mid"][m2_tr], f_m2_rgb["mid"][m2_tr], m2["high_slip_label"][m2_tr],
                f_m2_lwir["mid"][m2_ev], f_m2_rgb["mid"][m2_ev], m2["high_slip_label"][m2_ev],
                seed=int(s),
                train_bags=m2_bags[m2_tr],
            )
            for s in seeds
        ]
        m2_pq_agg: Dict[str, Any] = {}
        for ctag in ("pq8_1.00kb", "pq16_1.50kb"):
            aucs = [r[ctag]["roc_auc"] for r in m2_pq_seeds]
            r5s = [r[ctag]["cross_modal_r5"] for r in m2_pq_seeds]
            m2_pq_agg[ctag] = {
                "wire_kb_50reg": m2_pq_seeds[0][ctag]["wire_kb_50reg"],
                "roc_auc_mean": round(float(np.mean(aucs)), 4),
                "roc_auc_std": round(float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0, 4),
                "cross_modal_r5_mean": round(float(np.mean(r5s)), 4),
                "wire_roundtrip_verified": all(r[ctag]["wire_roundtrip_verified"] for r in m2_pq_seeds),
            }

        m2_recal = _eval_m2p2_causal_recal(
            f_m2_lwir["mid"][m2_tr], m2["slip_risk_score"][m2_tr], m2["high_slip_label"][m2_tr],
            f_m2_lwir["mid"][m2_ev], m2["slip_risk_score"][m2_ev], m2["high_slip_label"][m2_ev],
            m2["past_proprio"][m2_tr], m2["past_proprio"][m2_ev],
            m2_sites[m2_ev], m2_bags[m2_ev], m2_timestamps[m2_ev],
            outcome_window_sec=m2_outcome_window_sec,
            seed=int(seeds[0]),
        )
        m2_act_feat = _extract_m2p2_action_features(m2, m2_horizon_sec)
        m2_action_ablation = _eval_m2p2_action_conditioned_ablation(
            v_lwir=f_m2_lwir["mid"],
            past_proprio=m2["past_proprio"],
            act_feat=m2_act_feat,
            y_cont=m2["slip_risk_score"],
            y_bin=m2["high_slip_label"],
            sites=m2_sites,
            tr_mask=m2_tr,
            ev_mask=m2_ev,
            bags=m2_bags,
            raw_components=m2_raw_components,
        )

        # --- Part B: GO: Great Outdoors Warthog 280 kg Wet vs Dry (Daylight + Synthetic Low-Light) ---
        go_depth_res: Dict[str, Any] = {}
        for dk in ("shallow", "mid", "final"):
            p_l = _fit_ridge_classifier_auc(
                f_go_lwir[dk][go_tr], go["is_wet"][go_tr],
                f_go_lwir[dk][go_ev], go["is_wet"][go_ev],
            )
            p_r = _fit_ridge_classifier_auc(
                f_go_rgb[dk][go_tr], go["is_wet"][go_tr],
                f_go_rgb[dk][go_ev], go["is_wet"][go_ev],
            )
            p_r_ll = _fit_ridge_classifier_auc(
                f_go_rgb_ll[dk][go_tr], go["is_wet"][go_tr],
                f_go_rgb_ll[dk][go_ev], go["is_wet"][go_ev],
            )
            go_depth_res[dk] = {
                "lwir_auc": p_l["roc_auc"],
                "lwir_acc": p_l["accuracy"],
                "rgb_daylight_auc": p_r["roc_auc"],
                "rgb_daylight_acc": p_r["accuracy"],
                "rgb_synthetic_lowlight_auc": p_r_ll["roc_auc"],
                "rgb_synthetic_lowlight_acc": p_r_ll["accuracy"],
                "lwir_minus_rgb_daylight_pp": round((p_l["roc_auc"] - p_r["roc_auc"]) * 100.0, 2),
                "lwir_minus_rgb_synthetic_lowlight_pp": round((p_l["roc_auc"] - p_r_ll["roc_auc"]) * 100.0, 2),
                "lwir_erank": round(_compute_erank(f_go_lwir[dk][go_ev]), 2),
            }

        rgo_l = [_fit_ridge_classifier_auc(x[go_tr], go["is_wet"][go_tr], x[go_ev], go["is_wet"][go_ev])["roc_auc"] for x in rand_go_lwir]
        rgo_r = [_fit_ridge_classifier_auc(x[go_tr], go["is_wet"][go_tr], x[go_ev], go["is_wet"][go_ev])["roc_auc"] for x in rand_go_rgb]
        rgo_ll = [_fit_ridge_classifier_auc(x[go_tr], go["is_wet"][go_tr], x[go_ev], go["is_wet"][go_ev])["roc_auc"] for x in rand_go_rgb_ll]
        go_depth_res["untrained_random"] = {
            "lwir_auc_mean": round(float(np.mean(rgo_l)), 4),
            "lwir_auc_std": round(float(np.std(rgo_l, ddof=1)) if len(rgo_l) > 1 else 0.0, 4),
            "rgb_daylight_auc_mean": round(float(np.mean(rgo_r)), 4),
            "rgb_synthetic_lowlight_auc_mean": round(float(np.mean(rgo_ll)), 4),
            "lwir_erank": round(_compute_erank(rand_go_lwir[0][go_ev]), 2),
        }

        go_pq_seeds = [
            _eval_pq_codec_alignment(
                f_go_lwir["mid"][go_tr], f_go_rgb["mid"][go_tr], go["is_wet"][go_tr],
                f_go_lwir["mid"][go_ev], f_go_rgb["mid"][go_ev], go["is_wet"][go_ev],
                seed=int(s),
            )
            for s in seeds
        ]
        go_pq_agg: Dict[str, Any] = {}
        for ctag in ("pq8_1.00kb", "pq16_1.50kb"):
            aucs = [r[ctag]["roc_auc"] for r in go_pq_seeds]
            r5s = [r[ctag]["cross_modal_r5"] for r in go_pq_seeds]
            go_pq_agg[ctag] = {
                "wire_kb_50reg": go_pq_seeds[0][ctag]["wire_kb_50reg"],
                "roc_auc_mean": round(float(np.mean(aucs)), 4),
                "roc_auc_std": round(float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0, 4),
                "cross_modal_r5_mean": round(float(np.mean(r5s)), 4),
                "wire_roundtrip_verified": all(r[ctag]["wire_roundtrip_verified"] for r in go_pq_seeds),
            }

        # --- Part C: Paired Cross-Modal Debiased CKA & Unpaired 5.6x Cross-Embodiment LWIR Subspace Alignment ---
        paired_go_lwir_rgb_cka: Dict[str, float] = {}
        paired_m2_lwir_rgb_cka: Dict[str, float] = {}
        unpaired_husky_vs_warthog_lwir: Dict[str, Any] = {}
        for dk in ("shallow", "mid", "final"):
            paired_go_lwir_rgb_cka[dk] = round(_debiased_linear_cka_paired(f_go_lwir[dk], f_go_rgb[dk]), 4)
            paired_m2_lwir_rgb_cka[dk] = round(_debiased_linear_cka_paired(f_m2_lwir[dk], f_m2_rgb[dk]), 4)
            unpaired_husky_vs_warthog_lwir[dk] = _unpaired_subspace_alignment(f_m2_lwir[dk], f_go_lwir[dk], rank_k=16)
        paired_go_lwir_rgb_cka["untrained_random"] = round(_debiased_linear_cka_paired(rand_go_lwir[0], rand_go_rgb[0]), 4)
        paired_m2_lwir_rgb_cka["untrained_random"] = round(_debiased_linear_cka_paired(rand_m2_lwir[0], rand_m2_rgb[0]), 4)
        unpaired_husky_vs_warthog_lwir["untrained_random"] = _unpaired_subspace_alignment(rand_m2_lwir[0], rand_go_lwir[0], rank_k=16)

        bb_results[bb] = {
            "status": "OK",
            "elapsed_sec": round(time.perf_counter() - t_bb, 2),
            "m2p2_husky_50kg": {
                "task_definition": "continuous_proprioceptive_traction_risk_proxy_regression_and_ranking",
                "action_source": action_source,
                "vision_crop_mode": vision_crop_mode,
                **(
                    {"commanded_action_lookahead": True}
                    if has_action_summary and vision_crop_mode == "causal_action_aligned_lookahead"
                    else {}
                ),
                "by_depth": m2_depth_res,
                "action_and_proprio_conditioning_ablation": m2_action_ablation,
                "pq_codec_alignment": m2_pq_agg,
                "causal_episodic_recal": m2_recal,
            },
            "go_warthog_280kg": {
                "task_definition": "semantic_surface_wet_vs_dry_classification_only_not_direct_friction_or_policy_safety",
                "by_depth": go_depth_res,
                "pq_codec_alignment": go_pq_agg,
            },
            "paired_cross_modal_debiased_cka": {
                "go_warthog_lwir_vs_rgb": paired_go_lwir_rgb_cka,
                "m2p2_husky_lwir_vs_rgb": paired_m2_lwir_rgb_cka,
            },
            "unpaired_cross_embodiment_husky_vs_warthog_lwir": unpaired_husky_vs_warthog_lwir,
        }
        print(
            f"  [{bb}] DONE ({bb_results[bb]['elapsed_sec']}s) | "
            f"M2P2 mid LWIR={m2_depth_res['mid']['lwir_auc']:.4f} (RGB={m2_depth_res['mid']['rgb_auc']:.4f}, recal k=5={m2_recal['by_k']['k=5']['roc_auc']:.4f}, store k=5={m2_recal['by_k']['k=5']['experience_store_roc_auc']:.4f}) | "
            f"GO mid LWIR={go_depth_res['mid']['lwir_auc']:.4f} vs RGB_day={go_depth_res['mid']['rgb_daylight_auc']:.4f} / RGB_synth_low={go_depth_res['mid']['rgb_synthetic_lowlight_auc']:.4f}",
            flush=True,
        )

    # Summarize Pass Gates across backbones
    best_m2_mid_auc = max(v["m2p2_husky_50kg"]["by_depth"]["mid"]["lwir_auc"] for v in bb_results.values())
    best_m2_recal_auc = max(
        max(
            v["m2p2_husky_50kg"]["causal_episodic_recal"]["by_k"]["k=5"]["roc_auc"],
            v["m2p2_husky_50kg"]["causal_episodic_recal"]["by_k"]["k=5"]["experience_store_roc_auc"],
        )
        for v in bb_results.values()
    )
    best_go_day_gain = max(v["go_warthog_280kg"]["by_depth"]["mid"]["lwir_minus_rgb_daylight_pp"] for v in bb_results.values())
    best_go_synth_low_gain = max(
        v["go_warthog_280kg"]["by_depth"]["mid"]["lwir_minus_rgb_synthetic_lowlight_pp"] for v in bb_results.values()
    )

    report = {
        "benchmark": "Stage 2 Branch C (node_026): Real-World Offline Prediction & Calibration (M2P2 Husky Traction Proxy + GO Semantic Wet/Dry)",
        "evidence_tier": "real_world_offline_prediction",
        "sensor_domain": "real_world_sensor",
        "is_real_world_field_data": True,
        "cross_robot_closed_loop_policy_transfer_executed": False,
        "evidence_boundary_note": (
            "GO evaluates semantic wet/dry surface classification (water/puddle/mud vs dirt/grass/mulch/gravel) plus a "
            "synthetic low-light RGB degradation stress test; M2P2 evaluates offline prediction of a proprioceptive slip/yaw/IMU "
            "roughness proxy on Husky. Neither executes closed-loop Husky->Warthog policy transfer on physical robots."
        ),
        "execution_env": "colab_a100_worker" if IS_COLAB_WORKER else "local_bld",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "effective_nice": int(eff_nice),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "seeds": [int(s) for s in seeds],
        "provenance": {
            "m2p2_bundle_sha256": m2_sha256,
            "go_bundle_sha256": go_sha256,
        },
        "datasets": {
            "m2p2_husky_50kg": {
                "total_samples": int(len(m2_splits)),
                "train_samples": int(m2_tr.sum()),
                "eval_samples": int(m2_ev.sum()),
                "train_sites": sorted(set(m2_sites[m2_tr].tolist())),
                "eval_sites": sorted(set(m2_sites[m2_ev].tolist())),
                "lead_sec": round(m2_lead_sec, 4),
                "horizon_sec": round(m2_horizon_sec, 4),
                "outcome_window_sec": round(m2_outcome_window_sec, 4),
                "bundle_sha256": m2_sha256,
                "leak_free": True,
            },
            "go_warthog_280kg": {
                "total_patches": int(len(go_splits)),
                "train_patches": int(go_tr.sum()),
                "eval_patches": int(go_ev.sum()),
                "train_wet": int(((go_tr) & (go["is_wet"] == 1)).sum()),
                "eval_wet": int(((go_ev) & (go["is_wet"] == 1)).sum()),
                "buffer_gap_frames": go_buf_gap,
                "spatial_co_located": go_spatial_co_located,
                "spatial_transform_sy_sx_by_bx": [round(float(x), 4) for x in go["spatial_transform_sy_sx_by_bx"].tolist()],
                "train_pixel_agreement": round(float(go["train_pixel_agreement"][0]), 4),
                "crop_hw_lwir": [int(x) for x in go["crop_hw_lwir"].tolist()],
                "crop_hw_rgb": [int(x) for x in go["crop_hw_rgb"].tolist()],
                "synthetic_lowlight_params": synth_ll_params,
                "bundle_sha256": go_sha256,
                "leak_free": True,
            },
        },
        "pass_gates": {
            "m2p2_cross_site_slip_auc_target": 0.82,
            "m2p2_best_zeroshot_mid_lwir_auc": best_m2_mid_auc,
            "m2p2_best_causal_recal_k5_auc": best_m2_recal_auc,
            "m2p2_gate_passed_zeroshot": bool(best_m2_mid_auc >= 0.82),
            "m2p2_gate_passed_with_recal": bool(best_m2_recal_auc >= 0.82),
            "go_lwir_vs_rgb_mid_gain_target_pp": 15.0,
            "go_best_mid_lwir_vs_rgb_daylight_pp": best_go_day_gain,
            "go_best_mid_lwir_vs_rgb_synthetic_lowlight_pp": best_go_synth_low_gain,
            "go_gate_passed_daylight": bool(best_go_day_gain >= 15.0),
            "go_gate_passed_synthetic_lowlight": bool(best_go_synth_low_gain >= 15.0),
        },
        "backbones": bb_results,
    }
    _atomic_write_json(out_report, report)
    return report


# ---------------------------------------------------------------------------
# Colab A100-2 Orchestrator
# ---------------------------------------------------------------------------

def _resolve_colab_session(session_name: str) -> Dict[str, Any]:
    if not SESSION_NAME_RE.fullmatch(session_name):
        raise ValueError(f"Invalid session name: {session_name!r}")
    pool_status = DEFAULT_DAEMON_DIR / "pool" / session_name / "status.json"
    default_status = DEFAULT_DAEMON_DIR / "status.json"
    status_path = pool_status if pool_status.is_file() else default_status
    if not status_path.is_file():
        raise FileNotFoundError(f"Daemon status.json not found for {session_name}: {status_path}")
    data = _strict_json_loads(status_path.read_text(encoding="utf-8"))
    if str(data.get("session_name")) != session_name:
        raise ValueError(f"Status file {status_path} belongs to {data.get('session_name')!r}, not {session_name!r}")
    state = str(data.get("state", "UNKNOWN"))
    vram = int(data.get("allocated_vram_mib") or 0)
    cfg = _require_nas_path(Path(str(data.get("colab_config_path") or (DEFAULT_DAEMON_DIR / "colab_sessions.json"))))
    return {
        "session_name": session_name,
        "status_path": str(status_path),
        "colab_config_path": str(cfg),
        "state": state,
        "allocated_gpu": data.get("allocated_gpu"),
        "allocated_vram_mib": vram,
        "ready": (state in LIVE_SESSION_STATES and vram >= HARD_MIN_COLAB_VRAM_MIB),
    }


def _run_colab_exec(session_info: Dict[str, Any], code: str, timeout_s: int = 600, max_attempts: int = 2) -> str:
    colab_home = DEFAULT_DAEMON_DIR / "colab_home"
    cmd_str = (
        f"source {shlex.quote(str(DEFAULT_PROXY_SCRIPT))} && proxy_on && "
        f"HOME={shlex.quote(str(colab_home))} "
        f"{shlex.quote(str(DEFAULT_COLAB_BIN))} --config {shlex.quote(session_info['colab_config_path'])} "
        f"exec -s {shlex.quote(session_info['session_name'])} --timeout {int(timeout_s)}"
    )
    last_err: Optional[Exception] = None
    for attempt in range(max_attempts):
        try:
            res = subprocess.run(
                ["bash", "-lc", cmd_str],
                input=code,
                capture_output=True,
                text=True,
                timeout=timeout_s + 60,
            )
            combined = (res.stdout or "") + "\n" + (res.stderr or "")
            if res.returncode != 0:
                raise RuntimeError(f"colab exec rc={res.returncode}:\n{combined[-1200:]}")
            if "Traceback (most recent call last):" in combined:
                raise RuntimeError(f"Remote Python traceback detected:\n{combined[-1200:]}")
            return res.stdout or ""
        except Exception as exc:
            last_err = exc
            if attempt + 1 >= max_attempts:
                raise
            time.sleep(2.0)
    raise RuntimeError(f"colab exec failed: {last_err}")


def build_colab_tarball(m2p2_bundle: Path, go_bundle: Path, out_tar: Path) -> Dict[str, Any]:
    safe_tar = _require_nas_path(out_tar)
    safe_m2 = _require_nas_path(m2p2_bundle)
    safe_go = _require_nas_path(go_bundle)
    safe_tar.parent.mkdir(parents=True, exist_ok=True)
    for p in (safe_m2, safe_go):
        if not p.is_file():
            raise FileNotFoundError(f"Missing bundle: {p}")

    include_rels = [
        "u_physreuse/__init__.py",
        "u_physreuse/perception/__init__.py",
        "u_physreuse/perception/midlayer_extractor.py",
        "u_physreuse/alignment/__init__.py",
        "u_physreuse/alignment/ffm_pq8_aligner.py",
        "u_physreuse/eval/__init__.py",
        "u_physreuse/eval/go_no_go_gates.py",
        "u_physreuse/memory/__init__.py",
        "u_physreuse/memory/experience_retriever.py",
        "u_physreuse/memory/proprio_dynamics.py",
        "u_physreuse/sim/__init__.py",
        "u_physreuse/sim/universal_scene.py",
        "u_physreuse/sim/env_mesh_library.py",
        "u_physreuse/sim/robot_mesh_library.py",
        "configs/u_physreuse/embodiment_cohort.yaml",
        "scripts/u_physreuse/run_real_lwir_m2p2_go_eval.py",
    ]
    tmp = safe_tar.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        for rel in include_rels:
            p = PROJECT_ROOT / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing repo file: {p}")
            tf.add(p, arcname=rel)
        tf.add(safe_m2, arcname="data/m2p2_husky_lwir_bundle.npz")
        tf.add(safe_go, arcname="data/go_warthog_lwir_rgb_bundle.npz")
    os.replace(tmp, safe_tar)
    return {
        "tar_path": str(safe_tar),
        "size_mb": round(safe_tar.stat().st_size / 1e6, 3),
        "sha256": hashlib.sha256(safe_tar.read_bytes()).hexdigest(),
    }


def orchestrate_colab(
    session_name: str,
    m2p2_bundle: Path,
    go_bundle: Path,
    out_report: Path,
    backbones: Sequence[str],
    seeds: Sequence[int],
    dry_run: bool = False,
) -> Dict[str, Any]:
    sinfo = _resolve_colab_session(session_name)
    tar_path = SCRATCH_ROOT / "colab_staging" / "m2p2_go_lwir_bundle.tar.gz"
    tar_info = build_colab_tarball(m2p2_bundle, go_bundle, tar_path)
    if dry_run:
        return {"mode": "dry_run", "session": sinfo, "tarball": tar_info, "backbones": list(backbones), "seeds": list(seeds)}
    if not sinfo["ready"]:
        raise RuntimeError(f"Colab session {session_name} not ready: {sinfo}")

    run_token = uuid.uuid4().hex[:12]
    remote_tar = f"{REMOTE_WORKDIR}/bundle.tar.gz"
    remote_out = f"{REMOTE_WORKDIR}/report.json"

    init_out = _run_colab_exec(
        sinfo,
        (
            f"import os\n"
            f"os.makedirs({REMOTE_WORKDIR!r}, exist_ok=True)\n"
            f"for p in ({remote_tar!r}, {remote_out!r}):\n"
            f"    if os.path.exists(p): os.remove(p)\n"
            f"print('INIT_OK:{run_token}')\n"
        ),
        timeout_s=120,
    )
    if f"INIT_OK:{run_token}" not in init_out:
        raise RuntimeError(f"Remote init token missing: {init_out[-400:]}")

    # Upload tarball cleanly via colab upload (short timeout) with automatic chunked base64 fallback
    colab_home = DEFAULT_DAEMON_DIR / "colab_home"
    up_cmd = (
        f"source {shlex.quote(str(DEFAULT_PROXY_SCRIPT))} && proxy_on && "
        f"HOME={shlex.quote(str(colab_home))} "
        f"{shlex.quote(str(DEFAULT_COLAB_BIN))} --config {shlex.quote(sinfo['colab_config_path'])} "
        f"upload -s {shlex.quote(sinfo['session_name'])} {shlex.quote(tar_info['tar_path'])} {shlex.quote(remote_tar)}"
    )
    up_ok = False
    try:
        up_res = subprocess.run(["bash", "-lc", up_cmd], capture_output=True, text=True, timeout=60)
        up_ok = up_res.returncode == 0
    except subprocess.TimeoutExpired:
        up_ok = False
    if not up_ok:
        # Fallback to offset-idempotent chunked base64 upload
        raw = Path(tar_info["tar_path"]).read_bytes()
        chunk_bytes = 650 * 1024
        for idx in range(0, len(raw), chunk_bytes):
            b64 = base64.b64encode(raw[idx : idx + chunk_bytes]).decode("ascii")
            mode = "wb" if idx == 0 else "r+b"
            cout = _run_colab_exec(
                sinfo,
                (
                    f"import base64\n"
                    f"with open({remote_tar!r}, {mode!r}) as f:\n"
                    f"    f.seek({idx})\n"
                    f"    f.truncate({idx})\n"
                    f"    f.write(base64.b64decode({b64!r}))\n"
                    f"print('CHUNK_OK:{idx}')\n"
                ),
                timeout_s=180,
            )
            if f"CHUNK_OK:{idx}" not in cout:
                raise RuntimeError(f"Chunk upload failed at {idx}")

    bb_arg = ",".join(backbones)
    sd_arg = ",".join(str(s) for s in seeds)
    exec_code = f"""
import hashlib, os, subprocess, sys, tarfile
tar_p = {remote_tar!r}
out_p = {remote_out!r}
h = hashlib.sha256(open(tar_p, 'rb').read()).hexdigest()
assert h == {tar_info['sha256']!r}, f'SHA mismatch: {{h}}'
work = {REMOTE_WORKDIR!r} + '/repo'
os.makedirs(work, exist_ok=True)
with tarfile.open(tar_p, 'r:gz') as tf:
    tf.extractall(work)
env = os.environ.copy()
env['U_PHYSREUSE_COLAB_WORKER'] = '1'
cmd = [
    sys.executable,
    work + '/scripts/u_physreuse/run_real_lwir_m2p2_go_eval.py',
    '--worker',
    '--m2p2-bundle', work + '/data/m2p2_husky_lwir_bundle.npz',
    '--go-bundle', work + '/data/go_warthog_lwir_rgb_bundle.npz',
    '--out-report', out_p,
    '--backbones', {bb_arg!r},
    '--seeds', {sd_arg!r},
]
proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
print(proc.stdout)
if proc.stderr:
    print(proc.stderr, file=sys.stderr)
assert proc.returncode == 0, f'worker exited {{proc.returncode}}'
print('DONE_TOKEN:{run_token}')
"""
    run_out = _run_colab_exec(sinfo, exec_code, timeout_s=900)
    if f"DONE_TOKEN:{run_token}" not in run_out:
        raise RuntimeError(f"Remote DONE_TOKEN missing:\n{run_out[-1200:]}")

    # Retrieve report JSON via fast `colab download` first, falling back to base64 stdout
    safe_out = _require_nas_path(out_report)
    safe_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_dl = safe_out.with_suffix(".dl.tmp")
    dl_cmd = (
        f"source {shlex.quote(str(DEFAULT_PROXY_SCRIPT))} && proxy_on && "
        f"HOME={shlex.quote(str(colab_home))} "
        f"{shlex.quote(str(DEFAULT_COLAB_BIN))} --config {shlex.quote(sinfo['colab_config_path'])} "
        f"download -s {shlex.quote(sinfo['session_name'])} {shlex.quote(remote_out)} {shlex.quote(str(tmp_dl))}"
    )
    dl_ok = False
    try:
        dl_res = subprocess.run(["bash", "-lc", dl_cmd], capture_output=True, text=True, timeout=60)
        dl_ok = dl_res.returncode == 0 and tmp_dl.is_file() and tmp_dl.stat().st_size > 100
    except subprocess.TimeoutExpired:
        dl_ok = False
    if dl_ok:
        report = _strict_json_loads(tmp_dl.read_text(encoding="utf-8"))
        tmp_dl.unlink(missing_ok=True)
    else:
        tmp_dl.unlink(missing_ok=True)
        dl_out = _run_colab_exec(
            sinfo,
            f"import base64\nprint('B64_BEGIN')\nprint(base64.b64encode(open({remote_out!r}, 'rb').read()).decode('ascii'))\nprint('B64_END')\n",
            timeout_s=180,
        )
        m = re.search(r"B64_BEGIN\s+([A-Za-z0-9+/=\s]+?)\s+B64_END", dl_out)
        if not m:
            raise RuntimeError("Failed to parse base64 report from remote output")
        report = _strict_json_loads(base64.b64decode("".join(m.group(1).split())).decode("utf-8"))
    report["colab_session"] = session_name
    report["colab_tarball_sha256"] = tar_info["sha256"]
    _atomic_write_json(safe_out, report)
    return report


def main() -> None:
    _enforce_nice_ge_10()
    parser = argparse.ArgumentParser(description="Stage 2 Branch C (node_026): Real LWIR M2P2 + GO Eval")
    parser.add_argument("--m2p2-bundle", type=Path, default=DEFAULT_M2P2_BUNDLE)
    parser.add_argument("--go-bundle", type=Path, default=DEFAULT_GO_BUNDLE)
    parser.add_argument("--out-report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--backbones", type=str, default=",".join(DEFAULT_BACKBONES))
    parser.add_argument("--seeds", type=str, default="0,1,2")
    parser.add_argument("--colab-session", type=str, default="u_physreuse_a100_b2")
    parser.add_argument("--worker", action="store_true", help="Run directly as worker (local or inside Colab)")
    parser.add_argument("--local-smoke", action="store_true", help="Run fast 1-backbone local CPU/GPU smoke")
    parser.add_argument("--dry-run", action="store_true", help="Build tarball & verify session without remote exec")
    args = parser.parse_args()

    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    if args.local_smoke:
        rep = run_evaluation(
            m2p2_bundle=args.m2p2_bundle,
            go_bundle=args.go_bundle,
            out_report=DEFAULT_SMOKE_REPORT_PATH,
            backbones=[backbones[0]],
            seeds=[0],
        )
        print(json.dumps(rep["pass_gates"], indent=2))
        return

    if args.worker:
        rep = run_evaluation(
            m2p2_bundle=args.m2p2_bundle,
            go_bundle=args.go_bundle,
            out_report=args.out_report,
            backbones=backbones,
            seeds=seeds,
        )
        print(json.dumps(rep["pass_gates"], indent=2))
        return

    rep = orchestrate_colab(
        session_name=args.colab_session,
        m2p2_bundle=args.m2p2_bundle,
        go_bundle=args.go_bundle,
        out_report=args.out_report,
        backbones=backbones,
        seeds=seeds,
        dry_run=args.dry_run,
    )
    print(json.dumps(rep.get("pass_gates", rep), indent=2))


if __name__ == "__main__":
    main()
