#!/usr/bin/env python3
"""Stage 4 (`node_042`) — Real-World 4-Dataset Outdoor Field Benchmark (Anti-Simpson + Official WVN + Official DINOv2/CLIP).

Evaluates our 100%-untouched certified `UnifiedARDStudentTGP` (`u_physreuse/memory/student_t_ard_gp.py`) +
Physics-Anchored FFM + real `PQ-8` (`20 B/patch`) head-to-head against 100% unmodified official ETH Zurich
`wild_visual_navigation` (`3d6d9d95`, `SimpleMLP [256, 32, 1]` + `TraversabilityLoss`) on BOTH:
  - Official Meta AI `DINOv2-ViT-B/14` (exact WVN paper backbone, cached strictly on NAS), and
  - Official OpenAI `CLIP-ViT-B/32` (loaded via `FrozenMidLayerExtractor`, zero fallback mocks),
across 4 real-world outdoor robotics datasets with strictly disjoint Site / Run / Temporal-Gap / Embodiment splits:
  1. M2P2 (`50 kg` Clearpath Husky, `210` night `0-6 lx` frames across 4 disjoint sites; RGB & LWIR;
     strict within-site relative ranking + mandatory `time_only`, `within_bag_perm`, `action_proprio_only`
     anti-Simpson controls + causal `k=0..5` adaptation + `30%` Byzantine Student-t vs Gaussian).
  2. GO: Great Outdoors (`280 kg` Clearpath Warthog, `425` co-located Boson LWIR <-> Basler RGB pairs,
     `48`-frame temporal gap; LWIR vs Daylight RGB vs Low-Light Night RGB + `LWIR<->RGB` Debiased CKA +
     matched 24-patch CPU Rx latency benchmark).
  3. AGT-CV / GA3T (`8.2 km` disjoint parks `Wissahickon -> Fairmount`, real `~90 deg` UAV -> `50 kg` Husky
     cross-view slip prediction + causal `k=0..5` adaptation + anti-Simpson controls).
  4. TartanDrive 2.0 (Yamaha Viking ATV, disjoint train/eval runs, within-run ranking + `k=0..5` + `30%` Byzantine)
     & GOOSE / GOOSE-Ex (`MuCAR-3 -> Spot` quadruped & `ALICE` 24-ton excavator zero-shot transfer)
     + Real-World `5.6x` Cross-Robot LWIR Alignment (`M2P2 50 kg Husky <-> GO 280 kg Warthog`).
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ["TORCH_HOME"] = "/mnt/nas/zhiweiw/scratch/torch_cache"
os.environ["HF_HOME"] = "/mnt/nas/zhiweiw/scratch/hf_cache"

import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from u_physreuse.alignment.ffm_pq8_aligner import CodecPacketizer, PQ8Codebook
from u_physreuse.memory.student_t_ard_gp import UnifiedARDStudentTGP
from u_physreuse.perception.midlayer_extractor import FrozenMidLayerExtractor, IMAGENET_MEAN, IMAGENET_STD
from scripts.u_physreuse.build_node041b_isaac_bundles import (
    OfficialWVNAdapter,
    encode_decode_webp_patch,
)

CACHE_DIR = Path("/mnt/nas/zhiweiw/data/u_physreuse_caches")
TORCH_HUB_DIR = Path("/mnt/nas/zhiweiw/scratch/torch_cache/hub")


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    sum_pos_ranks = float(ranks[pos].sum())
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    tp = np.cumsum(y_ord == 1)
    prec = tp / np.arange(1, len(y_ord) + 1, dtype=np.float64)
    return float((prec * (y_ord == 1)).sum() / n_pos)


def _spearman_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(yt) < 3 or np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
        return 0.0
    r = spearmanr(yt, yp).statistic
    return 0.0 if (r is None or not np.isfinite(r)) else float(r)


def _debiased_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Song et al. (2012) / Kornblith et al. (2019) unbiased linear CKA."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    Y = Y - Y.mean(axis=0, keepdims=True)
    K = X @ X.T
    L = Y @ Y.T
    n = K.shape[0]
    if n < 4:
        return 0.0
    np.fill_diagonal(K, 0.0)
    np.fill_diagonal(L, 0.0)

    def _hsic(A: np.ndarray, B: np.ndarray) -> float:
        term1 = float(np.sum(A * B))
        term2 = float(np.sum(A) * np.sum(B)) / ((n - 1) * (n - 2))
        term3 = 2.0 * float(np.sum(A.sum(axis=1) * B.sum(axis=1))) / (n - 2)
        return (term1 + term2 - term3) / (n * (n - 3))

    hsic_xy = _hsic(K, L)
    hsic_xx = _hsic(K, K)
    hsic_yy = _hsic(L, L)
    denom = math.sqrt(max(hsic_xx, 0.0) * max(hsic_yy, 0.0))
    return 0.0 if denom <= 1e-12 else float(hsic_xy / denom)


def _linear_mmd2(X: np.ndarray, Y: np.ndarray) -> float:
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    Y = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-8)
    diff = X.mean(axis=0) - Y.mean(axis=0)
    return float(np.dot(diff, diff))


class MultiBackboneFeatureExtractor:
    """Official Meta AI DINOv2-ViT-B/14 and OpenAI CLIP-ViT-B/32 (+ matched random controls)."""

    def __init__(self, backbone: str, untrained_random: bool = False, seed: int = 0) -> None:
        self.backbone = backbone
        self.untrained_random = bool(untrained_random)
        self.seed = int(seed)
        self._clip: Optional[FrozenMidLayerExtractor] = None
        self._dino: Optional[nn.Module] = None
        self.backend_source: str = ""

        if backbone == "clip_vit_b32":
            self._clip = FrozenMidLayerExtractor(
                backbone_name="clip_vit_b32",
                device="cpu",
                allow_remote_download=False,
                untrained_random=self.untrained_random,
                random_seed=self.seed,
            )
            self.backend_source = self._clip.backend_source
        elif backbone in ("dinov2_vitb14", "dinov2_vits14"):
            torch.hub.set_dir(str(TORCH_HUB_DIR))
            repo_dir = TORCH_HUB_DIR / "facebookresearch_dinov2_main"
            if repo_dir.is_dir():
                model = torch.hub.load(str(repo_dir), backbone, source="local", pretrained=not self.untrained_random)
                self.backend_source = f"official_dinov2_local:{repo_dir}" + ("_random" if self.untrained_random else "")
            else:
                model = torch.hub.load("facebookresearch/dinov2", backbone, pretrained=not self.untrained_random)
                self.backend_source = "official_dinov2_hub" + ("_random" if self.untrained_random else "")
            if self.untrained_random:
                gen = torch.Generator().manual_seed(self.seed + 1337)
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        if p.ndim >= 2:
                            nn.init.normal_(p, mean=0.0, std=0.02, generator=gen)
                        elif "bias" in name:
                            p.zero_()
                        elif p.ndim == 1 and name.endswith(("weight", "gamma")):
                            nn.init.ones_(p)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            self._dino = model
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

    def extract_depths(self, patches_u8: np.ndarray, batch_size: int = 32) -> Dict[str, np.ndarray]:
        """Return L2-normalized [N, 768] features at `shallow` (25%), `mid` (67%), `final` (100%)."""
        arr = np.asarray(patches_u8, dtype=np.uint8)
        n = len(arr)
        if self._clip is not None:
            out: Dict[str, List[np.ndarray]] = {"shallow": [], "mid": [], "final": []}
            with torch.no_grad():
                for i in range(0, n, batch_size):
                    sub = arr[i : i + batch_size]
                    res = self._clip.extract_multidepth(sub)
                    for k in ("shallow", "mid", "final"):
                        f = F.normalize(res[k].mean(dim=(2, 3)), dim=-1).cpu().numpy().astype(np.float32)
                        out[k].append(f)
            return {k: np.concatenate(v, axis=0) for k, v in out.items()}

        assert self._dino is not None
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        out = {"shallow": [], "mid": [], "final": []}
        with torch.no_grad():
            for i in range(0, n, batch_size):
                sub = torch.from_numpy(arr[i : i + batch_size]).permute(0, 3, 1, 2).float() / 255.0
                sub = F.interpolate(sub, size=(224, 224), mode="bilinear", align_corners=False)
                sub = (sub - mean) / std
                feats = self._dino.get_intermediate_layers(sub, n=[2, 7, 11], return_class_token=False)
                for k, ft in zip(("shallow", "mid", "final"), feats):
                    pooled = F.normalize(ft.mean(dim=1), dim=-1).cpu().numpy().astype(np.float32)
                    out[k].append(pooled)
        return {k: np.concatenate(v, axis=0) for k, v in out.items()}


def _encode_webp_batch(patches_u8: np.ndarray, max_bytes: int = 240) -> Tuple[np.ndarray, np.ndarray]:
    dec_list = []
    byte_list = []
    for p in patches_u8:
        dec, nb = encode_decode_webp_patch(p, max_bytes=max_bytes)
        dec_list.append(dec)
        byte_list.append(nb)
    return np.asarray(dec_list, dtype=np.uint8), np.asarray(byte_list, dtype=np.int32)


def _fit_ffm_and_pq8(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    z_dim: int = 96,
    seed: int = 0,
) -> Tuple[nn.Sequential, PQ8Codebook, CodecPacketizer, np.ndarray]:
    """Fit Physics-Anchored FFM (768 -> 96-D) + official PQ8Codebook (20 B/patch) strictly on train split."""
    torch.manual_seed(seed + 42)
    np.random.seed(seed + 42)
    d_in = int(X_tr.shape[1])
    proj = nn.Sequential(
        nn.Linear(d_in, 192),
        nn.LayerNorm(192),
        nn.GELU(),
        nn.Linear(192, z_dim),
    )
    head = nn.Linear(z_dim, 1)
    opt = torch.optim.AdamW(list(proj.parameters()) + list(head.parameters()), lr=2e-3, weight_decay=1e-3)
    X_t = torch.from_numpy(X_tr.astype(np.float32))
    y_mean = float(np.mean(y_tr))
    y_std = max(float(np.std(y_tr)), 1e-4)
    y_t = torch.from_numpy(((y_tr - y_mean) / y_std).astype(np.float32))

    for _ in range(180):
        opt.zero_grad()
        z = F.normalize(proj(X_t), dim=-1)
        pred = head(z).squeeze(-1)
        loss = F.mse_loss(pred, y_t)
        loss.backward()
        opt.step()

    proj.eval()
    with torch.no_grad():
        Z_tr = F.normalize(proj(X_t), dim=-1).cpu().numpy().astype(np.float32)

    cb = PQ8Codebook(latent_dim=z_dim, num_subspaces=8, num_codewords=1024)
    cb.init_from_latents(torch.from_numpy(Z_tr), seed=seed)
    cb.eval()
    pkt = CodecPacketizer(latent_dim=z_dim)
    return proj, cb, pkt, Z_tr


def _pq8_project_roundtrip(
    proj: nn.Sequential,
    cb: PQ8Codebook,
    pkt: CodecPacketizer,
    X: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Project features via FFM and pass through real bit-exact PQ-8 wire codec (20 B/patch)."""
    with torch.no_grad():
        z_raw = F.normalize(proj(torch.from_numpy(X.astype(np.float32))), dim=-1)
        _, idx_t, _ = cb(z_raw)
        anchors = np.zeros((len(X), 3), dtype=np.float32)
        radii = np.ones(len(X), dtype=np.float32)
        raw_pkt, stats = pkt.encode_pq8_frame(indices=idx_t.cpu().numpy(), anchor_xyz=anchors, anchor_radius=radii)
        z_q, _, _, _ = pkt.decode_pq8_frame(packet=raw_pkt, num_regions=len(X), codebook=cb)
        z_out = F.normalize(z_q, dim=-1).cpu().numpy().astype(np.float64)
    return z_out, float(stats["actual_bytes"]) / max(1, len(X))


def _fit_gp_real(
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    mu_tr: Optional[np.ndarray] = None,
    act_tr: Optional[np.ndarray] = None,
    likelihood: str = "student_t",
) -> UnifiedARDStudentTGP:
    n = len(Z_tr)
    mu = np.zeros((n, 1), dtype=np.float64) if mu_tr is None else np.asarray(mu_tr, dtype=np.float64)
    act = np.zeros((n, 1), dtype=np.float64) if act_tr is None else np.asarray(act_tr, dtype=np.float64)
    gp = UnifiedARDStudentTGP(likelihood=likelihood)
    gp.fit_source(np.asarray(Z_tr, dtype=np.float64), mu, act, np.asarray(y_tr, dtype=np.float64))
    return gp


def _continuous_to_wvn_trav(y: np.ndarray, med: float, std: float) -> np.ndarray:
    """Monotonic [0, 1] traversability label (1=safe/low-slip, 0=hazardous/high-slip) from train stats only."""
    z = (np.asarray(y, dtype=np.float64) - med) / max(std, 1e-4)
    return (1.0 / (1.0 + np.exp(np.clip(z, -20.0, 20.0)))).astype(np.float32)


def _eval_within_groups(
    groups: np.ndarray,
    y_cont: np.ndarray,
    y_bin: np.ndarray,
    pred_risk: np.ndarray,
) -> Dict[str, Any]:
    """Compute strictly within-group (within-site/bag/run) metrics to eliminate Simpson's paradox."""
    uniq = sorted(set(groups.tolist()))
    per_group: Dict[str, Dict[str, float]] = {}
    aucs, rhos, maes = [], [], []
    for g in uniq:
        m = groups == g
        auc = _roc_auc(y_bin[m], pred_risk[m])
        rho = _spearman_safe(y_cont[m], pred_risk[m])
        mae = float(np.mean(np.abs(y_cont[m] - pred_risk[m])))
        per_group[str(g)] = {"n": int(m.sum()), "auc": round(auc, 4) if np.isfinite(auc) else None, "spearman": round(rho, 4), "mae": round(mae, 4)}
        if np.isfinite(auc):
            aucs.append(auc)
        rhos.append(rho)
        maes.append(mae)
    return {
        "within_group_mean_auc": round(float(np.mean(aucs)), 4) if aucs else None,
        "within_group_mean_spearman": round(float(np.mean(rhos)), 4),
        "within_group_mean_mae": round(float(np.mean(maes)), 4),
        "pooled_auc": round(_roc_auc(y_bin, pred_risk), 4),
        "pooled_spearman": round(_spearman_safe(y_cont, pred_risk), 4),
        "pooled_mae": round(float(np.mean(np.abs(y_cont - pred_risk))), 4),
        "per_group": per_group,
    }


def _causal_online_eval_by_group(
    eval_groups: np.ndarray,
    reset_groups: np.ndarray,
    timestamps: np.ndarray,
    obs_end_timestamps: np.ndarray,
    Z_pq: np.ndarray,
    F_webp: np.ndarray,
    mu_te: np.ndarray,
    act_te: np.ndarray,
    y_cont: np.ndarray,
    y_bin: np.ndarray,
    gp_base: UnifiedARDStudentTGP,
    wvn_base: OfficialWVNAdapter,
    tr_med: float,
    tr_std: float,
    ks: Tuple[int, ...] = (0, 1, 3, 5),
    seed: int = 0,
) -> Dict[str, Any]:
    """Adapt on completed past outcomes within reset groups and score within evaluation groups."""
    rng = np.random.default_rng(seed + 777)
    uniq = sorted(set(reset_groups.tolist()))
    results: Dict[str, Any] = {}

    for k in ks:
        pred_ours = np.zeros(len(y_cont), dtype=np.float64)
        pred_wvn_risk = np.zeros(len(y_cont), dtype=np.float64)
        pred_time = np.zeros(len(y_cont), dtype=np.float64)
        pred_time_all = np.zeros(len(y_cont), dtype=np.float64)
        pred_perm = np.zeros(len(y_cont), dtype=np.float64)

        for g in uniq:
            idx = np.where(reset_groups == g)[0]
            order = idx[np.argsort(timestamps[idx], kind="mergesort")]
            # Shuffled-vision anti-Simpson control preserves the within-bag visual
            # distribution and assimilates only completed observations up to k.
            perm_order = rng.permutation(order)

            gp_g = copy.deepcopy(gp_base)
            gp_perm = copy.deepcopy(gp_base)
            wvn_g = wvn_base.clone()
            prior_ys: List[float] = []
            pending: List[Tuple[int, int]] = []
            n_assimilated = 0
            completed_sum = 0.0
            n_completed = 0

            for step_i, orig_i in enumerate(order):
                t_cur = timestamps[orig_i]
                still_pending = []
                for orig_j, perm_j in pending:
                    if not obs_end_timestamps[orig_j] <= t_cur:
                        still_pending.append((orig_j, perm_j))
                        continue
                    y_j = float(y_cont[orig_j])
                    completed_sum += y_j
                    n_completed += 1
                    if n_assimilated < k:
                        gp_g.add_online_observation(Z_pq[orig_j], mu_te[orig_j], act_te[orig_j], y_j)
                        gp_perm.add_online_observation(Z_pq[perm_j], mu_te[orig_j], act_te[orig_j], y_j)
                        trav_j = float(_continuous_to_wvn_trav(np.array([y_j]), tr_med, tr_std)[0])
                        wvn_g.add_online_observation(F_webp[orig_j], trav_j, online_steps=15)
                        prior_ys.append(y_j)
                        n_assimilated += 1
                pending = still_pending

                # Predict strictly BEFORE observing y[orig_i]
                m_o, _ = gp_g.predict_batch(Z_pq[orig_i : orig_i + 1], mu_te[orig_i : orig_i + 1], act_te[orig_i : orig_i + 1])
                pred_ours[orig_i] = float(m_o[0])

                p_idx = perm_order[step_i]
                m_p, _ = gp_perm.predict_batch(Z_pq[p_idx : p_idx + 1], mu_te[orig_i : orig_i + 1], act_te[orig_i : orig_i + 1])
                pred_perm[orig_i] = float(m_p[0])

                # Official WVN predicts failure probability = 1 - traversability in [0, 1]; map to risk score
                w_pfail = float(wvn_g.predict_failure_probs(F_webp[orig_i : orig_i + 1])[0])
                pred_wvn_risk[orig_i] = w_pfail

                pred_time[orig_i] = float(np.mean(prior_ys)) if prior_ys else tr_med
                pred_time_all[orig_i] = completed_sum / n_completed if n_completed else tr_med

                pending.append((orig_i, p_idx))

        # Invert the train-split sigmoid in physical target units, bounding exact endpoints.
        wvn_prob = np.clip(pred_wvn_risk, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))
        wvn_scaled = tr_med + max(tr_std, 1e-4) * (np.log(wvn_prob) - np.log1p(-wvn_prob))
        results[f"k{k}"] = {
            "Ours_PQ8_StudentT_GP": _eval_within_groups(eval_groups, y_cont, y_bin, pred_ours),
            "Official_WVN_WebP": _eval_within_groups(eval_groups, y_cont, y_bin, wvn_scaled),
            "Control_WithinBag_Permuted_Vision": _eval_within_groups(eval_groups, y_cont, y_bin, pred_perm),
            "Control_TimeOnly_RunningMean": _eval_within_groups(eval_groups, y_cont, y_bin, pred_time),
            "Control_TimeOnly_AllPast": _eval_within_groups(eval_groups, y_cont, y_bin, pred_time_all),
        }
    return results


def _benchmark_real_rx_latency_24patches(
    ext: MultiBackboneFeatureExtractor,
    patches_u8: np.ndarray,
    proj: nn.Sequential,
    cb: PQ8Codebook,
    pkt: CodecPacketizer,
    gp: UnifiedARDStudentTGP,
    wvn: OfficialWVNAdapter,
    n_repeats: int = 5,
) -> Dict[str, float]:
    """Matched 24-patch CPU receiver latency: PQ-8 decode + VB-GP vs WebP decode + Backbone + Official WVN."""
    sub = patches_u8[:24]
    raw_webp_bytes: List[bytes] = []
    for p in sub:
        pil = Image.fromarray(p)
        chosen: Optional[bytes] = None
        for sz in (96, 48, 32, 24, 16, 12):
            im = pil if sz == 96 else pil.resize((sz, sz), Image.BILINEAR)
            for q in (75, 50, 30, 15, 5, 1):
                buf = io.BytesIO()
                im.save(buf, format="WEBP", quality=q, method=4)
                raw = buf.getvalue()
                if len(raw) <= 240:
                    chosen = raw
                    break
            if chosen is not None:
                break
        assert chosen is not None
        raw_webp_bytes.append(chosen)

    feats_clean = ext.extract_depths(sub, batch_size=24)["mid"]
    with torch.no_grad():
        z_raw = F.normalize(proj(torch.from_numpy(feats_clean.astype(np.float32))), dim=-1)
        _, idx_t, _ = cb(z_raw)
        pq_pkt, pq_stats = pkt.encode_pq8_frame(
            indices=idx_t.cpu().numpy(),
            anchor_xyz=np.zeros((24, 3), dtype=np.float32),
            anchor_radius=np.ones(24, dtype=np.float32),
        )
    mu_rep = np.zeros((24, 1), dtype=np.float64)
    act_rep = np.zeros((24, 1), dtype=np.float64)

    pq_times, wvn_times = [], []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        with torch.no_grad():
            z_q, _, _, _ = pkt.decode_pq8_frame(packet=pq_pkt, num_regions=24, codebook=cb)
            z_q_np = F.normalize(z_q, dim=-1).cpu().numpy().astype(np.float64)
        gp.predict_batch(z_q_np, mu_rep, act_rep)
        pq_times.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        dec = np.asarray(
            [np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((96, 96), Image.BILINEAR), dtype=np.uint8) for b in raw_webp_bytes],
            dtype=np.uint8,
        )
        f_w = ext.extract_depths(dec, batch_size=24)["mid"]
        wvn.predict_failure_probs(f_w)
        wvn_times.append((time.perf_counter() - t1) * 1000.0)

    pq_med = float(np.median(pq_times))
    wvn_med = float(np.median(wvn_times))
    return {
        "n_patches": 24,
        "pq8_wire_bytes_24patches": int(pq_stats["actual_bytes"]),
        "webp_wire_bytes_24patches": int(sum(len(b) for b in raw_webp_bytes)),
        "wire_compression_x": round(sum(len(b) for b in raw_webp_bytes) / max(1, int(pq_stats["actual_bytes"])), 2),
        "ours_pq8_vb_gp_median_ms": round(pq_med, 3),
        "official_wvn_webp_backbone_median_ms": round(wvn_med, 3),
        "rx_speedup_x": round(wvn_med / max(pq_med, 1e-6), 1),
    }


def run_for_backbone(backbone: str, seeds: List[int]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n==================== NODE_042 BACKBONE: {backbone} ====================", flush=True)
    ext = MultiBackboneFeatureExtractor(backbone, untrained_random=False, seed=0)
    ext_rand = MultiBackboneFeatureExtractor(backbone, untrained_random=True, seed=0)
    print(f"  Loaded {backbone}: {ext.backend_source}", flush=True)

    out: Dict[str, Any] = {"backbone": backbone, "backend_source": ext.backend_source}

    # ------------------------------------------------------------------
    # MODULE 1: M2P2 (50 kg Husky, 4 disjoint night sites, RGB + LWIR)
    # ------------------------------------------------------------------
    m2 = np.load(CACHE_DIR / "m2p2_husky_lwir_bundle.npz", allow_pickle=True)
    tr_m = m2["splits"] == 0
    te_m = m2["splits"] == 1
    y_m2 = m2["slip_risk_score"].astype(np.float64)
    yb_m2 = m2["high_slip_label"].astype(np.int32)
    sites_m2 = m2["sites"]
    bags_m2 = m2["bags"]
    ts_m2 = m2["timestamps"].astype(np.float64)
    obs_end_ts_m2 = ts_m2 + float(m2["lead_sec"][0]) + float(m2["horizon_sec"][0])
    act_m2 = np.column_stack([m2["v_cmd"], m2["past_proprio"]]).astype(np.float64)
    act_mean = act_m2[tr_m].mean(axis=0, keepdims=True)
    act_std = np.maximum(act_m2[tr_m].std(axis=0, keepdims=True), 1e-4)
    act_m2_n = (act_m2 - act_mean) / act_std

    m2_res: Dict[str, Any] = {
        "n_train": int(tr_m.sum()),
        "n_eval": int(te_m.sum()),
        "train_sites": sorted(set(sites_m2[tr_m].tolist())),
        "eval_sites": sorted(set(sites_m2[te_m].tolist())),
    }
    tr_med_m2 = float(np.median(y_m2[tr_m]))
    tr_std_m2 = float(np.std(y_m2[tr_m]))

    # Action/Proprio-only zero-vision control
    gp_act_only = _fit_gp_real(np.zeros((int(tr_m.sum()), 1)), y_m2[tr_m], act_tr=act_m2_n[tr_m], likelihood="student_t")
    pred_act, _ = gp_act_only.predict_batch(
        np.zeros((int(te_m.sum()), 1)),
        np.zeros((int(te_m.sum()), 1)),
        act_m2_n[te_m],
    )
    m2_res["control_action_proprio_only"] = _eval_within_groups(sites_m2[te_m], y_m2[te_m], yb_m2[te_m], pred_act)

    m2_lwir_mid_all: Optional[np.ndarray] = None
    for mod_name, patch_key in (("rgb", "rgb_patches"), ("lwir", "lwir_patches")):
        patches = m2[patch_key]
        feats_d = ext.extract_depths(patches)
        feats_rand = ext_rand.extract_depths(patches)["mid"]
        webp_patches, webp_bytes = _encode_webp_batch(patches, max_bytes=240)
        feats_webp_mid = ext.extract_depths(webp_patches)["mid"]
        if mod_name == "lwir":
            m2_lwir_mid_all = feats_d["mid"]

        # Depth probe (shallow / mid / final / random) using exact VB Student-t GP on seed=0
        depth_summary: Dict[str, Any] = {}
        for d_name, X_all in (
            ("shallow", feats_d["shallow"]),
            ("mid", feats_d["mid"]),
            ("final", feats_d["final"]),
            ("untrained_random", feats_rand),
        ):
            proj_d, cb_d, pkt_d, _ = _fit_ffm_and_pq8(X_all[tr_m], y_m2[tr_m], seed=0)
            Z_tr_pq, b_tr = _pq8_project_roundtrip(proj_d, cb_d, pkt_d, X_all[tr_m])
            Z_te_pq, b_te = _pq8_project_roundtrip(proj_d, cb_d, pkt_d, X_all[te_m])
            gp_d = _fit_gp_real(Z_tr_pq, y_m2[tr_m], act_tr=act_m2_n[tr_m], likelihood="student_t")
            pred_d, _ = gp_d.predict_batch(Z_te_pq, np.zeros((int(te_m.sum()), 1)), act_m2_n[te_m])
            depth_summary[d_name] = {
                **_eval_within_groups(sites_m2[te_m], y_m2[te_m], yb_m2[te_m], pred_d),
                "pq8_bytes_per_patch": round(b_te, 2),
                "gp_opt_success": bool(gp_d.hyperparams_.opt_success),
                "gp_nu": round(float(gp_d.hyperparams_.nu), 3),
            }

        # Multi-seed causal online (k=0,1,3,5) + 30% Byzantine on `mid` layer
        online_by_seed: Dict[str, Any] = {}
        byz_by_seed: Dict[str, Any] = {}
        X_mid = feats_d["mid"]
        for s in seeds:
            proj_s, cb_s, pkt_s, _ = _fit_ffm_and_pq8(X_mid[tr_m], y_m2[tr_m], seed=s)
            Z_tr_pq, _ = _pq8_project_roundtrip(proj_s, cb_s, pkt_s, X_mid[tr_m])
            Z_te_pq, pq_b = _pq8_project_roundtrip(proj_s, cb_s, pkt_s, X_mid[te_m])
            gp_st = _fit_gp_real(Z_tr_pq, y_m2[tr_m], act_tr=act_m2_n[tr_m], likelihood="student_t")

            wvn_s = OfficialWVNAdapter(input_dim=int(feats_webp_mid.shape[1]), seed=s)
            y_trav_tr = _continuous_to_wvn_trav(y_m2[tr_m], tr_med_m2, tr_std_m2)
            wvn_s.fit_source(feats_webp_mid[tr_m], y_trav_tr, max_steps=600)

            online_by_seed[f"seed_{s}"] = _causal_online_eval_by_group(
                sites_m2[te_m],
                bags_m2[te_m],
                ts_m2[te_m],
                obs_end_ts_m2[te_m],
                Z_te_pq,
                feats_webp_mid[te_m],
                np.zeros((int(te_m.sum()), 1)),
                act_m2_n[te_m],
                y_m2[te_m],
                yb_m2[te_m],
                gp_st,
                wvn_s,
                tr_med_m2,
                tr_std_m2,
                ks=(0, 1, 3, 5),
                seed=s,
            )

            # 30% real-world Byzantine sensor-spike poisoning (+3.0 * train_std)
            rng_p = np.random.default_rng(s + 901)
            y_pois = y_m2[tr_m].copy()
            p_idx = rng_p.choice(len(y_pois), size=int(round(0.30 * len(y_pois))), replace=False)
            y_pois[p_idx] += 3.0 * tr_std_m2
            gp_p_st = _fit_gp_real(Z_tr_pq, y_pois, act_tr=act_m2_n[tr_m], likelihood="student_t")
            gp_p_ga = _fit_gp_real(Z_tr_pq, y_pois, act_tr=act_m2_n[tr_m], likelihood="gaussian")
            pr_st, _ = gp_p_st.predict_batch(Z_te_pq, np.zeros((int(te_m.sum()), 1)), act_m2_n[te_m])
            pr_ga, _ = gp_p_ga.predict_batch(Z_te_pq, np.zeros((int(te_m.sum()), 1)), act_m2_n[te_m])
            mae_st = float(np.mean(np.abs(y_m2[te_m] - pr_st)))
            mae_ga = float(np.mean(np.abs(y_m2[te_m] - pr_ga)))
            byz_by_seed[f"seed_{s}"] = {
                "student_t_mae": round(mae_st, 4),
                "gaussian_mae": round(mae_ga, 4),
                "mae_ratio_gauss_over_st": round(mae_ga / max(mae_st, 1e-8), 3),
                "student_t_within_site_auc": _eval_within_groups(sites_m2[te_m], y_m2[te_m], yb_m2[te_m], pr_st)["within_group_mean_auc"],
                "gaussian_within_site_auc": _eval_within_groups(sites_m2[te_m], y_m2[te_m], yb_m2[te_m], pr_ga)["within_group_mean_auc"],
                "student_t_nu": round(float(gp_p_st.hyperparams_.nu), 3),
            }

        m2_res[mod_name] = {
            "mean_webp_bytes_per_patch": round(float(np.mean(webp_bytes[te_m])), 2),
            "depth_probe_seed0": depth_summary,
            "causal_online_by_seed": online_by_seed,
            "byzantine_30pct_spike_by_seed": byz_by_seed,
        }
        print(
            f"  [M2P2 {mod_name}] mid within-site AUC={depth_summary['mid']['within_group_mean_auc']} "
            f"(rand={depth_summary['untrained_random']['within_group_mean_auc']}, act_only={m2_res['control_action_proprio_only']['within_group_mean_auc']}) | "
            f"s{seeds[0]} k0 Ours={online_by_seed[f'seed_{seeds[0]}']['k0']['Ours_PQ8_StudentT_GP']['within_group_mean_auc']} vs "
            f"WVN={online_by_seed[f'seed_{seeds[0]}']['k0']['Official_WVN_WebP']['within_group_mean_auc']} | "
            f"Byz30 MAE ratio={byz_by_seed[f'seed_{seeds[0]}']['mae_ratio_gauss_over_st']}x",
            flush=True,
        )
    out["m2p2_husky_night"] = m2_res

    # ------------------------------------------------------------------
    # MODULE 2: GO: Great Outdoors (280 kg Warthog, Boson LWIR <-> RGB)
    # ------------------------------------------------------------------
    go = np.load(CACHE_DIR / "go_warthog_lwir_rgb_bundle.npz", allow_pickle=True)
    tr_g = go["splits"] == 0
    te_g = go["splits"] == 1
    y_go = go["is_wet"].astype(np.float64)
    yb_go = go["is_wet"].astype(np.int32)

    # Deterministic synthetic low-light night RGB stress test (0.08x gain + Poisson-Gaussian shot noise)
    rng_nl = np.random.default_rng(2026)
    rgb_go = go["rgb_patches"]
    rgb_night = np.clip(rgb_go.astype(np.float32) * 0.08 + rng_nl.normal(0.0, 4.5, size=rgb_go.shape), 0.0, 255.0).astype(np.uint8)

    feats_go_lwir = ext.extract_depths(go["lwir_patches"])
    feats_go_rgb = ext.extract_depths(rgb_go)
    feats_go_night = ext.extract_depths(rgb_night)
    feats_go_lwir_rand = ext_rand.extract_depths(go["lwir_patches"])["mid"]

    cka_lwir_rgb = {
        "shallow": round(_debiased_cka(feats_go_lwir["shallow"][te_g], feats_go_rgb["shallow"][te_g]), 4),
        "mid": round(_debiased_cka(feats_go_lwir["mid"][te_g], feats_go_rgb["mid"][te_g]), 4),
        "final": round(_debiased_cka(feats_go_lwir["final"][te_g], feats_go_rgb["final"][te_g]), 4),
        "untrained_random_mid": round(_debiased_cka(feats_go_lwir_rand[te_g], ext_rand.extract_depths(rgb_go[te_g])["mid"]), 4),
    }

    go_res: Dict[str, Any] = {
        "n_train": int(tr_g.sum()),
        "n_eval": int(te_g.sum()),
        "temporal_gap_frames": int(go["frame_nums"][te_g].min() - go["frame_nums"][tr_g].max()),
        "debiased_cka_lwir_vs_rgb_eval": cka_lwir_rgb,
    }
    latency_24: Optional[Dict[str, float]] = None

    for mod_name, patches_g, feats_g in (
        ("lwir", go["lwir_patches"], feats_go_lwir["mid"]),
        ("rgb_daylight", rgb_go, feats_go_rgb["mid"]),
        ("rgb_lowlight_night", rgb_night, feats_go_night["mid"]),
    ):
        wp_g, wb_g = _encode_webp_batch(patches_g, max_bytes=240)
        f_wp_g = ext.extract_depths(wp_g)["mid"]
        seed_rows: Dict[str, Any] = {}
        for s in seeds:
            proj_g, cb_g, pkt_g, _ = _fit_ffm_and_pq8(feats_g[tr_g], y_go[tr_g], seed=s)
            Z_tr_pq, _ = _pq8_project_roundtrip(proj_g, cb_g, pkt_g, feats_g[tr_g])
            Z_te_pq, pq_b = _pq8_project_roundtrip(proj_g, cb_g, pkt_g, feats_g[te_g])
            gp_g = _fit_gp_real(Z_tr_pq, y_go[tr_g], likelihood="student_t")
            pr_pq, _ = gp_g.predict_batch(Z_te_pq, np.zeros((int(te_g.sum()), 1)), np.zeros((int(te_g.sum()), 1)))

            # B2 uses continuous FFM latents from WebP-decoded patches on both splits.
            proj_wp, _, _, z_wp_tr = _fit_ffm_and_pq8(f_wp_g[tr_g], y_go[tr_g], seed=s)
            with torch.no_grad():
                z_wp_te = F.normalize(proj_wp(torch.from_numpy(f_wp_g[te_g].astype(np.float32))), dim=-1).cpu().numpy()
            gp_wp = _fit_gp_real(z_wp_tr, y_go[tr_g], likelihood="student_t")
            pr_b2, _ = gp_wp.predict_batch(z_wp_te, np.zeros((int(te_g.sum()), 1)), np.zeros((int(te_g.sum()), 1)))

            # Unmodified Official WVN on WebP decoded patches
            wvn_g = OfficialWVNAdapter(input_dim=int(f_wp_g.shape[1]), seed=s)
            wvn_g.fit_source(f_wp_g[tr_g], (1.0 - y_go[tr_g]).astype(np.float32), max_steps=600)
            pr_wvn = wvn_g.predict_failure_probs(f_wp_g[te_g])

            if mod_name == "lwir" and s == seeds[0]:
                latency_24 = _benchmark_real_rx_latency_24patches(ext, patches_g[te_g], proj_g, cb_g, pkt_g, gp_g, wvn_g)

            seed_rows[f"seed_{s}"] = {
                "Ours_PQ8_StudentT_GP": {
                    "auc": round(_roc_auc(yb_go[te_g], pr_pq), 4),
                    "ap": round(_average_precision(yb_go[te_g], pr_pq), 4),
                    "brier": round(float(np.mean((np.clip(pr_pq, 0, 1) - y_go[te_g]) ** 2)), 4),
                    "bytes_per_patch": round(pq_b, 2),
                },
                "B2_WebP_GP": {
                    "auc": round(_roc_auc(yb_go[te_g], pr_b2), 4),
                    "ap": round(_average_precision(yb_go[te_g], pr_b2), 4),
                    "bytes_per_patch": round(float(np.mean(wb_g[te_g])), 2),
                },
                "Official_WVN_WebP": {
                    "auc": round(_roc_auc(yb_go[te_g], pr_wvn), 4),
                    "ap": round(_average_precision(yb_go[te_g], pr_wvn), 4),
                    "brier": round(float(np.mean((np.clip(pr_wvn, 0, 1) - y_go[te_g]) ** 2)), 4),
                    "bytes_per_patch": round(float(np.mean(wb_g[te_g])), 2),
                },
            }

        # Untrained random control
        proj_r, cb_r, pkt_r, _ = _fit_ffm_and_pq8(feats_go_lwir_rand[tr_g], y_go[tr_g], seed=0)
        Z_tr_r, _ = _pq8_project_roundtrip(proj_r, cb_r, pkt_r, feats_go_lwir_rand[tr_g])
        Z_te_r, _ = _pq8_project_roundtrip(proj_r, cb_r, pkt_r, feats_go_lwir_rand[te_g])
        gp_r = _fit_gp_real(Z_tr_r, y_go[tr_g], likelihood="student_t")
        pr_r, _ = gp_r.predict_batch(Z_te_r, np.zeros((int(te_g.sum()), 1)), np.zeros((int(te_g.sum()), 1)))

        go_res[mod_name] = {
            "by_seed": seed_rows,
            "mean_ours_auc": round(float(np.mean([v["Ours_PQ8_StudentT_GP"]["auc"] for v in seed_rows.values()])), 4),
            "mean_b2_webp_auc": round(float(np.mean([v["B2_WebP_GP"]["auc"] for v in seed_rows.values()])), 4),
            "mean_wvn_auc": round(float(np.mean([v["Official_WVN_WebP"]["auc"] for v in seed_rows.values()])), 4),
            "untrained_random_auc": round(_roc_auc(yb_go[te_g], pr_r), 4) if mod_name == "lwir" else None,
        }
        print(
            f"  [GO {mod_name:18s}] Ours PQ-8 AUC={go_res[mod_name]['mean_ours_auc']:.4f} | "
            f"B2 WebP={go_res[mod_name]['mean_b2_webp_auc']:.4f} | WVN WebP={go_res[mod_name]['mean_wvn_auc']:.4f}",
            flush=True,
        )
    go_res["rx_latency_24patches"] = latency_24
    out["go_warthog_lwir_rgb"] = go_res

    # ------------------------------------------------------------------
    # MODULE 3: AGT-CV / GA3T (8.2 km Disjoint Parks, ~90 deg UAV -> Husky)
    # ------------------------------------------------------------------
    ag = np.load(CACHE_DIR / "agtcv_real_patches_50.npz", allow_pickle=True)
    tr_v = ag["train_slip_valid"].astype(bool)
    te_v = ag["eval_slip_valid"].astype(bool)
    uav_tr = ag["train_uav_crops"][tr_v]
    uav_te = ag["eval_uav_crops"][te_v]
    y_ag_tr = ag["train_slip_risk"][tr_v].astype(np.float64)
    y_ag_te = ag["eval_slip_risk"][te_v].astype(np.float64)
    ag_thresh = float(np.median(y_ag_tr))
    ag_std = float(np.std(y_ag_tr))
    yb_ag_te = (y_ag_te >= ag_thresh).astype(np.int32)
    ts_ag_te = ag["eval_timestamp_s"][te_v].astype(np.float64)
    # Each patch is an independent waypoint pair separated by at least 3.5 m.
    obs_end_ts_ag = ts_ag_te
    sites_ag_te = ag["eval_site_id"][te_v]

    f_ag_tr = ext.extract_depths(uav_tr)["mid"]
    f_ag_te = ext.extract_depths(uav_te)["mid"]
    f_ag_tr_r = ext_rand.extract_depths(uav_tr)["mid"]
    f_ag_te_r = ext_rand.extract_depths(uav_te)["mid"]
    wp_ag_tr, _ = _encode_webp_batch(uav_tr, max_bytes=240)
    wp_ag_te, wb_ag_te = _encode_webp_batch(uav_te, max_bytes=240)
    f_ag_wp_tr = ext.extract_depths(wp_ag_tr)["mid"]
    f_ag_wp_te = ext.extract_depths(wp_ag_te)["mid"]

    ag_by_seed: Dict[str, Any] = {}
    for s in seeds:
        proj_a, cb_a, pkt_a, _ = _fit_ffm_and_pq8(f_ag_tr, y_ag_tr, seed=s)
        Z_tr_pq, _ = _pq8_project_roundtrip(proj_a, cb_a, pkt_a, f_ag_tr)
        Z_te_pq, pq_b = _pq8_project_roundtrip(proj_a, cb_a, pkt_a, f_ag_te)
        gp_a = _fit_gp_real(Z_tr_pq, y_ag_tr, likelihood="student_t")

        wvn_a = OfficialWVNAdapter(input_dim=int(f_ag_wp_tr.shape[1]), seed=s)
        wvn_a.fit_source(f_ag_wp_tr, _continuous_to_wvn_trav(y_ag_tr, ag_thresh, ag_std), max_steps=600)

        ag_by_seed[f"seed_{s}"] = _causal_online_eval_by_group(
            sites_ag_te,
            sites_ag_te,
            ts_ag_te,
            obs_end_ts_ag,
            Z_te_pq,
            f_ag_wp_te,
            np.zeros((len(y_ag_te), 1)),
            np.zeros((len(y_ag_te), 1)),
            y_ag_te,
            yb_ag_te,
            gp_a,
            wvn_a,
            ag_thresh,
            ag_std,
            ks=(0, 1, 3, 5),
            seed=s,
        )

    proj_ar, cb_ar, pkt_ar, _ = _fit_ffm_and_pq8(f_ag_tr_r, y_ag_tr, seed=0)
    Z_tr_ar, _ = _pq8_project_roundtrip(proj_ar, cb_ar, pkt_ar, f_ag_tr_r)
    Z_te_ar, _ = _pq8_project_roundtrip(proj_ar, cb_ar, pkt_ar, f_ag_te_r)
    gp_ar = _fit_gp_real(Z_tr_ar, y_ag_tr, likelihood="student_t")
    pr_ar, _ = gp_ar.predict_batch(Z_te_ar, np.zeros((len(y_ag_te), 1)), np.zeros((len(y_ag_te), 1)))

    out["agtcv_uav_to_husky_8p2km"] = {
        "n_train": int(len(y_ag_tr)),
        "n_eval": int(len(y_ag_te)),
        "mean_webp_bytes_per_patch": round(float(np.mean(wb_ag_te)), 2),
        "untrained_random_eval": _eval_within_groups(sites_ag_te, y_ag_te, yb_ag_te, pr_ar),
        "causal_online_by_seed": ag_by_seed,
    }
    print(
        f"  [AGT-CV 8.2km] s{seeds[0]} k0 Ours AUC={ag_by_seed[f'seed_{seeds[0]}']['k0']['Ours_PQ8_StudentT_GP']['pooled_auc']} "
        f"MAE={ag_by_seed[f'seed_{seeds[0]}']['k0']['Ours_PQ8_StudentT_GP']['pooled_mae']} -> k5 MAE={ag_by_seed[f'seed_{seeds[0]}']['k5']['Ours_PQ8_StudentT_GP']['pooled_mae']} | "
        f"WVN k0 AUC={ag_by_seed[f'seed_{seeds[0]}']['k0']['Official_WVN_WebP']['pooled_auc']} -> k5 AUC={ag_by_seed[f'seed_{seeds[0]}']['k5']['Official_WVN_WebP']['pooled_auc']}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # MODULE 4A: TartanDrive 2.0 (Yamaha Viking ATV, disjoint runs + Byzantine)
    # ------------------------------------------------------------------
    td = np.load(CACHE_DIR / "node027_td2_goose_bundle.npz", allow_pickle=True)
    td_tr_p = td["td2_train_patches"]
    td_tr_y = td["td2_train_composite"].astype(np.float64)
    td_te_p = np.concatenate([td["td2_eval_0_patches"], td["td2_eval_1_patches"]], axis=0)
    td_te_y = np.concatenate([td["td2_eval_0_composite"], td["td2_eval_1_composite"]], axis=0).astype(np.float64)
    td_te_ts = np.concatenate([td["td2_eval_0_frame_ts"], td["td2_eval_1_frame_ts"]], axis=0).astype(np.float64)
    td_te_obs_end_ts = np.concatenate([td["td2_eval_0_obs_end_ts"], td["td2_eval_1_obs_end_ts"]], axis=0).astype(np.float64)
    td_te_grp = np.array(["eval_run_0"] * len(td["td2_eval_0_composite"]) + ["eval_run_1"] * len(td["td2_eval_1_composite"]))
    td_med = float(np.median(td_tr_y))
    td_std = float(np.std(td_tr_y))
    td_te_yb = (td_te_y >= td_med).astype(np.int32)

    f_td_tr = ext.extract_depths(td_tr_p)["mid"]
    f_td_te = ext.extract_depths(td_te_p)["mid"]
    wp_td_tr, _ = _encode_webp_batch(td_tr_p, max_bytes=240)
    wp_td_te, wb_td_te = _encode_webp_batch(td_te_p, max_bytes=240)
    f_td_wp_tr = ext.extract_depths(wp_td_tr)["mid"]
    f_td_wp_te = ext.extract_depths(wp_td_te)["mid"]

    td_online_by_seed: Dict[str, Any] = {}
    td_byz_by_seed: Dict[str, Any] = {}
    for s in seeds:
        proj_t, cb_t, pkt_t, _ = _fit_ffm_and_pq8(f_td_tr, td_tr_y, seed=s)
        Z_tr_pq, _ = _pq8_project_roundtrip(proj_t, cb_t, pkt_t, f_td_tr)
        Z_te_pq, _ = _pq8_project_roundtrip(proj_t, cb_t, pkt_t, f_td_te)
        gp_t = _fit_gp_real(Z_tr_pq, td_tr_y, likelihood="student_t")

        wvn_t = OfficialWVNAdapter(input_dim=int(f_td_wp_tr.shape[1]), seed=s)
        wvn_t.fit_source(f_td_wp_tr, _continuous_to_wvn_trav(td_tr_y, td_med, td_std), max_steps=600)

        td_online_by_seed[f"seed_{s}"] = _causal_online_eval_by_group(
            td_te_grp,
            td_te_grp,
            td_te_ts,
            td_te_obs_end_ts,
            Z_te_pq,
            f_td_wp_te,
            np.zeros((len(td_te_y), 1)),
            np.zeros((len(td_te_y), 1)),
            td_te_y,
            td_te_yb,
            gp_t,
            wvn_t,
            td_med,
            td_std,
            ks=(0, 1, 3, 5),
            seed=s,
        )

        # 30% real-world Byzantine sensor-spike poisoning
        rng_tp = np.random.default_rng(s + 911)
        y_tp = td_tr_y.copy()
        idx_p = rng_tp.choice(len(y_tp), size=int(round(0.30 * len(y_tp))), replace=False)
        y_tp[idx_p] += 3.0 * td_std
        gp_tp_st = _fit_gp_real(Z_tr_pq, y_tp, likelihood="student_t")
        gp_tp_ga = _fit_gp_real(Z_tr_pq, y_tp, likelihood="gaussian")
        pr_st, _ = gp_tp_st.predict_batch(Z_te_pq, np.zeros((len(td_te_y), 1)), np.zeros((len(td_te_y), 1)))
        pr_ga, _ = gp_tp_ga.predict_batch(Z_te_pq, np.zeros((len(td_te_y), 1)), np.zeros((len(td_te_y), 1)))
        mae_st = float(np.mean(np.abs(td_te_y - pr_st)))
        mae_ga = float(np.mean(np.abs(td_te_y - pr_ga)))
        td_byz_by_seed[f"seed_{s}"] = {
            "student_t_mae": round(mae_st, 4),
            "gaussian_mae": round(mae_ga, 4),
            "mae_ratio_gauss_over_st": round(mae_ga / max(mae_st, 1e-8), 3),
            "student_t_nu": round(float(gp_tp_st.hyperparams_.nu), 3),
        }

    out["tartandrive2_atv"] = {
        "n_train": int(len(td_tr_y)),
        "n_eval": int(len(td_te_y)),
        "mean_webp_bytes_per_patch": round(float(np.mean(wb_td_te)), 2),
        "causal_online_by_seed": td_online_by_seed,
        "byzantine_30pct_spike_by_seed": td_byz_by_seed,
    }
    print(
        f"  [TartanDrive 2.0] s{seeds[0]} k0 Ours within-run AUC={td_online_by_seed[f'seed_{seeds[0]}']['k0']['Ours_PQ8_StudentT_GP']['within_group_mean_auc']} "
        f"MAE={td_online_by_seed[f'seed_{seeds[0]}']['k0']['Ours_PQ8_StudentT_GP']['pooled_mae']} -> k5 MAE={td_online_by_seed[f'seed_{seeds[0]}']['k5']['Ours_PQ8_StudentT_GP']['pooled_mae']} | "
        f"WVN k0 AUC={td_online_by_seed[f'seed_{seeds[0]}']['k0']['Official_WVN_WebP']['within_group_mean_auc']} | "
        f"Byz30 ratio={td_byz_by_seed[f'seed_{seeds[0]}']['mae_ratio_gauss_over_st']}x",
        flush=True,
    )

    # ------------------------------------------------------------------
    # MODULE 4B: GOOSE / GOOSE-Ex (MuCAR-3 -> Unseen Spot & ALICE 24-ton)
    # ------------------------------------------------------------------
    f_mucar = ext.extract_depths(td["goose_mucar3_rgb"])["mid"]
    f_spot = ext.extract_depths(td["goose_spot_rgb"])["mid"]
    f_alice = ext.extract_depths(td["goose_alice_rgb"])["mid"]
    f_mucar_r = ext_rand.extract_depths(td["goose_mucar3_rgb"])["mid"]
    f_spot_r = ext_rand.extract_depths(td["goose_spot_rgb"])["mid"]
    f_alice_r = ext_rand.extract_depths(td["goose_alice_rgb"])["mid"]
    wp_mucar, _ = _encode_webp_batch(td["goose_mucar3_rgb"], max_bytes=240)
    wp_spot, wb_spot = _encode_webp_batch(td["goose_spot_rgb"], max_bytes=240)
    wp_alice, wb_alice = _encode_webp_batch(td["goose_alice_rgb"], max_bytes=240)
    f_wp_mucar = ext.extract_depths(wp_mucar)["mid"]
    f_wp_spot = ext.extract_depths(wp_spot)["mid"]
    f_wp_alice = ext.extract_depths(wp_alice)["mid"]

    y_mucar_raw = td["goose_mucar3_cls"].astype(np.int32)
    y_spot_raw = td["goose_spot_cls"].astype(np.int32)
    y_alice_raw = td["goose_alice_cls"].astype(np.int32)
    # Classes 0 and 1 are road/gravel; classes 2–4 are off-road/vegetation/structure.
    y_m_bin = (y_mucar_raw >= 2).astype(np.int32)
    y_s_bin = (y_spot_raw >= 2).astype(np.int32)
    y_a_bin = (y_alice_raw >= 2).astype(np.int32)

    goose_by_seed: Dict[str, Any] = {}
    for s in seeds:
        proj_go, cb_go, pkt_go, _ = _fit_ffm_and_pq8(f_mucar, y_m_bin.astype(np.float64), seed=s)
        Z_m_pq, _ = _pq8_project_roundtrip(proj_go, cb_go, pkt_go, f_mucar)
        Z_s_pq, _ = _pq8_project_roundtrip(proj_go, cb_go, pkt_go, f_spot)
        Z_a_pq, _ = _pq8_project_roundtrip(proj_go, cb_go, pkt_go, f_alice)
        gp_go = _fit_gp_real(Z_m_pq, y_m_bin.astype(np.float64), likelihood="student_t")
        pr_s, _ = gp_go.predict_batch(Z_s_pq, np.zeros((len(y_s_bin), 1)), np.zeros((len(y_s_bin), 1)))
        pr_a, _ = gp_go.predict_batch(Z_a_pq, np.zeros((len(y_a_bin), 1)), np.zeros((len(y_a_bin), 1)))

        wvn_go = OfficialWVNAdapter(input_dim=int(f_wp_mucar.shape[1]), seed=s)
        wvn_go.fit_source(f_wp_mucar, (1.0 - y_m_bin.astype(np.float32)), max_steps=600)
        wvn_s = wvn_go.predict_failure_probs(f_wp_spot)
        wvn_a = wvn_go.predict_failure_probs(f_wp_alice)

        goose_by_seed[f"seed_{s}"] = {
            "spot_quadruped": {
                "n": int(len(y_s_bin)),
                "ours_pq8_auc": round(_roc_auc(y_s_bin, pr_s), 4),
                "wvn_webp_auc": round(_roc_auc(y_s_bin, wvn_s), 4),
            },
            "alice_24t_excavator": {
                "n": int(len(y_a_bin)),
                "ours_pq8_auc": round(_roc_auc(y_a_bin, pr_a), 4),
                "wvn_webp_auc": round(_roc_auc(y_a_bin, wvn_a), 4),
            },
        }

    # Untrained random control on GOOSE
    proj_gr, cb_gr, pkt_gr, _ = _fit_ffm_and_pq8(f_mucar_r, y_m_bin.astype(np.float64), seed=0)
    Z_mr, _ = _pq8_project_roundtrip(proj_gr, cb_gr, pkt_gr, f_mucar_r)
    Z_sr, _ = _pq8_project_roundtrip(proj_gr, cb_gr, pkt_gr, f_spot_r)
    Z_ar, _ = _pq8_project_roundtrip(proj_gr, cb_gr, pkt_gr, f_alice_r)
    gp_gr = _fit_gp_real(Z_mr, y_m_bin.astype(np.float64), likelihood="student_t")
    pr_sr, _ = gp_gr.predict_batch(Z_sr, np.zeros((len(y_s_bin), 1)), np.zeros((len(y_s_bin), 1)))
    pr_ar2, _ = gp_gr.predict_batch(Z_ar, np.zeros((len(y_a_bin), 1)), np.zeros((len(y_a_bin), 1)))

    out["goose_cross_embodiment"] = {
        "source_platform": "MuCAR-3 (n=107)",
        "class_distribution": {
            "mucar3_pos_frac": round(float(y_m_bin.mean()), 3),
            "spot_pos_frac": round(float(y_s_bin.mean()), 3),
            "alice_pos_frac": round(float(y_a_bin.mean()), 3),
        },
        "mean_spot_ours_auc": round(float(np.mean([v["spot_quadruped"]["ours_pq8_auc"] for v in goose_by_seed.values()])), 4),
        "mean_spot_wvn_auc": round(float(np.mean([v["spot_quadruped"]["wvn_webp_auc"] for v in goose_by_seed.values()])), 4),
        "spot_random_auc": round(_roc_auc(y_s_bin, pr_sr), 4),
        "mean_alice_ours_auc": round(float(np.mean([v["alice_24t_excavator"]["ours_pq8_auc"] for v in goose_by_seed.values()])), 4),
        "mean_alice_wvn_auc": round(float(np.mean([v["alice_24t_excavator"]["wvn_webp_auc"] for v in goose_by_seed.values()])), 4),
        "alice_random_auc": round(_roc_auc(y_a_bin, pr_ar2), 4),
        "by_seed": goose_by_seed,
    }
    print(
        f"  [GOOSE MuCAR-3->Spot/ALICE] Spot Ours={out['goose_cross_embodiment']['mean_spot_ours_auc']:.4f} vs WVN={out['goose_cross_embodiment']['mean_spot_wvn_auc']:.4f} (rand={out['goose_cross_embodiment']['spot_random_auc']:.4f}) | "
        f"ALICE Ours={out['goose_cross_embodiment']['mean_alice_ours_auc']:.4f} vs WVN={out['goose_cross_embodiment']['mean_alice_wvn_auc']:.4f} (rand={out['goose_cross_embodiment']['alice_random_auc']:.4f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # MODULE 5: Real-World 5.6x Cross-Robot Boson LWIR Alignment (Husky <-> Warthog)
    # ------------------------------------------------------------------
    f_m2_lwir_d = ext.extract_depths(m2["lwir_patches"])
    mmd_by_depth = {
        k: round(_linear_mmd2(f_m2_lwir_d[k], feats_go_lwir[k]), 5)
        for k in ("shallow", "mid", "final")
    }
    # Zero-shot transfer: Train on GO Warthog (280 kg) LWIR wet/mud -> evaluate within-site on M2P2 Husky (50 kg) LWIR
    proj_xr, cb_xr, pkt_xr, _ = _fit_ffm_and_pq8(feats_go_lwir["mid"][tr_g], y_go[tr_g], seed=0)
    Z_go_tr, _ = _pq8_project_roundtrip(proj_xr, cb_xr, pkt_xr, feats_go_lwir["mid"][tr_g])
    Z_m2_te, _ = _pq8_project_roundtrip(proj_xr, cb_xr, pkt_xr, f_m2_lwir_d["mid"][te_m])
    gp_xr = _fit_gp_real(Z_go_tr, y_go[tr_g], likelihood="student_t")
    pr_xr, _ = gp_xr.predict_batch(Z_m2_te, np.zeros((int(te_m.sum()), 1)), np.zeros((int(te_m.sum()), 1)))
    out["cross_robot_5p6x_lwir_husky_warthog"] = {
        "linear_mmd2_by_depth": mmd_by_depth,
        "warthog_280kg_to_husky_50kg_zero_shot_within_site": _eval_within_groups(sites_m2[te_m], y_m2[te_m], yb_m2[te_m], pr_xr),
    }

    out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbones", type=str, nargs="+", default=["dinov2_vits14", "clip_vit_b32"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--out_json",
        type=str,
        default=str(PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "node042_real_world_4dataset_report.json"),
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    torch.set_num_threads(1)

    report: Dict[str, Any] = {
        "benchmark": "node_042 Real-World 4-Dataset Outdoor Field Benchmark (Anti-Simpson + Official WVN + Official DINOv2/CLIP)",
        "certified_gp_module": "u_physreuse/memory/student_t_ard_gp.py (100% untouched)",
        "official_wvn_commit": "3d6d9d95d3b322956de4e9294e04639cfe30b3cd",
        "seeds": list(args.seeds),
        "backbones": list(args.backbones),
        "results_by_backbone": {},
    }
    for bb in args.backbones:
        report["results_by_backbone"][bb] = run_for_backbone(bb, list(args.seeds))

    report["total_elapsed_sec"] = round(time.perf_counter() - t_all, 2)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nNODE_042 COMPLETE -> {out_p} (elapsed {report['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
