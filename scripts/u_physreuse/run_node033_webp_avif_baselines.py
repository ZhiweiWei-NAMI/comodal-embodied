#!/usr/bin/env python3
"""Round-1 (R1) Strong Modern Codec Baselines (`node_033_webp_avif_strong_codec_baselines`).

Evaluates modern image codecs (JPEG, WebP, AVIF) against U-PhysReuse (`PQ-4/8/16`)
under two 100% apples-to-apples protocols:

  - PART A (Offline Equal-Byte Rate-Distortion & Receiver-Compute Pareto, extending `node_016`):
    * Budgets: `[1000, 1500, 2000, 7000, 10000, 20000, 50000]` bytes per 2x4 8-crop equal-FOV
      run-isolated mosaic (`192x384x3`, zero cross-run or train/eval leakage).
    * Codecs: `jpeg` (`optimize=True`), `webp` (`method=4`), `avif` (`speed=6`).
    * Modalities: both `rgb` (`roi_crop`) and `lwir` (`lwir_rgb_crop`, fixed-ref 295.15 K).
    * Receiver Protocol A1 (`lightweight_cnn_probe`): exact `node_016` `_FusedJPEGReceiverProbe`
      reporting `arm2_true_acc`, `arm3_mismatch_acc`, and `delta_causal_pp`.
    * Receiver Protocol A2 (`decode_then_clip_mid`): ultra-strong anti-strawman receiver passing
      decoded crops through local frozen `CLIP-ViT-B/32` (`depth_band="mid"`, `1536-D` mean+std)
      and scoring via exact `_score_gate3_from_sender_latents`, plus fair encode/decode/CLIP timing
      vs CPU `PQ-8` / `PQ-16` pack+unpack+codebook-lookup latency.

  - PART B (Closed-Loop 200 Hz MuJoCo + Chrono SCM + Gilbert-Elliott Burst Stress, extending `node_024`):
    * 5 seeds `[0..4]` x 4 burst lengths `[1, 3, 5, 10]` x 3 embodiments x 5 methods:
      `jpeg_wvn_1500b_uav_lwir`, `webp_wvn_1500b_uav_lwir`, `avif_wvn_1500b_uav_lwir` (1-MTU),
      `webp_wvn_50kb_uav_lwir`, `avif_wvn_50kb_uav_lwir` (multi-MTU over 1,500 B / 60 kbps RF link).
    * Codec-specific WVN priors fitted strictly on disjoint `site_000..003` tiles, eval strictly on
      held-out `site_004` (`AerialNadirImageObserver`), identical Markov `ch_seed` / `obs_seed` as `node_024`.
    * RF delivery uses `comm_latency_ms = 400.0` ms, matched to `node_024`.
      Measured 2-lane CPU codec roundtrip (rate-control encode + decode) is reported separately.

Guardrails:
  - All temp/cache/output paths strictly under `/mnt/nas/zhiweiw/` (zero writes to `/`).
  - `os.nice(0) >= 10` enforced, `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1`, `torch.set_num_threads(1)`.
  - Atomic tmp+replace writes with `json.dumps(..., allow_nan=False, indent=2)`.
"""

from __future__ import annotations

import os

_NAS_ROOT = "/mnt/nas/zhiweiw"
_SCRATCH_ROOT = f"{_NAS_ROOT}/scratch"
os.environ["TMPDIR"] = f"{_SCRATCH_ROOT}/tmp"
os.environ["TEMP"] = f"{_SCRATCH_ROOT}/tmp"
os.environ["TMP"] = f"{_SCRATCH_ROOT}/tmp"
os.environ["HF_HOME"] = f"{_SCRATCH_ROOT}/hf_cache"
os.environ["HF_HUB_CACHE"] = f"{_SCRATCH_ROOT}/hf_cache/hub"
os.environ["HUGGINGFACE_HUB_CACHE"] = f"{_SCRATCH_ROOT}/hf_cache/hub"
os.environ["TORCH_HOME"] = f"{_SCRATCH_ROOT}/torch_cache"
os.environ["TIMM_CACHE_DIR"] = f"{_SCRATCH_ROOT}/timm_cache"
os.environ["OPENCLIP_CACHE_DIR"] = f"{_SCRATCH_ROOT}/openclip_cache"
os.environ["MPLCONFIGDIR"] = f"{_SCRATCH_ROOT}/mpl_cache"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

for _d in (
    f"{_SCRATCH_ROOT}/tmp",
    f"{_SCRATCH_ROOT}/hf_cache/hub",
    f"{_SCRATCH_ROOT}/torch_cache",
    f"{_SCRATCH_ROOT}/timm_cache",
    f"{_SCRATCH_ROOT}/openclip_cache",
    f"{_SCRATCH_ROOT}/mpl_cache",
):
    os.makedirs(_d, exist_ok=True)

import argparse
import ast
import hashlib
import io
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco  # type: ignore
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, features as pil_features
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_U_DIR = PROJECT_ROOT / "scripts" / "u_physreuse"
if str(SCRIPTS_U_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_U_DIR))

from scripts.u_physreuse import run_branch_b_strong_baselines as branch_b_base
from scripts.u_physreuse import run_closed_loop_benchmark as base_bench
from scripts.u_physreuse import run_node024_gilbert_elliott_stress as node024
from scripts.u_physreuse import run_phase1_gates as p1_runner
from u_physreuse.alignment.ffm_pq8_aligner import (
    PQ8Codebook,
    StandardFeatureBatch,
    pack_anchor_metadata,
    unpack_anchor_metadata,
)
from u_physreuse.data.dataset_loader import project_world_point_to_image
from u_physreuse.eval.gilbert_elliott_channel import (
    GilbertElliottChannelBuffer,
    GilbertElliottConfig,
)
from u_physreuse.eval.go_no_go_gates import (
    _FusedJPEGReceiverProbe,
    _ReceiverDecisionHead,
    _compute_per_scene_mean_comm,
    _find_same_semantic_opposite_physics_cohort,
    _strict_pair_sender_receiver,
    derive_hazard_labels,
    verify_leak_free_split,
)
from u_physreuse.eval.live_vision_pq_bridge import AerialNadirImageObserver
from u_physreuse.memory.proprio_dynamics import load_embodiment_mu_16d
from u_physreuse.perception.midlayer_extractor import (
    CameraExtrinsicsIntrinsics,
    FrozenMidLayerExtractor,
)
from u_physreuse.sim.mujoco_traps_builder import CrossUmweltMuJoCoEnv
from u_physreuse.sim.universal_scene import (
    UniversalSceneSpec,
    build_default_cross_umwelt_scene,
)

NAS_ROOT = Path(_NAS_ROOT).resolve()
DEFAULT_PHASE1_CACHE = NAS_ROOT / "data" / "u_physreuse_caches" / "phase1_clip_lwir_cache.npz"
DEFAULT_FRAMES_DIR = NAS_ROOT / "data" / "u_physreuse_caches" / "phase1_multiview_frames"
DEFAULT_LOCAL_CLIP_DIR = Path("/mnt/nas/jmao913/EmbodiedSwarm_Research/models/openai-clip-vit-base-patch32")
DEFAULT_NODE016_REPORT = PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "phase1_pareto_ablation_a100.json"
DEFAULT_NODE024_REPORT = PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "node024_gilbert_elliott_burst_report.json"
DEFAULT_SHARD_DIR = NAS_ROOT / "scratch" / "node033_shards"
DEFAULT_PART_A_OUT = DEFAULT_SHARD_DIR / "part_a_results.json"
DEFAULT_WVN_PRIOR_DIR = NAS_ROOT / "data" / "u_physreuse_caches" / "node033_wvn_priors"
DEFAULT_REPORT_JSON = PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "node033_webp_avif_baselines.json"
DEFAULT_REPORT_MD = PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "node033_webp_avif_baselines.md"
DEFAULT_SMOKE_DIR = NAS_ROOT / "scratch" / "node033_smoke"

DEFAULT_PART_A_BUDGETS_BYTES: Tuple[int, ...] = (1000, 1500, 2000, 7000, 10000, 20000, 50000)
DEFAULT_PART_A_CODECS: Tuple[str, ...] = ("jpeg", "webp", "avif")
DEFAULT_PART_A_MODALITIES: Tuple[str, ...] = ("rgb", "lwir")
DEFAULT_PART_A_SEEDS: Tuple[int, ...] = (0, 1, 2)

DEFAULT_PART_B_SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4)
DEFAULT_PART_B_BURST_LENGTHS: Tuple[int, ...] = (1, 3, 5, 10)
DEFAULT_PART_B_EMBODIMENTS: Tuple[str, ...] = node024.PHASE3_EMBODIMENTS
DEFAULT_PART_B_METHODS: Tuple[str, ...] = (
    "jpeg_wvn_1500b_uav_lwir",
    "webp_wvn_1500b_uav_lwir",
    "avif_wvn_1500b_uav_lwir",
    "webp_wvn_50kb_uav_lwir",
    "avif_wvn_50kb_uav_lwir",
)

PART_B_METHOD_SPECS: Dict[str, Tuple[str, int, bool]] = {
    "jpeg_wvn_1500b_uav_lwir": ("jpeg", 1500, True),
    "webp_wvn_1500b_uav_lwir": ("webp", 1500, True),
    "avif_wvn_1500b_uav_lwir": ("avif", 1500, True),
    "webp_wvn_50kb_uav_lwir": ("webp", 50000, True),
    "avif_wvn_50kb_uav_lwir": ("avif", 50000, True),
}

_FORBIDDEN_GT_ATTRS: Tuple[str, ...] = (
    "surface_mu",
    "bending_stiffness_n_per_m",
    "moisture_fraction",
    "is_hazardous_for_wheel",
    "is_hazardous_for_leg",
    "drift_triggered",
)


# ---------------------------------------------------------------------------
# Guardrails, Atomic I/O & Audit Helpers
# ---------------------------------------------------------------------------

def _enforce_nice_ge_10() -> int:
    cur = int(os.nice(0))
    if cur < 10:
        cur = int(os.nice(10 - cur))
    final = int(os.nice(0))
    if final < 10:
        raise RuntimeError(f"Failed to enforce os.nice >= 10 (got {final})")
    return final


def _require_nas_path(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(NAS_ROOT)
    except ValueError as exc:
        raise ValueError(f"Refusing non-NAS path (zero / writes policy): {resolved}") from exc
    return resolved


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _strict_json_loads(raw_text: str) -> Any:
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


def _atomic_write_text(path: Path, text: str) -> None:
    safe = _require_nas_path(path)
    safe.parent.mkdir(parents=True, exist_ok=True)
    tmp = safe.with_name(f".{safe.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, safe)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _assert_zero_gt_reads_in_script() -> None:
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_GT_ATTRS:
            hits.append(f"L{node.lineno}:.{node.attr}")
    if hits:
        raise RuntimeError(f"AST anti-cheating violation in {src_path.name}: {hits}")


def _agg_mean_std(vals: Sequence[float], ddof: int = 0) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0}
    eff_ddof = ddof if arr.size > ddof else 0
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=eff_ddof)), 4),
    }


def _bootstrap_ci95(values: Sequence[float], n_boot: int = 2000, seed: int = 2026) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    if arr.size == 1 or float(np.std(arr)) < 1e-12:
        v = round(float(arr[0]), 2)
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2)


def _wilson_ci95_pct(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score 95% confidence interval (in %) for k/n binomial trials."""
    if n <= 0:
        return 0.0, 0.0
    kk = max(0, min(int(k), int(n)))
    nn = float(n)
    p = kk / nn
    z2 = z * z
    denom = 1.0 + z2 / nn
    center = (p + z2 / (2.0 * nn)) / denom
    half = (z / denom) * math.sqrt(max(0.0, p * (1.0 - p) / nn + z2 / (4.0 * nn * nn)))
    return round(max(0.0, 100.0 * (center - half)), 2), round(min(100.0, 100.0 * (center + half)), 2)


# ---------------------------------------------------------------------------
# Unified Equal-Byte Image Codec (JPEG / WebP / AVIF)
# ---------------------------------------------------------------------------

@dataclass
class CodecCompressResult:
    codec: str
    compressed_bytes: bytes
    byte_count: int
    target_max_bytes: int
    quality_used: int
    scale_used: float
    decoded_rgb: np.ndarray
    rate_control_search_ms: float
    single_shot_encode_ms: float
    decode_ms: float


class EqualByteImageCodec:
    """Strict <= max_bytes encoder/decoder for `jpeg`, `webp`, and `avif` with fair timing."""

    def __init__(self, codec: str, avif_speed: int = 6, webp_method: int = 4) -> None:
        self.codec = str(codec).lower().strip()
        if self.codec not in ("jpeg", "webp", "avif"):
            raise ValueError(f"Unsupported codec {codec!r}; expected one of jpeg/webp/avif")
        if self.codec == "webp" and not pil_features.check("webp"):
            raise RuntimeError("Pillow WebP support is unavailable in this environment")
        if self.codec == "avif" and not pil_features.check("avif"):
            raise RuntimeError("Pillow AVIF support is unavailable in this environment")
        self.avif_speed = int(avif_speed)
        self.webp_method = int(webp_method)
        self.min_quality = 5 if self.codec == "jpeg" else 1
        self.max_quality = 95

    @staticmethod
    def to_pil(image: np.ndarray) -> Image.Image:
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                scale = 255.0 if (arr.size > 0 and float(np.nanmax(arr)) <= 1.0) else 1.0
                arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        return Image.fromarray(arr[:, :, :3], mode="RGB")

    def encode_pil(self, pil_img: Image.Image, quality: int) -> bytes:
        buf = io.BytesIO()
        q = int(quality)
        if self.codec == "jpeg":
            pil_img.save(buf, format="JPEG", quality=q, optimize=True)
        elif self.codec == "webp":
            pil_img.save(buf, format="WEBP", quality=q, method=self.webp_method)
        else:
            pil_img.save(buf, format="AVIF", quality=q, speed=self.avif_speed)
        return buf.getvalue()

    def decode_bytes(self, raw_bytes: bytes, target_hw: Tuple[int, int]) -> Tuple[np.ndarray, float]:
        th, tw = int(target_hw[0]), int(target_hw[1])
        t0 = time.perf_counter()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            dec = im.convert("RGB")
            if dec.size != (tw, th):
                dec = dec.resize((tw, th), Image.Resampling.BILINEAR)
            arr = np.asarray(dec, dtype=np.uint8)
        dec_ms = (time.perf_counter() - t0) * 1000.0
        return arr, float(dec_ms)

    def compress_to_budget(self, image: np.ndarray, max_bytes: int) -> CodecCompressResult:
        orig_pil = self.to_pil(image)
        orig_w, orig_h = orig_pil.size
        scale = 1.0
        t_search0 = time.perf_counter()

        while scale >= 0.10:
            if scale < 1.0:
                nw = max(8, int(round(orig_w * scale)))
                nh = max(8, int(round(orig_h * scale)))
                cand_pil = orig_pil.resize((nw, nh), Image.Resampling.BILINEAR)
            else:
                cand_pil = orig_pil

            min_bytes = self.encode_pil(cand_pil, self.min_quality)
            if len(min_bytes) > max_bytes:
                scale *= 0.78
                continue

            lo, hi = self.min_quality, self.max_quality
            best_q = self.min_quality
            best_bytes = min_bytes
            while lo <= hi:
                mid = (lo + hi) // 2
                raw = self.encode_pil(cand_pil, mid)
                if len(raw) <= max_bytes:
                    best_q = mid
                    best_bytes = raw
                    lo = mid + 1
                else:
                    hi = mid - 1

            rate_control_search_ms = (time.perf_counter() - t_search0) * 1000.0

            # Measure single-shot encode at the selected (scale, quality) so codecs are not penalized for search
            t_enc0 = time.perf_counter()
            single_bytes = self.encode_pil(cand_pil, best_q)
            single_shot_encode_ms = (time.perf_counter() - t_enc0) * 1000.0

            dec_np, decode_ms = self.decode_bytes(best_bytes, (orig_h, orig_w))
            if len(best_bytes) > max_bytes or len(single_bytes) > max_bytes:
                raise AssertionError(
                    f"{self.codec} exceeded strict budget: {len(best_bytes)} / {len(single_bytes)} > {max_bytes}"
                )
            return CodecCompressResult(
                codec=self.codec,
                compressed_bytes=best_bytes,
                byte_count=len(best_bytes),
                target_max_bytes=int(max_bytes),
                quality_used=int(best_q),
                scale_used=float(scale),
                decoded_rgb=dec_np,
                rate_control_search_ms=float(rate_control_search_ms),
                single_shot_encode_ms=float(single_shot_encode_ms),
                decode_ms=float(decode_ms),
            )

        raise RuntimeError(f"Unable to compress image with {self.codec} <= {max_bytes} B down to scale=0.10")


# ---------------------------------------------------------------------------
# PART A — Offline Equal-Byte Rate-Distortion & Receiver-Compute Pareto
# ---------------------------------------------------------------------------

def _crop_centered(img: np.ndarray, uv: Tuple[float, float], size_hw: Tuple[int, int]) -> np.ndarray:
    h_img, w_img = img.shape[0], img.shape[1]
    ch, cw = int(size_hw[0]), int(size_hw[1])
    cu, cv = int(round(float(uv[0]))), int(round(float(uv[1])))
    x0 = cu - cw // 2
    y0 = cv - ch // 2
    x1, y1 = x0 + cw, y0 + ch
    px0, py0 = max(0, -x0), max(0, -y0)
    px1, py1 = max(0, x1 - w_img), max(0, y1 - h_img)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w_img, x1), min(h_img, y1)
    patch = img[sy0:sy1, sx0:sx1]
    if px0 or px1 or py0 or py1:
        pad_width = ((py0, py1), (px0, px1)) + (((0, 0),) if img.ndim == 3 else ())
        patch = np.pad(patch, pad_width, mode="edge")
    return np.ascontiguousarray(patch[:ch, :cw])


def _resolve_frame_path(raw_path: str, frames_root: Path) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p
    parts = p.parts
    if "phase1_multiview_frames" in parts:
        idx = parts.index("phase1_multiview_frames")
        cand = frames_root.joinpath(*parts[idx + 1 :])
        if cand.is_file():
            return cand
    if len(parts) >= 3:
        cand = frames_root.joinpath(*parts[-3:])
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not locate sensor frame {raw_path!r} under {frames_root}")


def _locate_crop_center_in_frame(frame_rgb: np.ndarray, crop_rgb: np.ndarray) -> Tuple[float, float]:
    """Exact full-range [0..W-1, 0..H-1] search matching `node_016` edge-padded crops."""
    h_f, w_f = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
    ph, pw = int(crop_rgb.shape[0]), int(crop_rgb.shape[1])
    pt, pl = ph // 2, pw // 2
    pb, pr = ph - pt - 1, pw - pl - 1
    pad_w = ((pt, pb), (pl, pr)) + (((0, 0),) if frame_rgb.ndim == 3 else ())
    padded = np.pad(frame_rgb, pad_w, mode="edge")

    f_gray = padded.astype(np.float32).mean(axis=-1) if padded.ndim == 3 else padded.astype(np.float32)
    c_gray = crop_rgb.astype(np.float32).mean(axis=-1) if crop_rgb.ndim == 3 else crop_rgb.astype(np.float32)
    ds = 4
    c_sub = c_gray[::ds, ::ds]
    win_all = sliding_window_view(f_gray, (ph, pw))
    coarse_v = np.arange(0, h_f, ds)
    coarse_u = np.arange(0, w_f, ds)
    sub_wins = win_all[np.ix_(coarse_v, coarse_u)][:, :, ::ds, ::ds]
    coarse_err = np.mean(np.abs(sub_wins - c_sub[None, None, :, :]), axis=(-2, -1))
    bi_v, bi_u = np.unravel_index(int(np.argmin(coarse_err)), coarse_err.shape)
    cu0, cv0 = int(coarse_u[bi_u]), int(coarse_v[bi_v])

    best_err = float("inf")
    best_u, best_v = w_f // 2, h_f // 2
    crop_f = crop_rgb.astype(np.float32)
    for cv in range(max(0, cv0 - ds), min(h_f, cv0 + ds + 1)):
        for cu in range(max(0, cu0 - ds), min(w_f, cu0 + ds + 1)):
            cand = padded[cv : cv + ph, cu : cu + pw].astype(np.float32)
            err = float(np.mean(np.abs(cand - crop_f)))
            if err < best_err:
                best_err = err
                best_u, best_v = cu, cv
                if err == 0.0:
                    return (float(best_u), float(best_v))
    return (float(best_u), float(best_v))


def _extract_aligned_uav_lwir_patches(
    split_dict: Dict[str, Any],
    frames_dir: Path,
    crop_hw: Tuple[int, int] = (96, 96),
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Reconstruct exact aligned 96x96 16-bit UAV LWIR patches matching `node_016`."""
    n = int(split_dict["region_feat"].shape[0])
    mods = np.asarray(split_dict["modality"]).astype(str)
    uav_idx = np.where(mods == "uav_lwir")[0]
    uav_rgb_paths = np.asarray(split_dict.get("uav_rgb_path", [""] * n), dtype=object)
    uav_lwir_paths = np.asarray(split_dict.get("uav_lwir_path", [""] * n), dtype=object)
    roi_crops = np.asarray(split_dict["roi_crop"], dtype=np.uint8)
    uav_uvs = split_dict.get("uav_lwir_uv", split_dict.get("uav_rgb_uv", None))

    img_cache: Dict[str, np.ndarray] = {}

    def _load(p_str: str) -> np.ndarray:
        if p_str not in img_cache:
            rp = _resolve_frame_path(p_str, frames_dir)
            with Image.open(rp) as im:
                img_cache[p_str] = np.asarray(im)
        return img_cache[p_str]

    uav_lwir_patches: List[np.ndarray] = []
    for i in uav_idx.tolist():
        lwir_full = _load(str(uav_lwir_paths[i]))
        if uav_uvs is not None:
            uv = (float(uav_uvs[i][0]), float(uav_uvs[i][1]))
        else:
            rgb_full = _load(str(uav_rgb_paths[i]))
            uv = _locate_crop_center_in_frame(rgb_full, roi_crops[i])
        uav_lwir_patches.append(_crop_centered(lwir_full, uv, crop_hw))
    return uav_lwir_patches, uav_idx


def _attach_lossless_lwir_obs_and_3ch(
    base_dict: Dict[str, Any],
    uav_lwir_u16: Sequence[np.ndarray],
    uav_idx: np.ndarray,
    grid_hw: Tuple[int, int] = (24, 24),
) -> Dict[str, Any]:
    """Attach lossless `lwir_crop` and fixed-ref 295.15 K 3-ch `lwir_rgb_crop` (matching `node_016`)."""
    n = int(base_dict["region_feat"].shape[0])
    lwir_arr = np.zeros((n, grid_hw[0], grid_hw[1]), dtype=np.float32)
    h96, w96 = uav_lwir_u16[0].shape[:2]
    lwir_rgb = np.zeros((n, h96, w96, 3), dtype=np.uint8)
    for pos, row_i in enumerate(uav_idx.tolist()):
        temp_c = uav_lwir_u16[pos].astype(np.float32) / 100.0 - 273.15
        im_f = Image.fromarray(temp_c, mode="F").resize((grid_hw[1], grid_hw[0]), Image.Resampling.BILINEAR)
        lwir_arr[row_i] = np.asarray(im_f, dtype=np.float32)
        temp_c = uav_lwir_u16[pos].astype(np.float32) / 100.0 - 273.15
        ch0 = np.clip((temp_c - 10.0) / 25.0, 0.0, 1.0)
        local_base = gaussian_filter(temp_c, sigma=5.0)
        ch1 = np.clip((temp_c - 22.0 + 6.0) / 12.0, 0.0, 1.0)
        anom = temp_c - local_base
        gy, gx = np.gradient(temp_c)
        grad = np.hypot(gx, gy)
        ch2 = np.clip(0.5 * np.clip(grad / 1.5, 0.0, 1.0) + 0.5 * np.clip((anom + 2.0) / 4.0, 0.0, 1.0), 0.0, 1.0)
        lwir_rgb[row_i] = np.clip(np.stack([ch0, ch1, ch2], axis=-1) * 255.0, 0.0, 255.0).astype(np.uint8)
    out = dict(base_dict)
    out["lwir_crop"] = lwir_arr
    out["lwir_rgb_crop"] = lwir_rgb
    return out


def pack_pq_indices_generic(indices: np.ndarray, num_subspaces: int) -> bytes:
    """Bit-pack (N, S) 10-bit PQ indices [0..1023] into exact ceil(10*S/8) bytes/region."""
    idx = np.asarray(indices, dtype=np.uint32)
    if idx.ndim != 2 or idx.shape[1] != num_subspaces:
        raise ValueError(f"Expected PQ-{num_subspaces} shape (N, {num_subspaces}), got {idx.shape}")
    bpr = (10 * num_subspaces + 7) // 8
    out = bytearray(idx.shape[0] * bpr)
    for row_i in range(idx.shape[0]):
        val = 0
        for s in range(num_subspaces):
            val |= int(idx[row_i, s]) << (10 * s)
        out[row_i * bpr : (row_i + 1) * bpr] = val.to_bytes(bpr, byteorder="little", signed=False)
    return bytes(out)


def unpack_pq_indices_generic(code_bytes: bytes, num_regions: int, num_subspaces: int) -> np.ndarray:
    bpr = (10 * num_subspaces + 7) // 8
    if len(code_bytes) != num_regions * bpr:
        raise ValueError(f"Expected {num_regions * bpr} bytes, got {len(code_bytes)}")
    out = np.zeros((num_regions, num_subspaces), dtype=np.int64)
    mv = memoryview(code_bytes)
    for row_i in range(num_regions):
        val = int.from_bytes(mv[row_i * bpr : (row_i + 1) * bpr], byteorder="little", signed=False)
        for s in range(num_subspaces):
            out[row_i, s] = (val >> (10 * s)) & 0x3FF
    return out


def _compress_run_isolated_2x4_mosaic(
    crops: np.ndarray,
    runs: np.ndarray,
    compressor: EqualByteImageCodec,
    max_bytes_per_frame: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compress 8-crop equal-FOV 2x4 mosaics strictly within each `run_id` (matching `node_016`)."""
    n = int(crops.shape[0])
    ch, cw = int(crops.shape[1]), int(crops.shape[2])
    dec_u8 = np.zeros((n, ch, cw, 3), dtype=np.uint8)
    frame_bytes: List[int] = []
    qualities: List[int] = []
    scales: List[float] = []
    search_ms_l: List[float] = []
    enc_ms_l: List[float] = []
    dec_ms_l: List[float] = []

    for r_val in sorted(set(runs.tolist())):
        r_idxs = np.where(runs == r_val)[0]
        for s in range(0, len(r_idxs), 8):
            grp = r_idxs[s : s + 8]
            mosaic = np.zeros((2 * ch, 4 * cw, 3), dtype=np.uint8)
            for slot in range(8):
                src_i = int(grp[slot]) if slot < len(grp) else int(grp[-1])
                rr, cc = divmod(slot, 4)
                mosaic[rr * ch : (rr + 1) * ch, cc * cw : (cc + 1) * cw] = crops[src_i]
            res = compressor.compress_to_budget(mosaic, max_bytes=max_bytes_per_frame)
            if res.byte_count > max_bytes_per_frame:
                raise AssertionError(
                    f"{compressor.codec} mosaic exceeded budget: {res.byte_count} > {max_bytes_per_frame}"
                )
            frame_bytes.append(int(res.byte_count))
            qualities.append(int(res.quality_used))
            scales.append(float(res.scale_used))
            search_ms_l.append(float(res.rate_control_search_ms))
            enc_ms_l.append(float(res.single_shot_encode_ms))
            dec_ms_l.append(float(res.decode_ms))

            for slot in range(len(grp)):
                rr, cc = divmod(slot, 4)
                dec_u8[int(grp[slot])] = res.decoded_rgb[rr * ch : (rr + 1) * ch, cc * cw : (cc + 1) * cw]

    stats = {
        "num_frames": len(frame_bytes),
        "mean_measured_frame_bytes": round(float(np.mean(frame_bytes)), 1),
        "max_measured_frame_bytes": int(np.max(frame_bytes)),
        "mean_quality": round(float(np.mean(qualities)), 2),
        "mean_scale": round(float(np.mean(scales)), 3),
        "strictly_within_budget": int(np.max(frame_bytes)) <= int(max_bytes_per_frame),
        "mean_rate_control_search_ms": round(float(np.mean(search_ms_l)), 3),
        "mean_single_shot_encode_ms": round(float(np.mean(enc_ms_l)), 3),
        "mean_decode_ms": round(float(np.mean(dec_ms_l)), 3),
        "packing_mode": "run_isolated_2x4_8crop_equal_fov_mosaic",
    }
    return dec_u8, stats


def _extract_clip_mid_features_batched(
    extractor: FrozenMidLayerExtractor,
    crops_u8: np.ndarray,
    batch_size: int = 32,
) -> torch.Tensor:
    """Extract frozen `CLIP-ViT-B/32` mid-layer mean+std features (N, 1536) in CPU batches."""
    n = int(crops_u8.shape[0])
    chunks: List[torch.Tensor] = []
    with torch.no_grad():
        for s in range(0, n, batch_size):
            batch = crops_u8[s : s + batch_size]
            fmap = extractor.extract_multidepth(batch, lwir_encoding="auto")["mid"]
            flat = fmap.reshape(fmap.shape[0], fmap.shape[1], -1)
            mu = flat.mean(dim=-1)
            sd = flat.std(dim=-1, unbiased=False)
            chunks.append(torch.cat([mu, sd], dim=-1).cpu())
    return torch.cat(chunks, dim=0).float()


def _benchmark_clip_cpu_latency(
    extractor: FrozenMidLayerExtractor,
    sample_crops_u8: np.ndarray,
    n_warmup: int = 4,
    n_trials: int = 16,
) -> Dict[str, Any]:
    """Measure real CPU single-crop and 8-crop frame CLIP-ViT-B/32 extraction latency."""
    with torch.no_grad():
        for i in range(n_warmup):
            _ = extractor.extract_multidepth(sample_crops_u8[i % len(sample_crops_u8)], lwir_encoding="auto")["mid"]

        single_ms: List[float] = []
        for i in range(n_trials):
            crop = sample_crops_u8[i % len(sample_crops_u8)]
            t0 = time.perf_counter()
            fmap = extractor.extract_multidepth(crop, lwir_encoding="auto")["mid"]
            flat = fmap.squeeze(0).reshape(fmap.shape[1], -1)
            _ = torch.cat([flat.mean(dim=-1), flat.std(dim=-1, unbiased=False)], dim=0)
            single_ms.append((time.perf_counter() - t0) * 1000.0)

        batch8 = sample_crops_u8[:8]
        _ = extractor.extract_multidepth(batch8, lwir_encoding="auto")["mid"]
        batch8_ms: List[float] = []
        for _ in range(max(6, n_trials // 2)):
            t0 = time.perf_counter()
            fmap = extractor.extract_multidepth(batch8, lwir_encoding="auto")["mid"]
            flat = fmap.reshape(fmap.shape[0], fmap.shape[1], -1)
            _ = torch.cat([flat.mean(dim=-1), flat.std(dim=-1, unbiased=False)], dim=-1)
            batch8_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_1 = float(np.mean(single_ms))
    return {
        "backend_source": extractor.backend_source,
        "clip_extract_ms_per_crop_mean": round(mean_1, 3),
        "clip_extract_ms_per_crop_median": round(float(np.median(single_ms)), 3),
        "clip_extract_ms_per_8crop_frame": round(8.0 * mean_1, 3),
        "clip_extract_ms_batch8_frame_mean": round(float(np.mean(batch8_ms)), 3),
        "n_trials": int(n_trials),
    }


def _benchmark_pq_cpu_latency(
    latent_dim: int = 96,
    n_warmup: int = 30,
    n_trials: int = 200,
) -> Dict[str, Any]:
    """Benchmark real CPU PQ-8 (1.00 KB) & PQ-16 (1.50 KB) pack+unpack+codebook-lookup latency."""
    rng = np.random.default_rng(2026)
    out: Dict[str, Any] = {}
    for cname, ns in (("pq8", 8), ("pq16", 16)):
        cb = PQ8Codebook(latent_dim=latent_dim, num_subspaces=ns, num_codewords=1024).eval()
        cname_stats: Dict[str, Any] = {}
        for n_reg in (8, 50):
            z_np = rng.normal(0.0, 1.0, size=(n_reg, latent_dim)).astype(np.float32)
            z_t = torch.from_numpy(z_np)
            anc_xyz = rng.uniform(-10.0, 80.0, size=(n_reg, 3)).astype(np.float32)
            anc_rad = rng.uniform(0.4, 1.2, size=(n_reg,)).astype(np.float32)

            with torch.no_grad():
                for _ in range(n_warmup):
                    _, idx_t, _ = cb(z_t)
                    cb_b = pack_pq_indices_generic(idx_t.numpy(), num_subspaces=ns)
                    mb = pack_anchor_metadata(anc_xyz, anc_rad)
                    idx_dec = unpack_pq_indices_generic(cb_b, n_reg, num_subspaces=ns)
                    _ = unpack_anchor_metadata(mb, n_reg)
                    _ = cb.decode_indices(torch.from_numpy(idx_dec))

                enc_ms: List[float] = []
                dec_ms: List[float] = []
                for _ in range(n_trials):
                    t0 = time.perf_counter()
                    _, idx_t, _ = cb(z_t)
                    cb_b = pack_pq_indices_generic(idx_t.numpy(), num_subspaces=ns)
                    mb = pack_anchor_metadata(anc_xyz, anc_rad)
                    t1 = time.perf_counter()
                    idx_dec = unpack_pq_indices_generic(cb_b, n_reg, num_subspaces=ns)
                    _ = unpack_anchor_metadata(mb, n_reg)
                    _ = cb.decode_indices(torch.from_numpy(idx_dec))
                    t2 = time.perf_counter()
                    enc_ms.append((t1 - t0) * 1000.0)
                    dec_ms.append((t2 - t1) * 1000.0)

            tot_ms = [e + d for e, d in zip(enc_ms, dec_ms)]
            bpr = ((10 * ns + 7) // 8) + 10
            cname_stats[f"{n_reg}_regions"] = {
                "num_regions": int(n_reg),
                "bytes_per_frame": int(n_reg * bpr),
                "encode_pack_ms_mean": round(float(np.mean(enc_ms)), 4),
                "unpack_lookup_ms_mean": round(float(np.mean(dec_ms)), 4),
                "unpack_lookup_ms_p95": round(float(np.percentile(dec_ms, 95)), 4),
                "total_roundtrip_ms_mean": round(float(np.mean(tot_ms)), 4),
            }
        out[cname] = cname_stats
    return out


def _eval_protocol_a1_cnn_probe(
    *,
    z_local_tr: torch.Tensor,
    x_tr_bchw: torch.Tensor,
    haz_tr: np.ndarray,
    z_local_ev: torch.Tensor,
    x_ev_bchw: torch.Tensor,
    haz_ev: np.ndarray,
    sem_ev: np.ndarray,
    seed: int,
    device: torch.device,
) -> Dict[str, float]:
    """Protocol A1 (`lightweight_cnn_probe`, exact `node_016` match + Arm 3 swap cohort)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y_tr = torch.from_numpy(haz_tr.astype(np.float32)).to(device)
    probe = _FusedJPEGReceiverProbe(local_dim=int(z_local_tr.shape[1])).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-4)
    n_tr = int(x_tr_bchw.shape[0])
    bsz = min(64, max(8, n_tr))

    probe.train()
    for _ in range(25):
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, bsz):
            it = torch.from_numpy(perm[s : s + bsz]).to(device)
            logits = probe(z_local_tr[it], x_tr_bchw[it])
            loss = F.binary_cross_entropy_with_logits(logits, y_tr[it])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    probe.eval()
    elig_mask, swap_idx = _find_same_semantic_opposite_physics_cohort(sem_ev, haz_ev, rng)
    elig_idx = np.where(elig_mask)[0]
    elig_t = torch.from_numpy(elig_idx).to(device)
    swap_elig_t = torch.from_numpy(swap_idx[elig_idx]).to(device)
    y_elig = haz_ev[elig_idx]

    with torch.no_grad():
        p_true = torch.sigmoid(probe(z_local_ev[elig_t], x_ev_bchw[elig_t])).cpu().numpy()
        p_mis = torch.sigmoid(probe(z_local_ev[elig_t], x_ev_bchw[swap_elig_t])).cpu().numpy()
    arm2 = float(np.mean((p_true >= 0.5).astype(np.int64) == y_elig))
    arm3 = float(np.mean((p_mis >= 0.5).astype(np.int64) == y_elig))
    return {
        "arm2_true_acc": arm2,
        "arm3_mismatch_acc": arm3,
        "delta_causal_pp": (arm2 - arm3) * 100.0,
    }


def _score_gate3_from_sender_latents(
    z_local_tr: torch.Tensor,
    z_msg_tr: torch.Tensor,
    haz_tr: np.ndarray,
    z_local_ev: torch.Tensor,
    z_msg_ev: torch.Tensor,
    haz_ev: np.ndarray,
    sem_ev: np.ndarray,
    site_ev: np.ndarray,
    run_ev: np.ndarray,
    seed: int,
    device: torch.device,
) -> Dict[str, float]:
    """Exact Gate 3 receiver head (30 epochs `_ReceiverDecisionHead`) matching `node_016`."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_tr = int(z_local_tr.shape[0])
    head = _ReceiverDecisionHead(local_dim=int(z_local_tr.shape[1]), comm_dim=int(z_msg_tr.shape[1])).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)
    y_tr = torch.from_numpy(haz_tr.astype(np.float32)).to(device)
    bsz = min(64, max(8, n_tr))

    head.train()
    for _ in range(30):
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, bsz):
            it = torch.from_numpy(perm[s : s + bsz]).to(device)
            logits = head(z_local_tr[it], z_msg_tr[it])
            loss = F.binary_cross_entropy_with_logits(logits, y_tr[it])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    head.eval()
    elig_mask, swap_idx = _find_same_semantic_opposite_physics_cohort(sem_ev, haz_ev, rng)
    elig_idx = np.where(elig_mask)[0]
    elig_t = torch.from_numpy(elig_idx).to(device)
    swap_elig_t = torch.from_numpy(swap_idx[elig_idx]).to(device)
    y_elig = haz_ev[elig_idx]

    z_mean_ev = _compute_per_scene_mean_comm(z_msg_ev, site_ev, run_ev, z_msg_tr.mean(dim=0))
    z_zero_ev = torch.zeros_like(z_msg_ev)

    with torch.no_grad():
        def _acc(z_m: torch.Tensor) -> float:
            p = torch.sigmoid(head(z_local_ev[elig_t], z_m)).cpu().numpy()
            return float(np.mean((p >= 0.5).astype(np.int64) == y_elig))

        arm2 = _acc(z_msg_ev[elig_t])
        arm3 = _acc(z_msg_ev[swap_elig_t])
        arm4 = _acc(z_mean_ev[elig_t])
        arm5 = _acc(z_zero_ev[elig_t])

    return {
        "arm2_true_acc": arm2,
        "arm3_mismatch_acc": arm3,
        "arm4_mean_acc": arm4,
        "arm5_zero_acc": arm5,
        "delta_causal_pp": (arm2 - arm3) * 100.0,
    }


def _load_node016_reference(node016_path: Path) -> Dict[str, Any]:
    raw = _strict_json_loads(node016_path.read_text(encoding="utf-8"))
    clip_blk = raw["backbones"]["clip_vit_b32"]
    pf = clip_blk["pareto_frontier"]
    return {
        "report_path": str(node016_path),
        "report_sha256": _file_sha256(node016_path),
        "arm1_lossless_lwir_oracle": pf["arm1_lossless_lwir_oracle"],
        "codecs": {
            k: pf["codecs"][k]
            for k in ("pq4", "pq8", "pq16", "int8", "fp16_cont")
            if k in pf["codecs"]
        },
        "jpeg_rgb_equal_fov": pf.get("jpeg_rgb_equal_fov", {}),
        "jpeg_lwir_diagnostic": pf.get("jpeg_lwir_diagnostic", {}),
    }


def run_part_a(
    *,
    cache_path: Path = DEFAULT_PHASE1_CACHE,
    frames_dir: Path = DEFAULT_FRAMES_DIR,
    node016_report: Path = DEFAULT_NODE016_REPORT,
    local_clip_dir: Path = DEFAULT_LOCAL_CLIP_DIR,
    codecs: Sequence[str] = DEFAULT_PART_A_CODECS,
    modalities: Sequence[str] = DEFAULT_PART_A_MODALITIES,
    budgets_bytes: Sequence[int] = DEFAULT_PART_A_BUDGETS_BYTES,
    seeds: Sequence[int] = DEFAULT_PART_A_SEEDS,
    avif_speed: int = 6,
    out_json: Path = DEFAULT_PART_A_OUT,
) -> Dict[str, Any]:
    """Run Part A offline equal-byte Rate-Distortion & Decode-Then-CLIP Pareto."""
    _enforce_nice_ge_10()
    t0 = time.perf_counter()
    device = torch.device("cpu")

    bundle = p1_runner._load_cache_bundle(cache_path)
    go_ok, go_reason = p1_runner._is_go_eligible_bundle(bundle, from_cache_path=True)
    if not go_ok:
        raise RuntimeError(f"Refusing non-GO-eligible cache {cache_path}: {go_reason}")

    base_tr_dict = bundle["mid_train"].to_dict()
    base_ev_dict = bundle["mid_eval"].to_dict()
    uav_tr_u16, uav_tr_idx = _extract_aligned_uav_lwir_patches(base_tr_dict, frames_dir, crop_hw=(96, 96))
    uav_ev_u16, uav_ev_idx = _extract_aligned_uav_lwir_patches(base_ev_dict, frames_dir, crop_hw=(96, 96))
    base_tr_dict = _attach_lossless_lwir_obs_and_3ch(base_tr_dict, uav_tr_u16, uav_tr_idx)
    base_ev_dict = _attach_lossless_lwir_obs_and_3ch(base_ev_dict, uav_ev_u16, uav_ev_idx)

    mid_tr = StandardFeatureBatch.from_dict(base_tr_dict)
    mid_ev = StandardFeatureBatch.from_dict(base_ev_dict)
    leak_audit = verify_leak_free_split(mid_tr, mid_ev)
    if not leak_audit["leak_free"]:
        raise RuntimeError(f"Split leakage detected: {leak_audit}")

    s_tr, r_tr = _strict_pair_sender_receiver(mid_tr, "uav_lwir", "ugv_rgb", split_label="train")
    s_ev, r_ev = _strict_pair_sender_receiver(mid_ev, "uav_lwir", "ugv_rgb", split_label="eval")
    haz_tr = derive_hazard_labels(s_tr)
    haz_ev = derive_hazard_labels(s_ev)

    z_local_tr = torch.from_numpy(r_tr.region_feat.astype(np.float32)).to(device)
    z_local_ev = torch.from_numpy(r_ev.region_feat.astype(np.float32)).to(device)

    crop_pairs = {
        "rgb": (
            np.asarray(s_tr.extras["roi_crop"], dtype=np.uint8),
            np.asarray(s_ev.extras["roi_crop"], dtype=np.uint8),
        ),
        "lwir": (
            np.asarray(s_tr.extras["lwir_rgb_crop"], dtype=np.uint8),
            np.asarray(s_ev.extras["lwir_rgb_crop"], dtype=np.uint8),
        ),
    }

    clip_ext = FrozenMidLayerExtractor(
        backbone_name="clip_vit_b32",
        depth_band="mid",
        device="cpu",
        local_clip_dir=local_clip_dir,
        allow_remote_download=False,
    )
    try:
        clip_latency = _benchmark_clip_cpu_latency(clip_ext, crop_pairs["rgb"][1])
        pq_latency = _benchmark_pq_cpu_latency(latent_dim=96)
        node016_ref = _load_node016_reference(node016_report)

        results: Dict[str, Any] = {}
        for codec in codecs:
            comp = EqualByteImageCodec(codec=codec, avif_speed=avif_speed, webp_method=4)
            codec_blk: Dict[str, Any] = {}
            for mod in modalities:
                tr_crops, ev_crops = crop_pairs[mod]
                mod_blk: Dict[str, Any] = {}
                for b_bytes in budgets_bytes:
                    b_key = f"{int(b_bytes)}b"
                    dec_tr_u8, st_tr = _compress_run_isolated_2x4_mosaic(
                        tr_crops, s_tr.run_id, comp, int(b_bytes)
                    )
                    dec_ev_u8, st_ev = _compress_run_isolated_2x4_mosaic(
                        ev_crops, s_ev.run_id, comp, int(b_bytes)
                    )

                    x_tr_bchw = torch.from_numpy(
                        np.ascontiguousarray(dec_tr_u8.transpose(0, 3, 1, 2)).astype(np.float32) / 255.0
                    ).to(device)
                    x_ev_bchw = torch.from_numpy(
                        np.ascontiguousarray(dec_ev_u8.transpose(0, 3, 1, 2)).astype(np.float32) / 255.0
                    ).to(device)

                    # Extract frozen CLIP-ViT-B/32 mid-layer features ONCE per (codec, modality, budget)
                    z_clip_tr = _extract_clip_mid_features_batched(clip_ext, dec_tr_u8, batch_size=32).to(device)
                    z_clip_ev = _extract_clip_mid_features_batched(clip_ext, dec_ev_u8, batch_size=32).to(device)

                    a1_seeds: List[Dict[str, float]] = []
                    a2_seeds: List[Dict[str, float]] = []
                    for seed in seeds:
                        a1_res = _eval_protocol_a1_cnn_probe(
                            z_local_tr=z_local_tr,
                            x_tr_bchw=x_tr_bchw,
                            haz_tr=haz_tr,
                            z_local_ev=z_local_ev,
                            x_ev_bchw=x_ev_bchw,
                            haz_ev=haz_ev,
                            sem_ev=s_ev.oracle_semantic,
                            seed=int(seed),
                            device=device,
                        )
                        a2_res = _score_gate3_from_sender_latents(
                            z_local_tr=z_local_tr,
                            z_msg_tr=z_clip_tr,
                            haz_tr=haz_tr,
                            z_local_ev=z_local_ev,
                            z_msg_ev=z_clip_ev,
                            haz_ev=haz_ev,
                            sem_ev=s_ev.oracle_semantic,
                            site_ev=s_ev.site_id,
                            run_ev=s_ev.run_id,
                            seed=int(seed),
                            device=device,
                        )
                        a1_seeds.append(a1_res)
                        a2_seeds.append(a2_res)

                    rx_compute_ms = round(
                        float(st_ev["mean_decode_ms"]) + float(clip_latency["clip_extract_ms_batch8_frame_mean"]),
                        3,
                    )
                    e2e_ms = round(float(st_ev["mean_rate_control_search_ms"]) + rx_compute_ms, 3)

                    mod_blk[b_key] = {
                        "codec": codec,
                        "modality": mod,
                        "budget_bytes": int(b_bytes),
                        "budget_kb": round(float(b_bytes) / 1000.0, 2),
                        "wire_stats_eval": st_ev,
                        "wire_stats_train": st_tr,
                        "protocol_a1_lightweight_cnn": {
                            "arm2_true_acc": _agg_mean_std([r["arm2_true_acc"] for r in a1_seeds]),
                            "arm3_mismatch_acc": _agg_mean_std([r["arm3_mismatch_acc"] for r in a1_seeds]),
                            "delta_causal_pp": _agg_mean_std([r["delta_causal_pp"] for r in a1_seeds]),
                            "per_seed": {str(s): r for s, r in zip(seeds, a1_seeds)},
                        },
                        "protocol_a2_decode_then_clip_mid": {
                            "arm2_true_acc": _agg_mean_std([r["arm2_true_acc"] for r in a2_seeds]),
                            "arm3_mismatch_acc": _agg_mean_std([r["arm3_mismatch_acc"] for r in a2_seeds]),
                            "arm4_mean_acc": _agg_mean_std([r["arm4_mean_acc"] for r in a2_seeds]),
                            "arm5_zero_acc": _agg_mean_std([r["arm5_zero_acc"] for r in a2_seeds]),
                            "delta_causal_pp": _agg_mean_std([r["delta_causal_pp"] for r in a2_seeds]),
                            "clip_extract_ms_per_crop": clip_latency["clip_extract_ms_per_crop_mean"],
                            "clip_extract_ms_batch8_frame_mean": clip_latency["clip_extract_ms_batch8_frame_mean"],
                            "clip_extract_ms_per_8crop_frame_serial": clip_latency["clip_extract_ms_per_8crop_frame"],
                            "receiver_compute_ms_8crop_frame": rx_compute_ms,
                            "total_rx_compute_ms_per_8crop_frame": rx_compute_ms,
                            "total_e2e_codec_plus_clip_ms_per_8crop_frame": e2e_ms,
                            "e2e_single_shot_fixed_qp_ms": round(float(st_ev["mean_single_shot_encode_ms"]) + rx_compute_ms, 3),
                            "per_seed": {str(s): r for s, r in zip(seeds, a2_seeds)},
                        },
                    }
                    print(
                        f"[PartA {codec:4s} {mod:4s} {int(b_bytes):5d}B] "
                        f"meas={st_ev['mean_measured_frame_bytes']:6.1f}B q={st_ev['mean_quality']:4.1f} s={st_ev['mean_scale']:.2f} "
                        f"CNN_A2={mod_blk[b_key]['protocol_a1_lightweight_cnn']['arm2_true_acc']['mean']:.4f} "
                        f"CLIP_A2={mod_blk[b_key]['protocol_a2_decode_then_clip_mid']['arm2_true_acc']['mean']:.4f} "
                        f"CLIP_dc={mod_blk[b_key]['protocol_a2_decode_then_clip_mid']['delta_causal_pp']['mean']:+.1f}pp "
                        f"enc={st_ev['mean_single_shot_encode_ms']:.2f}ms dec={st_ev['mean_decode_ms']:.2f}ms",
                        flush=True,
                    )
                codec_blk[mod] = mod_blk
            results[codec] = codec_blk
    finally:
        clip_ext.close()

    payload = {
        "part": "part_a_offline_pareto",
        "cache_path": str(cache_path),
        "frames_dir": str(frames_dir),
        "cache_provenance": str(bundle.get("data_provenance", "")),
        "leak_audit": leak_audit,
        "seeds": [int(s) for s in seeds],
        "budgets_bytes": [int(b) for b in budgets_bytes],
        "codecs": list(codecs),
        "modalities": list(modalities),
        "avif_speed": int(avif_speed),
        "webp_method": 4,
        "num_train_pairs": int(s_tr.num_samples),
        "num_eval_pairs": int(s_ev.num_samples),
        "pq_latency_benchmark": pq_latency,
        "clip_latency_benchmark": clip_latency,
        "node016_reference_clip_vit_b32": node016_ref,
        "results": results,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(out_json, payload)
    return payload


# ---------------------------------------------------------------------------
# PART B — Closed-Loop 200 Hz MuJoCo + Chrono SCM + Gilbert-Elliott Stress
# ---------------------------------------------------------------------------

class StrongCodecWVNController:
    """Wild Visual Navigation (Frey et al., RSS 2023) + Real PIL JPEG / WebP / AVIF Compression."""

    def __init__(
        self,
        *,
        codec_name: str,
        max_frame_bytes: int,
        use_uav_lwir: bool = True,
        seed: int = 0,
        avif_speed: int = 8,
        webp_method: int = 4,
        skip_synth_prior: bool = False,
    ) -> None:
        self.codec_name = str(codec_name).lower().strip()
        if self.codec_name not in ("jpeg", "webp", "avif"):
            raise ValueError(f"Unsupported codec_name: {codec_name!r}")
        self.max_frame_bytes = int(max_frame_bytes)
        self.use_uav_lwir = bool(use_uav_lwir)
        self.avif_speed = int(avif_speed)
        self.webp_method = int(webp_method)
        self.min_quality = 5 if self.codec_name == "jpeg" else 1

        self.rng = np.random.default_rng(base_bench._stable_seed(seed, "wvn", use_uav_lwir))
        self.filter_bank = (
            np.random.default_rng(base_bench._stable_seed("wvn_frozen_encoder_v1")).normal(0.0, 1.0, size=(16, 16))
            / math.sqrt(16.0)
        ).astype(np.float32)

        self._online_X: List[np.ndarray] = []
        self._online_y: List[float] = []
        self._pref_lane_y = 3.5
        self._lane_commit_until_x = -1e9
        self._caution_until_x = -1e9
        self._stall_streak = 0
        self._last_rx_r_neg = 0.10
        self._last_rx_r_pos = 0.10
        self._last_rx_feat_neg: Optional[np.ndarray] = None
        self._last_rx_feat_pos: Optional[np.ndarray] = None

        if skip_synth_prior:
            self._X_prior = np.zeros((1, 64 if use_uav_lwir else 32), dtype=np.float32)
            self._y_prior = np.zeros((1,), dtype=np.float32)
            self._feat_mean = np.zeros_like(self._X_prior[0])
            self._feat_std = np.ones_like(self._X_prior[0])
            self._weights = self._fit_ridge(self._X_prior, self._y_prior)
        else:
            x_list, y_list = [], []
            prior_rng = np.random.default_rng(base_bench._stable_seed(seed, "wvn_synth_prior", use_uav_lwir))
            for arch in base_bench._HELDOUT_TRAIN_ARCHETYPES:
                risks = []
                for emb_id in base_bench.COHORT_GROUPS["train"]:
                    mu_r = load_embodiment_mu_16d(emb_id, cohort_yaml=base_bench.DEFAULT_COHORT_YAML)
                    risks.append(float(base_bench._archetype_contact_outcome(arch, float(mu_r[0]), float(mu_r[12]) > 0.5)[3]))
                target_risk = float(np.percentile(risks, 75))
                n_rep = 96 if arch.name == "firm_dirt_track" else 24
                for _ in range(n_rep):
                    rgb = branch_b_base._synth_rgb_crop_from_arch(arch, prior_rng)
                    lwir_c = arch.lwir_delta_c + float(prior_rng.normal(0.0, 0.25))
                    feat, _ = self.encode_decode_lane_feat(rgb, lwir_c)
                    x_list.append(feat)
                    y_list.append(target_risk)
            self._X_prior = np.stack(x_list, axis=0)
            self._y_prior = np.array(y_list, dtype=np.float32)
            self._feat_mean = self._X_prior.mean(axis=0)
            self._feat_std = np.maximum(self._X_prior.std(axis=0), 1e-3)
            self._weights = self._fit_ridge(self._X_prior, self._y_prior, l2=0.5)

    def _encode_pil(self, pil_img: Image.Image, quality: int) -> bytes:
        buf = io.BytesIO()
        q = max(self.min_quality, int(quality))
        if self.codec_name == "jpeg":
            pil_img.save(buf, format="JPEG", quality=q, optimize=True)
        elif self.codec_name == "webp":
            pil_img.save(buf, format="WEBP", quality=q, method=self.webp_method)
        else:
            pil_img.save(buf, format="AVIF", quality=q, speed=self.avif_speed)
        return buf.getvalue()

    def _encode_bytes_under_budget(self, img_rgb: np.ndarray, max_bytes: int) -> Tuple[bytes, float]:
        """Fast rate-control ladder strictly <= max_bytes, returning (raw_bytes, rate_control_encode_ms)."""
        t_enc0 = time.perf_counter()
        pil_img = Image.fromarray(np.asarray(img_rgb, dtype=np.uint8), mode="RGB")
        w, h = pil_img.size
        chosen_bytes: Optional[bytes] = None

        if max_bytes >= 10_000:
            for q in (90, 75, 60, 45, 30, 18, 10, 5):
                raw = self._encode_pil(pil_img, q)
                if len(raw) <= max_bytes:
                    chosen_bytes = raw
                    break
            if chosen_bytes is None:
                scale = 0.75
                while scale >= 0.15:
                    nw, nh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
                    cand = pil_img.resize((nw, nh), Image.Resampling.BILINEAR)
                    raw = self._encode_pil(cand, self.min_quality)
                    if len(raw) <= max_bytes:
                        chosen_bytes = raw
                        break
                    scale *= 0.75
        else:
            ladder = (
                (1.0, 60),
                (1.0, 45),
                (1.0, 30),
                (1.0, 20),
                (1.0, 15),
                (1.0, 8),
                (1.0, 5),
                (0.75, 15),
                (0.75, 8),
                (0.75, 5),
                (0.5625, 18),
                (0.5625, 10),
                (0.5625, 5),
                (0.422, 15),
                (0.422, 8),
                (0.422, 5),
                (0.30, 5),
            )
            resized_cache: Dict[float, Image.Image] = {1.0: pil_img}
            for sc, q in ladder:
                if sc not in resized_cache:
                    nw, nh = max(12, int(round(w * sc))), max(12, int(round(h * sc)))
                    resized_cache[sc] = pil_img.resize((nw, nh), Image.Resampling.BILINEAR)
                q_eff = max(self.min_quality, int(q))
                raw = self._encode_pil(resized_cache[sc], q_eff)
                if len(raw) <= max_bytes:
                    chosen_bytes = raw
                    break
            if chosen_bytes is None:
                scale = 0.24
                while scale >= 0.08:
                    nw, nh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
                    cand = pil_img.resize((nw, nh), Image.Resampling.BILINEAR)
                    raw = self._encode_pil(cand, self.min_quality)
                    if len(raw) <= max_bytes:
                        chosen_bytes = raw
                        break
                    scale *= 0.75

        if chosen_bytes is None or len(chosen_bytes) > max_bytes:
            raise AssertionError(
                f"{self.codec_name} wire bytes {len(chosen_bytes) if chosen_bytes else -1} > budget {max_bytes}"
            )

        return chosen_bytes, (time.perf_counter() - t_enc0) * 1000.0

    @staticmethod
    def _decode_bytes(raw_bytes: bytes, target_hw: Tuple[int, int]) -> Tuple[np.ndarray, float]:
        th, tw = int(target_hw[0]), int(target_hw[1])
        t0 = time.perf_counter()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            dec = im.convert("RGB")
            if dec.size != (tw, th):
                dec = dec.resize((tw, th), Image.Resampling.BILINEAR)
            arr = np.asarray(dec, dtype=np.uint8)
        dec_ms = (time.perf_counter() - t0) * 1000.0
        return arr, float(dec_ms)

    def _fit_ridge(self, X: np.ndarray, y: np.ndarray, l2: float = 0.25) -> np.ndarray:
        Xn = (X - self._feat_mean) / self._feat_std
        norms = np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-6)
        self._support_Xn = (Xn / norms).astype(np.float32)
        return np.asarray(y, dtype=np.float32)

    def apply_prior(self, x_prior: np.ndarray, y_prior: np.ndarray) -> None:
        self._X_prior = x_prior.copy()
        self._y_prior = y_prior.copy()
        self._feat_mean = self._X_prior.mean(axis=0)
        self._feat_std = np.maximum(self._X_prior.std(axis=0), 1e-3)
        self._weights = self._fit_ridge(self._X_prior, self._y_prior, l2=0.5)

    def _predict_risk(self, feat: np.ndarray) -> float:
        fn = ((feat - self._feat_mean) / self._feat_std).astype(np.float32)
        fn = fn / max(float(np.linalg.norm(fn)), 1e-6)
        sims = self._support_Xn @ fn
        k = min(16, sims.shape[0])
        top_i = np.argpartition(-sims, k - 1)[:k]
        logits = (sims[top_i] - float(np.max(sims[top_i]))) / 0.08
        w = np.exp(logits)
        w = w / max(float(np.sum(w)), 1e-9)
        return float(np.clip(np.dot(w, self._weights[top_i]), 0.0, 1.0))

    def encode_decode_lane_feat(self, rgb_crop: np.ndarray, lwir_delta_c: float) -> Tuple[np.ndarray, int]:
        half_bud = self.max_frame_bytes // 2
        if self.use_uav_lwir:
            rgb_hi = np.asarray(Image.fromarray(rgb_crop).resize((128, 128), Image.Resampling.BILINEAR), dtype=np.uint8)
            lwir_hi = branch_b_base._lwir_delta_to_false_color_patch(lwir_delta_c, (128, 128), self.rng)
            comp = np.concatenate([rgb_hi, lwir_hi], axis=1)
            raw, _ = self._encode_bytes_under_budget(comp, half_bud)
            dec, _ = self._decode_bytes(raw, (128, 256))
            dec_rgb = np.asarray(Image.fromarray(dec[:, :128, :]).resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
            dec_lwir = np.asarray(Image.fromarray(dec[:, 128:, :]).resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
            feat = np.concatenate(
                [
                    branch_b_base._extract_wvn_superpixel_feature(dec_rgb, self.filter_bank),
                    branch_b_base._extract_wvn_superpixel_feature(dec_lwir, self.filter_bank),
                ],
                axis=0,
            )
            return feat, len(raw)
        raw, _ = self._encode_bytes_under_budget(rgb_crop, half_bud)
        dec, _ = self._decode_bytes(raw, (64, 64))
        return branch_b_base._extract_wvn_superpixel_feature(dec, self.filter_bank), len(raw)

    def encode_uav_packet(
        self,
        lane_rgb_crops: Tuple[np.ndarray, np.ndarray],
        lane_lwir_deltas: Tuple[float, float],
        look_x: float,
        sent_timestamp_s: float,
    ) -> Dict[str, Any]:
        half_bud = self.max_frame_bytes // 2
        blobs: List[bytes] = []
        enc_ms_total = 0.0
        for idx in (0, 1):
            rgb_crop = lane_rgb_crops[idx]
            if self.use_uav_lwir:
                rgb_hi = np.asarray(Image.fromarray(rgb_crop).resize((128, 128), Image.Resampling.BILINEAR), dtype=np.uint8)
                lwir_hi = branch_b_base._lwir_delta_to_false_color_patch(lane_lwir_deltas[idx], (128, 128), self.rng)
                comp = np.concatenate([rgb_hi, lwir_hi], axis=1)
                raw, enc_ms = self._encode_bytes_under_budget(comp, half_bud)
            else:
                raw, enc_ms = self._encode_bytes_under_budget(rgb_crop, half_bud)
            blobs.append(raw)
            enc_ms_total += enc_ms
        total_b = len(blobs[0]) + len(blobs[1])
        assert total_b <= self.max_frame_bytes, f"WVN {self.codec_name} wire {total_b} > budget {self.max_frame_bytes}"
        return {
            "sent_timestamp_s": float(sent_timestamp_s),
            "blob_neg": blobs[0],
            "blob_pos": blobs[1],
            "look_x": float(look_x),
            "wire_bytes": int(total_b),
            "encode_ms_2lane": float(enc_ms_total),
        }

    def _decode_wire_lane_feat(self, raw_bytes: bytes) -> Tuple[np.ndarray, float]:
        if self.use_uav_lwir:
            dec, dec_ms = self._decode_bytes(raw_bytes, (128, 256))
            dec_rgb = np.asarray(Image.fromarray(dec[:, :128, :]).resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
            dec_lwir = np.asarray(Image.fromarray(dec[:, 128:, :]).resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
            feat = np.concatenate(
                [
                    branch_b_base._extract_wvn_superpixel_feature(dec_rgb, self.filter_bank),
                    branch_b_base._extract_wvn_superpixel_feature(dec_lwir, self.filter_bank),
                ],
                axis=0,
            )
            return feat, dec_ms
        dec, dec_ms = self._decode_bytes(raw_bytes, (64, 64))
        return branch_b_base._extract_wvn_superpixel_feature(dec, self.filter_bank), dec_ms

    def calibrate_codec_roundtrip_ms(self, seed: int) -> float:
        """Calibrate 2-lane rate-control encode + decode latency (ms) on 3 representative 128x256 frames."""
        rng_cal = np.random.default_rng(node024._stable_seed(seed, self.codec_name, self.max_frame_bytes, "cal"))
        rt_samples: List[float] = []
        for _ in range(3):
            rgb0 = rng_cal.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            rgb1 = rng_cal.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            pkt = self.encode_uav_packet((rgb0, rgb1), (0.5, 2.5), look_x=10.5, sent_timestamp_s=0.0)
            _, dec0_ms = self._decode_wire_lane_feat(pkt["blob_neg"])
            _, dec1_ms = self._decode_wire_lane_feat(pkt["blob_pos"])
            rt_samples.append(float(pkt["encode_ms_2lane"]) + dec0_ms + dec1_ms)
        return float(np.mean(rt_samples))

    def update_online_contact(
        self,
        rgb_here: np.ndarray,
        y_pos: float,
        obs_slip: float,
        stall_ratio: float,
        is_quad: bool,
    ) -> None:
        eff_slip = stall_ratio if is_quad else max(obs_slip, stall_ratio)
        if eff_slip < 0.48:
            return
        if self.use_uav_lwir:
            feat = self._last_rx_feat_neg if (y_pos < 0.0 and self._last_rx_feat_neg is not None) else self._last_rx_feat_pos
            if feat is None:
                return
        else:
            feat = branch_b_base._extract_wvn_superpixel_feature(rgb_here, self.filter_bank)
        self._online_X.append(feat)
        self._online_y.append(float(np.clip(eff_slip, 0.0, 1.0)))
        if len(self._online_X) > 32:
            self._online_X.pop(0)
            self._online_y.pop(0)
        if len(self._online_X) % 4 == 0:
            X_all = np.concatenate([self._X_prior, np.stack(self._online_X, axis=0)], axis=0)
            y_all = np.concatenate([self._y_prior, np.array(self._online_y, dtype=np.float32)], axis=0)
            self._weights = self._fit_ridge(X_all, y_all, l2=0.8)

    def act(
        self,
        x: float,
        y: float,
        yaw: float,
        nominal_vmax: float,
        obs_stall: float,
        fresh_packet: Optional[Dict[str, Any]],
        local_slope_deg: float,
    ) -> Tuple[float, float, int, Optional[float]]:
        wire_bytes = 0
        decode_ms_2lane: Optional[float] = None
        if fresh_packet is not None:
            f_neg, dec0_ms = self._decode_wire_lane_feat(fresh_packet["blob_neg"])
            f_pos, dec1_ms = self._decode_wire_lane_feat(fresh_packet["blob_pos"])
            decode_ms_2lane = float(dec0_ms + dec1_ms)
            wire_bytes = int(len(fresh_packet["blob_neg"]) + len(fresh_packet["blob_pos"]))
            self._last_rx_feat_neg = f_neg
            self._last_rx_feat_pos = f_pos
            r_neg = self._predict_risk(f_neg)
            r_pos = self._predict_risk(f_pos)
            self._last_rx_r_neg = r_neg
            self._last_rx_r_pos = r_pos
            look_x = float(fresh_packet["look_x"])
            if r_pos >= 0.36 and (r_neg + 0.16 < r_pos):
                self._pref_lane_y = -3.5
                self._lane_commit_until_x = max(self._lane_commit_until_x, look_x + 6.0)
            elif r_pos >= 0.45 and r_neg >= 0.45:
                self._caution_until_x = max(self._caution_until_x, look_x + 2.5)
        else:
            r_neg = self._last_rx_r_neg
            r_pos = self._last_rx_r_pos

        if obs_stall >= 0.55:
            self._stall_streak += 1
        else:
            self._stall_streak = 0
        if self._stall_streak >= 4:
            self._pref_lane_y = -3.5 if y > 0.0 else 3.5
            self._lane_commit_until_x = max(self._lane_commit_until_x, x + 8.5)
            self._stall_streak = 0

        target_y = self._pref_lane_y if x < self._lane_commit_until_x else 3.5
        active_risk = r_neg if target_y < 0.0 else r_pos
        cautious = (
            (x < self._caution_until_x)
            or (active_risk >= 0.45)
            or (obs_stall >= 0.45)
            or (local_slope_deg > 10.0 and not self.use_uav_lwir)
        )
        lane_shift = abs(target_y - y) > 2.0

        if cautious:
            v_cmd = 0.45
        elif lane_shift:
            v_cmd = 0.62 * min(nominal_vmax, 1.6)
        else:
            v_cmd = float(np.clip(nominal_vmax * (1.0 - 0.65 * active_risk), 0.46, nominal_vmax))

        w_cmd = branch_b_base._pure_pursuit_steering(x, y, yaw, target_y)
        return v_cmd, w_cmd, wire_bytes, decode_ms_2lane


@dataclass
class CodecBurstEpisodeRecord:
    seed: int
    l_burst: int
    l_burst_mode: str
    embodiment_id: str
    method: str
    codec: str
    budget_bytes: int
    success: bool
    catastrophic: bool
    progress_pct: float
    final_x_m: float
    final_sim_time_s: float
    interventions: int
    energy_mp: float
    peak_slip: float
    peak_mz: float
    median_policy_hz: float
    packets_sent: int
    packets_dropped: int
    empirical_drop_rate: float
    packets_delivered: int
    mean_bad_burst_len: float
    initial_outage_s: float
    p50_aoi_s: Optional[float]
    p95_aoi_s: Optional[float]
    max_aoi_s: Optional[float]
    tx_wire_bytes_total: int
    rx_fresh_wire_bytes_total: int
    actual_tx_kbps: float
    actual_2lane_5hz_kbps: float
    effective_rx_kbps: float
    mean_frame_bytes: float
    max_frame_bytes: int
    mtu_fragments_per_frame: float
    scene_50reg_equiv_bytes: float
    scene_50reg_equiv_mtu_frags: float
    mean_encode_ms_2lane: float
    mean_decode_ms_2lane: Optional[float]
    measured_codec_roundtrip_ms_2lane: float
    codec_roundtrip_ms_injected_in_aoi: float
    effective_p95_aoi_plus_codec_ms: Optional[float]
    natural_dynamics_failure: bool = False
    safety_constraint_violation: bool = False
    telemetry_peak_slip: float = 0.0
    telemetry_peak_mz: float = 0.0


def _build_codec_wvn_train_site_prior(
    *,
    scene: UniversalSceneSpec,
    codec_name: str,
    max_frame_bytes: int,
    seed: int,
    prior_dir: Path = DEFAULT_WVN_PRIOR_DIR,
    avif_speed: int = 8,
    overwrite: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit & atomically cache WVN prior strictly on disjoint Isaac 4.5 RTX train sites (`site_000..003`)."""
    safe_dir = _require_nas_path(prior_dir)
    safe_dir.mkdir(parents=True, exist_ok=True)
    cache_path = safe_dir / f"wvn_prior_{codec_name}_{int(max_frame_bytes)}b_seed{int(seed)}.npz"
    if cache_path.is_file() and (not overwrite):
        with np.load(cache_path) as data:
            return data["X"].astype(np.float32), data["y"].astype(np.float32)

    ctrl_tmp = StrongCodecWVNController(
        codec_name=codec_name,
        max_frame_bytes=max_frame_bytes,
        use_uav_lwir=True,
        seed=seed,
        avif_speed=avif_speed,
        skip_synth_prior=True,
    )
    arch_map = {a.name: a for a in base_bench._HELDOUT_TRAIN_ARCHETYPES}
    train_sites = ["site_000", "site_001", "site_002", "site_003"]
    train_observers = [AerialNadirImageObserver(split="train", site_id=sid) for sid in train_sites]
    rng = np.random.default_rng(node024._stable_seed(seed, "wvn_train_sites_prior"))

    def _arch_target_risk(arch: Any) -> float:
        risks = []
        for emb_id in base_bench.COHORT_GROUPS["train"]:
            mu_r = load_embodiment_mu_16d(emb_id, cohort_yaml=node024.DEFAULT_COHORT_YAML)
            risks.append(float(base_bench._archetype_contact_outcome(arch, float(mu_r[0]), float(mu_r[12]) > 0.5)[3]))
        return float(np.percentile(risks, 75))

    x_list: List[np.ndarray] = []
    y_list: List[float] = []
    for z in scene.trap_zones:
        cx, cy, _ = z.center_xyz
        sx, sy, _ = z.size_xyz
        arch = arch_map[node024._ZONE_TO_OFFLINE_ARCHETYPE[z.zone_id]]
        tgt = _arch_target_risk(arch)
        for s_obs in train_observers:
            for _ in range(8):
                px = float(cx + rng.uniform(-0.35 * sx, 0.35 * sx))
                py = float(cy + rng.uniform(-0.35 * sy, 0.35 * sy))
                alt = float(rng.choice([25.0, 35.0, 45.0]))
                rgb96 = s_obs.crop_rgb_patches_u8(np.array([[px, py, 0.0]], dtype=np.float32), uav_altitude_m=alt, rng=rng)[0]
                rgb64 = np.asarray(Image.fromarray(rgb96).resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
                dt = node024._sample_tile_lwir_delta_c(s_obs, (px, py), uav_alt_m=alt, rng=rng)
                feat, _ = ctrl_tmp.encode_decode_lane_feat(rgb64, dt)
                x_list.append(feat)
                y_list.append(tgt)

    bg_tgt = _arch_target_risk(arch_map["firm_dirt_track"])
    for s_obs in train_observers:
        for gx in np.linspace(2.0, 86.0, 12):
            if any(abs(gx - z.center_xyz[0]) <= 0.55 * z.size_xyz[0] for z in scene.trap_zones):
                continue
            for gy in (-3.5, 3.5):
                alt = float(rng.choice([25.0, 35.0, 45.0]))
                rgb96 = s_obs.crop_rgb_patches_u8(np.array([[float(gx), float(gy), 0.0]], dtype=np.float32), uav_altitude_m=alt, rng=rng)[0]
                rgb64 = np.asarray(Image.fromarray(rgb96).resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
                dt = node024._sample_tile_lwir_delta_c(s_obs, (float(gx), float(gy)), uav_alt_m=alt, rng=rng)
                feat, _ = ctrl_tmp.encode_decode_lane_feat(rgb64, dt)
                x_list.append(feat)
                y_list.append(bg_tgt)

    x_arr = np.stack(x_list, axis=0).astype(np.float32)
    y_arr = np.asarray(y_list, dtype=np.float32)
    tmp_npz = cache_path.with_name(f".{cache_path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp_npz, X=x_arr, y=y_arr)
    os.replace(tmp_npz, cache_path)
    return x_arr, y_arr


def _run_codec_wvn_burst_episode(
    *,
    env: CrossUmweltMuJoCoEnv,
    scene: UniversalSceneSpec,
    eval_observer: AerialNadirImageObserver,
    wvn_prior_xy: Tuple[np.ndarray, np.ndarray],
    embodiment_id: str,
    method: str,
    l_burst: int,
    seed: int,
    avif_speed: int = 8,
) -> CodecBurstEpisodeRecord:
    """Run a 200 Hz episode at node_024's 400 ms RF latency and report CPU codec timing separately."""
    codec_name, max_frame_bytes, enforce_60kbps_mtu = PART_B_METHOD_SPECS[method]
    ch_seed = node024._stable_seed(seed, embodiment_id, f"L{l_burst}", "ge_channel")
    obs_seed = node024._stable_seed(seed, embodiment_id, f"L{l_burst}", "obs")
    rng_obs = np.random.default_rng(obs_seed)

    ctrl_wvn = StrongCodecWVNController(
        codec_name=codec_name,
        max_frame_bytes=max_frame_bytes,
        use_uav_lwir=True,
        seed=seed,
        avif_speed=avif_speed,
        skip_synth_prior=True,
    )
    x_pr, y_pr = wvn_prior_xy
    ctrl_wvn.apply_prior(x_pr, y_pr)
    codec_rt_ms = ctrl_wvn.calibrate_codec_roundtrip_ms(seed=seed)

    ge_cfg = GilbertElliottConfig(
        l_burst=int(l_burst),
        target_loss_rate=0.50,
        comm_latency_ms=400.0,
        buffer_capacity=256,
        seed=ch_seed,
    )
    channel = GilbertElliottChannelBuffer(ge_cfg)

    mu_raw = load_embodiment_mu_16d(embodiment_id, cohort_yaml=node024.DEFAULT_COHORT_YAML)
    base_mass_kg = float(mu_raw[0])
    is_quad = float(mu_raw[12]) > 0.5
    nominal_vmax = min(2.2, max(1.3, float(mu_raw[7]) * 0.65))

    env.reset()
    env.data.qpos[0] = 0.0
    env.data.qpos[1] = 3.5
    mujoco.mj_forward(env.model, env.data)

    driver = base_bench._MuJoCoActuatorDriver(env, mu_raw)
    goal_x = base_bench._compute_corridor_goal_x(scene)
    sim_dt = float(env.model.opt.timestep)
    control_dt = 0.20  # 5 Hz Tx clock identical to node_024
    substeps_per_tick = max(1, int(round(control_dt / sim_dt)))
    effective_control_dt = substeps_per_tick * sim_dt
    max_ticks = int(math.ceil(base_bench.EPISODE_SIM_HORIZON_S / effective_control_dt))

    interventions = 0
    catastrophic = False
    natural_dynamics_failure = False
    safety_constraint_violation = False
    in_catastrophic_contact = False
    energy_mp = 0.0
    peak_slip = 0.0
    peak_mz = 0.0
    telemetry_peak_slip = 0.0
    telemetry_peak_mz = 0.0
    hz_samples: List[float] = []
    frame_bytes_list: List[int] = []
    enc_ms_list: List[float] = []
    dec_ms_list: List[float] = []
    obs_stall = 0.0

    in_flight_pkt: Optional[Dict[str, Any]] = None
    in_flight_slots_rem: int = 0
    in_flight_bytes_rem: int = 0
    in_flight_corrupted: bool = False

    for _tick in range(max_ticks):
        sim_t = float(env.data.time)
        pos = env.data.xpos[env.base_body_id].copy()
        x, y = float(pos[0]), float(pos[1])
        _, _, yaw = base_bench._quat_to_rpy(env.data.qpos[3:7])

        if (not enforce_60kbps_mtu) or (in_flight_pkt is None):
            look_x = min(x + 10.5, 89.0)
            pts_lanes = np.array([[look_x, -3.5, 0.0], [look_x, 3.5, 0.0]], dtype=np.float32)
            rgb_patches = eval_observer.crop_rgb_patches_u8(pts_lanes, uav_altitude_m=35.0, rng=rng_obs)
            rgb_neg = (
                rgb_patches[0][:64, :64]
                if rgb_patches.shape[1] == 64
                else np.asarray(
                    Image.fromarray(rgb_patches[0]).resize((64, 64), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
            )
            rgb_pos = (
                rgb_patches[1][:64, :64]
                if rgb_patches.shape[1] == 64
                else np.asarray(
                    Image.fromarray(rgb_patches[1]).resize((64, 64), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
            )
            dt_neg = node024._sample_tile_lwir_delta_c(eval_observer, (look_x, -3.5), uav_alt_m=35.0, rng=rng_obs)
            dt_pos = node024._sample_tile_lwir_delta_c(eval_observer, (look_x, 3.5), uav_alt_m=35.0, rng=rng_obs)

            pkt = ctrl_wvn.encode_uav_packet(
                lane_rgb_crops=(rgb_neg, rgb_pos),
                lane_lwir_deltas=(dt_neg, dt_pos),
                look_x=look_x,
                sent_timestamp_s=sim_t,
            )
            frame_bytes_list.append(int(pkt["wire_bytes"]))
            enc_ms_list.append(float(pkt["encode_ms_2lane"]))
            if not enforce_60kbps_mtu:
                channel.send(sim_t, pkt, wire_bytes=int(pkt["wire_bytes"]))
            else:
                in_flight_pkt = pkt
                in_flight_bytes_rem = int(pkt["wire_bytes"])
                in_flight_slots_rem = max(
                    1, int(math.ceil(in_flight_bytes_rem / float(node024.TACTICAL_RF_MTU_BYTES)))
                )
                in_flight_corrupted = False

        if enforce_60kbps_mtu and in_flight_pkt is not None:
            frag_bytes = min(node024.TACTICAL_RF_MTU_BYTES, in_flight_bytes_rem)
            if in_flight_slots_rem > 1:
                slot_good = channel.advance_markov_slot(sim_t)
                channel.tx_wire_bytes_total += frag_bytes
                in_flight_corrupted = in_flight_corrupted or (not slot_good)
                in_flight_slots_rem -= 1
                in_flight_bytes_rem -= frag_bytes
            else:
                if in_flight_corrupted:
                    channel.advance_markov_slot(sim_t)
                    channel.tx_wire_bytes_total += frag_bytes
                else:
                    prev_tx_bytes = int(channel.tx_wire_bytes_total)
                    full_frame_bytes = int(in_flight_pkt["wire_bytes"])
                    channel.send(sim_t, in_flight_pkt, wire_bytes=full_frame_bytes)
                    channel.tx_wire_bytes_total = prev_tx_bytes + frag_bytes
                in_flight_pkt = None
                in_flight_slots_rem = 0
                in_flight_bytes_rem = 0
                in_flight_corrupted = False

        t_act = time.perf_counter()
        rx = channel.receive_with_aoi(sim_t)
        fresh_pkt = rx.payload if rx.is_fresh else None
        h_lo = base_bench._scene_terrain_height(scene, x - 0.5, y)
        h_hi = base_bench._scene_terrain_height(scene, x + 0.5, y)
        local_slope_deg = float(math.degrees(math.atan(abs(h_hi - h_lo))))
        v_cmd, w_cmd, _wb, dec_ms = ctrl_wvn.act(
            x=x,
            y=y,
            yaw=yaw,
            nominal_vmax=nominal_vmax,
            obs_stall=obs_stall,
            fresh_packet=fresh_pkt,
            local_slope_deg=local_slope_deg,
        )
        if dec_ms is not None:
            dec_ms_list.append(dec_ms)
        hz_samples.append(1.0 / max(time.perf_counter() - t_act, 1e-6))

        step_out = base_bench._step_mujoco_tick(
            env=env,
            scene=scene,
            driver=driver,
            v_cmd=v_cmd,
            w_cmd=w_cmd,
            substeps_per_tick=substeps_per_tick,
            drift_enabled=True,
            is_quad=is_quad,
            base_mass_kg=base_mass_kg,
            hist_buf=None,
        )
        energy_mp += float(step_out["tick_power_j"]) / max(base_mass_kg * 9.81, 1.0)
        peak_slip = max(peak_slip, float(step_out["score_slip"]))
        peak_mz = max(peak_mz, float(step_out["score_mz"]))
        telemetry_peak_slip = max(telemetry_peak_slip, float(step_out["obs_slip"]))
        telemetry_peak_mz = max(telemetry_peak_mz, float(step_out["obs_mz"]))
        if bool(step_out.get("step_natural_dynamics_failure", False)):
            natural_dynamics_failure = True
        if bool(step_out.get("step_safety_constraint_violation", False)):
            safety_constraint_violation = True

        v_act = math.hypot(float(env.data.qvel[0]), float(env.data.qvel[1]))
        obs_stall = float(np.clip(1.0 - v_act / max(v_cmd, 0.25), 0.0, 1.0))
        here_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        ctrl_wvn.update_online_contact(here_rgb, y, float(step_out["obs_slip"]), obs_stall, is_quad)

        if step_out["step_catastrophic"]:
            catastrophic = True
            if not in_catastrophic_contact:
                interventions += 1
                in_catastrophic_contact = True
            break
        in_catastrophic_contact = False

        if float(env.data.xpos[env.base_body_id][0]) >= goal_x:
            break

    final_x = float(env.data.xpos[env.base_body_id][0])
    final_t = float(env.data.time)
    success = (final_x >= goal_x) and (not catastrophic)
    st = channel.stats()
    mean_fb = float(np.mean(frame_bytes_list)) if frame_bytes_list else 0.0
    max_fb = int(np.max(frame_bytes_list)) if frame_bytes_list else 0
    mtu_frags = (
        float(np.mean([math.ceil(b / float(node024.TACTICAL_RF_MTU_BYTES)) for b in frame_bytes_list]))
        if frame_bytes_list
        else 0.0
    )
    scene_50reg_bytes = 25.0 * mean_fb
    scene_50reg_frags = (
        float(np.mean([math.ceil((25.0 * b) / float(node024.TACTICAL_RF_MTU_BYTES)) for b in frame_bytes_list]))
        if frame_bytes_list
        else 0.0
    )
    actual_2lane_5hz_kbps = round(mean_fb * 8.0 * 5.0 / 1000.0, 2)
    actual_tx_kbps = round(float(st["tx_wire_bytes_total"]) * 8.0 / max(final_t, 1e-6) / 1000.0, 2)
    eff_rx_kbps = round(float(st["rx_fresh_wire_bytes_total"]) * 8.0 / max(final_t, 1e-6) / 1000.0, 2)
    pkts_deliv = int(st["packets_delivered"])
    if pkts_deliv == 0:
        init_out_s = round(final_t, 4)
        p50_aoi: Optional[float] = None
        p95_aoi: Optional[float] = None
        max_aoi: Optional[float] = None
    else:
        init_out_s = float(st["initial_outage_s"])
        p50_aoi = float(st["p50_aoi_s"])
        p95_aoi = float(st["p95_aoi_s"])
        max_aoi = float(st["max_aoi_s"])

    mean_enc_ms = float(np.mean(enc_ms_list)) if enc_ms_list else 0.0
    mean_dec_ms = round(float(np.mean(dec_ms_list)), 3) if dec_ms_list else None

    return CodecBurstEpisodeRecord(
        seed=int(seed),
        l_burst=int(l_burst),
        l_burst_mode=str(st["l_burst_mode"]),
        embodiment_id=embodiment_id,
        method=method,
        codec=codec_name,
        budget_bytes=int(max_frame_bytes),
        success=bool(success),
        catastrophic=bool(catastrophic),
        progress_pct=round(float(np.clip(100.0 * final_x / max(goal_x, 1e-6), 0.0, 100.0)), 2),
        final_x_m=round(final_x, 3),
        final_sim_time_s=round(final_t, 3),
        interventions=int(interventions),
        energy_mp=round(float(energy_mp), 3),
        peak_slip=round(float(peak_slip), 4),
        peak_mz=round(float(peak_mz), 4),
        median_policy_hz=round(float(np.median(hz_samples)) if hz_samples else 0.0, 2),
        packets_sent=int(st["packets_sent"]),
        packets_dropped=int(st["packets_dropped"]),
        empirical_drop_rate=float(st["empirical_drop_rate"]),
        packets_delivered=pkts_deliv,
        mean_bad_burst_len=float(st["mean_bad_burst_len"]),
        initial_outage_s=init_out_s,
        p50_aoi_s=p50_aoi,
        p95_aoi_s=p95_aoi,
        max_aoi_s=max_aoi,
        tx_wire_bytes_total=int(st["tx_wire_bytes_total"]),
        rx_fresh_wire_bytes_total=int(st["rx_fresh_wire_bytes_total"]),
        actual_tx_kbps=actual_tx_kbps,
        actual_2lane_5hz_kbps=actual_2lane_5hz_kbps,
        effective_rx_kbps=eff_rx_kbps,
        mean_frame_bytes=round(mean_fb, 1),
        max_frame_bytes=max_fb,
        mtu_fragments_per_frame=round(mtu_frags, 3),
        scene_50reg_equiv_bytes=round(scene_50reg_bytes, 1),
        scene_50reg_equiv_mtu_frags=round(scene_50reg_frags, 3),
        mean_encode_ms_2lane=round(mean_enc_ms, 3),
        mean_decode_ms_2lane=mean_dec_ms,
        measured_codec_roundtrip_ms_2lane=round(codec_rt_ms, 3),
        codec_roundtrip_ms_injected_in_aoi=0.0,
        effective_p95_aoi_plus_codec_ms=round(1000.0 * p95_aoi + codec_rt_ms, 3) if p95_aoi is not None else None,
        natural_dynamics_failure=bool(
            natural_dynamics_failure
            or ((not success) and (not catastrophic) and final_t >= base_bench.EPISODE_SIM_HORIZON_S - 1e-3)
        ),
        safety_constraint_violation=bool(safety_constraint_violation),
        telemetry_peak_slip=round(float(telemetry_peak_slip), 4),
        telemetry_peak_mz=round(float(telemetry_peak_mz), 4),
    )


def _is_valid_complete_part_b_shard(
    shard_path: Path,
    *,
    seed: int,
    l_burst: int,
    embodiments: Sequence[str],
    methods: Sequence[str],
) -> bool:
    if not shard_path.is_file():
        return False
    try:
        data = _strict_json_loads(shard_path.read_text(encoding="utf-8"))
        if int(data.get("seed", -1)) != int(seed) or int(data.get("l_burst", -1)) != int(l_burst):
            return False
        expected_keys = {(int(seed), int(l_burst), str(e), str(m)) for e in embodiments for m in methods}
        found_keys = {
            (int(ep["seed"]), int(ep["l_burst"]), str(ep["embodiment_id"]), str(ep["method"]))
            for ep in data.get("episodes", [])
        }
        return found_keys == expected_keys and len(data.get("episodes", [])) == len(expected_keys) and all(
            ep.get("codec_roundtrip_ms_injected_in_aoi") == 0.0 and "measured_codec_roundtrip_ms_2lane" in ep
            for ep in data.get("episodes", [])
        )
    except Exception:
        return False


def _prepare_all_wvn_priors(
    *,
    seeds: Sequence[int],
    methods: Sequence[str],
    prior_dir: Path = DEFAULT_WVN_PRIOR_DIR,
    avif_speed: int = 8,
    overwrite: bool = False,
) -> List[str]:
    _enforce_nice_ge_10()
    scene = build_default_cross_umwelt_scene()
    built: List[str] = []
    pairs = sorted({(PART_B_METHOD_SPECS[m][0], PART_B_METHOD_SPECS[m][1]) for m in methods})
    for codec_name, max_b in pairs:
        for s in seeds:
            t0 = time.perf_counter()
            x_arr, _ = _build_codec_wvn_train_site_prior(
                scene=scene,
                codec_name=codec_name,
                max_frame_bytes=max_b,
                seed=int(s),
                prior_dir=prior_dir,
                avif_speed=avif_speed,
                overwrite=overwrite,
            )
            p = prior_dir / f"wvn_prior_{codec_name}_{int(max_b)}b_seed{int(s)}.npz"
            built.append(str(p))
            print(
                f"[Prior] {p.name}: N={x_arr.shape[0]} D={x_arr.shape[1]} ({time.perf_counter() - t0:.2f}s)",
                flush=True,
            )
    return built


def run_part_b_shards(
    *,
    seeds: Sequence[int] = DEFAULT_PART_B_SEEDS,
    burst_lengths: Sequence[int] = DEFAULT_PART_B_BURST_LENGTHS,
    embodiments: Sequence[str] = DEFAULT_PART_B_EMBODIMENTS,
    methods: Sequence[str] = DEFAULT_PART_B_METHODS,
    shard_dir: Path = DEFAULT_SHARD_DIR,
    prior_dir: Path = DEFAULT_WVN_PRIOR_DIR,
    avif_speed: int = 8,
    overwrite: bool = False,
) -> List[Path]:
    """Run Part B closed-loop episodes sharded atomically as `shard_seed{s}_L{L}.json`."""
    _enforce_nice_ge_10()
    safe_shard_dir = _require_nas_path(shard_dir)
    safe_shard_dir.mkdir(parents=True, exist_ok=True)
    scene = build_default_cross_umwelt_scene()
    eval_observer = AerialNadirImageObserver(split="eval", site_id="site_004")

    envs: Dict[str, CrossUmweltMuJoCoEnv] = {}
    for emb_id in embodiments:
        cand_a = PROJECT_ROOT / "assets" / "u_physreuse" / "mjcf" / f"cross_umwelt_{emb_id}.xml"
        cand_b = NAS_ROOT / "scratch" / "u_physreuse_tmp" / "mjcf" / f"cross_umwelt_{emb_id}.xml"
        if cand_a.is_file():
            xml_path = cand_a
        elif cand_b.is_file():
            xml_path = cand_b
        else:
            xml_path = base_bench._ensure_mjcf_path(scene, emb_id)
        envs[emb_id] = CrossUmweltMuJoCoEnv(xml_path, scene, embodiment_id=emb_id)

    written: List[Path] = []
    for s in seeds:
        priors_by_pair: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}
        for m in methods:
            cname, max_b, _ = PART_B_METHOD_SPECS[m]
            if (cname, max_b) not in priors_by_pair:
                priors_by_pair[(cname, max_b)] = _build_codec_wvn_train_site_prior(
                    scene=scene,
                    codec_name=cname,
                    max_frame_bytes=max_b,
                    seed=int(s),
                    prior_dir=prior_dir,
                    avif_speed=avif_speed,
                    overwrite=False,
                )

        for lb in burst_lengths:
            shard_path = safe_shard_dir / f"shard_seed{int(s)}_L{int(lb)}.json"
            if (not overwrite) and _is_valid_complete_part_b_shard(
                shard_path, seed=int(s), l_burst=int(lb), embodiments=embodiments, methods=methods
            ):
                print(f"[PartB] Skipping existing complete shard {shard_path.name}", flush=True)
                written.append(shard_path)
                continue

            t0 = time.perf_counter()
            episodes: List[Dict[str, Any]] = []
            for emb_id in embodiments:
                env = envs[emb_id]
                for meth in methods:
                    cname, max_b, _ = PART_B_METHOD_SPECS[meth]
                    rec = _run_codec_wvn_burst_episode(
                        env=env,
                        scene=scene,
                        eval_observer=eval_observer,
                        wvn_prior_xy=priors_by_pair[(cname, max_b)],
                        embodiment_id=emb_id,
                        method=meth,
                        l_burst=int(lb),
                        seed=int(s),
                        avif_speed=avif_speed,
                    )
                    episodes.append(asdict(rec))
                    p95_s = f"{rec.p95_aoi_s:.2f}s" if rec.p95_aoi_s is not None else "N/A"
                    print(
                        f"[seed={s} L={lb:2d} {emb_id:28s} {meth:24s}] "
                        f"SR={int(rec.success)} prog={rec.progress_pct:5.1f}% cat={int(rec.catastrophic)} "
                        f"fb={rec.mean_frame_bytes:7.1f}B frags={rec.mtu_fragments_per_frame:.2f} "
                        f"rt={rec.measured_codec_roundtrip_ms_2lane:5.2f}ms p95_aoi={p95_s}",
                        flush=True,
                    )

            shard_payload = {
                "part": "part_b_shard",
                "seed": int(s),
                "l_burst": int(lb),
                "embodiments": list(embodiments),
                "methods": list(methods),
                "avif_speed": int(avif_speed),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "episodes": episodes,
            }
            _atomic_write_json(shard_path, shard_payload)
            written.append(shard_path)
    return written


# ---------------------------------------------------------------------------
# Aggregation & Markdown Report Generation
# ---------------------------------------------------------------------------

def _load_node024_reference(node024_path: Path) -> Dict[str, Any]:
    raw = _strict_json_loads(node024_path.read_text(encoding="utf-8"))
    ref_eps = [
        ep
        for ep in raw.get("episodes", [])
        if ep.get("method") in ("arm2_pq16_aoi", "arm2_pq8_aoi", "jpeg_wvn_50kb_uav_lwir")
    ]
    return {
        "report_path": str(node024_path),
        "report_sha256": _file_sha256(node024_path),
        "by_l_burst": raw["by_l_burst"],
        "episodes_subset": ref_eps,
    }


def aggregate_node033_results(
    *,
    part_a_json: Path = DEFAULT_PART_A_OUT,
    shard_dir: Path = DEFAULT_SHARD_DIR,
    node016_report: Path = DEFAULT_NODE016_REPORT,
    node024_report: Path = DEFAULT_NODE024_REPORT,
    out_json: Path = DEFAULT_REPORT_JSON,
    out_md: Path = DEFAULT_REPORT_MD,
    expected_seeds: Optional[Sequence[int]] = None,
    expected_burst_lengths: Optional[Sequence[int]] = None,
    expected_embodiments: Optional[Sequence[str]] = None,
    expected_methods: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Combine Part A + all Part B shards + locked `node_016` & `node_024` baselines with strict completeness."""
    part_a_data = _strict_json_loads(part_a_json.read_text(encoding="utf-8")) if part_a_json.is_file() else None
    node016_ref = _load_node016_reference(node016_report)
    node024_ref = _load_node024_reference(node024_report)

    shard_files = sorted(shard_dir.glob("shard_seed*_L*.json"))
    if not shard_files:
        raise FileNotFoundError(f"No Part B shard_seed*_L*.json files found in {shard_dir}")

    all_eps: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[int, int, str, str]] = set()
    for sf in shard_files:
        sdata = _strict_json_loads(sf.read_text(encoding="utf-8"))
        for ep in sdata.get("episodes", []):
            if ep.get("codec_roundtrip_ms_injected_in_aoi") != 0.0 or "measured_codec_roundtrip_ms_2lane" not in ep:
                raise ValueError(f"Part B shard {sf.name} predates the matched 400 ms RF protocol")
            key = (int(ep["seed"]), int(ep["l_burst"]), str(ep["embodiment_id"]), str(ep["method"]))
            if key in seen_keys:
                raise ValueError(f"Duplicate Part B episode key {key} in {sf.name}")
            seen_keys.add(key)
            all_eps.append(ep)

    seeds = sorted(set(int(e["seed"]) for e in all_eps)) if expected_seeds is None else sorted(set(int(s) for s in expected_seeds))
    burst_lengths = (
        sorted(set(int(e["l_burst"]) for e in all_eps))
        if expected_burst_lengths is None
        else sorted(set(int(lb) for lb in expected_burst_lengths))
    )
    embodiments = (
        [e_id for e_id in DEFAULT_PART_B_EMBODIMENTS if any(e["embodiment_id"] == e_id for e in all_eps)]
        if expected_embodiments is None
        else list(expected_embodiments)
    )
    methods = (
        [m for m in DEFAULT_PART_B_METHODS if any(e["method"] == m for e in all_eps)]
        if expected_methods is None
        else list(expected_methods)
    )

    expected_keys = {
        (int(s), int(lb), str(emb), str(meth))
        for s in seeds
        for lb in burst_lengths
        for emb in embodiments
        for meth in methods
    }
    if seen_keys != expected_keys:
        raise ValueError(
            f"Part B Cartesian completeness check failed! "
            f"missing={sorted(expected_keys - seen_keys)[:10]} (total missing={len(expected_keys - seen_keys)}), "
            f"extra={sorted(seen_keys - expected_keys)[:10]}"
        )

    # Index node_024 reference seed-level SRs for exact paired contrasts on matching (seed, L_burst, embodiments)
    ref_eps_by_m_lb_s: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = {}
    emb_set = set(embodiments)
    for ep in node024_ref["episodes_subset"]:
        if ep["embodiment_id"] in emb_set:
            k_ref = (str(ep["method"]), int(ep["l_burst"]), int(ep["seed"]))
            ref_eps_by_m_lb_s.setdefault(k_ref, []).append(ep)

    matched_reference_episodes: Dict[str, List[Dict[str, Any]]] = {}
    by_l_burst: Dict[str, Any] = {}
    for lb in burst_lengths:
        lb_key = f"L_burst={lb}"
        lb_eps = [e for e in all_eps if int(e["l_burst"]) == lb]
        meth_summary: Dict[str, Any] = {}
        per_seed_sr_map: Dict[str, Dict[int, float]] = {}

        node024_reference: Dict[str, Any] = {}
        ref_seed_srs: Dict[str, List[float]] = {}
        for ref_m in ("arm2_pq16_aoi", "arm2_pq8_aoi", "jpeg_wvn_50kb_uav_lwir"):
            ref_by_seed = [ref_eps_by_m_lb_s.get((ref_m, lb, s), []) for s in seeds]
            if any(len(eps) != len(emb_set) or {e["embodiment_id"] for e in eps} != emb_set for eps in ref_by_seed):
                continue
            ref_eps = [e for eps in ref_by_seed for e in eps]
            matched_reference_episodes.setdefault(ref_m, []).extend(ref_eps)
            ref_srs = [100.0 * float(np.mean([bool(e["success"]) for e in eps])) for eps in ref_by_seed]
            ref_seed_srs[ref_m] = ref_srs
            ref_deliv = [e for e in ref_eps if int(e["packets_delivered"]) > 0 and e["p50_aoi_s"] is not None]
            node024_reference[ref_m] = {
                "sr_pct_mean": round(float(np.mean(ref_srs)), 2),
                "sr_pct_std": round(float(np.std(ref_srs, ddof=1 if len(seeds) > 1 else 0)), 2),
                "catastrophic_pct_mean": round(float(np.mean([
                    100.0 * float(np.mean([bool(e["catastrophic"]) for e in eps])) for eps in ref_by_seed
                ])), 2),
                "p95_aoi_s_mean": round(float(np.mean([e["p95_aoi_s"] for e in ref_deliv])), 4) if ref_deliv else None,
                "delivery_episode_rate_pct": round(100.0 * len(ref_deliv) / len(ref_eps), 2),
                "num_episodes": len(ref_eps),
                "actual_2lane_5hz_kbps": round(float(np.mean([e["actual_2lane_5hz_kbps"] for e in ref_eps])), 2),
                "actual_tx_kbps": round(float(np.mean([e["actual_tx_kbps"] for e in ref_eps])), 2),
            }

        for m in methods:
            m_eps = [e for e in lb_eps if e["method"] == m]
            seed_sr_dict: Dict[int, float] = {}
            seed_cats: List[float] = []
            seed_progs: List[float] = []
            for s in seeds:
                se = [e for e in m_eps if int(e["seed"]) == s]
                seed_sr_dict[s] = 100.0 * float(np.mean([1.0 if e["success"] else 0.0 for e in se]))
                seed_cats.append(100.0 * float(np.mean([1.0 if e["catastrophic"] else 0.0 for e in se])))
                seed_progs.append(float(np.mean([e["progress_pct"] for e in se])))

            per_seed_sr_map[m] = seed_sr_dict
            seed_srs = [seed_sr_dict[s] for s in seeds]
            ddof = 1 if len(seed_srs) > 1 else 0
            sr_ci = _bootstrap_ci95(seed_srs, seed=2026 + lb)
            deliv_eps = [e for e in m_eps if int(e["packets_delivered"]) > 0 and e["p50_aoi_s"] is not None]
            eff_stale = [
                float(e["p95_aoi_s"])
                if (int(e["packets_delivered"]) > 0 and e["p95_aoi_s"] is not None)
                else float(e["final_sim_time_s"])
                for e in m_eps
            ]

            # Paired contrasts vs node_024 references (matched on exact seeds & embodiments)
            paired_vs_n24: Dict[str, Any] = {}
            for ref_m, ref_srs in ref_seed_srs.items():
                diffs = [seed_sr_dict[s] - r_sr for s, r_sr in zip(seeds, ref_srs)]
                ci_lo, ci_hi = _bootstrap_ci95(diffs, seed=3500 + lb)
                paired_vs_n24[f"minus_{ref_m}_pp"] = round(float(np.mean(diffs)), 2)
                paired_vs_n24[f"minus_{ref_m}_ci95_pp"] = [ci_lo, ci_hi]

            dec_ms_samples = [e["mean_decode_ms_2lane"] for e in m_eps if e["mean_decode_ms_2lane"] is not None]
            p95_plus_codec = [e["effective_p95_aoi_plus_codec_ms"] for e in deliv_eps]
            meth_summary[m] = {
                "codec": m_eps[0]["codec"],
                "budget_bytes": int(m_eps[0]["budget_bytes"]),
                "num_episodes": len(m_eps),
                "num_seeds_covered": len(seeds),
                "zero_delivery_episodes": len(m_eps) - len(deliv_eps),
                "delivery_episode_rate_pct": round(100.0 * len(deliv_eps) / max(len(m_eps), 1), 2),
                "sr_pct_mean": round(float(np.mean(seed_srs)), 2),
                "sr_pct_std": round(float(np.std(seed_srs, ddof=ddof)), 2),
                "sr_ci95_pct": [sr_ci[0], sr_ci[1]],
                "sr_wilson_ci95_pct": list(_wilson_ci95_pct(sum(1 for e in m_eps if e["success"]), len(m_eps))),
                "catastrophic_pct_mean": round(float(np.mean(seed_cats)), 2),
                "natural_dynamics_failure_pct": round(
                    100.0 * sum(1 for e in m_eps if e["natural_dynamics_failure"]) / len(m_eps), 2
                ) if all(e.get("natural_dynamics_failure") is not None for e in m_eps) else None,
                "safety_constraint_violation_pct": round(
                    100.0 * sum(1 for e in m_eps if e["safety_constraint_violation"]) / len(m_eps), 2
                ) if all(e.get("safety_constraint_violation") is not None for e in m_eps) else None,
                "telemetry_peak_slip_mean": round(
                    float(np.mean([e["telemetry_peak_slip"] for e in m_eps])), 4
                ) if all(e.get("telemetry_peak_slip") is not None for e in m_eps) else None,
                "catastrophic_pct_std": round(float(np.std(seed_cats, ddof=ddof)), 2),
                "progress_pct_mean": round(float(np.mean(seed_progs)), 2),
                "empirical_drop_rate_mean": round(float(np.mean([e["empirical_drop_rate"] for e in m_eps])), 4),
                "mean_bad_burst_len": round(float(np.mean([e["mean_bad_burst_len"] for e in m_eps])), 3),
                "initial_outage_s_mean": round(float(np.mean([e["initial_outage_s"] for e in m_eps])), 4),
                "p50_aoi_s_mean": round(float(np.mean([float(e["p50_aoi_s"]) for e in deliv_eps])), 4) if deliv_eps else None,
                "p95_aoi_s_mean": round(float(np.mean([float(e["p95_aoi_s"]) for e in deliv_eps])), 4) if deliv_eps else None,
                "max_aoi_s_mean": round(float(np.mean([float(e["max_aoi_s"]) for e in deliv_eps])), 4) if deliv_eps else None,
                "effective_staleness_s_mean": round(float(np.mean(eff_stale)), 4),
                "actual_tx_kbps": round(float(np.mean([e["actual_tx_kbps"] for e in m_eps])), 2),
                "actual_2lane_5hz_kbps": round(float(np.mean([e["actual_2lane_5hz_kbps"] for e in m_eps])), 2),
                "effective_rx_kbps": round(float(np.mean([e["effective_rx_kbps"] for e in m_eps])), 2),
                "mean_frame_bytes": round(float(np.mean([e["mean_frame_bytes"] for e in m_eps])), 1),
                "max_frame_bytes": int(np.max([e["max_frame_bytes"] for e in m_eps])),
                "mtu_fragments_per_frame_mean": round(float(np.mean([e["mtu_fragments_per_frame"] for e in m_eps])), 3),
                "scene_50reg_equiv_bytes_mean": round(float(np.mean([e["scene_50reg_equiv_bytes"] for e in m_eps])), 1),
                "scene_50reg_equiv_mtu_frags_mean": round(
                    float(np.mean([e["scene_50reg_equiv_mtu_frags"] for e in m_eps])), 3
                ),
                "mean_encode_ms_2lane": round(float(np.mean([e["mean_encode_ms_2lane"] for e in m_eps])), 3),
                "mean_decode_ms_2lane": round(float(np.mean(dec_ms_samples)), 3) if dec_ms_samples else None,
                "measured_codec_roundtrip_ms_2lane": round(
                    float(np.mean([e["measured_codec_roundtrip_ms_2lane"] for e in m_eps])), 3
                ),
                "effective_p95_aoi_plus_codec_ms": round(float(np.mean(p95_plus_codec)), 3) if p95_plus_codec else None,
                "codec_roundtrip_ms_injected_in_aoi_mean": round(
                    float(np.mean([e["codec_roundtrip_ms_injected_in_aoi"] for e in m_eps])), 3
                ),
                "energy_mp_mean": round(float(np.mean([e["energy_mp"] for e in m_eps])), 2),
                "median_policy_hz": round(float(np.median([e["median_policy_hz"] for e in m_eps])), 2),
                "per_embodiment_sr_pct": {
                    eid: round(
                        100.0 * float(np.mean([1.0 if e["success"] else 0.0 for e in m_eps if e["embodiment_id"] == eid])),
                        2,
                    )
                    for eid in embodiments
                },
                "paired_contrasts_vs_node024": paired_vs_n24,
            }

        by_l_burst[lb_key] = {
            "l_burst": lb,
            "l_burst_mode": "iid_control" if lb == 1 else "markov_burst",
            "base_comm_latency_ms": 400.0,
            "target_loss_rate": 0.50,
            "methods": meth_summary,
            "node024_reference": node024_reference,
        }

    mtu_bytes = node024.TACTICAL_RF_MTU_BYTES
    comparison_lines = [f"The RF MTU budget is {mtu_bytes:,} B."]
    for method, label in (
        ("jpeg_wvn_1500b_uav_lwir", "1-MTU JPEG"),
        ("webp_wvn_1500b_uav_lwir", "1-MTU WebP"),
        ("avif_wvn_1500b_uav_lwir", "1-MTU AVIF"),
        ("arm2_pq8_aoi", "PQ-8+AoI"),
        ("arm2_pq16_aoi", "PQ-16+AoI"),
        ("jpeg_wvn_50kb_uav_lwir", "50 KB JPEG"),
    ):
        episodes = [e for e in all_eps if e["method"] == method]
        if episodes:
            frame_bytes = [e["mean_frame_bytes"] for e in episodes]
        else:
            episodes = matched_reference_episodes.get(method, [])
            if len(episodes) != len(seeds) * len(embodiments) * len(burst_lengths):
                continue
            frame_bytes = [
                e["tx_wire_bytes_total"] / e["packets_sent"] for e in episodes
                if e.get("tx_wire_bytes_total") is not None and e.get("packets_sent", 0) > 0
            ]
        successes = sum(bool(e["success"]) for e in episodes)
        line = f"{label} succeeded in {successes}/{len(episodes)} episodes"
        if len(frame_bytes) == len(episodes):
            line += f", with a measured mean of {np.mean(frame_bytes):.1f} B per 2-lane frame"
        comparison_lines.append(line + ".")
    comparison_lines.append("Episode counts describe the observed outcomes.")
    comparison_lines.append("50-region byte and fragment estimates are linear extrapolations from 2-lane measurements.")

    report = {
        "node": "node_033_webp_avif_strong_codec_baselines",
        "benchmark": "Strong Modern Image Codec Baselines (JPEG, WebP, AVIF) + Decode-Then-CLIP-Mid",
        "part_a": part_a_data,
        "node016_reference": node016_ref,
        "node024_reference_meta": {
            "report_path": node024_ref["report_path"],
            "report_sha256": node024_ref["report_sha256"],
        },
        "evidence_tier": "sim_closed_loop_control",
        "sensor_domain": "sim_rendered_sensor",
        "is_real_world_field_data": False,
        "scientific_interpretation_note": " ".join(comparison_lines),
        "part_b": {
            "seeds": seeds,
            "num_seeds": len(seeds),
            "burst_lengths": burst_lengths,
            "embodiments": embodiments,
            "methods": methods,
            "total_episodes": len(all_eps),
            "shared_rf_mtu_bytes": node024.TACTICAL_RF_MTU_BYTES,
            "shared_rf_capacity_kbps": round(node024.TACTICAL_RF_MTU_BYTES * 8.0 * 5.0 / 1000.0, 1),
            "by_l_burst": by_l_burst,
            "episodes": all_eps,
        },
    }
    _atomic_write_json(out_json, report)

    # Render concise Markdown report
    lines = [
        "# `node_033`: Modern Codec Baselines (JPEG, WebP, AVIF) & Decode-Then-CLIP Summary",
        "",
    ]
    if part_a_data is not None:
        pq_lat = part_a_data["pq_latency_benchmark"]
        clip_lat = part_a_data["clip_latency_benchmark"]
        n16_codecs = part_a_data["node016_reference_clip_vit_b32"]["codecs"]
        lines.extend([
            "## Part A: Offline Equal-Byte Rate-Distortion & Receiver-Compute Pareto (`CLIP-ViT-B/32`)",
            "",
            f"- **U-PhysReuse Reference (`node_016`)**: `PQ-8` (`1.00 KB/50-reg`) = **{n16_codecs['pq8']['arm2_true_acc']['mean']*100:.2f}%**, `PQ-16` (`1.50 KB/50-reg`) = **{n16_codecs['pq16']['arm2_true_acc']['mean']*100:.2f}%**, `Arm 1 Oracle` = **{part_a_data['node016_reference_clip_vit_b32']['arm1_lossless_lwir_oracle']['mean']*100:.2f}%**",
            f"- **CPU Receiver Latency (`8-region` frame)**: `PQ-8` unpack+lookup = **{pq_lat['pq8']['8_regions']['unpack_lookup_ms_mean']:.3f} ms**, `PQ-16` = **{pq_lat['pq16']['8_regions']['unpack_lookup_ms_mean']:.3f} ms** vs `CLIP-ViT-B/32` batched 8-crop extraction = **{clip_lat['clip_extract_ms_batch8_frame_mean']:.1f} ms**",
            "",
            "| Codec | Modality | Budget (B) | Measured (B) | CNN Arm2 (%) | Decode+CLIP Arm2 (%) | Decode+CLIP Δ_causal | Single-Shot Enc (ms) | Dec (ms) | Rx Total (ms) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for cname in part_a_data["codecs"]:
            for mod in part_a_data["modalities"]:
                for b_val in part_a_data["budgets_bytes"]:
                    entry = part_a_data["results"][cname][mod][f"{int(b_val)}b"]
                    a1 = entry["protocol_a1_lightweight_cnn"]
                    a2 = entry["protocol_a2_decode_then_clip_mid"]
                    ws = entry["wire_stats_eval"]
                    lines.append(
                        f"| `{cname}` | `{mod}` | {b_val} | {ws['mean_measured_frame_bytes']:.1f} | "
                        f"{a1['arm2_true_acc']['mean']*100:.2f} ± {a1['arm2_true_acc']['std']*100:.2f} | "
                        f"**{a2['arm2_true_acc']['mean']*100:.2f} ± {a2['arm2_true_acc']['std']*100:.2f}** | "
                        f"{a2['delta_causal_pp']['mean']:+.1f} pp | "
                        f"{ws['mean_single_shot_encode_ms']:.2f} | {ws['mean_decode_ms']:.2f} | "
                        f"{a2['total_rx_compute_ms_per_8crop_frame']:.1f} |"
                    )
        lines.append("")

    lines.extend([
        "## Part B: Closed-Loop 200 Hz MuJoCo + Chrono SCM Gilbert-Elliott Burst Stress",
        "",
        f"- **Design**: `{len(seeds)}` seeds × `{len(burst_lengths)}` burst lengths `{burst_lengths}` × `{len(embodiments)}` embodiments × `{len(methods)}` methods = **`{len(all_eps)}` episodes** (`400.0 ms` RF delay matched to `node_024`, `50%` steady loss, `1,500 B` MTU = `60.0 kbps`).",
        "",
        report["scientific_interpretation_note"],
        "",
        "Measured 2-lane CPU codec roundtrip is reported separately. The RF model includes 0.0 ms of codec time.",
        "",
        "| `L_burst` | Method | Frame (B) | Frags/2L | 50-Reg Equiv (KB / Frags) | SR (%) | Deliv Ep% | p95 AoI (s) | Measured Enc+Dec (ms) | p95 AoI + Codec (ms) | Δ vs `Arm 2 PQ-16` | Δ vs `50KB JPEG` |",
        "| :---: | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for lb in burst_lengths:
        lb_key = f"L_burst={lb}"
        blk = by_l_burst[lb_key]
        for ref_m in ("arm2_pq16_aoi", "arm2_pq8_aoi", "jpeg_wvn_50kb_uav_lwir"):
            if ref_m in blk["node024_reference"]:
                rm = blk["node024_reference"][ref_m]
                p95_s = f"{rm['p95_aoi_s_mean']:.2f}" if rm["p95_aoi_s_mean"] is not None else "N/A"
                lines.append(
                    f"| `{lb}` | *[node_024]* `{ref_m}` | — | — | — | **{rm['sr_pct_mean']:.2f} ± {rm['sr_pct_std']:.2f}** | "
                    f"{rm['delivery_episode_rate_pct']:.1f}% | {p95_s} | — | — | — | — |"
                )
        for m in methods:
            ms = blk["methods"][m]
            pc = ms["paired_contrasts_vs_node024"]
            d16 = f"{pc['minus_arm2_pq16_aoi_pp']:+.1f} pp" if "minus_arm2_pq16_aoi_pp" in pc else "—"
            dj = f"{pc['minus_jpeg_wvn_50kb_uav_lwir_pp']:+.1f} pp" if "minus_jpeg_wvn_50kb_uav_lwir_pp" in pc else "—"
            p95_s = f"{ms['p95_aoi_s_mean']:.2f}" if ms["p95_aoi_s_mean"] is not None else "N/A"
            p95_plus_codec = ms["effective_p95_aoi_plus_codec_ms"]
            p95_plus_codec_ms = f"{p95_plus_codec:.2f}" if p95_plus_codec is not None else "N/A"
            lines.append(
                f"| `{lb}` | `{m}` | {ms['mean_frame_bytes']:.1f} | {ms['mtu_fragments_per_frame_mean']:.2f} | "
                f"{ms['scene_50reg_equiv_bytes_mean']/1000.0:.1f} KB / {ms['scene_50reg_equiv_mtu_frags_mean']:.1f} | "
                f"**{ms['sr_pct_mean']:.2f} ± {ms['sr_pct_std']:.2f}** | {ms['delivery_episode_rate_pct']:.1f}% | "
                f"{p95_s} | {ms['measured_codec_roundtrip_ms_2lane']:.2f} | {p95_plus_codec_ms} | {d16} | {dj} |"
            )

    _atomic_write_text(out_md, "\n".join(lines) + "\n")
    return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_list(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def main() -> None:
    _enforce_nice_ge_10()
    _assert_zero_gt_reads_in_script()
    torch.set_num_threads(1)

    p = argparse.ArgumentParser(
        description="node_033: Strong Modern Codec Baselines (JPEG, WebP, AVIF) & Decode-Then-CLIP"
    )
    p.add_argument("--part-a", action="store_true", help="Run Part A offline equal-byte Pareto")
    p.add_argument("--prepare-priors", action="store_true", help="Pre-build disjoint site_000..003 WVN priors")
    p.add_argument("--part-b", action="store_true", help="Run Part B closed-loop burst stress shards")
    p.add_argument("--aggregate", action="store_true", help="Aggregate Part A + Part B shards + node_016/node_024")
    p.add_argument("--smoke", action="store_true", help="Fast end-to-end smoke test under NAS scratch")

    p.add_argument("--part-a-out", type=Path, default=DEFAULT_PART_A_OUT)
    p.add_argument("--seed-out-dir", type=Path, default=DEFAULT_SHARD_DIR)
    p.add_argument("--prior-dir", type=Path, default=DEFAULT_WVN_PRIOR_DIR)
    p.add_argument("--out-json", type=Path, default=DEFAULT_REPORT_JSON)
    p.add_argument("--out-md", type=Path, default=DEFAULT_REPORT_MD)

    p.add_argument("--seeds", type=str, default=",".join(str(s) for s in DEFAULT_PART_B_SEEDS))
    p.add_argument("--part-a-seeds", type=str, default=",".join(str(s) for s in DEFAULT_PART_A_SEEDS))
    p.add_argument("--budgets", type=str, default=",".join(str(b) for b in DEFAULT_PART_A_BUDGETS_BYTES))
    p.add_argument("--burst-lengths", type=str, default=",".join(str(b) for b in DEFAULT_PART_B_BURST_LENGTHS))
    p.add_argument("--embodiments", type=str, default=",".join(DEFAULT_PART_B_EMBODIMENTS))
    p.add_argument("--methods", type=str, default=",".join(DEFAULT_PART_B_METHODS))
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.smoke:
        smoke_dir = _require_nas_path(DEFAULT_SMOKE_DIR)
        smoke_shards = smoke_dir / "shards"
        smoke_part_a = smoke_dir / "part_a_smoke.json"
        smoke_priors = smoke_dir / "priors"
        smoke_json = smoke_dir / "node033_smoke_report.json"
        smoke_md = smoke_dir / "node033_smoke_report.md"

        print("[SMOKE] Running Part A (seed=[0], budgets=[1500, 10000])...", flush=True)
        run_part_a(
            budgets_bytes=[1500, 10000],
            seeds=[0],
            out_json=smoke_part_a,
        )
        print("[SMOKE] Running Part B (seed=[0], L=[3], sc2i_agv_4wd4ws, all 5 methods)...", flush=True)
        run_part_b_shards(
            seeds=[0],
            burst_lengths=[3],
            embodiments=["sc2i_agv_4wd4ws"],
            methods=list(DEFAULT_PART_B_METHODS),
            shard_dir=smoke_shards,
            prior_dir=smoke_priors,
            overwrite=True,
        )
        print("[SMOKE] Aggregating smoke report...", flush=True)
        agg = aggregate_node033_results(
            part_a_json=smoke_part_a,
            shard_dir=smoke_shards,
            out_json=smoke_json,
            out_md=smoke_md,
            expected_seeds=[0],
            expected_burst_lengths=[3],
            expected_embodiments=["sc2i_agv_4wd4ws"],
            expected_methods=list(DEFAULT_PART_B_METHODS),
        )
        print(
            f"[SMOKE PASS] PartA={smoke_part_a} | PartB episodes={agg['part_b']['total_episodes']} | Report={smoke_json}",
            flush=True,
        )
        return

    if not (args.part_a or args.prepare_priors or args.part_b or args.aggregate):
        p.error("Specify at least one action: --part-a, --prepare-priors, --part-b, --aggregate, or --smoke")

    part_a_seeds = _parse_int_list(args.part_a_seeds)
    budgets = _parse_int_list(args.budgets)
    seeds = _parse_int_list(args.seeds)
    burst_lengths = _parse_int_list(args.burst_lengths)
    embodiments = _parse_str_list(args.embodiments)
    methods = _parse_str_list(args.methods)

    if args.part_a:
        run_part_a(
            budgets_bytes=budgets,
            seeds=part_a_seeds,
            out_json=args.part_a_out,
        )

    if args.prepare_priors:
        _prepare_all_wvn_priors(
            seeds=seeds,
            methods=methods,
            prior_dir=args.prior_dir,
            overwrite=args.overwrite,
        )

    if args.part_b:
        run_part_b_shards(
            seeds=seeds,
            burst_lengths=burst_lengths,
            embodiments=embodiments,
            methods=methods,
            shard_dir=args.seed_out_dir,
            prior_dir=args.prior_dir,
            overwrite=args.overwrite,
        )

    if args.aggregate:
        aggregate_node033_results(
            part_a_json=args.part_a_out,
            shard_dir=args.seed_out_dir,
            out_json=args.out_json,
            out_md=args.out_md,
            expected_seeds=seeds,
            expected_burst_lengths=burst_lengths,
            expected_embodiments=embodiments,
            expected_methods=methods,
        )


if __name__ == "__main__":
    main()
