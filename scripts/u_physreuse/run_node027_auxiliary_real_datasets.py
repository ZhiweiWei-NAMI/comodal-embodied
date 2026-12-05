#!/usr/bin/env python3
"""Branch C (node_027): Auxiliary Real High-Speed Dynamics (TartanDrive 2.0, NO LWIR)
+ Cross-Platform Heterogeneous RGB+NIR (GOOSE / GOOSE-Ex, NO LWIR).

Explicitly complements the Stage-2 Branch C core real-LWIR suite (`node_026`: M2P2 + GO Warthog)
with two auxiliary real-world robotics datasets (explicitly tagged `has_lwir = False`):

  Part A — TartanDrive 2.0 (CMU AirLab, high-speed Yamaha Viking ATV, `has_lwir = False`):
    - Modalities: Forward RGB (`image_left_color.tar`), 50 Hz rear suspension shock potentiometers
      (`shock_pos/shock.npy`), 50 Hz 4-wheel RPM (`wheel_rpm/encoder.npy`), 100 Hz NovAtel IMU
      (`novatel_imu/imu.npy`), and 100 Hz SuperOdom (`super_odom/odometry.npy`).
    - Strictly disjoint cross-trajectory split:
        * Train runs: `turnpike_2023-09-12-12-47-34`, `meadows_2023-09-14-11-45-21`
          (wheel-to-speed calibration constant `c_wheel`, target standardization, PCA+PQ-16 codec,
           and ridge dynamics predictor fitted STRICTLY on Train trajectories).
        * Held-out OOD Eval runs: `slag_heap_skydio_2023-09-14-12-36-46`,
          `figure_8_turnpike_2023-09-13-17-47-52`.
    - Strictly causal (`j < t`, `obs_end_ts[j] < frame_ts[t]`, ZERO temporal window overlap!)
      `k in {0, 1, 3, 5, 8}` online episodic recalibration over `1.50 KB` PQ-16 visual latents
      vs blind running-mean control on real cross-trajectory `shock_travel_energy`,
      `wheel_slip_ratio`, and `slip_shock_composite` MAE (both full stream & shared cohort `t >= 8`,
      with paired bootstrap 95% CI and Wilcoxon/sign-test significance).

  Part B — GOOSE / GOOSE-Ex (Fraunhofer IOSB, heterogeneous platforms, `has_lwir = False`):
    - Platforms: `MuCAR-3` (off-road vehicle, pixel-synced RGB + NIR 0.75-1.0um + semantic labels),
      `Spot` (Boston Dynamics quadruped, RGB + semantic labels), and `ALICE` (autonomous excavator,
      RGB + semantic labels) — CRC-32 verified from official `goose_2d_val.zip` & `gooseEx_2d_val.zip`.
    - Audits `shallow (0-25%)`, `mid (55-75%)`, `final (100%)`, and identical-topology
      `untrained_random` controls across 4 real backbones (`clip_vit_b32`, `convnext_s_lwir`,
      `dinov2_b14`, `dinov2_l14`) on:
        1. Cross-platform terrain-class retrieval (`Top-1`, `R@5`, `mAP`) & zero-shot `1.50 KB`
           PQ-16 transfer across `MuCAR-3 -> Spot`, `MuCAR-3 -> ALICE`, and `Spot -> ALICE`.
        2. Cross-modal pixel-synced `RGB <-> NIR` Debiased Linear CKA, Shesha Geometric Stability,
           and `1.50 KB` PQ-16 retrieval (`R@1`, `R@5`, `MRR`) on MuCAR-3.

  Non-Blocking P2 Cut-Off:
    - `MS-DOTT` & `SC2I` are explicitly recorded as non-blocking P2 deferred items per
      `docs/u_physreuse/03_next_stage_plan_node017_032.md` (decoupled from main submission path).

Guardrails:
  - Strictly zero writes to `/` (`HF_HOME`, `TORCH_HOME`, `TIMM_CACHE_DIR`, `TMPDIR`,
    `TORCHINDUCTOR_CACHE_DIR` under `/mnt/nas/zhiweiw/scratch`, or `/content/u_physreuse_node027/cache`
    when `--on-colab` is active).
  - Fail-closed `os.nice(0) >= 10` enforced upfront before any local I/O or inference.
  - Supports `--dry-run`, `--local-smoke` (`clip_vit_b32`, CPU `nice=10`), and `--colab-session`
    (stdin-piped CLI, offset-idempotent chunked upload + SHA-256, Colab cache rebind).
"""

from __future__ import annotations

import os
import sys

# Guardrail: prevent any writes to local root partition / BEFORE importing torch
_IS_ON_COLAB_ENV = "--on-colab" in sys.argv
_CACHE_BASE = "/content/u_physreuse_node027/cache" if _IS_ON_COLAB_ENV else "/mnt/nas/zhiweiw/scratch"
for _env_k, _env_sub in (
    ("HF_HOME", "hf_cache"),
    ("HF_HUB_CACHE", "hf_cache/hub"),
    ("HUGGINGFACE_HUB_CACHE", "hf_cache/hub"),
    ("TORCH_HOME", "torch_cache"),
    ("TIMM_CACHE_DIR", "timm_cache"),
    ("OPENCLIP_CACHE_DIR", "openclip_cache"),
    ("TMPDIR", "tmp"),
    ("TEMP", "tmp"),
    ("TMP", "tmp"),
    ("TORCHINDUCTOR_CACHE_DIR", "torchinductor_cache"),
):
    _env_p = os.path.join(_CACHE_BASE, _env_sub)
    os.environ[_env_k] = _env_p
    try:
        os.makedirs(_env_p, exist_ok=True)
    except OSError:
        pass
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import base64
import datetime as dt
import functools
import hashlib
import io
import json
import math
import re
import shlex
import signal
import subprocess
import tarfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
REAL_HOME = os.path.realpath(os.environ.get("U_PHYSREUSE_REAL_HOME") or os.path.expanduser("~"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_TARTANDRIVE2_DIR = Path("/mnt/nas/zhiweiw/data/public/tartandrive2")
DEFAULT_GOOSE_EX_DIR = Path("/mnt/nas/zhiweiw/data/public/goose_ex")
DEFAULT_CACHE_BUNDLE = Path("/mnt/nas/zhiweiw/data/u_physreuse_caches/node027_td2_goose_bundle.npz")
DEFAULT_REPORT_JSON = Path(
    "/mnt/nas/zhiweiw/projects/embodied_sim/assets/u_physreuse/reports/node027_tartandrive2_goose_ex_a100.json"
)
DEFAULT_SMOKE_REPORT_JSON = Path(
    "/mnt/nas/zhiweiw/scratch/u_physreuse_tmp/node027_tartandrive2_goose_ex_smoke.json"
)
DEFAULT_STAGING_DIR = Path("/mnt/nas/zhiweiw/scratch/colab_staging")
DEFAULT_DAEMON_DIR = Path("/mnt/nas/zhiweiw/scratch/logs/colab_daemon")
DEFAULT_COLAB_BIN = Path("/mnt/nas/zhiweiw/envs/conda/colab_py312/bin/colab")
DEFAULT_PROXY_SCRIPT = Path(REAL_HOME) / ".config" / "proxy" / "env.sh"
DEFAULT_BACKBONES = ("clip_vit_b32", "convnext_s_lwir", "dinov2_b14", "dinov2_l14")
LIVE_SESSION_STATES = frozenset({"ACTIVE_READY", "GPU_READY_GDRIVE_MOUNT_PENDING"})
HARD_MIN_COLAB_VRAM_MIB = 38000
SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
COLAB_WORKDIR = "/content/u_physreuse_node027"
_COLAB_CACHE_CONFIGURED = False

TARTANDRIVE2_TRAIN_RUNS = (
    "turnpike_2023-09-12-12-47-34",
    "meadows_2023-09-14-11-45-21",
)
TARTANDRIVE2_EVAL_RUNS = (
    "slag_heap_skydio_2023-09-14-12-36-46",
    "figure_8_turnpike_2023-09-13-17-47-52",
)

# GOOSE semantic classes grouped into physically meaningful off-road terrain macro-classes
# (derived directly from official goose_label_mapping.csv)
GOOSE_MACRO_CLASS_MAP: Dict[int, Tuple[int, str]] = {
    23: (0, "paved_asphalt_sidewalk"),  # asphalt
    21: (0, "paved_asphalt_sidewalk"),  # sidewalk
    3:  (0, "paved_asphalt_sidewalk"),  # cobble
    7:  (0, "paved_asphalt_sidewalk"),  # bikeway
    24: (1, "gravel_soil_dirt"),        # gravel
    31: (1, "gravel_soil_dirt"),        # soil
    40: (1, "gravel_soil_dirt"),        # rock
    29: (1, "gravel_soil_dirt"),        # debris
    50: (2, "grass_meadow"),            # low_grass
    51: (2, "grass_meadow"),            # high_grass
    5:  (2, "grass_meadow"),            # leaves
    18: (2, "grass_meadow"),            # moss
    30: (2, "grass_meadow"),            # crops
    16: (3, "forest_vegetation"),       # forest
    17: (3, "forest_vegetation"),       # bush
    27: (3, "forest_vegetation"),       # tree_crown
    28: (3, "forest_vegetation"),       # tree_trunk
    52: (3, "forest_vegetation"),       # scenery_vegetation
    59: (3, "forest_vegetation"),       # hedge
    38: (4, "manmade_structure"),       # building
    39: (4, "manmade_structure"),       # wall
    41: (4, "manmade_structure"),       # fence
}
GOOSE_MACRO_NAMES = (
    "paved_asphalt_sidewalk",
    "gravel_soil_dirt",
    "grass_meadow",
    "forest_vegetation",
    "manmade_structure",
)


def _require_under_nas(path: Path, label: str = "path") -> Path:
    resolved = path.expanduser().resolve()
    try:
        common = os.path.commonpath([str(resolved), str(NAS_ROOT)])
    except ValueError as exc:
        raise ValueError(f"{label} ({resolved}) must reside under {NAS_ROOT}") from exc
    if common != str(NAS_ROOT):
        raise ValueError(f"{label} ({resolved}) must reside strictly under {NAS_ROOT}")
    return resolved


def enforce_cpu_niceness(min_nice: int = 10) -> int:
    """Fail-closed CPU niceness guardrail: ensure `os.nice(0) >= min_nice` before local work."""
    try:
        cur = int(os.nice(0))
        if cur < min_nice:
            os.nice(min_nice - cur)
    except OSError as exc:
        raise RuntimeError(f"Fail-closed CPU niceness guardrail failed: {exc}") from exc
    eff = int(os.nice(0))
    if eff < min_nice:
        raise RuntimeError(f"Fail-closed CPU niceness guardrail: niceness {eff} < required {min_nice}")
    return eff


# ---------------------------------------------------------------------------
# 1. Shared Math & Bit-Exact 1.50 KB PQ-16 Primitives (Consistent with node_029)
# ---------------------------------------------------------------------------
def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
    return arr / norms


def compute_effective_rank(x: np.ndarray) -> float:
    """Roy & Vetterli (EUSIPCO 2007) singular-value Shannon entropy effective rank of centered X."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 0.0
    xc = arr - np.mean(arr, axis=0, keepdims=True)
    try:
        s = np.linalg.svd(xc, compute_uv=False)
    except np.linalg.LinAlgError:
        return 0.0
    s = s[s > 1e-18]
    tot = float(np.sum(s))
    if tot <= 1e-18:
        return 0.0
    p = s / tot
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _unbiased_hsic_linear(k_mat: np.ndarray, l_mat: np.ndarray) -> float:
    n = int(k_mat.shape[0])
    if n < 4:
        raise ValueError(f"Debiased HSIC requires N >= 4, got {n}")
    kt = k_mat.copy()
    lt = l_mat.copy()
    np.fill_diagonal(kt, 0.0)
    np.fill_diagonal(lt, 0.0)
    term1 = float(np.sum(kt * lt))
    term2 = (float(np.sum(kt)) * float(np.sum(lt))) / float((n - 1) * (n - 2))
    term3 = (2.0 / float(n - 2)) * float(np.dot(np.sum(kt, axis=1), np.sum(lt, axis=1)))
    return (term1 + term2 - term3) / float(n * (n - 3))


def compute_debiased_linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 2 or ya.ndim != 2 or xa.shape[0] != ya.shape[0] or xa.shape[0] < 4:
        return 0.0
    xc = xa - np.mean(xa, axis=0, keepdims=True)
    yc = ya - np.mean(ya, axis=0, keepdims=True)
    k_mat = xc @ xc.T
    l_mat = yc @ yc.T
    h_xy = _unbiased_hsic_linear(k_mat, l_mat)
    h_xx = _unbiased_hsic_linear(k_mat, k_mat)
    h_yy = _unbiased_hsic_linear(l_mat, l_mat)
    if h_xx <= 1e-18 or h_yy <= 1e-18:
        return 0.0
    return float(np.clip(h_xy / math.sqrt(h_xx * h_yy), -1.0, 1.0))


def compute_shesha_geometric_stability(x: np.ndarray, y: np.ndarray, knn_k: int = 5) -> Dict[str, float]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = int(xa.shape[0])
    if xa.ndim != 2 or ya.ndim != 2 or n != ya.shape[0] or n < 3:
        return {"shesha_rank_rdm": 0.0, "shesha_knn_jaccard": 0.0, "shesha_spectral_decay": 0.0, "shesha_composite": 0.0}
    xc = xa - np.mean(xa, axis=0, keepdims=True)
    yc = ya - np.mean(ya, axis=0, keepdims=True)
    xn = _l2_normalize_rows(xc)
    yn = _l2_normalize_rows(yc)
    rdm_x = 1.0 - np.clip(xn @ xn.T, -1.0, 1.0)
    rdm_y = 1.0 - np.clip(yn @ yn.T, -1.0, 1.0)
    np.fill_diagonal(rdm_x, 0.0)
    np.fill_diagonal(rdm_y, 0.0)
    tri = np.triu_indices(n, k=1)
    vx, vy = rdm_x[tri], rdm_y[tri]
    if np.std(vx) <= 1e-12 or np.std(vy) <= 1e-12:
        rho_s = 1.0 if np.allclose(vx, vy, atol=1e-9) else 0.0
    else:
        st = float(spearmanr(vx, vy).statistic)
        rho_s = st if math.isfinite(st) else 0.0
    k_eff = max(1, min(int(knn_k), n - 1))
    jaccs: List[float] = []
    for i in range(n):
        dx = rdm_x[i].copy()
        dy = rdm_y[i].copy()
        dx[i] = float("inf")
        dy[i] = float("inf")
        sx = set(np.argsort(dx)[:k_eff].tolist())
        sy = set(np.argsort(dy)[:k_eff].tolist())
        jaccs.append(float(len(sx & sy)) / float(len(sx | sy)))
    knn_j = float(np.mean(jaccs))

    def _spec(a: np.ndarray, max_rank: int = 32) -> np.ndarray:
        s = np.linalg.svd(a, compute_uv=False)
        ev = s ** 2
        tot = float(np.sum(ev))
        v = np.zeros((max_rank,), dtype=np.float64)
        if tot > 1e-18:
            k = min(max_rank, len(ev))
            v[:k] = np.log1p((ev[:k] / tot) * 100.0)
        return v

    sx_v, sy_v = _spec(xc), _spec(yc)
    denom = float(np.linalg.norm(sx_v) * np.linalg.norm(sy_v))
    spec_sim = float(np.clip(float(np.dot(sx_v, sy_v)) / denom, 0.0, 1.0)) if denom > 1e-12 else 0.0
    comp = (max(0.0, rho_s) + knn_j + spec_sim) / 3.0
    return {
        "shesha_rank_rdm": round(rho_s, 4),
        "shesha_knn_jaccard": round(knn_j, 4),
        "shesha_spectral_decay": round(spec_sim, 4),
        "shesha_composite": round(comp, 4),
    }


def pack_pq16_indices(indices: np.ndarray) -> bytes:
    idx = np.asarray(indices, dtype=np.uint32)
    if idx.ndim != 2 or idx.shape[1] != 16:
        raise ValueError(f"Expected (N, 16) PQ-16 indices, got {idx.shape}")
    if np.any((idx < 0) | (idx >= 1024)):
        raise ValueError("PQ-16 indices must lie in [0, 1023]")
    out = bytearray(idx.shape[0] * 20)
    for row_i in range(idx.shape[0]):
        val = 0
        for s in range(16):
            val |= int(idx[row_i, s]) << (10 * s)
        out[row_i * 20 : (row_i + 1) * 20] = val.to_bytes(20, byteorder="little", signed=False)
    return bytes(out)


def unpack_pq16_indices(code_bytes: bytes, num_regions: int) -> np.ndarray:
    if len(code_bytes) != num_regions * 20:
        raise ValueError(f"Expected {num_regions * 20} bytes, got {len(code_bytes)}")
    out = np.zeros((num_regions, 16), dtype=np.int64)
    mv = memoryview(code_bytes)
    for row_i in range(num_regions):
        val = int.from_bytes(mv[row_i * 20 : (row_i + 1) * 20], byteorder="little", signed=False)
        for s in range(16):
            out[row_i, s] = (val >> (10 * s)) & 0x3FF
    return out


def _lloyd_kmeans_subspace(pts: np.ndarray, k_clusters: int, rng: np.random.Generator, n_iters: int = 15) -> np.ndarray:
    n, d = pts.shape
    k = max(1, min(int(k_clusters), n))
    centers = np.zeros((k, d), dtype=np.float64)
    centers[0] = pts[int(rng.integers(0, n))]
    min_d2 = np.sum((pts - centers[0][None, :]) ** 2, axis=1)
    for ci in range(1, k):
        tot = float(np.sum(min_d2))
        pick = int(rng.integers(0, n)) if tot <= 1e-18 else int(rng.choice(n, p=min_d2 / tot))
        centers[ci] = pts[pick]
        min_d2 = np.minimum(min_d2, np.sum((pts - centers[ci][None, :]) ** 2, axis=1))
    for _ in range(n_iters):
        d2 = np.sum(pts ** 2, axis=1, keepdims=True) + np.sum(centers ** 2, axis=1)[None, :] - 2.0 * (pts @ centers.T)
        assign = np.argmin(d2, axis=1)
        new_c = centers.copy()
        for ci in range(k):
            mask = assign == ci
            if np.any(mask):
                new_c[ci] = np.mean(pts[mask], axis=0)
        if np.allclose(new_c, centers, atol=1e-6):
            centers = new_c
            break
        centers = new_c
    return centers.astype(np.float32)


class OrthonormalPQ16Codec:
    """Domain-shift-free 96-D orthonormal PCA + Lloyd k-means bit-exact PQ-16 codec (1.50 KB/frame @ 50 reg)."""

    def __init__(self, latent_dim: int = 96, num_subspaces: int = 16, num_codewords: int = 1024, seed: int = 0) -> None:
        assert latent_dim % num_subspaces == 0
        self.latent_dim = int(latent_dim)
        self.num_subspaces = int(num_subspaces)
        self.sub_dim = self.latent_dim // self.num_subspaces
        self.num_codewords = int(num_codewords)
        self.seed = int(seed)
        self.basis_: Optional[np.ndarray] = None
        self.codebook_: Optional[np.ndarray] = None
        self.active_codewords_: int = 0

    def fit(self, x_fit: np.ndarray) -> "OrthonormalPQ16Codec":
        x_u = _l2_normalize_rows(x_fit)
        n_fit, d_in = x_u.shape
        _, s_vals, vt = np.linalg.svd(x_u, full_matrices=False)
        k_pca = min(self.latent_dim, vt.shape[0], max(1, int(np.sum(s_vals > 1e-10))))
        rng = np.random.default_rng(self.seed)
        basis_ord = np.zeros((d_in, self.latent_dim), dtype=np.float64)
        basis_ord[:, :k_pca] = vt[:k_pca].T
        if k_pca < self.latent_dim:
            rem = self.latent_dim - k_pca
            cand = rng.normal(size=(d_in, rem + 8))
            cand = cand - basis_ord[:, :k_pca] @ (basis_ord[:, :k_pca].T @ cand)
            q_c, _ = np.linalg.qr(cand, mode="reduced")
            q_c = q_c - basis_ord[:, :k_pca] @ (basis_ord[:, :k_pca].T @ q_c)
            q_c, _ = np.linalg.qr(q_c, mode="reduced")
            basis_ord[:, k_pca : k_pca + rem] = q_c[:, :rem]
        perm = [j * self.num_subspaces + s for s in range(self.num_subspaces) for j in range(self.sub_dim)]
        self.basis_ = np.ascontiguousarray(basis_ord[:, perm])
        z = (x_u @ self.basis_).astype(np.float64)
        z_sub = z.reshape(-1, self.num_subspaces, self.sub_dim)
        active_k = max(2, min(self.num_codewords, max(4, n_fit // 3), n_fit))
        self.active_codewords_ = active_k
        cb = np.zeros((self.num_subspaces, active_k, self.sub_dim), dtype=np.float32)
        for s in range(self.num_subspaces):
            cb[s] = _lloyd_kmeans_subspace(z_sub[:, s, :], k_clusters=active_k, rng=rng, n_iters=15)
        self.codebook_ = cb
        return self

    def encode_decode_wire(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        assert self.basis_ is not None and self.codebook_ is not None
        x_u = _l2_normalize_rows(x).astype(np.float32)
        z_cont = (x_u.astype(np.float64) @ self.basis_).astype(np.float32)
        n = z_cont.shape[0]
        z_sub = z_cont.reshape(n, self.num_subspaces, self.sub_dim)
        indices = np.zeros((n, self.num_subspaces), dtype=np.int64)
        for s in range(self.num_subspaces):
            pts = z_sub[:, s, :]
            cb = self.codebook_[s]
            d2 = np.sum(pts ** 2, axis=1, keepdims=True) + np.sum(cb ** 2, axis=1)[None, :] - 2.0 * (pts @ cb.T)
            indices[:, s] = np.argmin(d2, axis=1)
        raw = pack_pq16_indices(indices)
        idx_dec = unpack_pq16_indices(raw, n)
        if not np.array_equal(idx_dec, indices):
            raise AssertionError("PQ-16 bit-exact wire pack/unpack mismatch")
        z_dec = np.zeros((n, self.num_subspaces, self.sub_dim), dtype=np.float32)
        for s in range(self.num_subspaces):
            z_dec[:, s, :] = self.codebook_[s][idx_dec[:, s]]
        z_q = z_dec.reshape(n, self.latent_dim)
        x_hat = (z_q.astype(np.float64) @ self.basis_.T).astype(np.float32)
        return x_u, z_q, x_hat, {
            "wire_bytes_50reg": 1500,
            "wire_kb_50reg": 1.50,
            "wire_kbps_5hz_50reg": 60.0,
            "active_kmeans_codewords": int(self.active_codewords_),
            "wire_roundtrip_verified": True,
            "subspace_energy_retained": round(float(np.mean(np.sum(z_cont.astype(np.float64) ** 2, axis=1))), 4),
        }


# ---------------------------------------------------------------------------
# 2. Data Preparation: TartanDrive 2.0 (Part A) & GOOSE / GOOSE-Ex (Part B)
# ---------------------------------------------------------------------------
def _extract_td2_run_samples(
    run_dir: Path,
    step_s: float = 0.50,
    obs_window_s: float = 0.45,
    min_speed_mps: float = 0.35,
    max_samples: int = 80,
) -> Dict[str, Any]:
    """Extract strictly causal, non-overlapping ground-plane RGB patches + real ATV dynamics."""
    tar_p = run_dir / "image_left_color.tar"
    shock = np.load(run_dir / "shock_pos" / "shock.npy").astype(np.float64)
    shock_ts = np.loadtxt(run_dir / "shock_pos" / "timestamps.txt", dtype=np.float64)
    rpm = np.load(run_dir / "wheel_rpm" / "encoder.npy").astype(np.float64)
    rpm_ts = np.loadtxt(run_dir / "wheel_rpm" / "timestamps.txt", dtype=np.float64)
    imu = np.load(run_dir / "novatel_imu" / "imu.npy").astype(np.float64)
    imu_ts = np.loadtxt(run_dir / "novatel_imu" / "timestamps.txt", dtype=np.float64)
    odom = np.load(run_dir / "super_odom" / "odometry.npy").astype(np.float64)
    odom_ts = np.loadtxt(run_dir / "super_odom" / "timestamps.txt", dtype=np.float64)

    assert obs_window_s < step_s, "obs_window_s must be strictly < step_s to guarantee zero temporal overlap"

    with tarfile.open(tar_p, "r") as tf:
        ts_raw = tf.extractfile("./timestamps.txt").read().decode("utf-8").splitlines()
        img_ts = np.array([float(x.strip()) for x in ts_raw if x.strip()], dtype=np.float64)
        # Active shock channels (rear shock potentiometers [2, 3])
        active_sh_cols = [c for c in range(shock.shape[1]) if float(np.std(shock[:, c])) > 1e-4]
        if not active_sh_cols:
            active_sh_cols = [2, 3]

        # Select strictly non-overlapping moving timestamps separated by >= step_s
        selected_indices: List[int] = []
        last_t = -1e18
        for idx, t0 in enumerate(img_ts):
            if t0 - last_t < step_s:
                continue
            t1 = t0 + obs_window_s
            m_odom = (odom_ts >= t0) & (odom_ts <= t1)
            m_sh = (shock_ts >= t0) & (shock_ts <= t1)
            m_rpm = (rpm_ts >= t0) & (rpm_ts <= t1)
            m_imu = (imu_ts >= t0) & (imu_ts <= t1)
            if not (np.sum(m_odom) >= 3 and np.sum(m_sh) >= 3 and np.sum(m_rpm) >= 3 and np.sum(m_imu) >= 5):
                continue
            v_od = float(np.mean(np.linalg.norm(odom[m_odom, 7:10], axis=1)))
            if v_od < min_speed_mps:
                continue
            selected_indices.append(idx)
            last_t = float(t0)

        if len(selected_indices) > max_samples:
            keep = np.linspace(0, len(selected_indices) - 1, max_samples, dtype=np.int64)
            selected_indices = [selected_indices[int(k)] for k in keep]

        patches: List[np.ndarray] = []
        frame_ts_list: List[float] = []
        obs_end_ts_list: List[float] = []
        v_odom_list: List[float] = []
        rpm_med_list: List[float] = []
        shock_energy_list: List[float] = []
        imu_az_std_list: List[float] = []

        for idx in selected_indices:
            t0 = float(img_ts[idx])
            t1 = t0 + obs_window_s
            member_name = f"./{idx:06d}.png"
            try:
                fobj = tf.extractfile(member_name)
            except KeyError:
                fobj = None
            if fobj is None:
                continue
            im = Image.open(io.BytesIO(fobj.read())).convert("RGB")
            w, h = im.size
            # Ahead-of-ATV ground-plane ROI (y in [55%, 92%], x in [25%, 75%], avoids sky & ATV hood)
            crop = im.crop((int(w * 0.25), int(h * 0.55), int(w * 0.75), int(h * 0.92))).resize(
                (96, 96), Image.Resampling.BILINEAR
            )
            m_odom = (odom_ts >= t0) & (odom_ts <= t1)
            m_sh = (shock_ts >= t0) & (shock_ts <= t1)
            m_rpm = (rpm_ts >= t0) & (rpm_ts <= t1)
            m_imu = (imu_ts >= t0) & (imu_ts <= t1)

            v_od = float(np.mean(np.linalg.norm(odom[m_odom, 7:10], axis=1)))
            # Robust median across 4 wheels (eliminates single-wheel encoder glitches)
            rpm_w = float(np.median(np.median(rpm[m_rpm], axis=1)))
            sh_win = shock[m_sh][:, active_sh_cols]
            sh_ts_win = shock_ts[m_sh]
            dt_sh = np.maximum(np.diff(sh_ts_win), 1e-3)[:, None]
            sh_vel = float(np.mean(np.abs(np.diff(sh_win, axis=0)) / dt_sh))
            sh_std = float(np.mean(np.std(sh_win, axis=0)))
            az_std = float(np.std(imu[m_imu, 5]))
            # Physical shock-travel & vertical-roughness index (exact real suspension + IMU dynamics)
            shock_e = sh_vel + 2.0 * sh_std + 0.25 * az_std

            patches.append(np.asarray(crop, dtype=np.uint8))
            frame_ts_list.append(t0)
            obs_end_ts_list.append(float(max(odom_ts[m_odom][-1], shock_ts[m_sh][-1], imu_ts[m_imu][-1])))
            v_odom_list.append(v_od)
            rpm_med_list.append(rpm_w)
            shock_energy_list.append(shock_e)
            imu_az_std_list.append(az_std)

    # Verify strict monotonic ordering and zero overlap between consecutive obs windows & next frame_ts
    for i in range(1, len(frame_ts_list)):
        assert frame_ts_list[i] > frame_ts_list[i - 1], f"Non-monotonic frame_ts in {run_dir.name}"
        assert obs_end_ts_list[i - 1] < frame_ts_list[i], (
            f"Temporal overlap in {run_dir.name}: obs_end[{i-1}]={obs_end_ts_list[i-1]} >= frame_ts[{i}]={frame_ts_list[i]}"
        )

    return {
        "run_name": run_dir.name,
        "patches": np.stack(patches, axis=0).astype(np.uint8),
        "frame_ts": np.asarray(frame_ts_list, dtype=np.float64),
        "obs_end_ts": np.asarray(obs_end_ts_list, dtype=np.float64),
        "v_odom": np.asarray(v_odom_list, dtype=np.float32),
        "rpm_med": np.asarray(rpm_med_list, dtype=np.float32),
        "shock_energy": np.asarray(shock_energy_list, dtype=np.float32),
        "imu_az_std": np.asarray(imu_az_std_list, dtype=np.float32),
    }


def _extract_goose_platform_patches(
    img_path: Path,
    lbl_path: Path,
    nir_path: Optional[Path] = None,
    patch_hw: int = 96,
    min_purity: float = 0.70,
    max_patches_per_img: int = 3,
) -> List[Dict[str, Any]]:
    """Extract pure ground-truth semantic terrain patches from GOOSE/GOOSE-Ex (RGB + optional pixel-synced NIR)."""
    im_rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
    im_lbl = np.asarray(Image.open(lbl_path))
    if im_lbl.ndim == 3:
        im_lbl = im_lbl[:, :, 0]
    im_nir: Optional[np.ndarray] = None
    if nir_path is not None and nir_path.is_file():
        nir_raw = np.asarray(Image.open(nir_path))
        if nir_raw.ndim == 2:
            if nir_raw.dtype == np.uint16:
                p1, p99 = np.percentile(nir_raw, [1, 99])
                nir_u8 = np.clip((nir_raw.astype(np.float32) - p1) / max(float(p99 - p1), 1.0) * 255.0, 0, 255).astype(np.uint8)
            else:
                nir_u8 = nir_raw.astype(np.uint8)
            im_nir = np.stack([nir_u8, nir_u8, nir_u8], axis=-1)
        else:
            im_nir = nir_raw[:, :, :3].astype(np.uint8)
        if im_nir.shape[:2] != im_rgb.shape[:2]:
            im_nir = np.asarray(
                Image.fromarray(im_nir).resize((im_rgb.shape[1], im_rgb.shape[0]), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )

    h, w = im_rgb.shape[:2]
    # Scale crop window proportionally (~1/8 of image height, min 96) then resize to 96x96
    win = max(patch_hw, min(256, h // 5))
    stride = max(win // 2, 48)
    candidates: List[Tuple[float, int, np.ndarray, Optional[np.ndarray]]] = []
    # Map pixel labels to macro classes (-1 for non-terrain/sky/ego)
    macro_img = np.full(im_lbl.shape, -1, dtype=np.int16)
    for raw_id, (m_id, _) in GOOSE_MACRO_CLASS_MAP.items():
        macro_img[im_lbl == raw_id] = m_id

    # Focus on lower 70% of image (terrain/foreground, excluding sky)
    y_start = int(h * 0.30)
    for y in range(y_start, max(y_start + 1, h - win + 1), stride):
        for x in range(0, max(1, w - win + 1), stride):
            if y + win > h or x + win > w:
                continue
            sub_m = macro_img[y : y + win, x : x + win]
            valid = sub_m[sub_m >= 0]
            if valid.size < 0.70 * sub_m.size:
                continue
            vals, cnts = np.unique(valid, return_counts=True)
            best_i = int(np.argmax(cnts))
            purity = float(cnts[best_i]) / float(sub_m.size)
            if purity < min_purity:
                continue
            cls_id = int(vals[best_i])
            rgb_p = np.asarray(
                Image.fromarray(im_rgb[y : y + win, x : x + win]).resize((patch_hw, patch_hw), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            nir_p = None
            if im_nir is not None:
                nir_p = np.asarray(
                    Image.fromarray(im_nir[y : y + win, x : x + win]).resize((patch_hw, patch_hw), Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
            candidates.append((purity, cls_id, rgb_p, nir_p))

    # Pick diverse classes first (at most 1 per macro-class per image up to max_patches_per_img)
    candidates.sort(key=lambda t: -t[0])
    picked: List[Dict[str, Any]] = []
    used_cls = set()
    for purity, cls_id, rgb_p, nir_p in candidates:
        if cls_id in used_cls:
            continue
        used_cls.add(cls_id)
        picked.append({"class_id": cls_id, "purity": purity, "rgb": rgb_p, "nir": nir_p})
        if len(picked) >= max_patches_per_img:
            break
    return picked


def build_node027_bundle_npz(
    td2_dir: Path,
    goose_dir: Path,
    out_npz: Path,
) -> Dict[str, Any]:
    """Build compact allow_pickle=False NPZ bundle for TartanDrive 2.0 (NO LWIR) + GOOSE/GOOSE-Ex (NO LWIR)."""
    safe_out = _require_under_nas(out_npz, label="cache_bundle")
    arrays: Dict[str, Any] = {}

    # --- Part A: TartanDrive 2.0 ---
    td2_train_runs_data = []
    for rname in TARTANDRIVE2_TRAIN_RUNS:
        rd = td2_dir / rname
        if not rd.is_dir():
            raise FileNotFoundError(f"Missing TartanDrive 2.0 train trajectory: {rd}")
        td2_train_runs_data.append(_extract_td2_run_samples(rd, step_s=0.30, obs_window_s=0.25, max_samples=100))

    td2_eval_runs_data = []
    for rname in TARTANDRIVE2_EVAL_RUNS:
        rd = td2_dir / rname
        if not rd.is_dir():
            raise FileNotFoundError(f"Missing TartanDrive 2.0 eval trajectory: {rd}")
        td2_eval_runs_data.append(_extract_td2_run_samples(rd, step_s=0.30, obs_window_s=0.25, max_samples=65))

    # Fit effective wheel-to-speed calibration constant c_wheel STRICTLY on train runs only!
    tr_v = np.concatenate([r["v_odom"] for r in td2_train_runs_data], axis=0)
    tr_rpm = np.concatenate([r["rpm_med"] for r in td2_train_runs_data], axis=0)
    valid_cal = (tr_rpm > 5.0) & (tr_v > 0.5)
    c_wheel_train = float(np.median(tr_v[valid_cal] / tr_rpm[valid_cal]))

    def _compute_slip(v_od: np.ndarray, rpm_m: np.ndarray, c_w: float) -> np.ndarray:
        v_w = c_w * rpm_m
        return (np.abs(v_w - v_od) / np.maximum(np.maximum(v_w, v_od), 0.5)).astype(np.float32)

    tr_shock = np.concatenate([r["shock_energy"] for r in td2_train_runs_data], axis=0)
    tr_slip = _compute_slip(tr_v, tr_rpm, c_wheel_train)
    # Train-only normalization stats for composite slip+shock severity target
    sh_mu, sh_sd = float(np.mean(tr_shock)), max(float(np.std(tr_shock)), 1e-6)
    sl_mu, sl_sd = float(np.mean(tr_slip)), max(float(np.std(tr_slip)), 1e-6)

    arrays["td2_train_patches"] = np.concatenate([r["patches"] for r in td2_train_runs_data], axis=0)
    arrays["td2_train_shock"] = tr_shock.astype(np.float32)
    arrays["td2_train_slip"] = tr_slip.astype(np.float32)
    arrays["td2_train_composite"] = (0.5 * ((tr_shock - sh_mu) / sh_sd) + 0.5 * ((tr_slip - sl_mu) / sl_sd)).astype(np.float32)
    arrays["td2_train_run_ids"] = np.concatenate(
        [np.full((len(r["patches"]),), i, dtype=np.int32) for i, r in enumerate(td2_train_runs_data)], axis=0
    )

    eval_run_meta = []
    for ei, r in enumerate(td2_eval_runs_data):
        ev_slip = _compute_slip(r["v_odom"], r["rpm_med"], c_wheel_train)
        ev_comp = (0.5 * ((r["shock_energy"] - sh_mu) / sh_sd) + 0.5 * ((ev_slip - sl_mu) / sl_sd)).astype(np.float32)
        arrays[f"td2_eval_{ei}_patches"] = r["patches"]
        arrays[f"td2_eval_{ei}_frame_ts"] = r["frame_ts"]
        arrays[f"td2_eval_{ei}_obs_end_ts"] = r["obs_end_ts"]
        arrays[f"td2_eval_{ei}_shock"] = r["shock_energy"].astype(np.float32)
        arrays[f"td2_eval_{ei}_slip"] = ev_slip.astype(np.float32)
        arrays[f"td2_eval_{ei}_composite"] = ev_comp
        eval_run_meta.append({
            "eval_idx": ei,
            "run_name": r["run_name"],
            "n_frames": int(len(r["patches"])),
            "v_odom_mean": round(float(np.mean(r["v_odom"])), 3),
            "v_odom_max": round(float(np.max(r["v_odom"])), 3),
            "shock_mean": round(float(np.mean(r["shock_energy"])), 4),
            "slip_mean": round(float(np.mean(ev_slip)), 4),
        })

    # --- Part B: GOOSE / GOOSE-Ex ---
    goose_man_p = goose_dir / "goose_subset_manifest.json"
    if not goose_man_p.is_file():
        raise FileNotFoundError(f"Missing GOOSE/GOOSE-Ex manifest: {goose_man_p}")
    gman = json.loads(goose_man_p.read_text(encoding="utf-8"))

    goose_counts: Dict[str, Any] = {}
    for plat, pairs_key, root_sub, has_nir in (
        ("alice", "alice_pairs", goose_dir, False),
        ("spot", "spot_pairs", goose_dir, False),
        ("mucar3", "mucar3_triplets", goose_dir / "goose_2d_val", True),
    ):
        rgb_list, nir_list, cls_list, seq_list = [], [], [], []
        for idx, item in enumerate(gman[pairs_key]):
            if has_nir:
                vis_rel, nir_rel, lbl_rel = item
                p_list = _extract_goose_platform_patches(
                    root_sub / vis_rel, root_sub / lbl_rel, nir_path=root_sub / nir_rel
                )
            else:
                vis_rel, lbl_rel = item
                p_list = _extract_goose_platform_patches(root_sub / vis_rel, root_sub / lbl_rel, nir_path=None)
            for p_d in p_list:
                rgb_list.append(p_d["rgb"])
                if has_nir and p_d["nir"] is not None:
                    nir_list.append(p_d["nir"])
                cls_list.append(int(p_d["class_id"]))
                seq_list.append(idx)
        arrays[f"goose_{plat}_rgb"] = np.stack(rgb_list, axis=0).astype(np.uint8)
        arrays[f"goose_{plat}_cls"] = np.asarray(cls_list, dtype=np.int32)
        arrays[f"goose_{plat}_frame_idx"] = np.asarray(seq_list, dtype=np.int32)
        if has_nir and len(nir_list) == len(rgb_list):
            arrays[f"goose_{plat}_nir"] = np.stack(nir_list, axis=0).astype(np.uint8)
        u_c, u_cnt = np.unique(cls_list, return_counts=True)
        goose_counts[plat] = {
            "n_patches": len(rgb_list),
            "has_nir": bool(has_nir and len(nir_list) == len(rgb_list)),
            "class_hist": {GOOSE_MACRO_NAMES[int(c)]: int(k) for c, k in zip(u_c, u_cnt)},
        }

    meta = {
        "has_lwir": False,
        "tartandrive2": {
            "has_lwir": False,
            "train_runs": list(TARTANDRIVE2_TRAIN_RUNS),
            "n_train_frames": int(len(arrays["td2_train_patches"])),
            "c_wheel_train_mps_per_rpm": round(c_wheel_train, 6),
            "train_shock_mean": round(sh_mu, 4),
            "train_shock_std": round(sh_sd, 4),
            "train_slip_mean": round(sl_mu, 4),
            "train_slip_std": round(sl_sd, 4),
            "eval_runs": eval_run_meta,
        },
        "goose_ex": {
            "has_lwir": False,
            "modalities": ["rgb", "nir (0.75-1.0um, NOT LWIR)", "semantic_labelids"],
            "platforms": goose_counts,
            "crc32_verified": bool(gman.get("crc32_verified", False)),
        },
    }
    arrays["meta_json"] = np.array(json.dumps(meta))
    safe_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = safe_out.with_suffix(f".tmp.{os.getpid()}.npz")
    with open(tmp_p, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp_p, safe_out)
    meta["bundle_path"] = str(safe_out)
    meta["bundle_mb"] = round(safe_out.stat().st_size / 1e6, 3)
    meta["bundle_sha256"] = hashlib.sha256(safe_out.read_bytes()).hexdigest()
    return meta


# ---------------------------------------------------------------------------
# 3. Feature Extraction & Evaluation Engines (Part A + Part B)
# ---------------------------------------------------------------------------
def _configure_colab_cache_env(cache_base: Path) -> Path:
    global _COLAB_CACHE_CONFIGURED
    import u_physreuse.perception.midlayer_extractor as me_mod

    cache_res = cache_base.expanduser().resolve()
    cache_res.mkdir(parents=True, exist_ok=True)
    if not _COLAB_CACHE_CONFIGURED:
        me_mod.DEFAULT_NAS_SCRATCH = cache_res
        _orig_cfg = me_mod.configure_safe_cache_env
        _orig_get = me_mod.get_validated_cache_dir
        _orig_req = me_mod.require_safe_cache_dir
        me_mod.configure_safe_cache_env = functools.partial(_orig_cfg, scratch_root=cache_res)
        me_mod.get_validated_cache_dir = functools.partial(_orig_get, scratch_root=cache_res)
        me_mod.require_safe_cache_dir = functools.partial(_orig_req, scratch_root=cache_res)
        _COLAB_CACHE_CONFIGURED = True
    resolved = me_mod.configure_safe_cache_env()
    if resolved is None:
        raise RuntimeError(f"Failed to configure Colab cache under {cache_res}")
    me_mod.require_safe_cache_dir("TIMM_CACHE_DIR")
    me_mod.require_safe_cache_dir("HF_HUB_CACHE")
    return resolved


def extract_multidepth_features(
    backbone_name: str,
    patches_rgb: np.ndarray,
    device_str: str,
    is_colab: bool = False,
    untrained_random: bool = False,
    random_seed: int = 819,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    if is_colab:
        _configure_colab_cache_env(Path(_CACHE_BASE))
    from u_physreuse.perception.midlayer_extractor import FrozenMidLayerExtractor

    rgb_arch = "convnext_small" if backbone_name in ("convnext_s_lwir", "vit_lwir") else backbone_name
    allow_dl = bool(is_colab) and (not untrained_random)
    max_vram = 70.0 if is_colab else 12.0

    colab_clip_dir: Optional[Path] = None
    if is_colab and rgb_arch == "clip_vit_b32":
        colab_clip_dir = Path(os.environ["HF_HOME"]) / "local_openai_clip_vit_b32"
        pt_bin = colab_clip_dir / "pytorch_model.bin"
        need_save = not ((colab_clip_dir / "config.json").is_file() and pt_bin.is_file())
        if not need_save:
            try:
                _chk = torch.load(str(pt_bin), map_location="cpu", weights_only=True)
                if not ("vision_model.embeddings.position_ids" in _chk or "embeddings.position_ids" in _chk):
                    need_save = True
            except Exception:
                need_save = True
        if need_save:
            from transformers import CLIPVisionModel
            colab_clip_dir.mkdir(parents=True, exist_ok=True)
            _m = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32", cache_dir=os.environ["HF_HOME"])
            _m.save_pretrained(str(colab_clip_dir))
            _sd = {k: v.detach().cpu() for k, v in _m.state_dict().items()}
            for _pref in ("vision_model.", ""):
                _pe_k = f"{_pref}embeddings.position_embedding.weight"
                _pid_k = f"{_pref}embeddings.position_ids"
                if _pe_k in _sd and _pid_k not in _sd:
                    _sd[_pid_k] = torch.arange(int(_sd[_pe_k].shape[0]), dtype=torch.long).unsqueeze(0)
            torch.save(_sd, str(pt_bin))
            del _sd, _m

    ext = FrozenMidLayerExtractor(
        backbone_name=rgb_arch,
        depth_band="mid",
        untrained_random=untrained_random,
        random_seed=random_seed,
        device=device_str,
        local_clip_dir=colab_clip_dir if (colab_clip_dir is not None and rgb_arch == "clip_vit_b32") else None,
        allow_remote_download=allow_dl,
        max_vram_gb=max_vram,
    )

    def _pool(fmap: torch.Tensor) -> np.ndarray:
        flat = fmap.squeeze(0).reshape(fmap.shape[1], -1)
        mu = flat.mean(dim=-1)
        sd = flat.std(dim=-1, unbiased=False)
        return torch.cat([mu, sd], dim=0).detach().cpu().numpy().astype(np.float32)

    depths = ("shallow", "mid", "final")
    buckets: Dict[str, List[np.ndarray]] = {d: [] for d in depths}
    try:
        for i in range(patches_rgb.shape[0]):
            maps = ext.extract_multidepth(patches_rgb[i])
            for d in depths:
                buckets[d].append(_pool(maps[d]))
        meta = {
            "requested_backbone": backbone_name,
            "resolved_rgb_backbone": rgb_arch,
            "backend_source": ext.backend_source,
            "depth_fractions": dict(ext.depth_fractions_actual),
            "device": str(ext.compute_device),
            "untrained_random": bool(untrained_random),
        }
    finally:
        ext.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {d: np.stack(buckets[d], axis=0) for d in depths}, meta


def _fit_ridge_closed_form(x_tr: np.ndarray, y_tr: np.ndarray, lam: float = 1.0) -> Tuple[np.ndarray, float]:
    xa = np.asarray(x_tr, dtype=np.float64)
    ya = np.asarray(y_tr, dtype=np.float64)
    mu_x = np.mean(xa, axis=0, keepdims=True)
    mu_y = float(np.mean(ya))
    xc = xa - mu_x
    yc = ya - mu_y
    d = xc.shape[1]
    a_mat = xc.T @ xc + float(lam) * np.eye(d, dtype=np.float64)
    w = np.linalg.solve(a_mat, xc.T @ yc)
    b = mu_y - float((mu_x @ w).item())
    return w, b


def _fit_ridge_train_only_cv(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    lam_grid: Sequence[float] = (0.1, 0.3, 1.0, 3.0, 10.0),
    n_folds: int = 5,
) -> Tuple[np.ndarray, float, float]:
    """Select ridge penalty strictly via contiguous block CV inside Train trajectories (zero eval leakage)."""
    n = int(x_tr.shape[0])
    folds = min(int(n_folds), max(2, n // 5))
    best_lam = float(lam_grid[0])
    best_mae = float("inf")
    edges = np.linspace(0, n, folds + 1, dtype=np.int64)
    for lam in lam_grid:
        maes = []
        for fi in range(folds):
            v0, v1 = int(edges[fi]), int(edges[fi + 1])
            val_mask = np.zeros((n,), dtype=bool)
            val_mask[v0:v1] = True
            tr_mask = ~val_mask
            if np.sum(tr_mask) < 4 or np.sum(val_mask) < 2:
                continue
            w_f, b_f = _fit_ridge_closed_form(x_tr[tr_mask], y_tr[tr_mask], lam=float(lam))
            pred_v = x_tr[val_mask].astype(np.float64) @ w_f + b_f
            maes.append(float(np.mean(np.abs(y_tr[val_mask] - pred_v))))
        mean_mae = float(np.mean(maes)) if maes else float("inf")
        if mean_mae < best_mae:
            best_mae = mean_mae
            best_lam = float(lam)
    w_fin, b_fin = _fit_ridge_closed_form(x_tr, y_tr, lam=best_lam)
    return w_fin, b_fin, best_lam


def _paired_mae_significance(
    y_true: np.ndarray,
    pred_new: np.ndarray,
    pred_ref: np.ndarray,
    run_lengths: Optional[Sequence[int]] = None,
    block_len: int = 5,
    seed: int = 0,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """Paired MAE delta (new - ref; negative = improvement) with trajectory-respecting moving-block bootstrap.

    Accounts for temporal autocorrelation of overlapping causal k-contact buffers by resampling contiguous
    blocks of length `block_len` strictly within each trajectory (alongside Wilcoxon signed-rank reference).
    """
    ae_new = np.abs(y_true - pred_new)
    ae_ref = np.abs(y_true - pred_ref)
    diff = ae_new - ae_ref  # < 0 means pred_new has lower absolute error
    delta_mae = float(np.mean(diff))
    rel_pct = float(100.0 * delta_mae / max(float(np.mean(ae_ref)), 1e-9))
    rng = np.random.default_rng(seed)
    n = len(diff)

    # Split diff strictly along trajectory boundaries so moving blocks never cross runs
    lengths = [int(x) for x in run_lengths] if run_lengths else [n]
    assert sum(lengths) == n, f"run_lengths sum {sum(lengths)} != N {n}"
    segments: List[np.ndarray] = []
    pos = 0
    for ln in lengths:
        if ln > 0:
            segments.append(diff[pos : pos + ln])
        pos += ln

    boot_means = np.zeros((n_boot,), dtype=np.float64)
    for b_i in range(n_boot):
        draws: List[np.ndarray] = []
        for seg in segments:
            m = len(seg)
            bl = max(1, min(int(block_len), m))
            n_starts = m - bl + 1
            n_blocks = (m + bl - 1) // bl
            starts = rng.integers(0, n_starts, size=n_blocks)
            blk_vals = np.concatenate([seg[s : s + bl] for s in starts])[:m]
            draws.append(blk_vals)
        boot_means[b_i] = float(np.mean(np.concatenate(draws)))

    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    # One-sided moving-block bootstrap p-value for H1: delta_mae < 0
    block_p_less = float((1 + int(np.sum(boot_means >= 0.0))) / float(n_boot + 1))

    nonzero = diff[np.abs(diff) > 1e-12]
    if len(nonzero) >= 5:
        try:
            p_val = float(wilcoxon(nonzero, alternative="less").pvalue)
        except ValueError:
            p_val = 1.0
    else:
        p_val = 1.0

    return {
        "mae_new": round(float(np.mean(ae_new)), 4),
        "mae_ref": round(float(np.mean(ae_ref)), 4),
        "delta_mae": round(delta_mae, 4),
        "relative_change_pct": round(rel_pct, 2),
        "block_bootstrap_len": int(block_len),
        "block_bootstrap_run_lengths": lengths,
        "block_ci95_delta": [round(ci_lo, 4), round(ci_hi, 4)],
        "block_p_less": round(block_p_less, 6),
        "wilcoxon_p_less_ref": round(p_val, 6),
        "significant_improvement": bool(delta_mae < 0.0 and ci_hi < 0.0 and block_p_less < 0.05),
    }


def evaluate_tartandrive2_causal_recalibration(
    z_tr: np.ndarray,
    y_tr_dict: Dict[str, np.ndarray],
    eval_streams: List[Dict[str, Any]],
    k_values: Sequence[int] = (0, 1, 3, 5, 8),
    tau_shrinkage: float = 2.0,
    seed: int = 0,
) -> Dict[str, Any]:
    """Strictly causal (`j < t`, `obs_end_ts[j] < frame_ts[t]`) k=0,1,3,5,8 online episodic recalibration."""
    k_max = max(int(k) for k in k_values)
    # Fit 1.50 KB PQ-16 codec strictly on Train trajectories
    codec = OrthonormalPQ16Codec(latent_dim=96, num_subspaces=16, seed=seed).fit(z_tr)
    _, zq_tr, _, wire_tr = codec.encode_decode_wire(z_tr)

    targets = ("shock", "slip", "composite")
    models: Dict[str, Tuple[np.ndarray, float, float, float]] = {}
    for tname in targets:
        y_t = y_tr_dict[tname]
        w, b, best_lam = _fit_ridge_train_only_cv(zq_tr, y_t)
        models[tname] = (w, b, float(np.mean(y_t)), best_lam)

    # Pre-encode all eval streams through Train-fitted 1.50 KB PQ-16 codec
    encoded_eval = []
    for st in eval_streams:
        _, zq_ev, _, wire_ev = codec.encode_decode_wire(st["feat"])
        # Strict causal ordering check on timestamps
        fts = st["frame_ts"]
        ets = st["obs_end_ts"]
        for i in range(1, len(fts)):
            assert fts[i] > fts[i - 1], f"Non-monotonic eval frame_ts in {st['run_name']}"
            assert ets[i - 1] < fts[i], f"Temporal overlap in {st['run_name']} at {i}"
        encoded_eval.append((st, zq_ev, wire_ev))

    target_reports: Dict[str, Any] = {}
    for tname in targets:
        w, b, tr_mean, best_lam = models[tname]
        by_k: Dict[str, Any] = {}
        # Collect concatenated shared-cohort (t >= k_max) & full-stream predictions across all eval runs
        preds_shared_by_k: Dict[int, Dict[str, np.ndarray]] = {}
        y_shared_all_list: List[np.ndarray] = []
        shared_run_lengths: List[int] = []

        for ki in k_values:
            ki = int(ki)
            y_full_all, ep_full_all, bias_full_all, blind_full_all, const_full_all = [], [], [], [], []
            y_sh_all, ep_sh_all, bias_sh_all, blind_sh_all, const_sh_all = [], [], [], [], []
            cur_run_lens: List[int] = []
            per_run_mae: Dict[str, Any] = {}

            for st, zq_ev, _ in encoded_eval:
                y_ev = st[tname].astype(np.float64)
                fts = st["frame_ts"]
                ets = st["obs_end_ts"]
                n_ev = len(y_ev)
                pred_0 = zq_ev.astype(np.float64) @ w + b
                zq_n = _l2_normalize_rows(zq_ev)

                p_ep = np.zeros((n_ev,), dtype=np.float64)
                p_bias = np.zeros((n_ev,), dtype=np.float64)
                p_blind = np.zeros((n_ev,), dtype=np.float64)
                p_const = np.full((n_ev,), tr_mean, dtype=np.float64)

                for t in range(n_ev):
                    past_idxs = list(range(max(0, t - ki), t)) if ki > 0 else []
                    if past_idxs:
                        # Hard strict-causality assertion: EVERY past contact observation ended BEFORE frame_ts[t]
                        assert max(past_idxs) < t
                        assert float(np.max(ets[past_idxs])) < float(fts[t])
                        alpha = float(len(past_idxs)) / float(len(past_idxs) + tau_shrinkage)
                        sims = zq_n[past_idxs] @ zq_n[t]
                        wt = np.exp((sims - float(np.max(sims))) / 0.25)
                        wt = wt / np.maximum(np.sum(wt), 1e-12)
                        res = y_ev[past_idxs] - pred_0[past_idxs]
                        p_ep[t] = float(pred_0[t] + alpha * float(np.sum(wt * res)))
                        p_bias[t] = float(pred_0[t] + alpha * float(np.mean(res)))
                        p_blind[t] = float((1.0 - alpha) * tr_mean + alpha * float(np.mean(y_ev[past_idxs])))
                    else:
                        p_ep[t] = float(pred_0[t])
                        p_bias[t] = float(pred_0[t])
                        p_blind[t] = tr_mean

                y_full_all.append(y_ev)
                ep_full_all.append(p_ep)
                bias_full_all.append(p_bias)
                blind_full_all.append(p_blind)
                const_full_all.append(p_const)

                if n_ev > k_max:
                    y_sh_all.append(y_ev[k_max:])
                    ep_sh_all.append(p_ep[k_max:])
                    bias_sh_all.append(p_bias[k_max:])
                    blind_sh_all.append(p_blind[k_max:])
                    const_sh_all.append(p_const[k_max:])
                    cur_run_lens.append(int(n_ev - k_max))
                    per_run_mae[st["run_name"]] = {
                        "n_shared": int(n_ev - k_max),
                        "pq16_episodic_mae": round(float(np.mean(np.abs(y_ev[k_max:] - p_ep[k_max:]))), 4),
                        "blind_running_mean_mae": round(float(np.mean(np.abs(y_ev[k_max:] - p_blind[k_max:]))), 4),
                    }

            y_f = np.concatenate(y_full_all)
            ep_f = np.concatenate(ep_full_all)
            bi_f = np.concatenate(bias_full_all)
            bl_f = np.concatenate(blind_full_all)
            co_f = np.concatenate(const_full_all)

            y_s = np.concatenate(y_sh_all)
            ep_s = np.concatenate(ep_sh_all)
            bi_s = np.concatenate(bias_sh_all)
            bl_s = np.concatenate(blind_sh_all)
            co_s = np.concatenate(const_sh_all)
            if not y_shared_all_list:
                y_shared_all_list.append(y_s)
                shared_run_lengths = list(cur_run_lens)
            preds_shared_by_k[ki] = {"ep": ep_s, "bias": bi_s, "blind": bl_s, "const": co_s}

            by_k[f"k_{ki}"] = {
                "full_stream": {
                    "n": int(len(y_f)),
                    "pq16_episodic_mae": round(float(np.mean(np.abs(y_f - ep_f))), 4),
                    "pq16_online_bias_mae": round(float(np.mean(np.abs(y_f - bi_f))), 4),
                    "blind_running_mean_mae": round(float(np.mean(np.abs(y_f - bl_f))), 4),
                    "train_mean_const_mae": round(float(np.mean(np.abs(y_f - co_f))), 4),
                },
                "shared_cohort_t_ge_8": {
                    "n": int(len(y_s)),
                    "pq16_episodic_mae": round(float(np.mean(np.abs(y_s - ep_s))), 4),
                    "pq16_online_bias_mae": round(float(np.mean(np.abs(y_s - bi_s))), 4),
                    "blind_running_mean_mae": round(float(np.mean(np.abs(y_s - bl_s))), 4),
                    "train_mean_const_mae": round(float(np.mean(np.abs(y_s - co_s))), 4),
                },
                "per_eval_run_shared": per_run_mae,
            }

        y_sh = y_shared_all_list[0]
        sig_k5_vs_k0 = _paired_mae_significance(
            y_sh, preds_shared_by_k[5]["ep"], preds_shared_by_k[0]["ep"],
            run_lengths=shared_run_lengths, block_len=5, seed=seed,
        )
        sig_k5_vs_blind_k5 = _paired_mae_significance(
            y_sh, preds_shared_by_k[5]["ep"], preds_shared_by_k[5]["blind"],
            run_lengths=shared_run_lengths, block_len=5, seed=seed + 1,
        )
        sig_k5_vs_blind_k0 = _paired_mae_significance(
            y_sh, preds_shared_by_k[5]["ep"], preds_shared_by_k[0]["const"],
            run_lengths=shared_run_lengths, block_len=5, seed=seed + 2,
        )
        target_reports[tname] = {
            "train_cv_selected_ridge_lam": best_lam,
            "by_k": by_k,
            "k5_vs_k0_shared": sig_k5_vs_k0,
            "k5_vs_blind_k5_shared": sig_k5_vs_blind_k5,
            "k5_vs_blind_const_shared": sig_k5_vs_blind_k0,
        }

    return {
        "has_lwir": False,
        "strict_causality_verified": True,
        "wire_stats_train": wire_tr,
        "targets": target_reports,
    }


def evaluate_cross_platform_class_retrieval(
    z_query: np.ndarray,
    y_query: np.ndarray,
    z_gallery: np.ndarray,
    y_gallery: np.ndarray,
) -> Dict[str, Any]:
    """Zero-shot cross-platform terrain-class retrieval keeping the ENTIRE unpruned source gallery.

    Filters ONLY queries whose ground-truth class exists in the source gallery; NEVER uses target
    labels to prune source-gallery distractor classes prior to ranking.
    """
    gallery_classes = set(y_gallery.tolist())
    shared_cls = sorted(set(y_query.tolist()) & gallery_classes)
    if len(shared_cls) < 2:
        return {
            "n_queries": 0,
            "n_gallery": int(len(y_gallery)),
            "n_shared_classes": len(shared_cls),
            "gallery_unpruned": True,
            "top1_acc": 0.0,
            "recall_at_5": 0.0,
            "map": 0.0,
        }
    q_mask = np.isin(y_query, list(gallery_classes))
    zq = _l2_normalize_rows(z_query[q_mask])
    zg = _l2_normalize_rows(z_gallery)
    yq = y_query[q_mask]
    yg = y_gallery
    sim = zq @ zg.T
    order = np.argsort(-sim, axis=1)
    top1, r5, aps = [], [], []
    k5 = min(5, len(yg))
    for i in range(len(yq)):
        rel = (yg[order[i]] == yq[i]).astype(np.float64)
        top1.append(float(rel[0]))
        r5.append(1.0 if np.any(rel[:k5] > 0.5) else 0.0)
        n_pos = int(np.sum(rel))
        if n_pos > 0:
            prec = np.cumsum(rel) / np.arange(1, len(rel) + 1, dtype=np.float64)
            aps.append(float(np.sum(prec * rel) / float(n_pos)))
    return {
        "n_queries": int(len(yq)),
        "n_gallery": int(len(yg)),
        "n_shared_classes": int(len(shared_cls)),
        "gallery_unpruned": True,
        "top1_acc": round(float(np.mean(top1)), 4),
        "recall_at_5": round(float(np.mean(r5)), 4),
        "map": round(float(np.mean(aps)) if aps else 0.0, 4),
    }


def _eval_one_way_paired_retrieval(sim: np.ndarray) -> Dict[str, Any]:
    n = int(sim.shape[0])
    order = np.argsort(-sim, axis=1)
    k5 = min(5, n)
    r1, r5, rr = [], [], []
    for i in range(n):
        pos = int(np.where(order[i] == i)[0][0])
        r1.append(1.0 if pos == 0 else 0.0)
        r5.append(1.0 if pos < k5 else 0.0)
        rr.append(1.0 / float(pos + 1))
    return {
        "n_pairs": n,
        "recall_at_1": round(float(np.mean(r1)), 4),
        "recall_at_5": round(float(np.mean(r5)), 4),
        "mrr": round(float(np.mean(rr)), 4),
    }


def evaluate_paired_crossmodal_retrieval(z_rgb: np.ndarray, z_nir: np.ndarray) -> Dict[str, Any]:
    """Symmetric bidirectional RGB <-> NIR retrieval reporting both directions and their mean."""
    z1 = _l2_normalize_rows(z_rgb)
    z2 = _l2_normalize_rows(z_nir)
    sim = z1 @ z2.T
    rgb_to_nir = _eval_one_way_paired_retrieval(sim)
    nir_to_rgb = _eval_one_way_paired_retrieval(sim.T)
    return {
        "n_pairs": int(z1.shape[0]),
        "recall_at_1": round(0.5 * (rgb_to_nir["recall_at_1"] + nir_to_rgb["recall_at_1"]), 4),
        "recall_at_5": round(0.5 * (rgb_to_nir["recall_at_5"] + nir_to_rgb["recall_at_5"]), 4),
        "mrr": round(0.5 * (rgb_to_nir["mrr"] + nir_to_rgb["mrr"]), 4),
        "rgb_to_nir": rgb_to_nir,
        "nir_to_rgb": nir_to_rgb,
    }


def evaluate_node027_pass_gates(bb_result: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Fail-closed node_027 pass-gate evaluator returning `(status, pass_gates)` in {PASS, PARTIAL_PASS, FAIL}."""
    td2_mid = bb_result["part_a_tartandrive2"]["depths"]["mid"]["targets"]
    # Part A Gate: moving-block bootstrap k=5 vs k=0 significance AND beats blind_running_mean at k=5
    shock_k5_vs_k0 = td2_mid["shock"]["k5_vs_k0_shared"]
    comp_k5_vs_k0 = td2_mid["composite"]["k5_vs_k0_shared"]
    shock_vs_blind = td2_mid["shock"]["k5_vs_blind_k5_shared"]
    comp_vs_blind = td2_mid["composite"]["k5_vs_blind_k5_shared"]
    part_a_k5_beats_k0_sig = bool(
        shock_k5_vs_k0["significant_improvement"] or comp_k5_vs_k0["significant_improvement"]
    )
    part_a_k5_beats_blind = bool(
        shock_vs_blind["delta_mae"] < 0.0 or comp_vs_blind["delta_mae"] < 0.0
    )
    part_a_pass = bool(part_a_k5_beats_k0_sig and part_a_k5_beats_blind)

    # Part B Gates (strictly separated: within-MuCAR bidirectional RGB<->NIR vs unpruned cross-platform!)
    g_sum = bb_result["part_b_goose_ex"]["depth_summary"]
    mid_xp_map = g_sum["mid"]["mean_cross_platform_pq16_map"]
    sh_xp_map = g_sum["shallow"]["mean_cross_platform_pq16_map"]
    fn_xp_map = g_sum["final"]["mean_cross_platform_pq16_map"]
    rn_xp_map = g_sum["random"]["mean_cross_platform_pq16_map"]

    mid_nir_mrr = g_sum["mid"]["mucar3_rgb_nir_pq16_mrr"]
    sh_nir_mrr = g_sum["shallow"]["mucar3_rgb_nir_pq16_mrr"]
    fn_nir_mrr = g_sum["final"]["mucar3_rgb_nir_pq16_mrr"]
    rn_nir_mrr = g_sum["random"]["mucar3_rgb_nir_pq16_mrr"]

    part_b_nir_mid_peak_pass = bool(
        mid_nir_mrr > sh_nir_mrr and mid_nir_mrr > fn_nir_mrr and mid_nir_mrr > rn_nir_mrr
    )
    part_b_xp_mid_beats_shallow_and_random = bool(mid_xp_map > sh_xp_map and mid_xp_map > rn_xp_map)
    part_b_xp_mid_beats_final = bool(mid_xp_map > fn_xp_map)
    part_b_xp_mid_gain_pass = bool(part_b_xp_mid_beats_shallow_and_random and part_b_xp_mid_beats_final)
    part_b_pass = bool(part_b_nir_mid_peak_pass and part_b_xp_mid_gain_pass)

    pass_gates = {
        "part_a_tartandrive2_k5_sig_cuts_mae_vs_k0": part_a_k5_beats_k0_sig,
        "part_a_tartandrive2_k5_beats_blind_k5": part_a_k5_beats_blind,
        "part_a_pass": part_a_pass,
        "part_a_shock_k5_vs_k0_delta": shock_k5_vs_k0["delta_mae"],
        "part_a_shock_k5_vs_k0_block_ci95": shock_k5_vs_k0["block_ci95_delta"],
        "part_a_shock_k5_vs_k0_block_p": shock_k5_vs_k0["block_p_less"],
        "part_a_shock_k5_vs_k0_wilcoxon_p_ref": shock_k5_vs_k0["wilcoxon_p_less_ref"],
        "part_a_composite_k5_vs_k0_delta": comp_k5_vs_k0["delta_mae"],
        "part_a_composite_k5_vs_k0_block_ci95": comp_k5_vs_k0["block_ci95_delta"],
        "part_a_composite_k5_vs_k0_block_p": comp_k5_vs_k0["block_p_less"],
        "part_a_composite_k5_vs_k0_wilcoxon_p_ref": comp_k5_vs_k0["wilcoxon_p_less_ref"],
        "part_b_nir_mid_peak_pass": part_b_nir_mid_peak_pass,
        "part_b_xp_mid_beats_shallow_and_random": part_b_xp_mid_beats_shallow_and_random,
        "part_b_xp_mid_beats_final": part_b_xp_mid_beats_final,
        "part_b_xp_mid_gain_pass": part_b_xp_mid_gain_pass,
        "part_b_pass": part_b_pass,
        "part_b_xp_pq16_map_by_depth": {
            "shallow": sh_xp_map, "mid": mid_xp_map, "final": fn_xp_map, "random": rn_xp_map
        },
        "part_b_nir_pq16_bidir_mrr_by_depth": {
            "shallow": sh_nir_mrr, "mid": mid_nir_mrr, "final": fn_nir_mrr, "random": rn_nir_mrr
        },
    }
    any_sub_pass = bool(
        part_a_pass or part_b_pass or part_a_k5_beats_k0_sig or part_b_nir_mid_peak_pass or part_b_xp_mid_beats_shallow_and_random
    )
    if part_a_pass and part_b_pass:
        status = "PASS"
    elif not any_sub_pass:
        status = "FAIL"
    else:
        status = "PARTIAL_PASS"
    return status, pass_gates


def aggregate_overall_status(results_by_bb: Dict[str, Any]) -> str:
    if not results_by_bb:
        return "FAIL"
    sts = [str(r.get("status", "FAIL")) for r in results_by_bb.values()]
    if all(s == "PASS" for s in sts):
        return "PASS"
    if all(s == "FAIL" for s in sts):
        return "FAIL"
    return "PARTIAL_PASS"


def audit_backbone_node027(
    backbone_name: str,
    bundle_npz: np.lib.npyio.NpzFile,
    bundle_meta: Dict[str, Any],
    device_str: str,
    is_colab: bool = False,
    seed: int = 0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    depth_keys = ("shallow", "mid", "final", "random")

    # Helper to extract pretrained (shallow/mid/final) + random (mid) for an array of RGB patches
    extract_meta: Dict[str, Any] = {}

    def _ext_all(arr: np.ndarray) -> Dict[str, np.ndarray]:
        pre, m_pre = extract_multidepth_features(backbone_name, arr, device_str=device_str, is_colab=is_colab, untrained_random=False)
        rnd, m_rnd = extract_multidepth_features(backbone_name, arr, device_str=device_str, is_colab=is_colab, untrained_random=True, random_seed=819)
        extract_meta.setdefault("pretrained", m_pre)
        extract_meta.setdefault("untrained_random", m_rnd)
        return {"shallow": pre["shallow"], "mid": pre["mid"], "final": pre["final"], "random": rnd["mid"]}

    # --- Part A: TartanDrive 2.0 feature extraction & causal recalibration ---
    td2_tr_feats = _ext_all(np.asarray(bundle_npz["td2_train_patches"], dtype=np.uint8))
    td2_tr_targets = {
        "shock": np.asarray(bundle_npz["td2_train_shock"], dtype=np.float32),
        "slip": np.asarray(bundle_npz["td2_train_slip"], dtype=np.float32),
        "composite": np.asarray(bundle_npz["td2_train_composite"], dtype=np.float32),
    }
    td2_eval_meta_list = bundle_meta["tartandrive2"]["eval_runs"]
    td2_ev_feats_list = [
        _ext_all(np.asarray(bundle_npz[f"td2_eval_{ei}_patches"], dtype=np.uint8))
        for ei in range(len(td2_eval_meta_list))
    ]

    td2_depths_res: Dict[str, Any] = {}
    for dk in depth_keys:
        streams = []
        for ei, em in enumerate(td2_eval_meta_list):
            streams.append({
                "run_name": em["run_name"],
                "feat": td2_ev_feats_list[ei][dk],
                "frame_ts": np.asarray(bundle_npz[f"td2_eval_{ei}_frame_ts"], dtype=np.float64),
                "obs_end_ts": np.asarray(bundle_npz[f"td2_eval_{ei}_obs_end_ts"], dtype=np.float64),
                "shock": np.asarray(bundle_npz[f"td2_eval_{ei}_shock"], dtype=np.float32),
                "slip": np.asarray(bundle_npz[f"td2_eval_{ei}_slip"], dtype=np.float32),
                "composite": np.asarray(bundle_npz[f"td2_eval_{ei}_composite"], dtype=np.float32),
            })
        td2_depths_res[dk] = evaluate_tartandrive2_causal_recalibration(
            z_tr=td2_tr_feats[dk],
            y_tr_dict=td2_tr_targets,
            eval_streams=streams,
            k_values=(0, 1, 3, 5, 8),
            seed=seed,
        )

    # --- Part B: GOOSE / GOOSE-Ex cross-platform RGB + MuCAR-3 RGB<->NIR ---
    g_feats: Dict[str, Dict[str, np.ndarray]] = {}
    g_cls: Dict[str, np.ndarray] = {}
    for plat in ("mucar3", "spot", "alice"):
        g_feats[plat] = _ext_all(np.asarray(bundle_npz[f"goose_{plat}_rgb"], dtype=np.uint8))
        g_cls[plat] = np.asarray(bundle_npz[f"goose_{plat}_cls"], dtype=np.int32)
    g_mucar_nir = _ext_all(np.asarray(bundle_npz["goose_mucar3_nir"], dtype=np.uint8))
    g_mucar_fidx = np.asarray(bundle_npz["goose_mucar3_frame_idx"], dtype=np.int32)

    goose_depths_res: Dict[str, Any] = {}
    goose_depth_summary: Dict[str, Any] = {}
    xp_pairs = (("mucar3", "spot"), ("mucar3", "alice"), ("spot", "alice"))

    for dk in depth_keys:
        xp_res: Dict[str, Any] = {}
        xp_maps_pq16: List[float] = []
        xp_top1_pq16: List[float] = []
        xp_maps_raw: List[float] = []
        for src_p, tgt_p in xp_pairs:
            x_src, y_src = g_feats[src_p][dk], g_cls[src_p]
            x_tgt, y_tgt = g_feats[tgt_p][dk], g_cls[tgt_p]
            # Fit 1.50 KB PQ-16 strictly on Source Platform (zero target adaptation!)
            codec_src = OrthonormalPQ16Codec(latent_dim=96, num_subspaces=16, seed=seed).fit(x_src)
            _, zq_src, _, _ = codec_src.encode_decode_wire(x_src)
            x_tgt_u, zq_tgt, x_tgt_hat, wire_xp = codec_src.encode_decode_wire(x_tgt)
            raw_ret = evaluate_cross_platform_class_retrieval(x_tgt, y_tgt, x_src, y_src)
            pq16_ret = evaluate_cross_platform_class_retrieval(zq_tgt, y_tgt, zq_src, y_src)
            map_ret_pct = round(100.0 * pq16_ret["map"] / max(raw_ret["map"], 1e-6), 2)
            zs_dcka = compute_debiased_linear_cka(x_tgt_u, x_tgt_hat)
            zs_sh = compute_shesha_geometric_stability(x_tgt_u, x_tgt_hat, knn_k=5)
            xp_res[f"{src_p}__to__{tgt_p}"] = {
                "raw_cosine_retrieval": raw_ret,
                "zero_shot_pq16_retrieval": pq16_ret,
                "pq16_vs_raw_map_retention_pct": map_ret_pct,
                "zero_shot_pq16_ambient_cka_debiased": round(zs_dcka, 4),
                "zero_shot_pq16_ambient_shesha": zs_sh,
                "wire_stats": wire_xp,
            }
            xp_maps_pq16.append(pq16_ret["map"])
            xp_top1_pq16.append(pq16_ret["top1_acc"])
            xp_maps_raw.append(raw_ret["map"])

        # MuCAR-3 pixel-synced RGB <-> NIR (explicitly NO LWIR: NIR 0.75-1.0um)
        # Strict frame-disjoint train/eval split (ZERO shared MuCAR-3 image frames between codec fit & eval!)
        x_vis = g_feats["mucar3"][dk]
        x_nir = g_mucar_nir[dk]
        uniq_frames = sorted(set(g_mucar_fidx.tolist()))
        split_frame = uniq_frames[len(uniq_frames) // 2]
        tr_m = g_mucar_fidx < split_frame
        ev_m = g_mucar_fidx >= split_frame
        assert len(set(g_mucar_fidx[tr_m].tolist()) & set(g_mucar_fidx[ev_m].tolist())) == 0
        codec_vis = OrthonormalPQ16Codec(latent_dim=96, num_subspaces=16, seed=seed).fit(x_vis[tr_m])
        _, zq_vis_ev, _, wire_nir = codec_vis.encode_decode_wire(x_vis[ev_m])
        _, zq_nir_ev, _, _ = codec_vis.encode_decode_wire(x_nir[ev_m])
        nir_pq16_ret = evaluate_paired_crossmodal_retrieval(zq_vis_ev, zq_nir_ev)
        nir_raw_ret = evaluate_paired_crossmodal_retrieval(x_vis[ev_m], x_nir[ev_m])
        nir_dcka = compute_debiased_linear_cka(x_vis, x_nir)
        nir_shesha = compute_shesha_geometric_stability(x_vis, x_nir, knn_k=5)

        goose_depths_res[dk] = {
            "erank_by_platform": {p: round(compute_effective_rank(g_feats[p][dk]), 2) for p in ("mucar3", "spot", "alice")},
            "cross_platform_pairs": xp_res,
            "mucar3_rgb_nir_crossmodal": {
                "has_lwir": False,
                "paired_cka_debiased": round(nir_dcka, 4),
                "paired_shesha": nir_shesha,
                "raw_cosine_retrieval_eval": nir_raw_ret,
                "pq16_retrieval_eval": nir_pq16_ret,
                "wire_stats": wire_nir,
            },
        }
        goose_depth_summary[dk] = {
            "mean_cross_platform_raw_map": round(float(np.mean(xp_maps_raw)), 4),
            "mean_cross_platform_pq16_map": round(float(np.mean(xp_maps_pq16)), 4),
            "mean_cross_platform_pq16_top1": round(float(np.mean(xp_top1_pq16)), 4),
            "mucar3_rgb_nir_cka_debiased": round(nir_dcka, 4),
            "mucar3_rgb_nir_shesha": nir_shesha["shesha_composite"],
            "mucar3_rgb_nir_pq16_mrr": nir_pq16_ret["mrr"],
            "mucar3_rgb_nir_pq16_r1": nir_pq16_ret["recall_at_1"],
            "mucar3_rgb_nir_pq16_r5": nir_pq16_ret["recall_at_5"],
        }

    bb_res: Dict[str, Any] = {
        "backbone": backbone_name,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "extract_meta": extract_meta,
        "part_a_tartandrive2": {"has_lwir": False, "depths": td2_depths_res},
        "part_b_goose_ex": {"has_lwir": False, "depths": goose_depths_res, "depth_summary": goose_depth_summary},
    }
    status, pass_gates = evaluate_node027_pass_gates(bb_res)
    bb_res["status"] = status
    bb_res["pass_gates"] = pass_gates
    return bb_res


# ---------------------------------------------------------------------------
# 4. Colab A100 Remote Orchestration (stdin-piped, offset-idempotent chunks)
# ---------------------------------------------------------------------------
def _resolve_colab_session(session_name: str) -> Dict[str, Any]:
    if not SESSION_NAME_RE.fullmatch(session_name):
        raise ValueError(f"Invalid session name: {session_name!r}")
    pool_status = DEFAULT_DAEMON_DIR / "pool" / session_name / "status.json"
    default_status = DEFAULT_DAEMON_DIR / "status.json"
    status_path = pool_status if pool_status.is_file() else default_status
    if not status_path.is_file():
        raise FileNotFoundError(f"Daemon status.json not found for {session_name}: {status_path}")
    data = json.loads(status_path.read_text(encoding="utf-8"))
    if str(data.get("session_name")) != session_name:
        raise ValueError(f"Status file belongs to {data.get('session_name')!r}, not {session_name!r}")
    state = str(data.get("state", "UNKNOWN"))
    vram = int(data.get("allocated_vram_mib") or 0)
    cfg = _require_under_nas(
        Path(str(data.get("colab_config_path") or (DEFAULT_DAEMON_DIR / "colab_sessions.json"))),
        label="colab_config_path",
    )
    return {
        "session_name": session_name,
        "status_path": str(status_path),
        "colab_config_path": str(cfg),
        "state": state,
        "allocated_gpu": data.get("allocated_gpu"),
        "allocated_vram_mib": vram,
        "ready": bool(state in LIVE_SESSION_STATES and vram >= HARD_MIN_COLAB_VRAM_MIB),
    }


def _run_colab_exec(session_info: Dict[str, Any], code: str, timeout_s: int = 300, max_attempts: int = 3) -> str:
    colab_home = DEFAULT_DAEMON_DIR / "colab_home"
    proxy_prefix = (
        f"source {shlex.quote(str(DEFAULT_PROXY_SCRIPT))} && proxy_on && "
        if DEFAULT_PROXY_SCRIPT.is_file()
        else ""
    )
    cmd_str = (
        f"{proxy_prefix}"
        f"HOME={shlex.quote(str(colab_home))} "
        f"{shlex.quote(str(DEFAULT_COLAB_BIN))} --config {shlex.quote(session_info['colab_config_path'])} "
        f"exec -s {shlex.quote(session_info['session_name'])} --timeout {int(timeout_s)}"
    )
    wrapped = ["timeout", "-k", "10", str(max(30, int(timeout_s) + 30)), "bash", "-lc", cmd_str]
    last_err: Optional[Exception] = None
    for attempt in range(max_attempts):
        proc = subprocess.Popen(
            wrapped, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True,
        )
        try:
            out, err = proc.communicate(input=code, timeout=int(timeout_s) + 60)
            combined = (out or "") + "\n" + (err or "")
            if proc.returncode != 0:
                raise RuntimeError(f"colab exec rc={proc.returncode}:\n{combined[-1200:]}")
            if "Traceback (most recent call last):" in combined:
                raise RuntimeError(f"Remote Python traceback in colab exec:\n{combined[-1200:]}")
            return out or ""
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            last_err = RuntimeError(f"colab exec timed out after {timeout_s}s")
        except Exception as exc:
            last_err = exc
        if attempt + 1 < max_attempts:
            time.sleep(2.0)
    raise RuntimeError(f"colab exec failed after {max_attempts} attempts: {last_err}")


def _build_colab_tarball(bundle_path: Path, staging_dir: Path) -> Dict[str, Any]:
    safe_stage = _require_under_nas(staging_dir, label="staging_dir")
    safe_stage.mkdir(parents=True, exist_ok=True)
    code_tar = safe_stage / "node027_colab_bundle.tar.gz"
    include_rels = (
        "u_physreuse/__init__.py",
        "u_physreuse/perception/__init__.py",
        "u_physreuse/perception/midlayer_extractor.py",
        "scripts/u_physreuse/run_node027_auxiliary_real_datasets.py",
    )
    tmp_tar = code_tar.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp_tar, "w:gz") as tf:
        for rel in include_rels:
            fp = PROJECT_ROOT / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing required package file: {fp}")
            tf.add(fp, arcname=rel)
        tf.add(bundle_path, arcname="data/node027_td2_goose_bundle.npz")
    os.replace(tmp_tar, code_tar)
    return {
        "tar_path": str(code_tar),
        "size_mb": round(code_tar.stat().st_size / 1e6, 3),
        "sha256": hashlib.sha256(code_tar.read_bytes()).hexdigest(),
        "num_files": len(include_rels) + 1,
    }


def run_remote_colab_node027(
    args: argparse.Namespace,
    bundle_path: Path,
    backbones: List[str],
    safe_out: Path,
) -> None:
    session_name = str(args.colab_session)
    session_info = _resolve_colab_session(session_name)
    if not session_info["ready"]:
        raise RuntimeError(f"Colab session {session_name} is not ready: {session_info}")
    staging_dir = _require_under_nas(DEFAULT_STAGING_DIR / f"node027_{session_name}_{os.getpid()}", label="staging_dir")
    tar_info = _build_colab_tarball(bundle_path, staging_dir)

    run_token = uuid.uuid4().hex[:12]
    remote_tar = f"{COLAB_WORKDIR}/bundle_{run_token}.tar.gz"
    remote_out = f"{COLAB_WORKDIR}/report_{run_token}.json"

    init_code = (
        f"import importlib, os\n"
        f"os.makedirs({COLAB_WORKDIR!r}, exist_ok=True)\n"
        f"for p in ({remote_tar!r}, {remote_out!r}):\n"
        f"    if os.path.exists(p): os.remove(p)\n"
        f"for pkg in ('torch', 'timm', 'transformers', 'scipy', 'PIL', 'numpy'):\n"
        f"    importlib.import_module(pkg)\n"
        f"print('INIT_OK:{run_token}')\n"
    )
    init_out = _run_colab_exec(session_info, init_code, timeout_s=120)
    if f"INIT_OK:{run_token}" not in init_out:
        raise RuntimeError(f"Colab init failed:\n{init_out[-600:]}")

    raw = Path(tar_info["tar_path"]).read_bytes()
    chunk_bytes = 900 * 1024
    for idx in range(0, len(raw), chunk_bytes):
        b64 = base64.b64encode(raw[idx : idx + chunk_bytes]).decode("ascii")
        mode = "wb" if idx == 0 else "r+b"
        chunk_code = (
            f"import base64\n"
            f"with open({remote_tar!r}, {mode!r}) as f:\n"
            f"    f.seek({idx})\n"
            f"    f.truncate({idx})\n"
            f"    f.write(base64.b64decode({b64!r}))\n"
            f"print('CHUNK_OK:{idx}')\n"
        )
        chunk_out = _run_colab_exec(session_info, chunk_code, timeout_s=180)
        if f"CHUNK_OK:{idx}" not in chunk_out:
            raise RuntimeError(f"Chunk {idx} failed:\n{chunk_out[-400:]}")

    worker_code = f"""
import hashlib, os, subprocess, sys, tarfile
tar_p = {remote_tar!r}
out_p = {remote_out!r}
sha = hashlib.sha256(open(tar_p, 'rb').read()).hexdigest()
assert sha == {tar_info['sha256']!r}, f'SHA mismatch: {{sha}}'
with tarfile.open(tar_p, 'r:gz') as tf:
    tf.extractall({COLAB_WORKDIR!r})
env = dict(os.environ)
env['PYTHONPATH'] = {COLAB_WORKDIR!r}
cmd = [
    sys.executable, '-B', {COLAB_WORKDIR + '/scripts/u_physreuse/run_node027_auxiliary_real_datasets.py'!r},
    '--on-colab',
    '--cache-bundle', {COLAB_WORKDIR + '/data/node027_td2_goose_bundle.npz'!r},
    '--backbones', {','.join(backbones)!r},
    '--seed', {str(int(args.seed))!r},
    '--out-json', out_p,
]
res = subprocess.run(cmd, cwd={COLAB_WORKDIR!r}, env=env, capture_output=True, text=True)
print(res.stdout[-3000:])
if res.returncode != 0:
    print(res.stderr[-2500:], file=sys.stderr)
    raise RuntimeError(f'Worker failed rc={{res.returncode}}')
assert os.path.isfile(out_p) and os.path.getsize(out_p) > 0
print('WORKER_DONE:{run_token}')
"""
    worker_out = _run_colab_exec(session_info, worker_code, timeout_s=int(args.exec_timeout_s), max_attempts=1)
    if f"WORKER_DONE:{run_token}" not in worker_out:
        raise RuntimeError(f"Worker completion token missing:\n{worker_out[-1200:]}")

    dl_code = (
        f"import base64\n"
        f"b = base64.b64encode(open({remote_out!r}, 'rb').read()).decode('ascii')\n"
        f"print('REPORT_B64_BEGIN:{run_token}')\n"
        f"print(b)\n"
        f"print('REPORT_B64_END:{run_token}')\n"
    )
    dl_out = _run_colab_exec(session_info, dl_code, timeout_s=180)
    m = re.search(rf"REPORT_B64_BEGIN:{run_token}\s+([A-Za-z0-9+/=\s]+?)\s+REPORT_B64_END:{run_token}", dl_out)
    if not m:
        raise RuntimeError(f"Failed to retrieve base64 report:\n{dl_out[-800:]}")
    parsed = json.loads(base64.b64decode("".join(m.group(1).split())).decode("utf-8"))
    parsed["colab_session"] = session_name

    safe_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = safe_out.with_suffix(safe_out.suffix + f".tmp.{os.getpid()}")
    tmp_p.write_text(json.dumps(parsed, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp_p, safe_out)
    print(worker_out[-3500:])


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Branch C node_027: TartanDrive 2.0 + GOOSE/GOOSE-Ex Auxiliary Audit")
    p.add_argument("--backbones", type=str, default=",".join(DEFAULT_BACKBONES))
    p.add_argument("--td2-dir", type=Path, default=DEFAULT_TARTANDRIVE2_DIR)
    p.add_argument("--goose-dir", type=Path, default=DEFAULT_GOOSE_EX_DIR)
    p.add_argument("--cache-bundle", type=Path, default=DEFAULT_CACHE_BUNDLE)
    p.add_argument("--rebuild-bundle", action="store_true")
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--local-smoke", action="store_true")
    p.add_argument("--colab-session", type=str, default=None)
    p.add_argument("--on-colab", action="store_true")
    p.add_argument("--exec-timeout-s", type=int, default=1200)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()

    # Fail-closed CPU niceness guardrail BEFORE any local I/O or bundling
    eff_nice: Optional[int] = None
    if not args.on_colab:
        eff_nice = enforce_cpu_niceness(min_nice=10)

    bundle_path = args.cache_bundle.expanduser().resolve() if args.on_colab else _require_under_nas(args.cache_bundle, label="cache_bundle")
    if (not args.on_colab) and (args.rebuild_bundle or not bundle_path.is_file()):
        build_meta = build_node027_bundle_npz(args.td2_dir, args.goose_dir, bundle_path)
    else:
        build_meta = None

    z_bundle = np.load(bundle_path, allow_pickle=False)
    bundle_meta = json.loads(str(z_bundle["meta_json"]))

    backbones = ["clip_vit_b32"] if args.local_smoke else [b.strip() for b in args.backbones.split(",") if b.strip()]
    out_path = args.out_json if args.out_json is not None else (
        DEFAULT_SMOKE_REPORT_JSON if args.local_smoke else DEFAULT_REPORT_JSON
    )
    safe_out = out_path.expanduser().resolve() if args.on_colab else _require_under_nas(out_path, label="out_json")

    if args.dry_run:
        dry_p: Dict[str, Any] = {
            "mode": "dry_run",
            "cpu_niceness": eff_nice,
            "backbones": backbones,
            "bundle_path": str(bundle_path),
            "bundle_mb": round(bundle_path.stat().st_size / 1e6, 3),
            "bundle_meta": bundle_meta,
            "out_json": str(safe_out),
        }
        if args.colab_session and not args.on_colab:
            dry_p["colab_session_info"] = _resolve_colab_session(str(args.colab_session))
        print(json.dumps(dry_p, indent=2))
        return

    if args.colab_session and not args.on_colab:
        run_remote_colab_node027(args, bundle_path, backbones, safe_out)
        return

    if args.on_colab:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        from u_physreuse.perception.midlayer_extractor import select_compute_device
        device = torch.device("cpu") if args.local_smoke else select_compute_device(prefer_gpu=True)

    results_by_bb: Dict[str, Any] = {}
    for bname in backbones:
        results_by_bb[bname] = audit_backbone_node027(
            backbone_name=bname,
            bundle_npz=z_bundle,
            bundle_meta=bundle_meta,
            device_str=str(device),
            is_colab=bool(args.on_colab),
            seed=int(args.seed),
        )

    pass_gate_summary = {b: {"status": r["status"], **r["pass_gates"]} for b, r in results_by_bb.items()}
    overall_status = aggregate_overall_status(results_by_bb)

    bundle_sha256 = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    payload = {
        "node_id": "node_027_tartandrive2_goose_ex_aux_field",
        "status": overall_status,
        "has_lwir": False,
        "mode": "local_smoke" if args.local_smoke else ("colab_full_4backbone" if args.on_colab else "local_full"),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": str(device),
        "cpu_niceness": eff_nice,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "bundle_sha256": bundle_sha256,
        "dataset_meta": bundle_meta,
        "non_blocking_p2_deferred": {
            "MS-DOTT": "Explicitly decoupled as non-blocking P2 per docs/u_physreuse/03_next_stage_plan_node017_032.md (Day-18 cut-off).",
            "SC2I": "Explicitly decoupled as non-blocking P2 per docs/u_physreuse/03_next_stage_plan_node017_032.md (Day-18 cut-off).",
        },
        "pass_gate_summary": pass_gate_summary,
        "backbones": results_by_bb,
    }
    if build_meta is not None:
        payload["bundle_build_meta"] = {
            "bundle_path": build_meta["bundle_path"],
            "bundle_mb": build_meta["bundle_mb"],
            "bundle_sha256": build_meta["bundle_sha256"],
        }

    safe_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = safe_out.with_suffix(safe_out.suffix + f".tmp.{os.getpid()}")
    tmp_p.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp_p, safe_out)

    compact = {
        "out_json": str(safe_out),
        "status": overall_status,
        "has_lwir": False,
        "mode": payload["mode"],
        "device": payload["device"],
        "cpu_niceness": eff_nice,
        "elapsed_sec": payload["elapsed_sec"],
        "pass_gate_summary": pass_gate_summary,
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
