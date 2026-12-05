#!/usr/bin/env python3
"""Branch C (node_029): Three-Domain Visual Transfer Geometry Audit.

Audits geometric representation stability across three visual domains:
  - Domain 1 (`blender_optix`): Blender 4.2.23 LTS OPTIX photoreal renders
    (`assets/u_physreuse/renders/blender_real3d/`).
  - Domain 2 (`isaac45_rtx`): Isaac Sim 4.5.0 hardware-RTX renders
    (`/mnt/nas/zhiweiw/data/u_physreuse_caches/isaac45_tier2_renders/`, gracefully skipped if not yet
    finalized; incomplete `.tier2-staging-*` directories are strictly ignored). Prioritizes pixel-locked
    `canonical/uav_nadir_rgb.png` so Blender 4.2 OPTIX <-> Isaac Sim 4.5.0 RTX share 48/48 matched anchors.
  - Domain 3 (`real_outdoor`): Real outdoor field datasets (`agtcv_real_patches_50.npz` with strictly
    disjoint train/eval parks, plus M2P2 / GO: Great Outdoors `.npz` caches once finalized under
    `/mnt/nas/zhiweiw/data/u_physreuse_caches/`).

Metrics evaluated across `shallow (0-25%)`, `mid (55-75%)`, `final (100%)`, and identical-topology
`untrained_random` controls for `clip_vit_b32`, `convnext_s_lwir` (ConvNeXt-Small RGB trunk matched across
all 3 domains), `dinov2_b14`, and `dinov2_l14`:
  1. Linear CKA & Debiased Linear CKA (Song et al. unbiased HSIC estimator immune to D >> N bias):
     - Exact sample-paired CKA on matched views (UAV <-> UGV, pixel-locked Blender <-> Isaac anchors,
       and pre- vs post-PQ-16 compression).
     - Unpaired cross-domain subspace alignment (Principal-Subspace Grassmannian overlap, normalized
       log-spectral similarity, normalized trace-scaled MMD^2, and effective-rank retention ratio) without
       ever fabricating artificial row-index pairings across unpaired scenes.
  2. Shesha Geometric Stability (rank-, neighborhood-, and spectrum-preserving manifold stability):
     - `shesha_rank_rdm`: Spearman rank correlation of upper-triangular pairwise cosine RDMs.
     - `shesha_knn_jaccard`: Mean local k-NN Jaccard overlap (catches local manifold breaks missed by CKA).
     - `shesha_spectral_decay`: Cosine similarity of normalized log-singular-value spectra.
     - `shesha_composite`: Mean of max(0, rank_rdm), knn_jaccard, and spectral_decay in [0, 1].
  3. Zero-Shot 1.50 KB PQ-16 Cross-Domain Transfer & Retrieval Retention:
     - Fits 96-D PCA basis + Lloyd k-means PQ-16 codebook (16 subspaces, bit-packed as 10-bit wire codes
       = 20 B/reg + 10 B anchor = 30 B/reg -> 1.50 KB/frame @ 50 reg) strictly on Source Domain A (zero
       target adaptation), evaluates zero-shot on Target Domain B for held-out cross-view UAV->UGV
       retrieval (R@1, R@5, MRR), retention % vs strictly held-out target-domain oracle PQ-16, and
       zero-shot PQ-16 Shesha stability. In-domain PQ-16 stability uses 2-fold held-out cross-fit to
       eliminate memorization.

Guardrails:
  - Strictly zero writes to `/` (`HF_HOME`, `TORCH_HOME`, `TIMM_CACHE_DIR`, `TMPDIR`,
    `TORCHINDUCTOR_CACHE_DIR` under `/mnt/nas/zhiweiw/scratch`, or `/content/u_physreuse_node029/cache`
    when `--on-colab` is active).
  - Fail-closed local CPU `os.nice(0) >= 10` before loading data or running inference.
  - Supports `--local-smoke` (local CPU `clip_vit_b32` smoke audit) and `--colab-session` for full
    4-backbone 3-domain execution on a live Colab A100 session.
"""

from __future__ import annotations

import os
import sys

# Guardrail: prevent any writes to local root partition / BEFORE importing torch
_IS_ON_COLAB_ENV = "--on-colab" in sys.argv
_CACHE_BASE = "/content/u_physreuse_node029/cache" if _IS_ON_COLAB_ENV else "/mnt/nas/zhiweiw/scratch"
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
import json
import math
import re
import shlex
import signal
import subprocess
import tarfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
REAL_HOME = os.path.realpath(os.environ.get("U_PHYSREUSE_REAL_HOME") or os.path.expanduser("~"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_BLENDER_DIR = Path("/mnt/nas/zhiweiw/projects/embodied_sim/assets/u_physreuse/renders/blender_real3d")
DEFAULT_ISAAC45_DIR = Path("/mnt/nas/zhiweiw/data/u_physreuse_caches/isaac45_tier2_renders")
DEFAULT_AGTCV_NPZ = Path("/mnt/nas/zhiweiw/data/u_physreuse_caches/agtcv_real_patches_50.npz")
DEFAULT_M2P2_NPZ = Path("/mnt/nas/zhiweiw/data/u_physreuse_caches/m2p2_husky_lwir_bundle.npz")
DEFAULT_GO_NPZ = Path("/mnt/nas/zhiweiw/data/u_physreuse_caches/go_warthog_lwir_rgb_bundle.npz")
DEFAULT_REPORT_JSON = Path(
    "/mnt/nas/zhiweiw/projects/embodied_sim/assets/u_physreuse/reports/three_domain_cka_shesha_audit.json"
)
DEFAULT_SMOKE_REPORT_JSON = Path(
    "/mnt/nas/zhiweiw/scratch/u_physreuse_tmp/three_domain_cka_shesha_smoke.json"
)
DEFAULT_STAGING_DIR = Path("/mnt/nas/zhiweiw/scratch/colab_staging")
DEFAULT_DAEMON_DIR = Path("/mnt/nas/zhiweiw/scratch/logs/colab_daemon")
DEFAULT_COLAB_BIN = Path("/mnt/nas/zhiweiw/envs/conda/colab_py312/bin/colab")
DEFAULT_PROXY_SCRIPT = Path(REAL_HOME) / ".config" / "proxy" / "env.sh"
DEFAULT_BACKBONES = ("clip_vit_b32", "convnext_s_lwir", "dinov2_b14", "dinov2_l14")
LIVE_SESSION_STATES = frozenset({"ACTIVE_READY", "GPU_READY_GDRIVE_MOUNT_PENDING"})
HARD_MIN_COLAB_VRAM_MIB = 38000
SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
COLAB_WORKDIR = "/content/u_physreuse_node029"
_COLAB_CACHE_CONFIGURED = False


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
    """Fail-closed CPU niceness guardrail: ensure `os.nice(0) >= min_nice` before local CPU work."""
    try:
        cur = int(os.nice(0))
        if cur < min_nice:
            cur = int(os.nice(min_nice - cur))
    except OSError as exc:
        raise RuntimeError(
            f"Fail-closed CPU niceness guardrail: unable to raise niceness to >= {min_nice}: {exc}"
        ) from exc
    eff = int(os.nice(0))
    if eff < min_nice:
        raise RuntimeError(f"Fail-closed CPU niceness guardrail: niceness {eff} < required {min_nice}")
    return eff


# ---------------------------------------------------------------------------
# 1. Mathematical Geometry Primitives: Linear CKA, Debiased CKA, Shesha, eRank
# ---------------------------------------------------------------------------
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


def compute_linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Standard Linear CKA (Kornblith et al., ICML 2019), invariant to orthogonal transforms & isotropic scale."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 2 or ya.ndim != 2 or xa.shape[0] != ya.shape[0]:
        raise ValueError(f"Linear CKA requires paired 2D arrays with equal N, got {xa.shape} vs {ya.shape}")
    if xa.shape[0] < 2:
        return 0.0
    xc = xa - np.mean(xa, axis=0, keepdims=True)
    yc = ya - np.mean(ya, axis=0, keepdims=True)
    # Use Gram formulation when D > N for speed & numerical precision
    if xc.shape[1] > xc.shape[0] or yc.shape[1] > yc.shape[0]:
        k_mat = xc @ xc.T
        l_mat = yc @ yc.T
        num = float(np.sum(k_mat * l_mat))
        den = math.sqrt(max(float(np.sum(k_mat * k_mat)) * float(np.sum(l_mat * l_mat)), 0.0))
    else:
        cross = yc.T @ xc
        num = float(np.sum(cross * cross))
        nx = float(np.sum((xc.T @ xc) ** 2))
        ny = float(np.sum((yc.T @ yc) ** 2))
        den = math.sqrt(max(nx * ny, 0.0))
    if den <= 1e-18:
        return 0.0
    return float(np.clip(num / den, 0.0, 1.0))


def _unbiased_hsic_linear(k_mat: np.ndarray, l_mat: np.ndarray) -> float:
    """Song et al. (2012) unbiased HSIC_1 estimator on linear Gram matrices K, L (N >= 4)."""
    n = int(k_mat.shape[0])
    if n < 4:
        raise ValueError(f"Debiased HSIC requires N >= 4, got {n}")
    kt = k_mat.copy()
    lt = l_mat.copy()
    np.fill_diagonal(kt, 0.0)
    np.fill_diagonal(lt, 0.0)
    term1 = float(np.sum(kt * lt))
    sum_k = float(np.sum(kt))
    sum_l = float(np.sum(lt))
    term2 = (sum_k * sum_l) / float((n - 1) * (n - 2))
    row_k = np.sum(kt, axis=1)
    row_l = np.sum(lt, axis=1)
    term3 = (2.0 / float(n - 2)) * float(np.dot(row_k, row_l))
    return (term1 + term2 - term3) / float(n * (n - 3))


def compute_debiased_linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Debiased Linear CKA eliminating upward D >> N finite-sample bias (Song et al. / Nguyen et al.)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 2 or ya.ndim != 2 or xa.shape[0] != ya.shape[0]:
        raise ValueError(f"Debiased CKA requires paired 2D arrays with equal N, got {xa.shape} vs {ya.shape}")
    if xa.shape[0] < 4:
        return compute_linear_cka(xa, ya)
    xc = xa - np.mean(xa, axis=0, keepdims=True)
    yc = ya - np.mean(ya, axis=0, keepdims=True)
    k_mat = xc @ xc.T
    l_mat = yc @ yc.T
    hsic_xy = _unbiased_hsic_linear(k_mat, l_mat)
    hsic_xx = _unbiased_hsic_linear(k_mat, k_mat)
    hsic_yy = _unbiased_hsic_linear(l_mat, l_mat)
    if hsic_xx <= 1e-18 or hsic_yy <= 1e-18:
        return 0.0
    return float(np.clip(hsic_xy / math.sqrt(hsic_xx * hsic_yy), -1.0, 1.0))


def _cosine_rdm(x: np.ndarray) -> np.ndarray:
    """Pairwise cosine distance matrix 1 - cos(x_i, x_j) in [0, 2]."""
    arr = np.asarray(x, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
    xn = arr / norms
    sim = np.clip(xn @ xn.T, -1.0, 1.0)
    rdm = 1.0 - sim
    np.fill_diagonal(rdm, 0.0)
    return rdm


def compute_spectral_profile_similarity(x: np.ndarray, y: np.ndarray, max_rank: int = 32) -> float:
    """Cosine similarity of normalized log(1 + normalized_eigenvalues) spectra between X and Y."""
    def _spec_vec(a: np.ndarray) -> np.ndarray:
        ac = np.asarray(a, dtype=np.float64)
        ac = ac - np.mean(ac, axis=0, keepdims=True)
        s = np.linalg.svd(ac, compute_uv=False)
        ev = s ** 2
        tot = float(np.sum(ev))
        if tot <= 1e-18:
            return np.zeros((max_rank,), dtype=np.float64)
        ev = ev / tot
        vec = np.zeros((max_rank,), dtype=np.float64)
        k = min(max_rank, len(ev))
        vec[:k] = np.log1p(ev[:k] * 100.0)
        return vec

    vx = _spec_vec(x)
    vy = _spec_vec(y)
    nx = float(np.linalg.norm(vx))
    ny = float(np.linalg.norm(vy))
    if nx <= 1e-12 or ny <= 1e-12:
        return 0.0
    return float(np.clip(float(np.dot(vx, vy)) / (nx * ny), 0.0, 1.0))


def compute_shesha_geometric_stability(
    x: np.ndarray,
    y: np.ndarray,
    knn_k: int = 5,
) -> Dict[str, float]:
    """Shesha Geometric Stability: rank-order (RDM Spearman), local k-NN Jaccard, and spectral stability.

    Complements global Linear CKA by explicitly detecting fine-grained local neighborhood tears and
    pairwise rank-order inversions that global variance-dominated CKA can miss.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.ndim != 2 or ya.ndim != 2 or xa.shape[0] != ya.shape[0]:
        raise ValueError(f"Paired Shesha requires equal N, got {xa.shape} vs {ya.shape}")
    n = int(xa.shape[0])
    if n < 3:
        return {
            "shesha_rank_rdm": 0.0,
            "shesha_knn_jaccard": 0.0,
            "shesha_spectral_decay": 0.0,
            "shesha_composite": 0.0,
        }

    # Center before cosine RDM so isotropic translations/rotations preserve exact geometry
    xc = xa - np.mean(xa, axis=0, keepdims=True)
    yc = ya - np.mean(ya, axis=0, keepdims=True)
    rdm_x = _cosine_rdm(xc)
    rdm_y = _cosine_rdm(yc)
    tri = np.triu_indices(n, k=1)
    vx = rdm_x[tri]
    vy = rdm_y[tri]
    if np.std(vx) <= 1e-12 or np.std(vy) <= 1e-12:
        rho_s = 1.0 if np.allclose(vx, vy, atol=1e-9) else 0.0
    else:
        res_s = spearmanr(vx, vy)
        rho_s = float(res_s.statistic) if math.isfinite(float(res_s.statistic)) else 0.0

    k_eff = max(1, min(int(knn_k), n - 1))
    jacc_list: List[float] = []
    for i in range(n):
        dx = rdm_x[i].copy()
        dy = rdm_y[i].copy()
        dx[i] = float("inf")
        dy[i] = float("inf")
        nx_set = set(np.argsort(dx)[:k_eff].tolist())
        ny_set = set(np.argsort(dy)[:k_eff].tolist())
        union = len(nx_set | ny_set)
        jacc_list.append(float(len(nx_set & ny_set)) / float(union) if union > 0 else 0.0)
    knn_jacc = float(np.mean(jacc_list))
    spec_sim = compute_spectral_profile_similarity(xc, yc)
    comp = (max(0.0, rho_s) + knn_jacc + spec_sim) / 3.0
    return {
        "shesha_rank_rdm": round(rho_s, 4),
        "shesha_knn_jaccard": round(knn_jacc, 4),
        "shesha_spectral_decay": round(spec_sim, 4),
        "shesha_composite": round(comp, 4),
    }


def compute_unpaired_cross_domain_geometry(
    x_src: np.ndarray,
    x_tgt: np.ndarray,
    subspace_k: int = 8,
) -> Dict[str, float]:
    """Rigorous unpaired cross-domain geometric alignment (zero fabricated row pairings!).

    Measures:
      - `grassmann_subspace_overlap`: (1/k) * ||U_src^T U_tgt||_F^2 in [0, 1] for top-k PCs.
      - `spectral_profile_similarity`: cosine similarity of normalized log-eigenvalue spectra.
      - `erank_retention_ratio`: min(eRank_src, eRank_tgt) / max(eRank_src, eRank_tgt).
      - `normalized_linear_mmd2`: ||mean(X_src_n) - mean(X_tgt_n)||^2 / 2 on L2-normalized features.
    """
    xs = np.asarray(x_src, dtype=np.float64)
    xt = np.asarray(x_tgt, dtype=np.float64)
    if xs.ndim != 2 or xt.ndim != 2 or xs.shape[1] != xt.shape[1]:
        raise ValueError(f"Unpaired cross-domain geometry requires 2D arrays with equal feature dim, got {xs.shape} vs {xt.shape}")
    if xs.shape[0] < 2 or xt.shape[0] < 2:
        return {
            "grassmann_subspace_overlap": 0.0,
            "spectral_profile_similarity": 0.0,
            "erank_source": 0.0,
            "erank_target": 0.0,
            "erank_retention_ratio": 0.0,
            "normalized_linear_mmd2": 0.0,
            "unpaired_geometry_stability": 0.0,
        }
    xsc = xs - np.mean(xs, axis=0, keepdims=True)
    xtc = xt - np.mean(xt, axis=0, keepdims=True)

    _, ss, vts = np.linalg.svd(xsc, full_matrices=False)
    _, st, vtt = np.linalg.svd(xtc, full_matrices=False)
    rs = int(np.sum(ss > 1e-12))
    rt = int(np.sum(st > 1e-12))
    if rs == 0 or rt == 0:
        grassmann = 0.0
    else:
        k = max(1, min(int(subspace_k), rs, rt))
        us = vts[:k].T  # (D, k)
        ut = vtt[:k].T  # (D, k)
        grassmann = float(np.sum((us.T @ ut) ** 2) / float(k))

    spec_sim = compute_spectral_profile_similarity(xsc, xtc)
    er_s = compute_effective_rank(xs)
    er_t = compute_effective_rank(xt)
    er_ret = min(er_s, er_t) / max(er_s, er_t, 1e-9) if max(er_s, er_t) > 1e-9 else 0.0

    xs_l2 = xs / np.maximum(np.linalg.norm(xs, axis=1, keepdims=True), 1e-12)
    xt_l2 = xt / np.maximum(np.linalg.norm(xt, axis=1, keepdims=True), 1e-12)
    mmd2 = float(np.sum((np.mean(xs_l2, axis=0) - np.mean(xt_l2, axis=0)) ** 2)) / 2.0

    # Composite unpaired domain-preservation score (higher = smaller cross-domain geometric decay)
    unpaired_stability = (grassmann + spec_sim + er_ret + max(0.0, 1.0 - mmd2)) / 4.0
    return {
        "grassmann_subspace_overlap": round(float(np.clip(grassmann, 0.0, 1.0)), 4),
        "spectral_profile_similarity": round(spec_sim, 4),
        "erank_source": round(er_s, 2),
        "erank_target": round(er_t, 2),
        "erank_retention_ratio": round(float(er_ret), 4),
        "normalized_linear_mmd2": round(mmd2, 4),
        "unpaired_geometry_stability": round(float(np.clip(unpaired_stability, 0.0, 1.0)), 4),
    }


# ---------------------------------------------------------------------------
# 2. Bit-Exact Zero-Shot 1.50 KB PQ-16 Codec & Cross-Domain Retrieval Transfer
# ---------------------------------------------------------------------------
def pack_pq16_indices(indices: np.ndarray) -> bytes:
    """Bit-pack (N, 16) 10-bit PQ-16 indices [0..1023] into exact 20 bytes/region (160 bits)."""
    idx = np.asarray(indices, dtype=np.uint32)
    if idx.ndim != 2 or idx.shape[1] != 16:
        raise ValueError(f"Expected PQ-16 indices shape (N, 16), got {idx.shape}")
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


def _lloyd_kmeans_1d_subspace(
    pts: np.ndarray,
    k_clusters: int,
    rng: np.random.Generator,
    n_iters: int = 15,
) -> np.ndarray:
    """Deterministic k-means++ seeding + Lloyd updates (prevents sample memorization when N < 1024)."""
    n, d = pts.shape
    k = max(1, min(int(k_clusters), n))
    # k-means++ initialization
    centers = np.zeros((k, d), dtype=np.float64)
    first_idx = int(rng.integers(0, n))
    centers[0] = pts[first_idx]
    min_d2 = np.sum((pts - centers[0][None, :]) ** 2, axis=1)
    for ci in range(1, k):
        tot = float(np.sum(min_d2))
        if tot <= 1e-18:
            pick = int(rng.integers(0, n))
        else:
            probs = min_d2 / tot
            pick = int(rng.choice(n, p=probs))
        centers[ci] = pts[pick]
        d2_new = np.sum((pts - centers[ci][None, :]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_new)

    for _ in range(n_iters):
        d2 = (
            np.sum(pts ** 2, axis=1, keepdims=True)
            + np.sum(centers ** 2, axis=1)[None, :]
            - 2.0 * (pts @ centers.T)
        )
        assign = np.argmin(d2, axis=1)
        new_centers = centers.copy()
        for ci in range(k):
            mask = assign == ci
            if np.any(mask):
                new_centers[ci] = np.mean(pts[mask], axis=0)
        if np.allclose(new_centers, centers, atol=1e-6):
            centers = new_centers
            break
        centers = new_centers
    return centers.astype(np.float32)


def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)
    return arr / norms


class PCAWhitenedPQ16Codec:
    """Domain-shift-free 96-D orthonormal PCA + Lloyd k-means bit-exact PQ-16 codec (1.50 KB/frame @ 50 reg).

    Key geometric properties:
      1. Strictly per-sample L2 normalization before projection (zero source-mean bias injection across
         domain shifts like Isaac 4.5 RTX -> Real AGT-CV, zero target leakage).
      2. Full-rank orthonormal basis U in R^{D x 96} (U^T U = I_96) even when N_fit < 96 via deterministic
         QR orthonormal completion, with interleaved 16-subspace column ordering so every PQ subspace carries
         balanced variance (zero dead zero subspaces).
      3. Preserves exact radial latent norm for ambient reconstruction x_hat = z_q @ U^T in R^D, so
         comparing true target features x_unit against x_hat captures BOTH cross-domain PCA subspace
         projection loss AND PQ-16 quantization distortion in a single canonical coordinate frame.
    """

    def __init__(
        self,
        latent_dim: int = 96,
        num_subspaces: int = 16,
        num_codewords: int = 1024,
        seed: int = 0,
        max_active_codewords: Optional[int] = None,
    ) -> None:
        if latent_dim % num_subspaces != 0:
            raise ValueError(f"latent_dim={latent_dim} must be divisible by num_subspaces={num_subspaces}")
        self.latent_dim = int(latent_dim)
        self.num_subspaces = int(num_subspaces)
        self.sub_dim = self.latent_dim // self.num_subspaces
        self.num_codewords = int(num_codewords)
        self.max_active_codewords = max_active_codewords
        self.seed = int(seed)
        self.basis_: Optional[np.ndarray] = None  # (D, 96) orthonormal, interleaved across 16 subspaces
        self.source_pca_rank_: int = 0
        self.codebook_: Optional[np.ndarray] = None  # (16, active_k, 6), indices in [0, active_k-1] <= 1023
        self.active_codewords_: int = 0

    def fit(self, x_fit: np.ndarray) -> "PCAWhitenedPQ16Codec":
        x_u = _l2_normalize_rows(x_fit)
        n_fit, d_in = x_u.shape
        if d_in < self.latent_dim:
            raise ValueError(f"Input dim {d_in} < latent_dim {self.latent_dim}")
        _, s_vals, vt = np.linalg.svd(x_u, full_matrices=False)
        eff_r = int(np.sum(s_vals > 1e-10))
        k_pca = min(self.latent_dim, vt.shape[0], max(1, eff_r))
        self.source_pca_rank_ = k_pca

        rng = np.random.default_rng(self.seed)
        basis_ordered = np.zeros((d_in, self.latent_dim), dtype=np.float64)
        basis_ordered[:, :k_pca] = vt[:k_pca].T
        if k_pca < self.latent_dim:
            # Deterministic QR orthonormal completion so U^T U = I_96 with ZERO dead zero columns
            rem = self.latent_dim - k_pca
            cand = rng.normal(size=(d_in, rem + 8))
            cand = cand - basis_ordered[:, :k_pca] @ (basis_ordered[:, :k_pca].T @ cand)
            q_comp, _ = np.linalg.qr(cand, mode="reduced")
            # Re-orthogonalize once for tight numerical precision
            q_comp = q_comp - basis_ordered[:, :k_pca] @ (basis_ordered[:, :k_pca].T @ q_comp)
            q_comp, _ = np.linalg.qr(q_comp, mode="reduced")
            basis_ordered[:, k_pca : k_pca + rem] = q_comp[:, :rem]

        # Interleave columns across 16 subspaces: subspace s gets PCs {s, s+16, s+32, s+48, s+64, s+80}
        interleave_perm: List[int] = []
        for s in range(self.num_subspaces):
            for j in range(self.sub_dim):
                interleave_perm.append(j * self.num_subspaces + s)
        self.basis_ = np.ascontiguousarray(basis_ordered[:, interleave_perm])

        z = self.project(x_fit).astype(np.float64)
        z_sub = z.reshape(-1, self.num_subspaces, self.sub_dim)
        # Ensure genuine lossy vector quantization (<= N // 3 centroids per subspace -> zero memorization)
        k_cap = self.num_codewords if self.max_active_codewords is None else min(self.num_codewords, int(self.max_active_codewords))
        active_k = max(2, min(k_cap, max(4, n_fit // 3), n_fit))
        self.active_codewords_ = active_k
        cb = np.zeros((self.num_subspaces, active_k, self.sub_dim), dtype=np.float32)
        for s in range(self.num_subspaces):
            cb[s] = _lloyd_kmeans_1d_subspace(z_sub[:, s, :], k_clusters=active_k, rng=rng, n_iters=15)
        self.codebook_ = cb
        return self

    def project(self, x: np.ndarray) -> np.ndarray:
        """Project per-sample L2-normalized features onto orthonormal source basis (preserves radial scale)."""
        assert self.basis_ is not None
        x_u = _l2_normalize_rows(x)
        return (x_u @ self.basis_).astype(np.float32)

    def encode_decode_wire(
        self, x: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """L2-norm -> Project -> PQ-16 -> bit-exact 20B/region pack/unpack -> latent & ambient decode."""
        assert self.codebook_ is not None and self.basis_ is not None
        x_unit = _l2_normalize_rows(x).astype(np.float32)
        z_cont = (x_unit.astype(np.float64) @ self.basis_).astype(np.float32)
        n = z_cont.shape[0]
        z_sub = z_cont.reshape(n, self.num_subspaces, self.sub_dim)
        indices = np.zeros((n, self.num_subspaces), dtype=np.int64)
        for s in range(self.num_subspaces):
            pts = z_sub[:, s, :]  # (N, sub_dim)
            cb = self.codebook_[s]  # (active_k, sub_dim)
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
        # Ambient reconstruction strictly preserves radial energy (captures PCA projection + PQ-16 loss!)
        x_hat_ambient = (z_q.astype(np.float64) @ self.basis_.T).astype(np.float32)

        subspace_energy = float(np.mean(np.sum(z_cont.astype(np.float64) ** 2, axis=1)))
        x_hat_norm = x_hat_ambient / np.maximum(np.linalg.norm(x_hat_ambient, axis=1, keepdims=True), 1e-8)
        ambient_cos_fid = float(np.mean(np.sum(x_unit * x_hat_norm, axis=1)))
        zc_n = z_cont / np.maximum(np.linalg.norm(z_cont, axis=1, keepdims=True), 1e-8)
        zq_n = z_q / np.maximum(np.linalg.norm(z_q, axis=1, keepdims=True), 1e-8)
        latent_cos_fid = float(np.mean(np.sum(zc_n * zq_n, axis=1)))

        return x_unit, z_cont, z_q, x_hat_ambient, {
            "code_bytes_per_region": 20,
            "anchor_meta_bytes_per_region": 10,
            "total_bytes_per_region": 30,
            "wire_bytes_50reg": 1500,
            "wire_kb_50reg": 1.50,
            "wire_kbps_5hz_50reg": 60.0,
            "wire_codebook_capacity": int(self.num_codewords),
            "active_kmeans_codewords": int(self.active_codewords_),
            "source_pca_rank": int(self.source_pca_rank_),
            "wire_roundtrip_verified": True,
            "subspace_energy_retained": round(subspace_energy, 4),
            "ambient_cosine_fidelity": round(ambient_cos_fid, 4),
            "latent_cosine_fidelity": round(latent_cos_fid, 4),
        }


def evaluate_crossview_retrieval_metrics(z_query: np.ndarray, z_gallery: np.ndarray) -> Dict[str, float]:
    """Exact pure-feature 1:1 matched UAV->UGV retrieval Recall@1, Recall@5, and MRR."""
    zq = np.asarray(z_query, dtype=np.float64)
    zg = np.asarray(z_gallery, dtype=np.float64)
    if zq.shape[0] != zg.shape[0] or zq.shape[0] < 2:
        raise ValueError(f"Expected matched equal-N query/gallery (N>=2), got {zq.shape} vs {zg.shape}")
    zq_n = zq / np.maximum(np.linalg.norm(zq, axis=1, keepdims=True), 1e-12)
    zg_n = zg / np.maximum(np.linalg.norm(zg, axis=1, keepdims=True), 1e-12)
    sim = zq_n @ zg_n.T
    n = zq.shape[0]
    order = np.argsort(-sim, axis=1)
    r1_hits, r5_hits, rr_vals = [], [], []
    k5 = min(5, n)
    for i in range(n):
        rank_pos = int(np.where(order[i] == i)[0][0])
        r1_hits.append(1.0 if rank_pos == 0 else 0.0)
        r5_hits.append(1.0 if rank_pos < k5 else 0.0)
        rr_vals.append(1.0 / float(rank_pos + 1))
    return {
        "n_pairs": int(n),
        "recall_at_1": round(float(np.mean(r1_hits)), 4),
        "recall_at_5": round(float(np.mean(r5_hits)), 4),
        "mrr": round(float(np.mean(rr_vals)), 4),
    }


# ---------------------------------------------------------------------------
# 3. Domain Adapters (Blender 4.2 OPTIX, Isaac Sim 4.5 RTX, Real Outdoor Field)
# ---------------------------------------------------------------------------
@dataclass
class DomainPatchSet:
    domain_id: str
    description: str
    rgb_uav_patches: List[np.ndarray]  # uint8 (96, 96, 3)
    rgb_ugv_patches: List[np.ndarray]  # uint8 (96, 96, 3), aligned with paired_indices (length == len(paired_indices))
    lwir_u16_patches: Optional[List[np.ndarray]] = None  # optional uint16 (96, 96)
    has_paired_views: bool = False
    paired_indices: Optional[List[int]] = None  # indices into rgb_uav_patches that have 1:1 matched rgb_ugv_patches
    train_paired_indices: Optional[List[int]] = None  # positions in [0..len(paired_indices)-1] for strictly held-out oracle fit
    eval_paired_indices: Optional[List[int]] = None   # positions in [0..len(paired_indices)-1] for strictly held-out retrieval eval
    in_domain_train_indices: Optional[List[int]] = None  # indices into rgb_uav_patches for disjoint in-domain train fit
    in_domain_eval_indices: Optional[List[int]] = None   # indices into rgb_uav_patches for disjoint in-domain held-out eval
    subdataset_counts: Optional[Dict[str, int]] = None
    anchor_ids: Optional[List[str]] = None
    source_paths: Optional[List[str]] = None


def _crop_centered_edge_pad(img: np.ndarray, uv: Sequence[float], crop_hw: Tuple[int, int] = (96, 96)) -> np.ndarray:
    """Extract edge-padded (ch, cw) crop centered at pixel (u, v) = (x, y)."""
    h, w = img.shape[:2]
    ch, cw = int(crop_hw[0]), int(crop_hw[1])
    cx = int(round(float(uv[0])))
    cy = int(round(float(uv[1])))
    x0, y0 = cx - cw // 2, cy - ch // 2
    x1, y1 = x0 + cw, y0 + ch
    pl = max(0, -x0)
    pt = max(0, -y0)
    pr = max(0, x1 - w)
    pb = max(0, y1 - h)
    xs0, ys0 = max(0, x0), max(0, y0)
    xs1, ys1 = min(w, x1), min(h, y1)
    patch = img[ys0:ys1, xs0:xs1]
    if pl or pt or pr or pb:
        pad_width = ((pt, pb), (pl, pr), (0, 0)) if img.ndim == 3 else ((pt, pb), (pl, pr))
        patch = np.pad(patch, pad_width, mode="edge")
    return np.ascontiguousarray(patch[:ch, :cw])


def _grid_crops_from_image(
    img: np.ndarray,
    crop_hw: Tuple[int, int] = (96, 96),
    max_crops: int = 32,
    y_min_frac: float = 0.0,
    y_max_frac: float = 1.0,
) -> List[np.ndarray]:
    h, w = img.shape[:2]
    ch, cw = int(crop_hw[0]), int(crop_hw[1])
    y0_lim = int(round(h * y_min_frac))
    y1_lim = max(y0_lim + ch, int(round(h * y_max_frac)))
    ys = list(range(y0_lim, max(y0_lim + 1, y1_lim - ch + 1), max(ch // 2, 1)))
    xs = list(range(0, max(1, w - cw + 1), max(cw // 2, 1)))
    crops: List[np.ndarray] = []
    for y in ys:
        for x in xs:
            if y + ch <= h and x + cw <= w:
                crops.append(np.ascontiguousarray(img[y : y + ch, x : x + cw]))
    if len(crops) > max_crops:
        idxs = np.linspace(0, len(crops) - 1, max_crops, dtype=np.int64)
        crops = [crops[int(i)] for i in idxs]
    return crops


def load_domain1_blender_optix(
    blender_dir: Path = DEFAULT_BLENDER_DIR,
    max_crops: int = 48,
) -> Optional[DomainPatchSet]:
    """Load Domain 1: Blender 4.2.23 LTS OPTIX photoreal RGB + 16-bit LWIR terrain patches."""
    uav_rgb_p = blender_dir / "uav_nadir_rgb.png"
    ugv_rgb_p = blender_dir / "ugv_fpv_rgb.png"
    uav_lwir_p = blender_dir / "uav_nadir_lwir_raw16.png"
    if not uav_rgb_p.is_file():
        return None

    uav_rgb = np.asarray(Image.open(uav_rgb_p).convert("RGB"), dtype=np.uint8)
    uav_crops = _grid_crops_from_image(uav_rgb, (96, 96), max_crops=max_crops, y_min_frac=0.05, y_max_frac=0.95)

    lwir_crops: Optional[List[np.ndarray]] = None
    if uav_lwir_p.is_file():
        lwir_im = np.asarray(Image.open(uav_lwir_p))
        if lwir_im.shape[:2] == uav_rgb.shape[:2]:
            lwir_crops = _grid_crops_from_image(lwir_im, (96, 96), max_crops=max_crops, y_min_frac=0.05, y_max_frac=0.95)

    # Note: uav_nadir grid and ugv_fpv grid are different camera fields of view -> unpaired views
    return DomainPatchSet(
        domain_id="blender_optix",
        description="Blender 4.2.23 LTS OPTIX photoreal terrain crops (uav_nadir_rgb + 16-bit LWIR)",
        rgb_uav_patches=uav_crops,
        rgb_ugv_patches=[],
        lwir_u16_patches=lwir_crops,
        has_paired_views=False,
        paired_indices=[],
        anchor_ids=[f"canonical_grid_{i:03d}" for i in range(len(uav_crops))],
        source_paths=[str(p) for p in (uav_rgb_p, ugv_rgb_p, uav_lwir_p) if p.is_file()],
    )


def load_domain2_isaac45_rtx(
    isaac_dir: Path = DEFAULT_ISAAC45_DIR,
    max_crops: int = 48,
    max_paired_per_split: int = 24,
) -> Optional[DomainPatchSet]:
    """Load Domain 2: Finalized Isaac Sim 4.5.0 RTX renders (gracefully skips if staging-only/missing).

    Combines:
      1. Pixel-locked `canonical/uav_nadir_rgb.png` (48 grid crops `canonical_grid_000..047`) aligning 1:1
         with Blender 4.2 OPTIX for exact sample-paired CKA, Debiased CKA, and Shesha across render engines.
      2. Stratified zero-leakage UAV<->UGV paired anchor crops from `anchor_view_pairs.jsonl`
         (`train` sites 0-3 + `eval` sites 4-5) so Sim->Sim cross-view PQ-16 retrieval is strictly held-out.
    """
    if not isaac_dir.is_dir():
        return None

    canon_uav_p = isaac_dir / "canonical" / "uav_nadir_rgb.png"
    canon_lwir_p = isaac_dir / "canonical" / "uav_nadir_lwir_raw16.png"
    pairs_jsonl = isaac_dir / "anchor_view_pairs.jsonl"

    if canon_uav_p.is_file():
        uav_rgb = np.asarray(Image.open(canon_uav_p).convert("RGB"), dtype=np.uint8)
        uav_crops = _grid_crops_from_image(uav_rgb, (96, 96), max_crops=max_crops, y_min_frac=0.05, y_max_frac=0.95)
        lwir_crops: Optional[List[np.ndarray]] = None
        if canon_lwir_p.is_file():
            lwir_im = np.asarray(Image.open(canon_lwir_p))
            if lwir_im.shape[:2] == uav_rgb.shape[:2]:
                lwir_crops = _grid_crops_from_image(lwir_im, (96, 96), max_crops=max_crops, y_min_frac=0.05, y_max_frac=0.95)
        aids = [f"canonical_grid_{i:03d}" for i in range(len(uav_crops))]
        sources = [str(canon_uav_p)]
        if canon_lwir_p.is_file():
            sources.append(str(canon_lwir_p))

        ugv_paired: List[np.ndarray] = []
        paired_uav_indices: List[int] = []
        train_pair_pos: List[int] = []
        eval_pair_pos: List[int] = []

        if pairs_jsonl.is_file() and max_paired_per_split > 0:
            by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "eval": []}
            with pairs_jsonl.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    sp = str(rec.get("split", ""))
                    if sp in by_split:
                        by_split[sp].append(rec)

            img_cache: Dict[str, np.ndarray] = {}

            def _load_rgb(rel_path: str) -> Optional[np.ndarray]:
                full = isaac_dir / rel_path
                if not full.is_file():
                    return None
                key = str(full)
                if key not in img_cache:
                    img_cache[key] = np.asarray(Image.open(full).convert("RGB"), dtype=np.uint8)
                return img_cache[key]

            for sp in ("train", "eval"):
                recs = by_split[sp]
                if not recs:
                    continue
                n_take = min(int(max_paired_per_split), len(recs))
                sel_idxs = np.linspace(0, len(recs) - 1, n_take, dtype=np.int64)
                for idx in sel_idxs:
                    rec = recs[int(idx)]
                    u_rel = rec.get("uav_rgb_rel")
                    g_rel = rec.get("ugv_rgb_rel")
                    u_uv = rec.get("uav_uv")
                    g_uv = rec.get("ugv_uv")
                    if not (u_rel and g_rel and u_uv and g_uv):
                        continue
                    u_im = _load_rgb(str(u_rel))
                    g_im = _load_rgb(str(g_rel))
                    if u_im is None or g_im is None:
                        continue
                    u_patch = _crop_centered_edge_pad(u_im, u_uv, (96, 96))
                    g_patch = _crop_centered_edge_pad(g_im, g_uv, (96, 96))
                    uav_idx = len(uav_crops)
                    pair_pos = len(ugv_paired)
                    uav_crops.append(u_patch)
                    ugv_paired.append(g_patch)
                    paired_uav_indices.append(uav_idx)
                    aids.append(f"isaac45_{sp}_{rec.get('pair_id', pair_pos)}")
                    if sp == "train":
                        train_pair_pos.append(pair_pos)
                    else:
                        eval_pair_pos.append(pair_pos)
            if ugv_paired:
                sources.append(str(pairs_jsonl))

        has_paired = len(ugv_paired) >= 4
        n_canon = len(uav_crops) - len(ugv_paired)
        in_dom_train = list(range(n_canon)) + [paired_uav_indices[p] for p in train_pair_pos]
        in_dom_eval = [paired_uav_indices[p] for p in eval_pair_pos]
        return DomainPatchSet(
            domain_id="isaac45_rtx",
            description=(
                f"Isaac Sim 4.5.0 RTX pixel-locked canonical ({n_canon} crops) + "
                f"anchor_view_pairs ({len(train_pair_pos)} train / {len(eval_pair_pos)} eval paired UAV<->UGV)"
            ),
            rgb_uav_patches=uav_crops,
            rgb_ugv_patches=ugv_paired,
            lwir_u16_patches=lwir_crops,
            has_paired_views=has_paired,
            paired_indices=paired_uav_indices,
            train_paired_indices=train_pair_pos if (train_pair_pos and eval_pair_pos) else None,
            eval_paired_indices=eval_pair_pos if (train_pair_pos and eval_pair_pos) else None,
            in_domain_train_indices=in_dom_train if (len(in_dom_train) >= 8 and len(in_dom_eval) >= 8) else None,
            in_domain_eval_indices=in_dom_eval if (len(in_dom_train) >= 8 and len(in_dom_eval) >= 8) else None,
            subdataset_counts={"canonical": n_canon, "anchor_pairs_train": len(train_pair_pos), "anchor_pairs_eval": len(eval_pair_pos)},
            anchor_ids=aids,
            source_paths=sources,
        )

    # Strictly ignore incomplete `.tier2-staging-*` directories
    manifest_p = isaac_dir / "isaac45_tier2_manifest.json"
    if not manifest_p.is_file():
        manifest_p = isaac_dir / "manifest.json"
    npz_cands = sorted(p for p in isaac_dir.glob("*.npz") if not p.name.startswith("."))
    if npz_cands:
        z = np.load(npz_cands[0], allow_pickle=False)
        uav_k = next((k for k in ("uav_rgb_crops", "eval_uav_crops", "rgb_crops") if k in z.files), None)
        ugv_k = next((k for k in ("ugv_rgb_crops", "eval_ugv_crops") if k in z.files), None)
        if uav_k is not None:
            uav_arr = np.asarray(z[uav_k], dtype=np.uint8)[:max_crops]
            paired = bool(ugv_k is not None and len(z[ugv_k]) >= len(uav_arr))
            ugv_list = [np.asarray(z[ugv_k][i], dtype=np.uint8) for i in range(len(uav_arr))] if paired else []
            return DomainPatchSet(
                domain_id="isaac45_rtx",
                description=f"Isaac Sim 4.5.0 RTX finalized NPZ ({npz_cands[0].name})",
                rgb_uav_patches=[uav_arr[i] for i in range(len(uav_arr))],
                rgb_ugv_patches=ugv_list,
                has_paired_views=paired,
                paired_indices=list(range(len(uav_arr))) if paired else [],
                anchor_ids=[f"isaac45_{i:03d}" for i in range(len(uav_arr))],
                source_paths=[str(npz_cands[0])],
            )

    # Fallback: check for finalized non-hidden top-level RGB PNGs
    pngs = sorted(
        p for p in isaac_dir.rglob("*.png")
        if not any(part.startswith(".") for part in p.relative_to(isaac_dir).parts)
        and "lwir" not in p.name.lower()
        and "thermal" not in p.name.lower()
    )
    if len(pngs) >= 8:
        crops = [
            np.asarray(Image.open(p).convert("RGB").resize((96, 96), Image.Resampling.BILINEAR), dtype=np.uint8)
            for p in pngs[:max_crops]
        ]
        return DomainPatchSet(
            domain_id="isaac45_rtx",
            description=f"Isaac Sim 4.5.0 RTX finalized renders ({len(crops)} frames)",
            rgb_uav_patches=crops,
            rgb_ugv_patches=[],
            has_paired_views=False,
            paired_indices=[],
            anchor_ids=[p.stem for p in pngs[:max_crops]],
            source_paths=[str(isaac_dir)],
        )
    return None


def load_domain3_real_outdoor(
    agtcv_npz: Path = DEFAULT_AGTCV_NPZ,
    m2p2_npz: Path = DEFAULT_M2P2_NPZ,
    go_npz: Path = DEFAULT_GO_NPZ,
    max_per_extra_dataset: int = 32,
) -> Optional[DomainPatchSet]:
    """Load Domain 3: Real outdoor field patches (AGT-CV disjoint parks + M2P2 Husky + GO Warthog).

    Keeps AGT-CV's true paired UAV<->UGV train/eval splits strictly intact while ingesting finalized
    M2P2 (`m2p2_husky_lwir_bundle.npz`) and GO (`go_warthog_lwir_rgb_bundle.npz`) `rgb_patches`
    with stratified train (`splits==0`) / eval (`splits==1`) tracking.
    """
    uav_list: List[np.ndarray] = []
    ugv_paired: List[np.ndarray] = []
    paired_uav_indices: List[int] = []
    train_pair_pos: List[int] = []
    eval_pair_pos: List[int] = []
    in_dom_train: List[int] = []
    in_dom_eval: List[int] = []
    sub_counts: Dict[str, int] = {}
    aids: List[str] = []
    sources: List[str] = []

    if agtcv_npz.is_file():
        z = np.load(agtcv_npz, allow_pickle=False)
        n_agt = 0
        for pref in ("train", "eval"):
            uk, gk = f"{pref}_uav_crops", f"{pref}_ugv_crops"
            if uk in z.files and gk in z.files:
                u_arr = np.asarray(z[uk], dtype=np.uint8)
                g_arr = np.asarray(z[gk], dtype=np.uint8)
                pids = z[f"{pref}_patch_pair_id"] if f"{pref}_patch_pair_id" in z.files else [f"agtcv_{pref}_{i}" for i in range(len(u_arr))]
                for i in range(len(u_arr)):
                    uav_idx = len(uav_list)
                    pair_pos = len(ugv_paired)
                    uav_list.append(u_arr[i])
                    ugv_paired.append(g_arr[i])
                    paired_uav_indices.append(uav_idx)
                    aids.append(str(pids[i]))
                    n_agt += 1
                    if pref == "train":
                        train_pair_pos.append(pair_pos)
                        in_dom_train.append(uav_idx)
                    else:
                        eval_pair_pos.append(pair_pos)
                        in_dom_eval.append(uav_idx)
        sub_counts["agtcv_paired"] = n_agt
        sources.append(str(agtcv_npz))

    # Ingest finalized M2P2 Husky & GO Warthog real outdoor RGB bundles (single-view: enriches domain pool
    # and disjoint in-domain train/eval splits WITHOUT duplicating fake UGV pairs!)
    for label, cand_p in (("m2p2", m2p2_npz), ("go_warthog", go_npz)):
        if cand_p.is_file():
            z = np.load(cand_p, allow_pickle=False)
            rk = next(
                (k for k in ("rgb_patches", "rgb_crops", "eval_rgb_crops", "ugv_rgb_crops", "train_rgb_crops") if k in z.files),
                None,
            )
            if rk is not None:
                arr = np.asarray(z[rk], dtype=np.uint8)
                splits = np.asarray(z["splits"], dtype=np.int64) if "splits" in z.files else None
                n_added = 0
                if splits is not None and len(splits) == len(arr):
                    half_cap = max(2, int(max_per_extra_dataset) // 2)
                    for sp_val, bucket in ((0, in_dom_train), (1, in_dom_eval)):
                        sp_idxs = np.where(splits == sp_val)[0]
                        if len(sp_idxs) == 0:
                            continue
                        take = sp_idxs[np.linspace(0, len(sp_idxs) - 1, min(half_cap, len(sp_idxs)), dtype=np.int64)]
                        for raw_i in take:
                            uav_idx = len(uav_list)
                            uav_list.append(np.ascontiguousarray(arr[int(raw_i)]))
                            aids.append(f"{label}_s{sp_val}_{int(raw_i):04d}")
                            bucket.append(uav_idx)
                            n_added += 1
                else:
                    take = np.linspace(0, len(arr) - 1, min(int(max_per_extra_dataset), len(arr)), dtype=np.int64)
                    for j, raw_i in enumerate(take):
                        uav_idx = len(uav_list)
                        uav_list.append(np.ascontiguousarray(arr[int(raw_i)]))
                        aids.append(f"{label}_{int(raw_i):04d}")
                        (in_dom_train if j < len(take) // 2 else in_dom_eval).append(uav_idx)
                        n_added += 1
                sub_counts[label] = n_added
                sources.append(str(cand_p))

    if not uav_list:
        return None
    has_paired = len(ugv_paired) >= 4
    return DomainPatchSet(
        domain_id="real_outdoor",
        description=(
            f"Real outdoor field patches ({', '.join(Path(s).name for s in sources)}; "
            f"{len(uav_list)} total {sub_counts}, {len(ugv_paired)} paired UAV<->UGV "
            f"[{len(train_pair_pos)} train / {len(eval_pair_pos)} eval])"
        ),
        rgb_uav_patches=uav_list,
        rgb_ugv_patches=ugv_paired,
        has_paired_views=has_paired,
        paired_indices=paired_uav_indices,
        train_paired_indices=train_pair_pos if (train_pair_pos and eval_pair_pos) else None,
        eval_paired_indices=eval_pair_pos if (train_pair_pos and eval_pair_pos) else None,
        in_domain_train_indices=in_dom_train if (len(in_dom_train) >= 8 and len(in_dom_eval) >= 8) else None,
        in_domain_eval_indices=in_dom_eval if (len(in_dom_train) >= 8 and len(in_dom_eval) >= 8) else None,
        subdataset_counts=sub_counts,
        anchor_ids=aids,
        source_paths=sources,
    )


# ---------------------------------------------------------------------------
# 4. Multi-Depth Frozen Feature Extraction & Audit Engine
# ---------------------------------------------------------------------------
def _configure_colab_cache_env(cache_base: Path) -> Path:
    """Rebind `midlayer_extractor` safe cache root to Colab `/content/...` so ConvNeXt & DINOv2 download cleanly."""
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
        raise RuntimeError(f"Failed to configure Colab safe cache env under {cache_res}")
    me_mod.require_safe_cache_dir("TIMM_CACHE_DIR")
    me_mod.require_safe_cache_dir("HF_HUB_CACHE")
    return resolved


def extract_multidepth_rgb_features(
    backbone_name: str,
    patches_rgb: Sequence[np.ndarray],
    device_str: str,
    is_colab: bool = False,
    untrained_random: bool = False,
    random_seed: int = 819,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Extract shallow (0-25%), mid (55-75%), and final (100%) frozen features for RGB patches."""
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
                    _n_pos = int(_sd[_pe_k].shape[0])
                    _sd[_pid_k] = torch.arange(_n_pos, dtype=torch.long).unsqueeze(0)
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

    def _pool_map(fmap: torch.Tensor) -> np.ndarray:
        flat = fmap.squeeze(0).reshape(fmap.shape[1], -1)
        mu = flat.mean(dim=-1)
        sd = flat.std(dim=-1, unbiased=False)
        return torch.cat([mu, sd], dim=0).detach().cpu().numpy().astype(np.float32)

    depths = ("shallow", "mid", "final")
    buckets: Dict[str, List[np.ndarray]] = {d: [] for d in depths}
    try:
        for img in patches_rgb:
            maps = ext.extract_multidepth(img)
            for d in depths:
                buckets[d].append(_pool_map(maps[d]))
        meta = {
            "requested_backbone": backbone_name,
            "resolved_rgb_backbone": rgb_arch,
            "modality_audited": "rgb_3ch (matched across all 3 domains; convnext_s_lwir uses its ConvNeXt-Small RGB trunk)",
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


def audit_backbone_across_domains(
    backbone_name: str,
    domains: Dict[str, DomainPatchSet],
    device_str: str,
    is_colab: bool = False,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run full depth x random CKA, Shesha, and Zero-Shot PQ-16 transfer audit for one backbone."""
    t0 = time.perf_counter()
    # Extract pretrained (shallow/mid/final) + matched untrained_random (mid) for every available domain
    feats_uav: Dict[str, Dict[str, np.ndarray]] = {}
    feats_ugv: Dict[str, Dict[str, np.ndarray]] = {}
    extract_meta: Dict[str, Any] = {}

    for dom_id, dom in domains.items():
        pre_uav, meta_pre = extract_multidepth_rgb_features(
            backbone_name, dom.rgb_uav_patches, device_str=device_str, is_colab=is_colab, untrained_random=False
        )
        rnd_uav, meta_rnd = extract_multidepth_rgb_features(
            backbone_name, dom.rgb_uav_patches, device_str=device_str, is_colab=is_colab, untrained_random=True, random_seed=819
        )
        feats_uav[dom_id] = {
            "shallow": pre_uav["shallow"],
            "mid": pre_uav["mid"],
            "final": pre_uav["final"],
            "random": rnd_uav["mid"],
        }
        extract_meta.setdefault("pretrained", meta_pre)
        extract_meta.setdefault("untrained_random", meta_rnd)

        if dom.has_paired_views and dom.rgb_ugv_patches:
            pre_ugv, _ = extract_multidepth_rgb_features(
                backbone_name, dom.rgb_ugv_patches, device_str=device_str, is_colab=is_colab, untrained_random=False
            )
            rnd_ugv, _ = extract_multidepth_rgb_features(
                backbone_name, dom.rgb_ugv_patches, device_str=device_str, is_colab=is_colab, untrained_random=True, random_seed=819
            )
            feats_ugv[dom_id] = {
                "shallow": pre_ugv["shallow"],
                "mid": pre_ugv["mid"],
                "final": pre_ugv["final"],
                "random": rnd_ugv["mid"],
            }

    depth_keys = ("shallow", "mid", "final", "random")
    dom_ids = sorted(domains.keys())
    depth_results: Dict[str, Any] = {}

    for dk in depth_keys:
        per_domain_stats: Dict[str, Any] = {}
        for dom_id in dom_ids:
            dom = domains[dom_id]
            xu = feats_uav[dom_id][dk]
            n_u = int(xu.shape[0])

            # Strictly held-out in-domain ambient reconstruction PQ-16 audit:
            # - If domain has disjoint train/eval splits (isaac45_rtx sites 0-3->4-5; real_outdoor AGT-CV+M2P2+GO),
            #   fit strictly on train and reconstruct held-out eval into ambient R^D (zero cross-park leakage!).
            # - Else (single-scene blender_optix), 2-fold held-out cross-fit reconstructed back into ambient R^D
            #   at exact original sample indices (single canonical coordinate frame, zero PCA sign mismatch!).
            if dom.in_domain_train_indices and dom.in_domain_eval_indices:
                tr_i = dom.in_domain_train_indices
                ev_i = dom.in_domain_eval_indices
                codec_in = PCAWhitenedPQ16Codec(latent_dim=96, num_subspaces=16, seed=seed).fit(xu[tr_i])
                x_ref_amb, _, _, x_hat_amb, wire_stats = codec_in.encode_decode_wire(xu[ev_i])
                wire_stats["evaluation_protocol"] = "strict_disjoint_train_to_eval_ambient"
                wire_stats["n_fit"] = len(tr_i)
                wire_stats["n_eval"] = len(ev_i)
            else:
                idx_a = np.arange(0, n_u, 2)
                idx_b = np.arange(1, n_u, 2)
                codec_a_in = PCAWhitenedPQ16Codec(latent_dim=96, num_subspaces=16, seed=seed).fit(xu[idx_a])
                codec_b_in = PCAWhitenedPQ16Codec(latent_dim=96, num_subspaces=16, seed=seed + 1).fit(xu[idx_b])
                xu_b, _, _, xh_b, wire_b = codec_a_in.encode_decode_wire(xu[idx_b])
                xu_a, _, _, xh_a, wire_a = codec_b_in.encode_decode_wire(xu[idx_a])
                x_ref_amb = np.zeros_like(xu, dtype=np.float32)
                x_hat_amb = np.zeros_like(xu, dtype=np.float32)
                x_ref_amb[idx_a] = xu_a
                x_ref_amb[idx_b] = xu_b
                x_hat_amb[idx_a] = xh_a
                x_hat_amb[idx_b] = xh_b
                wire_stats = dict(wire_a)
                wire_stats["subspace_energy_retained"] = round(
                    0.5 * (wire_a["subspace_energy_retained"] + wire_b["subspace_energy_retained"]), 4
                )
                wire_stats["ambient_cosine_fidelity"] = round(
                    0.5 * (wire_a["ambient_cosine_fidelity"] + wire_b["ambient_cosine_fidelity"]), 4
                )
                wire_stats["latent_cosine_fidelity"] = round(
                    0.5 * (wire_a["latent_cosine_fidelity"] + wire_b["latent_cosine_fidelity"]), 4
                )
                wire_stats["evaluation_protocol"] = "2fold_heldout_crossfit_ambient"

            pq16_cka = compute_linear_cka(x_ref_amb, x_hat_amb)
            pq16_cka_deb = compute_debiased_linear_cka(x_ref_amb, x_hat_amb)
            pq16_shesha = compute_shesha_geometric_stability(x_ref_amb, x_hat_amb, knn_k=5)

            d_stat: Dict[str, Any] = {
                "n_samples": n_u,
                "feat_dim": int(xu.shape[1]),
                "erank": round(compute_effective_rank(xu), 2),
                "in_domain_pq16_wire": wire_stats,
                "in_domain_pq16_cka": round(pq16_cka, 4),
                "in_domain_pq16_cka_debiased": round(pq16_cka_deb, 4),
                "in_domain_pq16_shesha": pq16_shesha,
            }
            if dom_id in feats_ugv and dom.paired_indices:
                p_idx = dom.paired_indices
                xu_p = xu[p_idx]
                xg_p = feats_ugv[dom_id][dk]
                # Exact paired UAV <-> UGV CKA, Debiased CKA, Shesha over all true paired views
                d_stat["paired_uav_ugv_n_pairs"] = int(len(p_idx))
                d_stat["paired_uav_ugv_cka"] = round(compute_linear_cka(xu_p, xg_p), 4)
                d_stat["paired_uav_ugv_cka_debiased"] = round(compute_debiased_linear_cka(xu_p, xg_p), 4)
                d_stat["paired_uav_ugv_shesha"] = compute_shesha_geometric_stability(xu_p, xg_p, knn_k=5)

                # Strictly held-out target-domain oracle PQ-16 retrieval (fit on train split, eval on eval split)
                if dom.train_paired_indices and dom.eval_paired_indices:
                    tr_p = dom.train_paired_indices
                    ev_p = dom.eval_paired_indices
                    oracle_fit = np.concatenate([xu_p[tr_p], xg_p[tr_p]], axis=0)
                    xu_ev, xg_ev = xu_p[ev_p], xg_p[ev_p]
                    split_protocol = "strict_disjoint_train_to_eval"
                else:
                    half = max(2, len(p_idx) // 2)
                    oracle_fit = np.concatenate([xu_p[:half], xg_p[:half]], axis=0)
                    xu_ev, xg_ev = xu_p[half:], xg_p[half:]
                    split_protocol = "heldout_second_half"

                codec_oracle = PCAWhitenedPQ16Codec(latent_dim=96, num_subspaces=16, seed=seed).fit(oracle_fit)
                _, _, zq_u_ev, _, _ = codec_oracle.encode_decode_wire(xu_ev)
                _, _, zq_g_ev, _, _ = codec_oracle.encode_decode_wire(xg_ev)
                oracle_ret = evaluate_crossview_retrieval_metrics(zq_u_ev, zq_g_ev)
                oracle_ret["protocol"] = split_protocol
                d_stat["oracle_in_domain_pq16_retrieval"] = oracle_ret
                d_stat["raw_cosine_retrieval_eval"] = evaluate_crossview_retrieval_metrics(xu_ev, xg_ev)
                d_stat["raw_cosine_retrieval_all_paired"] = evaluate_crossview_retrieval_metrics(xu_p, xg_p)
            per_domain_stats[dom_id] = d_stat

        # Pairwise cross-domain audits (unpaired geometry + zero-shot ambient PQ-16 transfer)
        cross_domain_pairs: Dict[str, Any] = {}
        for i in range(len(dom_ids)):
            for j in range(i + 1, len(dom_ids)):
                da, db = dom_ids[i], dom_ids[j]
                xa, xb = feats_uav[da][dk], feats_uav[db][dk]
                unpaired_geo = compute_unpaired_cross_domain_geometry(xa, xb, subspace_k=8)

                # Zero-shot PQ-16 transfer A -> B (codec fitted STRICTLY on Domain A, zero target adaptation!)
                # Compare true target ambient features xb_unit against reconstructed ambient xb_hat_from_a
                # so BOTH cross-domain PCA subspace projection loss AND PQ-16 quantization loss are penalized!
                codec_a = PCAWhitenedPQ16Codec(latent_dim=96, num_subspaces=16, seed=seed).fit(xa)
                xb_unit, zb_cont_from_a, zb_pq16_from_a, xb_hat_from_a, wire_a2b = codec_a.encode_decode_wire(xb)
                zs_pq16_cka = compute_linear_cka(xb_unit, xb_hat_from_a)
                zs_pq16_cka_deb = compute_debiased_linear_cka(xb_unit, xb_hat_from_a)
                zs_pq16_shesha = compute_shesha_geometric_stability(xb_unit, xb_hat_from_a, knn_k=5)
                zs_latent_cka_deb = compute_debiased_linear_cka(zb_cont_from_a, zb_pq16_from_a)

                pair_entry: Dict[str, Any] = {
                    "source_domain": da,
                    "target_domain": db,
                    "unpaired_geometry": unpaired_geo,
                    "zero_shot_pq16_a_to_b": {
                        "evaluation_space": "ambient_R^D (captures PCA projection loss + PQ-16 quantization loss)",
                        "wire_stats": wire_a2b,
                        "cka": round(zs_pq16_cka, 4),
                        "cka_debiased": round(zs_pq16_cka_deb, 4),
                        "latent_only_cka_debiased": round(zs_latent_cka_deb, 4),
                        "shesha": zs_pq16_shesha,
                    },
                }

                # If target domain B has paired UAV<->UGV views (isaac45_rtx or real_outdoor AGT-CV),
                # evaluate zero-shot Source-A PQ-16 on the EXACT same held-out eval split as Target-Oracle!
                dom_b = domains[db]
                if db in feats_ugv and dom_b.paired_indices:
                    xu_bp = feats_uav[db][dk][dom_b.paired_indices]
                    xg_bp = feats_ugv[db][dk]
                    if dom_b.train_paired_indices and dom_b.eval_paired_indices:
                        ev_p = dom_b.eval_paired_indices
                        xu_bev, xg_bev = xu_bp[ev_p], xg_bp[ev_p]
                    else:
                        half = max(2, len(dom_b.paired_indices) // 2)
                        xu_bev, xg_bev = xu_bp[half:], xg_bp[half:]
                    _, _, z_u_zs, _, _ = codec_a.encode_decode_wire(xu_bev)
                    _, _, z_g_zs, _, _ = codec_a.encode_decode_wire(xg_bev)
                    zs_ret = evaluate_crossview_retrieval_metrics(z_u_zs, z_g_zs)
                    oracle_ret = per_domain_stats[db]["oracle_in_domain_pq16_retrieval"]
                    mrr_retention_pct = (
                        round(100.0 * zs_ret["mrr"] / oracle_ret["mrr"], 2)
                        if oracle_ret["mrr"] > 1e-6
                        else None
                    )
                    r5_retention_pct = (
                        round(100.0 * zs_ret["recall_at_5"] / oracle_ret["recall_at_5"], 2)
                        if oracle_ret["recall_at_5"] > 1e-6
                        else None
                    )
                    pair_entry["zero_shot_pq16_a_to_b"]["target_crossview_retrieval"] = zs_ret
                    pair_entry["zero_shot_pq16_a_to_b"]["target_oracle_retrieval"] = oracle_ret
                    pair_entry["zero_shot_pq16_a_to_b"]["mrr_retention_vs_target_oracle_pct"] = mrr_retention_pct
                    pair_entry["zero_shot_pq16_a_to_b"]["r5_retention_vs_target_oracle_pct"] = r5_retention_pct

                # If both domains share identical anchor_ids (e.g. Blender OPTIX <-> Isaac Sim 4.5 RTX),
                # also compute EXACT sample-paired CKA + Debiased CKA + Shesha on matched anchors!
                a_ids = domains[da].anchor_ids or []
                b_ids = domains[db].anchor_ids or []
                shared = sorted(set(a_ids) & set(b_ids))
                if len(shared) >= 4:
                    a_map = {k: idx for idx, k in enumerate(a_ids)}
                    b_map = {k: idx for idx, k in enumerate(b_ids)}
                    ia = [a_map[k] for k in shared]
                    ib = [b_map[k] for k in shared]
                    pair_entry["exact_anchor_paired_audit"] = {
                        "n_matched_anchors": len(shared),
                        "linear_cka": round(compute_linear_cka(xa[ia], xb[ib]), 4),
                        "debiased_linear_cka": round(compute_debiased_linear_cka(xa[ia], xb[ib]), 4),
                        "shesha": compute_shesha_geometric_stability(xa[ia], xb[ib], knn_k=5),
                    }

                cross_domain_pairs[f"{da}__to__{db}"] = pair_entry

        depth_results[dk] = {
            "per_domain": per_domain_stats,
            "cross_domain_pairs": cross_domain_pairs,
        }

    # Summarize mid vs shallow/final/random Shesha & zero-shot retention across every cross-domain pair
    pair_keys = sorted(depth_results["mid"]["cross_domain_pairs"].keys())
    depth_comparison_summary: Dict[str, Any] = {}
    for pk in pair_keys:
        depth_comparison_summary[pk] = {}
        for dk in depth_keys:
            cp = depth_results[dk]["cross_domain_pairs"][pk]
            zs = cp["zero_shot_pq16_a_to_b"]
            zs_ret = zs.get("target_crossview_retrieval") or {}
            or_ret = zs.get("target_oracle_retrieval") or {}
            depth_comparison_summary[pk][dk] = {
                "unpaired_geometry_stability": cp["unpaired_geometry"]["unpaired_geometry_stability"],
                "grassmann_overlap": cp["unpaired_geometry"]["grassmann_subspace_overlap"],
                "paired_cka": cp.get("exact_anchor_paired_audit", {}).get("linear_cka"),
                "paired_cka_debiased": cp.get("exact_anchor_paired_audit", {}).get("debiased_linear_cka"),
                "paired_shesha": cp.get("exact_anchor_paired_audit", {}).get("shesha", {}).get("shesha_composite"),
                "zs_pq16_shesha": zs["shesha"]["shesha_composite"],
                "zs_pq16_cka_debiased": zs["cka_debiased"],
                "zs_pq16_subspace_energy": zs["wire_stats"]["subspace_energy_retained"],
                "zs_pq16_mrr": zs_ret.get("mrr"),
                "oracle_pq16_mrr": or_ret.get("mrr"),
                "zs_pq16_r1": zs_ret.get("recall_at_1"),
                "zs_pq16_r5": zs_ret.get("recall_at_5"),
                "zs_pq16_mrr_retention_pct": zs.get("mrr_retention_vs_target_oracle_pct"),
            }

    # Explicit fail-closed node_029 Pass-Gate Evaluation (PASS / PARTIAL_PASS / FAIL)
    bb_status, pass_gates = evaluate_node029_pass_gates(depth_comparison_summary)

    return {
        "status": bb_status,
        "backbone": backbone_name,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "extract_meta": extract_meta,
        "pass_gates": pass_gates,
        "depths": depth_results,
        "depth_comparison_summary": depth_comparison_summary,
    }


def evaluate_node029_pass_gates(
    depth_comparison_summary: Dict[str, Any],
) -> Tuple[str, Dict[str, Any]]:
    """Fail-closed node_029 pass-gate evaluator returning `(status, pass_gates)` in {PASS, PARTIAL_PASS, FAIL}."""
    pair_keys = sorted(depth_comparison_summary.keys())
    required_3domain_pairs = (
        "blender_optix__to__isaac45_rtx",
        "blender_optix__to__real_outdoor",
        "isaac45_rtx__to__real_outdoor",
    )
    has_all_3_domains = all(pk in depth_comparison_summary for pk in required_3domain_pairs)

    sim_pair = depth_comparison_summary.get("blender_optix__to__isaac45_rtx")
    paired_sim_mid_beats_final = bool(
        sim_pair is not None
        and sim_pair["mid"].get("paired_cka_debiased") is not None
        and sim_pair["final"].get("paired_cka_debiased") is not None
        and sim_pair["mid"].get("paired_shesha") is not None
        and sim_pair["final"].get("paired_shesha") is not None
        and sim_pair["mid"]["paired_cka_debiased"] > sim_pair["final"]["paired_cka_debiased"]
        and sim_pair["mid"]["paired_shesha"] > sim_pair["final"]["paired_shesha"]
    )
    paired_sim_mid_beats_random = bool(
        sim_pair is not None
        and sim_pair["mid"].get("paired_cka_debiased") is not None
        and sim_pair["random"].get("paired_cka_debiased") is not None
        and sim_pair["mid"].get("paired_shesha") is not None
        and sim_pair["random"].get("paired_shesha") is not None
        and sim_pair["mid"]["paired_cka_debiased"] > sim_pair["random"]["paired_cka_debiased"]
        and sim_pair["mid"]["paired_shesha"] > sim_pair["random"]["paired_shesha"]
    )

    retention_checks: Dict[str, Any] = {}
    all_ret_ge_85 = True
    any_ret = False
    for pk in pair_keys:
        ret_pct = depth_comparison_summary[pk]["mid"].get("zs_pq16_mrr_retention_pct")
        if ret_pct is not None:
            any_ret = True
            passed_85 = bool(ret_pct >= 85.0)
            retention_checks[pk] = {
                "mid_mrr_retention_pct": ret_pct,
                "mid_zs_mrr": depth_comparison_summary[pk]["mid"].get("zs_pq16_mrr"),
                "mid_oracle_mrr": depth_comparison_summary[pk]["mid"].get("oracle_pq16_mrr"),
                "passes_ge_85pct": passed_85,
            }
            if not passed_85:
                all_ret_ge_85 = False

    sim_to_real_present = [
        pk for pk in ("blender_optix__to__real_outdoor", "isaac45_rtx__to__real_outdoor") if pk in retention_checks
    ]
    sim_to_real_mrr_retention_ge_85pct = bool(
        len(sim_to_real_present) > 0 and all(retention_checks[pk]["passes_ge_85pct"] for pk in sim_to_real_present)
    )
    zero_shot_all_pairs_ge_85pct = bool(any_ret and all_ret_ge_85)

    zs_shesha_checks: Dict[str, Any] = {}
    depth_decay_summary: Dict[str, Any] = {}
    for pk in pair_keys:
        m = depth_comparison_summary[pk]["mid"]
        sh = depth_comparison_summary[pk]["shallow"]
        fn = depth_comparison_summary[pk]["final"]
        rn = depth_comparison_summary[pk]["random"]
        s_mid = m["zs_pq16_shesha"]
        zs_shesha_checks[pk] = {
            "mid_vs_shallow_delta": round(s_mid - sh["zs_pq16_shesha"], 4),
            "mid_vs_final_delta": round(s_mid - fn["zs_pq16_shesha"], 4),
            "mid_vs_random_delta": round(s_mid - rn["zs_pq16_shesha"], 4),
            "mid_beats_shallow_and_final": bool(s_mid > sh["zs_pq16_shesha"] and s_mid > fn["zs_pq16_shesha"]),
        }
        decay_entry: Dict[str, Any] = {
            "zs_pq16_cka_deb_mid_vs_shallow": round(m["zs_pq16_cka_debiased"] - sh["zs_pq16_cka_debiased"], 4),
            "zs_pq16_cka_deb_mid_vs_final": round(m["zs_pq16_cka_debiased"] - fn["zs_pq16_cka_debiased"], 4),
            "zs_pq16_cka_deb_mid_vs_random": round(m["zs_pq16_cka_debiased"] - rn["zs_pq16_cka_debiased"], 4),
        }
        if m.get("zs_pq16_mrr") is not None and sh.get("zs_pq16_mrr") is not None and fn.get("zs_pq16_mrr") is not None:
            decay_entry["zs_pq16_mrr_mid_vs_shallow"] = round(m["zs_pq16_mrr"] - sh["zs_pq16_mrr"], 4)
            decay_entry["zs_pq16_mrr_mid_vs_final"] = round(m["zs_pq16_mrr"] - fn["zs_pq16_mrr"], 4)
            decay_entry["zs_pq16_mrr_mid_vs_random"] = (
                round(m["zs_pq16_mrr"] - rn["zs_pq16_mrr"], 4) if rn.get("zs_pq16_mrr") is not None else None
            )
        if m.get("paired_cka_debiased") is not None and fn.get("paired_cka_debiased") is not None:
            decay_entry["paired_cka_deb_mid_vs_shallow"] = (
                round(m["paired_cka_debiased"] - sh["paired_cka_debiased"], 4)
                if sh.get("paired_cka_debiased") is not None
                else None
            )
            decay_entry["paired_cka_deb_mid_vs_final"] = round(m["paired_cka_debiased"] - fn["paired_cka_debiased"], 4)
            decay_entry["paired_cka_deb_mid_vs_random"] = (
                round(m["paired_cka_debiased"] - rn["paired_cka_debiased"], 4)
                if rn.get("paired_cka_debiased") is not None
                else None
            )
        depth_decay_summary[pk] = decay_entry

    pass_gates = {
        "has_all_3_domains": has_all_3_domains,
        "paired_sim_mid_beats_final": paired_sim_mid_beats_final,
        "paired_sim_mid_beats_random": paired_sim_mid_beats_random,
        "sim_to_real_mrr_retention_ge_85pct": sim_to_real_mrr_retention_ge_85pct,
        "zero_shot_pq16_mrr_retention_ge_85pct_all_pairs": zero_shot_all_pairs_ge_85pct,
        "retention_by_pair": retention_checks,
        "depth_decay_summary": depth_decay_summary,
        "zs_pq16_ambient_shesha_by_pair": zs_shesha_checks,
    }

    core_gates = [
        paired_sim_mid_beats_final,
        paired_sim_mid_beats_random,
        sim_to_real_mrr_retention_ge_85pct,
        zero_shot_all_pairs_ge_85pct,
    ]
    if has_all_3_domains and all(core_gates):
        status = "PASS"
    elif sum(1 for g in core_gates if g) == 0 or (not sim_to_real_mrr_retention_ge_85pct and not paired_sim_mid_beats_final):
        status = "FAIL"
    else:
        status = "PARTIAL_PASS"
    return status, pass_gates


def aggregate_overall_status(results_by_bb: Dict[str, Any]) -> str:
    """Fail-closed aggregate status across backbones: PASS / PARTIAL_PASS / FAIL."""
    if not results_by_bb:
        return "FAIL"
    statuses = [str(r.get("status", "FAIL")) for r in results_by_bb.values()]
    if all(s == "PASS" for s in statuses):
        return "PASS"
    if all(s == "FAIL" for s in statuses):
        return "FAIL"
    return "PARTIAL_PASS"


# ---------------------------------------------------------------------------
# 5. Colab A100 Remote Orchestration (stdin-piped CLI, timeout -k 10, zero `/` writes)
# ---------------------------------------------------------------------------
def _save_domains_bundle_npz(domains: Dict[str, DomainPatchSet], bundle_path: Path) -> Path:
    """Serialize all extracted 96x96 domain patch arrays into a compact compressed NPZ for Colab upload."""
    arrays: Dict[str, Any] = {}
    manifest: Dict[str, Any] = {}
    for dom_id, dom in sorted(domains.items()):
        arrays[f"{dom_id}__uav"] = np.stack(dom.rgb_uav_patches, axis=0).astype(np.uint8)
        if dom.rgb_ugv_patches:
            arrays[f"{dom_id}__ugv"] = np.stack(dom.rgb_ugv_patches, axis=0).astype(np.uint8)
        manifest[dom_id] = {
            "description": dom.description,
            "has_paired_views": bool(dom.has_paired_views),
            "paired_indices": dom.paired_indices or [],
            "train_paired_indices": dom.train_paired_indices,
            "eval_paired_indices": dom.eval_paired_indices,
            "in_domain_train_indices": dom.in_domain_train_indices,
            "in_domain_eval_indices": dom.in_domain_eval_indices,
            "subdataset_counts": dom.subdataset_counts or {},
            "anchor_ids": dom.anchor_ids or [],
            "source_paths": dom.source_paths or [],
        }
    arrays["manifest_json"] = np.array(json.dumps(manifest))
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(bundle_path, **arrays)
    return bundle_path


def _load_domains_bundle_npz(bundle_path: Path) -> Dict[str, DomainPatchSet]:
    z = np.load(bundle_path, allow_pickle=False)
    manifest = json.loads(str(z["manifest_json"]))
    out: Dict[str, DomainPatchSet] = {}
    for dom_id, meta in manifest.items():
        uav_arr = np.asarray(z[f"{dom_id}__uav"], dtype=np.uint8)
        ugv_k = f"{dom_id}__ugv"
        ugv_list = [np.asarray(z[ugv_k][i], dtype=np.uint8) for i in range(len(z[ugv_k]))] if ugv_k in z.files else []
        out[dom_id] = DomainPatchSet(
            domain_id=dom_id,
            description=str(meta["description"]),
            rgb_uav_patches=[uav_arr[i] for i in range(len(uav_arr))],
            rgb_ugv_patches=ugv_list,
            has_paired_views=bool(meta["has_paired_views"]),
            paired_indices=list(meta.get("paired_indices") or []),
            train_paired_indices=meta.get("train_paired_indices"),
            eval_paired_indices=meta.get("eval_paired_indices"),
            in_domain_train_indices=meta.get("in_domain_train_indices"),
            in_domain_eval_indices=meta.get("in_domain_eval_indices"),
            subdataset_counts=dict(meta.get("subdataset_counts") or {}),
            anchor_ids=list(meta.get("anchor_ids") or []),
            source_paths=list(meta.get("source_paths") or []),
        )
    return out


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
        raise ValueError(f"Status file {status_path} belongs to {data.get('session_name')!r}, not {session_name!r}")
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


def _run_colab_exec(
    session_info: Dict[str, Any],
    code: str,
    timeout_s: int = 300,
    max_attempts: int = 2,
) -> str:
    """Pipe Python code strictly via stdin into `colab exec -s <session> --timeout <int>` with process-group cleanup."""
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
            wrapped,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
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


def _build_colab_upload_tarball(domains: Dict[str, DomainPatchSet], staging_dir: Path) -> Dict[str, Any]:
    """Package lean code + compact NPZ domain bundle strictly under NAS scratch with SHA-256."""
    safe_stage = _require_under_nas(staging_dir, label="staging_dir")
    safe_stage.mkdir(parents=True, exist_ok=True)
    bundle_npz = _save_domains_bundle_npz(domains, safe_stage / "domains_bundle.npz")
    code_tar = safe_stage / "node029_colab_bundle.tar.gz"
    include_rels = (
        "u_physreuse/__init__.py",
        "u_physreuse/perception/__init__.py",
        "u_physreuse/perception/midlayer_extractor.py",
        "scripts/u_physreuse/run_three_domain_cka_shesha_audit.py",
    )
    tmp_tar = code_tar.with_suffix(".tar.gz.tmp")
    with tarfile.open(tmp_tar, "w:gz") as tf:
        for rel in include_rels:
            fp = PROJECT_ROOT / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Required package file missing: {fp}")
            tf.add(fp, arcname=rel)
        tf.add(bundle_npz, arcname="data/domains_bundle.npz")
    os.replace(tmp_tar, code_tar)
    return {
        "tar_path": str(code_tar),
        "size_mb": round(code_tar.stat().st_size / 1e6, 3),
        "sha256": hashlib.sha256(code_tar.read_bytes()).hexdigest(),
        "num_files": len(include_rels) + 1,
    }


def run_remote_colab_audit(
    args: argparse.Namespace,
    domains: Dict[str, DomainPatchSet],
    skipped_domains: Dict[str, str],
    backbones: List[str],
    safe_out: Path,
) -> None:
    session_name = str(args.colab_session)
    session_info = _resolve_colab_session(session_name)
    if not session_info["ready"]:
        raise RuntimeError(f"Colab session {session_name} is not ready (>=38 GiB GPU required): {session_info}")

    staging_dir = _require_under_nas(DEFAULT_STAGING_DIR / f"node029_{session_name}_{os.getpid()}", label="staging_dir")
    tar_info = _build_colab_upload_tarball(domains, staging_dir)

    run_token = uuid.uuid4().hex[:12]
    remote_tar = f"{COLAB_WORKDIR}/bundle_{run_token}.tar.gz"
    remote_out = f"{COLAB_WORKDIR}/report_{run_token}.json"

    # 1. Clean stale artifacts + pre-flight verify required Python deps on Colab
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
        raise RuntimeError(f"Colab preflight/init token missing:\n{init_out[-600:]}")

    # 2. Idempotent offset-seek chunked base64 upload via stdin (<=512 KB raw/chunk -> retry-safe & zero argv limit!)
    raw = Path(tar_info["tar_path"]).read_bytes()
    chunk_bytes = 512 * 1024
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
            raise RuntimeError(f"Chunk {idx} confirmation missing:\n{chunk_out[-400:]}")

    # 3. Verify SHA-256, unpack, and execute 4-backbone worker on Colab A100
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
    sys.executable, '-B', {COLAB_WORKDIR + '/scripts/u_physreuse/run_three_domain_cka_shesha_audit.py'!r},
    '--on-colab',
    '--data-bundle', {COLAB_WORKDIR + '/data/domains_bundle.npz'!r},
    '--backbones', {','.join(backbones)!r},
    '--seed', {str(int(args.seed))!r},
    '--out-json', out_p,
]
res = subprocess.run(cmd, cwd={COLAB_WORKDIR!r}, env=env, capture_output=True, text=True)
print(res.stdout[-3000:])
if res.returncode != 0:
    print(res.stderr[-2500:], file=sys.stderr)
    raise RuntimeError(f'Worker failed rc={{res.returncode}}')
assert os.path.isfile(out_p) and os.path.getsize(out_p) > 0, 'Worker did not produce report JSON'
print('WORKER_DONE:{run_token}')
"""
    worker_out = _run_colab_exec(session_info, worker_code, timeout_s=int(args.exec_timeout_s), max_attempts=1)
    if f"WORKER_DONE:{run_token}" not in worker_out:
        raise RuntimeError(f"Remote worker completion token missing:\n{worker_out[-1200:]}")

    # 4. Retrieve fresh report JSON via run-token-scoped base64 stdout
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
        raise RuntimeError(f"Failed to parse base64 report payload from Colab:\n{dl_out[-800:]}")
    parsed = json.loads(base64.b64decode("".join(m.group(1).split())).decode("utf-8"))
    parsed["colab_session"] = session_name
    parsed["skipped_domains"] = skipped_domains

    safe_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = safe_out.with_suffix(safe_out.suffix + f".tmp.{os.getpid()}")
    tmp_p.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
    os.replace(tmp_p, safe_out)
    print(worker_out[-3500:])


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Branch C node_029: Three-Domain Visual Transfer Geometry Audit")
    p.add_argument("--backbones", type=str, default=",".join(DEFAULT_BACKBONES))
    p.add_argument("--blender-dir", type=Path, default=DEFAULT_BLENDER_DIR)
    p.add_argument("--isaac45-dir", type=Path, default=DEFAULT_ISAAC45_DIR)
    p.add_argument("--agtcv-npz", type=Path, default=DEFAULT_AGTCV_NPZ)
    p.add_argument("--m2p2-npz", type=Path, default=DEFAULT_M2P2_NPZ)
    p.add_argument("--go-npz", type=Path, default=DEFAULT_GO_NPZ)
    p.add_argument("--data-bundle", type=Path, default=None, help="Pre-packed NPZ domain bundle (used with --on-colab)")
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--local-smoke", action="store_true", help="Run fast local CPU smoke audit on clip_vit_b32")
    p.add_argument("--colab-session", type=str, default=None, help="Dispatch full 4-backbone audit to live Colab A100 session")
    p.add_argument("--on-colab", action="store_true", help="Internal flag when executing inside Colab GPU runtime")
    p.add_argument("--exec-timeout-s", type=int, default=1200, help="Timeout in seconds for remote Colab execution")
    p.add_argument("--dry-run", action="store_true", help="Inspect discovered domains and exit without inference")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    t0 = time.perf_counter()

    # Fail-closed CPU niceness guardrail BEFORE any local PIL/NPZ I/O or tar/npz compression
    eff_nice: Optional[int] = None
    if not args.on_colab:
        eff_nice = enforce_cpu_niceness(min_nice=10)

    domains: Dict[str, DomainPatchSet] = {}
    skipped_domains: Dict[str, str] = {}

    if args.data_bundle is not None:
        domains = _load_domains_bundle_npz(args.data_bundle)
    else:
        d1 = load_domain1_blender_optix(args.blender_dir)
        if d1 is not None:
            domains[d1.domain_id] = d1
        else:
            skipped_domains["blender_optix"] = f"Missing finalized renders under {args.blender_dir}"

        d2 = load_domain2_isaac45_rtx(args.isaac45_dir)
        if d2 is not None:
            domains[d2.domain_id] = d2
        else:
            skipped_domains["isaac45_rtx"] = (
                f"Finalized Isaac Sim 4.5.0 RTX renders not yet present under {args.isaac45_dir} "
                "(incomplete .tier2-staging-* ignored; graceful skip)"
            )

        d3 = load_domain3_real_outdoor(args.agtcv_npz, args.m2p2_npz, args.go_npz)
        if d3 is not None:
            domains[d3.domain_id] = d3
        else:
            skipped_domains["real_outdoor"] = f"Missing real outdoor patch bundles ({args.agtcv_npz})"

    backbones = ["clip_vit_b32"] if args.local_smoke else [b.strip() for b in args.backbones.split(",") if b.strip()]
    out_path = args.out_json if args.out_json is not None else (
        DEFAULT_SMOKE_REPORT_JSON if args.local_smoke else DEFAULT_REPORT_JSON
    )
    safe_out = out_path.expanduser().resolve() if args.on_colab else _require_under_nas(out_path, label="out_json")

    if args.dry_run:
        dry_payload: Dict[str, Any] = {
            "mode": "dry_run",
            "cpu_niceness": eff_nice,
            "backbones": backbones,
            "available_domains": {
                k: {
                    "n_uav": len(v.rgb_uav_patches),
                    "n_ugv_paired": len(v.rgb_ugv_patches),
                    "has_paired_views": v.has_paired_views,
                    "n_train_paired": len(v.train_paired_indices or []),
                    "n_eval_paired": len(v.eval_paired_indices or []),
                    "n_in_dom_train": len(v.in_domain_train_indices or []),
                    "n_in_dom_eval": len(v.in_domain_eval_indices or []),
                    "subdataset_counts": v.subdataset_counts or {},
                    "description": v.description,
                }
                for k, v in domains.items()
            },
            "skipped_domains": skipped_domains,
            "out_json": str(safe_out),
        }
        if args.colab_session and not args.on_colab:
            dry_payload["colab_session_info"] = _resolve_colab_session(str(args.colab_session))
            dry_stage = _require_under_nas(DEFAULT_STAGING_DIR / f"node029_dryrun_{os.getpid()}", label="staging_dir")
            dry_payload["colab_tarball"] = _build_colab_upload_tarball(domains, dry_stage)
        print(json.dumps(dry_payload, indent=2))
        return

    if len(domains) < 2:
        raise RuntimeError(f"Need >= 2 finalized visual domains for cross-domain audit, found {list(domains.keys())}")

    if args.colab_session and not args.on_colab:
        run_remote_colab_audit(args, domains, skipped_domains, backbones, safe_out)
        return

    if args.on_colab:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        from u_physreuse.perception.midlayer_extractor import select_compute_device
        device = torch.device("cpu") if args.local_smoke else select_compute_device(prefer_gpu=True)

    results_by_bb: Dict[str, Any] = {}
    for bname in backbones:
        results_by_bb[bname] = audit_backbone_across_domains(
            backbone_name=bname,
            domains=domains,
            device_str=str(device),
            is_colab=bool(args.on_colab),
            seed=int(args.seed),
        )

    pass_gate_summary = {
        b: {
            "status": r["status"],
            "has_all_3_domains": r["pass_gates"]["has_all_3_domains"],
            "paired_sim_mid_beats_final": r["pass_gates"]["paired_sim_mid_beats_final"],
            "paired_sim_mid_beats_random": r["pass_gates"]["paired_sim_mid_beats_random"],
            "sim_to_real_mrr_retention_ge_85pct": r["pass_gates"]["sim_to_real_mrr_retention_ge_85pct"],
            "zero_shot_pq16_mrr_retention_ge_85pct_all_pairs": r["pass_gates"]["zero_shot_pq16_mrr_retention_ge_85pct_all_pairs"],
            "retention_by_pair": r["pass_gates"]["retention_by_pair"],
            "depth_decay_summary": r["pass_gates"]["depth_decay_summary"],
        }
        for b, r in results_by_bb.items()
    }
    overall_status = aggregate_overall_status(results_by_bb)

    payload = {
        "node_id": "node_029_three_domain_cka_shesha_audit",
        "status": overall_status,
        "mode": (
            f"local_smoke_{len(domains)}domain" if args.local_smoke
            else ("colab_full_3domain" if (args.on_colab and len(domains) >= 3)
                  else ("full_3domain" if len(domains) >= 3 else f"partial_{len(domains)}domain"))
        ),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": str(device),
        "cpu_niceness": eff_nice,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "available_domains": {
            k: {
                "n_uav": len(v.rgb_uav_patches),
                "n_ugv_paired": len(v.rgb_ugv_patches),
                "has_paired_views": v.has_paired_views,
                "n_train_paired": len(v.train_paired_indices or []),
                "n_eval_paired": len(v.eval_paired_indices or []),
                "n_in_dom_train": len(v.in_domain_train_indices or []),
                "n_in_dom_eval": len(v.in_domain_eval_indices or []),
                "subdataset_counts": v.subdataset_counts or {},
                "description": v.description,
                "source_paths": v.source_paths,
            }
            for k, v in domains.items()
        },
        "skipped_domains": skipped_domains,
        "pass_gate_summary": pass_gate_summary,
        "backbones": results_by_bb,
    }

    safe_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = safe_out.with_suffix(safe_out.suffix + f".tmp.{os.getpid()}")
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, safe_out)

    compact = {
        "out_json": str(safe_out),
        "status": overall_status,
        "mode": payload["mode"],
        "device": payload["device"],
        "cpu_niceness": eff_nice,
        "elapsed_sec": payload["elapsed_sec"],
        "available_domains": list(domains.keys()),
        "subdataset_counts": {k: v.subdataset_counts or {} for k, v in domains.items()},
        "skipped_domains": skipped_domains,
        "pass_gate_summary": pass_gate_summary,
        "depth_comparison_summary": {
            b: r["depth_comparison_summary"] for b, r in results_by_bb.items()
        },
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
