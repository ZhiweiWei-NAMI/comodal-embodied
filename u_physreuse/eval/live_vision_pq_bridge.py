"""Live Frozen Mid-Layer Vision + Bit-Exact PQ-8/PQ-16 Wire Bridge (Stage 2 Branch B, node_023).

Couples REAL frozen mid-layer visual perception (`FrozenMidLayerExtractor`: `convnext_s_lwir` /
`clip_vit_b32`) + REAL `NonlinearModalityAdapter` + REAL byte-serialized `20 B/region` PQ-8
(`1.00 KB / 50 reg`) & `30 B/region` PQ-16 (`1.50 KB / 50 reg`) wire framing to a delayed/lossy
aerial-ground channel (`CommunicationChannelBuffer` or `GilbertElliottChannelBuffer`) for closed-loop
200 Hz MuJoCo + Chrono SCM execution:

1. **Full 88 m 4-Trap Multi-Tile Aerial Coverage (Fail-Closed Out-of-FOV)**:
   Loads calibrated multi-position real Isaac 4.5 RTX 16-bit centi-Kelvin LWIR & RGB tiles spanning
   the entire corridor `x in [-2, 90] m, y in [-8, +8] m` (Traps 1–4, `>= 30 px` interior margin),
   selects the tile with largest interior margin per anchor, raises `ValueError` on out-of-FOV
   anchors (never silently clamping border pixels), normalizes LWIR radiometrically relative to each
   tile's `ambient_temp_c`, and applies Griffin altitude-scaled blur & NETD noise.
2. **Strict 5-Arm Sender-Side Intervention Boundary & Zero Eval-Trap Leakage**:
   - `arm1_oracle_modality`: lossless float32 `E_m(f_mid)` (`394 B/region`: `384 B` + `10 B` meta).
   - `arm2_true_aligned`: bit-exact `PQ-8` (`20 B/region`) or `PQ-16` (`30 B/region`) from real crops.
   - `arm3_mismatched_counterfactual`: bit-exact `PQ-8`/`PQ-16` from real crops at caller-provided
     opposite-physics coordinates, paired with queried anchor metadata.
   - `arm4_intact_no_private`: wire-quantized `train_mean_z` (strictly from training data / synthetic
     training patches, NEVER eval corridor tiles).
   - `arm5_zeroed_local_only`: `0 B` wire packet (`payload_bytes = b""`, receiver sets `is_zeroed=True`).
   The receiver (`decode_wire_packet`) is 100% arm-blind and reads ONLY `WireFramePacket.payload_bytes`
   + the shared frozen decoder codebook.
3. **Common `5 Hz` Markov Tx Clock Decoupled from `10-15 Hz` Vision Refresh (`>= 20 Hz` Control Loop)**:
   - Both `step_dual_rate_deterministic` and `AsyncVisionPQWorker` update encoded vision packets at
     `vision_hz` (`10-15 Hz`) while triggering `channel.send(...)` strictly on a common deterministic
     simulated `tx_hz = 5.0` (`200 ms`) clock across ALL 5 arms so the Markov RNG advances identically
     regardless of backbone latency.
   - `AsyncVisionPQWorker.stop()` fails closed (raises `RuntimeError` keeping `_thread` attached if
     `join(timeout_s)` times out) and never touches `channel` after `_stop_event` is set.
4. **Zero GT Physics Leakage**: Verified by built-in AST check (`verify_no_gt_physics_reads`).
"""

from __future__ import annotations

import os

_SCRATCH_ROOT = "/mnt/nas/zhiweiw/scratch"
if os.path.isdir(_SCRATCH_ROOT):
    os.environ.setdefault("HF_HOME", f"{_SCRATCH_ROOT}/hf_cache")
    os.environ.setdefault("HF_HUB_CACHE", f"{_SCRATCH_ROOT}/hf_cache/hub")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", f"{_SCRATCH_ROOT}/hf_cache/hub")
    os.environ.setdefault("TORCH_HOME", f"{_SCRATCH_ROOT}/torch_cache")
    os.environ.setdefault("TIMM_CACHE_DIR", f"{_SCRATCH_ROOT}/timm_cache")
    os.environ.setdefault("OPENCLIP_CACHE_DIR", f"{_SCRATCH_ROOT}/openclip_cache")
    os.environ.setdefault("TMPDIR", f"{_SCRATCH_ROOT}/tmp")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import ast
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from u_physreuse.alignment.ffm_pq8_aligner import (
    NonlinearModalityAdapter,
    PQ8Codebook,
    pack_anchor_metadata,
    pack_pq8_indices,
    unpack_anchor_metadata,
    unpack_pq8_indices,
)
from u_physreuse.eval import FIVE_ARM_CAUSAL_PROTOCOL
from u_physreuse.eval.gilbert_elliott_channel import (
    GilbertElliottChannelBuffer,
    GilbertElliottConfig,
    ReceiveResult,
    compute_aoi_effective_sigma,
    compute_aoi_velocity_scale,
)
from u_physreuse.eval.griffin_perturbations import CommunicationChannelBuffer
from u_physreuse.perception.midlayer_extractor import (
    FrozenMidLayerExtractor,
    select_compute_device,
)
from u_physreuse.sim.universal_scene import (
    CameraSpec,
    PROJECT_ROOT,
    UniversalSceneSpec,
    build_default_cross_umwelt_scene,
)

NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
DEFAULT_ISAAC45_TIER2_DIR = NAS_ROOT / "data" / "u_physreuse_caches" / "isaac45_tier2_renders"
DEFAULT_UAV_LWIR_PATH = (
    PROJECT_ROOT / "assets" / "u_physreuse" / "renders" / "blender_real3d" / "uav_nadir_lwir_raw16.png"
)
DEFAULT_UAV_RGB_PATH = (
    PROJECT_ROOT / "assets" / "u_physreuse" / "renders" / "blender_real3d" / "uav_nadir_rgb.png"
)

ChannelLike = Union[GilbertElliottChannelBuffer, CommunicationChannelBuffer]

# Forbidden ground-truth physics attribute names checked by AST anti-cheating verifier
_FORBIDDEN_GT_ATTRS: Tuple[str, ...] = (
    "surface_mu",
    "bending_stiffness_n_per_m",
    "moisture_fraction",
    "is_hazardous_for_heavy_wheeled",
    "is_hazardous_for_light_rover",
    "drift_triggered",
)


def _enforce_nice_ge_10() -> int:
    cur = os.nice(0)
    if cur < 10:
        cur = os.nice(10 - cur)
    if cur < 10:
        raise RuntimeError(f"Failed to enforce os.nice >= 10 (got {cur})")
    return int(cur)


def _require_nas_path(path: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(NAS_ROOT)
    except ValueError as exc:
        raise ValueError(f"Refusing non-NAS write path (zero / writes policy): {resolved}") from exc
    return resolved


# ---------------------------------------------------------------------------
# Bit-Exact PQ-8 (20 B/region) & PQ-16 (30 B/region) + Oracle F32 Wire Framing
# ---------------------------------------------------------------------------

def pack_pq_indices(indices: np.ndarray, num_subspaces: int) -> bytes:
    """Bit-pack ``(N, S)`` 10-bit PQ indices into exact ``ceil(10*S/8)`` bytes/region."""
    ns = int(num_subspaces)
    if ns == 8:
        return pack_pq8_indices(indices)
    idx = np.asarray(indices, dtype=np.uint32)
    if idx.ndim != 2 or idx.shape[1] != ns:
        raise ValueError(f"Expected PQ-{ns} indices shape (N, {ns}), got {idx.shape}")
    if np.any((idx < 0) | (idx >= 1024)):
        raise ValueError("PQ indices must lie in [0, 1023]")
    bpr = (10 * ns + 7) // 8
    out = bytearray(idx.shape[0] * bpr)
    for row_i in range(idx.shape[0]):
        val = 0
        for s in range(ns):
            val |= int(idx[row_i, s]) << (10 * s)
        out[row_i * bpr : (row_i + 1) * bpr] = val.to_bytes(bpr, byteorder="little", signed=False)
    return bytes(out)


def unpack_pq_indices(code_bytes: bytes, num_regions: int, num_subspaces: int) -> np.ndarray:
    """Unpack bit-packed ``ceil(10*S/8)`` bytes/region PQ payload into ``(N, S)`` int64 indices."""
    ns = int(num_subspaces)
    if ns == 8:
        return unpack_pq8_indices(code_bytes, num_regions)
    bpr = (10 * ns + 7) // 8
    expected = int(num_regions) * bpr
    if len(code_bytes) != expected:
        raise ValueError(f"Expected {expected} PQ-{ns} code bytes for {num_regions} regions, got {len(code_bytes)}")
    out = np.zeros((num_regions, ns), dtype=np.int64)
    mv = memoryview(code_bytes)
    for row_i in range(num_regions):
        val = int.from_bytes(mv[row_i * bpr : (row_i + 1) * bpr], byteorder="little", signed=False)
        for s in range(ns):
            out[row_i, s] = (val >> (10 * s)) & 0x3FF
    return out


@dataclass(frozen=True)
class WireFramePacket:
    """Arm-blind serialized aerial-to-ground wire packet (zero raw tensors or GT metadata)."""

    codec_mode: str  # "pq8" | "pq16" | "oracle_f32" | "zero"
    num_regions: int
    payload_bytes: bytes
    sent_timestamp_s: float
    uav_altitude_m: float
    wire_bytes: int

    def __post_init__(self) -> None:
        if self.codec_mode not in ("pq8", "pq16", "oracle_f32", "zero"):
            raise ValueError(f"Unknown codec_mode {self.codec_mode!r}")
        if len(self.payload_bytes) != int(self.wire_bytes):
            raise ValueError(
                f"Wire byte mismatch: len(payload_bytes)={len(self.payload_bytes)} != wire_bytes={self.wire_bytes}"
            )
        if self.codec_mode == "zero" and self.wire_bytes != 0:
            raise ValueError(f"Zero codec must carry exactly 0 bytes, got {self.wire_bytes}")


@dataclass(frozen=True)
class DecodedAerialObservation:
    """Receiver-side output decoded strictly from ``WireFramePacket.payload_bytes``."""

    z_phys: np.ndarray  # (N, D) float32
    anchor_xyz: np.ndarray  # (N, 3) float32
    anchor_radius: np.ndarray  # (N,) float32
    flags: np.ndarray  # (N,) uint16
    is_zeroed: bool
    codec_mode: str
    wire_bytes: int
    sent_timestamp_s: Optional[float]


@dataclass(frozen=True)
class ReceiverTickOutput:
    """Per-control-tick receiver output combining decoded wire observation and AoI fallback."""

    decoded: DecodedAerialObservation
    aoi_s: Optional[float]
    is_fresh: bool
    in_initial_outage: bool
    sigma_eff: float
    velocity_scale: float
    control_step_ms: float


class PQWireCodec:
    """Bit-exact ``PQ-8 (20 B/reg)``, ``PQ-16 (30 B/reg)``, ``oracle_f32 (394 B/reg)``, and ``zero (0 B)`` codec."""

    def __init__(self, latent_dim: int = 96, codec_mode: str = "pq8") -> None:
        if codec_mode not in ("pq8", "pq16"):
            raise ValueError(f"Default quantized codec_mode must be 'pq8' or 'pq16', got {codec_mode!r}")
        self.latent_dim = int(latent_dim)
        self.codec_mode = codec_mode
        self.num_subspaces = 8 if codec_mode == "pq8" else 16
        self.code_bytes_per_region = (10 * self.num_subspaces + 7) // 8  # 10 B (PQ-8) or 20 B (PQ-16)
        self.meta_bytes_per_region = 10
        self.bytes_per_region = self.code_bytes_per_region + self.meta_bytes_per_region  # 20 B or 30 B

    def encode_pq_frame(
        self,
        indices: np.ndarray,
        anchor_xyz: np.ndarray,
        anchor_radius: np.ndarray,
        sent_timestamp_s: float,
        uav_altitude_m: float,
        flags: Optional[np.ndarray] = None,
    ) -> WireFramePacket:
        n = int(indices.shape[0])
        code_b = pack_pq_indices(indices, self.num_subspaces)
        meta_b = pack_anchor_metadata(anchor_xyz, anchor_radius, flags)
        c_bpr = self.code_bytes_per_region
        stride = self.bytes_per_region
        buf = bytearray(n * stride)
        for i in range(n):
            buf[i * stride : i * stride + c_bpr] = code_b[i * c_bpr : (i + 1) * c_bpr]
            buf[i * stride + c_bpr : (i + 1) * stride] = meta_b[i * 10 : (i + 1) * 10]
        raw = bytes(buf)
        assert len(raw) == n * stride
        return WireFramePacket(
            codec_mode=self.codec_mode,
            num_regions=n,
            payload_bytes=raw,
            sent_timestamp_s=float(sent_timestamp_s),
            uav_altitude_m=float(uav_altitude_m),
            wire_bytes=len(raw),
        )

    def encode_oracle_f32_frame(
        self,
        z_cont: np.ndarray,
        anchor_xyz: np.ndarray,
        anchor_radius: np.ndarray,
        sent_timestamp_s: float,
        uav_altitude_m: float,
        flags: Optional[np.ndarray] = None,
    ) -> WireFramePacket:
        z_f32 = np.ascontiguousarray(z_cont, dtype=np.float32)
        if z_f32.ndim != 2 or z_f32.shape[1] != self.latent_dim:
            raise ValueError(f"Expected z_cont shape (N, {self.latent_dim}), got {z_f32.shape}")
        n = int(z_f32.shape[0])
        meta_b = pack_anchor_metadata(anchor_xyz, anchor_radius, flags)
        vec_bpr = self.latent_dim * 4
        stride = vec_bpr + 10
        buf = bytearray(n * stride)
        for i in range(n):
            buf[i * stride : i * stride + vec_bpr] = z_f32[i].tobytes()
            buf[i * stride + vec_bpr : (i + 1) * stride] = meta_b[i * 10 : (i + 1) * 10]
        raw = bytes(buf)
        assert len(raw) == n * stride
        return WireFramePacket(
            codec_mode="oracle_f32",
            num_regions=n,
            payload_bytes=raw,
            sent_timestamp_s=float(sent_timestamp_s),
            uav_altitude_m=float(uav_altitude_m),
            wire_bytes=len(raw),
        )

    def encode_zero_frame(
        self,
        num_regions: int,
        sent_timestamp_s: float,
        uav_altitude_m: float,
    ) -> WireFramePacket:
        return WireFramePacket(
            codec_mode="zero",
            num_regions=int(num_regions),
            payload_bytes=b"",
            sent_timestamp_s=float(sent_timestamp_s),
            uav_altitude_m=float(uav_altitude_m),
            wire_bytes=0,
        )

    def decode_frame(
        self,
        packet: WireFramePacket,
        codebook: PQ8Codebook,
        num_regions: Optional[int] = None,
    ) -> DecodedAerialObservation:
        """Decode ``WireFramePacket`` strictly from ``packet.payload_bytes``."""
        plen = len(packet.payload_bytes)
        ns = codebook.num_subspaces
        pq_bpr = (10 * ns + 7) // 8
        pq_stride = pq_bpr + 10
        f32_stride = self.latent_dim * 4 + 10
        n = int(num_regions) if num_regions is not None else 2
        if plen == 0:
            return DecodedAerialObservation(
                z_phys=np.zeros((n, self.latent_dim), dtype=np.float32),
                anchor_xyz=np.zeros((n, 3), dtype=np.float32),
                anchor_radius=np.zeros((n,), dtype=np.float32),
                flags=np.zeros((n,), dtype=np.uint16),
                is_zeroed=True,
                codec_mode="zero",
                wire_bytes=0,
                sent_timestamp_s=None,
            )

        if num_regions is not None:
            oracle_f32 = plen == n * f32_stride
            if not oracle_f32 and plen != n * pq_stride:
                raise ValueError(f"Unexpected payload length {plen} for {n} regions")
        elif packet.codec_mode == "oracle_f32":
            if plen % f32_stride != 0:
                raise ValueError(f"Unexpected oracle_f32 payload length {plen}")
            n = plen // f32_stride
            oracle_f32 = True
        elif packet.codec_mode in ("pq8", "pq16"):
            if plen % pq_stride != 0:
                raise ValueError(f"Unexpected {packet.codec_mode} payload length {plen}")
            n = plen // pq_stride
            oracle_f32 = False
        else:
            raise ValueError(f"Unexpected payload length {plen} for codec_mode={packet.codec_mode!r}")

        mv = memoryview(packet.payload_bytes)
        if oracle_f32:
            vec_bpr = f32_stride - 10
            stride = f32_stride
            z_out = np.zeros((n, self.latent_dim), dtype=np.float32)
            meta_buf = bytearray(n * 10)
            for i in range(n):
                z_out[i] = np.frombuffer(mv[i * stride : i * stride + vec_bpr], dtype=np.float32)
                meta_buf[i * 10 : (i + 1) * 10] = mv[i * stride + vec_bpr : (i + 1) * stride]
            xyz, rad, flg = unpack_anchor_metadata(bytes(meta_buf), n)
            return DecodedAerialObservation(
                z_phys=z_out,
                anchor_xyz=xyz,
                anchor_radius=rad,
                flags=flg,
                is_zeroed=False,
                codec_mode="oracle_f32",
                wire_bytes=plen,
                sent_timestamp_s=None,
            )

        c_bpr = pq_bpr
        stride = pq_stride
        code_buf = bytearray(n * c_bpr)
        meta_buf = bytearray(n * 10)
        for i in range(n):
            code_buf[i * c_bpr : (i + 1) * c_bpr] = mv[i * stride : i * stride + c_bpr]
            meta_buf[i * 10 : (i + 1) * 10] = mv[i * stride + c_bpr : (i + 1) * stride]
        idx_np = unpack_pq_indices(bytes(code_buf), n, ns)
        xyz, rad, flg = unpack_anchor_metadata(bytes(meta_buf), n)
        dev = codebook.codebook.device
        with torch.no_grad():
            z_q = codebook.decode_indices(torch.from_numpy(idx_np).to(dev)).detach().cpu().numpy().astype(np.float32)
        return DecodedAerialObservation(
            z_phys=z_q,
            anchor_xyz=xyz,
            anchor_radius=rad,
            flags=flg,
            is_zeroed=False,
            codec_mode=f"pq{ns}",
            wire_bytes=plen,
            sent_timestamp_s=None,
        )


# ---------------------------------------------------------------------------
# Multi-Tile Full-Corridor Real Aerial Observer (Fail-Closed Out-of-FOV)
# ---------------------------------------------------------------------------

@dataclass
class CalibratedAerialTile:
    """Single calibrated real aerial render tile (16-bit LWIR + RGB) with exact world->pixel map."""

    tile_id: str
    lwir_raw16: np.ndarray  # (H, W) uint16 centi-Kelvin
    rgb_u8: np.ndarray  # (H_r, W_r, 3) uint8
    ambient_temp_c: float
    cam_lwir: Optional[CameraSpec] = None
    cam_rgb: Optional[CameraSpec] = None
    homography_xy_to_uv: Optional[np.ndarray] = None  # (3, 3) float64 ground-plane H for matched LWIR/RGB

    def project_world_to_pixel(self, world_xyz: np.ndarray, modality: str) -> Optional[Tuple[float, float, float]]:
        """Project world ``(x, y, z)`` into ``(row, col, px_per_m)``; returns None if behind camera."""
        img = self.lwir_raw16 if modality == "lwir" else self.rgb_u8
        h, w = img.shape[:2]

        if self.homography_xy_to_uv is not None:
            H = self.homography_xy_to_uv
            pt_xy = np.array([float(world_xyz[0]), float(world_xyz[1]), 1.0], dtype=np.float64)
            p = H @ pt_xy
            if p[2] <= 1e-6:
                return None
            col = float(p[0] / p[2])
            row = float(p[1] / p[2])
            # Estimate local ground-plane pixel scale via 1.0 m finite difference
            px_dx = H @ np.array([pt_xy[0] + 1.0, pt_xy[1], 1.0], dtype=np.float64)
            px_dy = H @ np.array([pt_xy[0], pt_xy[1] + 1.0, 1.0], dtype=np.float64)
            if px_dx[2] <= 1e-6 or px_dy[2] <= 1e-6:
                return None
            sx = math.hypot(px_dx[0] / px_dx[2] - col, px_dx[1] / px_dx[2] - row)
            sy = math.hypot(px_dy[0] / px_dy[2] - col, px_dy[1] / px_dy[2] - row)
            px_per_m = max(1.0, 0.5 * (sx + sy))
            return row, col, px_per_m

        cam = self.cam_lwir if modality == "lwir" else self.cam_rgb
        if cam is None:
            raise ValueError(f"Tile {self.tile_id!r} missing both homography and CameraSpec for {modality!r}")
        pos = np.asarray(cam.pos_xyz, dtype=np.float64)
        look = np.asarray(cam.lookat_xyz, dtype=np.float64)
        up = np.asarray(cam.up_xyz, dtype=np.float64)
        fwd = (look - pos) / max(float(np.linalg.norm(look - pos)), 1e-8)
        right = np.cross(fwd, up)
        right = right / max(float(np.linalg.norm(right)), 1e-8)
        true_up = np.cross(right, fwd)
        f_px = (w / 2.0) / math.tan(math.radians(float(cam.hfov_deg)) / 2.0)

        rel = np.asarray(world_xyz, dtype=np.float64) - pos
        zc = float(np.dot(rel, fwd))
        if zc <= 0.5:
            return None
        xc = float(np.dot(rel, right))
        yc = float(np.dot(rel, true_up))
        col = w / 2.0 + f_px * (xc / zc)
        row = h / 2.0 - f_px * (yc / zc)
        return row, col, f_px / zc

    def interior_margin_px(self, row: float, col: float, modality: str) -> float:
        img = self.lwir_raw16 if modality == "lwir" else self.rgb_u8
        h, w = img.shape[:2]
        return float(min(col, (w - 1) - col, row, (h - 1) - row))


def _fit_ground_homography(anchors_xy: np.ndarray, uvs: np.ndarray) -> Tuple[np.ndarray, float]:
    """Solve DLT ground-plane homography ``(x, y, 1) -> (u, v)`` and return ``(H, max_px_err)``."""
    A = []
    for (x, y), (u, v) in zip(anchors_xy, uvs):
        A.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u])
        A.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    H = vt[-1].reshape(3, 3)
    if (H @ np.array([anchors_xy[0, 0], anchors_xy[0, 1], 1.0]))[2] < 0.0:
        H = -H
    errs = []
    for (x, y), (u, v) in zip(anchors_xy, uvs):
        p = H @ np.array([x, y, 1.0])
        errs.append(max(abs(p[0] / p[2] - u), abs(p[1] / p[2] - v)))
    return H, float(max(errs))


def load_isaac45_corridor_tiles(
    isaac_dir: Path = DEFAULT_ISAAC45_TIER2_DIR,
    split: str = "eval",
    site_id: str = "site_004",
    max_reproj_err_px: float = 3.0,
) -> List[CalibratedAerialTile]:
    """Load calibrated multi-position real Isaac 4.5 RTX near/mid tiles spanning all 4 traps (`x in [-2, 90] m`)."""
    jsonl_path = isaac_dir / "anchor_view_pairs.jsonl"
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Isaac 4.5 Tier-2 pair index not found: {jsonl_path}")

    by_uav: Dict[str, List[Dict[str, Any]]] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("split") != split:
                continue
            if site_id and rec.get("site_id") != site_id:
                continue
            rel = str(rec["uav_lwir_rel"])
            # Keep near-nadir (idx%3==0) and medium-oblique (idx%3==1) tiles (exclude 64-deg horizon views)
            idx = int(Path(rel).name.split("_")[1])
            if idx % 3 not in (0, 1):
                continue
            by_uav.setdefault(rel, []).append(rec)

    tiles: List[CalibratedAerialTile] = []
    for rel, recs in sorted(by_uav.items()):
        uniq = list({r["anchor_id"]: r for r in recs}.values())
        if len(uniq) < 6:
            continue
        xy = np.array([[r["anchor_xyz"][0], r["anchor_xyz"][1]] for r in uniq], dtype=np.float64)
        uv = np.array([[r["uav_uv"][0], r["uav_uv"][1]] for r in uniq], dtype=np.float64)
        H, max_err = _fit_ground_homography(xy, uv)
        if max_err > max_reproj_err_px:
            continue
        lwir_path = isaac_dir / rel
        rgb_path = isaac_dir / str(recs[0]["uav_rgb_rel"])
        if not (lwir_path.is_file() and rgb_path.is_file()):
            continue
        tiles.append(
            CalibratedAerialTile(
                tile_id=f"{recs[0]['run_id']}/{Path(rel).stem}",
                lwir_raw16=np.asarray(Image.open(lwir_path), dtype=np.uint16),
                rgb_u8=np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8),
                ambient_temp_c=float(recs[0]["ambient_temp_c"]),
                homography_xy_to_uv=H,
            )
        )
    if not tiles:
        raise RuntimeError(f"No calibrated multi-position Isaac 4.5 tiles loaded from {isaac_dir} ({split}/{site_id})")
    return tiles


class AerialNadirImageObserver:
    """Multi-tile full-corridor real UAV LWIR & RGB cropper with fail-closed out-of-FOV checks."""

    def __init__(
        self,
        scene: Optional[UniversalSceneSpec] = None,
        tiles: Optional[Sequence[CalibratedAerialTile]] = None,
        isaac_dir: Path = DEFAULT_ISAAC45_TIER2_DIR,
        split: str = "eval",
        site_id: str = "site_004",
        include_canonical_nadir: bool = False,
        patch_size: int = 96,
        crop_radius_m: float = 2.5,
        lwir_delta_range_c: Tuple[float, float] = (-5.0, 6.0),
        min_interior_margin_px: float = 8.0,
    ) -> None:
        self.scene = scene if scene is not None else build_default_cross_umwelt_scene()
        self.patch_size = int(patch_size)
        self.crop_radius_m = float(crop_radius_m)
        self.lwir_dlo_c = float(lwir_delta_range_c[0])
        self.lwir_dhi_c = float(lwir_delta_range_c[1])
        self.min_interior_margin_px = float(min_interior_margin_px)

        if tiles is not None:
            self.tiles: List[CalibratedAerialTile] = list(tiles)
        else:
            self.tiles = load_isaac45_corridor_tiles(isaac_dir=isaac_dir, split=split, site_id=site_id)
            if include_canonical_nadir and DEFAULT_UAV_LWIR_PATH.is_file() and DEFAULT_UAV_RGB_PATH.is_file():
                lwir_cam = next(c for c in self.scene.cameras if c.role == "uav_lwir")
                rgb_cam = next(c for c in self.scene.cameras if c.role == "uav_rgb")
                self.tiles.append(
                    CalibratedAerialTile(
                        tile_id="canonical_blender_nadir",
                        lwir_raw16=np.asarray(Image.open(DEFAULT_UAV_LWIR_PATH), dtype=np.uint16),
                        rgb_u8=np.asarray(Image.open(DEFAULT_UAV_RGB_PATH).convert("RGB"), dtype=np.uint8),
                        ambient_temp_c=float(self.scene.ambient_temp_c),
                        cam_lwir=lwir_cam,
                        cam_rgb=rgb_cam,
                    )
                )

        if not self.tiles:
            raise ValueError("AerialNadirImageObserver requires >= 1 calibrated aerial tile")

    def select_best_tile(
        self,
        world_xyz: np.ndarray,
        modality: str,
        live_tile: Optional[CalibratedAerialTile] = None,
    ) -> Tuple[CalibratedAerialTile, float, float, float, float]:
        """Select the tile with largest interior margin for ``world_xyz``; fail closed if out-of-FOV."""
        candidates = [live_tile] if live_tile is not None else self.tiles
        best: Optional[Tuple[CalibratedAerialTile, float, float, float, float]] = None
        for tile in candidates:
            proj = tile.project_world_to_pixel(world_xyz, modality=modality)
            if proj is None:
                continue
            row, col, px_per_m = proj
            margin = tile.interior_margin_px(row, col, modality=modality)
            if best is None or margin > best[4]:
                best = (tile, row, col, px_per_m, margin)

        if best is None or best[4] < self.min_interior_margin_px:
            best_m = None if best is None else round(best[4], 2)
            raise ValueError(
                f"Anchor {tuple(float(v) for v in world_xyz)} is out-of-FOV across {len(candidates)} "
                f"{modality} tiles (best interior margin={best_m} px < required {self.min_interior_margin_px} px)"
            )
        return best

    @staticmethod
    def _extract_interior_square(img: np.ndarray, row_c: float, col_c: float, half_px: int) -> np.ndarray:
        """Extract square crop strictly centered on in-FOV ``(row_c, col_c)`` without clamping out-of-FOV."""
        h, w = img.shape[:2]
        rc = int(round(row_c))
        cc = int(round(col_c))
        if not (0 <= rc < h and 0 <= cc < w):
            raise ValueError(f"Crop center (row={rc}, col={cc}) outside image bounds ({h}, {w})")
        pad = max(1, int(half_px))
        if img.ndim == 2:
            padded = np.pad(img, ((pad, pad), (pad, pad)), mode="reflect")
            return padded[rc : rc + 2 * pad, cc : cc + 2 * pad].copy()
        padded = np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        return padded[rc : rc + 2 * pad, cc : cc + 2 * pad, :].copy()

    def crop_lwir_patches_u8(
        self,
        anchors_xyz: np.ndarray,
        uav_altitude_m: float = 35.0,
        rng: Optional[np.random.Generator] = None,
        live_tile: Optional[CalibratedAerialTile] = None,
    ) -> np.ndarray:
        """Crop Griffin-perturbed ambient-relative 16-bit LWIR patches -> ``(N, H, W, 3) uint8``."""
        pts = np.asarray(anchors_xyz, dtype=np.float32).reshape(-1, 3)
        alt_scale = max(0.35, float(uav_altitude_m) / 35.0)
        netd_c = 0.08 * alt_scale
        blur_sigma = max(0.0, 0.85 * (alt_scale - 0.5))

        out = np.empty((pts.shape[0], self.patch_size, self.patch_size, 3), dtype=np.uint8)
        for i in range(pts.shape[0]):
            tile, row, col, px_per_m, _margin = self.select_best_tile(pts[i], modality="lwir", live_tile=live_tile)
            half_px = max(10, min(32, int(round(self.crop_radius_m * px_per_m))))
            crop_ck = self._extract_interior_square(tile.lwir_raw16, row, col, half_px).astype(np.float32)
            # Ambient-relative physical temperature delta (deg C) preserves thermal contrast across tiles
            delta_c = (crop_ck / 100.0 - 273.15) - float(tile.ambient_temp_c)
            if rng is not None and netd_c > 0.0:
                delta_c = delta_c + rng.normal(0.0, netd_c, size=delta_c.shape).astype(np.float32)
            norm = np.clip((delta_c - self.lwir_dlo_c) / max(self.lwir_dhi_c - self.lwir_dlo_c, 1e-3), 0.0, 1.0)
            gray_u8 = np.rint(norm * 255.0).astype(np.uint8)
            pil = Image.fromarray(gray_u8, mode="L")
            if blur_sigma > 0.15:
                pil = pil.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
            if pil.size != (self.patch_size, self.patch_size):
                pil = pil.resize((self.patch_size, self.patch_size), Image.Resampling.BILINEAR)
            g = np.asarray(pil, dtype=np.uint8)
            out[i] = np.stack([g, g, g], axis=-1)
        return out

    def crop_rgb_patches_u8(
        self,
        anchors_xyz: np.ndarray,
        uav_altitude_m: float = 35.0,
        rng: Optional[np.random.Generator] = None,
        live_tile: Optional[CalibratedAerialTile] = None,
    ) -> np.ndarray:
        """Crop Griffin-perturbed UAV RGB patches -> ``(N, H, W, 3) uint8``."""
        pts = np.asarray(anchors_xyz, dtype=np.float32).reshape(-1, 3)
        alt_scale = max(0.35, float(uav_altitude_m) / 35.0)
        blur_sigma = max(0.0, 0.85 * (alt_scale - 0.5))

        out = np.empty((pts.shape[0], self.patch_size, self.patch_size, 3), dtype=np.uint8)
        for i in range(pts.shape[0]):
            tile, row, col, px_per_m, _margin = self.select_best_tile(pts[i], modality="rgb", live_tile=live_tile)
            half_px = max(10, min(32, int(round(self.crop_radius_m * px_per_m))))
            crop = self._extract_interior_square(tile.rgb_u8, row, col, half_px).astype(np.float32)
            if rng is not None:
                crop = np.clip(crop + rng.normal(0.0, 1.5 * alt_scale, size=crop.shape), 0.0, 255.0)
            pil = Image.fromarray(crop.astype(np.uint8), mode="RGB")
            if blur_sigma > 0.15:
                pil = pil.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
            if pil.size != (self.patch_size, self.patch_size):
                pil = pil.resize((self.patch_size, self.patch_size), Image.Resampling.BILINEAR)
            out[i] = np.asarray(pil, dtype=np.uint8)
        return out


# ---------------------------------------------------------------------------
# Live Frozen Mid-Layer Vision + FFM Adapter + PQ-8/PQ-16 Bridge
# ---------------------------------------------------------------------------

def _pool_spatial_mean_std(spatial_bchw: torch.Tensor) -> torch.Tensor:
    """Pool ``(B, C, H, W)`` frozen mid-layer feature grid via L2-normalized ``mean || std``."""
    flat = spatial_bchw.reshape(spatial_bchw.shape[0], spatial_bchw.shape[1], -1)
    pooled = torch.cat([flat.mean(dim=-1), flat.std(dim=-1, unbiased=False)], dim=-1)
    return F.normalize(pooled, p=2, dim=-1, eps=1e-8)


def _generate_synthetic_training_patches(num_patches: int, patch_size: int, seed: int) -> np.ndarray:
    """Generate leak-free synthetic training texture/thermal patches (ZERO eval corridor reads)."""
    rng = np.random.default_rng(int(seed) + 9001)
    out = np.empty((num_patches, patch_size, patch_size, 3), dtype=np.uint8)
    grid = np.linspace(-1.0, 1.0, patch_size, dtype=np.float32)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    for i in range(num_patches):
        base = float(rng.uniform(35.0, 220.0))
        gx = float(rng.uniform(-35.0, 35.0))
        gy = float(rng.uniform(-35.0, 35.0))
        freq = float(rng.uniform(1.5, 6.0))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        amp = float(rng.uniform(5.0, 25.0))
        pat = base + gx * xx + gy * yy + amp * np.sin(freq * (xx + yy) + phase)
        pat = pat + rng.normal(0.0, 6.0, size=pat.shape).astype(np.float32)
        u8 = np.clip(np.rint(pat), 0.0, 255.0).astype(np.uint8)
        out[i] = np.stack([u8, u8, u8], axis=-1)
    return out


class LiveVisionPQBridge:
    """End-to-end frozen mid-layer extractor -> ``NonlinearModalityAdapter`` -> PQ-8/PQ-16 wire bridge."""

    def __init__(
        self,
        backbone_name: str = "clip_vit_b32",
        codec_mode: str = "pq8",
        latent_dim: int = 96,
        hidden_dim: int = 192,
        observer: Optional[AerialNadirImageObserver] = None,
        modality: str = "lwir",
        untrained_random: bool = False,
        allow_remote_download: bool = False,
        device: Optional[Union[str, torch.device]] = "cpu",
        adapter_checkpoint: Optional[Path] = None,
        seed: int = 0,
    ) -> None:
        if modality not in ("lwir", "rgb"):
            raise ValueError(f"modality must be 'lwir' or 'rgb', got {modality!r}")
        self.backbone_name = backbone_name
        self.modality = modality
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.codec = PQWireCodec(latent_dim=self.latent_dim, codec_mode=codec_mode)
        self.observer = observer if observer is not None else AerialNadirImageObserver()

        actual_bb = "convnext_small" if backbone_name == "convnext_s_lwir" else backbone_name
        self.device = select_compute_device(
            prefer_gpu=(device != "cpu"),
            min_free_vram_gb=4.0,
            max_vram_gb=12.0,
            requested_device=device,
        )
        self.extractor = FrozenMidLayerExtractor(
            backbone_name=actual_bb,
            depth_band="mid",
            untrained_random=untrained_random,
            random_seed=seed,
            allow_remote_download=allow_remote_download,
            max_vram_gb=12.0,
            device=self.device,
        )

        # Probe exact pooled mid-layer dimension (2 * C_mid) via one dummy forward pass
        with torch.no_grad():
            dummy = np.zeros((1, self.observer.patch_size, self.observer.patch_size, 3), dtype=np.uint8)
            mid_map = self.extractor.extract_multidepth(dummy)["mid"]
            self.mid_feat_dim = int(_pool_spatial_mean_std(mid_map).shape[1])

        torch.manual_seed(int(seed))
        self.adapter = NonlinearModalityAdapter(
            in_dim=self.mid_feat_dim,
            latent_dim=self.latent_dim,
            hidden_dim=self.hidden_dim,
            dropout=0.0,
        ).to(self.device)
        self.codebook = PQ8Codebook(
            latent_dim=self.latent_dim,
            num_subspaces=self.codec.num_subspaces,
            num_codewords=1024,
        ).to(self.device)

        if adapter_checkpoint is not None:
            ckpt_path = Path(adapter_checkpoint)
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Adapter checkpoint not found: {ckpt_path}")
            ckpt = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)
            required_keys = ("adapter_state_dict", "codebook_state_dict", "train_mean_z")
            missing = [k for k in required_keys if k not in ckpt]
            if missing:
                raise KeyError(f"Incomplete adapter checkpoint {ckpt_path}: missing required keys {missing}")
            self.adapter.load_state_dict(ckpt["adapter_state_dict"], strict=True)
            self.codebook.load_state_dict(ckpt["codebook_state_dict"], strict=True)
            raw_mz = ckpt["train_mean_z"]
            mean_z = (
                raw_mz.detach().cpu().numpy() if isinstance(raw_mz, torch.Tensor) else np.asarray(raw_mz)
            ).astype(np.float32).reshape(-1)
            if mean_z.shape != (self.latent_dim,) or not np.all(np.isfinite(mean_z)):
                raise ValueError(f"Invalid train_mean_z in checkpoint {ckpt_path}: shape={mean_z.shape}")
            self.train_mean_z: np.ndarray = mean_z.copy()
            self.calibration_source: str = f"checkpoint:{ckpt_path.name}"
            self.fit_manifest: Optional[Dict[str, Any]] = (
                dict(ckpt["fit_manifest"]) if isinstance(ckpt.get("fit_manifest"), dict) else None
            )
        else:
            # Strict zero-eval-leakage fallback: seed codebook & Arm 4 train_mean_z ONLY from synthetic training patches
            self._seed_from_synthetic_training_patches(seed=seed)
            self.calibration_source = "synthetic_heldout_train_patches"
            self.fit_manifest = None

        self._freeze_adapter_and_codebook()
        # Per-channel state for deterministic dual-rate vision/Tx clocks and stale-cache protection
        self._last_vision_t_by_channel: Dict[int, float] = {}
        self._last_tx_t_by_channel: Dict[int, float] = {}
        self._latest_encoded_by_channel: Dict[int, WireFramePacket] = {}
        self._last_seen_sent_ts_by_channel: Dict[int, int] = {}
        self._last_decoded_by_channel: Dict[int, DecodedAerialObservation] = {}

    def _freeze_adapter_and_codebook(self) -> None:
        self.adapter.eval()
        self.codebook.eval()
        for p in self.adapter.parameters():
            p.requires_grad_(False)
        for p in self.codebook.parameters():
            p.requires_grad_(False)

    def reset_channel_state(self, channel: Optional[ChannelLike] = None) -> None:
        """Clear per-channel cached decode, vision-clock, and Tx-clock state between episodes."""
        if channel is None:
            self._last_vision_t_by_channel.clear()
            self._last_tx_t_by_channel.clear()
            self._latest_encoded_by_channel.clear()
            self._last_seen_sent_ts_by_channel.clear()
            self._last_decoded_by_channel.clear()
        else:
            ch_key = id(channel)
            self._last_vision_t_by_channel.pop(ch_key, None)
            self._last_tx_t_by_channel.pop(ch_key, None)
            self._latest_encoded_by_channel.pop(ch_key, None)
            self._last_seen_sent_ts_by_channel.pop(ch_key, None)
            self._last_decoded_by_channel.pop(ch_key, None)

    @torch.no_grad()
    def _extract_mid_features(self, patches_u8: np.ndarray, batch_size: int = 32) -> torch.Tensor:
        outs: List[torch.Tensor] = []
        n = int(patches_u8.shape[0])
        for i0 in range(0, n, batch_size):
            res = self.extractor.extract_multidepth(patches_u8[i0 : i0 + batch_size])
            outs.append(_pool_spatial_mean_std(res["mid"]).to(self.device))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def _extract_z_cont(self, patches_u8: np.ndarray) -> torch.Tensor:
        f_mid = self._extract_mid_features(patches_u8)
        return self.adapter(f_mid)

    @torch.no_grad()
    def _seed_from_synthetic_training_patches(self, num_patches: int = 32, seed: int = 0) -> None:
        synth = _generate_synthetic_training_patches(num_patches, self.observer.patch_size, seed=seed)
        z_tr = self._extract_z_cont(synth)
        self.codebook.init_from_latents(z_tr, seed=seed)
        self.train_mean_z = z_tr.mean(dim=0).detach().cpu().numpy().astype(np.float32)

    def fit_adapter_and_codebook(
        self,
        train_patches_u8: np.ndarray,
        target_z_phys_train: np.ndarray,
        epochs: int = 25,
        lr: float = 2e-3,
        seed: int = 0,
    ) -> Dict[str, float]:
        """Align frozen mid-layer features into production ``z_phys`` space strictly on training data."""
        if int(epochs) < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        patches = np.asarray(train_patches_u8, dtype=np.uint8)
        targets = np.asarray(target_z_phys_train, dtype=np.float32)
        if patches.ndim != 4 or patches.shape[0] != targets.shape[0]:
            raise ValueError(f"Mismatched train_patches {patches.shape} vs target_z_phys {targets.shape}")
        if targets.ndim != 2 or targets.shape[1] != self.latent_dim:
            raise ValueError(f"Expected target_z_phys shape (N, {self.latent_dim}), got {targets.shape}")

        torch.manual_seed(int(seed))
        with torch.no_grad():
            f_mid_tr = self._extract_mid_features(patches).detach()
        y_t = torch.from_numpy(targets).to(self.device)

        for p in self.adapter.parameters():
            p.requires_grad_(True)
        for p in self.codebook.parameters():
            p.requires_grad_(True)
        self.adapter.train()
        self.codebook.train()

        opt = torch.optim.AdamW(
            list(self.adapter.parameters()) + list(self.codebook.parameters()),
            lr=float(lr),
            weight_decay=1e-3,
        )
        warmup = max(1, int(epochs) // 3)
        seeded = False
        final_mse = 0.0
        final_vq = 0.0
        for ep in range(int(epochs)):
            if (not seeded) and ep >= warmup:
                with torch.no_grad():
                    self.codebook.init_from_latents(self.adapter(f_mid_tr), seed=seed)
                seeded = True
            opt.zero_grad()
            z_cont = self.adapter(f_mid_tr)
            mse_cont = F.mse_loss(z_cont, y_t)
            if seeded:
                z_q, _idx, vq_loss = self.codebook(z_cont)
                loss = mse_cont + F.mse_loss(z_q, y_t) + 0.25 * vq_loss
                final_vq = float(vq_loss.item())
            else:
                loss = mse_cont
            loss.backward()
            opt.step()
            final_mse = float(mse_cont.item())

        with torch.no_grad():
            z_final = self.adapter(f_mid_tr)
            if not seeded:
                self.codebook.init_from_latents(z_final, seed=seed)
                _, _, vq_init = self.codebook(z_final)
                final_vq = float(vq_init.item())
            self.train_mean_z = z_final.mean(dim=0).detach().cpu().numpy().astype(np.float32)
        self.calibration_source = f"fitted_train_n{int(patches.shape[0])}"
        self._freeze_adapter_and_codebook()
        return {"train_mse": round(final_mse, 6), "train_vq_loss": round(final_vq, 6), "n_train": int(patches.shape[0])}

    def save_checkpoint(
        self,
        out_path: Path,
        fit_manifest: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Atomically persist adapter, PQ codebook, train-only ``train_mean_z``, and optional ``fit_manifest`` under NAS."""
        safe = _require_nas_path(out_path)
        safe.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "backbone_name": self.backbone_name,
            "codec_mode": self.codec.codec_mode,
            "latent_dim": self.latent_dim,
            "mid_feat_dim": self.mid_feat_dim,
            "calibration_source": self.calibration_source,
            "adapter_state_dict": {k: v.detach().cpu() for k, v in self.adapter.state_dict().items()},
            "codebook_state_dict": {k: v.detach().cpu() for k, v in self.codebook.state_dict().items()},
            "train_mean_z": torch.from_numpy(self.train_mean_z.copy()),
        }
        if fit_manifest is not None:
            payload["fit_manifest"] = dict(fit_manifest)
            self.fit_manifest = dict(fit_manifest)
        tmp = safe.with_suffix(safe.suffix + ".tmp")
        torch.save(payload, str(tmp))
        os.replace(tmp, safe)
        return safe

    @torch.no_grad()
    def encode_sender_packet(
        self,
        *,
        causal_arm: str,
        noisy_anchors_xyz: np.ndarray,
        sent_timestamp_s: float,
        uav_altitude_m: float = 35.0,
        anchor_radius: Optional[np.ndarray] = None,
        opposite_anchors_xyz: Optional[np.ndarray] = None,
        rng_obs: Optional[np.random.Generator] = None,
        live_tile: Optional[CalibratedAerialTile] = None,
    ) -> WireFramePacket:
        """Sender-side frozen mid-layer vision extraction + 5-Arm intervention + wire serialization."""
        if causal_arm not in FIVE_ARM_CAUSAL_PROTOCOL:
            raise ValueError(f"Unknown causal_arm {causal_arm!r}; expected one of {FIVE_ARM_CAUSAL_PROTOCOL}")

        anchors = np.asarray(noisy_anchors_xyz, dtype=np.float32).reshape(-1, 3)
        n = int(anchors.shape[0])
        radii = (
            np.full((n,), self.observer.crop_radius_m, dtype=np.float32)
            if anchor_radius is None
            else np.asarray(anchor_radius, dtype=np.float32).reshape(n)
        )

        # Arm 5: Zeroed local-only (0 comm bytes, no aerial vision transmission)
        if causal_arm == FIVE_ARM_CAUSAL_PROTOCOL[4]:
            return self.codec.encode_zero_frame(
                num_regions=n,
                sent_timestamp_s=sent_timestamp_s,
                uav_altitude_m=uav_altitude_m,
            )

        # Arm 4: Intact-No-Private (wire-quantized training mean latent, zero spatial private info)
        if causal_arm == FIVE_ARM_CAUSAL_PROTOCOL[3]:
            z_t = torch.from_numpy(np.tile(self.train_mean_z[None, :], (n, 1))).to(self.device)
            _, pq_idx, _ = self.codebook(z_t)
            return self.codec.encode_pq_frame(
                pq_idx.detach().cpu().numpy(),
                anchors,
                radii,
                sent_timestamp_s=sent_timestamp_s,
                uav_altitude_m=uav_altitude_m,
            )

        # Determine physical crop coordinates (Arm 3 swaps ONLY crop locations to opposite partner)
        if causal_arm == FIVE_ARM_CAUSAL_PROTOCOL[2]:
            if opposite_anchors_xyz is None:
                raise ValueError("arm3_mismatched_counterfactual requires explicit opposite_anchors_xyz")
            crop_pts = np.asarray(opposite_anchors_xyz, dtype=np.float32).reshape(n, 3)
        else:
            crop_pts = anchors

        if self.modality == "lwir":
            patches = self.observer.crop_lwir_patches_u8(
                crop_pts,
                uav_altitude_m=uav_altitude_m,
                rng=rng_obs,
                live_tile=live_tile,
            )
        else:
            patches = self.observer.crop_rgb_patches_u8(
                crop_pts,
                uav_altitude_m=uav_altitude_m,
                rng=rng_obs,
                live_tile=live_tile,
            )

        z_cont = self._extract_z_cont(patches)

        # Arm 1: Oracle modality (lossless float32 wire frame)
        if causal_arm == FIVE_ARM_CAUSAL_PROTOCOL[0]:
            return self.codec.encode_oracle_f32_frame(
                z_cont.detach().cpu().numpy(),
                anchors,
                radii,
                sent_timestamp_s=sent_timestamp_s,
                uav_altitude_m=uav_altitude_m,
            )

        # Arm 2 (true aligned) or Arm 3 (mismatched counterfactual): bit-exact PQ-8 / PQ-16 wire frame
        _, pq_idx, _ = self.codebook(z_cont)
        return self.codec.encode_pq_frame(
            pq_idx.detach().cpu().numpy(),
            anchors,
            radii,
            sent_timestamp_s=sent_timestamp_s,
            uav_altitude_m=uav_altitude_m,
        )

    def decode_wire_packet(
        self, packet: WireFramePacket, num_regions: Optional[int] = None
    ) -> DecodedAerialObservation:
        """Arm-blind receiver decode strictly from ``WireFramePacket.payload_bytes``."""
        return self.codec.decode_frame(packet, self.codebook, num_regions=num_regions)

    def _receive_and_decode(
        self,
        channel: ChannelLike,
        sim_t: float,
        num_regions: int,
        base_sigma_unc: float = 0.15,
        tau_grace: float = 0.6,
        beta_aoi: float = 0.22,
    ) -> ReceiverTickOutput:
        t0 = time.perf_counter()
        ch_key = id(channel)
        if isinstance(channel, GilbertElliottChannelBuffer):
            rx: ReceiveResult = channel.receive_with_aoi(sim_t)
            pkt, aoi_s, is_fresh, in_outage = rx.payload, rx.aoi_s, rx.is_fresh, rx.in_initial_outage
        else:
            pkt, aoi_s = channel.receive_latest(sim_t)
            in_outage = pkt is None
            if pkt is None:
                is_fresh = False
            else:
                if isinstance(channel, CommunicationChannelBuffer):
                    # receive_latest returns a new snapshot on each poll. Track the queued packet's identity.
                    pkt = next(queued.payload for queued in reversed(channel.buffer) if queued.deliver_time_s <= sim_t)
                assert isinstance(pkt, WireFramePacket), f"Expected WireFramePacket, got {type(pkt).__name__}"
                pkt_id = id(pkt)
                is_fresh = pkt_id != self._last_seen_sent_ts_by_channel.get(ch_key)
                if is_fresh:
                    self._last_seen_sent_ts_by_channel[ch_key] = pkt_id

        if pkt is None:
            decoded = DecodedAerialObservation(
                z_phys=np.zeros((num_regions, self.latent_dim), dtype=np.float32),
                anchor_xyz=np.zeros((num_regions, 3), dtype=np.float32),
                anchor_radius=np.zeros((num_regions,), dtype=np.float32),
                flags=np.zeros((num_regions,), dtype=np.uint16),
                is_zeroed=True,
                codec_mode="zero",
                wire_bytes=0,
                sent_timestamp_s=None,
            )
        else:
            assert isinstance(pkt, WireFramePacket), f"Expected WireFramePacket, got {type(pkt).__name__}"
            if not is_fresh and ch_key in self._last_decoded_by_channel:
                decoded = self._last_decoded_by_channel[ch_key]
            else:
                decoded = self.decode_wire_packet(pkt, num_regions=num_regions)
                self._last_decoded_by_channel[ch_key] = decoded

        eff_outage = bool(in_outage or decoded.is_zeroed)
        eff_aoi = None if eff_outage else aoi_s
        sigma_eff = float(
            compute_aoi_effective_sigma(
                base_sigma_unc,
                aoi_s=eff_aoi,
                tau_grace=tau_grace,
                beta_aoi=beta_aoi,
            )
        )
        vel_scale = compute_aoi_velocity_scale(eff_aoi, tau_grace=tau_grace)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return ReceiverTickOutput(
            decoded=decoded,
            aoi_s=eff_aoi,
            is_fresh=bool(is_fresh and not decoded.is_zeroed),
            in_initial_outage=eff_outage,
            sigma_eff=sigma_eff,
            velocity_scale=vel_scale,
            control_step_ms=dt_ms,
        )

    def step_sync(
        self,
        *,
        channel: ChannelLike,
        causal_arm: str,
        sim_t: float,
        noisy_anchors_xyz: np.ndarray,
        uav_altitude_m: float = 35.0,
        opposite_anchors_xyz: Optional[np.ndarray] = None,
        rng_obs: Optional[np.random.Generator] = None,
        base_sigma_unc: float = 0.15,
    ) -> ReceiverTickOutput:
        """Synchronous full-step: real vision encode -> wire send -> delayed/lossy receive & decode."""
        pkt = self.encode_sender_packet(
            causal_arm=causal_arm,
            noisy_anchors_xyz=noisy_anchors_xyz,
            sent_timestamp_s=sim_t,
            uav_altitude_m=uav_altitude_m,
            opposite_anchors_xyz=opposite_anchors_xyz,
            rng_obs=rng_obs,
        )
        if isinstance(channel, GilbertElliottChannelBuffer):
            channel.send(sim_t, pkt, wire_bytes=pkt.wire_bytes)
        else:
            channel.send(sim_t, pkt)
        return self._receive_and_decode(
            channel=channel,
            sim_t=sim_t,
            num_regions=pkt.num_regions,
            base_sigma_unc=base_sigma_unc,
        )

    def step_dual_rate_deterministic(
        self,
        *,
        channel: ChannelLike,
        causal_arm: str,
        sim_t: float,
        noisy_anchors_xyz: np.ndarray,
        vision_hz: float = 12.0,
        tx_hz: float = 5.0,
        uav_altitude_m: float = 35.0,
        opposite_anchors_xyz: Optional[np.ndarray] = None,
        rng_obs: Optional[np.random.Generator] = None,
        base_sigma_unc: float = 0.15,
    ) -> ReceiverTickOutput:
        """Seed-deterministic dual-rate step decoupling ``vision_hz`` (10-15 Hz) from common ``tx_hz`` (5 Hz).

        Every causal arm advances the Markov ``channel.send()`` clock on the exact same simulated
        ``tx_hz`` schedule so packet-drop sequences are bit-identical across Arms 1–5.
        """
        ch_key = id(channel)
        n_reg = int(np.asarray(noisy_anchors_xyz).reshape(-1, 3).shape[0])

        vision_period_s = 1.0 / max(float(vision_hz), 0.1)
        next_v = self._last_vision_t_by_channel.get(ch_key, 0.0)
        if sim_t + 1e-9 >= next_v:
            pkt = self.encode_sender_packet(
                causal_arm=causal_arm,
                noisy_anchors_xyz=noisy_anchors_xyz,
                sent_timestamp_s=sim_t,
                uav_altitude_m=uav_altitude_m,
                opposite_anchors_xyz=opposite_anchors_xyz,
                rng_obs=rng_obs,
            )
            self._latest_encoded_by_channel[ch_key] = pkt
            while next_v <= sim_t + 1e-9:
                next_v += vision_period_s
            self._last_vision_t_by_channel[ch_key] = next_v

        tx_period_s = 1.0 / max(float(tx_hz), 0.1)
        next_tx = self._last_tx_t_by_channel.get(ch_key, 0.0)
        if sim_t + 1e-9 >= next_tx:
            tx_pkt = self._latest_encoded_by_channel.get(ch_key)
            if tx_pkt is None:
                if isinstance(channel, GilbertElliottChannelBuffer):
                    channel.advance_markov_slot(sim_t)
                else:
                    channel.send(
                        sim_t,
                        self.codec.encode_zero_frame(
                            num_regions=n_reg, sent_timestamp_s=sim_t, uav_altitude_m=uav_altitude_m
                        ),
                    )
            else:
                if isinstance(channel, GilbertElliottChannelBuffer):
                    channel.send(sim_t, tx_pkt, wire_bytes=tx_pkt.wire_bytes)
                else:
                    channel.send(sim_t, tx_pkt)
            while next_tx <= sim_t + 1e-9:
                next_tx += tx_period_s
            self._last_tx_t_by_channel[ch_key] = next_tx

        return self._receive_and_decode(
            channel=channel,
            sim_t=sim_t,
            num_regions=n_reg,
            base_sigma_unc=base_sigma_unc,
        )


class AsyncVisionPQWorker:
    """Real `10-15 Hz` async vision producer thread decoupled from a common `5 Hz` Markov Tx clock.

    - The background thread ONLY updates the lock-protected double-buffered ``_latest_encoded_pkt``
      and NEVER calls ``channel.send()`` directly.
    - ``step_control_tick(sim_t, ...)`` runs at ``>= 20 Hz`` on the control loop, transmitting the
      latest encoded wire packet strictly on the common deterministic ``tx_hz = 5.0`` (`200 ms`)
      simulated clock across all 5 arms (preserving exact Markov RNG parity across Arms 1–5!).
    - ``stop(timeout_s)`` fails closed: if ``join`` times out while the thread is still alive, it
      keeps ``self._thread`` attached and raises ``RuntimeError`` so no duplicate worker can spawn.
    """

    def __init__(
        self,
        bridge: LiveVisionPQBridge,
        channel: ChannelLike,
        causal_arm: str,
        target_vision_hz: float = 12.0,
        tx_hz: float = 5.0,
        seed: int = 0,
    ) -> None:
        if causal_arm not in FIVE_ARM_CAUSAL_PROTOCOL:
            raise ValueError(f"Unknown causal_arm {causal_arm!r}")
        self.bridge = bridge
        self.channel = channel
        self.causal_arm = causal_arm
        self.vision_period_s = 1.0 / max(float(target_vision_hz), 1.0)
        self.tx_period_s = 1.0 / max(float(tx_hz), 0.1)
        self._rng_obs = np.random.default_rng(int(seed))

        self._lock = threading.Lock()
        self._new_req_event = threading.Event()
        self._stop_event = threading.Event()
        self._latest_req: Optional[Tuple[float, np.ndarray, float, Optional[np.ndarray]]] = None
        self._latest_encoded_pkt: Optional[WireFramePacket] = None
        self._last_submitted_t: float = -1e18
        self._last_tx_t: float = -1e18
        self._thread: Optional[threading.Thread] = None

        self.frames_encoded: int = 0
        self.vision_latencies_ms: List[float] = []
        self._last_error: Optional[BaseException] = None

    def start(self) -> None:
        if self._thread is not None:
            if self._thread.is_alive():
                return
            self._thread = None
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="u_physreuse_async_vision", daemon=True)
        self._thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop_event.set()
        self._new_req_event.set()
        if self._thread is not None:
            self._thread.join(timeout=float(timeout_s))
            if self._thread.is_alive():
                # Keep self._thread attached so a subsequent start() cannot spawn a concurrent duplicate
                raise RuntimeError(
                    f"AsyncVisionPQWorker thread failed to stop within {timeout_s:.2f}s; keeping thread handle attached"
                )
            self._thread = None

    def submit_pose(
        self,
        sim_t: float,
        noisy_anchors_xyz: np.ndarray,
        uav_altitude_m: float = 35.0,
        opposite_anchors_xyz: Optional[np.ndarray] = None,
    ) -> None:
        """Non-blocking double-buffered pose submission from the high-rate control loop."""
        ts = float(sim_t)
        if ts < self._last_submitted_t - 1e-9:
            raise ValueError(f"Non-monotonic submit_pose sim_t {ts:.6f} < {self._last_submitted_t:.6f}")
        req = (
            ts,
            np.asarray(noisy_anchors_xyz, dtype=np.float32).copy(),
            float(uav_altitude_m),
            None if opposite_anchors_xyz is None else np.asarray(opposite_anchors_xyz, dtype=np.float32).copy(),
        )
        with self._lock:
            self._last_submitted_t = ts
            self._latest_req = req
        self._new_req_event.set()

    def _run_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                self._new_req_event.wait(timeout=self.vision_period_s)
                if self._stop_event.is_set():
                    break
                with self._lock:
                    req = self._latest_req
                    self._latest_req = None
                    self._new_req_event.clear()
                if req is None:
                    continue
                sim_t, anchors, alt_m, opp_anchors = req
                t0 = time.perf_counter()
                pkt = self.bridge.encode_sender_packet(
                    causal_arm=self.causal_arm,
                    noisy_anchors_xyz=anchors,
                    sent_timestamp_s=sim_t,
                    uav_altitude_m=alt_m,
                    opposite_anchors_xyz=opp_anchors,
                    rng_obs=self._rng_obs,
                )
                lat_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    # Strictly abort publishing if stop() was requested mid-forward-pass
                    if self._stop_event.is_set():
                        break
                    self._latest_encoded_pkt = pkt
                    self.frames_encoded += 1
                    self.vision_latencies_ms.append(lat_ms)
                rem = self.vision_period_s - (lat_ms / 1000.0)
                if rem > 0.0:
                    self._stop_event.wait(timeout=rem)
        except BaseException as exc:  # pragma: no cover
            self._last_error = exc

    def step_control_tick(
        self,
        sim_t: float,
        num_regions: int,
        uav_altitude_m: float = 35.0,
        base_sigma_unc: float = 0.15,
    ) -> ReceiverTickOutput:
        """Non-blocking `>= 20 Hz` control tick: common `5 Hz` Markov Tx send + zero-lookahead receive."""
        if self._last_error is not None:
            raise RuntimeError("AsyncVisionPQWorker failed") from self._last_error
        ts = float(sim_t)
        with self._lock:
            if ts - self._last_tx_t >= self.tx_period_s - 1e-9:
                tx_pkt = self._latest_encoded_pkt
                if tx_pkt is None:
                    # Unready async slot on Arms 1-4: advance Markov RNG without enqueueing a fake Arm-5 zero frame
                    if isinstance(self.channel, GilbertElliottChannelBuffer):
                        self.channel.advance_markov_slot(ts)
                    else:
                        self.channel.send(
                            ts,
                            self.bridge.codec.encode_zero_frame(
                                num_regions=num_regions,
                                sent_timestamp_s=ts,
                                uav_altitude_m=uav_altitude_m,
                            ),
                        )
                else:
                    if isinstance(self.channel, GilbertElliottChannelBuffer):
                        self.channel.send(ts, tx_pkt, wire_bytes=tx_pkt.wire_bytes)
                    else:
                        self.channel.send(ts, tx_pkt)
                self._last_tx_t = ts
            return self.bridge._receive_and_decode(
                channel=self.channel,
                sim_t=ts,
                num_regions=num_regions,
                base_sigma_unc=base_sigma_unc,
            )

    def poll_receiver(
        self,
        sim_t: float,
        num_regions: int,
        base_sigma_unc: float = 0.15,
    ) -> ReceiverTickOutput:
        """Alias for ``step_control_tick`` enforcing the common `5 Hz` Markov Tx clock."""
        return self.step_control_tick(sim_t=sim_t, num_regions=num_regions, base_sigma_unc=base_sigma_unc)


# ---------------------------------------------------------------------------
# AST Anti-Cheating Verifier & Comprehensive Self-Test Suite
# ---------------------------------------------------------------------------

def verify_no_gt_physics_reads(module_paths: Sequence[Path]) -> Dict[str, Any]:
    """Parse target modules via AST and fail closed if any forbidden GT physics attribute is accessed."""
    violations: List[str] = []
    checked: List[str] = []
    for p in module_paths:
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        checked.append(p.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_GT_ATTRS:
                violations.append(f"{p.name}:{node.lineno} accesses .{node.attr}")
    if violations:
        raise AssertionError(f"Anti-cheating GT physics access detected: {violations}")
    return {"checked_modules": checked, "violations": [], "zero_gt_reads_verified": True}


def run_self_test(backbone_name: str = "clip_vit_b32", seed: int = 0) -> Dict[str, Any]:
    """Verify full-corridor 4-trap coverage, 20B/30B PQ wire framing, 5-Arm Markov parity & >=20 Hz."""
    _enforce_nice_ge_10()
    t0 = time.perf_counter()

    # 1. AST zero-GT check on BOTH Wave-2 Branch B modules
    ge_path = Path(__file__).resolve().parent / "gilbert_elliott_channel.py"
    this_path = Path(__file__).resolve()
    ast_check = verify_no_gt_physics_reads([this_path, ge_path])

    # 2. Bit-exact 50-region PQ-8 (1,000 B = 20 B/reg) & PQ-16 (1,500 B = 30 B/reg) wire round-trip
    rng = np.random.default_rng(seed)
    xyz50 = rng.uniform(-2.0, 90.0, size=(50, 3)).astype(np.float32)
    xyz50[:, 1] = rng.uniform(-8.0, 8.0, size=(50,)).astype(np.float32)
    xyz50[:, 2] = 0.0
    rad50 = np.full((50,), 2.5, dtype=np.float32)
    wire_audit: Dict[str, Any] = {}
    for cmode, ns, exp_b in (("pq8", 8, 1000), ("pq16", 16, 1500)):
        codec = PQWireCodec(latent_dim=96, codec_mode=cmode)
        cb = PQ8Codebook(latent_dim=96, num_subspaces=ns)
        idx = rng.integers(0, 1024, size=(50, ns), dtype=np.int64)
        pkt = codec.encode_pq_frame(idx, xyz50, rad50, sent_timestamp_s=1.0, uav_altitude_m=35.0)
        assert pkt.wire_bytes == exp_b and len(pkt.payload_bytes) == exp_b
        dec = codec.decode_frame(pkt, cb)
        expected_z = cb.decode_indices(torch.from_numpy(idx)).detach().cpu().numpy().astype(np.float32)
        assert np.array_equal(dec.z_phys, expected_z), f"{cmode} latent mismatch"
        assert np.array_equal(dec.anchor_xyz, xyz50.astype(np.float16).astype(np.float32)), f"{cmode} anchor mismatch"
        wire_audit[cmode] = {
            "bytes_per_region": codec.bytes_per_region,
            "frame_50reg_bytes": pkt.wire_bytes,
            "kbps_at_5hz": round(pkt.wire_bytes * 8.0 * 5.0 / 1000.0, 2),
            "bit_exact_roundtrip": True,
        }

    # 3. Full 88 m 4-trap multi-tile FOV coverage & fail-closed out-of-FOV check
    observer = AerialNadirImageObserver()
    trap_check_pts = np.array(
        [
            [12.0, -3.5, 0.0],  # Trap 1A
            [12.0, 3.5, 0.0],   # Trap 1B
            [28.0, -3.5, 0.0],  # Trap 2A
            [28.0, 3.5, 0.0],   # Trap 2B
            [46.0, -3.5, 0.0],  # Trap 3A
            [46.0, 3.5, 0.0],   # Trap 3B
            [72.0, 0.0, 0.0],   # Trap 4
        ],
        dtype=np.float32,
    )
    trap_margins = []
    for pt in trap_check_pts:
        _tile, _r, _c, _ppm, margin = observer.select_best_tile(pt, modality="lwir")
        assert margin >= 30.0, f"Trap anchor {pt.tolist()} has insufficient interior margin {margin:.1f}px"
        trap_margins.append(round(margin, 1))
    # Verify full [-2..90] m x [-8..+8] m corridor grid has strict positive margin
    corridor_min_margin = 1e9
    for gx in (-2.0, 0.0, 12.0, 28.0, 46.0, 66.0, 72.0, 86.0, 90.0):
        for gy in (-8.0, 0.0, 8.0):
            _, _, _, _, m_px = observer.select_best_tile(np.array([gx, gy, 0.0], dtype=np.float32), modality="lwir")
            corridor_min_margin = min(corridor_min_margin, m_px)
    assert corridor_min_margin >= 25.0, f"Full corridor min interior margin too small: {corridor_min_margin:.1f}px"
    # Verify distinct non-border crops across all 4 traps (x = 12, 28, 46, 72 m)
    four_trap_crops = observer.crop_lwir_patches_u8(trap_check_pts[[0, 2, 4, 6]], uav_altitude_m=35.0, rng=None)
    for i in range(4):
        for j in range(i + 1, 4):
            diff = float(np.mean(np.abs(four_trap_crops[i].astype(np.float32) - four_trap_crops[j].astype(np.float32))))
            assert diff > 1.0, f"Trap crops {i} vs {j} are indistinguishable (mean diff={diff})"
    # Verify fail-closed out-of-FOV raises ValueError (no silent border clamping)
    out_of_fov_rejected = False
    try:
        observer.select_best_tile(np.array([500.0, 0.0, 0.0], dtype=np.float32), modality="lwir")
    except ValueError:
        out_of_fov_rejected = True
    assert out_of_fov_rejected, "Out-of-FOV anchor was silently clamped instead of raising ValueError"

    # 4. Real pretrained FrozenMidLayerExtractor + zero-eval-leakage fallback + fail-closed checkpoint round-trip
    bridge_pq8 = LiveVisionPQBridge(
        backbone_name=backbone_name,
        codec_mode="pq8",
        observer=observer,
        modality="lwir",
        untrained_random=False,
        allow_remote_download=False,
        device="cpu",
        seed=seed,
    )
    assert bridge_pq8.calibration_source == "synthetic_heldout_train_patches"
    # Verify fit_adapter_and_codebook (both epochs=1 codebook init & epochs=6), save_checkpoint, full reload, & partial fail-closed
    synth_tr = _generate_synthetic_training_patches(16, observer.patch_size, seed=seed + 11)
    synth_y = rng.normal(0.0, 0.5, size=(16, 96)).astype(np.float32)
    cb_before_ep1 = bridge_pq8.codebook.codebook.detach().clone()
    fit_ep1 = bridge_pq8.fit_adapter_and_codebook(synth_tr, synth_y, epochs=1, lr=2e-3, seed=seed)
    assert not torch.equal(cb_before_ep1, bridge_pq8.codebook.codebook), "epochs=1 left PQ codebook unfitted!"
    fit_stats = bridge_pq8.fit_adapter_and_codebook(synth_tr, synth_y, epochs=6, lr=2e-3, seed=seed)
    tmp_ckpt = NAS_ROOT / "scratch" / "u_physreuse_tmp" / "live_vision_pq_bridge_selftest_ckpt.pt"
    bridge_pq8.save_checkpoint(tmp_ckpt)
    # Full tensor-checkpoint reload verification (exercises torch.Tensor train_mean_z -> CPU numpy path!)
    reloaded_bridge = LiveVisionPQBridge(
        backbone_name=backbone_name,
        codec_mode="pq8",
        observer=observer,
        modality="lwir",
        untrained_random=False,
        allow_remote_download=False,
        device="cpu",
        adapter_checkpoint=tmp_ckpt,
        seed=seed,
    )
    assert np.allclose(reloaded_bridge.train_mean_z, bridge_pq8.train_mean_z)
    # Test incomplete checkpoint fails closed with KeyError
    bad_ckpt = NAS_ROOT / "scratch" / "u_physreuse_tmp" / "live_vision_pq_bridge_bad_ckpt.pt"
    torch.save({"adapter_state_dict": bridge_pq8.adapter.state_dict()}, str(bad_ckpt))
    partial_ckpt_rejected = False
    try:
        LiveVisionPQBridge(
            backbone_name=backbone_name,
            codec_mode="pq8",
            observer=observer,
            device="cpu",
            adapter_checkpoint=bad_ckpt,
        )
    except KeyError:
        partial_ckpt_rejected = True
    finally:
        bad_ckpt.unlink(missing_ok=True)
    assert partial_ckpt_rejected, "Incomplete adapter checkpoint failed to raise KeyError"
    tmp_ckpt.unlink(missing_ok=True)

    bridge_pq16 = LiveVisionPQBridge(
        backbone_name=backbone_name,
        codec_mode="pq16",
        observer=observer,
        modality="lwir",
        untrained_random=False,
        allow_remote_download=False,
        device="cpu",
        seed=seed,
    )

    # 5. Strict 5-Arm isolation on real Trap 2 & Trap 3 crops + common 5 Hz Markov Tx parity across all 5 arms
    lane_anchors = np.array([[28.0, -3.5, 0.0], [28.0, 3.5, 0.0]], dtype=np.float32)
    opp_anchors = np.array([[28.0, 3.5, 0.0], [28.0, -3.5, 0.0]], dtype=np.float32)
    arm_pkts: Dict[str, WireFramePacket] = {}
    arm_decs: Dict[str, DecodedAerialObservation] = {}
    for arm in FIVE_ARM_CAUSAL_PROTOCOL:
        pkt = bridge_pq8.encode_sender_packet(
            causal_arm=arm,
            noisy_anchors_xyz=lane_anchors,
            sent_timestamp_s=2.0,
            uav_altitude_m=35.0,
            opposite_anchors_xyz=opp_anchors if arm == FIVE_ARM_CAUSAL_PROTOCOL[2] else None,
            rng_obs=np.random.default_rng(123),
        )
        arm_pkts[arm] = pkt
        arm_decs[arm] = bridge_pq8.decode_wire_packet(pkt)

    assert arm_pkts[FIVE_ARM_CAUSAL_PROTOCOL[0]].wire_bytes == 2 * 394
    assert arm_pkts[FIVE_ARM_CAUSAL_PROTOCOL[1]].wire_bytes == 2 * 20
    assert arm_pkts[FIVE_ARM_CAUSAL_PROTOCOL[2]].wire_bytes == 2 * 20
    assert arm_pkts[FIVE_ARM_CAUSAL_PROTOCOL[3]].wire_bytes == 2 * 20
    assert arm_pkts[FIVE_ARM_CAUSAL_PROTOCOL[4]].wire_bytes == 0
    assert arm_decs[FIVE_ARM_CAUSAL_PROTOCOL[4]].is_zeroed is True
    l2_a2_a3 = float(np.linalg.norm(arm_decs[FIVE_ARM_CAUSAL_PROTOCOL[1]].z_phys - arm_decs[FIVE_ARM_CAUSAL_PROTOCOL[2]].z_phys))
    assert l2_a2_a3 > 1e-4, f"Arm 2 vs Arm 3 failed to separate real Trap 2A vs 2B LWIR crops (L2={l2_a2_a3})"
    assert np.array_equal(arm_decs[FIVE_ARM_CAUSAL_PROTOCOL[1]].anchor_xyz, arm_decs[FIVE_ARM_CAUSAL_PROTOCOL[2]].anchor_xyz)
    assert np.allclose(arm_decs[FIVE_ARM_CAUSAL_PROTOCOL[3]].z_phys[0], arm_decs[FIVE_ARM_CAUSAL_PROTOCOL[3]].z_phys[1])

    pkt16 = bridge_pq16.encode_sender_packet(
        causal_arm=FIVE_ARM_CAUSAL_PROTOCOL[1],
        noisy_anchors_xyz=lane_anchors,
        sent_timestamp_s=2.0,
        uav_altitude_m=35.0,
        rng_obs=np.random.default_rng(123),
    )
    assert pkt16.wire_bytes == 2 * 30

    # Common 5 Hz Markov clock parity across ALL 5 arms in step_dual_rate_deterministic
    arm_tx_counts: Dict[str, Tuple[int, int]] = {}
    for arm in FIVE_ARM_CAUSAL_PROTOCOL:
        ch_arm = GilbertElliottChannelBuffer(
            GilbertElliottConfig(l_burst=5, target_loss_rate=0.50, comm_latency_ms=400.0, seed=42)
        )
        bridge_pq8.reset_channel_state(ch_arm)
        rng_a = np.random.default_rng(7)
        for step in range(21):  # t = 0.00..1.00s @ 20 Hz control, 12 Hz vision, 5 Hz Markov Tx (6 sends)
            bridge_pq8.step_dual_rate_deterministic(
                channel=ch_arm,
                causal_arm=arm,
                sim_t=step * 0.05,
                noisy_anchors_xyz=lane_anchors,
                vision_hz=12.0,
                tx_hz=5.0,
                opposite_anchors_xyz=opp_anchors if arm == FIVE_ARM_CAUSAL_PROTOCOL[2] else None,
                rng_obs=rng_a,
            )
        st_a = ch_arm.stats()
        arm_tx_counts[arm] = (st_a["packets_sent"], st_a["packets_dropped"])
    assert len(set(arm_tx_counts.values())) == 1, f"5-Arm Markov clock desync: {arm_tx_counts}"

    # 6. Real async 12 Hz vision thread + decoupled 5 Hz Markov Tx clock + >= 20 Hz control-loop throughput
    ge_ch = GilbertElliottChannelBuffer(
        GilbertElliottConfig(l_burst=3, target_loss_rate=0.0, comm_latency_ms=400.0, seed=seed)
    )
    worker = AsyncVisionPQWorker(
        bridge=bridge_pq8,
        channel=ge_ch,
        causal_arm=FIVE_ARM_CAUSAL_PROTOCOL[1],
        target_vision_hz=12.0,
        tx_hz=5.0,
        seed=seed,
    )
    worker.start()
    poll_times_ms: List[float] = []
    fresh_rx_count = 0
    last_rx_out: Optional[ReceiverTickOutput] = None
    try:
        # Strictly chronological async flow: capture frame 1 at t=0.0, run control ticks [0.00..0.18],
        # then capture frame 2 at t=0.20 and run control ticks [0.20..1.58] (6 stale retransmits at 0.40..1.40)
        worker.submit_pose(sim_t=0.0, noisy_anchors_xyz=lane_anchors, uav_altitude_m=35.0)
        deadline = time.perf_counter() + 5.0
        while worker.frames_encoded < 1 and time.perf_counter() < deadline:
            time.sleep(0.02)
        for step in range(10):  # t = 0.00 .. 0.18s (1 send of t_cap=0.0 at t=0.0)
            out = worker.step_control_tick(sim_t=step * 0.02, num_regions=2, base_sigma_unc=0.15)
            poll_times_ms.append(out.control_step_ms)
            if out.is_fresh:
                fresh_rx_count += 1
            last_rx_out = out

        worker.submit_pose(
            sim_t=0.20,
            noisy_anchors_xyz=np.array([[46.0, -3.5, 0.0], [46.0, 3.5, 0.0]], dtype=np.float32),
            uav_altitude_m=35.0,
        )
        deadline = time.perf_counter() + 5.0
        while worker.frames_encoded < 2 and time.perf_counter() < deadline:
            time.sleep(0.02)
        for step in range(10, 80):  # t = 0.20 .. 1.58s (7 sends @ 5 Hz of t_cap=0.20)
            out = worker.step_control_tick(sim_t=step * 0.02, num_regions=2, base_sigma_unc=0.15)
            poll_times_ms.append(out.control_step_ms)
            if out.is_fresh:
                fresh_rx_count += 1
            last_rx_out = out
    finally:
        worker.stop(timeout_s=5.0)

    med_poll_ms = float(np.median(poll_times_ms))
    async_ctrl_hz = 1000.0 / max(med_poll_ms, 1e-4)
    assert async_ctrl_hz >= 20.0, f"Async control loop < 20 Hz: {async_ctrl_hz:.2f} Hz"
    assert worker.frames_encoded == 2, f"Async vision worker encoded {worker.frames_encoded} != 2 frames"
    assert ge_ch.stats()["packets_sent"] == 8, f"Expected 8 sends @ 5 Hz over 1.58s, got {ge_ch.stats()['packets_sent']}"
    # Exactly 2 unique sensor captures (t_cap=0.0 and t_cap=0.20) -> 2 fresh deliveries (NOT 6!),
    # and AoI at t=1.58s MUST reflect true sensor age (1.58 - 0.20 = 1.38s), NOT reset to 0.40s on retransmits!
    assert fresh_rx_count == 2, f"Stale retransmit inflated fresh_rx_count: expected 2, got {fresh_rx_count}"
    assert last_rx_out is not None and (not last_rx_out.decoded.is_zeroed) and (last_rx_out.aoi_s is not None)
    assert abs(float(last_rx_out.aoi_s) - 1.38) < 1e-6, f"Stale retransmit reset AoI: expected 1.38s, got {last_rx_out.aoi_s}"
    assert ge_ch.stats()["rx_fresh_wire_bytes_total"] == 80

    # Verify unready AsyncVisionPQWorker (before first frame finishes) never clears initial_outage or sends Arm-5 placeholder
    ge_unready = GilbertElliottChannelBuffer(
        GilbertElliottConfig(l_burst=1, target_loss_rate=0.0, comm_latency_ms=400.0, seed=0)
    )
    w_unready = AsyncVisionPQWorker(bridge=bridge_pq8, channel=ge_unready, causal_arm=FIVE_ARM_CAUSAL_PROTOCOL[1], tx_hz=5.0)
    out_u0 = w_unready.step_control_tick(sim_t=0.0, num_regions=2)
    out_u1 = w_unready.step_control_tick(sim_t=0.6, num_regions=2)
    assert out_u0.in_initial_outage and out_u1.in_initial_outage and out_u1.aoi_s is None
    assert ge_unready.stats()["packets_sent"] == 2 and ge_unready.stats()["tx_wire_bytes_total"] == 0

    # 7. CommunicationChannelBuffer freshness guard
    comm_ch = CommunicationChannelBuffer(comm_latency_ms=0.0, packet_drop_rate=0.0, seed=0)
    bridge_pq8.reset_channel_state(comm_ch)
    comm_ch.send(0.0, arm_pkts[FIVE_ARM_CAUSAL_PROTOCOL[1]])
    r_first = bridge_pq8._receive_and_decode(comm_ch, sim_t=0.0, num_regions=2)
    r_held = bridge_pq8._receive_and_decode(comm_ch, sim_t=0.2, num_regions=2)
    assert r_first.is_fresh is True and r_held.is_fresh is False

    return {
        "status": "PASS",
        "backbone": backbone_name,
        "pretrained_backend": bridge_pq8.extractor._backend_source,
        "mid_feat_dim": bridge_pq8.mid_feat_dim,
        "multi_tile_corridor_coverage": {
            "num_calibrated_tiles": len(observer.tiles),
            "corridor_x_m": [-2.0, 90.0],
            "corridor_y_m": [-8.0, 8.0],
            "corridor_min_interior_margin_px": round(corridor_min_margin, 1),
            "trap_interior_margins_px": trap_margins,
            "four_traps_distinct_verified": True,
            "out_of_fov_fail_closed": True,
        },
        "ast_anti_cheating": ast_check,
        "wire_audit": wire_audit,
        "checkpoint_and_fit_audit": {
            "fit_ep1_stats": fit_ep1,
            "fit_stats": fit_stats,
            "full_tensor_checkpoint_reload_verified": True,
            "partial_checkpoint_fail_closed": True,
            "zero_eval_corridor_leakage": True,
        },
        "five_arm_isolation": {
            "arm1_oracle_f32_bytes_2lanes": arm_pkts[FIVE_ARM_CAUSAL_PROTOCOL[0]].wire_bytes,
            "arm2_pq8_bytes_2lanes": arm_pkts[FIVE_ARM_CAUSAL_PROTOCOL[1]].wire_bytes,
            "arm3_pq8_bytes_2lanes": arm_pkts[FIVE_ARM_CAUSAL_PROTOCOL[2]].wire_bytes,
            "arm4_pq8_bytes_2lanes": arm_pkts[FIVE_ARM_CAUSAL_PROTOCOL[3]].wire_bytes,
            "arm5_zero_bytes": arm_pkts[FIVE_ARM_CAUSAL_PROTOCOL[4]].wire_bytes,
            "pq16_bytes_2lanes": pkt16.wire_bytes,
            "arm2_vs_arm3_real_trap2_l2": round(l2_a2_a3, 4),
            "common_5hz_markov_tx_counts": {k: list(v) for k, v in arm_tx_counts.items()},
            "isolated": True,
        },
        "async_dual_rate": {
            "frames_encoded_real_backbone": int(worker.frames_encoded),
            "fresh_deliveries_verified": int(fresh_rx_count),
            "median_vision_ms": round(float(np.median(worker.vision_latencies_ms)), 2),
            "median_control_poll_ms": round(med_poll_ms, 4),
            "control_loop_hz": round(async_ctrl_hz, 1),
            "meets_ge_20hz": bool(async_ctrl_hz >= 20.0),
            "channel_stats": ge_ch.stats(),
        },
        "comm_channel_freshness_guard_verified": True,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    _enforce_nice_ge_10()
    parser = argparse.ArgumentParser(description="Live Frozen Vision + PQ-8/PQ-16 Wire Bridge Self-Test (node_023)")
    parser.add_argument("--backbone", type=str, default="clip_vit_b32")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    summary = run_self_test(backbone_name=args.backbone, seed=args.seed)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
