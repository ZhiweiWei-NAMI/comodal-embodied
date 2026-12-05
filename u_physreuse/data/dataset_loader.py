"""Paired Cross-View (UAV 25-45m RGB/LWIR <-> UGV FPV 6m RGB) Dataset Loader & Leak-Free Splitter.

Supports:
  1. Synthetic 4-trap MuJoCo/Blender paired renders + `UniversalSceneSpec` ground truth
     (`anchors_3d`, latent raw `surface_mu`, `bending_stiffness` [N/m], `moisture_fraction`,
     optional `slip_risk` with explicit per-target validity masks, plus `thermal_temp_c`
     and separate `hazard_label`).
  2. Real-world GA3T / AGT-CV and Fortin directory adapters with strict geometry/timestamp
     validation, graceful discovery across NAS & Google Drive, and readiness strictly gated
     on verified loadable pairs.
  3. STRICT leak-free splitting by `(site_id, run_id, embodiment_id)` (respecting zero
     split ratios even for 1-2 groups) plus leakage assertions covering sample IDs,
     trajectories, embodiments, sites, and source render/image files.
  4. Clean decoupled tensor-dict export matching `u_physreuse/alignment` (`{anchor_xyz,
     anchor_radius, region_feat, modality, oracle_semantic, latent_phys_targets,
     latent_phys_mask, patch_pair_id, view_angle_deg, altitude_m, run_id, site_id}`).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset

from u_physreuse.perception.midlayer_extractor import CameraExtrinsicsIntrinsics
from u_physreuse.sim.universal_scene import (
    Anchor3DSpec,
    CameraSpec,
    PROJECT_ROOT,
    TrapZoneSpec,
    U_ASSETS_ROOT,
    UniversalSceneSpec,
)

DEFAULT_SCENE_JSON = U_ASSETS_ROOT / "scenes" / "cross_umwelt_offroad_v1.scene.json"
DEFAULT_RENDERS_DIR = U_ASSETS_ROOT / "renders"
DEFAULT_COHORT_YAML = PROJECT_ROOT / "configs" / "u_physreuse" / "embodiment_cohort.yaml"

NAS_PUBLIC_DATA_ROOT = Path("/mnt/nas/zhiweiw/data/public")
GDRIVE_DATA_ROOT = Path("/content/drive/MyDrive/u_physreuse_workspace/data")

ALIGNMENT_FEATURE_KEYS = (
    "anchor_xyz",
    "anchor_radius",
    "region_feat",
    "modality",
    "oracle_semantic",
    "latent_phys_targets",
    "latent_phys_mask",
    "patch_pair_id",
    "view_angle_deg",
    "altitude_m",
    "run_id",
    "site_id",
)

PHYS_TARGET_ORDER = ("mu", "stiffness", "moisture", "slip_risk")


def _normalize_modality_key(modality: str) -> str:
    m = str(modality).strip().lower()
    if m in ("uav_rgb", "aerial_rgb", "rgb"):
        return "uav_rgb"
    if m in ("uav_lwir", "aerial_lwir", "lwir", "thermal", "uav_thermal"):
        return "uav_lwir"
    if m in ("ugv_fpv_rgb", "ugv_rgb", "ground_rgb", "fpv_rgb"):
        return "ugv_fpv_rgb"
    raise ValueError(f"Unknown modality '{modality}'. Expected uav_rgb, uav_lwir, or ugv_fpv_rgb.")


def _parse_optional_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, str) and not val.strip():
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _parse_optional_int(val: Any) -> Optional[int]:
    f = _parse_optional_float(val)
    if f is None:
        return None
    return int(round(f))


def _parse_vec3(val: Any) -> Optional[Tuple[float, float, float]]:
    if not isinstance(val, (list, tuple, np.ndarray)) or len(val) != 3:
        return None
    vals = [_parse_optional_float(v) for v in val]
    if any(v is None for v in vals):
        return None
    return (float(vals[0]), float(vals[1]), float(vals[2]))  # type: ignore[arg-type]


def _parse_uv(val: Any) -> Optional[Tuple[float, float]]:
    if not isinstance(val, (list, tuple, np.ndarray)) or len(val) != 2:
        return None
    u = _parse_optional_float(val[0])
    v = _parse_optional_float(val[1])
    if u is None or v is None:
        return None
    return (u, v)


def _camera_from_spec(cam: CameraSpec) -> CameraExtrinsicsIntrinsics:
    return CameraExtrinsicsIntrinsics(
        pos_xyz=tuple(float(v) for v in cam.pos_xyz),
        lookat_xyz=tuple(float(v) for v in cam.lookat_xyz),
        up_xyz=tuple(float(v) for v in cam.up_xyz),
        width=int(cam.resolution_wh[0]),
        height=int(cam.resolution_wh[1]),
        hfov_deg=float(cam.hfov_deg),
    )


def _camera_from_dict(cfg: Dict[str, Any], fallback: Optional[CameraSpec] = None) -> Optional[CameraExtrinsicsIntrinsics]:
    pos = _parse_vec3(cfg.get("pos_xyz")) or (tuple(float(v) for v in fallback.pos_xyz) if fallback else None)
    look = _parse_vec3(cfg.get("lookat_xyz")) or (tuple(float(v) for v in fallback.lookat_xyz) if fallback else None)
    up = _parse_vec3(cfg.get("up_xyz")) or (tuple(float(v) for v in fallback.up_xyz) if fallback else (0.0, 0.0, 1.0))
    res = cfg.get("resolution_wh") or (fallback.resolution_wh if fallback else None)
    hfov = _parse_optional_float(cfg.get("hfov_deg"))
    if hfov is None and fallback is not None:
        hfov = float(fallback.hfov_deg)
    if pos is None or look is None or res is None or hfov is None or len(res) != 2:
        return None
    return CameraExtrinsicsIntrinsics(
        pos_xyz=pos,
        lookat_xyz=look,
        up_xyz=up,
        width=int(res[0]),
        height=int(res[1]),
        hfov_deg=float(hfov),
    )


def _cameras_close(a: CameraExtrinsicsIntrinsics, b: CameraExtrinsicsIntrinsics, tol: float = 1e-4) -> bool:
    return (
        a.width == b.width
        and a.height == b.height
        and abs(a.hfov_deg - b.hfov_deg) <= tol
        and all(abs(x - y) <= tol for x, y in zip(a.pos_xyz, b.pos_xyz))
        and all(abs(x - y) <= tol for x, y in zip(a.lookat_xyz, b.lookat_xyz))
        and all(abs(x - y) <= tol for x, y in zip(a.up_xyz, b.up_xyz))
    )


def project_world_point_to_image(
    point_xyz: Sequence[float],
    camera: Union[CameraSpec, CameraExtrinsicsIntrinsics],
) -> Tuple[float, float, float, bool]:
    """Project 3D world point `(x, y, z)` into pixel `(u, v, depth, in_bounds)`."""
    cam = _camera_from_spec(camera) if isinstance(camera, CameraSpec) else camera
    right, true_up, forward = cam.basis()
    rel = np.asarray(point_xyz, dtype=np.float64) - np.asarray(cam.pos_xyz, dtype=np.float64)
    z_depth = float(np.dot(rel, forward))
    if z_depth <= 1e-3:
        return float("nan"), float("nan"), z_depth, False
    f = cam.focal_px()
    cx = 0.5 * float(cam.width)
    cy = 0.5 * float(cam.height)
    u = cx + f * (float(np.dot(rel, right)) / z_depth)
    v = cy - f * (float(np.dot(rel, true_up)) / z_depth)
    in_bounds = (0.0 <= u < float(cam.width)) and (0.0 <= v < float(cam.height))
    return u, v, z_depth, in_bounds


def compute_view_angle_deg(
    uav_pos_xyz: Sequence[float],
    ugv_pos_xyz: Sequence[float],
    anchor_xyz: Sequence[float],
) -> float:
    """Angle in degrees between UAV->anchor and UGV->anchor viewing rays (`0..180`)."""
    a = np.asarray(anchor_xyz, dtype=np.float64)
    v1 = a - np.asarray(uav_pos_xyz, dtype=np.float64)
    v2 = a - np.asarray(ugv_pos_xyz, dtype=np.float64)
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_theta = float(np.clip(np.dot(v1 / n1, v2 / n2), -1.0, 1.0))
    return float(math.degrees(math.acos(cos_theta)))


def _uv_in_image_bounds(uv: Tuple[float, float], height: int, width: int) -> bool:
    u, v = float(uv[0]), float(uv[1])
    return math.isfinite(u) and math.isfinite(v) and (0.0 <= u < float(width)) and (0.0 <= v < float(height))


def _crop_patch_centered(
    image: np.ndarray,
    center_uv: Tuple[float, float],
    patch_hw: Tuple[int, int],
) -> np.ndarray:
    """Crop `(ph, pw)` or `(ph, pw, C)` patch around an IN-BOUNDS `(u, v)` with border padding."""
    ph, pw = int(patch_hw[0]), int(patch_hw[1])
    h, w = image.shape[:2]
    if not _uv_in_image_bounds(center_uv, h, w):
        raise ValueError(f"Center UV {center_uv} is outside image bounds {(w, h)}")
    cx = int(round(float(center_uv[0])))
    cy = int(round(float(center_uv[1])))
    cx = max(0, min(w - 1, cx))
    cy = max(0, min(h - 1, cy))
    y0 = cy - ph // 2
    x0 = cx - pw // 2
    y1 = y0 + ph
    x1 = x0 + pw

    pad_top = max(0, -y0)
    pad_left = max(0, -x0)
    pad_bot = max(0, y1 - h)
    pad_right = max(0, x1 - w)

    sub = image[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)]
    if pad_top or pad_bot or pad_left or pad_right:
        pad_width: Tuple[Tuple[int, int], ...] = ((pad_top, pad_bot), (pad_left, pad_right))
        if image.ndim == 3:
            pad_width = pad_width + ((0, 0),)
        sub = np.pad(sub, pad_width, mode="edge")
    return sub[:ph, :pw].copy()


def _infer_lwir_encoding_from_path(path: Optional[Path]) -> str:
    if path is None:
        return "auto"
    name = path.name.lower()
    # Blender v2+ emits centikelvin uint16 to uav_nadir_lwir_raw16.png; legacy linear raw16 requires explicit metadata
    if name in ("uav_nadir_lwir_raw16.png", "blender_uav_nadir_lwir_raw16.png"):
        return "centikelvin_uint16"
    if "16bit" in name or "centikelvin" in name or "ck" in name:
        return "centikelvin"
    return "auto"


def _probe_image_wh(path: Path, size_cache: Dict[Path, Optional[Tuple[int, int]]]) -> Optional[Tuple[int, int]]:
    """Decode image once (catching truncated/corrupt files) and cache `(width, height)` or `None`."""
    res = path.resolve()
    if res not in size_cache:
        if not res.is_file():
            size_cache[res] = None
            return None
        try:
            with Image.open(res) as im:
                im.load()  # Full decode catches truncated/corrupt payloads
                size_cache[res] = (int(im.size[0]), int(im.size[1]))
        except Exception:
            size_cache[res] = None
    return size_cache[res]


_GLOBAL_IMAGE_WH_CACHE: Dict[Path, Optional[Tuple[int, int]]] = {}


def _is_within_dir(path: Path, root: Path) -> bool:
    try:
        return str(path.resolve()) == str(root.resolve()) or root.resolve() in path.resolve().parents
    except Exception:
        return False


@dataclass
class CrossViewPatchSample:
    """Unified paired UAV<->UGV patch sample metadata, validity masks & lazy image paths/arrays."""

    sample_id: str
    site_id: str
    run_id: str
    embodiment_id: str
    frame_idx: int
    timestamp_s: float
    zone_id: str
    oracle_semantic: str
    anchor_xyz: Tuple[float, float, float]
    anchor_radius_m: float
    # Latent physical ground-truth targets (RAW units; None means unannotated/masked out)
    surface_mu: Optional[float]
    thermal_temp_c: Optional[float]
    bending_stiffness: Optional[float]  # Raw N/m (NOT log1p)
    moisture_fraction: Optional[float]
    hazard_label: Optional[int]
    # Cross-view geometry metadata
    altitude_m: float
    view_angle_deg: float
    uav_rgb_uv: Tuple[float, float]
    uav_lwir_uv: Tuple[float, float]
    ugv_fpv_uv: Tuple[float, float]
    uav_visible: bool
    ugv_visible: bool
    # Continuous slip risk [0, 1] (distinct from binary hazard_label)
    slip_risk: Optional[float] = None
    # Granular per-modality visibility & geometry calibration validity
    uav_rgb_visible: Optional[bool] = None
    uav_lwir_visible: Optional[bool] = None
    geometry_valid: bool = True
    # Explicit per-target validity mask for [mu, stiffness, moisture, slip_risk]
    phys_target_mask: Optional[Tuple[bool, bool, bool, bool]] = None
    # Explicit LWIR source encoding ("centikelvin", "blender_linear_raw16", etc.)
    uav_lwir_encoding: str = "auto"
    # Shared cross-view correspondence ID across modalities of the same anchor/frame
    patch_pair_id: str = ""
    # Optional file paths or in-memory arrays (lazy loaded on access)
    uav_rgb_path: Optional[Path] = None
    uav_lwir_path: Optional[Path] = None
    ugv_fpv_rgb_path: Optional[Path] = None
    uav_rgb_array: Optional[np.ndarray] = None
    uav_lwir_array: Optional[np.ndarray] = None
    ugv_fpv_rgb_array: Optional[np.ndarray] = None
    # Separate per-modality camera calibrations
    uav_camera: Optional[CameraExtrinsicsIntrinsics] = None
    uav_lwir_camera: Optional[CameraExtrinsicsIntrinsics] = None
    ugv_camera: Optional[CameraExtrinsicsIntrinsics] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.uav_rgb_visible is None:
            self.uav_rgb_visible = bool(self.uav_visible)
        else:
            self.uav_rgb_visible = bool(self.uav_rgb_visible)

        if self.uav_lwir_visible is None:
            self.uav_lwir_visible = bool(self.uav_visible)
        else:
            self.uav_lwir_visible = bool(self.uav_lwir_visible)

        self.ugv_visible = bool(self.ugv_visible)
        self.uav_visible = bool(self.uav_rgb_visible and self.uav_lwir_visible)

        # Normalize optional physical targets and compute per-target validity mask
        self.surface_mu = _parse_optional_float(self.surface_mu)
        self.thermal_temp_c = _parse_optional_float(self.thermal_temp_c)
        self.bending_stiffness = _parse_optional_float(self.bending_stiffness)
        self.moisture_fraction = _parse_optional_float(self.moisture_fraction)
        self.slip_risk = _parse_optional_float(self.slip_risk)
        self.hazard_label = _parse_optional_int(self.hazard_label)

        inferred_mask = (
            self.surface_mu is not None,
            self.bending_stiffness is not None,
            self.moisture_fraction is not None,
            self.slip_risk is not None,
        )
        if self.phys_target_mask is None:
            self.phys_target_mask = inferred_mask
        else:
            self.phys_target_mask = tuple(bool(a and b) for a, b in zip(self.phys_target_mask, inferred_mask))  # type: ignore[assignment]

        if not self.patch_pair_id:
            anchor_tag = str(self.extra.get("anchor_id") or self.zone_id or self.sample_id)
            self.patch_pair_id = f"{self.site_id}__{self.run_id}__{self.embodiment_id}__f{self.frame_idx:05d}__{anchor_tag}"

        if self.uav_lwir_encoding == "auto" and self.uav_lwir_path is not None:
            self.uav_lwir_encoding = _infer_lwir_encoding_from_path(self.uav_lwir_path)

    @property
    def group_key(self) -> Tuple[str, str, str]:
        return (self.site_id, self.run_id, self.embodiment_id)

    @property
    def uav_rgb_camera(self) -> Optional[CameraExtrinsicsIntrinsics]:
        return self.uav_camera

    def camera_for_modality(self, modality: str) -> Optional[CameraExtrinsicsIntrinsics]:
        key = _normalize_modality_key(modality)
        if key == "uav_rgb":
            return self.uav_camera
        if key == "uav_lwir":
            return self.uav_lwir_camera
        return self.ugv_camera

    def uv_for_modality(self, modality: str) -> Tuple[float, float]:
        key = _normalize_modality_key(modality)
        if key == "uav_rgb":
            return self.uav_rgb_uv
        if key == "uav_lwir":
            return self.uav_lwir_uv
        return self.ugv_fpv_uv

    def has_modality_media(self, modality: str) -> bool:
        key = _normalize_modality_key(modality)
        if key == "uav_rgb":
            return self.uav_rgb_array is not None or (self.uav_rgb_path is not None and self.uav_rgb_path.is_file())
        if key == "uav_lwir":
            return self.uav_lwir_array is not None or (self.uav_lwir_path is not None and self.uav_lwir_path.is_file())
        return self.ugv_fpv_rgb_array is not None or (
            self.ugv_fpv_rgb_path is not None and self.ugv_fpv_rgb_path.is_file()
        )

    def is_modality_valid(
        self,
        modality: str,
        require_media: bool = True,
        decoded_image: Optional[np.ndarray] = None,
        size_cache: Optional[Dict[Path, Optional[Tuple[int, int]]]] = None,
    ) -> bool:
        """Single unified validity check for both cropping and descriptor export.

        Verifies calibrated 3D anchor geometry, modality visibility, actual decoded media
        dimensions (and calibration-vs-media dimension match when camera is attached),
        and strictly in-bounds UV against actual media bounds.
        """
        if not self.geometry_valid:
            return False
        if not all(math.isfinite(float(v)) for v in self.anchor_xyz):
            return False
        key = _normalize_modality_key(modality)
        if key == "uav_rgb":
            vis = bool(self.uav_rgb_visible)
            uv = self.uav_rgb_uv
            cam = self.uav_camera
            arr = decoded_image if decoded_image is not None else self.uav_rgb_array
            path = self.uav_rgb_path
        elif key == "uav_lwir":
            vis = bool(self.uav_lwir_visible)
            uv = self.uav_lwir_uv
            cam = self.uav_lwir_camera
            arr = decoded_image if decoded_image is not None else self.uav_lwir_array
            path = self.uav_lwir_path
        else:
            vis = bool(self.ugv_visible)
            uv = self.ugv_fpv_uv
            cam = self.ugv_camera
            arr = decoded_image if decoded_image is not None else self.ugv_fpv_rgb_array
            path = self.ugv_fpv_rgb_path

        if not vis:
            return False
        if not (math.isfinite(float(uv[0])) and math.isfinite(float(uv[1]))):
            return False
        if float(uv[0]) < 0.0 or float(uv[1]) < 0.0:
            return False

        media_wh: Optional[Tuple[int, int]] = None
        if arr is not None:
            media_wh = (int(arr.shape[1]), int(arr.shape[0]))
        elif path is not None:
            cache = size_cache if size_cache is not None else _GLOBAL_IMAGE_WH_CACHE
            media_wh = _probe_image_wh(path, cache)

        if require_media and media_wh is None:
            return False

        if media_wh is not None:
            img_w, img_h = media_wh
            if cam is not None and (cam.width != img_w or cam.height != img_h):
                return False
            if not _uv_in_image_bounds(uv, img_h, img_w):
                return False
        elif cam is not None:
            if not _uv_in_image_bounds(uv, cam.height, cam.width):
                return False
        return True

    def source_media_keys(self) -> List[str]:
        """Canonical source frame provenance keys (file paths, array content fingerprints, or explicit IDs)."""
        keys: List[str] = []
        for tag, path, arr in (
            ("uav_rgb", self.uav_rgb_path, self.uav_rgb_array),
            ("uav_lwir", self.uav_lwir_path, self.uav_lwir_array),
            ("ugv_fpv_rgb", self.ugv_fpv_rgb_path, self.ugv_fpv_rgb_array),
        ):
            if path is not None:
                keys.append(f"{tag}:{path.resolve()}")
            elif arr is not None:
                digest = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:24]
                keys.append(f"{tag}_array:{arr.shape}:{arr.dtype.str}:{digest}")
        src_id = self.extra.get("source_frame_id")
        if src_id is not None:
            keys.append(f"source_frame_id:{src_id}")
        return keys

    def latent_phys_vector(self) -> np.ndarray:
        """Canonical 4-D latent physical target in RAW units `[mu, stiffness_N_per_m, moisture, slip_risk]`.

        Unannotated targets are encoded as `0.0` and MUST be masked out via `latent_phys_mask()`.
        Binary `hazard_label` is never substituted for continuous `slip_risk`.
        """
        return np.array(
            [
                float(self.surface_mu) if self.surface_mu is not None else 0.0,
                float(self.bending_stiffness) if self.bending_stiffness is not None else 0.0,
                float(self.moisture_fraction) if self.moisture_fraction is not None else 0.0,
                float(self.slip_risk) if self.slip_risk is not None else 0.0,
            ],
            dtype=np.float32,
        )

    def latent_phys_mask(self) -> np.ndarray:
        """Boolean validity mask `(4,)` corresponding to `[mu, stiffness, moisture, slip_risk]`."""
        assert self.phys_target_mask is not None
        return np.array(self.phys_target_mask, dtype=bool)


def _load_image_cached(path: Optional[Path], cache: Dict[Path, np.ndarray]) -> Optional[np.ndarray]:
    if path is None or not path.is_file():
        return None
    if path not in cache:
        with Image.open(path) as im:
            cache[path] = np.asarray(im)
    return cache[path]


class CrossViewPatchDataset(Dataset):
    """PyTorch Dataset returning paired UAV RGB/LWIR <-> UGV FPV RGB crops, validity flags & raw targets."""

    def __init__(
        self,
        samples: Sequence[CrossViewPatchSample],
        patch_size_hw: Tuple[int, int] = (128, 128),
        crop_around_anchor: bool = True,
        return_tensors: bool = False,
        cache_full_images: bool = True,
        require_modalities: Optional[Sequence[str]] = None,
    ) -> None:
        all_samples = list(samples)
        if require_modalities:
            req = [_normalize_modality_key(m) for m in require_modalities]
            self.samples: List[CrossViewPatchSample] = [
                s for s in all_samples if all(s.is_modality_valid(m, require_media=True) for m in req)
            ]
        else:
            self.samples = all_samples
        self.patch_size_hw = (int(patch_size_hw[0]), int(patch_size_hw[1]))
        self.crop_around_anchor = crop_around_anchor
        self.return_tensors = return_tensors
        self.cache_full_images = cache_full_images
        self._img_cache: Dict[Path, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def clear_cache(self) -> None:
        self._img_cache.clear()

    def _get_array(self, arr: Optional[np.ndarray], path: Optional[Path]) -> Optional[np.ndarray]:
        if arr is not None:
            return arr
        if self.cache_full_images:
            return _load_image_cached(path, self._img_cache)
        if path is not None and path.is_file():
            with Image.open(path) as im:
                return np.asarray(im)
        return None

    def _extract_view(
        self,
        sample: CrossViewPatchSample,
        modality: str,
        full_img: Optional[np.ndarray],
        empty_shape: Tuple[int, ...],
        empty_dtype: Any,
    ) -> Tuple[np.ndarray, bool]:
        if full_img is None or not sample.is_modality_valid(modality, require_media=True, decoded_image=full_img):
            return np.zeros(empty_shape, dtype=empty_dtype), False
        uv = sample.uv_for_modality(modality)
        if self.crop_around_anchor:
            return _crop_patch_centered(full_img, uv, self.patch_size_hw), True
        return full_img, True

    def __getitem__(self, index: int) -> Dict[str, Any]:
        s = self.samples[index]
        uav_rgb_full = self._get_array(s.uav_rgb_array, s.uav_rgb_path)
        uav_lwir_full = self._get_array(s.uav_lwir_array, s.uav_lwir_path)
        ugv_rgb_full = self._get_array(s.ugv_fpv_rgb_array, s.ugv_fpv_rgb_path)

        ph, pw = self.patch_size_hw
        uav_rgb, uav_rgb_valid = self._extract_view(s, "uav_rgb", uav_rgb_full, (ph, pw, 3), np.uint8)
        uav_lwir, uav_lwir_valid = self._extract_view(s, "uav_lwir", uav_lwir_full, (ph, pw), np.uint16)
        ugv_rgb, ugv_rgb_valid = self._extract_view(s, "ugv_fpv_rgb", ugv_rgb_full, (ph, pw, 3), np.uint8)

        anchor_arr = np.array(s.anchor_xyz, dtype=np.float32)
        phys_vec = s.latent_phys_vector()
        phys_mask = s.latent_phys_mask()
        if self.return_tensors:
            uav_rgb_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(uav_rgb)
            uav_lwir_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(uav_lwir.astype(np.float32))
            ugv_rgb_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(ugv_rgb)
            anchor_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(anchor_arr)
            phys_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(phys_vec)
            phys_mask_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(phys_mask)
        else:
            uav_rgb_out = uav_rgb
            uav_lwir_out = uav_lwir
            ugv_rgb_out = ugv_rgb
            anchor_out = anchor_arr
            phys_out = phys_vec
            phys_mask_out = phys_mask

        # Always emit collatable numeric placeholders alongside explicit validity flags (never None)
        return {
            "sample_id": s.sample_id,
            "patch_pair_id": s.patch_pair_id,
            "site_id": s.site_id,
            "run_id": s.run_id,
            "embodiment_id": s.embodiment_id,
            "frame_idx": s.frame_idx,
            "zone_id": s.zone_id,
            "oracle_semantic": s.oracle_semantic,
            "anchor_xyz": anchor_out,
            "anchor_radius_m": float(s.anchor_radius_m),
            "surface_mu": float(s.surface_mu) if s.surface_mu is not None else 0.0,
            "surface_mu_valid": s.surface_mu is not None,
            "thermal_temp_c": float(s.thermal_temp_c) if s.thermal_temp_c is not None else 0.0,
            "thermal_temp_c_valid": s.thermal_temp_c is not None,
            "bending_stiffness": float(s.bending_stiffness) if s.bending_stiffness is not None else 0.0,
            "bending_stiffness_valid": s.bending_stiffness is not None,
            "moisture_fraction": float(s.moisture_fraction) if s.moisture_fraction is not None else 0.0,
            "moisture_fraction_valid": s.moisture_fraction is not None,
            "slip_risk": float(s.slip_risk) if s.slip_risk is not None else 0.0,
            "slip_risk_valid": s.slip_risk is not None,
            "hazard_label": int(s.hazard_label) if s.hazard_label is not None else -1,
            "hazard_label_valid": s.hazard_label is not None,
            "latent_phys_targets": phys_out,
            "latent_phys_mask": phys_mask_out,
            "altitude_m": float(s.altitude_m),
            "view_angle_deg": float(s.view_angle_deg),
            "geometry_valid": bool(s.geometry_valid),
            "uav_rgb_visible": bool(s.uav_rgb_visible),
            "uav_lwir_visible": bool(s.uav_lwir_visible),
            "uav_visible": bool(s.uav_visible),
            "ugv_visible": bool(s.ugv_visible),
            "uav_rgb_valid": bool(uav_rgb_valid),
            "uav_lwir_valid": bool(uav_lwir_valid),
            "ugv_fpv_rgb_valid": bool(ugv_rgb_valid),
            "uav_lwir_encoding": s.uav_lwir_encoding,
            "uav_rgb": uav_rgb_out,
            "uav_lwir": uav_lwir_out,
            "ugv_fpv_rgb": ugv_rgb_out,
        }


def samples_to_alignment_batch(
    samples: Sequence[CrossViewPatchSample],
    region_feats: Union[np.ndarray, torch.Tensor],
    modality: str,
    as_torch: bool = False,
    drop_invalid: bool = True,
    require_media: bool = True,
    roi_crops: Optional[Union[np.ndarray, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Package valid samples + extracted region descriptors into the `u_physreuse/alignment` schema.

    Excludes missing / out-of-view / uncalibrated observations for `modality` before export
    (or raises `ValueError` when `drop_invalid=False`).
    """
    mod_key = _normalize_modality_key(modality)
    feats = (
        region_feats.detach().cpu().numpy().astype(np.float32)
        if isinstance(region_feats, torch.Tensor)
        else np.asarray(region_feats, dtype=np.float32)
    )
    if feats.ndim == 1 and len(samples) == 0:
        feats = feats.reshape(0, feats.shape[0])
    if feats.ndim != 2:
        raise ValueError(f"region_feats must be 2D (N, D), got shape {feats.shape}")
    if len(samples) != len(feats):
        raise ValueError(f"Sample count ({len(samples)}) != feature count ({len(feats)})")

    crops_np: Optional[np.ndarray] = None
    if roi_crops is not None:
        crops_np = roi_crops.detach().cpu().numpy() if isinstance(roi_crops, torch.Tensor) else np.asarray(roi_crops)
        if len(crops_np) != len(samples):
            raise ValueError(f"roi_crops count ({len(crops_np)}) != sample count ({len(samples)})")

    valid_indices: List[int] = []
    for idx, s in enumerate(samples):
        if s.is_modality_valid(mod_key, require_media=require_media):
            valid_indices.append(idx)
        elif not drop_invalid:
            raise ValueError(
                f"Sample '{s.sample_id}' is invalid/out-of-view/missing media for modality '{modality}'."
            )

    valid_samples = [samples[i] for i in valid_indices]
    feat_dim = feats.shape[1]
    feats_valid = feats[valid_indices] if valid_indices else np.zeros((0, feat_dim), dtype=np.float32)
    n = len(valid_samples)

    if n == 0:
        anchor_xyz = np.zeros((0, 3), dtype=np.float32)
        anchor_radius = np.zeros((0,), dtype=np.float32)
        phys_targets = np.zeros((0, 4), dtype=np.float32)
        phys_mask = np.zeros((0, 4), dtype=bool)
        view_angle = np.zeros((0,), dtype=np.float32)
        altitude = np.zeros((0,), dtype=np.float32)
        hazard_label = np.zeros((0,), dtype=np.int64)
        hazard_mask = np.zeros((0,), dtype=bool)
    else:
        anchor_xyz = np.array([s.anchor_xyz for s in valid_samples], dtype=np.float32).reshape(n, 3)
        anchor_radius = np.array([float(s.anchor_radius_m) for s in valid_samples], dtype=np.float32)
        phys_targets = np.stack([s.latent_phys_vector() for s in valid_samples], axis=0)
        phys_mask = np.stack([s.latent_phys_mask() for s in valid_samples], axis=0)
        view_angle = np.array([float(s.view_angle_deg) for s in valid_samples], dtype=np.float32)
        altitude = np.array([float(s.altitude_m) for s in valid_samples], dtype=np.float32)
        hazard_label = np.array(
            [int(s.hazard_label) if s.hazard_label is not None else -1 for s in valid_samples], dtype=np.int64
        )
        hazard_mask = np.array([s.hazard_label is not None for s in valid_samples], dtype=bool)

    if as_torch:
        anchor_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(anchor_xyz)
        radius_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(anchor_radius)
        feat_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(feats_valid)
        phys_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(phys_targets)
        phys_mask_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(phys_mask)
        view_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(view_angle)
        alt_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(altitude)
        hazard_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(hazard_label)
        hazard_mask_out: Union[np.ndarray, torch.Tensor] = torch.from_numpy(hazard_mask)
    else:
        anchor_out = anchor_xyz
        radius_out = anchor_radius
        feat_out = feats_valid
        phys_out = phys_targets
        phys_mask_out = phys_mask
        view_out = view_angle
        alt_out = altitude
        hazard_out = hazard_label
        hazard_mask_out = hazard_mask

    out: Dict[str, Any] = {
        "anchor_xyz": anchor_out,
        "anchor_radius": radius_out,
        "region_feat": feat_out,
        "modality": [modality] * n,
        "oracle_semantic": [s.oracle_semantic for s in valid_samples],
        "latent_phys_targets": phys_out,
        "latent_phys_mask": phys_mask_out,
        "patch_pair_id": [s.patch_pair_id for s in valid_samples],
        "sample_id": [s.sample_id for s in valid_samples],
        "hazard_label": hazard_out,
        "hazard_label_mask": hazard_mask_out,
        "view_angle_deg": view_out,
        "altitude_m": alt_out,
        "run_id": [s.run_id for s in valid_samples],
        "site_id": [s.site_id for s in valid_samples],
        "embodiment_id": [s.embodiment_id for s in valid_samples],
    }
    if mod_key == "uav_lwir":
        out["uav_lwir_encoding"] = [s.uav_lwir_encoding for s in valid_samples]
    if crops_np is not None:
        crops_valid = crops_np[valid_indices] if valid_indices else np.zeros((0,) + crops_np.shape[1:], dtype=crops_np.dtype)
        out["roi_crop"] = torch.from_numpy(crops_valid) if as_torch else crops_valid
    return out


# ---------------------------------------------------------------------------
# Synthetic 4-Trap MuJoCo/Blender Scene Adapter
# ---------------------------------------------------------------------------

class SyntheticTrapAdapter:
    """Loads paired UAV RGB/LWIR <-> UGV FPV RGB patches from `UniversalSceneSpec` & renders."""

    def __init__(
        self,
        scene_json_path: Union[str, Path] = DEFAULT_SCENE_JSON,
        renders_dir: Optional[Union[str, Path]] = DEFAULT_RENDERS_DIR,
    ) -> None:
        self.scene_json_path = Path(scene_json_path)
        self.renders_dir = Path(renders_dir) if renders_dir is not None else None
        self.scene: UniversalSceneSpec = UniversalSceneSpec.load_json(self.scene_json_path)
        self.zone_by_id: Dict[str, TrapZoneSpec] = {z.zone_id: z for z in self.scene.trap_zones}
        self.cam_by_id: Dict[str, CameraSpec] = {c.camera_id: c for c in self.scene.cameras}

    def _resolve_render_paths(
        self,
        render_dir: Path,
    ) -> Tuple[Optional[Path], Optional[Path], Optional[Path], str]:
        """Resolve RGB/LWIR/UGV render files and explicit LWIR source encoding."""
        uav_rgb_p: Optional[Path] = None
        uav_lwir_p: Optional[Path] = None
        ugv_rgb_p: Optional[Path] = None
        lwir_encoding = "auto"

        # Prefer render_metrics.json if present, strictly resolving outputs INSIDE render_dir first
        render_dir_res = render_dir.resolve()
        metrics_file = render_dir / "render_metrics.json"
        if metrics_file.is_file():
            try:
                meta = json.loads(metrics_file.read_text(encoding="utf-8"))
                outputs = meta.get("outputs", {}) if isinstance(meta, dict) else {}
                for key, attr in (
                    ("uav_nadir_rgb", "uav_rgb"),
                    ("uav_nadir_lwir", "uav_lwir"),
                    ("ugv_fpv_rgb", "ugv_rgb"),
                ):
                    raw_p = outputs.get(key)
                    if not raw_p:
                        continue
                    raw_path = Path(raw_p)
                    cand: Optional[Path] = None
                    # Resolve strictly inside render_dir (reject stale absolute/external paths from copied episodes)
                    if not raw_path.is_absolute():
                        rel_cand = (render_dir / raw_path).resolve()
                        if _is_within_dir(rel_cand, render_dir_res) and rel_cand.is_file():
                            cand = rel_cand
                    else:
                        if _is_within_dir(raw_path, render_dir_res) and raw_path.is_file():
                            cand = raw_path.resolve()
                        else:
                            local_cand = (render_dir / raw_path.name).resolve()
                            if _is_within_dir(local_cand, render_dir_res) and local_cand.is_file():
                                cand = local_cand
                    if cand is not None:
                        if attr == "uav_rgb":
                            uav_rgb_p = cand
                        elif attr == "uav_lwir":
                            uav_lwir_p = cand
                        else:
                            ugv_rgb_p = cand
                if isinstance(meta, dict) and meta.get("lwir_encoding"):
                    lwir_encoding = str(meta["lwir_encoding"])
            except Exception:
                pass

        uav_rgb_candidates = ("blender_uav_nadir_rgb.png", "mujoco_uav_nadir_rgb.png", "uav_nadir_rgb.png", "uav_rgb.png")
        uav_lwir_candidates = (
            "blender_uav_nadir_lwir_raw16.png",
            "uav_nadir_lwir_raw16.png",
            "blender_uav_nadir_lwir_16bit.png",
            "uav_nadir_lwir_16bit.png",
            "uav_lwir_16bit.png",
            "uav_lwir.png",
        )
        ugv_rgb_candidates = ("blender_ugv_fpv_rgb.png", "mujoco_ugv_fpv_rgb.png", "ugv_fpv_rgb.png", "ugv_rgb.png")

        def pick(cands: Tuple[str, ...]) -> Optional[Path]:
            for name in cands:
                p = render_dir / name
                if p.is_file():
                    return p
            return None

        if uav_rgb_p is None:
            uav_rgb_p = pick(uav_rgb_candidates)
        if uav_lwir_p is None:
            uav_lwir_p = pick(uav_lwir_candidates)
        if ugv_rgb_p is None:
            ugv_rgb_p = pick(ugv_rgb_candidates)

        if lwir_encoding == "auto" and uav_lwir_p is not None:
            lwir_encoding = _infer_lwir_encoding_from_path(uav_lwir_p)

        return uav_rgb_p, uav_lwir_p, ugv_rgb_p, lwir_encoding

    def load_scene_anchor_samples(
        self,
        site_id: Optional[str] = None,
        run_id: str = "canonical_run_00",
        embodiment_id: str = "sc2i_agv_4wd4ws",
        frame_idx: int = 0,
        uav_altitude_override_m: Optional[float] = None,
        uav_rgb_camera_override: Optional[CameraSpec] = None,
        uav_lwir_camera_override: Optional[CameraSpec] = None,
        ugv_camera_override: Optional[CameraSpec] = None,
        render_dir: Optional[Union[str, Path]] = None,
        uav_rgb_path: Optional[Path] = None,
        uav_lwir_path: Optional[Path] = None,
        ugv_fpv_rgb_path: Optional[Path] = None,
        uav_lwir_encoding: Optional[str] = None,
        uav_rgb_array: Optional[np.ndarray] = None,
        uav_lwir_array: Optional[np.ndarray] = None,
        ugv_fpv_rgb_array: Optional[np.ndarray] = None,
        source_frame_id: Optional[str] = None,
    ) -> List[CrossViewPatchSample]:
        """Build paired samples for every 3D anchor in `UniversalSceneSpec`.

        Enforces calibration-to-render binding: camera overrides cannot silently attach
        stale default renders from `self.renders_dir`; pass matching per-frame `render_dir`,
        explicit paths/arrays, or initialize the adapter with `renders_dir=None`.
        """
        site = site_id or self.scene.scene_id
        base_uav_rgb = self.cam_by_id["uav_nadir_rgb"]
        base_uav_lwir = self.cam_by_id["uav_nadir_lwir"]
        base_ugv = self.cam_by_id["ugv_fpv_rgb"]

        cam_uav_rgb_spec = uav_rgb_camera_override or base_uav_rgb
        cam_uav_lwir_spec = uav_lwir_camera_override or base_uav_lwir
        cam_ugv_spec = ugv_camera_override or base_ugv

        if uav_altitude_override_m is not None:
            cam_uav_rgb_spec = CameraSpec(
                **{**cam_uav_rgb_spec.__dict__, "pos_xyz": (cam_uav_rgb_spec.pos_xyz[0], cam_uav_rgb_spec.pos_xyz[1], float(uav_altitude_override_m))}
            )
            cam_uav_lwir_spec = CameraSpec(
                **{**cam_uav_lwir_spec.__dict__, "pos_xyz": (cam_uav_lwir_spec.pos_xyz[0], cam_uav_lwir_spec.pos_xyz[1], float(uav_altitude_override_m))}
            )

        cam_uav_rgb = _camera_from_spec(cam_uav_rgb_spec)
        cam_uav_lwir = _camera_from_spec(cam_uav_lwir_spec)
        cam_ugv = _camera_from_spec(cam_ugv_spec)

        explicit_media = any(
            x is not None
            for x in (
                render_dir,
                uav_rgb_path,
                uav_lwir_path,
                ugv_fpv_rgb_path,
                uav_rgb_array,
                uav_lwir_array,
                ugv_fpv_rgb_array,
            )
        )
        cam_changed_from_canonical = not (
            _cameras_close(cam_uav_rgb, _camera_from_spec(base_uav_rgb))
            and _cameras_close(cam_uav_lwir, _camera_from_spec(base_uav_lwir))
            and _cameras_close(cam_ugv, _camera_from_spec(base_ugv))
        )

        resolved_uav_rgb: Optional[Path] = uav_rgb_path
        resolved_uav_lwir: Optional[Path] = uav_lwir_path
        resolved_ugv_rgb: Optional[Path] = ugv_fpv_rgb_path
        resolved_lwir_enc = uav_lwir_encoding or "auto"

        if render_dir is not None:
            rdir = Path(render_dir)
            if rdir.is_dir():
                p_rgb, p_lwir, p_ugv, enc = self._resolve_render_paths(rdir)
                resolved_uav_rgb = resolved_uav_rgb or p_rgb
                resolved_uav_lwir = resolved_uav_lwir or p_lwir
                resolved_ugv_rgb = resolved_ugv_rgb or p_ugv
                if resolved_lwir_enc == "auto":
                    resolved_lwir_enc = enc
        elif not explicit_media and self.renders_dir is not None and self.renders_dir.is_dir():
            if cam_changed_from_canonical:
                raise ValueError(
                    "Camera override does not match canonical render calibration in `self.renders_dir`. "
                    "Provide matching per-frame render paths/arrays (`render_dir`, `uav_rgb_path`, ...) "
                    "or construct SyntheticTrapAdapter(..., renders_dir=None)."
                )
            resolved_uav_rgb, resolved_uav_lwir, resolved_ugv_rgb, enc = self._resolve_render_paths(self.renders_dir)
            if resolved_lwir_enc == "auto":
                resolved_lwir_enc = enc

        if resolved_lwir_enc == "auto" and resolved_uav_lwir is not None:
            resolved_lwir_enc = _infer_lwir_encoding_from_path(resolved_uav_lwir)

        samples: List[CrossViewPatchSample] = []
        for anc in self.scene.anchors_3d:
            zone = self.zone_by_id.get(anc.zone_id)
            u_rgb, v_rgb, _, vis_uav_rgb = project_world_point_to_image(anc.anchor_xyz, cam_uav_rgb)
            u_lwir, v_lwir, _, vis_uav_lwir = project_world_point_to_image(anc.anchor_xyz, cam_uav_lwir)
            u_ugv, v_ugv, _, vis_ugv = project_world_point_to_image(anc.anchor_xyz, cam_ugv)
            view_angle = compute_view_angle_deg(cam_uav_rgb.pos_xyz, cam_ugv.pos_xyz, anc.anchor_xyz)

            stiffness: Optional[float] = float(zone.bending_stiffness_n_per_m) if zone is not None else None
            moisture: Optional[float] = float(zone.moisture_fraction) if zone is not None else None
            # Continuous slip_risk is not natively specified in UniversalSceneSpec; mask it unless explicitly present.
            slip_risk: Optional[float] = _parse_optional_float(getattr(zone, "slip_risk", None)) if zone is not None else None
            hazard = 1 if (anc.latent_class == "hazard" or (zone is not None and zone.is_hazardous_for_heavy_wheeled)) else 0

            extra_meta: Dict[str, Any] = {
                "trap_group": zone.trap_group if zone else "unknown",
                "anchor_id": anc.anchor_id,
            }
            if source_frame_id is not None:
                extra_meta["source_frame_id"] = source_frame_id

            samples.append(
                CrossViewPatchSample(
                    sample_id=f"{site}__{run_id}__{embodiment_id}__f{frame_idx:05d}__{anc.anchor_id}",
                    site_id=site,
                    run_id=run_id,
                    embodiment_id=embodiment_id,
                    frame_idx=frame_idx,
                    timestamp_s=float(frame_idx) * 0.2,
                    zone_id=anc.zone_id,
                    oracle_semantic=anc.oracle_semantic,
                    anchor_xyz=tuple(float(v) for v in anc.anchor_xyz),
                    anchor_radius_m=float(anc.radius_m),
                    surface_mu=float(anc.surface_mu),
                    thermal_temp_c=float(anc.thermal_temp_c),
                    bending_stiffness=stiffness,
                    moisture_fraction=moisture,
                    slip_risk=slip_risk,
                    hazard_label=hazard,
                    altitude_m=float(cam_uav_rgb.pos_xyz[2]),
                    view_angle_deg=view_angle,
                    uav_rgb_uv=(u_rgb, v_rgb),
                    uav_lwir_uv=(u_lwir, v_lwir),
                    ugv_fpv_uv=(u_ugv, v_ugv),
                    uav_visible=bool(vis_uav_rgb and vis_uav_lwir),
                    uav_rgb_visible=bool(vis_uav_rgb),
                    uav_lwir_visible=bool(vis_uav_lwir),
                    ugv_visible=bool(vis_ugv),
                    geometry_valid=True,
                    uav_lwir_encoding=resolved_lwir_enc,
                    patch_pair_id=f"{site}__{run_id}__{embodiment_id}__f{frame_idx:05d}__{anc.anchor_id}",
                    uav_rgb_path=resolved_uav_rgb,
                    uav_lwir_path=resolved_uav_lwir,
                    ugv_fpv_rgb_path=resolved_ugv_rgb,
                    uav_rgb_array=uav_rgb_array,
                    uav_lwir_array=uav_lwir_array,
                    ugv_fpv_rgb_array=ugv_fpv_rgb_array,
                    uav_camera=cam_uav_rgb,
                    uav_lwir_camera=cam_uav_lwir,
                    ugv_camera=cam_ugv,
                    extra=extra_meta,
                )
            )
        return samples

    @staticmethod
    def _build_cam_spec_override(
        rec: Dict[str, Any],
        prefix: str,
        base_cam: CameraSpec,
    ) -> Optional[CameraSpec]:
        nested = rec.get(f"{prefix}_camera")
        if isinstance(nested, dict):
            pos = _parse_vec3(nested.get("pos_xyz")) or base_cam.pos_xyz
            look = _parse_vec3(nested.get("lookat_xyz")) or base_cam.lookat_xyz
            up = _parse_vec3(nested.get("up_xyz")) or base_cam.up_xyz
            res = nested.get("resolution_wh") or base_cam.resolution_wh
            hfov = _parse_optional_float(nested.get("hfov_deg")) or base_cam.hfov_deg
            return CameraSpec(
                camera_id=base_cam.camera_id,
                role=base_cam.role,
                pos_xyz=pos,
                lookat_xyz=look,
                up_xyz=up,
                resolution_wh=(int(res[0]), int(res[1])),
                hfov_deg=float(hfov),
                modality=base_cam.modality,
            )
        pose = _parse_vec3(rec.get(f"{prefix}_cam_pos_xyz"))
        look = _parse_vec3(rec.get(f"{prefix}_cam_lookat_xyz"))
        if pose is not None and look is not None:
            up = _parse_vec3(rec.get(f"{prefix}_cam_up_xyz")) or base_cam.up_xyz
            hfov = _parse_optional_float(rec.get(f"{prefix}_cam_hfov_deg")) or base_cam.hfov_deg
            return CameraSpec(
                camera_id=base_cam.camera_id,
                role=base_cam.role,
                pos_xyz=pose,
                lookat_xyz=look,
                up_xyz=up,
                resolution_wh=base_cam.resolution_wh,
                hfov_deg=float(hfov),
                modality=base_cam.modality,
            )
        return None

    def load_episode_directory(self, episodes_root: Union[str, Path]) -> List[CrossViewPatchSample]:
        """Discover and load multi-site / multi-run / multi-embodiment rendered episodes.

        Supports BOTH `index.jsonl` and `manifest.json` via one unified loader, selecting
        strictly ONE index per episode directory (preferring `index.jsonl` if both exist).
        """
        root = Path(episodes_root)
        if not root.is_dir():
            return []

        episode_indices: Dict[Path, Path] = {}
        for cand in sorted(root.rglob("index.jsonl")):
            episode_indices[cand.parent] = cand
        for cand in sorted(root.rglob("manifest.json")):
            episode_indices.setdefault(cand.parent, cand)

        samples: List[CrossViewPatchSample] = []
        for ep_dir in sorted(episode_indices.keys()):
            index_file = episode_indices[ep_dir]
            rel_parts = ep_dir.relative_to(root).parts
            default_site_id = rel_parts[0] if len(rel_parts) >= 3 else self.scene.scene_id
            default_run_id = rel_parts[1] if len(rel_parts) >= 3 else ep_dir.name
            default_emb_id = rel_parts[2] if len(rel_parts) >= 3 else "sc2i_agv_4wd4ws"

            ep_meta: Dict[str, Any] = {}
            records: List[Dict[str, Any]] = []
            if index_file.name == "index.jsonl":
                for line in index_file.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        records.append(json.loads(line))
            else:
                parsed = json.loads(index_file.read_text(encoding="utf-8"))
                if isinstance(parsed, list):
                    records = [r for r in parsed if isinstance(r, dict)]
                elif isinstance(parsed, dict):
                    ep_meta = parsed
                    frames = parsed.get("frames", [])
                    if isinstance(frames, list):
                        records = [r for r in frames if isinstance(r, dict)]

            scene_override = ep_dir / str(ep_meta.get("scene_json", "scene.json"))
            adapter = (
                SyntheticTrapAdapter(scene_override, renders_dir=None)
                if scene_override.is_file()
                else SyntheticTrapAdapter(self.scene_json_path, renders_dir=None)
            )

            default_site_id = str(ep_meta.get("site_id", default_site_id))
            default_run_id = str(ep_meta.get("run_id", default_run_id))
            default_emb_id = str(ep_meta.get("embodiment_id", default_emb_id))
            default_lwir_enc = ep_meta.get("uav_lwir_encoding")

            for rec in records:
                fidx = int(rec.get("frame_idx", 0))
                uav_shared_cam = self._build_cam_spec_override(rec, "uav", adapter.cam_by_id["uav_nadir_rgb"])
                uav_rgb_cam = self._build_cam_spec_override(rec, "uav_rgb", adapter.cam_by_id["uav_nadir_rgb"])
                if uav_rgb_cam is None:
                    uav_rgb_cam = uav_shared_cam
                uav_lwir_cam = self._build_cam_spec_override(rec, "uav_lwir", adapter.cam_by_id["uav_nadir_lwir"])
                if uav_lwir_cam is None and uav_shared_cam is not None:
                    # Apply shared UAV pose while preserving LWIR intrinsics (resolution_wh, hfov_deg)
                    base_lwir = adapter.cam_by_id["uav_nadir_lwir"]
                    uav_lwir_cam = CameraSpec(
                        camera_id=base_lwir.camera_id,
                        role=base_lwir.role,
                        pos_xyz=uav_shared_cam.pos_xyz,
                        lookat_xyz=uav_shared_cam.lookat_xyz,
                        up_xyz=uav_shared_cam.up_xyz,
                        resolution_wh=base_lwir.resolution_wh,
                        hfov_deg=base_lwir.hfov_deg,
                        modality=base_lwir.modality,
                    )
                ugv_cam = self._build_cam_spec_override(rec, "ugv", adapter.cam_by_id["ugv_fpv_rgb"])

                uav_rgb_p = (ep_dir / rec["uav_rgb"]) if rec.get("uav_rgb") else None
                uav_lwir_p = (ep_dir / rec["uav_lwir"]) if rec.get("uav_lwir") else None
                ugv_rgb_p = (ep_dir / rec["ugv_fpv_rgb"]) if rec.get("ugv_fpv_rgb") else None
                frame_rdir = (ep_dir / rec["render_dir"]) if rec.get("render_dir") else None
                lwir_enc = rec.get("uav_lwir_encoding", default_lwir_enc)

                ep_samples = adapter.load_scene_anchor_samples(
                    site_id=str(rec.get("site_id", default_site_id)),
                    run_id=str(rec.get("run_id", default_run_id)),
                    embodiment_id=str(rec.get("embodiment_id", default_emb_id)),
                    frame_idx=fidx,
                    uav_altitude_override_m=_parse_optional_float(rec.get("uav_altitude_m")),
                    uav_rgb_camera_override=uav_rgb_cam,
                    uav_lwir_camera_override=uav_lwir_cam,
                    ugv_camera_override=ugv_cam,
                    render_dir=frame_rdir,
                    uav_rgb_path=uav_rgb_p,
                    uav_lwir_path=uav_lwir_p,
                    ugv_fpv_rgb_path=ugv_rgb_p,
                    uav_lwir_encoding=str(lwir_enc) if lwir_enc is not None else None,
                    source_frame_id=rec.get("source_frame_id"),
                )
                samples.extend(ep_samples)
        return samples


# ---------------------------------------------------------------------------
# Real-World Dataset Directory Adapters (GA3T / AGT-CV / Fortin)
# ---------------------------------------------------------------------------

@dataclass
class DatasetDiscoveryStatus:
    name: str
    status: str  # "ready" | "archives_only" | "missing"
    root_path: Optional[Path]
    num_sequences: int = 0
    num_loadable_pairs: int = 0
    notes: str = ""


def discover_real_datasets(
    extra_roots: Optional[Sequence[Union[str, Path]]] = None,
) -> Dict[str, DatasetDiscoveryStatus]:
    """Gracefully discover GA3T / AGT-CV / Fortin datasets across NAS and Google Drive.

    Readiness (`status == "ready"`) is strictly based on verified loadable cross-view pairs.
    """
    search_roots = [NAS_PUBLIC_DATA_ROOT, GDRIVE_DATA_ROOT]
    if extra_roots:
        search_roots.extend(Path(r) for r in extra_roots)

    specs = {
        "ga3t": ("ga3t", "AGT-CV", "agt_cv"),
        "fortin": ("fortin", "Fortin", "fortin_forest"),
    }
    results: Dict[str, DatasetDiscoveryStatus] = {}
    for key, dir_names in specs.items():
        candidate_dirs: List[Path] = []
        seen_dirs = set()
        for base in search_roots:
            if not base.exists():
                continue
            for dname in dir_names:
                cand = base / dname
                if cand.is_dir():
                    res_cand = cand.resolve()
                    if res_cand not in seen_dirs:
                        seen_dirs.add(res_cand)
                        candidate_dirs.append(cand)

        if not candidate_dirs:
            results[key] = DatasetDiscoveryStatus(
                name=key, status="missing", root_path=None, notes="Directory not found on NAS or Google Drive."
            )
            continue

        best_fallback: Optional[DatasetDiscoveryStatus] = None
        ready_status: Optional[DatasetDiscoveryStatus] = None
        for cand_dir in candidate_dirs:
            if key == "ga3t":
                adapter = GA3TAdapter(cand_dir)
                seqs = adapter.discover_sequences()
                pair_count = len(adapter.load_samples()) if seqs else 0
                if seqs and pair_count > 0:
                    ready_status = DatasetDiscoveryStatus(
                        name=key,
                        status="ready",
                        root_path=cand_dir,
                        num_sequences=len(seqs),
                        num_loadable_pairs=pair_count,
                        notes="Verified loadable calibrated cross-view pairs found.",
                    )
                    break
                has_archives = (cand_dir / "archives").is_dir() or (cand_dir / "download_ga3t.sh").is_file()
                st = "archives_only" if has_archives else "missing"
                cand_status = DatasetDiscoveryStatus(
                    name=key,
                    status=st,
                    root_path=cand_dir,
                    num_sequences=0,
                    num_loadable_pairs=0,
                    notes="GA3T root found, but no verified loadable cross-view pairs yet.",
                )
                if best_fallback is None or (best_fallback.status == "missing" and st == "archives_only"):
                    best_fallback = cand_status
            else:
                adapter_f = FortinAdapter(cand_dir)
                seqs_f = adapter_f.discover_sequences()
                pair_count_f = len(adapter_f.load_samples()) if seqs_f else 0
                if seqs_f and pair_count_f > 0:
                    ready_status = DatasetDiscoveryStatus(
                        name=key,
                        status="ready",
                        root_path=cand_dir,
                        num_sequences=len(seqs_f),
                        num_loadable_pairs=pair_count_f,
                        notes="Verified loadable Fortin pairs found.",
                    )
                    break
                if best_fallback is None:
                    best_fallback = DatasetDiscoveryStatus(
                        name=key,
                        status="missing",
                        root_path=cand_dir,
                        num_sequences=0,
                        num_loadable_pairs=0,
                        notes="Root exists but no verified loadable paired sequences found.",
                    )

        assert ready_status is not None or best_fallback is not None
        results[key] = ready_status if ready_status is not None else best_fallback
    return results


def _resolve_view_geometry(
    anchor_xyz: Tuple[float, float, float],
    img_path: Optional[Path],
    explicit_uv: Optional[Tuple[float, float]],
    camera: Optional[CameraExtrinsicsIntrinsics],
    size_cache: Dict[Path, Optional[Tuple[int, int]]],
) -> Tuple[Tuple[float, float], bool]:
    """Validate/compute in-bounds pixel UV for a real-dataset view without fabricating `(0, 0)`."""
    if img_path is None or not img_path.is_file():
        return (float("nan"), float("nan")), False
    img_wh = _probe_image_wh(img_path, size_cache)
    if img_wh is None:
        return (float("nan"), float("nan")), False
    img_w, img_h = img_wh
    if camera is not None and (camera.width != img_w or camera.height != img_h):
        return (float("nan"), float("nan")), False

    uv: Optional[Tuple[float, float]] = explicit_uv
    if uv is None and camera is not None:
        u, v, _depth, in_b = project_world_point_to_image(anchor_xyz, camera)
        if not in_b:
            return (float("nan"), float("nan")), False
        uv = (u, v)

    if uv is None:
        return (float("nan"), float("nan")), False
    if not _uv_in_image_bounds(uv, img_h, img_w):
        return (float("nan"), float("nan")), False
    return uv, True


def _validate_views_sync(
    view_timestamps: Sequence[Optional[float]],
    view_frame_ids: Sequence[Optional[str]],
    view_paths: Sequence[Optional[Path]],
    sync_verified_flag: bool,
    max_sync_delta_s: float,
) -> bool:
    """Validate pairwise capture synchronization across all participating views.

    Rejects conflicting timestamps (> max_sync_delta_s) or conflicting frame IDs,
    and requires positive sync evidence (timestamps, matching frame IDs, matching
    filename numeric/frame tokens, or explicit `sync_verified=True`).
    """
    ts_present = [float(t) for t in view_timestamps if t is not None and math.isfinite(float(t))]
    fid_present = [str(f).strip() for f in view_frame_ids if f is not None and str(f).strip()]
    n_views = len(view_paths)

    if len(ts_present) >= 2 and (max(ts_present) - min(ts_present)) > max_sync_delta_s:
        return False
    if len(fid_present) >= 2 and len(set(fid_present)) > 1:
        return False

    if len(ts_present) == n_views and n_views >= 2:
        return True
    if len(fid_present) == n_views and n_views >= 2:
        return True
    if sync_verified_flag:
        return True

    # Fallback: check matching numeric timestamp/frame tokens parsed from all participating filenames
    stem_nums = [_parse_timestamp_from_stem(p.stem) for p in view_paths if p is not None]
    if len(stem_nums) == n_views and n_views >= 2 and all(v is not None for v in stem_nums):
        vals = [float(v) for v in stem_nums if v is not None]
        if (max(vals) - min(vals)) <= max_sync_delta_s:
            return True
    return False


def _parse_timestamp_from_stem(stem: str) -> Optional[float]:
    """Parse numeric frame/timestamp token from image filename stem (e.g. '1700000001.250' or 'frame_00012')."""
    s = stem.strip()
    try:
        return float(s)
    except ValueError:
        pass
    parts = s.replace("-", "_").split("_")
    for tok in reversed(parts):
        try:
            return float(tok)
        except ValueError:
            continue
    return None


class GA3TAdapter:
    """Adapter for GA3T / AGT-CV (2026) UAV RGB/LWIR <-> Clearpath Husky UGV sequences.

    Strictly validates 3D anchor geometry, timestamp/frame correspondence, and calibrated UVs;
    never fabricates `(0,0,0)` anchors, `(0,0)` UVs, or unannotated physics targets.
    """

    DEFAULT_ROOTS = (
        NAS_PUBLIC_DATA_ROOT / "ga3t",
        NAS_PUBLIC_DATA_ROOT / "agt_cv",
        GDRIVE_DATA_ROOT / "ga3t",
        GDRIVE_DATA_ROOT / "agt_cv",
    )

    def __init__(self, root_dir: Optional[Union[str, Path]] = None, max_sync_delta_s: float = 0.05) -> None:
        if root_dir is not None:
            self.root_dir: Optional[Path] = Path(root_dir)
        else:
            self.root_dir = next((p for p in self.DEFAULT_ROOTS if p.is_dir()), None)
        self.max_sync_delta_s = float(max_sync_delta_s)
        self.tf_extrinsics = self._parse_tf_note()

    def _parse_tf_note(self) -> Dict[str, Tuple[float, float, float]]:
        tf_map: Dict[str, Tuple[float, float, float]] = {
            "velodyne": (0.40, 0.00, 0.50),
            "zed": (0.40, 0.00, 0.40),
        }
        if self.root_dir is None:
            return tf_map
        tf_file = self.root_dir / "tf_note.txt"
        if tf_file.is_file():
            for line in tf_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.strip().split()
                if "velodyne" in line and len(parts) >= 6:
                    try:
                        tf_map["velodyne"] = (float(parts[-4]), float(parts[-3]), float(parts[-2]))
                    except ValueError:
                        pass
                elif "zed" in line and len(parts) >= 6:
                    try:
                        tf_map["zed"] = (float(parts[-4]), float(parts[-3]), float(parts[-2]))
                    except ValueError:
                        pass
        return tf_map

    def _load_seq_calibration(self, seq_dir: Path) -> Dict[str, CameraExtrinsicsIntrinsics]:
        calib_path = seq_dir / "calibration.json"
        if not calib_path.is_file():
            return {}
        try:
            raw = json.loads(calib_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
        if not isinstance(raw, dict):
            return {}
        cams: Dict[str, CameraExtrinsicsIntrinsics] = {}
        for key in ("uav_rgb", "uav_lwir", "ugv_fpv_rgb"):
            if isinstance(raw.get(key), dict):
                c = _camera_from_dict(raw[key])
                if c is not None:
                    cams[key] = c
        return cams

    def _load_sequence_samples(
        self,
        seq_dir: Path,
        site_id: str,
        embodiment_id: str,
        size_cache: Dict[Path, Optional[Tuple[int, int]]],
    ) -> List[CrossViewPatchSample]:
        run_id = seq_dir.name
        seq_cams = self._load_seq_calibration(seq_dir)
        samples: List[CrossViewPatchSample] = []

        pairs_file = seq_dir / "pairs.jsonl"
        if pairs_file.is_file():
            for row_idx, line in enumerate(pairs_file.read_text(encoding="utf-8").splitlines()):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                anc = _parse_vec3(rec.get("anchor_xyz"))
                if anc is None:
                    continue

                cam_uav_rgb = (
                    _camera_from_dict(rec["uav_rgb_camera"]) if isinstance(rec.get("uav_rgb_camera"), dict) else seq_cams.get("uav_rgb")
                )
                cam_uav_lwir = (
                    _camera_from_dict(rec["uav_lwir_camera"]) if isinstance(rec.get("uav_lwir_camera"), dict) else seq_cams.get("uav_lwir")
                )
                cam_ugv = (
                    _camera_from_dict(rec["ugv_camera"]) if isinstance(rec.get("ugv_camera"), dict) else seq_cams.get("ugv_fpv_rgb")
                )

                uav_rgb_p = (seq_dir / rec["uav_rgb"]) if rec.get("uav_rgb") else None
                uav_lwir_p = (seq_dir / rec["uav_lwir"]) if rec.get("uav_lwir") else None
                ugv_rgb_p = (seq_dir / rec["ugv_fpv_rgb"]) if rec.get("ugv_fpv_rgb") else None

                uav_rgb_uv, vis_uav_rgb = _resolve_view_geometry(
                    anc, uav_rgb_p, _parse_uv(rec.get("uav_rgb_uv")), cam_uav_rgb, size_cache
                )
                uav_lwir_uv, vis_uav_lwir = _resolve_view_geometry(
                    anc, uav_lwir_p, _parse_uv(rec.get("uav_lwir_uv")), cam_uav_lwir, size_cache
                )
                ugv_uv, vis_ugv = _resolve_view_geometry(
                    anc, ugv_rgb_p, _parse_uv(rec.get("ugv_fpv_uv")), cam_ugv, size_cache
                )

                # Require verified cross-view pairing: at least one valid UAV view AND valid UGV view
                if not ((vis_uav_rgb or vis_uav_lwir) and vis_ugv):
                    continue

                # Validate pairwise capture sync evidence across all participating views
                part_ts: List[Optional[float]] = []
                part_fids: List[Optional[str]] = []
                part_paths: List[Optional[Path]] = []
                if vis_uav_rgb:
                    part_ts.append(_parse_optional_float(rec.get("uav_rgb_timestamp_s", rec.get("uav_timestamp_s"))))
                    part_fids.append(rec.get("uav_rgb_frame_id", rec.get("uav_frame_id")))
                    part_paths.append(uav_rgb_p)
                if vis_uav_lwir:
                    part_ts.append(_parse_optional_float(rec.get("uav_lwir_timestamp_s", rec.get("uav_timestamp_s"))))
                    part_fids.append(rec.get("uav_lwir_frame_id", rec.get("uav_frame_id")))
                    part_paths.append(uav_lwir_p)
                part_ts.append(_parse_optional_float(rec.get("ugv_timestamp_s", rec.get("ugv_fpv_timestamp_s"))))
                part_fids.append(rec.get("ugv_frame_id", rec.get("ugv_fpv_frame_id")))
                part_paths.append(ugv_rgb_p)
                if not _validate_views_sync(
                    part_ts,
                    part_fids,
                    part_paths,
                    sync_verified_flag=bool(rec.get("sync_verified", False)),
                    max_sync_delta_s=self.max_sync_delta_s,
                ):
                    continue

                alt = _parse_optional_float(rec.get("altitude_m"))
                if alt is None:
                    if cam_uav_rgb is not None:
                        alt = float(cam_uav_rgb.pos_xyz[2])
                    elif cam_uav_lwir is not None:
                        alt = float(cam_uav_lwir.pos_xyz[2])
                    else:
                        continue

                view_ang = _parse_optional_float(rec.get("view_angle_deg"))
                if view_ang is None:
                    uav_cam_ref = cam_uav_rgb or cam_uav_lwir
                    if uav_cam_ref is not None and cam_ugv is not None:
                        view_ang = compute_view_angle_deg(uav_cam_ref.pos_xyz, cam_ugv.pos_xyz, anc)
                    else:
                        view_ang = float("nan")

                rec_site = str(rec.get("site_id", site_id))
                rec_run = str(rec.get("run_id", run_id))
                rec_emb = str(rec.get("embodiment_id", embodiment_id))
                rec_fidx = int(rec.get("frame_idx", row_idx))
                anchor_key = str(rec.get("anchor_id") or f"r{row_idx:05d}")
                pair_id = str(rec.get("patch_pair_id") or f"{rec_site}__{rec_run}__{rec_emb}__f{rec_fidx:05d}__{anchor_key}")
                sample_id = str(rec.get("sample_id") or f"{rec_site}__{rec_run}__{rec_emb}__f{rec_fidx:05d}__{anchor_key}")

                samples.append(
                    CrossViewPatchSample(
                        sample_id=sample_id,
                        site_id=rec_site,
                        run_id=rec_run,
                        embodiment_id=rec_emb,
                        frame_idx=rec_fidx,
                        timestamp_s=float(rec.get("timestamp_s", rec_fidx * 0.2)),
                        zone_id=str(rec.get("zone_id", "ga3t_zone")),
                        oracle_semantic=str(rec.get("oracle_semantic", "unknown")),
                        anchor_xyz=anc,
                        anchor_radius_m=float(rec.get("radius_m", 1.5)),
                        surface_mu=_parse_optional_float(rec.get("surface_mu")),
                        thermal_temp_c=_parse_optional_float(rec.get("thermal_temp_c")),
                        bending_stiffness=_parse_optional_float(rec.get("bending_stiffness")),
                        moisture_fraction=_parse_optional_float(rec.get("moisture_fraction")),
                        slip_risk=_parse_optional_float(rec.get("slip_risk")),
                        hazard_label=_parse_optional_int(rec.get("hazard_label")),
                        altitude_m=alt,
                        view_angle_deg=view_ang,
                        uav_rgb_uv=uav_rgb_uv,
                        uav_lwir_uv=uav_lwir_uv,
                        ugv_fpv_uv=ugv_uv,
                        uav_visible=bool(vis_uav_rgb and vis_uav_lwir),
                        uav_rgb_visible=bool(vis_uav_rgb),
                        uav_lwir_visible=bool(vis_uav_lwir),
                        ugv_visible=bool(vis_ugv),
                        geometry_valid=True,
                        uav_lwir_encoding=str(rec.get("uav_lwir_encoding", _infer_lwir_encoding_from_path(uav_lwir_p))),
                        patch_pair_id=pair_id,
                        uav_rgb_path=uav_rgb_p if vis_uav_rgb else None,
                        uav_lwir_path=uav_lwir_p if vis_uav_lwir else None,
                        ugv_fpv_rgb_path=ugv_rgb_p if vis_ugv else None,
                        uav_camera=cam_uav_rgb,
                        uav_lwir_camera=cam_uav_lwir,
                        ugv_camera=cam_ugv,
                        extra={"tf_extrinsics": self.tf_extrinsics, "anchor_id": anchor_key},
                    )
                )
            return samples

        # Directory-based pairing: STRICTLY requires calibrated cameras + anchors.jsonl + verified timestamp/ID sync
        anchors_file = seq_dir / "anchors.jsonl"
        if not anchors_file.is_file() or not seq_cams:
            return []
        cam_uav_rgb = seq_cams.get("uav_rgb")
        cam_uav_lwir = seq_cams.get("uav_lwir")
        cam_ugv = seq_cams.get("ugv_fpv_rgb")
        if cam_ugv is None or (cam_uav_rgb is None and cam_uav_lwir is None):
            return []

        uav_rgb_dir = next((seq_dir / d for d in ("uav_rgb", "aerial_rgb", "uav") if (seq_dir / d).is_dir()), None)
        uav_lwir_dir = next((seq_dir / d for d in ("uav_thermal", "lwir", "thermal") if (seq_dir / d).is_dir()), None)
        ugv_dir = next((seq_dir / d for d in ("ugv_rgb", "zed", "ground_rgb", "ugv") if (seq_dir / d).is_dir()), None)
        if ugv_dir is None or (uav_rgb_dir is None and uav_lwir_dir is None):
            return []

        def index_stream(d: Optional[Path], exts: Tuple[str, ...]) -> List[Tuple[float, str, Path]]:
            if d is None:
                return []
            out: List[Tuple[float, str, Path]] = []
            for p in sorted(d.iterdir()):
                if not p.is_file() or p.suffix.lower() not in exts:
                    continue
                ts = _parse_timestamp_from_stem(p.stem)
                if ts is not None:
                    out.append((ts, p.stem, p))
            out.sort(key=lambda x: x[0])
            return out

        uav_rgb_stream = index_stream(uav_rgb_dir, (".png", ".jpg", ".jpeg"))
        uav_lwir_stream = index_stream(uav_lwir_dir, (".png", ".tif", ".tiff"))
        ugv_stream = index_stream(ugv_dir, (".png", ".jpg", ".jpeg"))
        if not ugv_stream or (not uav_rgb_stream and not uav_lwir_stream):
            return []

        def match_by_timestamp(
            target_ts: float, stream: List[Tuple[float, str, Path]]
        ) -> Optional[Tuple[float, Path]]:
            if not stream:
                return None
            best = min(stream, key=lambda item: abs(item[0] - target_ts))
            if abs(best[0] - target_ts) <= self.max_sync_delta_s:
                return (best[0], best[2])
            return None

        for idx, line in enumerate(anchors_file.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            anc = _parse_vec3(rec.get("anchor_xyz"))
            ts = _parse_optional_float(rec.get("timestamp_s"))
            if anc is None or ts is None:
                continue

            ugv_m = match_by_timestamp(ts, ugv_stream)
            if ugv_m is None:
                continue
            uav_rgb_m = match_by_timestamp(ts, uav_rgb_stream)
            uav_lwir_m = match_by_timestamp(ts, uav_lwir_stream)

            uav_rgb_p = uav_rgb_m[1] if uav_rgb_m else None
            uav_lwir_p = uav_lwir_m[1] if uav_lwir_m else None
            ugv_rgb_p = ugv_m[1]

            uav_rgb_uv, vis_uav_rgb = _resolve_view_geometry(anc, uav_rgb_p, None, cam_uav_rgb, size_cache)
            uav_lwir_uv, vis_uav_lwir = _resolve_view_geometry(anc, uav_lwir_p, None, cam_uav_lwir, size_cache)
            ugv_uv, vis_ugv = _resolve_view_geometry(anc, ugv_rgb_p, None, cam_ugv, size_cache)
            if not ((vis_uav_rgb or vis_uav_lwir) and vis_ugv):
                continue

            # Enforce pairwise timestamp tolerance across actual timestamps of all participating views
            actual_view_ts: List[float] = [ugv_m[0]]
            if vis_uav_rgb and uav_rgb_m is not None:
                actual_view_ts.append(uav_rgb_m[0])
            if vis_uav_lwir and uav_lwir_m is not None:
                actual_view_ts.append(uav_lwir_m[0])
            if (max(actual_view_ts) - min(actual_view_ts)) > self.max_sync_delta_s:
                continue

            uav_ref = cam_uav_rgb or cam_uav_lwir
            assert uav_ref is not None
            rec_fidx = int(rec.get("frame_idx", idx))
            anchor_key = str(rec.get("anchor_id") or f"r{idx:05d}")
            samples.append(
                CrossViewPatchSample(
                    sample_id=f"{site_id}__{run_id}__{embodiment_id}__f{rec_fidx:05d}__{anchor_key}",
                    site_id=site_id,
                    run_id=run_id,
                    embodiment_id=embodiment_id,
                    frame_idx=rec_fidx,
                    timestamp_s=ts,
                    zone_id=str(rec.get("zone_id", "ga3t_synced")),
                    oracle_semantic=str(rec.get("oracle_semantic", "unknown")),
                    anchor_xyz=anc,
                    anchor_radius_m=float(rec.get("radius_m", 1.5)),
                    surface_mu=_parse_optional_float(rec.get("surface_mu")),
                    thermal_temp_c=_parse_optional_float(rec.get("thermal_temp_c")),
                    bending_stiffness=_parse_optional_float(rec.get("bending_stiffness")),
                    moisture_fraction=_parse_optional_float(rec.get("moisture_fraction")),
                    slip_risk=_parse_optional_float(rec.get("slip_risk")),
                    hazard_label=_parse_optional_int(rec.get("hazard_label")),
                    altitude_m=float(uav_ref.pos_xyz[2]),
                    view_angle_deg=compute_view_angle_deg(uav_ref.pos_xyz, cam_ugv.pos_xyz, anc),
                    uav_rgb_uv=uav_rgb_uv,
                    uav_lwir_uv=uav_lwir_uv,
                    ugv_fpv_uv=ugv_uv,
                    uav_visible=bool(vis_uav_rgb and vis_uav_lwir),
                    uav_rgb_visible=bool(vis_uav_rgb),
                    uav_lwir_visible=bool(vis_uav_lwir),
                    ugv_visible=bool(vis_ugv),
                    geometry_valid=True,
                    uav_lwir_encoding=str(rec.get("uav_lwir_encoding", _infer_lwir_encoding_from_path(uav_lwir_p))),
                    patch_pair_id=f"{site_id}__{run_id}__{embodiment_id}__f{rec_fidx:05d}__{anchor_key}",
                    uav_rgb_path=uav_rgb_p if vis_uav_rgb else None,
                    uav_lwir_path=uav_lwir_p if vis_uav_lwir else None,
                    ugv_fpv_rgb_path=ugv_rgb_p if vis_ugv else None,
                    uav_camera=cam_uav_rgb,
                    uav_lwir_camera=cam_uav_lwir,
                    ugv_camera=cam_ugv,
                    extra={"tf_extrinsics": self.tf_extrinsics, "anchor_id": anchor_key},
                )
            )
        return samples

    def discover_sequences(self) -> List[Path]:
        """Return ONLY sequence directories containing >= 1 verified loadable cross-view pair."""
        if self.root_dir is None or not self.root_dir.is_dir():
            return []
        seqs: List[Path] = []
        skip_names = {"sam3labeler", "archives", "__pycache__", ".git"}
        size_cache: Dict[Path, Optional[Tuple[int, int]]] = {}
        for child in sorted(self.root_dir.iterdir()):
            if not child.is_dir() or child.name in skip_names or child.name.startswith("."):
                continue
            if self._load_sequence_samples(child, "ga3t_field", "clearpath_husky", size_cache):
                seqs.append(child)
        return seqs

    def load_samples(self, site_id: str = "ga3t_field", embodiment_id: str = "clearpath_husky") -> List[CrossViewPatchSample]:
        if self.root_dir is None or not self.root_dir.is_dir():
            return []
        samples: List[CrossViewPatchSample] = []
        skip_names = {"sam3labeler", "archives", "__pycache__", ".git"}
        size_cache: Dict[Path, Optional[Tuple[int, int]]] = {}
        for child in sorted(self.root_dir.iterdir()):
            if not child.is_dir() or child.name in skip_names or child.name.startswith("."):
                continue
            samples.extend(self._load_sequence_samples(child, site_id, embodiment_id, size_cache))
        return samples


class FortinAdapter:
    """Adapter for Fortin (2024/2025) Forest Air-Ground aligned patch dataset (Warthog + Mavic 3E)."""

    DEFAULT_ROOTS = (
        NAS_PUBLIC_DATA_ROOT / "fortin",
        NAS_PUBLIC_DATA_ROOT / "fortin_forest",
        GDRIVE_DATA_ROOT / "fortin",
        GDRIVE_DATA_ROOT / "fortin_forest",
    )

    def __init__(self, root_dir: Optional[Union[str, Path]] = None, max_sync_delta_s: float = 0.05) -> None:
        if root_dir is not None:
            self.root_dir: Optional[Path] = Path(root_dir)
        else:
            self.root_dir = next((p for p in self.DEFAULT_ROOTS if p.is_dir()), None)
        self.max_sync_delta_s = float(max_sync_delta_s)

    def _load_sequence_samples(
        self,
        seq_dir: Path,
        site_id: str,
        embodiment_id: str,
        size_cache: Dict[Path, Optional[Tuple[int, int]]],
    ) -> List[CrossViewPatchSample]:
        csv_path = seq_dir / "patches.csv"
        if not csv_path.is_file():
            return []
        run_id = seq_dir.name
        samples: List[CrossViewPatchSample] = []
        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row_idx, row in enumerate(reader):
                x = _parse_optional_float(row.get("x"))
                y = _parse_optional_float(row.get("y"))
                z = _parse_optional_float(row.get("z"))
                if x is None or y is None or z is None:
                    continue
                anc = (x, y, z)

                uav_p = (seq_dir / row["aerial_img"]) if row.get("aerial_img") else None
                ugv_p = (seq_dir / row["ground_img"]) if row.get("ground_img") else None
                uav_u = _parse_optional_float(row.get("uav_u"))
                uav_v = _parse_optional_float(row.get("uav_v"))
                ugv_u = _parse_optional_float(row.get("ugv_u"))
                ugv_v = _parse_optional_float(row.get("ugv_v"))

                uav_uv_in = (uav_u, uav_v) if (uav_u is not None and uav_v is not None) else None
                ugv_uv_in = (ugv_u, ugv_v) if (ugv_u is not None and ugv_v is not None) else None

                uav_uv, vis_uav = _resolve_view_geometry(anc, uav_p, uav_uv_in, None, size_cache)
                ugv_uv, vis_ugv = _resolve_view_geometry(anc, ugv_p, ugv_uv_in, None, size_cache)
                if not (vis_uav and vis_ugv):
                    continue

                # Validate pairwise sync evidence across aerial & ground views
                sync_flag = str(row.get("sync_verified", "")).strip().lower() in ("1", "true", "yes")
                if not _validate_views_sync(
                    [
                        _parse_optional_float(row.get("uav_timestamp_s", row.get("aerial_timestamp_s"))),
                        _parse_optional_float(row.get("ugv_timestamp_s", row.get("ground_timestamp_s"))),
                    ],
                    [
                        row.get("uav_frame_id", row.get("aerial_frame_id")),
                        row.get("ugv_frame_id", row.get("ground_frame_id")),
                    ],
                    [uav_p, ugv_p],
                    sync_verified_flag=sync_flag,
                    max_sync_delta_s=self.max_sync_delta_s,
                ):
                    continue

                alt = _parse_optional_float(row.get("altitude_m"))
                if alt is None:
                    continue
                view_ang = _parse_optional_float(row.get("view_angle_deg"))
                if view_ang is None:
                    view_ang = float("nan")

                rec_site = row.get("site_id") or site_id
                rec_run = row.get("run_id") or run_id
                rec_emb = row.get("embodiment_id") or embodiment_id
                rec_fidx = _parse_optional_int(row.get("frame_idx"))
                if rec_fidx is None:
                    rec_fidx = row_idx
                anchor_key = row.get("anchor_id") or row.get("patch_id") or f"r{row_idx:05d}"

                extra: Dict[str, Any] = {"anchor_id": anchor_key}
                for k in ("M_z", "M_omega", "M_p"):
                    v = _parse_optional_float(row.get(k))
                    if v is not None:
                        extra[k] = v

                # Never fabricate physics targets (e.g., never synthesize mu from M_z)
                samples.append(
                    CrossViewPatchSample(
                        sample_id=f"{rec_site}__{rec_run}__{rec_emb}__f{rec_fidx:05d}__{anchor_key}",
                        site_id=rec_site,
                        run_id=rec_run,
                        embodiment_id=rec_emb,
                        frame_idx=rec_fidx,
                        timestamp_s=_parse_optional_float(row.get("timestamp_s")) or (rec_fidx * 0.1),
                        zone_id=row.get("zone_id") or "forest_patch",
                        oracle_semantic=row.get("semantic") or row.get("oracle_semantic") or "unknown",
                        anchor_xyz=anc,
                        anchor_radius_m=_parse_optional_float(row.get("radius_m")) or 1.0,
                        surface_mu=_parse_optional_float(row.get("surface_mu")),
                        thermal_temp_c=_parse_optional_float(row.get("thermal_temp_c")),
                        bending_stiffness=_parse_optional_float(row.get("bending_stiffness")),
                        moisture_fraction=_parse_optional_float(row.get("moisture_fraction")),
                        slip_risk=_parse_optional_float(row.get("slip_risk")),
                        hazard_label=_parse_optional_int(row.get("hazard_label")),
                        altitude_m=alt,
                        view_angle_deg=view_ang,
                        uav_rgb_uv=uav_uv,
                        uav_lwir_uv=(float("nan"), float("nan")),
                        ugv_fpv_uv=ugv_uv,
                        uav_visible=False,
                        uav_rgb_visible=True,
                        uav_lwir_visible=False,
                        ugv_visible=True,
                        geometry_valid=True,
                        patch_pair_id=row.get("patch_pair_id") or f"{rec_site}__{rec_run}__{rec_emb}__f{rec_fidx:05d}__{anchor_key}",
                        uav_rgb_path=uav_p,
                        uav_lwir_path=None,
                        ugv_fpv_rgb_path=ugv_p,
                        extra=extra,
                    )
                )
        return samples

    def discover_sequences(self) -> List[Path]:
        """Return ONLY sequence directories with >= 1 verified loadable pair from `patches.csv`."""
        if self.root_dir is None or not self.root_dir.is_dir():
            return []
        seqs: List[Path] = []
        size_cache: Dict[Path, Optional[Tuple[int, int]]] = {}
        for child in sorted(self.root_dir.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            if self._load_sequence_samples(child, "fortin_forest", "clearpath_warthog", size_cache):
                seqs.append(child)
        return seqs

    def load_samples(self, site_id: str = "fortin_forest", embodiment_id: str = "clearpath_warthog") -> List[CrossViewPatchSample]:
        if self.root_dir is None or not self.root_dir.is_dir():
            return []
        samples: List[CrossViewPatchSample] = []
        size_cache: Dict[Path, Optional[Tuple[int, int]]] = {}
        for child in sorted(self.root_dir.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            samples.extend(self._load_sequence_samples(child, site_id, embodiment_id, size_cache))
        return samples


# ---------------------------------------------------------------------------
# STRICT Leak-Free Splitting by (site_id, run_id, embodiment_id)
# ---------------------------------------------------------------------------

@dataclass
class LeakFreeSplitConfig:
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    isolate_runs: bool = True
    isolate_sites: bool = False
    embodiment_split_map: Optional[Dict[str, str]] = None


def load_embodiment_split_map(cohort_yaml: Union[str, Path] = DEFAULT_COHORT_YAML) -> Dict[str, str]:
    """Load embodiment -> canonical split (`train` / `val` / `test`) from `embodiment_cohort.yaml`."""
    path = Path(cohort_yaml)
    if not path.is_file():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    mapping: Dict[str, str] = {}
    for emb_id, info in raw.get("embodiments", {}).items():
        sp = str(info.get("split", "train"))
        if sp in ("train", "scout"):
            mapping[emb_id] = "train"
        elif sp in ("val", "eval_id"):
            mapping[emb_id] = "val"
        else:
            mapping[emb_id] = "test"
    return mapping


def _deterministic_group_perm(keys: Sequence[Tuple[str, ...]], seed: int) -> List[Tuple[str, ...]]:
    def score(k: Tuple[str, ...]) -> str:
        return hashlib.sha256(f"{seed}::{'|'.join(k)}".encode("utf-8")).hexdigest()

    return sorted(keys, key=score)


def _allocate_group_counts(n_groups: int, ratios: Dict[str, float]) -> Dict[str, int]:
    """Allocate `n_groups` whole groups strictly among splits with `ratio > 0`."""
    counts = {"train": 0, "val": 0, "test": 0}
    priority = {"train": 0, "test": 1, "val": 2}
    active = [(name, float(r)) for name, r in ratios.items() if float(r) > 0.0]
    if not active or n_groups <= 0:
        return counts
    if len(active) == 1:
        counts[active[0][0]] = n_groups
        return counts

    # Largest-remainder (Hamilton) allocation among positive-ratio splits only
    exact = {name: n_groups * r for name, r in active}
    for name, q in exact.items():
        counts[name] = int(math.floor(q))
    rem = n_groups - sum(counts[name] for name, _ in active)
    if rem > 0:
        ranked = sorted(
            active,
            key=lambda item: (exact[item[0]] - counts[item[0]], item[1], -priority[item[0]]),
            reverse=True,
        )
        for name, _ in ranked[:rem]:
            counts[name] += 1

    # Ensure up to min(n_groups, len(active)) active splits receive at least 1 group
    target_nonempty = min(n_groups, len(active))
    active_by_pref = sorted(active, key=lambda item: (item[1], -priority[item[0]]), reverse=True)
    for name, _ in active_by_pref[:target_nonempty]:
        if counts[name] == 0:
            donor = max(
                (n for n, _ in active if counts[n] > 1),
                key=lambda n: (counts[n], exact[n]),
                default=None,
            )
            if donor is not None:
                counts[donor] -= 1
                counts[name] += 1

    return counts


def split_dataset_leak_free(
    samples: Sequence[CrossViewPatchSample],
    config: Optional[LeakFreeSplitConfig] = None,
) -> Dict[str, List[CrossViewPatchSample]]:
    """Split samples strictly by `(site_id, run_id, embodiment_id)` -- NEVER by random frame!

    Guarantees:
      - Every frame of a `(site_id, run_id, embodiment_id)` trajectory stays in one split.
      - Whole groups are allocated ONLY among splits with strictly positive ratios.
      - When `config.isolate_runs` is True (default), `(site_id, run_id)` trajectories never
        cross splits even across embodiments.
      - When `config.isolate_sites` is True, entire `site_id`s are isolated across splits.
      - When `config.embodiment_split_map` is provided, embodiments map cleanly without leakage.
    """
    cfg = config or LeakFreeSplitConfig()
    ratios = {"train": float(cfg.train_ratio), "val": float(cfg.val_ratio), "test": float(cfg.test_ratio)}
    if any(r < 0.0 for r in ratios.values()):
        raise ValueError("Split ratios must be non-negative")
    if abs(sum(ratios.values()) - 1.0) > 1e-5:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    splits: Dict[str, List[CrossViewPatchSample]] = {"train": [], "val": [], "test": []}
    if not samples:
        return splits

    if cfg.embodiment_split_map:
        run_assigned: Dict[Tuple[str, ...], str] = {}
        for s in samples:
            target = cfg.embodiment_split_map.get(s.embodiment_id, "train")
            if target not in splits:
                target = "test"
            axis_key: Tuple[str, ...] = (
                (s.site_id,) if cfg.isolate_sites else ((s.site_id, s.run_id) if cfg.isolate_runs else s.group_key)
            )
            if axis_key in run_assigned and run_assigned[axis_key] != target:
                raise ValueError(
                    f"Split conflict for isolation key {axis_key}: embodiment '{s.embodiment_id}' -> '{target}' "
                    f"collides with prior assignment '{run_assigned[axis_key]}'. Use disjoint runs/sites per embodiment split."
                )
            run_assigned[axis_key] = target
            splits[target].append(s)
        return splits

    groups: Dict[Tuple[str, ...], List[CrossViewPatchSample]] = {}
    for s in samples:
        if cfg.isolate_sites:
            key: Tuple[str, ...] = (s.site_id,)
        elif cfg.isolate_runs:
            key = (s.site_id, s.run_id)
        else:
            key = s.group_key
        groups.setdefault(key, []).append(s)

    ordered_keys = _deterministic_group_perm(list(groups.keys()), cfg.seed)
    counts = _allocate_group_counts(len(ordered_keys), ratios)

    cursor = 0
    for sp in ("train", "val", "test"):
        n_sp = counts[sp]
        for k in ordered_keys[cursor : cursor + n_sp]:
            splits[sp].extend(groups[k])
        cursor += n_sp
    return splits


def assert_zero_data_leakage(
    splits: Dict[str, Sequence[CrossViewPatchSample]],
    check_run_isolation: bool = True,
    check_site_isolation: bool = False,
    check_embodiment_isolation: bool = False,
    check_source_frame_isolation: bool = True,
) -> Dict[str, Any]:
    """Verify strict zero overlap across splits by sample, group, trajectory, site, embodiment & source frames."""
    split_names = [k for k, v in splits.items() if len(v) > 0]
    seen_sample_ids: Dict[str, str] = {}
    seen_group_keys: Dict[Tuple[str, str, str], str] = {}
    seen_runs: Dict[Tuple[str, str], str] = {}
    seen_sites: Dict[str, str] = {}
    seen_embs: Dict[str, str] = {}
    seen_source_frames: Dict[str, str] = {}

    for sp in split_names:
        for s in splits[sp]:
            if s.sample_id in seen_sample_ids and seen_sample_ids[s.sample_id] != sp:
                raise AssertionError(f"Sample ID leakage: {s.sample_id} in both {seen_sample_ids[s.sample_id]} and {sp}")
            seen_sample_ids[s.sample_id] = sp

            gk = s.group_key
            if gk in seen_group_keys and seen_group_keys[gk] != sp:
                raise AssertionError(f"Group (site, run, embodiment) leakage: {gk} in both {seen_group_keys[gk]} and {sp}")
            seen_group_keys[gk] = sp

            if check_run_isolation:
                rk = (s.site_id, s.run_id)
                if rk in seen_runs and seen_runs[rk] != sp:
                    raise AssertionError(f"Trajectory (site, run) leakage: {rk} in both {seen_runs[rk]} and {sp}")
                seen_runs[rk] = sp

            if check_site_isolation:
                if s.site_id in seen_sites and seen_sites[s.site_id] != sp:
                    raise AssertionError(f"Site leakage: {s.site_id} in both {seen_sites[s.site_id]} and {sp}")
                seen_sites[s.site_id] = sp

            if check_embodiment_isolation:
                if s.embodiment_id in seen_embs and seen_embs[s.embodiment_id] != sp:
                    raise AssertionError(
                        f"Embodiment leakage: {s.embodiment_id} in both {seen_embs[s.embodiment_id]} and {sp}"
                    )
                seen_embs[s.embodiment_id] = sp

            if check_source_frame_isolation:
                src_keys = s.source_media_keys()
                if not src_keys:
                    raise AssertionError(
                        f"Missing source frame provenance for sample '{s.sample_id}' in split '{sp}'; "
                        "cannot verify source-frame isolation."
                    )
                for src_key in src_keys:
                    if src_key in seen_source_frames and seen_source_frames[src_key] != sp:
                        raise AssertionError(
                            f"Source frame leakage: '{src_key}' appears in both {seen_source_frames[src_key]} and {sp}"
                        )
                    seen_source_frames[src_key] = sp

    return {
        "counts": {k: len(v) for k, v in splits.items()},
        "unique_groups": len(seen_group_keys),
        "unique_runs": len(seen_runs) if check_run_isolation else None,
        "unique_sites": len(seen_sites) if check_site_isolation else None,
        "unique_embodiments": len(seen_embs) if check_embodiment_isolation else None,
        "unique_source_frames": len(seen_source_frames) if check_source_frame_isolation else None,
        "leakage_free": True,
    }


def _run_module_smoke() -> None:
    # 1. Verify canonical single-run load bound to exact render-time calibration
    canonical_adapter = SyntheticTrapAdapter()
    canonical_samples = canonical_adapter.load_scene_anchor_samples(run_id="canonical_run_00")
    assert len(canonical_samples) > 0
    assert canonical_samples[0].uav_lwir_camera is not None
    assert canonical_samples[0].uav_camera is not None

    # 2. Verify multi-run leak-free split with DISTINCT per-run/per-frame renders & matching calibration
    runs = [
        ("site_alpha", "run_01", "sc2i_agv_4wd4ws", 25.0),
        ("site_alpha", "run_02", "tracked_rover_light", 35.0),
        ("site_alpha", "run_03", "quadruped_medium_anymalc", 45.0),
        ("site_beta", "run_04", "sc2i_agv_4wd4ws", 30.0),
        ("site_beta", "run_05", "quadruped_anymal_d_ood_id", 40.0),
        ("site_beta", "run_06", "heavy_warthog_ugv_ood_extrap", 45.0),
    ]
    scratch_tmp_root = Path("/mnt/nas/zhiweiw/scratch/tmp")
    scratch_tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(scratch_tmp_root), prefix="smoke_eps_") as td:
        ep_root = Path(td)
        rng = np.random.default_rng(123)
        for r_idx, (site, run, emb, alt) in enumerate(runs):
            ep_dir = ep_root / site / run / emb
            ep_dir.mkdir(parents=True, exist_ok=True)
            frames_meta = []
            for fidx in range(2):
                rgb_name = f"uav_rgb_f{fidx:02d}.png"
                lwir_name = f"uav_lwir_16bit_f{fidx:02d}.png"
                ugv_name = f"ugv_fpv_f{fidx:02d}.png"
                Image.fromarray(rng.integers(0, 255, size=(720, 960, 3), dtype=np.uint8)).save(ep_dir / rgb_name)
                Image.fromarray(rng.integers(29000, 30000, size=(512, 640), dtype=np.uint16)).save(ep_dir / lwir_name)
                Image.fromarray(rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)).save(ep_dir / ugv_name)
                frames_meta.append(
                    {
                        "frame_idx": fidx,
                        "uav_altitude_m": alt,
                        "uav_rgb": rgb_name,
                        "uav_lwir": lwir_name,
                        "ugv_fpv_rgb": ugv_name,
                        "uav_lwir_encoding": "centikelvin",
                    }
                )
            if r_idx % 2 == 0:
                (ep_dir / "index.jsonl").write_text(
                    "\n".join(json.dumps(f) for f in frames_meta) + "\n", encoding="utf-8"
                )
            else:
                (ep_dir / "manifest.json").write_text(json.dumps({"frames": frames_meta}), encoding="utf-8")

        samples = canonical_adapter.load_episode_directory(ep_root)
        splits = split_dataset_leak_free(samples, LeakFreeSplitConfig(seed=42, isolate_runs=True))
        audit = assert_zero_data_leakage(splits, check_run_isolation=True, check_source_frame_isolation=True)
        ds = CrossViewPatchDataset(splits["train"], patch_size_hw=(96, 96))
        item = ds[0]
        real_status = discover_real_datasets()
        print(
            f"[OK] dataset_loader smoke passed: canonical={len(canonical_samples)}, total={len(samples)}, "
            f"splits={audit['counts']}, uav_rgb={item['uav_rgb'].shape} (valid={item['uav_rgb_valid']}), "
            f"uav_lwir={item['uav_lwir'].shape} (enc={item['uav_lwir_encoding']}), "
            f"ugv_fpv={item['ugv_fpv_rgb'].shape} (valid={item['ugv_fpv_rgb_valid']}), "
            f"real_datasets={ {k: v.status for k, v in real_status.items()} }"
        )


if __name__ == "__main__":
    _run_module_smoke()
