"""Physics-Anchored Final Feature Matching (FFM), CodeAlign FCF/PQ-8 Compression, and Baselines.

Implements Module 2 of U-PhysReuse with a decoupled tensor-dict interface:
    {
        "anchor_xyz": (N, 3) or (N, 4) world coordinates (and optional radius),
        "region_feat": (N, D_m) frozen mid-layer/shallow/random backbone features,
        "modality": sequence/array of str length N,
        "oracle_semantic": sequence/array of str length N,
        "latent_phys_targets": (N, 4) [mu, stiffness, moisture, slip_risk],
        "view_angle_deg": (N,) float,
        "altitude_m": (N,) float,
        "run_id": sequence/array of str/int length N,
        "site_id": sequence/array of str/int length N,
    }

Includes:
- Lightweight nonlinear modality adapters E_m: R^{D_m} -> R^d (d=64..96)
- Physics-Anchored FFM aligner + shared physical probe head
- Layer Feature Matching (LFM) ablation baseline
- Self-Stitch ablation baseline (Mai et al., CVPR 2026 capacity control)
- CodeAlign FCF + PQ-8 discrete codebook (8 x 10-bit = 80 bits + 10B metadata)
- INT8 encoder/decoder (96B + 10B metadata) + exact BandwidthLedger accounting
- Equal-Byte JPEG Baseline (strictly <= 10 KB/frame and <= 7 KB/frame)
"""

from __future__ import annotations

import io
import math
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from u_physreuse.alignment import BandwidthLedger

PHYS_TARGET_NAMES: Tuple[str, ...] = ("mu", "stiffness", "moisture", "slip_risk")
PHYS_TARGET_UNITS: Dict[str, str] = {
    "mu": "dimensionless_0_1",
    "stiffness": "N_per_m_raw",
    "moisture": "fraction_0_1",
    "slip_risk": "probability_0_1",
}
PHYS_SCHEMA_VERSION: str = "u_physreuse_v2_raw_phys"
DEFAULT_ANCHOR_RADIUS_M: float = 2.0
REQUIRED_BATCH_KEYS: Tuple[str, ...] = (
    "anchor_xyz",
    "region_feat",
    "modality",
    "oracle_semantic",
    "latent_phys_targets",
    "view_angle_deg",
    "altitude_m",
    "run_id",
    "site_id",
)


def _try_enable_capped_cuda_device(
    idx: int,
    min_free_vram_gb: float,
    max_vram_cap_gb: float,
) -> Optional[torch.device]:
    """Verify >=min_free_vram_gb reserve and install <=max_vram_cap_gb cap; return None on any failure."""
    try:
        if idx < 0 or idx >= torch.cuda.device_count():
            return None
        free_b, total_b = torch.cuda.mem_get_info(idx)
        props_total_b = int(torch.cuda.get_device_properties(idx).total_memory)
        denom_b = float(max(total_b, props_total_b))
        if denom_b <= 0.0:
            return None

        reserve_b = float(max(min_free_vram_gb, 4.0)) * float(1024 ** 3)
        headroom_b = float(free_b) - reserve_b
        if headroom_b <= 0.0:
            return None

        cap_b = min(float(max_vram_cap_gb) * float(1024 ** 3), headroom_b)
        if cap_b <= 0.0:
            return None

        cap_frac = min(1.0, cap_b / denom_b)
        if not (0.0 < cap_frac <= 1.0):
            return None

        torch.cuda.set_per_process_memory_fraction(cap_frac, device=idx)
        return torch.device(f"cuda:{idx}")
    except Exception:
        # Never swallow cap enforcement failure and return an uncapped GPU.
        return None


def select_safe_device(
    prefer_gpu: bool = True,
    min_free_vram_gb: float = 4.0,
    max_vram_cap_gb: float = 12.0,
    requested_device: Optional[Union[str, torch.device]] = None,
) -> torch.device:
    """Select CPU or a single capped GPU respecting bld guardrails (>=4 GB free reserve, <=12 GB cap).

    Enforces guardrails on both automatic selection and explicit CUDA device requests,
    falling back strictly to CPU if VRAM reserve or process-cap enforcement fails.
    """
    eff_min_free = max(float(min_free_vram_gb), 4.0)
    eff_max_cap = min(float(max_vram_cap_gb), 12.0)
    if eff_max_cap <= 0.0:
        return torch.device("cpu")

    if requested_device is not None:
        req = torch.device(requested_device)
        if req.type == "cpu":
            return req
        if req.type == "cuda":
            if not torch.cuda.is_available():
                return torch.device("cpu")
            idx = 0 if req.index is None else int(req.index)
            capped = _try_enable_capped_cuda_device(idx, eff_min_free, eff_max_cap)
            return capped if capped is not None else torch.device("cpu")
        return req

    if not prefer_gpu or not torch.cuda.is_available():
        return torch.device("cpu")

    candidates: List[Tuple[int, int]] = []
    for idx in range(torch.cuda.device_count()):
        try:
            free_b, _total_b = torch.cuda.mem_get_info(idx)
            candidates.append((int(free_b), idx))
        except Exception:
            continue

    candidates.sort(key=lambda pair: pair[0], reverse=True)
    for _free_b, idx in candidates:
        capped = _try_enable_capped_cuda_device(idx, eff_min_free, eff_max_cap)
        if capped is not None:
            return capped

    return torch.device("cpu")


def _to_numpy(x: Union[np.ndarray, torch.Tensor, Sequence[Any]]) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _to_str_array(x: Union[np.ndarray, Sequence[Any]]) -> np.ndarray:
    arr = np.asarray(x)
    return arr.astype(str).reshape(-1)


_INVALID_ID_SENTINELS = frozenset({"", "none", "nan", "null", "na", "n/a"})


def _parse_valid_token(val: Any) -> Optional[str]:
    """Return stripped non-sentinel string token, or None if missing/None/NaN/sentinel."""
    if val is None:
        return None
    if isinstance(val, (float, np.floating)) and not math.isfinite(float(val)):
        return None
    tok = str(val).strip()
    if tok.lower() in _INVALID_ID_SENTINELS:
        return None
    return tok


def _validate_required_str_array(
    raw_val: Any,
    field_name: str,
    expected_n: int,
    allow_scalar_broadcast: bool = False,
) -> np.ndarray:
    """Validate raw string-token fields (rejecting None/NaN/sentinels) before casting to str array."""
    if allow_scalar_broadcast and (isinstance(raw_val, str) or np.asarray(raw_val, dtype=object).ndim == 0):
        scalar_v = raw_val if isinstance(raw_val, str) else np.asarray(raw_val, dtype=object).item()
        tok = _parse_valid_token(scalar_v)
        if tok is None:
            raise ValueError(f"Invalid {field_name} value {scalar_v!r} (None/NaN/empty/sentinel)")
        return np.array([tok] * expected_n, dtype=str)

    raw_arr = np.asarray(raw_val, dtype=object).reshape(-1)
    if allow_scalar_broadcast and raw_arr.shape[0] == 1 and expected_n > 1:
        tok = _parse_valid_token(raw_arr[0])
        if tok is None:
            raise ValueError(f"Invalid {field_name} value {raw_arr[0]!r} (None/NaN/empty/sentinel)")
        return np.array([tok] * expected_n, dtype=str)

    if raw_arr.shape[0] != expected_n:
        raise ValueError(f"{field_name} length {raw_arr.shape[0]} != N={expected_n}")

    tokens: List[str] = []
    for i, v in enumerate(raw_arr.tolist()):
        tok = _parse_valid_token(v)
        if tok is None:
            raise ValueError(f"Invalid {field_name} at row {i}: {v!r} (None/NaN/empty/sentinel)")
        tokens.append(tok)
    return np.array(tokens, dtype=str)


def _validate_phys_schema_metadata(data: Dict[str, Any]) -> None:
    """Validate optional physical target schema metadata for compatibility with raw physical targets."""
    for names_key in ("phys_target_names", "target_names", "latent_phys_target_names"):
        if names_key in data and data[names_key] is not None:
            raw_names = data[names_key]
            if isinstance(raw_names, np.ndarray) and raw_names.ndim == 0 and raw_names.dtype == object:
                raw_names = raw_names.item()
            names = tuple(str(x) for x in raw_names)
            if names != PHYS_TARGET_NAMES:
                raise ValueError(
                    f"Incompatible physics target schema '{names_key}': expected {PHYS_TARGET_NAMES}, got {names}"
                )

    if "phys_target_units" in data and data["phys_target_units"] is not None:
        raw_units = data["phys_target_units"]
        if isinstance(raw_units, np.ndarray) and raw_units.ndim == 0 and raw_units.dtype == object:
            raw_units = raw_units.item()
        if isinstance(raw_units, dict):
            stiff_unit = str(raw_units.get("stiffness", "")).lower()
            if "log" in stiff_unit:
                raise ValueError(
                    f"Incompatible stiffness unit '{raw_units.get('stiffness')}'; raw N/m required"
                )
            slip_unit = str(raw_units.get("slip_risk", "")).lower()
            if "hazard" in slip_unit:
                raise ValueError(
                    f"Incompatible slip_risk unit '{raw_units.get('slip_risk')}'; continuous slip_risk required"
                )

    if "phys_schema_version" in data and data["phys_schema_version"] is not None:
        ver = str(
            data["phys_schema_version"].item()
            if isinstance(data["phys_schema_version"], np.ndarray) and data["phys_schema_version"].ndim == 0
            else data["phys_schema_version"]
        )
        if ver != PHYS_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible phys_schema_version '{ver}'; expected '{PHYS_SCHEMA_VERSION}'"
            )


@dataclass
class StandardFeatureBatch:
    """Validated, decoupled container for region-level cross-modal features."""

    anchor_xyz: np.ndarray  # (N, 3) float32
    anchor_radius: np.ndarray  # (N,) float32
    region_feat: np.ndarray  # (N, D_m) float32
    modality: np.ndarray  # (N,) str
    oracle_semantic: np.ndarray  # (N,) str
    latent_phys_targets: np.ndarray  # (N, 4) float32 [mu, stiffness_raw_N_m, moisture, slip_risk]
    view_angle_deg: np.ndarray  # (N,) float32
    altitude_m: np.ndarray  # (N,) float32
    run_id: np.ndarray  # (N,) str
    site_id: np.ndarray  # (N,) str
    latent_phys_valid_mask: Optional[np.ndarray] = None  # (N, 4) bool
    extras: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.latent_phys_valid_mask is None:
            finite = np.isfinite(self.latent_phys_targets)
            self.latent_phys_valid_mask = finite.astype(np.bool_)
        else:
            mask = np.asarray(self.latent_phys_valid_mask, dtype=np.bool_)
            if mask.shape != self.latent_phys_targets.shape:
                raise ValueError(
                    f"latent_phys_valid_mask shape {mask.shape} != targets shape {self.latent_phys_targets.shape}"
                )
            self.latent_phys_valid_mask = mask & np.isfinite(self.latent_phys_targets)
        if not np.all(np.isfinite(self.latent_phys_targets)):
            clean = np.array(self.latent_phys_targets, dtype=np.float32, copy=True)
            clean[~self.latent_phys_valid_mask] = 0.0
            self.latent_phys_targets = clean

    @property
    def num_samples(self) -> int:
        return int(self.region_feat.shape[0])

    @property
    def feat_dim(self) -> int:
        return int(self.region_feat.shape[1])

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StandardFeatureBatch":
        """Validate and normalize a standard tensor/numpy dict."""
        if not isinstance(data, dict):
            raise TypeError(f"Expected dict for StandardFeatureBatch.from_dict, got {type(data).__name__}")
        missing = [k for k in REQUIRED_BATCH_KEYS if k not in data]
        if missing:
            raise KeyError(f"Missing required feature-batch keys: {missing}")

        _validate_phys_schema_metadata(data)

        raw_anchor = _to_numpy(data["anchor_xyz"]).astype(np.float32)
        if raw_anchor.ndim != 2 or raw_anchor.shape[1] not in (3, 4):
            raise ValueError(f"anchor_xyz must have shape (N, 3) or (N, 4), got {raw_anchor.shape}")
        anchor_xyz = raw_anchor[:, :3]
        if "anchor_radius" in data and data["anchor_radius"] is not None:
            anchor_radius = _to_numpy(data["anchor_radius"]).astype(np.float32).reshape(-1)
        elif "anchor_radius_m" in data and data["anchor_radius_m"] is not None:
            anchor_radius = _to_numpy(data["anchor_radius_m"]).astype(np.float32).reshape(-1)
        elif raw_anchor.shape[1] == 4:
            anchor_radius = raw_anchor[:, 3]
        else:
            anchor_radius = np.full((anchor_xyz.shape[0],), DEFAULT_ANCHOR_RADIUS_M, dtype=np.float32)

        region_feat = _to_numpy(data["region_feat"]).astype(np.float32)
        if region_feat.ndim != 2:
            raise ValueError(f"region_feat must be 2D (N, D_m), got {region_feat.shape}")

        n = region_feat.shape[0]
        modality = _validate_required_str_array(
            data["modality"], "modality", expected_n=n, allow_scalar_broadcast=True
        )
        oracle_semantic = _to_str_array(data["oracle_semantic"])
        latent_phys_targets = _to_numpy(data["latent_phys_targets"]).astype(np.float32)
        view_angle_deg = _to_numpy(data["view_angle_deg"]).astype(np.float32).reshape(-1)
        altitude_m = _to_numpy(data["altitude_m"]).astype(np.float32).reshape(-1)
        run_id = _validate_required_str_array(data["run_id"], "run_id", expected_n=n)
        site_id = _validate_required_str_array(data["site_id"], "site_id", expected_n=n)

        if latent_phys_targets.shape != (n, 4):
            raise ValueError(
                f"latent_phys_targets must have shape ({n}, 4), got {latent_phys_targets.shape}"
            )
        for name, arr in (
            ("anchor_xyz", anchor_xyz),
            ("anchor_radius", anchor_radius),
            ("modality", modality),
            ("oracle_semantic", oracle_semantic),
            ("view_angle_deg", view_angle_deg),
            ("altitude_m", altitude_m),
            ("run_id", run_id),
            ("site_id", site_id),
        ):
            if arr.shape[0] != n:
                raise ValueError(f"{name} length {arr.shape[0]} != N={n}")

        for name, arr in (
            ("anchor_xyz", anchor_xyz),
            ("anchor_radius", anchor_radius),
            ("region_feat", region_feat),
            ("view_angle_deg", view_angle_deg),
            ("altitude_m", altitude_m),
        ):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")

        mask_keys = (
            "latent_phys_valid_mask",
            "latent_phys_mask",
            "phys_target_valid_mask",
            "phys_target_mask",
            "target_valid_mask",
        )
        provided_mask: Optional[np.ndarray] = None
        for mk in mask_keys:
            if mk in data and data[mk] is not None:
                provided_mask = _to_numpy(data[mk]).astype(np.bool_)
                if provided_mask.shape != (n, 4):
                    raise ValueError(f"{mk} must have shape ({n}, 4), got {provided_mask.shape}")
                break

        finite_mask = np.isfinite(latent_phys_targets)
        valid_mask = (provided_mask & finite_mask) if provided_mask is not None else finite_mask
        clean_targets = np.array(latent_phys_targets, dtype=np.float32, copy=True)
        clean_targets[~valid_mask] = 0.0

        known = (
            set(REQUIRED_BATCH_KEYS)
            | set(mask_keys)
            | {
                "anchor_radius",
                "anchor_radius_m",
                "phys_target_names",
                "target_names",
                "latent_phys_target_names",
                "phys_target_units",
                "phys_schema_version",
            }
        )
        extras = {
            k: _to_numpy(v)
            for k, v in data.items()
            if k not in known and v is not None
        }
        return cls(
            anchor_xyz=anchor_xyz,
            anchor_radius=anchor_radius,
            region_feat=region_feat,
            modality=modality,
            oracle_semantic=oracle_semantic,
            latent_phys_targets=clean_targets,
            view_angle_deg=view_angle_deg,
            altitude_m=altitude_m,
            run_id=run_id,
            site_id=site_id,
            latent_phys_valid_mask=valid_mask,
            extras=extras,
        )

    def subset(self, mask_or_indices: Union[np.ndarray, Sequence[int]]) -> "StandardFeatureBatch":
        """Slice batch cleanly by boolean mask or integer index array."""
        idx = np.asarray(mask_or_indices)
        extras = {
            k: v[idx] if (isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == self.num_samples) else v
            for k, v in self.extras.items()
        }
        return StandardFeatureBatch(
            anchor_xyz=self.anchor_xyz[idx],
            anchor_radius=self.anchor_radius[idx],
            region_feat=self.region_feat[idx],
            modality=self.modality[idx],
            oracle_semantic=self.oracle_semantic[idx],
            latent_phys_targets=self.latent_phys_targets[idx],
            view_angle_deg=self.view_angle_deg[idx],
            altitude_m=self.altitude_m[idx],
            run_id=self.run_id[idx],
            site_id=self.site_id[idx],
            latent_phys_valid_mask=self.latent_phys_valid_mask[idx],
            extras=extras,
        )

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "anchor_xyz": self.anchor_xyz,
            "anchor_radius": self.anchor_radius,
            "region_feat": self.region_feat,
            "modality": self.modality,
            "oracle_semantic": self.oracle_semantic,
            "latent_phys_targets": self.latent_phys_targets,
            "latent_phys_valid_mask": self.latent_phys_valid_mask,
            "phys_target_names": list(PHYS_TARGET_NAMES),
            "phys_target_units": dict(PHYS_TARGET_UNITS),
            "phys_schema_version": PHYS_SCHEMA_VERSION,
            "view_angle_deg": self.view_angle_deg,
            "altitude_m": self.altitude_m,
            "run_id": self.run_id,
            "site_id": self.site_id,
        }
        out.update(self.extras)
        return out


def concat_feature_batches(batches: Sequence[StandardFeatureBatch]) -> StandardFeatureBatch:
    """Concatenate multiple StandardFeatureBatch objects (padding heterogeneous D_m to max_dim)."""
    if not batches:
        raise ValueError("batches must be non-empty")
    max_dim = max(b.feat_dim for b in batches)
    padded_feats = []
    for b in batches:
        if b.feat_dim < max_dim:
            pad = np.zeros((b.num_samples, max_dim - b.feat_dim), dtype=np.float32)
            padded_feats.append(np.concatenate([b.region_feat, pad], axis=1))
        else:
            padded_feats.append(b.region_feat)

    all_extra_keys = sorted(set().union(*(set(b.extras.keys()) for b in batches)))
    merged_extras: Dict[str, np.ndarray] = {}
    for k in all_extra_keys:
        if k in ("roi_crop", "roi_crop_valid_mask"):
            continue
        present = [b.extras[k] for b in batches if k in b.extras]
        if not present:
            continue
        if not all(
            isinstance(b.extras[k], np.ndarray)
            and b.extras[k].ndim >= 1
            and b.extras[k].shape[0] == b.num_samples
            for b in batches
            if k in b.extras
        ):
            continue
        tail_shapes = {arr.shape[1:] for arr in present}
        if len(tail_shapes) != 1:
            continue
        tail = next(iter(tail_shapes))
        if len(present) == len(batches):
            merged_extras[k] = np.concatenate(present, axis=0)
            continue

        # Preserve union of modality-specific extra fields (including media/frame path fields)
        kinds = {arr.dtype.kind for arr in present}
        chunks: List[np.ndarray] = []
        if kinds <= {"U", "S"}:
            for b in batches:
                if k in b.extras:
                    chunks.append(b.extras[k].astype(str))
                else:
                    chunks.append(np.full((b.num_samples,) + tail, "", dtype="<U1"))
            merged_extras[k] = np.concatenate(chunks, axis=0)
        elif "O" in kinds:
            for b in batches:
                if k in b.extras:
                    chunks.append(b.extras[k].astype(object))
                else:
                    chunks.append(np.full((b.num_samples,) + tail, "", dtype=object))
            merged_extras[k] = np.concatenate(chunks, axis=0)
        elif kinds == {"b"}:
            for b in batches:
                if k in b.extras:
                    chunks.append(b.extras[k].astype(np.bool_))
                else:
                    chunks.append(np.zeros((b.num_samples,) + tail, dtype=np.bool_))
            merged_extras[k] = np.concatenate(chunks, axis=0)
        elif kinds <= {"f"}:
            out_dtype = np.result_type(*[arr.dtype for arr in present])
            for b in batches:
                if k in b.extras:
                    chunks.append(b.extras[k].astype(out_dtype))
                else:
                    chunks.append(np.full((b.num_samples,) + tail, np.nan, dtype=out_dtype))
            merged_extras[k] = np.concatenate(chunks, axis=0)
        else:
            out_dtype = np.result_type(*[arr.dtype for arr in present])
            for b in batches:
                if k in b.extras:
                    chunks.append(b.extras[k].astype(out_dtype))
                else:
                    chunks.append(np.zeros((b.num_samples,) + tail, dtype=out_dtype))
            merged_extras[k] = np.concatenate(chunks, axis=0)

    has_any_crop = any(
        "roi_crop" in b.extras and isinstance(b.extras["roi_crop"], np.ndarray) and b.extras["roi_crop"].ndim >= 3
        for b in batches
    )
    if has_any_crop:
        crop_shapes = {
            b.extras["roi_crop"].shape[1:]
            for b in batches
            if "roi_crop" in b.extras and isinstance(b.extras["roi_crop"], np.ndarray) and b.extras["roi_crop"].ndim >= 3
        }
        if len(crop_shapes) == 1:
            crop_tail = next(iter(crop_shapes))
            crop_chunks = []
            crop_valid_chunks = []
            has_any_mask_or_missing = any("roi_crop_valid_mask" in b.extras or "roi_crop" not in b.extras for b in batches)
            for b in batches:
                has_b_crop = (
                    "roi_crop" in b.extras
                    and isinstance(b.extras["roi_crop"], np.ndarray)
                    and b.extras["roi_crop"].shape == (b.num_samples,) + crop_tail
                )
                if has_b_crop:
                    crop_chunks.append(b.extras["roi_crop"].astype(np.uint8, copy=False))
                    if "roi_crop_valid_mask" in b.extras:
                        sub_mask = np.asarray(b.extras["roi_crop_valid_mask"], dtype=np.bool_).reshape(-1)
                        if sub_mask.shape[0] != b.num_samples:
                            raise ValueError(
                                f"roi_crop_valid_mask length {sub_mask.shape[0]} != N={b.num_samples}"
                            )
                        crop_valid_chunks.append(sub_mask)
                    else:
                        crop_valid_chunks.append(np.ones(b.num_samples, dtype=np.bool_))
                else:
                    crop_chunks.append(np.zeros((b.num_samples,) + crop_tail, dtype=np.uint8))
                    crop_valid_chunks.append(np.zeros(b.num_samples, dtype=np.bool_))
            merged_extras["roi_crop"] = np.concatenate(crop_chunks, axis=0)
            if has_any_mask_or_missing:
                merged_extras["roi_crop_valid_mask"] = np.concatenate(crop_valid_chunks, axis=0)
    return StandardFeatureBatch(
        anchor_xyz=np.concatenate([b.anchor_xyz for b in batches], axis=0),
        anchor_radius=np.concatenate([b.anchor_radius for b in batches], axis=0),
        region_feat=np.concatenate(padded_feats, axis=0),
        modality=np.concatenate([b.modality for b in batches], axis=0),
        oracle_semantic=np.concatenate([b.oracle_semantic for b in batches], axis=0),
        latent_phys_targets=np.concatenate([b.latent_phys_targets for b in batches], axis=0),
        view_angle_deg=np.concatenate([b.view_angle_deg for b in batches], axis=0),
        altitude_m=np.concatenate([b.altitude_m for b in batches], axis=0),
        run_id=np.concatenate([b.run_id for b in batches], axis=0),
        site_id=np.concatenate([b.site_id for b in batches], axis=0),
        latent_phys_valid_mask=np.concatenate([b.latent_phys_valid_mask for b in batches], axis=0),
        extras=merged_extras,
    )


def extract_cross_modal_pairs(batch: StandardFeatureBatch) -> List[Tuple[int, int]]:
    """Extract verified cross-modal row index pairs scoped strictly to (site_id, run_id, patch_pair_id)."""
    pair_ids = batch.extras.get("patch_pair_id", None)
    if pair_ids is None:
        return []
    pair_raw = np.asarray(pair_ids, dtype=object).reshape(-1)
    if pair_raw.shape[0] != batch.num_samples:
        raise ValueError(f"patch_pair_id length {pair_raw.shape[0]} != N={batch.num_samples}")

    grouped: Dict[Tuple[str, str, str], Dict[str, int]] = {}
    for idx in range(batch.num_samples):
        pid = _parse_valid_token(pair_raw[idx])
        if pid is None:
            continue
        key = (str(batch.site_id[idx]), str(batch.run_id[idx]), pid)
        mod = str(batch.modality[idx])
        bucket = grouped.setdefault(key, {})
        if mod in bucket:
            raise ValueError(
                f"Ambiguous duplicate modality '{mod}' for correspondence key {key}"
            )
        bucket[mod] = idx

    pairs: List[Tuple[int, int]] = []
    for key in sorted(grouped.keys()):
        mod_map = grouped[key]
        mods_sorted = sorted(mod_map.keys())
        if len(mods_sorted) < 2:
            continue
        for i in range(len(mods_sorted)):
            for j in range(i + 1, len(mods_sorted)):
                pairs.append((mod_map[mods_sorted[i]], mod_map[mods_sorted[j]]))
    return pairs


def _compute_masked_target_stats(
    y: torch.Tensor,
    valid_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-dimension mean and std strictly over valid (annotated) target entries."""
    out_dim = y.shape[1]
    mean = torch.zeros(out_dim, dtype=y.dtype, device=y.device)
    std = torch.ones(out_dim, dtype=y.dtype, device=y.device)
    for d in range(out_dim):
        col_mask = valid_mask[:, d]
        if torch.any(col_mask):
            vals = y[col_mask, d]
            mean[d] = vals.mean()
            if vals.numel() > 1:
                std[d] = torch.clamp(vals.std(unbiased=False), min=1e-4)
            else:
                std[d] = 1.0
    return mean, std


def _masked_smooth_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Smooth L1 loss averaged strictly over valid target entries (preserves grad graph when all masked)."""
    elem = F.smooth_l1_loss(pred, target, reduction="none")
    w = valid_mask.to(dtype=pred.dtype)
    denom = w.sum()
    if denom.item() <= 0.0:
        return (pred * 0.0).sum()
    return (elem * w).sum() / denom


def _masked_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """MSE loss averaged strictly over valid target entries (preserves grad graph when all masked)."""
    elem = F.mse_loss(pred, target, reduction="none")
    w = valid_mask.to(dtype=pred.dtype)
    denom = w.sum()
    if denom.item() <= 0.0:
        return (pred * 0.0).sum()
    return (elem * w).sum() / denom


class NonlinearModalityAdapter(nn.Module):
    """Parameter-efficient nonlinear adapter E_m: R^{D_m} -> R^d (d in [64, 96])."""

    def __init__(
        self,
        in_dim: int,
        latent_dim: int = 96,
        hidden_dim: int = 192,
        dropout: float = 0.05,
        normalize_output: bool = True,
    ) -> None:
        super().__init__()
        if not (64 <= latent_dim <= 96):
            raise ValueError(f"latent_dim must be in [64, 96], got {latent_dim}")
        self.in_dim = int(in_dim)
        self.latent_dim = int(latent_dim)
        self.normalize_output = normalize_output

        self.in_norm = nn.LayerNorm(self.in_dim)
        self.fc1 = nn.Linear(self.in_dim, hidden_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, self.latent_dim)
        self.skip = nn.Linear(self.in_dim, self.latent_dim, bias=False)
        self.out_norm = nn.LayerNorm(self.latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_norm(x)
        delta = self.fc2(self.drop(self.act(self.fc1(h))))
        z = self.out_norm(delta + self.skip(h))
        if self.normalize_output:
            z = F.normalize(z, p=2, dim=-1, eps=1e-6) * math.sqrt(self.latent_dim) / 4.0
        return z

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = self.parameters() if not trainable_only else (p for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in params)


class PhysicsProbeHead(nn.Module):
    """Shared physical probe head predicting normalized [mu, log1p(stiffness), moisture, slip_risk] internally
    while strictly ingesting and exporting raw physical units [mu, stiffness_N_m, moisture, slip_risk]."""

    STIFFNESS_COL_IDX: int = 1

    def __init__(self, latent_dim: int = 96, hidden_dim: int = 96, out_dim: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.register_buffer("target_mean", torch.zeros(out_dim))
        self.register_buffer("target_std", torch.ones(out_dim))
        self.register_buffer("stiffness_log_max", torch.tensor(12.0))

    @classmethod
    def raw_to_internal_targets(cls, y_raw: torch.Tensor) -> torch.Tensor:
        """Transform raw targets into balanced internal space (log1p on raw N/m stiffness)."""
        y_int = y_raw.clone()
        if y_int.shape[-1] > cls.STIFFNESS_COL_IDX:
            y_int[..., cls.STIFFNESS_COL_IDX] = torch.log1p(
                torch.clamp(y_int[..., cls.STIFFNESS_COL_IDX], min=0.0)
            )
        return y_int

    def internal_to_raw_targets(self, y_int: torch.Tensor) -> torch.Tensor:
        """Exact inverse transform from internal space back to raw physical units (N/m stiffness)."""
        y_raw = y_int.clone()
        if y_raw.shape[-1] > self.STIFFNESS_COL_IDX:
            hi = float(self.stiffness_log_max.item())
            y_raw[..., self.STIFFNESS_COL_IDX] = torch.expm1(
                torch.clamp(y_raw[..., self.STIFFNESS_COL_IDX], min=0.0, max=hi)
            )
        return y_raw

    def set_target_stats(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        stiffness_log_max: Optional[float] = None,
    ) -> None:
        self.target_mean.copy_(mean)
        self.target_std.copy_(torch.clamp(std, min=1e-4))
        if stiffness_log_max is not None and math.isfinite(stiffness_log_max) and stiffness_log_max > 0.0:
            self.stiffness_log_max.fill_(float(stiffness_log_max))

    def normalize_targets(self, y_raw: torch.Tensor) -> torch.Tensor:
        y_int = self.raw_to_internal_targets(y_raw)
        return (y_int - self.target_mean) / self.target_std

    def denormalize_preds(self, y_norm: torch.Tensor) -> torch.Tensor:
        y_int = y_norm * self.target_std + self.target_mean
        return self.internal_to_raw_targets(y_int)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class PQ8Codebook(nn.Module):
    """CodeAlign FCF + PQ-8 discrete codebook (8 subspaces x 1024 codewords = 80 bits/region)."""

    def __init__(
        self,
        latent_dim: int = 96,
        num_subspaces: int = 8,
        num_codewords: int = 1024,
        commitment_beta: float = 0.25,
    ) -> None:
        super().__init__()
        if latent_dim % num_subspaces != 0:
            raise ValueError(f"latent_dim={latent_dim} must be divisible by num_subspaces={num_subspaces}")
        if num_codewords != 1024:
            raise ValueError(f"PQ-8 requires 1024 codewords (10-bit indices), got {num_codewords}")

        self.latent_dim = latent_dim
        self.num_subspaces = num_subspaces
        self.sub_dim = latent_dim // num_subspaces
        self.num_codewords = num_codewords
        self.commitment_beta = commitment_beta

        # Initialize well-spread subspace prototypes
        init_codes = torch.randn(num_subspaces, num_codewords, self.sub_dim) * (1.0 / math.sqrt(self.sub_dim))
        self.codebook = nn.Parameter(init_codes)

    @torch.no_grad()
    def init_from_latents(self, z: torch.Tensor, seed: int = 0) -> None:
        """Initialize codewords by sampling / k-means-style seeding from observed latents."""
        if z.shape[0] == 0:
            return
        rng = np.random.default_rng(seed)
        z_sub = z.detach().view(-1, self.num_subspaces, self.sub_dim)
        n = z_sub.shape[0]
        for s in range(self.num_subspaces):
            if n >= self.num_codewords:
                chosen = rng.choice(n, size=self.num_codewords, replace=False)
                self.codebook.data[s].copy_(z_sub[chosen, s])
            else:
                repeats = (self.num_codewords + n - 1) // n
                tiled = z_sub[:, s].repeat(repeats, 1)[: self.num_codewords]
                noise = torch.randn_like(tiled) * 0.05
                self.codebook.data[s].copy_(tiled + noise)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Quantize z -> (z_ste, indices [N, 8], vq_loss)."""
        bsz = z.shape[0]
        z_sub = z.view(bsz, self.num_subspaces, self.sub_dim)  # (N, S, D_s)

        # Squared Euclidean distance per subspace: ||z - c||^2
        z_sq = (z_sub ** 2).sum(dim=-1, keepdim=True)  # (N, S, 1)
        c_sq = (self.codebook ** 2).sum(dim=-1).unsqueeze(0)  # (1, S, K)
        # einsum nsd,skd->nsk
        dot = torch.einsum("nsd,skd->nsk", z_sub, self.codebook)
        dists = z_sq + c_sq - 2.0 * dot  # (N, S, K)
        indices = torch.argmin(dists, dim=-1)  # (N, S)

        # Gather quantized codewords
        s_idx = torch.arange(self.num_subspaces, device=z.device).unsqueeze(0).expand(bsz, -1)
        z_q_sub = self.codebook[s_idx, indices]  # (N, S, D_s)
        z_q = z_q_sub.reshape(bsz, self.latent_dim)

        codebook_loss = F.mse_loss(z_q, z.detach())
        commit_loss = F.mse_loss(z, z_q.detach())
        vq_loss = codebook_loss + self.commitment_beta * commit_loss

        z_ste = z + (z_q - z).detach()
        return z_ste, indices, vq_loss

    @torch.no_grad()
    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        """Reconstruct latent tensor (N, d) from integer indices (N, 8)."""
        bsz = indices.shape[0]
        s_idx = torch.arange(self.num_subspaces, device=indices.device).unsqueeze(0).expand(bsz, -1)
        z_q_sub = self.codebook[s_idx, indices.long()]
        return z_q_sub.reshape(bsz, self.latent_dim)


def pack_anchor_metadata(
    anchor_xyz: np.ndarray,
    anchor_radius: np.ndarray,
    flags: Optional[np.ndarray] = None,
) -> bytes:
    """Pack N regions into exact 10B/region metadata: 3x float16 xyz (6B) + float16 radius (2B) + uint16 flags (2B)."""
    xyz = np.asarray(anchor_xyz, dtype=np.float16).reshape(-1, 3)
    rad = np.asarray(anchor_radius, dtype=np.float16).reshape(-1, 1)
    n = xyz.shape[0]
    if flags is None:
        flg = np.zeros((n, 1), dtype=np.uint16)
    else:
        flg = np.asarray(flags, dtype=np.uint16).reshape(n, 1)

    buf = bytearray()
    for i in range(n):
        buf.extend(xyz[i].tobytes())
        buf.extend(rad[i].tobytes())
        buf.extend(flg[i].tobytes())
    return bytes(buf)


def unpack_anchor_metadata(meta_bytes: bytes, num_regions: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack exact 10B/region metadata back into (anchor_xyz, anchor_radius, flags)."""
    expected = num_regions * 10
    if len(meta_bytes) != expected:
        raise ValueError(f"Expected {expected} metadata bytes for {num_regions} regions, got {len(meta_bytes)}")
    xyz = np.zeros((num_regions, 3), dtype=np.float32)
    rad = np.zeros((num_regions,), dtype=np.float32)
    flg = np.zeros((num_regions,), dtype=np.uint16)
    mv = memoryview(meta_bytes)
    for i in range(num_regions):
        off = i * 10
        xyz[i] = np.frombuffer(mv[off : off + 6], dtype=np.float16).astype(np.float32)
        rad[i] = float(np.frombuffer(mv[off + 6 : off + 8], dtype=np.float16)[0])
        flg[i] = int(np.frombuffer(mv[off + 8 : off + 10], dtype=np.uint16)[0])
    return xyz, rad, flg


def pack_pq8_indices(indices: np.ndarray) -> bytes:
    """Bit-pack (N, 8) 10-bit PQ indices [0..1023] into exact 10 bytes per region (80 bits)."""
    idx = np.asarray(indices, dtype=np.uint32)
    if idx.ndim != 2 or idx.shape[1] != 8:
        raise ValueError(f"Expected PQ-8 indices shape (N, 8), got {idx.shape}")
    if np.any((idx < 0) | (idx >= 1024)):
        raise ValueError("PQ-8 indices must lie in [0, 1023]")

    out = bytearray(idx.shape[0] * 10)
    for row_i in range(idx.shape[0]):
        val = 0
        for s in range(8):
            val |= int(idx[row_i, s]) << (10 * s)
        out[row_i * 10 : (row_i + 1) * 10] = val.to_bytes(10, byteorder="little", signed=False)
    return bytes(out)


def unpack_pq8_indices(code_bytes: bytes, num_regions: int) -> np.ndarray:
    """Unpack exact 10-byte-per-region PQ-8 payload into (N, 8) integer indices."""
    expected = num_regions * 10
    if len(code_bytes) != expected:
        raise ValueError(f"Expected {expected} PQ-8 code bytes, got {len(code_bytes)}")
    out = np.zeros((num_regions, 8), dtype=np.int64)
    mv = memoryview(code_bytes)
    for row_i in range(num_regions):
        val = int.from_bytes(mv[row_i * 10 : (row_i + 1) * 10], byteorder="little", signed=False)
        for s in range(8):
            out[row_i, s] = (val >> (10 * s)) & 0x3FF
    return out


class CodecPacketizer:
    """Bit-exact PQ-8 (10B + 10B) and INT8 (dB + 10B) packet encoder/decoder with BandwidthLedger check."""

    def __init__(
        self,
        latent_dim: int = 96,
        int8_clip: float = 2.0,
        broadcast_hz: float = 5.0,
    ) -> None:
        self.latent_dim = latent_dim
        self.int8_clip = float(int8_clip)
        self.broadcast_hz = float(broadcast_hz)

    def encode_pq8_frame(
        self,
        indices: np.ndarray,
        anchor_xyz: np.ndarray,
        anchor_radius: np.ndarray,
        flags: Optional[np.ndarray] = None,
    ) -> Tuple[bytes, Dict[str, Any]]:
        n = int(indices.shape[0])
        code_bytes = pack_pq8_indices(indices)
        meta_bytes = pack_anchor_metadata(anchor_xyz, anchor_radius, flags)
        packet = bytearray(n * 20)
        for i in range(n):
            packet[i * 20 : i * 20 + 10] = code_bytes[i * 10 : (i + 1) * 10]
            packet[i * 20 + 10 : (i + 1) * 20] = meta_bytes[i * 10 : (i + 1) * 10]
        raw = bytes(packet)
        ledger = BandwidthLedger(
            num_regions=n,
            latent_dim=self.latent_dim,
            pq_subspaces=8,
            pq_bits_per_subspace=10,
            anchor_metadata_bytes=10,
            broadcast_hz=self.broadcast_hz,
        )
        assert len(raw) == ledger.pq8_payload_bytes()
        stats = {
            "mode": "pq8",
            "actual_bytes": len(raw),
            "ledger_bytes": ledger.pq8_payload_bytes(),
            "kb_per_frame_1000": round(len(raw) / 1000.0, 3),
            "kb_per_frame_1024": round(len(raw) / 1024.0, 3),
            "kbps_at_5hz": round(len(raw) * 8.0 * self.broadcast_hz / 1000.0, 2),
        }
        return raw, stats

    def decode_pq8_frame(
        self,
        packet: bytes,
        num_regions: int,
        codebook: PQ8Codebook,
    ) -> Tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
        expected = num_regions * 20
        if len(packet) != expected:
            raise ValueError(f"Expected {expected} bytes for {num_regions} PQ-8 regions, got {len(packet)}")
        code_buf = bytearray(num_regions * 10)
        meta_buf = bytearray(num_regions * 10)
        mv = memoryview(packet)
        for i in range(num_regions):
            code_buf[i * 10 : (i + 1) * 10] = mv[i * 20 : i * 20 + 10]
            meta_buf[i * 10 : (i + 1) * 10] = mv[i * 20 + 10 : (i + 1) * 20]
        idx_np = unpack_pq8_indices(bytes(code_buf), num_regions)
        xyz, rad, flg = unpack_anchor_metadata(bytes(meta_buf), num_regions)
        device = codebook.codebook.device
        z_q = codebook.decode_indices(torch.from_numpy(idx_np).to(device))
        return z_q, xyz, rad, flg

    def encode_int8_frame(
        self,
        z: np.ndarray,
        anchor_xyz: np.ndarray,
        anchor_radius: np.ndarray,
        flags: Optional[np.ndarray] = None,
    ) -> Tuple[bytes, Dict[str, Any]]:
        z_arr = np.asarray(z, dtype=np.float32)
        n, d = z_arr.shape
        if d != self.latent_dim:
            raise ValueError(f"Expected latent_dim={self.latent_dim}, got {d}")
        scaled = np.clip(z_arr / self.int8_clip, -1.0, 1.0)
        q = np.rint(scaled * 127.0).astype(np.int8)
        meta_bytes = pack_anchor_metadata(anchor_xyz, anchor_radius, flags)
        stride = d + 10
        packet = bytearray(n * stride)
        for i in range(n):
            packet[i * stride : i * stride + d] = q[i].tobytes()
            packet[i * stride + d : (i + 1) * stride] = meta_bytes[i * 10 : (i + 1) * 10]
        raw = bytes(packet)
        ledger = BandwidthLedger(
            num_regions=n,
            latent_dim=d,
            pq_subspaces=8,
            pq_bits_per_subspace=10,
            anchor_metadata_bytes=10,
            broadcast_hz=self.broadcast_hz,
        )
        assert len(raw) == ledger.int8_payload_bytes()
        stats = {
            "mode": "int8",
            "actual_bytes": len(raw),
            "ledger_bytes": ledger.int8_payload_bytes(),
            "kb_per_frame_1000": round(len(raw) / 1000.0, 3),
            "kb_per_frame_1024": round(len(raw) / 1024.0, 3),
            "kbps_at_5hz": round(len(raw) * 8.0 * self.broadcast_hz / 1000.0, 2),
        }
        return raw, stats

    def decode_int8_frame(
        self,
        packet: bytes,
        num_regions: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d = self.latent_dim
        stride = d + 10
        expected = num_regions * stride
        if len(packet) != expected:
            raise ValueError(f"Expected {expected} bytes for {num_regions} INT8 regions, got {len(packet)}")
        z_out = np.zeros((num_regions, d), dtype=np.float32)
        meta_buf = bytearray(num_regions * 10)
        mv = memoryview(packet)
        for i in range(num_regions):
            q = np.frombuffer(mv[i * stride : i * stride + d], dtype=np.int8).astype(np.float32)
            z_out[i] = (q / 127.0) * self.int8_clip
            meta_buf[i * 10 : (i + 1) * 10] = mv[i * stride + d : (i + 1) * stride]
        xyz, rad, flg = unpack_anchor_metadata(bytes(meta_buf), num_regions)
        return z_out, xyz, rad, flg


def verify_bandwidth_envelope(
    num_regions_pq8: int = 50,
    num_regions_int8: int = 64,
    latent_dim: int = 96,
    broadcast_hz: float = 5.0,
) -> Dict[str, Any]:
    """Verify exact payload accounting across the 1.00 - 6.88 KB/frame (40.0 - 275.2 kbps @ 5 Hz) envelope."""
    pq8_ledger = BandwidthLedger(
        num_regions=num_regions_pq8,
        latent_dim=latent_dim,
        broadcast_hz=broadcast_hz,
    )
    pq8_64_ledger = BandwidthLedger(
        num_regions=64,
        latent_dim=latent_dim,
        broadcast_hz=broadcast_hz,
    )
    int8_ledger = BandwidthLedger(
        num_regions=num_regions_int8,
        latent_dim=latent_dim,
        broadcast_hz=broadcast_hz,
    )

    pq8_min_b = pq8_ledger.pq8_payload_bytes()
    pq8_64_b = pq8_64_ledger.pq8_payload_bytes()
    int8_max_b = int8_ledger.int8_payload_bytes()

    pq8_min_kb = pq8_min_b / 1000.0
    pq8_64_kb = pq8_64_b / 1000.0
    int8_max_kb = int8_max_b / 1000.0

    pq8_min_kbps = pq8_min_b * 8.0 * broadcast_hz / 1000.0
    int8_max_kbps = int8_max_b * 8.0 * broadcast_hz / 1000.0

    # Bit-exact roundtrip verification on synthetic random payload
    rng = np.random.default_rng(42)
    packetizer = CodecPacketizer(latent_dim=latent_dim, broadcast_hz=broadcast_hz)
    idx_dummy = rng.integers(0, 1024, size=(num_regions_pq8, 8), dtype=np.int64)
    xyz_dummy = rng.uniform(-20.0, 20.0, size=(num_regions_pq8, 3)).astype(np.float32)
    rad_dummy = rng.uniform(2.0, 5.0, size=(num_regions_pq8,)).astype(np.float32)
    flg_dummy = rng.integers(0, 65536, size=(num_regions_pq8,), dtype=np.uint16)
    pq_raw, pq_stats = packetizer.encode_pq8_frame(idx_dummy, xyz_dummy, rad_dummy, flags=flg_dummy)
    cb_dummy = PQ8Codebook(latent_dim=latent_dim)
    z_dec_pq, xyz_dec_pq, rad_dec_pq, flg_dec_pq = packetizer.decode_pq8_frame(
        pq_raw, num_regions_pq8, cb_dummy
    )

    # Extract raw wire code bytes to verify exact bit-level PQ index round-trip
    code_buf = bytearray(num_regions_pq8 * 10)
    mv_pq = memoryview(pq_raw)
    for i in range(num_regions_pq8):
        code_buf[i * 10 : (i + 1) * 10] = mv_pq[i * 20 : i * 20 + 10]
    idx_dec = unpack_pq8_indices(bytes(code_buf), num_regions_pq8)
    expected_z_pq = cb_dummy.decode_indices(torch.from_numpy(idx_dummy))

    pq8_indices_exact = bool(np.array_equal(idx_dec, idx_dummy))
    pq8_latent_exact = bool(torch.equal(z_dec_pq, expected_z_pq))
    pq8_meta_exact = bool(
        np.array_equal(xyz_dec_pq, xyz_dummy.astype(np.float16).astype(np.float32))
        and np.array_equal(rad_dec_pq, rad_dummy.astype(np.float16).astype(np.float32))
        and np.array_equal(flg_dec_pq, flg_dummy)
    )
    if not (pq8_indices_exact and pq8_latent_exact and pq8_meta_exact):
        raise AssertionError(
            f"PQ-8 bit-exact roundtrip failed: indices={pq8_indices_exact}, "
            f"latent={pq8_latent_exact}, meta={pq8_meta_exact}"
        )

    z_dummy = rng.uniform(-1.5, 1.5, size=(num_regions_int8, latent_dim)).astype(np.float32)
    xyz64 = rng.uniform(-20.0, 20.0, size=(num_regions_int8, 3)).astype(np.float32)
    rad64 = rng.uniform(2.0, 5.0, size=(num_regions_int8,)).astype(np.float32)
    flg64 = rng.integers(0, 65536, size=(num_regions_int8,), dtype=np.uint16)
    int8_raw, int8_stats = packetizer.encode_int8_frame(z_dummy, xyz64, rad64, flags=flg64)
    z_dec, xyz_dec_i8, rad_dec_i8, flg_dec_i8 = packetizer.decode_int8_frame(int8_raw, num_regions_int8)
    expected_q = np.rint(np.clip(z_dummy / packetizer.int8_clip, -1.0, 1.0) * 127.0).astype(np.int8)
    expected_z_i8 = (expected_q.astype(np.float32) / 127.0) * packetizer.int8_clip
    int8_payload_exact = bool(np.array_equal(z_dec, expected_z_i8))
    int8_meta_exact = bool(
        np.array_equal(xyz_dec_i8, xyz64.astype(np.float16).astype(np.float32))
        and np.array_equal(rad_dec_i8, rad64.astype(np.float16).astype(np.float32))
        and np.array_equal(flg_dec_i8, flg64)
    )
    if not (int8_payload_exact and int8_meta_exact):
        raise AssertionError(
            f"INT8 bit-exact roundtrip failed: payload={int8_payload_exact}, meta={int8_meta_exact}"
        )
    int8_mae = float(np.mean(np.abs(z_dummy - z_dec)))

    return {
        "pq8_50_regions_bytes": pq8_min_b,
        "pq8_50_regions_kb": round(pq8_min_kb, 2),
        "pq8_50_regions_kbps_at_5hz": round(pq8_min_kbps, 1),
        "pq8_64_regions_bytes": pq8_64_b,
        "pq8_64_regions_kb": round(pq8_64_kb, 2),
        "pq8_64_regions_kib": pq8_64_ledger.summary()["pq8_kb_per_frame"],
        "int8_64_regions_bytes": int8_max_b,
        "int8_64_regions_kb": round(int8_max_kb, 2),
        "int8_64_regions_kib": int8_ledger.summary()["int8_kb_per_frame"],
        "int8_64_regions_kbps_at_5hz": round(int8_max_kbps, 1),
        "int8_reconstruction_mae": int8_mae,
        "pq8_actual_packet_bytes": pq_stats["actual_bytes"],
        "int8_actual_packet_bytes": int8_stats["actual_bytes"],
        "pq8_bit_exact_roundtrip": pq8_indices_exact and pq8_latent_exact and pq8_meta_exact,
        "int8_wire_exact_roundtrip": int8_payload_exact and int8_meta_exact,
        "within_target_envelope": (
            pq8_min_kb >= 1.00
            and int8_max_kb <= 6.88
            and pq8_min_kbps >= 40.0
            and int8_max_kbps <= 275.2
            and pq8_indices_exact
            and pq8_latent_exact
            and pq8_meta_exact
            and int8_payload_exact
            and int8_meta_exact
        ),
    }


@dataclass
class JPEGBaselineResult:
    """Equal-byte JPEG compression output with strict <= budget byte verification."""

    compressed_bytes: bytes
    byte_count: int
    target_max_bytes: int
    quality_used: int
    scale_used: float
    decoded_rgb: np.ndarray  # uint8 (H, W, 3)

    @property
    def within_budget(self) -> bool:
        return self.byte_count <= self.target_max_bytes


class EqualByteJPEGBaseline:
    """Compress aerial ROI image/frame crops to strictly <= 10 KB/frame and <= 7 KB/frame."""

    def __init__(self, min_quality: int = 5, max_quality: int = 95) -> None:
        self.min_quality = min_quality
        self.max_quality = max_quality

    @staticmethod
    def _to_pil(image: np.ndarray) -> Image.Image:
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                if arr.size > 0 and float(np.nanmax(arr)) <= 1.0:
                    arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
                else:
                    arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
            elif np.issubdtype(arr.dtype, np.unsignedinteger):
                max_val = float(np.iinfo(arr.dtype).max)
                arr = np.clip(arr.astype(np.float32) * (255.0 / max_val), 0.0, 255.0).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        return Image.fromarray(arr[:, :, :3], mode="RGB")

    @staticmethod
    def _encode_jpeg_bytes(pil_img: Image.Image, quality: int) -> bytes:
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=int(quality), optimize=True)
        return buf.getvalue()

    def compress_to_budget(
        self,
        image: np.ndarray,
        max_bytes: int,
    ) -> JPEGBaselineResult:
        """Binary-search JPEG quality (and downscale if needed) so len(bytes) <= max_bytes strictly."""
        orig_pil = self._to_pil(image)
        orig_w, orig_h = orig_pil.size
        scale = 1.0

        while scale >= 0.12:
            if scale < 1.0:
                new_w = max(8, int(round(orig_w * scale)))
                new_h = max(8, int(round(orig_h * scale)))
                cand_pil = orig_pil.resize((new_w, new_h), Image.Resampling.BILINEAR)
            else:
                cand_pil = orig_pil

            # Check lowest quality first at current scale
            min_bytes = self._encode_jpeg_bytes(cand_pil, self.min_quality)
            if len(min_bytes) > max_bytes:
                scale *= 0.78
                continue

            # Binary search highest quality <= max_bytes
            lo, hi = self.min_quality, self.max_quality
            best_q = self.min_quality
            best_bytes = min_bytes
            while lo <= hi:
                mid = (lo + hi) // 2
                raw = self._encode_jpeg_bytes(cand_pil, mid)
                if len(raw) <= max_bytes:
                    best_q = mid
                    best_bytes = raw
                    lo = mid + 1
                else:
                    hi = mid - 1

            dec_pil = Image.open(io.BytesIO(best_bytes)).convert("RGB")
            if dec_pil.size != (orig_w, orig_h):
                dec_pil = dec_pil.resize((orig_w, orig_h), Image.Resampling.BILINEAR)
            dec_np = np.asarray(dec_pil, dtype=np.uint8)
            assert len(best_bytes) <= max_bytes
            return JPEGBaselineResult(
                compressed_bytes=best_bytes,
                byte_count=len(best_bytes),
                target_max_bytes=max_bytes,
                quality_used=best_q,
                scale_used=scale,
                decoded_rgb=dec_np,
            )

        raise RuntimeError(f"Unable to compress image under strict budget max_bytes={max_bytes}")

    def compress_frame_10kb_and_7kb(
        self,
        frame_rgb: np.ndarray,
        decimal_kb: bool = True,
    ) -> Dict[str, JPEGBaselineResult]:
        """Compress a full frame or packed ROI mosaic under <=10 KB and <=7 KB budgets."""
        unit = 1000 if decimal_kb else 1024
        return {
            "jpeg_10kb": self.compress_to_budget(frame_rgb, max_bytes=10 * unit),
            "jpeg_7kb": self.compress_to_budget(frame_rgb, max_bytes=7 * unit),
        }


class FFMAligner(nn.Module):
    """Physics-Anchored Final Feature Matching (FFM) + CodeAlign FCF + PQ-8 aligner."""

    def __init__(
        self,
        modality_dims: Dict[str, int],
        latent_dim: int = 96,
        hidden_dim: int = 192,
        use_pq8: bool = True,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.modality_dims = dict(modality_dims)
        self.latent_dim = latent_dim
        self.use_pq8 = use_pq8

        self.adapters = nn.ModuleDict(
            {
                mod: NonlinearModalityAdapter(
                    in_dim=dim,
                    latent_dim=latent_dim,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                )
                for mod, dim in sorted(modality_dims.items())
            }
        )
        self.probe_head = PhysicsProbeHead(latent_dim=latent_dim, hidden_dim=latent_dim, out_dim=4)
        self.codebook = PQ8Codebook(latent_dim=latent_dim) if use_pq8 else None

    def encode(
        self,
        region_feat: torch.Tensor,
        modalities: Sequence[str],
        quantize: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Encode heterogeneous modality features into shared sub-semantic physics space R^d."""
        bsz = region_feat.shape[0]
        device = region_feat.device
        z_out = torch.zeros((bsz, self.latent_dim), dtype=region_feat.dtype, device=device)

        mod_arr = np.asarray(modalities, dtype=str)
        for mod in np.unique(mod_arr):
            if mod not in self.adapters:
                raise KeyError(f"Unknown modality '{mod}'; registered: {list(self.adapters.keys())}")
            idx_np = np.where(mod_arr == mod)[0]
            idx_t = torch.from_numpy(idx_np).to(device)
            in_dim = self.modality_dims[str(mod)]
            z_mod = self.adapters[str(mod)](region_feat[idx_t, :in_dim])
            z_out[idx_t] = z_mod

        if quantize and self.codebook is not None:
            z_q, pq_idx, vq_loss = self.codebook(z_out)
            return {"z_cont": z_out, "z_phys": z_q, "pq_indices": pq_idx, "vq_loss": vq_loss}
        return {
            "z_cont": z_out,
            "z_phys": z_out,
            "pq_indices": None,
            "vq_loss": torch.tensor(0.0, device=device),
        }

    def predict_physics(self, z_phys: torch.Tensor, denormalize: bool = True) -> torch.Tensor:
        y_norm = self.probe_head(z_phys)
        return self.probe_head.denormalize_preds(y_norm) if denormalize else y_norm

    def total_adapter_parameters(self) -> int:
        return sum(a.num_parameters() for a in self.adapters.values())


def _compute_intra_semantic_separation_loss(
    z: torch.Tensor,
    y_norm: torch.Tensor,
    oracle_semantic: np.ndarray,
    valid_mask: Optional[torch.Tensor] = None,
    modalities: Optional[np.ndarray] = None,
    margin: float = 1.0,
) -> torch.Tensor:
    """Encourage same-semantic / opposite-physics patches to separate cleanly within each modality in R^d.

    Scoped within-modality when `modalities` is provided so cross-modal alignment stays strictly
    governed by asymmetric stop-grad FFM (never pulling an informative umwelt toward a blind one).
    """
    bsz = z.shape[0]
    if bsz < 4:
        return (z * 0.0).sum()

    z_dist = torch.cdist(z, z, p=2)  # (B, B)
    if valid_mask is not None and not torch.all(valid_mask):
        vm = valid_mask.to(dtype=y_norm.dtype)
        diff = y_norm[:, None, :] - y_norm[None, :, :]  # (B, B, D)
        both_valid = vm[:, None, :] * vm[None, :, :]  # (B, B, D)
        n_valid = both_valid.sum(dim=-1)  # (B, B)
        sq = ((diff ** 2) * both_valid).sum(dim=-1)
        scale = float(y_norm.shape[1]) / torch.clamp(n_valid, min=1.0)
        y_dist = torch.sqrt(torch.clamp(sq * scale, min=0.0) + 1e-12)
        pair_has_phys = n_valid >= 1.0
    else:
        y_dist = torch.cdist(y_norm, y_norm, p=2)  # (B, B)
        pair_has_phys = torch.ones((bsz, bsz), dtype=torch.bool, device=z.device)

    sem_eq = torch.from_numpy(
        (oracle_semantic[:, None] == oracle_semantic[None, :]).astype(np.bool_)
    ).to(z.device)
    eye = torch.eye(bsz, dtype=torch.bool, device=z.device)
    valid = sem_eq & (~eye) & pair_has_phys
    if modalities is not None:
        mod_arr = np.asarray(modalities).astype(str)
        mod_eq = torch.from_numpy((mod_arr[:, None] == mod_arr[None, :]).astype(np.bool_)).to(z.device)
        valid = valid & mod_eq
    if not torch.any(valid):
        return (z * 0.0).sum()

    # Opposite physics within same semantic class (high target distance)
    opp_mask = valid & (y_dist > 1.2)
    same_mask = valid & (y_dist < 0.45)

    loss = (z * 0.0).sum()
    if torch.any(opp_mask):
        loss = loss + F.relu(margin - z_dist[opp_mask]).mean()
    if torch.any(same_mask):
        loss = loss + 0.5 * (z_dist[same_mask] ** 2).mean()
    return loss


def _estimate_modality_generalization_mse(
    train_batch: StandardFeatureBatch,
    modality_dims: Dict[str, int],
    y_norm_np: np.ndarray,
    valid_mask_np: np.ndarray,
    ridge_alpha: float = 10.0,
) -> Dict[str, float]:
    """Estimate out-of-run physical generalization MSE per modality strictly inside `train_batch`.

    Uses run-grouped K-fold dual Ridge regression (no eval leakage, immune to high-D training
    memorization) to identify which modality is the physically informative stop-gradient anchor.
    """
    present = sorted(set(train_batch.modality.tolist()))
    out: Dict[str, float] = {}
    for mod in present:
        m_idx = np.where(train_batch.modality == mod)[0]
        if len(m_idx) < 6:
            out[mod] = 1.0
            continue
        in_dim = int(modality_dims[mod])
        X = train_batch.region_feat[m_idx, :in_dim].astype(np.float64)
        Y = y_norm_np[m_idx].astype(np.float64)
        M = valid_mask_np[m_idx].astype(np.bool_)
        runs = train_batch.run_id[m_idx]
        uniq_runs = sorted(set(runs.tolist()))
        if len(uniq_runs) < 2:
            # Fewer than 2 distinct training runs -> cannot measure out-of-run generalization;
            # return neutral fallback instead of scoring within-run row-index memorization.
            out[mod] = 1.0
            continue
        # Up to 4 run-grouped folds strictly within train_batch
        n_folds = min(4, len(uniq_runs))
        fold_assign = np.array([uniq_runs.index(r) % n_folds for r in runs.tolist()], dtype=np.int64)

        sq_err_sum = 0.0
        cnt_sum = 0
        num_cols = int(Y.shape[1]) if Y.ndim == 2 else 1
        alpha_scaled = ridge_alpha * float(max(in_dim, 1)) / 64.0
        for f_id in range(n_folds):
            va = fold_assign == f_id
            tr = ~va
            if not (np.any(tr) and np.any(va)):
                continue
            X_tr_all, X_va_all = X[tr], X[va]
            Y_tr_all, Y_va_all = Y[tr], Y[va]
            M_tr_all, M_va_all = M[tr], M[va]
            # Solve dual Ridge strictly per target column restricted to valid_mask[:, c] rows
            # so partially masked targets never bias ridge slopes toward zero.
            for c in range(num_cols):
                va_c = M_va_all[:, c]
                if not np.any(va_c):
                    continue
                tr_c = M_tr_all[:, c]
                n_tr_c = int(np.sum(tr_c))
                if n_tr_c < 2:
                    continue
                X_tr_c = X_tr_all[tr_c]
                y_tr_c = Y_tr_all[tr_c, c]
                X_va_c = X_va_all[va_c]
                y_va_c = Y_va_all[va_c, c]
                mu_x = X_tr_c.mean(axis=0, keepdims=True)
                sd_x = np.maximum(X_tr_c.std(axis=0, keepdims=True), 1e-4)
                X_tr_n = (X_tr_c - mu_x) / sd_x
                X_va_n = (X_va_c - mu_x) / sd_x
                gram = X_tr_n @ X_tr_n.T + alpha_scaled * np.eye(n_tr_c)
                try:
                    dual_w = np.linalg.solve(gram, y_tr_c)
                    pred_va_c = (X_va_n @ X_tr_n.T) @ dual_w
                except np.linalg.LinAlgError:
                    pred_va_c = np.zeros_like(y_va_c)
                sq_err_sum += float(np.sum((pred_va_c - y_va_c) ** 2))
                cnt_sum += int(y_va_c.shape[0])
        out[mod] = (sq_err_sum / float(cnt_sum)) if cnt_sum > 0 else 1.0
    return out


def train_ffm_aligner(
    train_batch: StandardFeatureBatch,
    modality_dims: Dict[str, int],
    latent_dim: int = 96,
    hidden_dim: int = 192,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 2e-3,
    use_pq8: bool = True,
    freeze_probe_after_warmup: bool = True,
    require_cross_modal_pairs: bool = True,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> Tuple[FFMAligner, Dict[str, float]]:
    """Train Physics-Anchored FFM adapters + FCF PQ-8 codebook on a leak-free training batch."""
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if use_pq8 and epochs < 2:
        raise ValueError(
            f"train_ffm_aligner with use_pq8=True requires epochs >= 2 to reserve >=1 warmup and >=1 quantized epoch, got {epochs}"
        )

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = select_safe_device(prefer_gpu=False, requested_device=device)

    present_modalities = sorted(set(train_batch.modality.tolist()))
    cross_modal_pairs = extract_cross_modal_pairs(train_batch)
    if require_cross_modal_pairs and len(present_modalities) > 1 and len(cross_modal_pairs) == 0:
        raise ValueError(
            "Multi-modal FFM training requires >=1 verified cross-modal correspondence via 'patch_pair_id' "
            f"(present modalities: {present_modalities})"
        )

    model = FFMAligner(
        modality_dims=modality_dims,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        use_pq8=use_pq8,
        dropout=0.10,
    ).to(dev)

    y_all = torch.from_numpy(train_batch.latent_phys_targets).to(dev)
    mask_all = torch.from_numpy(train_batch.latent_phys_valid_mask).to(dev)
    y_all_int = model.probe_head.raw_to_internal_targets(y_all)
    y_mean, y_std = _compute_masked_target_stats(y_all_int, mask_all)
    stiff_valid = mask_all[:, PhysicsProbeHead.STIFFNESS_COL_IDX]
    stiff_log_max = (
        float(y_all_int[stiff_valid, PhysicsProbeHead.STIFFNESS_COL_IDX].max().item()) + 0.25
        if torch.any(stiff_valid)
        else 12.0
    )
    model.probe_head.set_target_stats(y_mean, y_std, stiffness_log_max=stiff_log_max)

    # Leak-free internal run-CV generalization MSE per modality (prevents blind high-D memorization from hijacking anchor)
    y_norm_all_np = model.probe_head.normalize_targets(y_all).detach().cpu().numpy()
    mod_cv_mse = _estimate_modality_generalization_mse(
        train_batch, modality_dims, y_norm_all_np, train_batch.latent_phys_valid_mask
    )
    min_cv_mse = max(min(mod_cv_mse.values()) if mod_cv_mse else 1.0, 1e-4)
    mod_probe_weight = {
        m: float(np.clip((min_cv_mse / max(err, 1e-4)) ** 2, 0.08, 1.0))
        for m, err in mod_cv_mse.items()
    }

    x_all = torch.from_numpy(train_batch.region_feat).to(dev)
    mods_all = train_batch.modality
    sems_all = train_batch.oracle_semantic
    n = train_batch.num_samples

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-3)
    if use_pq8:
        # Always reserve >=1 warmup epoch and >=1 quantized codebook training epoch
        warmup_epochs = min(max(5, epochs // 4), epochs - 1) if epochs >= 6 else max(1, epochs // 2)
        warmup_epochs = min(warmup_epochs, epochs - 1)
    else:
        warmup_epochs = epochs
    codebook_seeded = False
    rng = np.random.default_rng(seed)

    pairs_arr = np.asarray(cross_modal_pairs, dtype=np.int64) if cross_modal_pairs else np.zeros((0, 2), dtype=np.int64)
    pairs_per_batch = max(1, batch_size // 2)

    last_losses: Dict[str, float] = {}
    for epoch in range(epochs):
        if freeze_probe_after_warmup and use_pq8 and epoch == warmup_epochs:
            for p in model.probe_head.parameters():
                p.requires_grad_(False)

        if use_pq8 and (not codebook_seeded) and epoch == warmup_epochs:
            with torch.no_grad():
                enc_init = model.encode(x_all, mods_all, quantize=False)
                model.codebook.init_from_latents(enc_init["z_cont"], seed=seed)
            codebook_seeded = True

        epoch_loss = 0.0
        epoch_pair_loss = 0.0
        steps = 0
        use_q = use_pq8 and (epoch >= warmup_epochs)

        if len(pairs_arr) > 0:
            # Explicit cross-modal pair batching: every minibatch keeps matched cross-modal rows co-located
            pair_perm = rng.permutation(len(pairs_arr))
            for start in range(0, len(pairs_arr), pairs_per_batch):
                batch_pairs = pairs_arr[pair_perm[start : start + pairs_per_batch]]
                k = len(batch_pairs)
                idx = np.concatenate([batch_pairs[:, 0], batch_pairs[:, 1]], axis=0)
                idx_t = torch.from_numpy(idx).to(dev)
                xb = x_all[idx_t]
                yb_norm = model.probe_head.normalize_targets(y_all[idx_t])
                mb_valid = mask_all[idx_t]
                mb = mods_all[idx]
                sb = sems_all[idx]

                enc = model.encode(xb, mb, quantize=use_q)
                z_cont = enc["z_cont"]
                z_phys = enc["z_phys"]

                pred_cont = model.probe_head(z_cont)
                # Generalization-weighted physics loss: anchor modality drives probe_head cleanly without blind-modality corruption
                row_mod_w = torch.tensor(
                    [mod_probe_weight.get(str(m), 1.0) for m in mb.tolist()],
                    dtype=pred_cont.dtype,
                    device=dev,
                ).unsqueeze(-1)
                eff_w = mb_valid.to(dtype=pred_cont.dtype) * row_mod_w
                denom_phys = eff_w.sum()
                if denom_phys.item() > 0.0:
                    loss_phys = (F.smooth_l1_loss(pred_cont, yb_norm, reduction="none") * eff_w).sum() / denom_phys
                else:
                    loss_phys = (pred_cont * 0.0).sum()

                if use_q:
                    pred_q = model.probe_head(z_phys)
                    if denom_phys.item() > 0.0:
                        loss_fcf_sup = (F.smooth_l1_loss(pred_q, yb_norm, reduction="none") * eff_w).sum() / denom_phys
                    else:
                        loss_fcf_sup = (pred_q * 0.0).sum()
                    loss_fcf = loss_fcf_sup + 0.5 * F.mse_loss(pred_q, pred_cont.detach())
                else:
                    loss_fcf = (z_cont * 0.0).sum()

                # Asymmetric Stop-Gradient Cross-Umwelt FFM anchored by out-of-run generalization MSE:
                # Informative anchor modality is strictly detached; weaker/blind modality aligns one-way toward it.
                pred_a, pred_b = pred_cont[:k], pred_cont[k:]
                z_a, z_b = z_cont[:k], z_cont[k:]
                mods_a, mods_b = mb[:k], mb[k:]
                a_is_anchor = np.array(
                    [mod_cv_mse.get(str(ma), 1.0) <= mod_cv_mse.get(str(m_b), 1.0) for ma, m_b in zip(mods_a, mods_b)],
                    dtype=np.bool_,
                )
                a_anchor_t = torch.from_numpy(a_is_anchor).to(dev).unsqueeze(-1)
                z_anchor = torch.where(a_anchor_t, z_a, z_b).detach()
                z_weak = torch.where(a_anchor_t, z_b, z_a)
                pred_anchor = torch.where(a_anchor_t, pred_a, pred_b).detach()
                pred_weak = torch.where(a_anchor_t, pred_b, pred_a)
                loss_ffm_pair = F.mse_loss(pred_weak, pred_anchor) + 0.25 * (
                    1.0 - F.cosine_similarity(z_weak, z_anchor, dim=-1).mean()
                )

                loss_sep = _compute_intra_semantic_separation_loss(
                    z_cont, yb_norm, sb, valid_mask=mb_valid, modalities=mb
                )
                total_loss = (
                    loss_phys
                    + 0.6 * loss_fcf
                    + 0.4 * loss_ffm_pair
                    + 0.35 * loss_sep
                    + 0.25 * enc["vq_loss"]
                )

                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

                epoch_loss += float(total_loss.item())
                epoch_pair_loss += float(loss_ffm_pair.item())
                steps += 1
        else:
            # Single-modality fallback when no cross-modal pairs exist
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                idx_t = torch.from_numpy(idx).to(dev)
                xb = x_all[idx_t]
                yb_norm = model.probe_head.normalize_targets(y_all[idx_t])
                mb_valid = mask_all[idx_t]
                mb = mods_all[idx]
                sb = sems_all[idx]

                enc = model.encode(xb, mb, quantize=use_q)
                z_cont = enc["z_cont"]
                z_phys = enc["z_phys"]

                pred_cont = model.probe_head(z_cont)
                loss_phys = _masked_smooth_l1_loss(pred_cont, yb_norm, mb_valid)

                if use_q:
                    pred_q = model.probe_head(z_phys)
                    loss_fcf = _masked_smooth_l1_loss(pred_q, yb_norm, mb_valid) + 0.5 * F.mse_loss(
                        pred_q, pred_cont.detach()
                    )
                else:
                    loss_fcf = torch.tensor(0.0, device=dev)

                loss_sep = _compute_intra_semantic_separation_loss(
                    z_cont, yb_norm, sb, valid_mask=mb_valid, modalities=mb
                )
                total_loss = (
                    loss_phys
                    + 0.6 * loss_fcf
                    + 0.35 * loss_sep
                    + 0.25 * enc["vq_loss"]
                )

                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

                epoch_loss += float(total_loss.item())
                steps += 1

        last_losses = {
            "final_total_loss": epoch_loss / max(steps, 1),
            "final_ffm_pair_loss": epoch_pair_loss / max(steps, 1),
            "num_cross_modal_pairs": float(len(pairs_arr)),
            "warmup_epochs": float(warmup_epochs),
            "quantized_epochs": float(epochs - warmup_epochs) if use_pq8 else 0.0,
            "codebook_seeded": float(1.0 if codebook_seeded else 0.0),
            "adapter_params": float(model.total_adapter_parameters()),
        }

    if use_pq8 and not codebook_seeded:
        raise RuntimeError("PQ-8 codebook was not seeded during training")

    model.eval()
    return model, last_losses


class LFMAligner(nn.Module):
    """Layer Feature Matching (LFM) ablation baseline: regresses source adapters directly to reference intermediate features."""

    def __init__(
        self,
        modality_dims: Dict[str, int],
        ref_modality: str,
        latent_dim: int = 96,
        hidden_dim: int = 192,
    ) -> None:
        super().__init__()
        self.modality_dims = dict(modality_dims)
        self.ref_modality = ref_modality
        self.latent_dim = latent_dim

        self.adapters = nn.ModuleDict(
            {
                mod: NonlinearModalityAdapter(in_dim=dim, latent_dim=latent_dim, hidden_dim=hidden_dim)
                for mod, dim in sorted(modality_dims.items())
            }
        )
        ref_dim = modality_dims[ref_modality]
        # Intermediate feature decoder forcing direct activation regression (LFM)
        self.lfm_feature_reconstructor = nn.Linear(latent_dim, ref_dim)
        self.probe_head = PhysicsProbeHead(latent_dim=latent_dim, hidden_dim=latent_dim, out_dim=4)

    def encode(self, region_feat: torch.Tensor, modalities: Sequence[str]) -> torch.Tensor:
        bsz = region_feat.shape[0]
        device = region_feat.device
        z_out = torch.zeros((bsz, self.latent_dim), dtype=region_feat.dtype, device=device)
        mod_arr = np.asarray(modalities, dtype=str)
        for mod in np.unique(mod_arr):
            idx_t = torch.from_numpy(np.where(mod_arr == mod)[0]).to(device)
            in_dim = self.modality_dims[str(mod)]
            z_out[idx_t] = self.adapters[str(mod)](region_feat[idx_t, :in_dim])
        return z_out

    def predict_physics(self, z: torch.Tensor, denormalize: bool = True) -> torch.Tensor:
        y_norm = self.probe_head(z)
        return self.probe_head.denormalize_preds(y_norm) if denormalize else y_norm


def train_lfm_baseline(
    train_batch: StandardFeatureBatch,
    modality_dims: Dict[str, int],
    ref_modality: str = "ugv_rgb",
    latent_dim: int = 96,
    hidden_dim: int = 192,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> LFMAligner:
    """Train LFM ablation baseline strictly on verified reference-modality cross-modal partners."""
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = select_safe_device(prefer_gpu=False, requested_device=device)
    if ref_modality not in modality_dims:
        ref_modality = sorted(modality_dims.keys())[0]

    pair_ids = train_batch.extras.get("patch_pair_id", None)
    if pair_ids is None:
        raise ValueError("LFM training requires verified 'patch_pair_id' correspondences")
    pair_raw = np.asarray(pair_ids, dtype=object).reshape(-1)
    if pair_raw.shape[0] != train_batch.num_samples:
        raise ValueError(f"patch_pair_id length {pair_raw.shape[0]} != N={train_batch.num_samples}")

    mods_all = train_batch.modality
    # Build reference lookup strictly scoped to (site_id, run_id, patch_pair_id)
    ref_feat_by_key: Dict[Tuple[str, str, str], int] = {}
    for i in range(train_batch.num_samples):
        if str(mods_all[i]) == ref_modality:
            pid = _parse_valid_token(pair_raw[i])
            if pid is None:
                continue
            key = (str(train_batch.site_id[i]), str(train_batch.run_id[i]), pid)
            if key in ref_feat_by_key:
                raise ValueError(f"Ambiguous duplicate reference modality '{ref_modality}' for key {key}")
            ref_feat_by_key[key] = i

    # Collect strictly verified non-reference -> reference partner pairs (never self-reconstruct unmatched rows)
    matched_cross_pairs: List[Tuple[int, int]] = []
    for i in range(train_batch.num_samples):
        if str(mods_all[i]) == ref_modality:
            continue
        pid = _parse_valid_token(pair_raw[i])
        if pid is None:
            continue
        key = (str(train_batch.site_id[i]), str(train_batch.run_id[i]), pid)
        if key in ref_feat_by_key:
            matched_cross_pairs.append((i, ref_feat_by_key[key]))

    if len(matched_cross_pairs) == 0:
        raise ValueError(
            f"LFM training requires >=1 verified cross-modal pair matched to ref_modality='{ref_modality}'; found 0"
        )

    model = LFMAligner(
        modality_dims=modality_dims,
        ref_modality=ref_modality,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
    ).to(dev)

    y_all = torch.from_numpy(train_batch.latent_phys_targets).to(dev)
    mask_all = torch.from_numpy(train_batch.latent_phys_valid_mask).to(dev)
    matched_row_indices = sorted({idx for pair in matched_cross_pairs for idx in pair})
    matched_rows_t = torch.tensor(matched_row_indices, dtype=torch.long, device=dev)
    y_all_int = model.probe_head.raw_to_internal_targets(y_all)
    y_mean, y_std = _compute_masked_target_stats(y_all_int[matched_rows_t], mask_all[matched_rows_t])
    sv = mask_all[matched_rows_t, PhysicsProbeHead.STIFFNESS_COL_IDX]
    smax = float(y_all_int[matched_rows_t][sv, PhysicsProbeHead.STIFFNESS_COL_IDX].max().item()) + 0.25 if torch.any(sv) else 12.0
    model.probe_head.set_target_stats(y_mean, y_std, stiffness_log_max=smax)

    x_all = torch.from_numpy(train_batch.region_feat).to(dev)
    ref_dim = modality_dims[ref_modality]
    pairs_arr = np.asarray(matched_cross_pairs, dtype=np.int64)
    pairs_per_batch = max(1, batch_size // 2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)

    for _epoch in range(epochs):
        pair_perm = rng.permutation(len(pairs_arr))
        for start in range(0, len(pairs_arr), pairs_per_batch):
            bp = pairs_arr[pair_perm[start : start + pairs_per_batch]]
            src_idx = bp[:, 0]
            ref_idx = bp[:, 1]
            src_t = torch.from_numpy(src_idx).to(dev)
            ref_t = torch.from_numpy(ref_idx).to(dev)

            z_src = model.encode(x_all[src_t], mods_all[src_idx])
            z_ref = model.encode(x_all[ref_t], mods_all[ref_idx])

            target_ref_feat = x_all[ref_t, :ref_dim]
            # Source modalities strictly reconstruct their verified reference-modality partner
            loss_lfm_cross = F.mse_loss(model.lfm_feature_reconstructor(z_src), target_ref_feat)
            # Reference modality adapter reconstructs its own paired reference activation
            loss_lfm_ref = F.mse_loss(model.lfm_feature_reconstructor(z_ref), target_ref_feat)
            loss_lfm = loss_lfm_cross + 0.5 * loss_lfm_ref

            both_idx_t = torch.cat([src_t, ref_t], dim=0)
            z_both = torch.cat([z_src, z_ref], dim=0)
            yb_norm = model.probe_head.normalize_targets(y_all[both_idx_t])
            mb_valid = mask_all[both_idx_t]
            loss_probe = _masked_mse_loss(model.probe_head(z_both.detach()), yb_norm, mb_valid)
            loss = loss_lfm + 0.1 * loss_probe

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    model.eval()
    return model


class SelfStitchBaseline(nn.Module):
    """Self-Stitch capacity control (Mai et al., CVPR 2026): same-model stitching with matched parameter budget."""

    def __init__(
        self,
        in_dim: int,
        latent_dim: int = 96,
        hidden_dim: int = 192,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        self.adapter = NonlinearModalityAdapter(in_dim=in_dim, latent_dim=latent_dim, hidden_dim=hidden_dim)
        self.stitch_reconstruct = nn.Linear(latent_dim, in_dim)
        self.probe_head = PhysicsProbeHead(latent_dim=latent_dim, hidden_dim=latent_dim, out_dim=4)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.adapter(x[:, : self.in_dim])
        x_hat = self.stitch_reconstruct(z)
        y_norm = self.probe_head(z)
        return z, x_hat, y_norm

    def predict_physics(self, x: torch.Tensor, denormalize: bool = True) -> torch.Tensor:
        z = self.adapter(x[:, : self.in_dim])
        y_norm = self.probe_head(z)
        return self.probe_head.denormalize_preds(y_norm) if denormalize else y_norm

    def num_parameters(self) -> int:
        return self.adapter.num_parameters()


def train_self_stitch_baseline(
    train_batch: StandardFeatureBatch,
    target_modality: str,
    in_dim: int,
    latent_dim: int = 96,
    hidden_dim: int = 192,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> SelfStitchBaseline:
    """Train Self-Stitch same-model capacity control strictly on a single modality."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = select_safe_device(prefer_gpu=False, requested_device=device)

    mask = train_batch.modality == target_modality
    if not np.any(mask):
        raise ValueError(f"Self-Stitch target_modality='{target_modality}' has 0 samples in train_batch")
    sub = train_batch.subset(mask)

    model = SelfStitchBaseline(in_dim=in_dim, latent_dim=latent_dim, hidden_dim=hidden_dim).to(dev)
    y_all = torch.from_numpy(sub.latent_phys_targets).to(dev)
    mask_all = torch.from_numpy(sub.latent_phys_valid_mask).to(dev)
    y_all_int = model.probe_head.raw_to_internal_targets(y_all)
    y_mean, y_std = _compute_masked_target_stats(y_all_int, mask_all)
    sv = mask_all[:, PhysicsProbeHead.STIFFNESS_COL_IDX]
    smax = float(y_all_int[sv, PhysicsProbeHead.STIFFNESS_COL_IDX].max().item()) + 0.25 if torch.any(sv) else 12.0
    model.probe_head.set_target_stats(y_mean, y_std, stiffness_log_max=smax)
    x_all = torch.from_numpy(sub.region_feat[:, :in_dim]).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    n = sub.num_samples

    for _epoch in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx_t = torch.from_numpy(perm[start : start + batch_size]).to(dev)
            xb = x_all[idx_t]
            yb_norm = model.probe_head.normalize_targets(y_all[idx_t])
            mb_valid = mask_all[idx_t]
            _, x_hat, y_pred = model(xb)
            loss = _masked_smooth_l1_loss(y_pred, yb_norm, mb_valid) + 0.25 * F.mse_loss(x_hat, xb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    model.eval()
    return model


def train_linear_or_mlp_probe(
    train_batch: StandardFeatureBatch,
    latent_dim: int = 96,
    hidden_dim: int = 192,
    epochs: int = 50,
    lr: float = 2e-3,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> Tuple[NonlinearModalityAdapter, PhysicsProbeHead]:
    """Train a standalone adapter+probe directly on a single feature matrix (used for shallow/random controls)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = select_safe_device(prefer_gpu=False, requested_device=device)

    in_dim = train_batch.feat_dim
    adapter = NonlinearModalityAdapter(in_dim=in_dim, latent_dim=latent_dim, hidden_dim=hidden_dim).to(dev)
    probe = PhysicsProbeHead(latent_dim=latent_dim, hidden_dim=latent_dim, out_dim=4).to(dev)

    x_all = torch.from_numpy(train_batch.region_feat).to(dev)
    y_all = torch.from_numpy(train_batch.latent_phys_targets).to(dev)
    mask_all = torch.from_numpy(train_batch.latent_phys_valid_mask).to(dev)
    y_all_int = probe.raw_to_internal_targets(y_all)
    y_mean, y_std = _compute_masked_target_stats(y_all_int, mask_all)
    sv = mask_all[:, PhysicsProbeHead.STIFFNESS_COL_IDX]
    smax = float(y_all_int[sv, PhysicsProbeHead.STIFFNESS_COL_IDX].max().item()) + 0.25 if torch.any(sv) else 12.0
    probe.set_target_stats(y_mean, y_std, stiffness_log_max=smax)
    y_norm = probe.normalize_targets(y_all)

    optimizer = torch.optim.AdamW(list(adapter.parameters()) + list(probe.parameters()), lr=lr, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    n = train_batch.num_samples
    batch_size = min(256, max(16, n))

    for _ in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx_t = torch.from_numpy(perm[start : start + batch_size]).to(dev)
            z = adapter(x_all[idx_t])
            pred = probe(z)
            loss = _masked_smooth_l1_loss(pred, y_norm[idx_t], mask_all[idx_t])
            optimizer.zero_grad(set_to_none=True)
            if loss.requires_grad:
                loss.backward()
                optimizer.step()

    adapter.eval()
    probe.eval()
    return adapter, probe
