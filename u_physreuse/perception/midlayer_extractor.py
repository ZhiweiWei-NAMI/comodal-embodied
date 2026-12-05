"""Module 1: Frozen mid-layer (55%-75% depth) extraction, SLIC regional pooling & 3D-anchor projection.

Supports:
  - Hardware-safe cache routing (HF_HOME / TORCH_HOME under NAS scratch on `bld`,
    zero writes to `/`) and single-GPU selection with <= 12 GB VRAM cap & >= 4 GB
    free-VRAM fallback to CPU. Seamless execution on both local CPU/GPU and Colab A100.
  - Multi-depth hook extraction via PyTorch forward hooks across:
      * shallow (0%-25% depth),
      * mid-layer (55%-75% depth -- primary U-PhysReuse target),
      * final layer (100% depth).
  - Mandatory untrained random-initialized architecture control (`untrained_random=True`,
    deterministic seeded initialization with identical network topology) to diagnose
    and defeat the shallow linear illusion.
  - RGB backbones: DINOv2-B/L (timm/transformers or offline architectural fallback),
    OpenCLIP / local read-only `openai-clip-vit-base-patch32`, lightweight ResNet /
    ConvNeXt (including FLINT-class 21M-param CPU-friendly ResNet/ConvNeXt).
  - LWIR thermal backbones: ConvNeXt-S / ViT mid-layer adapted for 16-bit single-channel
    centi-Kelvin or radiometric normalized thermal input.
  - SLIC superpixel regional segmentation (skimage when installed, fast vectorized NumPy
    SLIC fallback) + mean-cov patch pooling + 3D world anchor `(x, y, z, radius)`
    projection via known camera extrinsics and ground/heightfield ray intersection.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from u_physreuse.perception import AnchorRegionToken

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_CLIP_DIR = Path("/mnt/nas/jmao913/EmbodiedSwarm_Research/models/openai-clip-vit-base-patch32")
DEFAULT_LOCAL_GDINO_DIR = Path("/mnt/nas/jmao913/EmbodiedSwarm_Research/models/grounding-dino-tiny")
DEFAULT_NAS_SCRATCH = Path("/mnt/nas/zhiweiw/scratch")

DEPTH_BAND_RANGES: Dict[str, Tuple[float, float]] = {
    "shallow": (0.00, 0.25),
    "mid": (0.55, 0.75),
    "final": (1.00, 1.00),
}

DEPTH_BAND_DEFAULT_FRACTION: Dict[str, float] = {
    "shallow": 0.16,
    "mid": 0.65,
    "final": 1.00,
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


_SAFE_CACHE_STATE: Dict[str, object] = {
    "available": False,
    "root": None,
    "dirs": {},
}


def _is_within_dir(path: Path, root: Path) -> bool:
    try:
        p_res = str(path.expanduser().resolve())
        r_res = str(root.expanduser().resolve())
        return os.path.commonpath([p_res, r_res]) == r_res
    except Exception:
        return False


def configure_safe_cache_env(scratch_root: Path = DEFAULT_NAS_SCRATCH) -> Optional[Path]:
    """Validate and enforce HF / Torch / timm / OpenCLIP caches strictly under NAS scratch.

    Never preserves pre-existing home/root cache paths and never creates a local fallback
    cache under `/` or `/tmp`. Validates every target path before publishing, catches
    filesystem/setup errors cleanly (never raising on import), and disables cache-writing /
    remote-download operations while preserving offline read-only mode if setup fails.
    """
    _SAFE_CACHE_STATE["available"] = False
    _SAFE_CACHE_STATE["root"] = None
    _SAFE_CACHE_STATE["dirs"] = {}

    try:
        if not (scratch_root.is_dir() and os.access(str(scratch_root), os.W_OK | os.X_OK)):
            return None
        root_res = scratch_root.resolve()
        defaults: Dict[str, Path] = {
            "HF_HOME": root_res / "hf_cache",
            "HF_HUB_CACHE": root_res / "hf_cache" / "hub",
            "HUGGINGFACE_HUB_CACHE": root_res / "hf_cache" / "hub",
            "TORCH_HOME": root_res / "torch_cache",
            "TIMM_CACHE_DIR": root_res / "timm_cache",
            "OPENCLIP_CACHE_DIR": root_res / "openclip_cache",
            "XDG_CACHE_HOME": root_res / "xdg_cache",
        }
        validated: Dict[str, Path] = {}
        for env_key, default_dir in defaults.items():
            existing = os.environ.get(env_key)
            if existing and _is_within_dir(Path(existing), root_res):
                target = Path(existing).expanduser().resolve()
            else:
                target = default_dir
            if not _is_within_dir(target, root_res):
                return None
            if target.exists() and not target.is_dir():
                logger.warning("Safe cache target %s for %s exists and is not a directory.", target, env_key)
                return None
            target.mkdir(parents=True, exist_ok=True)
            if not (target.is_dir() and os.access(str(target), os.W_OK | os.X_OK)):
                return None
            validated[env_key] = target

        for env_key, target in validated.items():
            os.environ[env_key] = str(target)
        try:
            torch.hub.set_dir(str(validated["TORCH_HOME"]))
        except Exception:
            pass
        _SAFE_CACHE_STATE["available"] = True
        _SAFE_CACHE_STATE["root"] = root_res
        _SAFE_CACHE_STATE["dirs"] = validated
        return root_res
    except OSError as exc:
        logger.warning("Safe NAS cache setup failed (%s); disabling cache-writing ops.", exc)
        _SAFE_CACHE_STATE["available"] = False
        _SAFE_CACHE_STATE["root"] = None
        _SAFE_CACHE_STATE["dirs"] = {}
        return None


def get_validated_cache_dir(env_key: str, scratch_root: Path = DEFAULT_NAS_SCRATCH) -> Optional[Path]:
    """Return validated cache dir strictly inside `scratch_root`, or None if unavailable."""
    root = configure_safe_cache_env(scratch_root=scratch_root)
    if root is None:
        return None
    dirs = _SAFE_CACHE_STATE.get("dirs", {})
    if isinstance(dirs, dict) and env_key in dirs:
        cand = Path(dirs[env_key])
        if _is_within_dir(cand, root):
            return cand
    return None


def require_safe_cache_dir(env_key: str, scratch_root: Path = DEFAULT_NAS_SCRATCH) -> Path:
    """Return validated NAS scratch cache dir or raise RuntimeError to prevent `/` writes."""
    path = get_validated_cache_dir(env_key, scratch_root=scratch_root)
    if path is None:
        raise RuntimeError(
            f"Safe NAS scratch cache ({scratch_root}) is unavailable or unwritable; "
            f"cache-writing operation for '{env_key}' is disabled."
        )
    return path


configure_safe_cache_env()


def _query_gpus_via_nvidia_smi() -> Optional[List[Tuple[int, float, float]]]:
    """Return list of `(gpu_idx, free_gb, total_gb)` without creating CUDA contexts."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        )
    except Exception:
        return None
    gpus: List[Tuple[int, float, float]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        try:
            idx = int(parts[0])
            free_gb = float(parts[1]) / 1024.0
            total_gb = float(parts[2]) / 1024.0
            gpus.append((idx, free_gb, total_gb))
        except ValueError:
            continue
    return gpus if gpus else None


def _get_visible_gpu_stats(n_visible: int) -> List[Tuple[int, float, float]]:
    """Return `(visible_idx, free_gb, total_gb)` for visible CUDA devices."""
    gpu_stats = _query_gpus_via_nvidia_smi()
    if gpu_stats is not None and "CUDA_VISIBLE_DEVICES" not in os.environ and len(gpu_stats) == n_visible:
        return gpu_stats
    candidates: List[Tuple[int, float, float]] = []
    for idx in range(n_visible):
        try:
            free_b, total_b = torch.cuda.mem_get_info(idx)
            candidates.append((idx, free_b / (1024.0 ** 3), total_b / (1024.0 ** 3)))
        except Exception:
            continue
    return candidates


HARD_MIN_FREE_VRAM_GB = 4.0
HARD_MAX_VRAM_GB = 12.0


def select_compute_device(
    prefer_gpu: bool = True,
    min_free_vram_gb: float = HARD_MIN_FREE_VRAM_GB,
    max_vram_gb: Optional[float] = HARD_MAX_VRAM_GB,
    requested_device: Optional[Union[str, torch.device]] = None,
) -> torch.device:
    """Select/validate CPU or single GPU strictly enforcing >=4 GiB free reserve & <=12 GiB ceiling.

    Both auto-selection (`requested_device=None`) and explicit CUDA requests (`cuda` / `cuda:k`)
    hard-clamp:
      1. `reserve_gb = max(4.0, min_free_vram_gb)` (cannot weaken below 4 GiB),
      2. `effective_cap_gb = min(12.0, max_vram_gb)` (cannot raise above 12 GiB or disable via `None`),
      3. Process memory ceiling <= `min(effective_cap_gb, free_vram_gb - reserve_gb)`,
      4. Strict fallback to CPU if VRAM query or `set_per_process_memory_fraction` fails.
    """
    if requested_device is not None:
        dev = torch.device(requested_device)
        if dev.type == "cpu":
            return dev
        if dev.type != "cuda":
            return dev
        prefer_gpu = True

    if not prefer_gpu or not torch.cuda.is_available():
        return torch.device("cpu")

    n_visible = torch.cuda.device_count()
    if n_visible <= 0:
        return torch.device("cpu")

    candidates = _get_visible_gpu_stats(n_visible)
    if not candidates:
        logger.warning("Could not query CUDA VRAM stats; falling back to CPU.")
        return torch.device("cpu")

    if requested_device is not None:
        req = torch.device(requested_device)
        target_idx = 0 if req.index is None else int(req.index)
        matched = [c for c in candidates if c[0] == target_idx]
        if not matched:
            logger.warning("Requested CUDA device %s unavailable; falling back to CPU.", req)
            return torch.device("cpu")
        best_idx, best_free_gb, best_total_gb = matched[0]
    else:
        best_idx, best_free_gb, best_total_gb = max(candidates, key=lambda item: item[1])

    reserve_gb = max(HARD_MIN_FREE_VRAM_GB, float(min_free_vram_gb))
    effective_cap_gb = (
        HARD_MAX_VRAM_GB
        if max_vram_gb is None
        else min(HARD_MAX_VRAM_GB, max(0.0, float(max_vram_gb)))
    )
    if best_free_gb < reserve_gb:
        logger.warning(
            "GPU %d free VRAM %.2f GiB < %.2f GiB reserve guardrail; falling back to CPU.",
            best_idx,
            best_free_gb,
            reserve_gb,
        )
        return torch.device("cpu")

    allowed_gb = min(best_free_gb - reserve_gb, effective_cap_gb)

    if best_total_gb <= 0.0 or allowed_gb < 0.25:
        logger.warning(
            "GPU %d allowed VRAM budget %.2f GiB after %.2f GiB reserve is insufficient; falling back to CPU.",
            best_idx,
            allowed_gb,
            reserve_gb,
        )
        return torch.device("cpu")

    frac = min(1.0, allowed_gb / float(best_total_gb))
    if frac <= 0.0:
        return torch.device("cpu")

    try:
        torch.cuda.set_device(best_idx)
        torch.cuda.set_per_process_memory_fraction(frac, device=best_idx)
    except Exception as exc:
        logger.warning(
            "Failed to enforce VRAM cap (%.2f GiB / frac=%.4f) on cuda:%d (%s); falling back to CPU.",
            allowed_gb,
            frac,
            best_idx,
            exc,
        )
        return torch.device("cpu")

    return torch.device(f"cuda:{best_idx}")


VALID_LWIR_ENCODINGS = (
    "auto",
    "centikelvin",
    "centikelvin_uint16",
    "kelvin",
    "celsius",
    "blender_linear_raw16",
    "blender_raw16",
    "raw_percentile",
)


def normalize_lwir_16bit(
    lwir: Union[np.ndarray, torch.Tensor],
    temp_range_c: Tuple[float, float] = (-10.0, 60.0),
    lwir_encoding: str = "auto",
    blender_temp_max_c: float = 50.0,
    assumed_emissivity: float = 0.94,
) -> np.ndarray:
    """Normalize 16-bit LWIR thermal image `(H, W)` or `(H, W, 1)` to float32 `(H, W)` ~ N(0, 1).

    Supports explicit source encodings so Blender's linear radiance raw16 PNG is never
    misclassified as centi-Kelvin:
      - `"centikelvin"`: uint16 `temp_k * 100` (MuJoCo / Zenmuse H30T calibrated).
      - `"kelvin"`: float/int Kelvin.
      - `"celsius"`: float/int Celsius.
      - `"blender_linear_raw16"` / `"blender_raw16"`: Blender 16-bit linear emissivity-weighted
        radiance mapping `[0 C, blender_temp_max_c]` -> `[0, 65535]` (or `[0, 1]` float).
      - `"raw_percentile"`: uncalibrated radiometric p2..p98 robust scaling.
      - `"auto"`: legacy heuristic fallback when source encoding is unknown.
    """
    enc = str(lwir_encoding).lower().strip()
    if enc not in VALID_LWIR_ENCODINGS:
        raise ValueError(f"Unknown lwir_encoding '{lwir_encoding}'. Expected one of {VALID_LWIR_ENCODINGS}")

    arr = lwir.detach().cpu().numpy() if isinstance(lwir, torch.Tensor) else np.asarray(lwir)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    elif arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D LWIR image, got shape {arr.shape}")

    arr_f = arr.astype(np.float32)
    lo, hi = float(temp_range_c[0]), float(temp_range_c[1])
    span = max(1e-6, hi - lo)

    if enc in ("centikelvin", "centikelvin_uint16"):
        temp_c = arr_f / 100.0 - 273.15
        scaled = (temp_c - lo) / span
        return ((scaled - 0.5) / 0.25).astype(np.float32)

    if enc == "kelvin":
        temp_c = arr_f - 273.15
        scaled = (temp_c - lo) / span
        return ((scaled - 0.5) / 0.25).astype(np.float32)

    if enc == "celsius":
        scaled = (arr_f - lo) / span
        return ((scaled - 0.5) / 0.25).astype(np.float32)

    if enc in ("blender_linear_raw16", "blender_raw16"):
        if np.issubdtype(arr.dtype, np.integer) or (arr_f.size > 0 and float(np.max(arr_f)) > 1.5):
            # Always normalize 16-bit raw counts by 65535.0 regardless of int32/uint16 container width
            norm_rad = arr_f / 65535.0
        else:
            norm_rad = arr_f
        temp_c = (norm_rad * float(blender_temp_max_c)) / max(1e-3, float(assumed_emissivity))
        scaled = (temp_c - lo) / span
        return ((scaled - 0.5) / 0.25).astype(np.float32)

    if enc == "raw_percentile":
        p2, p98 = np.percentile(arr_f, [2.0, 98.0])
        denom = max(1e-6, float(p98 - p2))
        scaled = np.clip((arr_f - p2) / denom, 0.0, 1.0)
        return ((scaled - 0.5) / 0.25).astype(np.float32)

    # enc == "auto" heuristic fallback
    med = float(np.median(arr_f))
    if 20000.0 <= med <= 40000.0:
        temp_c = arr_f / 100.0 - 273.15
        scaled = (temp_c - lo) / span
        return ((scaled - 0.5) / 0.25).astype(np.float32)

    if 200.0 <= med <= 400.0:
        temp_c = arr_f - 273.15
        scaled = (temp_c - lo) / span
        return ((scaled - 0.5) / 0.25).astype(np.float32)

    p2, p98 = np.percentile(arr_f, [2.0, 98.0])
    denom = max(1e-6, float(p98 - p2))
    scaled = np.clip((arr_f - p2) / denom, 0.0, 1.0)
    return ((scaled - 0.5) / 0.25).astype(np.float32)


def _deterministic_reinit_(module: nn.Module, seed: int) -> None:
    """Deterministically re-initialize all parameters on CPU for untrained random controls."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    with torch.no_grad():
        for name, param in module.named_parameters():
            if param.ndim >= 2:
                fan_in = param[0].numel()
                std = math.sqrt(2.0 / max(1, fan_in))
                noise = torch.empty(param.shape, dtype=param.dtype, device="cpu")
                noise.normal_(mean=0.0, std=std, generator=gen)
                param.copy_(noise.to(param.device))
            elif "weight" in name and "norm" in name.lower():
                param.fill_(1.0)
            elif "bias" in name:
                param.zero_()
            else:
                noise = torch.empty(param.shape, dtype=param.dtype, device="cpu")
                noise.normal_(mean=0.0, std=0.02, generator=gen)
                param.copy_(noise.to(param.device))
        for buf_name, buf in module.named_buffers():
            if "running_mean" in buf_name:
                buf.zero_()
            elif "running_var" in buf_name:
                buf.fill_(1.0)


# ---------------------------------------------------------------------------
# Pure-PyTorch Backbone Architectures (offline-safe & weight-compatible)
# ---------------------------------------------------------------------------

def _quick_gelu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(1.702 * x)


class _CLIPAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.matmul(q * self.scale, k.transpose(-2, -1))
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.out_proj(out)


class _CLIPEncoderLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, eps: float = 1e-5, quick_gelu: bool = True) -> None:
        super().__init__()
        self.self_attn = _CLIPAttention(hidden_size, num_heads)
        self.layer_norm1 = nn.LayerNorm(hidden_size, eps=eps)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.mlp.fc2 = nn.Linear(intermediate_size, hidden_size)
        self.layer_norm2 = nn.LayerNorm(hidden_size, eps=eps)
        self.quick_gelu = quick_gelu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        h = self.mlp.fc1(self.layer_norm2(x))
        h = _quick_gelu(h) if self.quick_gelu else F.gelu(h)
        x = x + self.mlp.fc2(h)
        return x


class PureCLIPVisionModel(nn.Module):
    """Exact pure-PyTorch implementation of HuggingFace `CLIPVisionModel` vision_model."""

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 32,
        in_chans: int = 3,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        intermediate_size: int = 3072,
        layer_norm_eps: float = 1e-5,
        quick_gelu: bool = True,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        grid = image_size // patch_size
        num_positions = grid * grid + 1

        self.embeddings = nn.Module()
        self.embeddings.class_embedding = nn.Parameter(torch.randn(hidden_size) * 0.02)
        self.embeddings.patch_embedding = nn.Conv2d(
            in_chans, hidden_size, kernel_size=patch_size, stride=patch_size, bias=False
        )
        self.embeddings.position_embedding = nn.Embedding(num_positions, hidden_size)
        self.embeddings.register_buffer("position_ids", torch.arange(num_positions).expand((1, -1)))

        self.pre_layrnorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(
            [
                _CLIPEncoderLayer(hidden_size, num_attention_heads, intermediate_size, eps=layer_norm_eps, quick_gelu=quick_gelu)
                for _ in range(num_hidden_layers)
            ]
        )
        self.post_layernorm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

    def _interpolate_pos_encoding(self, x: torch.Tensor, h_p: int, w_p: int) -> torch.Tensor:
        pos_weight = self.embeddings.position_embedding.weight
        cls_pos = pos_weight[:1]
        patch_pos = pos_weight[1:]
        orig_n = patch_pos.shape[0]
        orig_s = int(round(math.sqrt(orig_n)))
        if h_p == orig_s and w_p == orig_s:
            return pos_weight.unsqueeze(0)
        patch_pos = patch_pos.reshape(1, orig_s, orig_s, self.hidden_size).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(h_p, w_p), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, h_p * w_p, self.hidden_size)
        return torch.cat([cls_pos.unsqueeze(0), patch_pos], dim=1)

    def forward(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        patches = self.embeddings.patch_embedding(pixel_values)  # (B, C, H_p, W_p)
        bsz, dim, h_p, w_p = patches.shape
        tokens = patches.flatten(2).transpose(1, 2)  # (B, N, C)
        cls_tok = self.embeddings.class_embedding.view(1, 1, dim).expand(bsz, -1, -1)
        hidden = torch.cat([cls_tok, tokens], dim=1)
        hidden = hidden + self._interpolate_pos_encoding(hidden, h_p, w_p)
        hidden = self.pre_layrnorm(hidden)
        for layer in self.encoder.layers:
            hidden = layer(hidden)
        hidden = self.post_layernorm(hidden)
        return hidden, (h_p, w_p)

    def hook_modules(self) -> List[nn.Module]:
        return list(self.encoder.layers)


class _BasicResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c))
            if stride != 1 or in_c != out_c
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x), inplace=True)


class _BottleneckResBlock(nn.Module):
    expansion = 4

    def __init__(self, in_c: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        out_c = planes * self.expansion
        self.conv1 = nn.Conv2d(in_c, planes, 1, stride=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, out_c, 1, stride=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_c)
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c))
            if stride != 1 or in_c != out_c
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = F.relu(self.bn2(self.conv2(out)), inplace=True)
        out = self.bn3(self.conv3(out))
        return F.relu(out + self.shortcut(x), inplace=True)


class PureResNetBackbone(nn.Module):
    """Hierarchical ResNet supporting BasicBlock (ResNet-18/FLINT) and Bottleneck (ResNet-50)."""

    def __init__(
        self,
        in_chans: int = 3,
        stage_depths: Tuple[int, ...] = (2, 2, 2, 2),
        stage_dims: Tuple[int, ...] = (64, 128, 256, 512),
        block_type: str = "basic",
    ) -> None:
        super().__init__()
        if block_type not in ("basic", "bottleneck"):
            raise ValueError(f"Unsupported block_type '{block_type}'")
        self.block_type = block_type
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, stage_dims[0], kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(stage_dims[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.blocks = nn.ModuleList()
        in_c = stage_dims[0]
        expansion = 4 if block_type == "bottleneck" else 1
        for s_idx, (depth, planes) in enumerate(zip(stage_depths, stage_dims)):
            for b_idx in range(depth):
                stride = 2 if (s_idx > 0 and b_idx == 0) else 1
                if block_type == "bottleneck":
                    self.blocks.append(_BottleneckResBlock(in_c, planes, stride=stride))
                else:
                    self.blocks.append(_BasicResBlock(in_c, planes, stride=stride))
                in_c = planes * expansion

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return h

    def hook_modules(self) -> List[nn.Module]:
        return list(self.blocks)


class _ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, layer_scale_init: float = 1e-6) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # NCHW -> NHWC
        x = self.norm(x)
        x = self.pwconv1(x)
        x = F.gelu(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # NHWC -> NCHW
        return residual + x


class PureConvNeXtBackbone(nn.Module):
    """ConvNeXt-Tiny / ConvNeXt-Small backbone supporting both 3-ch RGB and 1-ch LWIR."""

    def __init__(
        self,
        in_chans: int = 1,
        depths: Tuple[int, ...] = (3, 3, 9, 3),
        dims: Tuple[int, ...] = (96, 192, 384, 768),
    ) -> None:
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(
            nn.Sequential(
                nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
                nn.GroupNorm(1, dims[0]),
            )
        )
        for i in range(3):
            self.downsample_layers.append(
                nn.Sequential(
                    nn.GroupNorm(1, dims[i]),
                    nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
                )
            )
        self.stages = nn.ModuleList()
        self._ordered_blocks: List[nn.Module] = []
        for i in range(4):
            stage = nn.Sequential(*[_ConvNeXtBlock(dims[i]) for _ in range(depths[i])])
            self.stages.append(stage)
            self._ordered_blocks.extend(list(stage))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for ds, st in zip(self.downsample_layers, self.stages):
            x = ds(x)
            x = st(x)
        return x

    def hook_modules(self) -> List[nn.Module]:
        return self._ordered_blocks


# ---------------------------------------------------------------------------
# Backbone Registry & Unified Multi-Depth Extractor
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BackboneConfig:
    name: str
    modality: str  # "rgb" | "lwir"
    arch_family: str  # "vit" | "resnet" | "convnext"
    default_input_size: Tuple[int, int]
    patch_stride: int
    feature_dim: int


BACKBONE_CATALOG: Dict[str, BackboneConfig] = {
    "clip_vit_b32": BackboneConfig("clip_vit_b32", "rgb", "vit", (224, 224), 32, 768),
    "openai-clip-vit-base-patch32": BackboneConfig("openai-clip-vit-base-patch32", "rgb", "vit", (224, 224), 32, 768),
    "openclip_vit_b32": BackboneConfig("openclip_vit_b32", "rgb", "vit", (224, 224), 32, 768),
    "openclip_vit_b16": BackboneConfig("openclip_vit_b16", "rgb", "vit", (224, 224), 16, 768),
    "dinov2_b14": BackboneConfig("dinov2_b14", "rgb", "vit", (224, 224), 14, 768),
    "dinov2_l14": BackboneConfig("dinov2_l14", "rgb", "vit", (224, 224), 14, 1024),
    "resnet18": BackboneConfig("resnet18", "rgb", "resnet", (224, 224), 16, 256),
    "resnet50": BackboneConfig("resnet50", "rgb", "resnet", (224, 224), 16, 1024),
    "flint_light_rgb": BackboneConfig("flint_light_rgb", "rgb", "resnet", (224, 224), 16, 256),
    "convnext_tiny": BackboneConfig("convnext_tiny", "rgb", "convnext", (224, 224), 16, 384),
    "convnext_small": BackboneConfig("convnext_small", "rgb", "convnext", (224, 224), 16, 384),
    "convnext_s_lwir": BackboneConfig("convnext_s_lwir", "lwir", "convnext", (224, 224), 16, 384),
    "vit_lwir": BackboneConfig("vit_lwir", "lwir", "vit", (224, 224), 16, 384),
}


def resolve_depth_layer_indices(
    num_layers: int,
    depth_band: str = "mid",
    depth_fraction: Optional[float] = None,
) -> Tuple[int, float]:
    """Map `depth_band` (`shallow` 0-25%, `mid` 55-75%, `final` 100%) to concrete layer index."""
    if num_layers <= 0:
        raise ValueError("Backbone must expose >= 1 hookable layer.")
    if depth_fraction is not None:
        frac = float(np.clip(depth_fraction, 0.0, 1.0))
    else:
        if depth_band not in DEPTH_BAND_DEFAULT_FRACTION:
            raise ValueError(f"Unknown depth_band '{depth_band}'. Expected one of {list(DEPTH_BAND_DEFAULT_FRACTION)}")
        frac = DEPTH_BAND_DEFAULT_FRACTION[depth_band]

    idx = int(round(frac * (num_layers - 1)))
    idx = max(0, min(num_layers - 1, idx))
    actual_frac = idx / max(1, num_layers - 1)
    if depth_fraction is None and depth_band in DEPTH_BAND_RANGES:
        lo, hi = DEPTH_BAND_RANGES[depth_band]
        if num_layers >= 4 and not (lo - 1e-6 <= actual_frac <= hi + 1e-6):
            # Snap into the requested percentage band cleanly.
            target = 0.5 * (lo + hi)
            idx = max(0, min(num_layers - 1, int(round(target * (num_layers - 1)))))
            actual_frac = idx / max(1, num_layers - 1)
    return idx, actual_frac


class PretrainedWeightsUnavailableError(RuntimeError):
    """Raised when `untrained_random=False` but no verified pretrained checkpoint can be loaded."""


def _load_local_state_dict(model: nn.Module, checkpoint_path: Path, strip_prefix: str = "") -> None:
    if not checkpoint_path.is_file():
        raise PretrainedWeightsUnavailableError(f"Checkpoint file not found: {checkpoint_path}")
    sd = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    if not isinstance(sd, dict) or not sd:
        raise PretrainedWeightsUnavailableError(f"Checkpoint '{checkpoint_path}' contains no state_dict tensors.")
    if strip_prefix and any(k.startswith(strip_prefix) for k in sd):
        sd = {k[len(strip_prefix):]: v for k, v in sd.items() if k.startswith(strip_prefix)}
    expected_keys = set(model.state_dict().keys())
    if not expected_keys.issubset(set(sd.keys())):
        missing = sorted(expected_keys - set(sd.keys()))[:5]
        raise PretrainedWeightsUnavailableError(
            f"Checkpoint '{checkpoint_path}' is missing required model weights (e.g. {missing})."
        )
    model.load_state_dict(sd, strict=True)


def _timm_create_pretrained(timm_mod: Any, timm_name: str, **kwargs: Any) -> nn.Module:
    """Create pretrained timm model strictly passing validated NAS scratch cache_dir."""
    cache_dir = require_safe_cache_dir("TIMM_CACHE_DIR")
    require_safe_cache_dir("HF_HUB_CACHE")
    try:
        return timm_mod.create_model(timm_name, pretrained=True, cache_dir=str(cache_dir), **kwargs)
    except TypeError:
        return timm_mod.create_model(timm_name, pretrained=True, **kwargs)


class FrozenMidLayerExtractor(nn.Module):
    """Unified frozen multi-depth feature extractor for RGB & LWIR backbones.

    Registers PyTorch forward hooks on internal transformer blocks or convolutional
    residual/ConvNeXt blocks, keeps all backbone parameters frozen (`requires_grad=False`,
    `eval()`), and supports deterministic `untrained_random=True` architecture controls.
    """

    def __init__(
        self,
        backbone_name: str = "clip_vit_b32",
        depth_band: str = "mid",
        depth_fraction: Optional[float] = None,
        untrained_random: bool = False,
        random_seed: int = 42,
        input_size: Optional[Tuple[int, int]] = None,
        device: Optional[Union[str, torch.device]] = None,
        local_clip_dir: Optional[Union[str, Path]] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        allow_remote_download: bool = False,
        max_vram_gb: Optional[float] = 12.0,
    ) -> None:
        super().__init__()
        if backbone_name not in BACKBONE_CATALOG:
            raise KeyError(f"Unknown backbone '{backbone_name}'. Available: {sorted(BACKBONE_CATALOG)}")

        self.backbone_name = backbone_name
        self.spec = BACKBONE_CATALOG[backbone_name]
        self.depth_band = depth_band
        self.depth_fraction = depth_fraction
        self.untrained_random = untrained_random
        self.random_seed = int(random_seed)
        self.input_size = input_size or self.spec.default_input_size
        self.allow_remote_download = allow_remote_download
        self.local_clip_dir = Path(local_clip_dir) if local_clip_dir else DEFAULT_LOCAL_CLIP_DIR
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None

        # Always route BOTH auto and explicit CUDA devices through the VRAM guardrail.
        self.compute_device = select_compute_device(
            prefer_gpu=True,
            min_free_vram_gb=4.0,
            max_vram_gb=max_vram_gb,
            requested_device=device,
        )

        self._backend_source = "pure_pytorch"
        self.model, self._hook_targets, self._patch_grid_fn, self._norm_stats = self._build_backbone()

        if self.untrained_random:
            _deterministic_reinit_(self.model, seed=self.random_seed)
            self._backend_source = f"{self._backend_source}_untrained_seed{self.random_seed}"

        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.model.to(self.compute_device)

        self._num_layers = len(self._hook_targets)
        self.depth_indices: Dict[str, int] = {}
        self.depth_fractions_actual: Dict[str, float] = {}
        for band in ("shallow", "mid", "final"):
            idx, frac = resolve_depth_layer_indices(
                self._num_layers,
                depth_band=band,
                depth_fraction=depth_fraction if band == depth_band else None,
            )
            self.depth_indices[band] = idx
            self.depth_fractions_actual[band] = frac

        self._captured: Dict[int, torch.Tensor] = {}
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def backend_source(self) -> str:
        return self._backend_source

    def _register_hooks(self) -> None:
        unique_indices = sorted(set(self.depth_indices.values()))
        for layer_idx in unique_indices:
            module = self._hook_targets[layer_idx]

            def _make_hook(idx: int):
                def _hook(_mod, _inp, out):
                    tensor = out[0] if isinstance(out, (tuple, list)) else out
                    self._captured[idx] = tensor.detach()
                return _hook

            self._hooks.append(module.register_forward_hook(_make_hook(layer_idx)))

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._captured.clear()

    def _build_backbone(self):
        name = self.backbone_name

        # 1. Local read-only openai-clip-vit-base-patch32 (transformers or pure-PyTorch loader)
        if name in ("clip_vit_b32", "openai-clip-vit-base-patch32"):
            return self._build_clip_b32()

        # 2. DINOv2-B/14 & DINOv2-L/14
        if name in ("dinov2_b14", "dinov2_l14"):
            return self._build_dinov2(name)

        # 3. OpenCLIP
        if name in ("openclip_vit_b32", "openclip_vit_b16"):
            return self._build_openclip(name)

        # 4. Lightweight RGB ResNet / FLINT
        if name in ("resnet18", "resnet50", "flint_light_rgb"):
            return self._build_resnet(name)

        # 5. ConvNeXt RGB or LWIR
        if name in ("convnext_tiny", "convnext_small", "convnext_s_lwir"):
            return self._build_convnext(name)

        # 6. ViT LWIR
        if name == "vit_lwir":
            model = PureCLIPVisionModel(
                image_size=self.input_size[0],
                patch_size=16,
                in_chans=1,
                hidden_size=384,
                num_hidden_layers=12,
                num_attention_heads=6,
                intermediate_size=1536,
                quick_gelu=False,
            )
            if not self.untrained_random:
                if self.checkpoint_path is None:
                    raise PretrainedWeightsUnavailableError(
                        "Pretrained weights unavailable for 'vit_lwir': pass `checkpoint_path` "
                        "or set `untrained_random=True` for the random architecture control."
                    )
                _load_local_state_dict(model, self.checkpoint_path)
                self._backend_source = f"pure_pytorch_vit_lwir_loaded:{self.checkpoint_path}"
            else:
                self._backend_source = "pure_pytorch_vit_lwir"
            return model, model.hook_modules(), lambda h, w: (h // 16, w // 16), ((0.0,), (1.0,))

        raise ValueError(f"Unhandled backbone {name}")

    def _build_clip_b32(self):
        cfg_path = self.local_clip_dir / "config.json"
        weights_path = self.checkpoint_path or (self.local_clip_dir / "pytorch_model.bin")
        # Keep identical model class for trained and untrained_random controls.
        # Give explicit `checkpoint_path` strict precedence over default `local_clip_dir` weights!
        hf_cache = get_validated_cache_dir("HF_HOME")
        if hf_cache is not None and self.checkpoint_path is None:
            try:
                from transformers import CLIPVisionConfig, CLIPVisionModel  # type: ignore

                if self.local_clip_dir.is_dir() and cfg_path.is_file():
                    if self.untrained_random:
                        cfg = CLIPVisionConfig.from_pretrained(
                            str(self.local_clip_dir), local_files_only=True, cache_dir=str(hf_cache)
                        )
                        model = CLIPVisionModel(cfg)
                        self._backend_source = f"transformers_local:{self.local_clip_dir}"
                    else:
                        model = CLIPVisionModel.from_pretrained(
                            str(self.local_clip_dir), local_files_only=True, cache_dir=str(hf_cache)
                        )
                        self._backend_source = f"transformers_local:{self.local_clip_dir}"
                    return (
                        model,
                        list(model.vision_model.encoder.layers),
                        lambda h, w: (h // 32, w // 32),
                        (CLIP_MEAN, CLIP_STD),
                    )
            except Exception as exc:
                logger.debug("transformers CLIPVisionModel unavailable (%s), using pure-PyTorch CLIP.", exc)

        # Pure-PyTorch CLIPVisionModel (identical topology for trained & untrained controls)
        vcfg = {}
        if cfg_path.is_file():
            vcfg = json.loads(cfg_path.read_text(encoding="utf-8")).get("vision_config", {})
        model = PureCLIPVisionModel(
            image_size=int(vcfg.get("image_size", 224)),
            patch_size=int(vcfg.get("patch_size", 32)),
            in_chans=3,
            hidden_size=int(vcfg.get("hidden_size", 768)),
            num_hidden_layers=int(vcfg.get("num_hidden_layers", 12)),
            num_attention_heads=int(vcfg.get("num_attention_heads", 12)),
            intermediate_size=int(vcfg.get("intermediate_size", 3072)),
            layer_norm_eps=float(vcfg.get("layer_norm_eps", 1e-5)),
            quick_gelu=vcfg.get("hidden_act", "quick_gelu") == "quick_gelu",
        )
        if not self.untrained_random:
            if not weights_path.is_file():
                raise PretrainedWeightsUnavailableError(
                    f"Pretrained weights unavailable for '{self.backbone_name}': missing '{weights_path}'. "
                    "Provide `local_clip_dir` / `checkpoint_path` or set `untrained_random=True`."
                )
            _load_local_state_dict(model, weights_path, strip_prefix="vision_model.")
            self._backend_source = f"pure_pytorch_loaded:{weights_path}"
        else:
            self._backend_source = "pure_pytorch_clip_b32"
        return model, model.hook_modules(), lambda h, w: (h // 32, w // 32), (CLIP_MEAN, CLIP_STD)

    def _build_dinov2(self, name: str):
        timm_name = "vit_base_patch14_dinov2.lvd142m" if name == "dinov2_b14" else "vit_large_patch14_dinov2.lvd142m"
        timm_mod = None
        try:
            import timm  # type: ignore
            timm_mod = timm
        except Exception:
            timm_mod = None

        if timm_mod is not None:
            if self.untrained_random:
                model = timm_mod.create_model(timm_name, pretrained=False, img_size=self.input_size)
                self._backend_source = f"timm:{timm_name}"
                return model, list(model.blocks), lambda h, w: (h // 14, w // 14), (IMAGENET_MEAN, IMAGENET_STD)
            if self.checkpoint_path is not None:
                model = timm_mod.create_model(timm_name, pretrained=False, img_size=self.input_size)
                _load_local_state_dict(model, self.checkpoint_path)
                self._backend_source = f"timm_loaded:{timm_name}:{self.checkpoint_path}"
                return model, list(model.blocks), lambda h, w: (h // 14, w // 14), (IMAGENET_MEAN, IMAGENET_STD)
            if not self.allow_remote_download:
                raise PretrainedWeightsUnavailableError(
                    f"Pretrained weights unavailable for '{name}' with allow_remote_download=False "
                    "and no `checkpoint_path`. Pass `checkpoint_path`, enable `allow_remote_download=True`, "
                    "or set `untrained_random=True`."
                )
            model = _timm_create_pretrained(timm_mod, timm_name, img_size=self.input_size)
            self._backend_source = f"timm:{timm_name}"
            return model, list(model.blocks), lambda h, w: (h // 14, w // 14), (IMAGENET_MEAN, IMAGENET_STD)

        is_large = name == "dinov2_l14"
        model = PureCLIPVisionModel(
            image_size=self.input_size[0],
            patch_size=14,
            in_chans=3,
            hidden_size=1024 if is_large else 768,
            num_hidden_layers=24 if is_large else 12,
            num_attention_heads=16 if is_large else 12,
            intermediate_size=4096 if is_large else 3072,
            quick_gelu=False,
        )
        if not self.untrained_random:
            if self.checkpoint_path is None:
                raise PretrainedWeightsUnavailableError(
                    f"Pretrained weights unavailable for '{name}' (timm not installed and no `checkpoint_path`). "
                    "Provide `checkpoint_path` or set `untrained_random=True`."
                )
            _load_local_state_dict(model, self.checkpoint_path)
            self._backend_source = f"pure_pytorch_{name}_loaded:{self.checkpoint_path}"
        else:
            self._backend_source = f"pure_pytorch_{name}"
        return model, model.hook_modules(), lambda h, w: (h // 14, w // 14), (IMAGENET_MEAN, IMAGENET_STD)

    def _build_openclip(self, name: str):
        patch = 32 if name == "openclip_vit_b32" else 16
        open_clip_mod = None
        try:
            import open_clip  # type: ignore
            open_clip_mod = open_clip
        except Exception:
            open_clip_mod = None

        if open_clip_mod is not None:
            arch = "ViT-B-32" if patch == 32 else "ViT-B-16"
            if self.untrained_random:
                clip_m = open_clip_mod.create_model(arch, pretrained=None)
                visual = clip_m.visual
                self._backend_source = f"open_clip:{arch}"
                return visual, list(visual.transformer.resblocks), lambda h, w: (h // patch, w // patch), (CLIP_MEAN, CLIP_STD)
            if self.checkpoint_path is not None:
                clip_m = open_clip_mod.create_model(arch, pretrained=str(self.checkpoint_path))
                visual = clip_m.visual
                self._backend_source = f"open_clip_loaded:{arch}:{self.checkpoint_path}"
                return visual, list(visual.transformer.resblocks), lambda h, w: (h // patch, w // patch), (CLIP_MEAN, CLIP_STD)
            if not self.allow_remote_download:
                if patch == 32 and (self.local_clip_dir / "pytorch_model.bin").is_file():
                    return self._build_clip_b32()
                raise PretrainedWeightsUnavailableError(
                    f"Pretrained weights unavailable for '{name}' with allow_remote_download=False "
                    "and no `checkpoint_path`."
                )
            cache_dir = require_safe_cache_dir("OPENCLIP_CACHE_DIR")
            clip_m = open_clip_mod.create_model(arch, pretrained="laion2b_s34b_b79k", cache_dir=str(cache_dir))
            visual = clip_m.visual
            self._backend_source = f"open_clip:{arch}"
            return visual, list(visual.transformer.resblocks), lambda h, w: (h // patch, w // patch), (CLIP_MEAN, CLIP_STD)

        if patch == 32:
            return self._build_clip_b32()

        model = PureCLIPVisionModel(
            image_size=self.input_size[0],
            patch_size=16,
            in_chans=3,
            hidden_size=768,
            num_hidden_layers=12,
            num_attention_heads=12,
            intermediate_size=3072,
            quick_gelu=True,
        )
        if not self.untrained_random:
            if self.checkpoint_path is None:
                raise PretrainedWeightsUnavailableError(
                    f"Pretrained weights unavailable for '{name}' (open_clip not installed and no `checkpoint_path`)."
                )
            _load_local_state_dict(model, self.checkpoint_path, strip_prefix="vision_model.")
            self._backend_source = f"pure_pytorch_openclip_b16_loaded:{self.checkpoint_path}"
        else:
            self._backend_source = "pure_pytorch_openclip_b16"
        return model, model.hook_modules(), lambda h, w: (h // 16, w // 16), (CLIP_MEAN, CLIP_STD)

    def _build_resnet(self, name: str):
        timm_name = "resnet50" if name == "resnet50" else "resnet18"
        timm_mod = None
        try:
            import timm  # type: ignore
            timm_mod = timm
        except Exception:
            timm_mod = None

        # Use identical topology for trained and untrained_random controls
        if timm_mod is not None:
            if self.untrained_random:
                model = timm_mod.create_model(timm_name, pretrained=False)
                blocks = list(model.layer1) + list(model.layer2) + list(model.layer3) + list(model.layer4)
                self._backend_source = f"timm:{timm_name}"
                return model, blocks, None, (IMAGENET_MEAN, IMAGENET_STD)
            if self.checkpoint_path is not None:
                model = timm_mod.create_model(timm_name, pretrained=False)
                _load_local_state_dict(model, self.checkpoint_path)
                blocks = list(model.layer1) + list(model.layer2) + list(model.layer3) + list(model.layer4)
                self._backend_source = f"timm_loaded:{timm_name}:{self.checkpoint_path}"
                return model, blocks, None, (IMAGENET_MEAN, IMAGENET_STD)
            if not self.allow_remote_download:
                raise PretrainedWeightsUnavailableError(
                    f"Pretrained weights unavailable for '{name}' with allow_remote_download=False "
                    "and no `checkpoint_path`. Pass `checkpoint_path`, enable `allow_remote_download=True`, "
                    "or set `untrained_random=True`."
                )
            model = _timm_create_pretrained(timm_mod, timm_name)
            blocks = list(model.layer1) + list(model.layer2) + list(model.layer3) + list(model.layer4)
            self._backend_source = f"timm:{timm_name}"
            return model, blocks, None, (IMAGENET_MEAN, IMAGENET_STD)

        depths = (3, 4, 6, 3) if name == "resnet50" else (2, 2, 2, 2)
        block_type = "bottleneck" if name == "resnet50" else "basic"
        model = PureResNetBackbone(in_chans=3, stage_depths=depths, stage_dims=(64, 128, 256, 512), block_type=block_type)
        if not self.untrained_random:
            if self.checkpoint_path is None:
                raise PretrainedWeightsUnavailableError(
                    f"Pretrained weights unavailable for '{name}' (timm not installed and no `checkpoint_path`). "
                    "Provide `checkpoint_path` or set `untrained_random=True`."
                )
            _load_local_state_dict(model, self.checkpoint_path)
            self._backend_source = f"pure_pytorch_{name}_loaded:{self.checkpoint_path}"
        else:
            self._backend_source = f"pure_pytorch_{name}"
        return model, model.hook_modules(), None, (IMAGENET_MEAN, IMAGENET_STD)

    def _build_convnext(self, name: str):
        in_chans = 1 if name == "convnext_s_lwir" else 3
        norm_stats = ((0.0,), (1.0,)) if in_chans == 1 else (IMAGENET_MEAN, IMAGENET_STD)
        timm_name = "convnext_tiny" if name == "convnext_tiny" else "convnext_small"
        timm_mod = None
        try:
            import timm  # type: ignore
            timm_mod = timm
        except Exception:
            timm_mod = None

        if timm_mod is not None:
            if self.untrained_random:
                model = timm_mod.create_model(timm_name, pretrained=False, in_chans=in_chans)
                blocks = [blk for st in model.stages for blk in st.blocks]
                self._backend_source = f"timm:{timm_name}"
                return model, blocks, None, norm_stats
            if self.checkpoint_path is not None:
                model = timm_mod.create_model(timm_name, pretrained=False, in_chans=in_chans)
                _load_local_state_dict(model, self.checkpoint_path)
                blocks = [blk for st in model.stages for blk in st.blocks]
                self._backend_source = f"timm_loaded:{timm_name}:{self.checkpoint_path}"
                return model, blocks, None, norm_stats
            if not self.allow_remote_download:
                raise PretrainedWeightsUnavailableError(
                    f"Pretrained weights unavailable for '{name}' with allow_remote_download=False "
                    "and no `checkpoint_path`. Pass `checkpoint_path`, enable `allow_remote_download=True`, "
                    "or set `untrained_random=True`."
                )
            model = _timm_create_pretrained(timm_mod, timm_name, in_chans=in_chans)
            blocks = [blk for st in model.stages for blk in st.blocks]
            self._backend_source = f"timm:{timm_name}"
            return model, blocks, None, norm_stats

        depths = (3, 3, 27, 3) if name in ("convnext_small", "convnext_s_lwir") else (3, 3, 9, 3)
        model = PureConvNeXtBackbone(in_chans=in_chans, depths=depths, dims=(96, 192, 384, 768))
        if not self.untrained_random:
            if self.checkpoint_path is None:
                raise PretrainedWeightsUnavailableError(
                    f"Pretrained weights unavailable for '{name}' (timm not installed and no `checkpoint_path`). "
                    "Provide `checkpoint_path` or set `untrained_random=True`."
                )
            _load_local_state_dict(model, self.checkpoint_path)
            self._backend_source = f"pure_pytorch_{name}_loaded:{self.checkpoint_path}"
        else:
            self._backend_source = f"pure_pytorch_{name}"
        return model, model.hook_modules(), None, norm_stats

    def preprocess(
        self,
        image: Union[np.ndarray, torch.Tensor],
        lwir_encoding: str = "auto",
    ) -> torch.Tensor:
        """Convert RGB `(H, W, 3)` / `(B, H, W, 3)` or LWIR `(H, W)` / `(B, H, W)` to model tensor."""
        if isinstance(image, np.ndarray):
            arr = np.ascontiguousarray(image) if not image.flags.writeable else image
            if self.spec.modality == "lwir":
                if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[-1] == 1):
                    arr_n = normalize_lwir_16bit(arr, lwir_encoding=lwir_encoding)
                    t = torch.from_numpy(arr_n).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
                elif arr.ndim == 3:
                    t = torch.stack(
                        [torch.from_numpy(normalize_lwir_16bit(arr[i], lwir_encoding=lwir_encoding)) for i in range(arr.shape[0])]
                    ).unsqueeze(1)
                else:
                    raise ValueError(f"Unsupported LWIR array shape {arr.shape}")
            else:
                if arr.ndim == 3 and arr.shape[-1] == 3:
                    arr_f = _scale_rgb_array_to_unit_float(arr)[None, ...]
                    t = torch.from_numpy(arr_f).permute(0, 3, 1, 2)
                elif arr.ndim == 4 and arr.shape[-1] == 3:
                    arr_f = _scale_rgb_array_to_unit_float(arr)
                    t = torch.from_numpy(arr_f).permute(0, 3, 1, 2)
                elif arr.ndim == 4 and arr.shape[1] == 3:
                    arr_f = _scale_rgb_array_to_unit_float(arr)
                    t = torch.from_numpy(arr_f)
                else:
                    raise ValueError(f"Unsupported RGB array shape {arr.shape}")
        else:
            if self.spec.modality == "lwir":
                if image.ndim == 2:
                    t = torch.from_numpy(normalize_lwir_16bit(image, lwir_encoding=lwir_encoding)).unsqueeze(0).unsqueeze(0)
                elif image.ndim == 3:
                    t = torch.stack(
                        [torch.from_numpy(normalize_lwir_16bit(image[i], lwir_encoding=lwir_encoding)) for i in range(image.shape[0])]
                    ).unsqueeze(1)
                elif image.ndim == 4 and image.shape[1] == 1:
                    t = torch.stack(
                        [torch.from_numpy(normalize_lwir_16bit(image[i, 0], lwir_encoding=lwir_encoding)) for i in range(image.shape[0])]
                    ).unsqueeze(1)
                else:
                    raise ValueError(f"Unsupported LWIR tensor shape {image.shape}")
            else:
                t = _scale_rgb_tensor_to_unit_float(image)
                if t.ndim == 3 and t.shape[0] == 3:
                    t = t.unsqueeze(0)
                elif t.ndim == 3 and t.shape[-1] == 3:
                    t = t.permute(2, 0, 1).unsqueeze(0)
                elif t.ndim == 4 and t.shape[-1] == 3:
                    t = t.permute(0, 3, 1, 2)
                elif not (t.ndim == 4 and t.shape[1] == 3):
                    raise ValueError(f"Unsupported RGB tensor shape {t.shape}")

        return self._resize_and_norm(t)

    def _resize_and_norm(self, t: torch.Tensor) -> torch.Tensor:
        target_h, target_w = self.input_size
        if t.shape[-2:] != (target_h, target_w):
            t = F.interpolate(t, size=(target_h, target_w), mode="bilinear", align_corners=False)
        mean, std = self._norm_stats
        mean_t = torch.tensor(mean, dtype=t.dtype, device=t.device).view(1, -1, 1, 1)
        std_t = torch.tensor(std, dtype=t.dtype, device=t.device).view(1, -1, 1, 1)
        return (t - mean_t) / std_t

    def _reshape_hook_activation(self, act: torch.Tensor, bsz_expected: int, h_in: int, w_in: int) -> torch.Tensor:
        """Convert hook tensor `(B, N, C)`, `(N, B, C)`, or `(B, C, H, W)` into spatial `(B, C, H_p, W_p)`."""
        if act.ndim == 4:
            return act
        if act.ndim == 3:
            if act.shape[0] != bsz_expected and act.shape[1] == bsz_expected:
                act = act.transpose(0, 1).contiguous()
            bsz, seq_len, dim = act.shape
            if self._patch_grid_fn is not None:
                h_p, w_p = self._patch_grid_fn(h_in, w_in)
            else:
                s = int(round(math.sqrt(max(1, seq_len - 1))))
                h_p, w_p = s, s
            expected_patches = h_p * w_p
            if seq_len == expected_patches + 1:
                patches = act[:, 1:, :]  # strip CLS token
            elif seq_len > expected_patches:
                patches = act[:, seq_len - expected_patches :, :]  # strip CLS + register tokens
            elif seq_len == expected_patches:
                patches = act
            else:
                raise RuntimeError(f"Token count {seq_len} smaller than grid {h_p}x{w_p}={expected_patches}")
            return patches.transpose(1, 2).contiguous().view(bsz, dim, h_p, w_p)
        raise RuntimeError(f"Unexpected hook activation shape {tuple(act.shape)}")

    @torch.inference_mode()
    def extract_multidepth(
        self,
        image: Union[np.ndarray, torch.Tensor],
        lwir_encoding: str = "auto",
    ) -> Dict[str, torch.Tensor]:
        """Run single frozen forward pass and return `{shallow, mid, final}` spatial feature maps `(B, C, H_p, W_p)`."""
        x = self.preprocess(image, lwir_encoding=lwir_encoding).to(self.compute_device)
        bsz, _, h_in, w_in = x.shape
        self._captured.clear()
        try:
            if self._backend_source.startswith("transformers_local:"):
                try:
                    _ = self.model(x, interpolate_pos_encoding=True)
                except TypeError:
                    _ = self.model(x)
            else:
                _ = self.model(x)
            out: Dict[str, torch.Tensor] = {}
            for band, idx in self.depth_indices.items():
                if idx not in self._captured:
                    raise RuntimeError(f"Forward hook for band '{band}' (layer {idx}) did not fire.")
                out[band] = self._reshape_hook_activation(self._captured[idx], bsz, h_in, w_in)
            return out
        finally:
            self._captured.clear()

    @torch.inference_mode()
    def extract_spatial_features(
        self,
        image: Union[np.ndarray, torch.Tensor],
        depth_band: Optional[str] = None,
        lwir_encoding: str = "auto",
    ) -> torch.Tensor:
        """Extract spatial feature map `(B, C, H_p, W_p)` at the configured or requested depth band."""
        band = depth_band or self.depth_band
        feats = self.extract_multidepth(image, lwir_encoding=lwir_encoding)
        if band not in feats:
            raise KeyError(f"Unknown depth_band '{band}'. Available: {list(feats)}")
        return feats[band]


# ---------------------------------------------------------------------------
# SLIC Superpixel Regional Segmentation & Mean-Cov Patch Pooling
# ---------------------------------------------------------------------------

def _scale_rgb_array_to_unit_float(arr: np.ndarray) -> np.ndarray:
    """Scale integer RGB by dtype max before float cast; scale >1.5 float RGB by 255."""
    if np.issubdtype(arr.dtype, np.integer):
        return (arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)).astype(np.float32)
    out = arr.astype(np.float32)
    if out.size > 0 and float(np.max(out)) > 1.5:
        out = out / 255.0
    return out


def _scale_rgb_tensor_to_unit_float(t: torch.Tensor) -> torch.Tensor:
    """Scale integer RGB tensor by dtype max before float cast; scale >1.5 float RGB by 255."""
    if not t.is_floating_point():
        denom = 255.0 if t.dtype == torch.uint8 else float(torch.iinfo(t.dtype).max)
        return t.float() / denom
    out = t.float()
    if out.numel() > 0 and float(out.max()) > 1.5:
        out = out / 255.0
    return out


def _rgb_to_opponent(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8/uint16/float RGB `(H, W, 3)` to compact perceptual opponent channels `(H, W, 3)`."""
    arr = _scale_rgb_array_to_unit_float(rgb)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    rg = (r - g) * 0.5
    by = (0.5 * (r + g) - b) * 0.5
    return np.stack([lum, rg, by], axis=-1)


def compute_slic_superpixels(
    image: np.ndarray,
    num_regions: int = 48,
    compactness: float = 0.25,
    corridor_mask: Optional[np.ndarray] = None,
    working_max_side: int = 160,
    n_iters: int = 8,
    use_skimage_if_available: bool = True,
    lwir_encoding: str = "auto",
) -> np.ndarray:
    """Segment RGB or LWIR image into `<= num_regions` contiguous superpixel labels `0..K-1` (`-1` outside mask).

    Uses `skimage.segmentation.slic` when available, otherwise runs a fast deterministic
    pure-NumPy vectorized SLIC clustering at `working_max_side` and upsamples cleanly.
    """
    if image.ndim == 2:
        feat_full = normalize_lwir_16bit(image, lwir_encoding=lwir_encoding)[..., None]
    elif image.ndim == 3 and image.shape[-1] == 1:
        feat_full = normalize_lwir_16bit(image[..., 0], lwir_encoding=lwir_encoding)[..., None]
    elif image.ndim == 3 and image.shape[-1] == 3:
        feat_full = _rgb_to_opponent(image)
    else:
        raise ValueError(f"Unsupported image shape for SLIC: {image.shape}")

    H, W = feat_full.shape[:2]
    if corridor_mask is not None:
        mask = np.asarray(corridor_mask, dtype=bool)
        if mask.shape != (H, W):
            raise ValueError(f"corridor_mask shape {mask.shape} != {(H, W)}")
    else:
        mask = np.ones((H, W), dtype=bool)

    if not np.any(mask):
        return np.full((H, W), -1, dtype=np.int32)

    if use_skimage_if_available and image.ndim == 3 and image.shape[-1] == 3:
        try:
            from skimage.segmentation import slic  # type: ignore

            rgb_unit = np.clip(_scale_rgb_array_to_unit_float(image), 0.0, 1.0)
            labels = slic(
                rgb_unit,
                n_segments=int(num_regions),
                compactness=float(compactness),
                mask=mask,
                start_label=0,
                channel_axis=-1,
            ).astype(np.int32)
            # skimage assigns -1 (or 0 depending on version) outside mask; remap valid IDs to 0..K-1
            if not np.all(mask):
                labels[~mask] = -1
            valid_ids = np.unique(labels[labels >= 0])
            remap = np.full(int(labels.max()) + 2, -1, dtype=np.int32)
            for new_id, old_id in enumerate(valid_ids):
                remap[old_id] = new_id
            out = np.where(labels >= 0, remap[np.maximum(0, labels)], -1)
            return out.astype(np.int32)
        except Exception:
            pass

    # Deterministic pure-NumPy vectorized SLIC on downsampled grid
    scale = min(1.0, float(working_max_side) / float(max(H, W)))
    w_h = max(16, int(round(H * scale)))
    w_w = max(16, int(round(W * scale)))
    ry = np.linspace(0, H - 1, w_h).astype(np.int32)
    rx = np.linspace(0, W - 1, w_w).astype(np.int32)
    feat_small = feat_full[np.ix_(ry, rx)]  # (w_h, w_w, C)
    mask_small = mask[np.ix_(ry, rx)]

    valid_yx = np.argwhere(mask_small)
    n_valid = len(valid_yx)
    if n_valid == 0:
        return np.full((H, W), -1, dtype=np.int32)

    k_target = max(1, min(int(num_regions), n_valid))
    # Initialize centers on uniform grid inside valid mask
    grid_aspect = float(w_w) / float(max(1, w_h))
    ny = max(1, int(round(math.sqrt(k_target / max(1e-3, grid_aspect)))))
    nx = max(1, int(math.ceil(k_target / ny)))
    cy_grid = np.linspace(0.5 * w_h / ny, w_h - 0.5 * w_h / ny, ny)
    cx_grid = np.linspace(0.5 * w_w / nx, w_w - 0.5 * w_w / nx, nx)
    centers_yx: List[Tuple[int, int]] = []
    for cy in cy_grid:
        for cx in cx_grid:
            iy = int(np.clip(round(cy), 0, w_h - 1))
            ix = int(np.clip(round(cx), 0, w_w - 1))
            if mask_small[iy, ix]:
                centers_yx.append((iy, ix))
            else:
                # Snap to nearest valid pixel inside mask
                d2 = (valid_yx[:, 0] - iy) ** 2 + (valid_yx[:, 1] - ix) ** 2
                nearest = valid_yx[int(np.argmin(d2))]
                centers_yx.append((int(nearest[0]), int(nearest[1])))
            if len(centers_yx) >= k_target:
                break
        if len(centers_yx) >= k_target:
            break

    centers_yx_arr = np.asarray(centers_yx, dtype=np.float32)  # (K, 2)
    centers_feat = feat_small[centers_yx_arr[:, 0].astype(np.int32), centers_yx_arr[:, 1].astype(np.int32)]  # (K, C)

    yy, xx = np.meshgrid(np.arange(w_h, dtype=np.float32), np.arange(w_w, dtype=np.float32), indexing="ij")
    pix_yx = np.stack([yy[mask_small], xx[mask_small]], axis=-1)  # (N_v, 2)
    pix_feat = feat_small[mask_small]  # (N_v, C)

    grid_step = math.sqrt(float(n_valid) / float(len(centers_yx_arr)))
    spatial_weight = (compactness / max(1.0, grid_step)) ** 2

    labels_valid = np.zeros(n_valid, dtype=np.int32)
    for _ in range(n_iters):
        # (N_v, K) squared distance in appearance + weighted spatial coords
        diff_f = pix_feat[:, None, :] - centers_feat[None, :, :]
        dist_f2 = np.sum(diff_f * diff_f, axis=-1)
        diff_s = pix_yx[:, None, :] - centers_yx_arr[None, :, :]
        dist_s2 = np.sum(diff_s * diff_s, axis=-1)
        labels_valid = np.argmin(dist_f2 + spatial_weight * dist_s2, axis=1).astype(np.int32)

        # Vectorized center update
        counts = np.bincount(labels_valid, minlength=len(centers_yx_arr)).astype(np.float32)
        non_empty = counts > 0
        if np.any(non_empty):
            sum_yx = np.zeros_like(centers_yx_arr)
            np.add.at(sum_yx, labels_valid, pix_yx)
            centers_yx_arr[non_empty] = sum_yx[non_empty] / counts[non_empty, None]

            sum_f = np.zeros_like(centers_feat)
            np.add.at(sum_f, labels_valid, pix_feat)
            centers_feat[non_empty] = sum_f[non_empty] / counts[non_empty, None]

    # Compact label IDs to 0..K_actual-1
    unique_ids = np.unique(labels_valid)
    remap = np.zeros(len(centers_yx_arr), dtype=np.int32)
    for new_id, old_id in enumerate(unique_ids):
        remap[old_id] = new_id
    labels_valid = remap[labels_valid]

    labels_small = np.full((w_h, w_w), -1, dtype=np.int32)
    labels_small[mask_small] = labels_valid

    # Nearest-neighbor upsample to (H, W) and enforce original corridor_mask
    iy_up = np.clip(np.round(np.linspace(0, w_h - 1, H)).astype(np.int32), 0, w_h - 1)
    ix_up = np.clip(np.round(np.linspace(0, w_w - 1, W)).astype(np.int32), 0, w_w - 1)
    labels_full = labels_small[np.ix_(iy_up, ix_up)]
    if not np.all(mask):
        labels_full = np.where(mask, labels_full, -1)
    return labels_full.astype(np.int32)


def pool_region_descriptors(
    spatial_features: Union[np.ndarray, torch.Tensor],
    region_labels: np.ndarray,
    cov_mode: str = "diag",
    sketch_dim: int = 16,
    seed: int = 42,
) -> Dict[int, np.ndarray]:
    """Pool spatial mid-layer features `(C, H_p, W_p)` inside each superpixel using mean + covariance.

    Args:
        spatial_features: Tensor/array of shape `(C, H_p, W_p)` or `(1, C, H_p, W_p)`.
        region_labels: Integer array `(H, W)` with region IDs `>= 0` (`-1` ignored).
        cov_mode:
            - `"diag"`: `[mean, std]` -> `2 * C` dims (compact, captures 1st + 2nd moments).
            - `"sketch"`: `[mean, upper_tri_cov(P @ x)]` -> `C + p*(p+1)//2` dims using a
              deterministic orthogonal subspace projection (`p=sketch_dim`) to retain off-diagonal
              cross-channel texture covariance without `O(C^2)` blowup.
            - `"full"`: `[mean, upper_tri_cov(x)]` -> `C + C*(C+1)//2` dims (for small `C`).
    """
    feat = spatial_features.detach().cpu().numpy() if isinstance(spatial_features, torch.Tensor) else np.asarray(spatial_features)
    if feat.ndim == 4:
        if feat.shape[0] != 1:
            raise ValueError(f"Expected single-frame spatial features, got batch {feat.shape[0]}")
        feat = feat[0]
    if feat.ndim != 3:
        raise ValueError(f"Expected (C, H_p, W_p) spatial features, got {feat.shape}")

    C, H_p, W_p = feat.shape
    H, W = region_labels.shape
    # Nearest-neighbor sample superpixel labels at patch centers
    py = np.clip(((np.arange(H_p) + 0.5) * H / H_p).astype(np.int32), 0, H - 1)
    px = np.clip(((np.arange(W_p) + 0.5) * W / W_p).astype(np.int32), 0, W - 1)
    patch_labels = region_labels[np.ix_(py, px)]  # (H_p, W_p)

    # Prebuild deterministic orthogonal sketch matrix if requested
    proj_mat: Optional[np.ndarray] = None
    if cov_mode == "sketch":
        p = min(C, int(sketch_dim))
        rng = np.random.default_rng(seed)
        raw = rng.standard_normal((C, p)).astype(np.float32)
        q, _ = np.linalg.qr(raw)
        proj_mat = q[:, :p].astype(np.float32)

    valid_ids = [int(rid) for rid in np.unique(region_labels) if rid >= 0]
    descriptors: Dict[int, np.ndarray] = {}

    feat_hwc = np.transpose(feat, (1, 2, 0)).astype(np.float32)  # (H_p, W_p, C)
    # Fallback bilinear feature lookup for tiny superpixels that don't hit a patch center
    for rid in valid_ids:
        pts = feat_hwc[patch_labels == rid]
        if len(pts) == 0:
            ys, xs = np.where(region_labels == rid)
            cy_f = float(np.clip((float(np.mean(ys)) + 0.5) * float(H_p) / float(H) - 0.5, 0.0, float(H_p - 1)))
            cx_f = float(np.clip((float(np.mean(xs)) + 0.5) * float(W_p) / float(W) - 0.5, 0.0, float(W_p - 1)))
            y0 = int(math.floor(cy_f))
            x0 = int(math.floor(cx_f))
            y1 = min(y0 + 1, H_p - 1)
            x1 = min(x0 + 1, W_p - 1)
            wy = cy_f - float(y0)
            wx = cx_f - float(x0)
            interp = (
                (1.0 - wy) * (1.0 - wx) * feat_hwc[y0, x0]
                + (1.0 - wy) * wx * feat_hwc[y0, x1]
                + wy * (1.0 - wx) * feat_hwc[y1, x0]
                + wy * wx * feat_hwc[y1, x1]
            )
            pts = interp[None, :]

        mean_vec = np.mean(pts, axis=0)
        if cov_mode == "diag":
            std_vec = np.std(pts, axis=0) if len(pts) > 1 else np.zeros(C, dtype=np.float32)
            desc = np.concatenate([mean_vec, std_vec], axis=0)
        elif cov_mode == "sketch":
            assert proj_mat is not None
            proj = (pts - mean_vec) @ proj_mat  # (N_k, p)
            p = proj.shape[1]
            if len(pts) > 1:
                cov = (proj.T @ proj) / float(len(pts))
            else:
                cov = np.zeros((p, p), dtype=np.float32)
            tri_idx = np.triu_indices(p)
            desc = np.concatenate([mean_vec, cov[tri_idx]], axis=0)
        elif cov_mode == "full":
            if len(pts) > 1:
                centered = pts - mean_vec
                cov = (centered.T @ centered) / float(len(pts))
            else:
                cov = np.zeros((C, C), dtype=np.float32)
            tri_idx = np.triu_indices(C)
            desc = np.concatenate([mean_vec, cov[tri_idx]], axis=0)
        else:
            raise ValueError(f"Unknown cov_mode '{cov_mode}'. Expected 'diag', 'sketch', or 'full'.")

        descriptors[rid] = desc.astype(np.float32)

    return descriptors


# ---------------------------------------------------------------------------
# 3D World Anchor Projection (Extrinsics + Ground / Heightfield Ray Intersection)
# ---------------------------------------------------------------------------

@dataclass
class CameraExtrinsicsIntrinsics:
    """Canonical right-handed +Z-up camera model matching `UniversalSceneSpec` & MuJoCo."""

    pos_xyz: Tuple[float, float, float]
    lookat_xyz: Tuple[float, float, float]
    up_xyz: Tuple[float, float, float]
    width: int
    height: int
    hfov_deg: float

    def basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return orthonormal `(right, true_up, forward)` unit vectors in world coordinates."""
        p = np.asarray(self.pos_xyz, dtype=np.float64)
        l = np.asarray(self.lookat_xyz, dtype=np.float64)
        u = np.asarray(self.up_xyz, dtype=np.float64)
        forward = l - p
        forward /= max(1e-9, float(np.linalg.norm(forward)))
        right = np.cross(forward, u)
        if np.linalg.norm(right) < 1e-6:
            right = np.cross(forward, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        right /= max(1e-9, float(np.linalg.norm(right)))
        true_up = np.cross(right, forward)
        true_up /= max(1e-9, float(np.linalg.norm(true_up)))
        return right, true_up, forward

    def focal_px(self) -> float:
        return (0.5 * float(self.width)) / max(1e-6, math.tan(0.5 * math.radians(self.hfov_deg)))

    def pixel_rays(self, us: np.ndarray, vs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute ray origin and unit world directions for pixel coordinates `(us, vs)`."""
        right, true_up, forward = self.basis()
        f = self.focal_px()
        cx = 0.5 * float(self.width)
        cy = 0.5 * float(self.height)
        x_cam = (us.astype(np.float64) - cx) / f
        y_cam = (cy - vs.astype(np.float64)) / f
        dirs = (
            forward[None, :]
            + x_cam[:, None] * right[None, :]
            + y_cam[:, None] * true_up[None, :]
        )
        norms = np.linalg.norm(dirs, axis=-1, keepdims=True)
        dirs = dirs / np.maximum(1e-9, norms)
        return np.asarray(self.pos_xyz, dtype=np.float64), dirs


def intersect_rays_with_terrain(
    origin_xyz: np.ndarray,
    ray_dirs: np.ndarray,
    ground_z: float = 0.0,
    heightfield_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    max_range_m: float = 150.0,
    march_steps: int = 80,
) -> Tuple[np.ndarray, np.ndarray]:
    """Intersect world rays with planar ground `z=ground_z` or general `heightfield_fn(x, y)`.

    Returns:
        points_xyz: `(N, 3)` float64 world hit coordinates.
        valid_mask: `(N,)` bool indicating rays that hit terrain within `(0, max_range_m]`.
    """
    n = ray_dirs.shape[0]
    pts = np.zeros((n, 3), dtype=np.float64)
    valid = np.zeros(n, dtype=bool)

    if heightfield_fn is None:
        dz = ray_dirs[:, 2]
        # Allow intersections below camera when camera is above ground_z (or vice versa)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (float(ground_z) - origin_xyz[2]) / dz
        valid = (np.abs(dz) > 1e-6) & (t > 0.05) & (t <= max_range_m)
        pts[valid] = origin_xyz[None, :] + t[valid, None] * ray_dirs[valid]
        return pts, valid

    # Ray-marching + binary refinement for arbitrary 2.5D heightfield
    ts = np.linspace(0.2, max_range_m, march_steps, dtype=np.float64)
    for idx in range(n):
        d = ray_dirs[idx]
        if d[2] > 0.25:
            # Steep upward sky ray cannot hit ground heightfield below
            continue
        ray_pts = origin_xyz[None, :] + ts[:, None] * d[None, :]
        gz = np.asarray(heightfield_fn(ray_pts[:, 0], ray_pts[:, 1]), dtype=np.float64)
        below = ray_pts[:, 2] <= gz
        hits = np.where(below)[0]
        if len(hits) == 0:
            continue
        hi_idx = int(hits[0])
        t_lo = 0.05 if hi_idx == 0 else float(ts[hi_idx - 1])
        t_hi = float(ts[hi_idx])
        for _ in range(12):
            t_mid = 0.5 * (t_lo + t_hi)
            p_mid = origin_xyz + t_mid * d
            z_g = float(np.asarray(heightfield_fn(np.array([p_mid[0]]), np.array([p_mid[1]]))).item())
            if p_mid[2] <= z_g:
                t_hi = t_mid
            else:
                t_lo = t_mid
        pts[idx] = origin_xyz + t_hi * d
        valid[idx] = True

    return pts, valid


def project_regions_to_3d_anchors(
    region_labels: np.ndarray,
    descriptors: Dict[int, np.ndarray],
    camera: CameraExtrinsicsIntrinsics,
    source_modality: str,
    ground_z: float = 0.0,
    heightfield_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    max_range_m: float = 150.0,
    min_radius_m: float = 0.20,
    max_pixels_per_region: int = 128,
) -> List[AnchorRegionToken]:
    """Backproject SLIC superpixels via ray-terrain intersection into `AnchorRegionToken`s."""
    tokens: List[AnchorRegionToken] = []
    for rid, desc in sorted(descriptors.items()):
        ys, xs = np.where(region_labels == rid)
        if len(ys) == 0:
            continue
        if len(ys) > max_pixels_per_region:
            sel = np.round(np.linspace(0, len(ys) - 1, num=max_pixels_per_region)).astype(np.int64)
            ys = ys[sel]
            xs = xs[sel]

        origin, dirs = camera.pixel_rays(xs.astype(np.float64) + 0.5, ys.astype(np.float64) + 0.5)
        pts_3d, valid = intersect_rays_with_terrain(
            origin, dirs, ground_z=ground_z, heightfield_fn=heightfield_fn, max_range_m=max_range_m
        )
        if not np.any(valid):
            continue
        pts_valid = pts_3d[valid]
        centroid = np.mean(pts_valid, axis=0)
        dists = np.linalg.norm(pts_valid - centroid[None, :], axis=-1)
        radius = float(np.percentile(dists, 90)) if len(dists) >= 3 else float(np.max(dists))
        radius = max(min_radius_m, radius)
        tokens.append(
            AnchorRegionToken(
                anchor_xyz=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
                radius_m=float(radius),
                descriptor=desc,
                source_modality=source_modality,
            )
        )
    return tokens


# ---------------------------------------------------------------------------
# High-Level End-to-End Pipeline Wrapper
# ---------------------------------------------------------------------------

@dataclass
class PerceptionExtractionPipeline:
    """Combines frozen mid-layer backbone, SLIC superpixels, mean-cov pooling & 3D anchors."""

    backbone_name: str = "clip_vit_b32"
    depth_band: str = "mid"
    depth_fraction: Optional[float] = None
    untrained_random: bool = False
    random_seed: int = 42
    num_regions: int = 48
    cov_mode: str = "diag"
    input_size: Optional[Tuple[int, int]] = None
    device: Optional[Union[str, torch.device]] = None
    checkpoint_path: Optional[Union[str, Path]] = None
    allow_remote_download: bool = False
    max_vram_gb: Optional[float] = 12.0
    extractor: FrozenMidLayerExtractor = field(init=False)

    def __post_init__(self) -> None:
        self.extractor = FrozenMidLayerExtractor(
            backbone_name=self.backbone_name,
            depth_band=self.depth_band,
            depth_fraction=self.depth_fraction,
            untrained_random=self.untrained_random,
            random_seed=self.random_seed,
            input_size=self.input_size,
            device=self.device,
            checkpoint_path=self.checkpoint_path,
            allow_remote_download=self.allow_remote_download,
            max_vram_gb=self.max_vram_gb,
        )

    def extract_anchored_tokens(
        self,
        image: np.ndarray,
        camera: CameraExtrinsicsIntrinsics,
        source_modality: Optional[str] = None,
        corridor_mask: Optional[np.ndarray] = None,
        ground_z: float = 0.0,
        heightfield_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        depth_band: Optional[str] = None,
        lwir_encoding: str = "auto",
    ) -> List[AnchorRegionToken]:
        """Extract 3D-anchored sparse region tokens from an RGB or 16-bit LWIR frame."""
        modality = source_modality or self.extractor.spec.modality
        spatial = self.extractor.extract_spatial_features(
            image, depth_band=depth_band, lwir_encoding=lwir_encoding
        )
        labels = compute_slic_superpixels(
            image,
            num_regions=self.num_regions,
            corridor_mask=corridor_mask,
            lwir_encoding=lwir_encoding,
        )
        descs = pool_region_descriptors(spatial, labels, cov_mode=self.cov_mode, seed=self.random_seed)
        return project_regions_to_3d_anchors(
            region_labels=labels,
            descriptors=descs,
            camera=camera,
            source_modality=modality,
            ground_z=ground_z,
            heightfield_fn=heightfield_fn,
        )


def _run_module_smoke() -> None:
    """Quick built-in self-test when executed directly."""
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    lwir = rng.integers(29200, 30000, size=(256, 320), dtype=np.uint16)

    cam_uav = CameraExtrinsicsIntrinsics(
        pos_xyz=(28.0, 0.0, 35.0),
        lookat_xyz=(28.0, 0.0, 0.0),
        up_xyz=(1.0, 0.0, 0.0),
        width=320,
        height=240,
        hfov_deg=72.0,
    )
    pipe_rgb = PerceptionExtractionPipeline(backbone_name="clip_vit_b32", depth_band="mid", num_regions=24, device="cpu")
    tokens_rgb = pipe_rgb.extract_anchored_tokens(rgb, cam_uav, source_modality="uav_rgb")
    assert len(tokens_rgb) > 0, "Expected non-empty RGB tokens"

    pipe_lwir = PerceptionExtractionPipeline(
        backbone_name="convnext_s_lwir", depth_band="mid", untrained_random=True, num_regions=24, device="cpu"
    )
    tokens_lwir = pipe_lwir.extract_anchored_tokens(
        lwir, cam_uav, source_modality="uav_lwir", lwir_encoding="centikelvin"
    )
    assert len(tokens_lwir) > 0, "Expected non-empty LWIR tokens"

    print(
        f"[OK] midlayer_extractor smoke passed: "
        f"rgb_tokens={len(tokens_rgb)} (dim={tokens_rgb[0].descriptor.shape[0]}, src={pipe_rgb.extractor.backend_source}), "
        f"lwir_tokens={len(tokens_lwir)} (dim={tokens_lwir[0].descriptor.shape[0]}, src={pipe_lwir.extractor.backend_source})"
    )


if __name__ == "__main__":
    _run_module_smoke()
