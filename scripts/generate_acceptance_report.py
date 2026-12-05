#!/usr/bin/env python3
"""Grounded, researcher-facing offline HTML run report for the SC2I embodied-physics simulation platform.

Reads ONLY the artefacts of one run in `/mnt/nas/zhiweiw/data/episodes/<run_id>/`:
  - metrics.json                      (gate results written by scripts/run_acceptance_gates.py)
  - episodes_100.parquet              (100-episode paired stress run)
  - scout_telemetry.parquet           (k=1 scout probe telemetry across hidden-physics conditions)
  - media/multimodal_pointclouds.npz  (LiDAR / 77 GHz 4D radar pointclouds, clear vs fog)
  - replays_3d/*                      (MuJoCo 3.3.2 3D EGL scene stills + 3D robot motion GIFs + manifest)
  - isaac_rtx/*                       (optional Isaac Sim 4.5.0 Full-RTX renders + isaac_verify_summary.json)

Writes:
  - `/mnt/nas/zhiweiw/reports/<run_id>/index.html` + `assets/` + copied `metrics.json`
  - `/mnt/nas/zhiweiw/reports/index.html` (clean local redirect to `./<run_id>/index.html`)

Integrity & guardrail guarantees:
  - Strict NAS containment under `/mnt/nas/zhiweiw` with symlink rejection on every path component.
  - 100% offline: only local `assets/...` references; fails fast if offline `plotly.min.js` is missing.
  - `report_dir/assets/` is wiped cleanly on every run so no stale assets can remain.
  - Zero synthetic placeholder images: if Isaac Sim 4.5.0 RTX media are absent (`PENDING_GPU_HEADROOM`),
    the page honestly displays the verified MuJoCo 3.3.2 3D EGL visuals with explicit provenance and
    states why Isaac RTX awaits >= 4096 MiB GPU headroom.
  - Every staged 3D EGL still/replay, Poly Haven PBR swatch, and Isaac RTX/LWIR asset is SHA-256 and
    decode-verified against its canonical source manifest BEFORE transcoding to compressed web formats
    (WebP stills/posters + H.264 faststart MP4 replays); canonical sources in `data/episodes/` are never
    modified, and digest/decode mismatches are flagged unverified and never promoted.
  - Embedded JSON uses `allow_nan=False` and escapes `<`, `>`, `&`, U+2028, U+2029.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import html as _html
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio_ffmpeg
import numpy as np
import pandas as pd
import plotly
from PIL import Image

NAS_USER_ROOT = Path("/mnt/nas/zhiweiw").resolve()
PROJECT_ROOT = (NAS_USER_ROOT / "projects" / "embodied_sim").resolve()
ASSETS_ROOT = (PROJECT_ROOT / "assets").resolve()
REPORTS_ROOT = (NAS_USER_ROOT / "reports").resolve()
EPISODES_ROOT = (NAS_USER_ROOT / "data" / "episodes").resolve()

ISAAC_SCHEMA_VERSION = "realistic_v1_isaac_rtx_summary_v1"
REPLAYS_SCHEMA_VERSION = "realistic_v1_mujoco_3d_replays_v1"
EXPECTED_STILLS: Tuple[str, ...] = ("overview_3q", "aerial_topdown")
EXPECTED_REPLAYS: Tuple[str, ...] = ("tiangong_walk", "go2_trot", "agv_blind_skid", "agv_probe")
STILL_WH = (1280, 720)
REPLAY_WH = (640, 360)
REPLAY_FRAME_MS = 50
CANONICAL_WET_STONE_MU = 0.20
WEBP_STILL_QUALITY = 82
WEBP_POSTER_QUALITY = 80
WEBP_METHOD = 5
RTX_PNG_EXPECTED_WH: Dict[str, Tuple[int, int]] = {
    "overview_3q_robots.png": (1280, 720),
    "closeup_robots.png": (1280, 720),
    "aerial_rgb_clear.png": (1280, 720),
    "aerial_rgb_rain_wet.png": (1280, 720),
    "aerial_rgb_fog.png": (1280, 720),
    "ego_rgb_clear.png": (960, 540),
    "ego_rgb_rain_wet.png": (960, 540),
    "ego_rgb_fog.png": (960, 540),
    "wind_microburst_t0.png": (960, 540),
    "wind_microburst_t1.png": (960, 540),
    "wind_microburst_t2.png": (960, 540),
}
THERMAL_SHAPE = (512, 640)
_RESERVED_ASSET_RE = re.compile(
    r"^(plotly\.min\.js|aerial_rgb_.*|ego_rgb_.*|wind_microburst_.*|aerial_thermal_.*"
    r"|overview_3q_robots(\.[A-Za-z0-9]+)?|closeup_robots(\.[A-Za-z0-9]+)?"
    r"|pbr_.*|metrics\.json|index\.html)$"
)
RTX_PREFIX = "Isaac_Sim_4.5.0_"
WEATHERS = ("clear", "fog", "rain_wet")

# Heavy raw arrays that the UI never plots directly (still preserved in copied metrics.json).
_PRUNE_KEYS = {"z_trace_400n", "episodes_preview", "sample_tiangong_traj"}

_INFERNO = np.array(
    [
        [0.00, 0, 0, 4],
        [0.13, 31, 12, 72],
        [0.25, 85, 15, 109],
        [0.38, 136, 34, 106],
        [0.50, 186, 54, 85],
        [0.63, 227, 89, 51],
        [0.75, 249, 140, 10],
        [0.88, 249, 201, 50],
        [1.00, 252, 255, 164],
    ],
    dtype=np.float64,
)


# ----------------------------------------------------------------------------------------------
# Path containment & generic helpers
# ----------------------------------------------------------------------------------------------
def _is_safe_contained_path(path: Path, root: Path) -> bool:
    """Return True iff `path` has no symlink component below/at `root` and resolves inside `root`."""
    try:
        root_res = root.resolve(strict=True)
    except OSError:
        return False
    if root.is_symlink():
        return False
    cur = path
    checked: List[Path] = []
    while True:
        checked.append(cur)
        if cur == root or cur == root_res or cur.parent == cur:
            break
        cur = cur.parent
    for comp in checked:
        if comp.is_symlink():
            return False
    try:
        resolved = path.resolve(strict=False)
    except OSError:
        return False
    return resolved == root_res or root_res in resolved.parents


def _enforce_nas_dir(path: Path, must_exist: bool = False) -> Path:
    if not _is_safe_contained_path(path, NAS_USER_ROOT):
        raise ValueError(f"Unsafe path (symlink or escapes '{NAS_USER_ROOT}'): '{path}'")
    resolved = path.resolve(strict=must_exist)
    if resolved != NAS_USER_ROOT and NAS_USER_ROOT not in resolved.parents:
        raise ValueError(f"Path '{resolved}' escapes '{NAS_USER_ROOT}'.")
    return resolved


def _dig(obj: Any, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if not isinstance(obj, dict) or k not in obj:
            return default
        obj = obj[k]
    return default if obj is None else obj


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_load_json(path: Path, root: Path) -> Tuple[Optional[dict], Optional[str]]:
    if not _is_safe_contained_path(path, root):
        return None, "unsafe or symlinked path"
    if not path.is_file():
        return None, "missing"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None, "root is not a JSON object"
        return data, None
    except Exception as exc:
        return None, f"unreadable JSON ({exc})"


def _thermal_to_rgb(temp_c: np.ndarray, tmin: float, tmax: float) -> np.ndarray:
    t = np.nan_to_num(np.asarray(temp_c, dtype=np.float64), nan=tmin)
    norm = np.clip((t - tmin) / max(tmax - tmin, 1e-6), 0.0, 1.0)
    chans = [np.interp(norm, _INFERNO[:, 0], _INFERNO[:, c]) for c in (1, 2, 3)]
    return np.stack(chans, axis=-1).clip(0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------------------------
# Asset staging with strict per-asset SHA-256 verification & atomic web compression
# ----------------------------------------------------------------------------------------------
def _decode_image_meta(path: Path) -> Tuple[Optional[Tuple[int, int]], int, List[Optional[int]], Optional[str]]:
    """Fully decode an image (every frame for GIFs). Returns (size_wh, n_frames, frame_durations_ms, error)."""
    try:
        with Image.open(path) as im:
            size = (int(im.size[0]), int(im.size[1]))
            durations: List[Optional[int]] = []
            n = 0
            while True:
                im.load()
                d = im.info.get("duration")
                durations.append(int(d) if isinstance(d, (int, float)) and not isinstance(d, bool) else None)
                n += 1
                try:
                    im.seek(im.tell() + 1)
                except EOFError:
                    break
            return size, n, durations, None
    except Exception as exc:  # never swallow: surfaced to caller as an explicit error
        return None, 0, [], f"{type(exc).__name__}: {exc}"


def _save_webp_atomic(
    im: Image.Image,
    dest: Path,
    assets_dir: Path,
    quality: int = WEBP_STILL_QUALITY,
    method: int = WEBP_METHOD,
) -> int:
    """Atomically encode a PIL Image as WebP inside `assets_dir` and return byte size."""
    if not _is_safe_contained_path(dest, assets_dir) or dest.is_symlink():
        raise ValueError(f"Unsafe WebP destination: {dest}")
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.tmp"
    if tmp.is_symlink():
        raise ValueError(f"Refusing to write to symlink: {tmp}")
    try:
        im.convert("RGB").save(tmp, format="WEBP", quality=quality, method=method)
        if not tmp.is_file() or tmp.stat().st_size <= 0:
            raise RuntimeError(f"WebP encode produced empty file for {dest.name}")
        os.replace(tmp, dest)
        return int(dest.stat().st_size)
    except Exception:
        if tmp.exists() and not tmp.is_symlink():
            tmp.unlink()
        raise


def _encode_image_file_to_webp_atomic(
    src: Path,
    dest: Path,
    assets_dir: Path,
    quality: int = WEBP_STILL_QUALITY,
    method: int = WEBP_METHOD,
) -> int:
    """Open frame 0 of a verified image/GIF and atomically encode it to WebP."""
    with Image.open(src) as im:
        im.seek(0)
        im.load()
        return _save_webp_atomic(im, dest, assets_dir, quality=quality, method=method)


def _transcode_gif_to_mp4_atomic(src_gif: Path, dest_mp4: Path, assets_dir: Path, ffmpeg_exe: str) -> int:
    """Atomically transcode a verified GIF to H.264 faststart MP4 via bundled ffmpeg."""
    if not _is_safe_contained_path(dest_mp4, assets_dir) or dest_mp4.is_symlink():
        raise ValueError(f"Unsafe MP4 destination: {dest_mp4}")
    if not ffmpeg_exe or not Path(ffmpeg_exe).is_file():
        raise FileNotFoundError(f"ffmpeg binary unavailable: {ffmpeg_exe!r}")
    tmp = dest_mp4.parent / f".{dest_mp4.stem}.{os.getpid()}.tmp.mp4"
    if tmp.is_symlink():
        raise ValueError(f"Refusing to write to symlink: {tmp}")
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src_gif),
        "-an",
        "-movflags",
        "+faststart",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "24",
        "-preset",
        "medium",
        "-f",
        "mp4",
        str(tmp),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.returncode != 0:
            err_tail = (res.stderr or res.stdout or "").strip()[-300:]
            raise RuntimeError(f"ffmpeg rc={res.returncode}: {err_tail}")
        if not tmp.is_file() or tmp.stat().st_size < 256:
            raise RuntimeError("ffmpeg produced empty/truncated MP4")
        with open(tmp, "rb") as f:
            hdr = f.read(16)
        if b"ftyp" not in hdr:
            raise RuntimeError("ffmpeg output missing ISO-BMFF ftyp box")
        os.replace(tmp, dest_mp4)
        return int(dest_mp4.stat().st_size)
    except Exception:
        if tmp.exists() and not tmp.is_symlink():
            tmp.unlink()
        raise


def _stage_replays_3d(
    run_dir: Path,
    assets_dir: Path,
    provenance: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify canonical MuJoCo 3D EGL stills/GIFs (SHA-256, decode, 50 ms/frame, wet-mu) then transcode for web.

    Canonical sources in `replays_3d/` are never modified. Only the fixed expected keys are accepted
    (2 stills -> WebP, 4 replays -> H.264 MP4 + WebP poster); provenance must be explicit in the
    manifest; filenames may not collide with reserved/RTX/already-staged asset names.
    """
    replays_dir = run_dir / "replays_3d"
    manifest_path = replays_dir / "replays_manifest.json"
    out: Dict[str, Any] = {
        "present": False,
        "manifest_ok": False,
        "schema_version": None,
        "all_sha256_verified": False,
        "all_wet_contact_verified": False,
        "verified_stills_count": 0,
        "expected_stills_count": len(EXPECTED_STILLS),
        "verified_replays_count": 0,
        "expected_replays_count": len(EXPECTED_REPLAYS),
        "render_backend": None,
        "mujoco_version": None,
        "canonical_terrain_physics": {},
        "scene_stills": {},
        "replays": {},
        "errors": [],
    }
    if not replays_dir.exists() and not replays_dir.is_symlink():
        out["errors"].append("replays_3d/ directory not found")
        return out
    if not _is_safe_contained_path(replays_dir, run_dir):
        out["errors"].append("replays_3d/ rejected (symlink or unsafe containment)")
        return out

    manifest, err = _safe_load_json(manifest_path, replays_dir)
    if manifest is None:
        out["errors"].append(f"replays_manifest.json: {err}")
        return out
    out["present"] = True
    out["schema_version"] = manifest.get("schema_version")

    backend = manifest.get("render_backend")
    mj_ver = manifest.get("mujoco_version")
    still_prov = manifest.get("scene_stills_provenance")
    schema_errs: List[str] = []
    if manifest.get("schema_version") != REPLAYS_SCHEMA_VERSION:
        schema_errs.append(f"schema_version must be '{REPLAYS_SCHEMA_VERSION}' (got {manifest.get('schema_version')!r})")
    if not isinstance(mj_ver, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", mj_ver):
        schema_errs.append(f"mujoco_version missing/invalid ({mj_ver!r})")
    if not isinstance(backend, str) or not backend or (isinstance(mj_ver, str) and backend != f"MuJoCo_{mj_ver}_EGL_3D_Perspective"):
        schema_errs.append(f"render_backend missing/inconsistent ({backend!r})")
    if schema_errs:
        out["errors"].extend(f"replays_manifest.json: {e}" for e in schema_errs)
        return out
    out["manifest_ok"] = True
    out["render_backend"] = backend
    out["mujoco_version"] = mj_ver
    phys = manifest.get("canonical_terrain_physics")
    out["canonical_terrain_physics"] = phys if isinstance(phys, dict) else {}
    wet_mu_ref = _dig(out["canonical_terrain_physics"], "wet_stone_mu")

    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        ffmpeg_exe = ""
        out["errors"].append(f"imageio_ffmpeg unavailable: {exc}")

    seen_sources: set[str] = set()

    def _stage_entry(bucket: str, key: str, entry: Any, prov_txt: Optional[str]) -> None:
        if not isinstance(entry, dict):
            out["errors"].append(f"{bucket}.{key}: entry missing or not an object")
            return
        info: Dict[str, Any] = {k: v for k, v in entry.items() if k != "path"}
        info["sha256_verified"] = False
        info["decode_verified"] = False
        info["staged"] = False
        out[bucket][key] = info
        fname = entry.get("file")
        exp_sha = str(entry.get("sha256") or "").strip().lower()
        want_ext_re = r"[A-Za-z0-9_-]+\.png" if bucket == "scene_stills" else r"[A-Za-z0-9_-]+\.gif"
        if not isinstance(fname, str) or not re.fullmatch(want_ext_re, fname):
            out["errors"].append(f"{bucket}.{key}: invalid filename {fname!r}")
            return
        stem = Path(fname).stem
        out_names = [f"{stem}.webp"] if bucket == "scene_stills" else [f"{stem}.mp4", f"{stem}_poster.webp"]
        if (
            fname in seen_sources
            or _RESERVED_ASSET_RE.match(fname)
            or any(_RESERVED_ASSET_RE.match(n) or n in provenance or (assets_dir / n).exists() for n in out_names)
        ):
            out["errors"].append(f"{bucket}.{key}: filename '{fname}' (or compressed output {out_names}) collides with a reserved/RTX/already-staged asset name")
            return
        seen_sources.add(fname)
        if not isinstance(prov_txt, str) or not prov_txt.strip():
            out["errors"].append(f"{bucket}.{key}: explicit provenance missing in manifest (refusing to assume)")
            return
        src = replays_dir / fname
        if not _is_safe_contained_path(src, replays_dir) or not src.is_file():
            out["errors"].append(f"{bucket}.{key}: missing or unsafe file '{fname}'")
            provenance[fname] = {
                "kind": "missing",
                "source": prov_txt,
                "source_file": fname,
                "source_size_bytes": None,
                "file": None,
                "web_size_bytes": None,
                "detail": "replays_3d 原档缺失或路径不安全（未展示）",
                "sha256_verified": False,
                "size_bytes": None,
                "resolution_wh": None,
            }
            return
        src_size = int(src.stat().st_size)
        info["source_file"] = fname
        info["source_size_bytes"] = src_size

        # Fail-closed canonical verification strictly BEFORE any transcoding
        sha_ok = bool(re.fullmatch(r"[0-9a-f]{64}", exp_sha) and _sha256(src) == exp_sha)
        info["sha256_verified"] = sha_ok
        size_wh, n_frames, durations, dec_err = _decode_image_meta(src)
        want_wh = STILL_WH if bucket == "scene_stills" else REPLAY_WH
        dec_ok = dec_err is None and size_wh == want_wh and n_frames >= 1
        if bucket == "replays":
            all_50ms = bool(durations and len(durations) == n_frames and all(d == REPLAY_FRAME_MS for d in durations))
            dec_ok = dec_ok and n_frames >= 20 and all_50ms
            info["decoded_n_frames"] = n_frames
            info["decoded_frame_ms"] = durations[0] if durations else None
            info["all_frames_50ms"] = all_50ms
        info["decode_verified"] = dec_ok
        reason: List[str] = []
        if not sha_ok:
            reason.append("SHA-256 与 replays_manifest.json 不一致")
        if not dec_ok:
            dur_summary = sorted({d for d in durations}) if durations else []
            reason.append(f"解码校验失败（{dec_err or f'尺寸 {size_wh} / 帧数 {n_frames} / 帧间隔 {dur_summary} ms 不符合 {want_wh} @ {REPLAY_FRAME_MS} ms'}）")
        if reason:
            out["errors"].append(f"{bucket}.{key}: " + "；".join(reason))
            provenance[fname] = {
                "kind": "unverified",
                "source": prov_txt,
                "source_file": fname,
                "source_size_bytes": src_size,
                "file": None,
                "web_size_bytes": None,
                "detail": "；".join(reason) + "（未转码、未展示）",
                "sha256_verified": sha_ok,
                "size_bytes": src_size,
                "resolution_wh": list(size_wh) if size_wh else None,
            }
            return

        label = str(entry.get("label") or f"{bucket}:{key}")
        if bucket == "scene_stills":
            webp_name = out_names[0]
            try:
                web_size = _encode_image_file_to_webp_atomic(
                    src, assets_dir / webp_name, assets_dir, quality=WEBP_STILL_QUALITY, method=WEBP_METHOD
                )
            except Exception as exc:
                out["errors"].append(f"{bucket}.{key}: WebP encode failed ({exc})")
                provenance[fname] = {
                    "kind": "unverified",
                    "source": prov_txt,
                    "source_file": fname,
                    "source_size_bytes": src_size,
                    "file": None,
                    "web_size_bytes": None,
                    "detail": f"WebP 编码失败（{exc}）",
                    "sha256_verified": True,
                    "size_bytes": src_size,
                    "resolution_wh": list(size_wh),
                }
                return
            info["file"] = webp_name
            info["web_size_bytes"] = web_size
            info["web_format"] = "webp"
            info["staged"] = True
            provenance[webp_name] = {
                "kind": "mujoco_egl_still",
                "source": prov_txt,
                "source_file": fname,
                "source_size_bytes": src_size,
                "file": webp_name,
                "web_size_bytes": web_size,
                "detail": f"{label} · WebP 压缩 (q={WEBP_STILL_QUALITY})，源自已校验 {fname}",
                "sha256_verified": True,
                "size_bytes": web_size,
                "resolution_wh": list(size_wh),
            }
        else:
            mp4_name, poster_name = out_names
            mp4_path = assets_dir / mp4_name
            poster_path = assets_dir / poster_name
            try:
                mp4_size = _transcode_gif_to_mp4_atomic(src, mp4_path, assets_dir, ffmpeg_exe)
                poster_size = _encode_image_file_to_webp_atomic(
                    src, poster_path, assets_dir, quality=WEBP_POSTER_QUALITY, method=WEBP_METHOD
                )
            except Exception as exc:
                for p in (mp4_path, poster_path):
                    if p.exists() and not p.is_symlink():
                        p.unlink()
                out["errors"].append(f"{bucket}.{key}: transcode failed ({exc})")
                provenance[fname] = {
                    "kind": "unverified",
                    "source": prov_txt,
                    "source_file": fname,
                    "source_size_bytes": src_size,
                    "file": None,
                    "web_size_bytes": None,
                    "detail": f"MP4/WebP 转码失败（{exc}）",
                    "sha256_verified": True,
                    "size_bytes": src_size,
                    "resolution_wh": list(size_wh),
                }
                return
            info["file"] = mp4_name
            info["web_size_bytes"] = mp4_size
            info["poster_file"] = poster_name
            info["poster_size_bytes"] = poster_size
            info["web_format"] = "mp4_h264"
            info["staged"] = True
            provenance[mp4_name] = {
                "kind": "mujoco_egl_video",
                "source": prov_txt,
                "source_file": fname,
                "source_size_bytes": src_size,
                "file": mp4_name,
                "web_size_bytes": mp4_size,
                "detail": f"{label} · {n_frames} 帧 @ {REPLAY_FRAME_MS} ms · H.264 MP4 (crf=24, faststart)，源自已校验 {fname}",
                "sha256_verified": True,
                "size_bytes": mp4_size,
                "resolution_wh": list(size_wh),
            }
            provenance[poster_name] = {
                "kind": "mujoco_egl_poster",
                "source": prov_txt,
                "source_file": fname,
                "source_size_bytes": src_size,
                "file": poster_name,
                "web_size_bytes": poster_size,
                "detail": f"{label} · 首帧 WebP 封面 (q={WEBP_POSTER_QUALITY})，源自已校验 {fname}",
                "sha256_verified": True,
                "size_bytes": poster_size,
                "resolution_wh": list(size_wh),
            }

    stills = manifest.get("scene_stills") if isinstance(manifest.get("scene_stills"), dict) else {}
    replays = manifest.get("replays") if isinstance(manifest.get("replays"), dict) else {}
    for extra in sorted(set(stills) - set(EXPECTED_STILLS)):
        out["errors"].append(f"scene_stills.{extra}: unexpected key ignored")
    for extra in sorted(set(replays) - set(EXPECTED_REPLAYS)):
        out["errors"].append(f"replays.{extra}: unexpected key ignored")
    for k in EXPECTED_STILLS:
        entry = stills.get(k)
        prov = (entry.get("provenance") if isinstance(entry, dict) else None) or still_prov
        _stage_entry("scene_stills", k, entry, prov)
    for k in EXPECTED_REPLAYS:
        _stage_entry("replays", k, replays.get(k), backend)

    # Runtime-verified authentic wet contact (canonical wet_stone_mu == 0.20 + observed MuJoCo contact friction)
    wet_ref_ok = (
        isinstance(wet_mu_ref, (int, float))
        and not isinstance(wet_mu_ref, bool)
        and math.isfinite(float(wet_mu_ref))
        and abs(float(wet_mu_ref) - CANONICAL_WET_STONE_MU) < 1e-3
    )
    wet_all_ok = wet_ref_ok
    for k in EXPECTED_REPLAYS:
        info = out["replays"].get(k) or {}
        obs = info.get("observed_wet_contact_mu")
        steps = info.get("wet_contact_steps")
        ok = bool(
            wet_ref_ok
            and isinstance(obs, (int, float)) and not isinstance(obs, bool) and math.isfinite(float(obs))
            and abs(float(obs) - float(wet_mu_ref)) < 1e-3
            and isinstance(steps, int) and not isinstance(steps, bool) and steps >= 20
        )
        info["wet_contact_verified"] = ok
        wet_all_ok = wet_all_ok and ok
    out["all_wet_contact_verified"] = bool(wet_all_ok)

    out["verified_stills_count"] = sum(1 for k in EXPECTED_STILLS if (out["scene_stills"].get(k) or {}).get("staged"))
    out["verified_replays_count"] = sum(1 for k in EXPECTED_REPLAYS if (out["replays"].get(k) or {}).get("staged"))
    out["all_sha256_verified"] = bool(
        out["manifest_ok"]
        and out["verified_stills_count"] == len(EXPECTED_STILLS)
        and out["verified_replays_count"] == len(EXPECTED_REPLAYS)
        and not out["errors"]
    )
    return out


def _stage_pbr_swatches(
    metrics: dict,
    assets_dir: Path,
    provenance: Dict[str, Dict[str, Any]],
) -> Dict[str, str]:
    """Stage compact 256x256 WebP swatches from SHA-256-verified Poly Haven CC0 2K diffuse textures."""
    swatches: Dict[str, str] = {}
    per_mat = _dig(metrics, "gates", "gate_3", "aerial_multimaterial_distinguishability", "pbr_2k_asset_baseline", "per_material")
    if not isinstance(per_mat, dict) or not per_mat:
        return swatches
    manifest_path = ASSETS_ROOT / "realistic_assets_manifest.json"
    manifest, err = _safe_load_json(manifest_path, ASSETS_ROOT)
    if manifest is None or not isinstance(manifest.get("assets"), list):
        return swatches
    sha_by_rel = {
        str(item.get("rel_path")): str(item.get("sha256") or "").lower()
        for item in manifest["assets"]
        if isinstance(item, dict) and item.get("rel_path")
    }
    for mat_key, meta in per_mat.items():
        if not isinstance(meta, dict):
            continue
        rel = meta.get("rel_path")
        if not isinstance(rel, str):
            continue
        exp_sha = sha_by_rel.get(rel, "")
        src = ASSETS_ROOT / rel
        if not _is_safe_contained_path(src, ASSETS_ROOT) or not src.is_file():
            continue
        if not re.fullmatch(r"[0-9a-f]{64}", exp_sha) or _sha256(src) != exp_sha:
            continue
        out_name = f"pbr_{re.sub(r'[^A-Za-z0-9_-]', '_', str(mat_key))}.webp"
        if out_name in provenance or (assets_dir / out_name).exists():
            continue
        src_size = int(src.stat().st_size)
        try:
            with Image.open(src) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                # Center crop a representative 1024x1024 tile then downsample cleanly to 256x256 WebP
                crop_s = min(w, h, 1024)
                x0, y0 = (w - crop_s) // 2, (h - crop_s) // 2
                thumb = rgb.crop((x0, y0, x0 + crop_s, y0 + crop_s)).resize((256, 256), Image.Resampling.LANCZOS)
                web_size = _save_webp_atomic(
                    thumb, assets_dir / out_name, assets_dir, quality=WEBP_STILL_QUALITY, method=WEBP_METHOD
                )
            swatches[str(mat_key)] = out_name
            provenance[out_name] = {
                "kind": "pbr_swatch",
                "source": f"Poly_Haven_CC0_2K_PBR ({rel})",
                "source_file": rel,
                "source_size_bytes": src_size,
                "file": out_name,
                "web_size_bytes": web_size,
                "detail": f"256×256 WebP 缩略图 (q={WEBP_STILL_QUALITY})，源图 {w}×{h} SHA-256 已核验",
                "sha256_verified": True,
                "size_bytes": web_size,
                "resolution_wh": [256, 256],
            }
        except Exception:
            continue
    return swatches


def _stage_optional_isaac_rtx(
    run_dir: Path,
    assets_dir: Path,
    provenance: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify canonical Isaac Sim 4.5.0 Full-RTX renders & LWIR maps, then stage compressed WebP copies.

    Never modifies `isaac_rtx/` and never fabricates placeholder images when `isaac_rtx/` is absent
    (`PENDING_GPU_HEADROOM`).
    """
    isaac_dir = run_dir / "isaac_rtx"
    summary_path = isaac_dir / "isaac_verify_summary.json"
    out: Dict[str, Any] = {
        "present": False,
        "schema_ok": False,
        "all_assets_verified": False,
        "summary": {},
        "physx_panel_scalars": {},
        "staged_rgb": {},
        "staged_thermal": {},
        "wind_frames": [],
        "thermal_range_c": None,
        "thermal_scale_basis": [],
        "errors": [],
    }
    if not isaac_dir.exists() and not isaac_dir.is_symlink():
        return out
    if not _is_safe_contained_path(isaac_dir, run_dir):
        out["errors"].append("isaac_rtx/ rejected (symlink or unsafe containment)")
        return out
    summary, err = _safe_load_json(summary_path, isaac_dir)
    if summary is None:
        out["errors"].append(f"isaac_verify_summary.json: {err}")
        return out

    out["present"] = True
    out["schema_ok"] = (
        summary.get("schema_version") == ISAAC_SCHEMA_VERSION
        and summary.get("isaac_sim_version") == "4.5.0"
    )
    out["summary"] = {
        k: summary.get(k)
        for k in (
            "schema_version",
            "isaac_sim_version",
            "rtx_config",
            "robots_loaded",
            "tiangong_usd_embodiment",
            "startup_s",
            "total_verify_s",
            "thermal_source",
            "scene_scope_disclosure",
            "aerial_multimaterial_rtx",
        )
        if k in summary
    }
    if isinstance(summary.get("physx_panel_curves"), dict):
        out["physx_panel_scalars"] = {
            k: v for k, v in summary["physx_panel_curves"].items() if not isinstance(v, (list, dict))
        }

    if not out["schema_ok"]:
        out["errors"].append("isaac_verify_summary.json schema_version or isaac_sim_version mismatch")
        return out

    sources = {str(k): str(v) for k, v in (summary.get("asset_sources") or {}).items() if isinstance(v, str)}
    digests = {str(k): str(v).strip().lower() for k, v in (summary.get("asset_sha256") or {}).items() if isinstance(v, str)}

    def _verify_file(fname: str) -> Tuple[Optional[Path], Optional[str], Optional[bool]]:
        fpath = isaac_dir / fname
        src_tag = sources.get(fname)
        if not src_tag or not src_tag.startswith(RTX_PREFIX):
            return None, None, None
        if not _is_safe_contained_path(fpath, isaac_dir) or not fpath.is_file():
            return None, src_tag, False
        exp_sha = digests.get(fname, "")
        if not re.fullmatch(r"[0-9a-f]{64}", exp_sha):
            return fpath, src_tag, False
        return fpath, src_tag, (_sha256(fpath) == exp_sha)

    rgb_names = (
        "overview_3q_robots.png",
        "closeup_robots.png",
        "aerial_rgb_clear.png",
        "ego_rgb_clear.png",
        "aerial_rgb_rain_wet.png",
        "ego_rgb_rain_wet.png",
        "aerial_rgb_fog.png",
        "ego_rgb_fog.png",
    )

    def _rtx_png_ok(fpath: Path, fname: str) -> Tuple[bool, Optional[List[int]], str]:
        size_wh, n_frames, _durs, dec_err = _decode_image_meta(fpath)
        want = RTX_PNG_EXPECTED_WH.get(fname)
        if dec_err is not None:
            return False, None, f"PNG 解码失败（{dec_err}）"
        if want is not None and size_wh != want:
            return False, list(size_wh) if size_wh else None, f"尺寸 {size_wh} 不符合期望 {want}"
        return True, list(size_wh) if size_wh else None, ""

    for fname in rgb_names:
        fpath, src_tag, sha_ok = _verify_file(fname)
        png_ok, res_wh, png_err = (_rtx_png_ok(fpath, fname) if (fpath is not None and sha_ok is True) else (False, None, ""))
        if fpath is not None and src_tag is not None and sha_ok is True and not png_ok:
            src_size = int(fpath.stat().st_size)
            out["errors"].append(f"isaac_rtx/{fname}: {png_err}")
            provenance[fname] = {
                "kind": "unverified",
                "source": src_tag,
                "source_file": fname,
                "source_size_bytes": src_size,
                "file": None,
                "web_size_bytes": None,
                "detail": f"{png_err}（未展示）",
                "sha256_verified": True,
                "size_bytes": src_size,
                "resolution_wh": res_wh,
            }
            continue
        if fpath is not None and src_tag is not None and sha_ok is True:
            src_size = int(fpath.stat().st_size)
            webp_name = f"{Path(fname).stem}.webp"
            if webp_name in provenance or (assets_dir / webp_name).exists():
                out["errors"].append(f"isaac_rtx/{fname}: output '{webp_name}' collides with already-staged asset")
                continue
            try:
                web_size = _encode_image_file_to_webp_atomic(
                    fpath, assets_dir / webp_name, assets_dir, quality=WEBP_STILL_QUALITY, method=WEBP_METHOD
                )
            except Exception as exc:
                out["errors"].append(f"isaac_rtx/{fname}: WebP encode failed ({exc})")
                provenance[fname] = {
                    "kind": "unverified",
                    "source": src_tag,
                    "source_file": fname,
                    "source_size_bytes": src_size,
                    "file": None,
                    "web_size_bytes": None,
                    "detail": f"WebP 编码失败（{exc}）",
                    "sha256_verified": True,
                    "size_bytes": src_size,
                    "resolution_wh": res_wh,
                }
                continue
            out["staged_rgb"][fname] = webp_name
            provenance[webp_name] = {
                "kind": "isaac_rtx",
                "source": src_tag,
                "source_file": fname,
                "source_size_bytes": src_size,
                "file": webp_name,
                "web_size_bytes": web_size,
                "detail": f"Isaac Sim 4.5.0 RTX 实测输出 · WebP 压缩 (q={WEBP_STILL_QUALITY})，源自已校验 {fname}",
                "sha256_verified": True,
                "size_bytes": web_size,
                "resolution_wh": res_wh,
            }
        elif src_tag is not None:
            src_size = int(fpath.stat().st_size) if fpath and fpath.is_file() else None
            out["errors"].append(f"isaac_rtx/{fname}: missing or SHA-256 mismatch")
            provenance[fname] = {
                "kind": "unverified",
                "source": src_tag,
                "source_file": fname,
                "source_size_bytes": src_size,
                "file": None,
                "web_size_bytes": None,
                "detail": "文件缺失或 SHA-256 与清单不一致（未展示）",
                "sha256_verified": False,
                "size_bytes": src_size,
                "resolution_wh": None,
            }

    # Wind micro-burst frames
    trace = summary.get("wind_microburst_trace") if isinstance(summary.get("wind_microburst_trace"), list) else []
    for idx in range(3):
        fname = f"wind_microburst_t{idx}.png"
        fpath, src_tag, sha_ok = _verify_file(fname)
        t_s = trace[idx].get("t_s") if idx < len(trace) and isinstance(trace[idx], dict) else None
        png_ok, res_wh, png_err = (_rtx_png_ok(fpath, fname) if (fpath is not None and sha_ok is True) else (False, None, ""))
        if fpath is not None and src_tag is not None and sha_ok is True and not png_ok:
            src_size = int(fpath.stat().st_size)
            out["errors"].append(f"isaac_rtx/{fname}: {png_err}")
            provenance[fname] = {
                "kind": "unverified",
                "source": src_tag,
                "source_file": fname,
                "source_size_bytes": src_size,
                "file": None,
                "web_size_bytes": None,
                "detail": f"{png_err}（未展示）",
                "sha256_verified": True,
                "size_bytes": src_size,
                "resolution_wh": res_wh,
            }
            continue
        if fpath is not None and src_tag is not None and sha_ok is True:
            src_size = int(fpath.stat().st_size)
            webp_name = f"{Path(fname).stem}.webp"
            if webp_name in provenance or (assets_dir / webp_name).exists():
                out["errors"].append(f"isaac_rtx/{fname}: output '{webp_name}' collides with already-staged asset")
                continue
            try:
                web_size = _encode_image_file_to_webp_atomic(
                    fpath, assets_dir / webp_name, assets_dir, quality=WEBP_STILL_QUALITY, method=WEBP_METHOD
                )
            except Exception as exc:
                out["errors"].append(f"isaac_rtx/{fname}: WebP encode failed ({exc})")
                provenance[fname] = {
                    "kind": "unverified",
                    "source": src_tag,
                    "source_file": fname,
                    "source_size_bytes": src_size,
                    "file": None,
                    "web_size_bytes": None,
                    "detail": f"WebP 编码失败（{exc}）",
                    "sha256_verified": True,
                    "size_bytes": src_size,
                    "resolution_wh": res_wh,
                }
                continue
            out["wind_frames"].append({
                "file": webp_name,
                "source_file": fname,
                "source_size_bytes": src_size,
                "web_size_bytes": web_size,
                "t_s": t_s,
            })
            provenance[webp_name] = {
                "kind": "isaac_rtx",
                "source": src_tag,
                "source_file": fname,
                "source_size_bytes": src_size,
                "file": webp_name,
                "web_size_bytes": web_size,
                "detail": f"风场微爆发帧 t={t_s}s · WebP 压缩 (q={WEBP_STILL_QUALITY})，源自已校验 {fname}",
                "sha256_verified": True,
                "size_bytes": web_size,
                "resolution_wh": res_wh,
            }
        elif src_tag is not None:
            src_size = int(fpath.stat().st_size) if fpath and fpath.is_file() else None
            out["errors"].append(f"isaac_rtx/{fname}: missing or SHA-256 mismatch")
            provenance[fname] = {
                "kind": "unverified",
                "source": src_tag,
                "source_file": fname,
                "source_size_bytes": src_size,
                "file": None,
                "web_size_bytes": None,
                "detail": "文件缺失或 SHA-256 与清单不一致（未展示）",
                "sha256_verified": False,
                "size_bytes": src_size,
                "resolution_wh": None,
            }

    # LWIR thermal .npy -> shared color scale ONLY across SHA-256-verified arrays -> WebP
    valid_thermals: Dict[str, Tuple[np.ndarray, str, str, int]] = {}
    for wx in WEATHERS:
        npy_name = f"aerial_thermal_{wx}.npy"
        fpath, src_tag, sha_ok = _verify_file(npy_name)
        if fpath is not None and src_tag is not None and sha_ok is True:
            try:
                arr = np.load(fpath, allow_pickle=False)
                if (
                    isinstance(arr, np.ndarray)
                    and np.issubdtype(arr.dtype, np.floating)
                    and tuple(arr.shape) == THERMAL_SHAPE
                    and bool(np.all(np.isfinite(arr)))
                ):
                    valid_thermals[wx] = (arr.astype(np.float32), src_tag, npy_name, int(fpath.stat().st_size))
                else:
                    out["errors"].append(f"isaac_rtx/{npy_name}: must be finite float array of shape {THERMAL_SHAPE} (got {getattr(arr, 'shape', None)})")
            except Exception as exc:
                out["errors"].append(f"isaac_rtx/{npy_name}: load failed ({exc})")
        elif src_tag is not None:
            out["errors"].append(f"isaac_rtx/{npy_name}: missing or SHA-256 mismatch")

    if valid_thermals:
        allv = np.concatenate([arr.ravel() for arr, _, _, _ in valid_thermals.values()])
        t_lo, t_hi = float(np.percentile(allv, 0.5)), float(np.percentile(allv, 99.5))
        out["thermal_range_c"] = [round(t_lo, 2), round(t_hi, 2)]
        out["thermal_scale_basis"] = sorted(valid_thermals.keys())
        for wx, (arr, src_tag, npy_name, npy_size) in valid_thermals.items():
            webp_name = f"aerial_thermal_{wx}.webp"
            if webp_name in provenance or (assets_dir / webp_name).exists():
                out["errors"].append(f"isaac_rtx/{npy_name}: output '{webp_name}' collides with already-staged asset")
                continue
            try:
                rgb = _thermal_to_rgb(arr, t_lo, t_hi)
                web_size = _save_webp_atomic(
                    Image.fromarray(rgb), assets_dir / webp_name, assets_dir, quality=WEBP_STILL_QUALITY, method=WEBP_METHOD
                )
            except Exception as exc:
                out["errors"].append(f"isaac_rtx/{npy_name}: WebP encode failed ({exc})")
                continue
            out["staged_thermal"][wx] = webp_name
            provenance[webp_name] = {
                "kind": "isaac_thermal",
                "source": src_tag,
                "source_file": npy_name,
                "source_size_bytes": npy_size,
                "file": webp_name,
                "web_size_bytes": web_size,
                "detail": f"由已校验的 {npy_name} 温度场统一色标着色 ({t_lo:.1f}–{t_hi:.1f} °C) · WebP (q={WEBP_STILL_QUALITY})",
                "sha256_verified": True,
                "size_bytes": web_size,
                "resolution_wh": [int(arr.shape[1]), int(arr.shape[0])],
            }

    out["all_assets_verified"] = bool(
        out["schema_ok"]
        and not out["errors"]
        and len(out["staged_rgb"]) == len(rgb_names)
        and len(out["wind_frames"]) == 3
        and len(out["staged_thermal"]) == len(WEATHERS)
    )
    return out


def prepare_dashboard_assets(run_dir: Path, report_dir: Path, metrics: dict) -> Dict[str, Any]:
    assets_dir = report_dir / "assets"
    if assets_dir.is_symlink():
        raise ValueError(f"Refusing to operate on symlinked assets dir: {assets_dir}")
    if assets_dir.exists():
        shutil.rmtree(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    plotly_js_src = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"
    if not plotly_js_src.is_file():
        raise FileNotFoundError(f"Offline Plotly bundle missing at '{plotly_js_src}'. Install plotly in viz_web first.")
    tmp_plotly = assets_dir / f".plotly.min.js.{os.getpid()}.tmp"
    if tmp_plotly.is_symlink():
        raise ValueError(f"Refusing to write to symlink: {tmp_plotly}")
    shutil.copy2(plotly_js_src, tmp_plotly)
    os.replace(tmp_plotly, assets_dir / "plotly.min.js")
    plotly_size = int((assets_dir / "plotly.min.js").stat().st_size)

    provenance: Dict[str, Dict[str, Any]] = {
        "plotly.min.js": {
            "kind": "library",
            "source": f"Local_Plotly_{plotly.__version__}_Offline_Bundle",
            "source_file": None,
            "source_size_bytes": None,
            "file": "plotly.min.js",
            "web_size_bytes": plotly_size,
            "detail": "完全离线交互绘图库",
            "sha256_verified": True,
            "size_bytes": plotly_size,
            "resolution_wh": None,
        }
    }
    replays_3d = _stage_replays_3d(run_dir, assets_dir, provenance)
    pbr_swatches = _stage_pbr_swatches(metrics, assets_dir, provenance)
    isaac_rtx = _stage_optional_isaac_rtx(run_dir, assets_dir, provenance)
    available = sorted(p.name for p in assets_dir.iterdir() if p.is_file())

    # Honest disk-size comparison across unique verified canonical media sources vs compressed web media
    canonical_by_src: Dict[str, int] = {}
    web_media_total = 0
    for fname, meta in provenance.items():
        if meta.get("kind") in ("library", "missing", "unverified"):
            continue
        ws = meta.get("web_size_bytes")
        if isinstance(ws, int) and ws > 0:
            web_media_total += ws
        sf = meta.get("source_file")
        ss = meta.get("source_size_bytes")
        if isinstance(sf, str) and sf and isinstance(ss, int) and ss > 0:
            canonical_by_src.setdefault(sf, ss)
    assets_dir_total = sum(int((assets_dir / n).stat().st_size) for n in available)

    return {
        "available": available,
        "provenance": provenance,
        "replays_3d": replays_3d,
        "pbr_swatches": pbr_swatches,
        "isaac_rtx": isaac_rtx,
        "compression_summary": {
            "canonical_media_bytes": sum(canonical_by_src.values()),
            "web_media_bytes": web_media_total,
            "assets_dir_total_bytes": assets_dir_total,
            "staged_file_count": len(available),
        },
    }


# ----------------------------------------------------------------------------------------------
# Payload serialization helpers
# ----------------------------------------------------------------------------------------------
def _sanitize(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_sanitize(x) for x in list(obj)]
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return str(obj)


def _prune(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _prune(v) for k, v in obj.items() if k not in _PRUNE_KEYS}
    if isinstance(obj, list):
        return [_prune(v) for v in obj]
    return obj


def _r(v: Any, nd: int) -> Optional[float]:
    try:
        f = float(v)
    except Exception:
        return None
    return round(f, nd) if math.isfinite(f) else None


def _scout_payload(scout_df: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {"series": {}, "duration_s": None}
    if not isinstance(scout_df, pd.DataFrame) or not {"condition", "t"}.issubset(scout_df.columns):
        return out
    trq_col = next((c for c in ("mean_abs_ground_torque_nm", "mean_torque_nm") if c in scout_df.columns), None)
    durations = []
    for cond, grp in scout_df.groupby("condition"):
        grp = grp.sort_values("t")
        t = grp["t"].to_numpy(dtype=float)
        if len(t) >= 2:
            dt = float(np.median(np.diff(t)))
            durations.append(float(t[-1] - t[0] + dt))
        sub = grp.iloc[::2]
        ser: Dict[str, Any] = {
            "regime": str(sub["regime"].iloc[0]) if "regime" in sub.columns and len(sub) else "unknown",
            "t": [_r(x, 3) for x in sub["t"]],
        }
        for key, col in (("torque", trq_col), ("slip", "slip_ratio"), ("v_cmd", "v_cmd"), ("v_body", "v_body")):
            if col and col in sub.columns:
                ser[key] = [_r(x, 4) for x in sub[col]]
        out["series"][str(cond)] = ser
    if durations:
        out["duration_s"] = round(float(np.median(durations)), 2)
    out["torque_column"] = trq_col
    return out


def _pointcloud_payload(npz_path: Path, run_dir: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not _is_safe_contained_path(npz_path, run_dir) or not npz_path.is_file():
        return out
    try:
        pc = np.load(npz_path, allow_pickle=False)
    except Exception:
        return out
    files = set(pc.files)

    def _xyz(key: str, step: int = 1) -> Optional[Dict[str, Any]]:
        if key not in files:
            return None
        a = np.asarray(pc[key])
        if a.ndim != 2 or a.shape[1] < 2:
            return None
        sub = a[::step]
        return {"x": [_r(v, 2) for v in sub[:, 0]], "y": [_r(v, 2) for v in sub[:, 1]], "n": int(a.shape[0])}

    for name, key, step in (
        ("lidar_clear", "lidar_clear_xyz", 2),
        ("lidar_fog", "lidar_fog_xyz", 1),
        ("radar_clear", "radar_clear_xyz", 1),
        ("radar_fog", "radar_fog_xyz", 1),
    ):
        val = _xyz(key, step)
        if val is not None:
            vr_key = f"{name}_vr"
            if name.startswith("radar") and vr_key in files:
                val["vr"] = [_r(v, 2) for v in np.asarray(pc[vr_key]).ravel()[::step]]
            out[name] = val
    return out


def build_payload(run_dir: Path, report_dir: Path) -> Dict[str, Any]:
    missing: List[str] = []
    metrics: dict = {}
    mpath = run_dir / "metrics.json"
    loaded_m, m_err = _safe_load_json(mpath, run_dir)
    dest_m = report_dir / "metrics.json"
    if dest_m.is_symlink():
        raise ValueError(f"Refusing to operate on symlinked destination: {dest_m}")
    if loaded_m is not None:
        metrics = loaded_m
        tmp_m = report_dir / f".metrics.json.{os.getpid()}.tmp"
        if tmp_m.is_symlink():
            raise ValueError(f"Refusing to write to symlink: {tmp_m}")
        shutil.copy2(mpath, tmp_m)
        os.replace(tmp_m, dest_m)
    else:
        missing.append(f"metrics.json ({m_err})")
        if dest_m.exists():
            dest_m.unlink()

    def _read_parquet(name: str) -> pd.DataFrame:
        p = run_dir / name
        if not _is_safe_contained_path(p, run_dir) or not p.is_file():
            missing.append(name)
            return pd.DataFrame()
        try:
            return pd.read_parquet(p)
        except Exception:
            missing.append(f"{name} (unreadable)")
            return pd.DataFrame()

    scout_df = _read_parquet("scout_telemetry.parquet")
    ep_df = _read_parquet("episodes_100.parquet")
    npz = run_dir / "media" / "multimodal_pointclouds.npz"
    if not _is_safe_contained_path(npz, run_dir) or not npz.is_file():
        missing.append("media/multimodal_pointclouds.npz")

    assets = prepare_dashboard_assets(run_dir, report_dir, metrics)
    payload = {
        "run_id": metrics.get("run_id") or run_dir.name,
        "report_generated_at": _dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "run_dir": str(run_dir),
        "metrics_present": bool(metrics),
        "missing_inputs": missing,
        "metrics": _prune(metrics),
        "assets": assets,
        "scout": _scout_payload(scout_df),
        "pointclouds": _pointcloud_payload(npz, run_dir),
        "episodes": ep_df.to_dict(orient="records") if len(ep_df) else [],
    }
    return _sanitize(payload)


def _escape_js_json(obj: Any) -> str:
    return (
        json.dumps(obj, ensure_ascii=False, allow_nan=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _write_root_redirect(run_id: str) -> Path:
    """Write `/mnt/nas/zhiweiw/reports/index.html` cleanly redirecting to `./<run_id>/index.html`."""
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError(f"Invalid redirect run_id '{run_id}': must match ^[A-Za-z0-9_-]+$.")
    _enforce_nas_dir(REPORTS_ROOT, must_exist=True)
    target = f"./{run_id}/index.html"
    esc_run_id = _html.escape(run_id, quote=True)
    esc_target = _html.escape(target, quote=True)
    js_target = _escape_js_json(target)
    index_path = REPORTS_ROOT / "index.html"
    if index_path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {index_path}")
    redirect_html = (
        "<!DOCTYPE html>\n"
        '<html lang="zh-CN">\n'
        "<head>\n"
        '  <meta charset="UTF-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
        f'  <meta http-equiv="refresh" content="0; url={esc_target}" />\n'
        f"  <title>SC2I 具身物理仿真平台 · 运行报告 ({esc_run_id})</title>\n"
        "  <style>body{font:15px/1.6 system-ui,-apple-system,sans-serif;background:#f6f7fb;color:#0f172a;margin:0;padding:48px 24px}"
        ".box{max-width:560px;margin:48px auto;background:#fff;border:1px solid #e2e8f0;border-radius:14px;padding:24px 28px}"
        "a{color:#4f46e5;font-weight:600;text-decoration:none}a:hover{text-decoration:underline}</style>\n"
        f"  <script>window.location.replace({js_target});</script>\n"
        "</head>\n"
        "<body>\n"
        '  <div class="box">\n'
        f'    <h1 style="margin:0 0 8px;font-size:19px">SC2I 具身物理仿真平台 · 运行报告（{esc_run_id}）</h1>\n'
        f'    <p style="margin:0;color:#475569">正在跳转到最新报告页面：<a href="{esc_target}">{esc_target}</a></p>\n'
        "  </div>\n"
        "</body>\n"
        "</html>\n"
    )
    tmp = REPORTS_ROOT / f".index.html.{os.getpid()}.tmp"
    if tmp.is_symlink():
        raise ValueError(f"Refusing to write to symlink: {tmp}")
    tmp.write_text(redirect_html, encoding="utf-8")
    os.replace(tmp, index_path)
    return index_path


def build_html_dashboard(run_dir: Path, report_dir: Path, update_root_redirect: bool = False) -> Path:
    payload = build_payload(run_dir, report_dir)
    data_js = _escape_js_json(payload)
    html = HTML_TEMPLATE.replace("/*__CSS__*/", CSS).replace("/*__APP_JS__*/", APP_JS).replace("/*__DATA__*/null", data_js)
    out_html = report_dir / "index.html"
    if out_html.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {out_html}")
    tmp = report_dir / f".index.html.{os.getpid()}.tmp"
    if tmp.is_symlink():
        raise ValueError(f"Refusing to write to symlink: {tmp}")
    tmp.write_text(html, encoding="utf-8")
    os.replace(tmp, out_html)
    if update_root_redirect:
        _write_root_redirect(report_dir.name)
    print(f"[OK] Grounded Phase 2 HTML run report generated -> {out_html}")
    return out_html


# ----------------------------------------------------------------------------------------------
# Front-end template (100% offline, dynamically populated from embedded DATA)
# ----------------------------------------------------------------------------------------------
CSS = r"""
:root{
  --bg:#f6f7fb; --card:#ffffff; --ink:#0f172a; --ink2:#334155; --muted:#64748b; --line:#e2e8f0; --soft:#f1f5f9;
  --accent:#3730a3; --accent-soft:#eef2ff; --accent2:#0f766e;
  --ok:#059669; --ok-soft:#ecfdf5; --warn:#b45309; --warn-soft:#fffbeb; --err:#dc2626; --err-soft:#fef2f2; --na:#64748b; --na-soft:#f1f5f9;
  --go2:#0284c7; --agv:#d97706; --tk:#7c3aed; --uav:#059669;
  --a-nom:#2563eb; --a-slow:#f59e0b; --a-byp:#10b981;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif}
a{color:var(--accent);text-decoration:none} a:hover{text-decoration:underline}
code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12.5px}
.topbar{position:sticky;top:0;z-index:20;background:rgba(255,255,255,.94);backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
.topbar .in{max-width:1460px;margin:0 auto;padding:10px 24px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
.topbar .brand{font-weight:700;font-size:15px;color:var(--ink)}
.topbar .meta{color:var(--muted);font-size:12.5px}
.topbar .sp{flex:1}
.layout{max-width:1460px;margin:0 auto;display:grid;grid-template-columns:232px minmax(0,1fr);gap:28px;padding:0 24px}
nav.toc{position:sticky;top:62px;align-self:start;max-height:calc(100vh - 76px);overflow:auto;padding:20px 0}
nav.toc a{display:block;padding:5px 10px;border-left:2px solid transparent;color:var(--muted);font-size:13.5px}
nav.toc a.sub{padding-left:22px;font-size:12.5px}
nav.toc a.active{color:var(--accent);border-left-color:var(--accent);background:var(--accent-soft);text-decoration:none}
nav.toc .grp{margin:14px 0 4px 10px;font-size:11px;letter-spacing:.08em;color:#94a3b8;text-transform:uppercase}
main{padding:22px 0 80px;min-width:0}
section.sec{margin:0 0 44px;scroll-margin-top:68px}
.sec-h{display:flex;align-items:baseline;gap:12px;margin:0 0 6px}
.sec-h .no{font-size:13px;font-weight:700;color:var(--accent);background:var(--accent-soft);border-radius:6px;padding:1px 8px}
h2{font-size:22px;margin:0;line-height:1.3}
h3{font-size:16.5px;margin:0 0 8px;line-height:1.35}
.lead{color:var(--ink2);margin:4px 0 16px;max-width:980px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px 20px;box-shadow:0 1px 2px rgba(15,23,42,.04)}
.grid{display:grid;gap:16px}
.g2{grid-template-columns:repeat(auto-fit,minmax(420px,1fr))}
.g3{grid-template-columns:repeat(auto-fit,minmax(310px,1fr))}
.g4{grid-template-columns:repeat(auto-fit,minmax(240px,1fr))}
.g5{grid-template-columns:repeat(auto-fit,minmax(200px,1fr))}
.muted{color:var(--muted)} .small{font-size:12.5px} .tiny{font-size:11.5px}
.src{margin-top:10px;font-size:11.5px;color:#94a3b8}
.src code{font-size:11px;color:#94a3b8}
.hint{margin-top:10px;padding:9px 13px;background:var(--soft);border-radius:8px;font-size:13px;color:var(--ink2)}
.hint b{color:var(--ink)}
.pill{display:inline-flex;align-items:center;gap:5px;padding:2px 10px;border-radius:999px;font-size:12px;font-weight:600;white-space:nowrap;border:1px solid transparent}
.pill.ok{background:var(--ok-soft);color:var(--ok);border-color:#a7f3d0}
.pill.warn{background:var(--warn-soft);color:var(--warn);border-color:#fde68a}
.pill.err{background:var(--err-soft);color:var(--err);border-color:#fecaca}
.pill.na{background:var(--na-soft);color:var(--na);border-color:var(--line)}
.pill.info{background:var(--accent-soft);color:var(--accent);border-color:#c7d2fe}
/* hero */
.hero{background:linear-gradient(135deg,#0f172a 0%,#1e293b 55%,#1e3a5f 100%);color:#e2e8f0;border-radius:18px;padding:26px 30px;margin-bottom:18px}
.hero .eyebrow{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:#93c5fd}
.hero h1{margin:6px 0 10px;font-size:25px;line-height:1.35;color:#fff}
.hero p{margin:0 0 8px;max-width:1020px;color:#cbd5e1}
.hero .q{font-size:16.5px;color:#fff;font-weight:600;margin:12px 0 4px}
.verdict{display:grid;grid-template-columns:auto 1fr;gap:18px;align-items:start;border-radius:14px;padding:18px 22px;border:1px solid var(--line);background:var(--card)}
.verdict .big{font-size:38px;line-height:1}
.verdict h3{font-size:18.5px;margin:0 0 6px}
.verdict.ok{border-color:#a7f3d0;background:linear-gradient(0deg,#fff,#f0fdf4)}
.verdict.warn{border-color:#fde68a;background:linear-gradient(0deg,#fff,#fffbeb)}
.verdict.err{border-color:#fecaca;background:linear-gradient(0deg,#fff,#fef2f2)}
.caplist{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:6px 18px;margin:10px 0 0;padding:0;list-style:none}
.caplist li{font-size:13.5px;display:flex;gap:8px;align-items:flex-start}
.kpi{position:relative;padding:16px 18px}
.kpi .lbl{font-size:13px;color:var(--ink2);font-weight:600;padding-right:56px}
.kpi .val{font-size:25px;font-weight:750;margin:4px 0 2px;letter-spacing:-.01em}
.kpi .sub{font-size:12.5px;color:var(--muted)}
.kpi .st{position:absolute;top:14px;right:14px}
.kpi.ok .val{color:var(--ok)} .kpi.warn .val{color:var(--warn)} .kpi.err .val{color:var(--err)} .kpi.na .val{color:var(--na)}
/* 3d showcase */
.banner-pending{display:flex;gap:12px;align-items:flex-start;padding:12px 16px;border-radius:10px;background:var(--warn-soft);border:1px solid #fde68a;color:#92400e;font-size:13.5px;margin-bottom:14px}
.scene-fig{margin:0}
.scene-fig img{width:100%;display:block;border-radius:10px;border:1px solid var(--line);background:#0f172a;aspect-ratio:16/9;object-fit:contain}
.scene-fig figcaption{margin-top:8px;font-size:13px;color:var(--ink2);display:flex;justify-content:space-between;gap:8px;align-items:center;flex-wrap:wrap}
.replay-card{display:flex;flex-direction:column;gap:8px}
.replay-card video,.replay-card img{width:100%;display:block;border-radius:10px;border:1px solid var(--line);background:#0f172a;aspect-ratio:16/9;object-fit:contain}
.replay-head{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
/* swatch grid */
.swatch-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px;margin-bottom:14px}
.swatch{border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--card)}
.swatch img{width:100%;height:108px;object-fit:cover;display:block;background:#e2e8f0}
.swatch .sw-color{height:108px;width:100%}
.swatch .sw-body{padding:8px 10px;font-size:12px}
.swatch .sw-body b{font-size:13px;display:block;margin-bottom:2px}
/* story loop */
.flow{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:0;align-items:stretch}
.step{position:relative;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 16px 14px;margin-right:26px}
.step:last-child{margin-right:0}
.step:not(:last-child)::after{content:"\279C";position:absolute;right:-22px;top:50%;transform:translateY(-50%);color:var(--accent);font-size:18px;line-height:1}
.step .n{display:inline-block;width:25px;height:25px;border-radius:50%;background:var(--accent);color:#fff;text-align:center;line-height:25px;font-weight:700;font-size:12.5px;margin-right:6px}
.step h4{display:inline;font-size:15px;margin:0}
.step .who{font-size:12px;color:var(--muted);margin:6px 0}
.step .what{font-size:13.5px;color:var(--ink2);margin:0 0 10px}
.step .ev{font-size:13px;background:var(--soft);border-radius:8px;padding:8px 10px}
.step .ev b{font-size:14.5px}
.step .go{display:block;margin-top:8px;font-size:12.5px}
.step svg{display:block;margin:2px 0 8px}
@media (max-width:1100px){.flow{grid-template-columns:1fr 1fr;gap:16px}.step{margin-right:0}.step::after{display:none}}
/* robots & mechanisms */
.robot{border-top:4px solid var(--line)}
.robot.go2{border-top-color:var(--go2)} .robot.agv{border-top-color:var(--agv)} .robot.tk{border-top-color:var(--tk)} .robot.uav{border-top-color:var(--uav)}
.robot .role{font-size:12px;font-weight:700;letter-spacing:.04em}
.robot.go2 .role{color:var(--go2)} .robot.agv .role{color:var(--agv)} .robot.tk .role{color:var(--tk)} .robot.uav .role{color:var(--uav)}
.robot h3{margin:4px 0 2px}
.robot .hw{font-size:12.5px;color:var(--muted);margin-bottom:8px}
.facts{margin:0;padding:0;list-style:none}
.facts li{display:flex;justify-content:space-between;gap:10px;font-size:13px;padding:5px 0;border-bottom:1px dashed var(--line)}
.facts li:last-child{border-bottom:0}
.facts li span:first-child{color:var(--muted)}
.facts li span:last-child{font-weight:600;text-align:right}
.note{margin-top:10px;font-size:12.5px;color:var(--warn);background:var(--warn-soft);border:1px solid #fde68a;border-radius:8px;padding:8px 11px}
.mech .row{display:grid;grid-template-columns:76px 1fr;gap:8px;font-size:13.5px;padding:6px 0;border-bottom:1px dashed var(--line)}
.mech .row:last-child{border-bottom:0}
.mech .row .k{color:var(--muted);font-weight:600}
.chip{display:inline-block;padding:1px 8px;margin:2px 4px 2px 0;border-radius:6px;background:var(--soft);font-size:12.5px}
/* evidence */
.q{margin-bottom:22px}
.q-head{display:flex;gap:12px;align-items:flex-start;margin-bottom:12px}
.q-head .qn{flex:none;font-weight:800;color:#fff;background:var(--accent);border-radius:8px;padding:2px 9px;font-size:14px}
.q-head h3{margin:0 0 2px;font-size:17.5px}
.q-head .ans{font-size:14px;color:var(--ink2)}
.q-head .ans b{color:var(--ink)}
.q-head .st{margin-left:auto;flex:none}
.plot{width:100%;height:340px}
.plot.short{height:260px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:9px;overflow:hidden;background:var(--card)}
.seg button{border:0;background:transparent;padding:6px 13px;font-size:13px;cursor:pointer;color:var(--ink2);border-right:1px solid var(--line)}
.seg button:last-child{border-right:0}
.seg button.on{background:var(--accent);color:#fff}
.ctrl{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
.ctrl label{font-size:13px;color:var(--muted);font-weight:600}
figure{margin:0}
figure img{width:100%;display:block;border-radius:10px;border:1px solid var(--line);background:#0f172a;aspect-ratio:16/9;object-fit:contain}
figcaption{font-size:12.5px;color:var(--muted);margin-top:6px;display:flex;justify-content:space-between;gap:8px;align-items:center;flex-wrap:wrap}
/* decision grid */
.dgrid{width:100%;border-collapse:separate;border-spacing:4px;font-size:13px}
.dgrid th{font-weight:600;color:var(--ink2);font-size:12.5px;padding:4px 6px;text-align:center;vertical-align:bottom}
.dgrid th.rob{text-align:left}
.dgrid th.div{background:#e0e7ff;border-radius:8px;color:var(--accent)}
.dgrid td{border-radius:8px;text-align:center;padding:9px 6px;color:#fff;font-weight:600;position:relative}
.dgrid td.rob{background:transparent;color:var(--ink);text-align:left;font-weight:700;white-space:nowrap}
.dgrid td.def{background:#fff;border:1.5px dashed #94a3b8;color:var(--ink2)}
.dgrid td.a-direct_nominal{background:var(--a-nom)} .dgrid td.a-direct_slow{background:var(--a-slow)} .dgrid td.a-rigid_bypass{background:var(--a-byp)} .dgrid td.a-unknown{background:#94a3b8}
.dgrid td .chg{position:absolute;top:2px;right:5px;font-size:11px;opacity:.95}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12.5px;color:var(--ink2);margin-top:6px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-1px}
/* tables */
table.t{width:100%;border-collapse:collapse;font-size:13.5px}
table.t th{background:var(--soft);text-align:left;font-weight:600;color:var(--ink2);padding:9px 10px;font-size:12.5px;position:sticky;top:0}
table.t td{padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}
table.t tr:hover td{background:#fafbff}
.scroll{max-height:460px;overflow:auto;border:1px solid var(--line);border-radius:10px}
.bars .b{margin:8px 0}
.bars .b .h{display:flex;justify-content:space-between;font-size:13px}
.bars .track{height:9px;background:var(--soft);border-radius:999px;overflow:hidden;position:relative;margin-top:4px}
.bars .fill{height:100%;border-radius:999px}
.bars .lim{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--err)}
ul.lims{margin:0;padding-left:0;list-style:none}
ul.lims li{display:grid;grid-template-columns:auto 1fr;gap:10px;padding:10px 0;border-bottom:1px solid var(--line);font-size:14px}
ul.lims li:last-child{border-bottom:0}
.term{border-bottom:1px dotted var(--muted);cursor:help}
dl.gloss{display:grid;grid-template-columns:210px 1fr;gap:8px 18px;margin:0}
dl.gloss dt{font-weight:700} dl.gloss dd{margin:0;color:var(--ink2)}
details summary{cursor:pointer;color:var(--accent);font-size:13.5px;font-weight:600}
.err-box{padding:12px;border-radius:10px;background:var(--err-soft);color:var(--err);font-size:13px}
.empty{padding:20px;text-align:center;color:var(--muted);font-size:13.5px;background:var(--soft);border-radius:10px}
#provTable td:nth-child(1),#provTable td:nth-child(2),#provTable td:nth-child(3),#provTable td:nth-child(5){white-space:nowrap}
#provTable td:nth-child(4){word-break:break-word;overflow-wrap:anywhere}
.thermal-scale{height:10px;border-radius:5px;background:linear-gradient(90deg,#000004,#1f0c48,#550f6d,#88226a,#ba3655,#e35933,#f98c0a,#f9c932,#fcffa4)}
@media (max-width:980px){.layout{grid-template-columns:1fr}nav.toc{display:none}.g2{grid-template-columns:1fr}}
"""

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SC2I 具身物理仿真平台 · 运行报告</title>
<script src="assets/plotly.min.js"></script>
<style>/*__CSS__*/</style>
</head>
<body>
<div class="topbar"><div class="in">
  <div class="brand">SC2I 具身物理仿真平台 · 运行报告</div>
  <div class="meta" id="topMeta"></div>
  <div class="sp"></div>
  <div id="topStatus"></div>
  <span id="rawLink"></span>
</div></div>

<div class="layout">
<nav class="toc" id="toc">
  <div class="grp">概览</div>
  <a href="#s-summary">1. 一页结论</a>
  <a href="#s-scene">2. 3D 场景与机器人实拍</a>
  <a href="#s-loop">3. 实验闭环一图看懂</a>
  <div class="grp">平台内容</div>
  <a href="#s-robots">4. 四类机器人（对标真机）</a>
  <a href="#s-mech">5. 真实材质与物理机制</a>
  <div class="grp">可信度证据</div>
  <a href="#s-evidence">6. 为什么可信：8 个问题</a>
  <a class="sub" href="#q1">Q1 鸟瞰视觉能否区分材质？</a>
  <a class="sub" href="#q2">Q2 碰一次能分辨物理参数吗？</a>
  <a class="sub" href="#q3">Q3 物理数值有标定吗？</a>
  <a class="sub" href="#q4">Q4 不同机器人该不同选择吗？</a>
  <a class="sub" href="#q5">Q5 无人机视角有什么用？</a>
  <a class="sub" href="#q6">Q6 风能提供什么线索？</a>
  <a class="sub" href="#q7">Q7 推断能跨引擎吗？</a>
  <a class="sub" href="#q8">Q8 能稳定批量运行吗？</a>
  <div class="grp">验收</div>
  <a href="#s-gates">7. 六道验收门禁</a>
  <a href="#s-limits">8. 局限与待办</a>
  <a href="#s-appendix">9. 附录：逐局数据 / 来源 / 术语</a>
</nav>

<main>
  <!-- 1 SUMMARY -->
  <section class="sec" id="s-summary">
    <div class="hero">
      <div class="eyebrow">这个页面是什么</div>
      <h1>一份"真实多材质 3D 具身物理仿真环境"的运行与验收报告</h1>
      <p>本页由验收脚本根据本次运行 <b id="heroRun"></b> 的落盘文件自动生成：页面上的每个实测数字、每个状态标签和每张图的来源说明，均直接读自运行结果与清单文件（SHA-256 核验），没有手填数值。</p>
      <div class="q">研究问题：鸟瞰视觉把真实材质区分开，前哨一次试探再把物理参数锚定给异构队友。</div>
      <p>在真实室内外场地中，干燥沥青、湿滑石板、软泥土、草边和室内水泥在无人机鸟瞰下本就外观不同，视觉分割可以划出不同材质的区域边界；但单看照片仍难以准确知道某块地面的精确摩擦系数、软土沉陷刚度或阻路货箱的内部配重。本平台用于验证：让前哨机器人做一次有界试探（<span class="term" data-term="k1">k = 1</span>），再结合无人机鸟瞰视野，能否让形态不同的队友（四足 / 轮式 / 人形）不必亲自试探（<span class="term" data-term="k0">k = 0</span>），第一次就选对通行策略。</p>
    </div>
    <div id="verdict"></div>
    <div class="grid g5" id="kpis" style="margin-top:16px"></div>
  </section>

  <!-- 2 3D SCENE & REPLAYS -->
  <section class="sec" id="s-scene">
    <div class="sec-h"><span class="no">2</span><h2>3D 场景与机器人实拍（真实 3D 模型 + 2K PBR 材质）</h2></div>
    <p class="lead">直接看仿真环境实际长什么样、机器人在湿滑地面上实际会发生什么。所有静态视角与动态回放均来自真实 3D 物理引擎渲染：原档先在落盘目录逐个完成 SHA-256 与逐帧解码核验，再压缩为 WebP 静图与 H.264 MP4 循环视频（支持暂停与拖动进度条逐帧核对），确保公网快速加载且来源透明。</p>
    <div id="sceneShowcase"></div>
  </section>

  <!-- 3 LOOP -->
  <section class="sec" id="s-loop">
    <div class="sec-h"><span class="no">3</span><h2>实验闭环一图看懂</h2></div>
    <p class="lead">平台模拟一个四步闭环。每一步下方为本次运行的实测结果，点击"查看证据"可跳到对应数据图。</p>
    <div class="flow" id="flow"></div>
  </section>

  <!-- 4 ROBOTS -->
  <section class="sec" id="s-robots">
    <div class="sec-h"><span class="no">4</span><h2>四类机器人：与 SC2I 实验室真机 1:1 对应</h2></div>
    <p class="lead">仿真中的四类实体按实验室现有 / 拟采购硬件形态、传感配置和控制栈建模；卡片下方为本次运行的实测检查结果。</p>
    <div class="grid g4" id="robots"></div>
  </section>

  <!-- 5 MECHANISMS -->
  <section class="sec" id="s-mech">
    <div class="sec-h"><span class="no">5</span><h2>真实多材质场地与三种物理机制</h2></div>
    <p class="lead">场地由干沥青、湿石板、软泥土、草边、水泥装卸区五类真实 Poly Haven 2K PBR 材质构成，在此基础上对三类核心物理参数做系统扫描，检验不同形态机器人的动作差异。</p>
    <div class="grid g3" id="mechs"></div>
  </section>

  <!-- 6 EVIDENCE -->
  <section class="sec" id="s-evidence">
    <div class="sec-h"><span class="no">6</span><h2>为什么这些信号可信：8 个问题</h2></div>
    <p class="lead">环境用于下游实验前，先逐项核验：材质在鸟瞰下是否真实可分、试探信号是否足够清晰、物理参数有无标定、核心现象是否成立、批量运行是否稳定。每题先给结论，再给数据图。</p>

    <div class="card q" id="q1"></div>
    <div class="card q" id="q2"></div>
    <div class="card q" id="q3"></div>
    <div class="card q" id="q4"></div>
    <div class="card q" id="q5"></div>
    <div class="card q" id="q6"></div>
    <div class="card q" id="q7"></div>
    <div class="card q" id="q8"></div>
  </section>

  <!-- 7 GATES -->
  <section class="sec" id="s-gates">
    <div class="sec-h"><span class="no">7</span><h2>六道验收门禁（Go / No-Go）</h2></div>
    <p class="lead">六道门禁全部通过才算完整验收。下表用通俗语言说明每道门禁的检查目标、本次实测结果以及待完成原因。</p>
    <div class="card" style="padding:0;overflow:auto"><table class="t" id="gateTable"></table></div>
    <details class="card" style="margin-top:12px" id="rawGates"></details>
  </section>

  <!-- 8 LIMITS -->
  <section class="sec" id="s-limits">
    <div class="sec-h"><span class="no">8</span><h2>局限与待办（自动汇总）</h2></div>
    <p class="lead">以下条目从本次运行结果中自动提取，如实记录尚未完成项与建模边界。</p>
    <div class="card"><ul class="lims" id="limits"></ul></div>
  </section>

  <!-- 9 APPENDIX -->
  <section class="sec" id="s-appendix">
    <div class="sec-h"><span class="no">9</span><h2>附录</h2></div>
    <div class="card" style="margin-bottom:16px" id="epCard">
      <h3>A. 100 局批量运行逐局浏览</h3>
      <p class="small muted" style="margin-top:0">每一行是一局真实配对执行记录，比较"不试探直接按经验选（盲选）"与"前哨试探一次后再选（k=1）"的通行代价。</p>
      <div class="ctrl" id="epFilters"></div>
      <div class="scroll"><table class="t" id="epTable"></table></div>
    </div>
    <div class="card" style="margin-bottom:16px">
      <h3>B. 全部图像、3D 回放与脚本来源核对</h3>
      <p class="small muted" style="margin-top:0">逐个列出本报告 <code>assets/</code> 中所有本地文件的来源、分辨率、网页压缩体积（及压缩前原档体积）与原档 SHA-256 核验状态。MuJoCo 3D EGL 预览与 Isaac Sim 4.5.0 RTX 严格区分，不混标、不生成占位假图。</p>
      <div id="provSummary" class="small muted" style="margin:0 0 8px"></div>
      <div class="scroll" style="max-height:420px"><table class="t" id="provTable"></table></div>
    </div>
    <div class="card"><h3>C. 术语表</h3><dl class="gloss" id="gloss"></dl></div>
    <p class="src" id="footSrc"></p>
  </section>
</main>
</div>

<script>
const DATA = /*__DATA__*/null;
</script>
<script>
/*__APP_JS__*/
</script>
</body>
</html>
"""

APP_JS = r"""
'use strict';
const D = DATA || {};
const M = D.metrics || {};
const G = M.gates || {};
const A = D.assets || {};
const AVAIL = new Set(A.available || []);
const R3D = A.replays_3d || {};
const RTX = A.isaac_rtx || {};

/* ------------------------------------------------------------------ helpers */
function dig(o, ...ks) { for (const k of ks) { if (o === null || o === undefined || typeof o !== 'object') return null; o = o[k]; } return o === undefined ? null : o; }
function isNum(v) { return typeof v === 'number' && Number.isFinite(v); }
function num(v) { if (isNum(v)) return v; if (typeof v === 'string' && v.trim() !== '' && Number.isFinite(Number(v))) return Number(v); return null; }
function f(v, d = 2, suf = '') { const n = num(v); return n === null ? '—' : n.toFixed(d) + suf; }
function fp(v, d = 1) { const n = num(v); return n === null ? '—' : (n * 100).toFixed(d) + '%'; }
function fs(v, d = 3, suf = '') { const n = num(v); return n === null ? '—' : (n >= 0 ? '+' : '') + n.toFixed(d) + suf; }
function esc(s) { return String(s === null || s === undefined ? '—' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }
function el(id) { return document.getElementById(id); }
function srcNote(...paths) { return `<div class="src">数据来源：${paths.map(p => `<code>${esc(p)}</code>`).join('、')}</div>`; }
function pill(cls, txt) { return `<span class="pill ${cls}">${esc(txt)}</span>`; }
function boolTxt(v, t = '是', fl = '否') { return v === true ? t : (v === false ? fl : '—'); }
function fmtBytes(b) { const n = num(b); if (n === null) return '—'; if (n >= 1048576) return (n / 1048576).toFixed(2) + ' MB'; if (n >= 1024) return (n / 1024).toFixed(1) + ' KB'; return n + ' B'; }
function assetUrl(name) { return (name && AVAIL.has(name)) ? `assets/${name}` : null; }
function safe(fn, id) {
  try { fn(); } catch (e) {
    console.error(e);
    const box = el(id);
    if (box) box.insertAdjacentHTML('beforeend', `<div class="err-box">此模块渲染失败：${esc(e && e.message)}</div>`);
  }
}
const PCONF = { responsive: true, displaylogo: false, displayModeBar: 'hover', modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d', 'toggleSpikelines', 'zoomIn2d', 'zoomOut2d', 'pan2d', 'sendDataToCloud'] };
function L(extra) {
  const base = {
    paper_bgcolor: '#ffffff', plot_bgcolor: '#ffffff', font: { family: 'inherit', size: 12, color: '#334155' },
    margin: { l: 58, r: 18, t: 36, b: 50 }, hoverlabel: { font: { size: 12 } },
    legend: { orientation: 'h', y: -0.22, x: 0 },
    xaxis: { gridcolor: '#eef2f7', zerolinecolor: '#cbd5e1', automargin: true },
    yaxis: { gridcolor: '#eef2f7', zerolinecolor: '#cbd5e1', automargin: true },
  };
  const out = Object.assign({}, base, extra || {});
  out.xaxis = Object.assign({}, base.xaxis, (extra || {}).xaxis || {});
  out.yaxis = Object.assign({}, base.yaxis, (extra || {}).yaxis || {});
  if (out.title && typeof out.title === 'object') out.title = Object.assign({ x: 0.01, xanchor: 'left' }, out.title);
  return out;
}
function plot(id, traces, layout) {
  const box = el(id);
  if (!box) return;
  if (typeof Plotly === 'undefined') { box.innerHTML = '<div class="err-box">本地 assets/plotly.min.js 未加载，无法绘图。</div>'; return; }
  Plotly.newPlot(box, traces, L(layout), PCONF);
}
function emptyBox(msg) { return `<div class="empty">${esc(msg)}</div>`; }

/* ------------------------------------------------------------------ gate thresholds (read from metrics.json; never hardcoded) */
function pbrThr(k) { return num(dig(G, 'gate_3', 'aerial_multimaterial_distinguishability', 'pbr_2k_asset_baseline', 'thresholds', k)); }
function rtxThr(k) { return num(dig(G, 'gate_3', 'aerial_multimaterial_distinguishability', 'rtx_thresholds', k)); }
function thrTxt(v, d = 1) { return v === null ? '阈值未记录' : `≥ ${f(v, d)}`; }
const PHYS = () => (R3D.canonical_terrain_physics || {});

/* ------------------------------------------------------------------ vocabulary */
const ROBOT = {
  go2_edu: { name: 'Go2 四足', color: '#0284c7', cls: 'go2' },
  sc2i_agv: { name: '全向 AGV', color: '#d97706', cls: 'agv' },
  tiangong2: { name: '天工 2.0 人形', color: '#7c3aed', cls: 'tk' },
};
const rname = k => (ROBOT[k] ? ROBOT[k].name : k);
const rcolor = k => (ROBOT[k] ? ROBOT[k].color : '#64748b');
const ACTION = {
  direct_nominal: { name: '直行·额定速度', short: '直行', color: '#2563eb' },
  direct_slow: { name: '直行·降速/调步态', short: '降速', color: '#f59e0b' },
  rigid_bypass: { name: '绕行·刚性安全道', short: '绕行', color: '#10b981' },
};
const aname = k => (ACTION[k] ? ACTION[k].name : (k || '—'));
const ashort = k => (ACTION[k] ? ACTION[k].short : (k || '—'));
const REGIME = {
  friction: { name: '表面摩擦梯度（干沥青 ↔ 湿滑石板）', short: '表面摩擦梯度', unit: 'μ' },
  deformable_damping: { name: 'Chrono 软土沉陷与永久车辙', short: '软土沉陷', unit: 'mm' },
  deformable_soil: { name: 'Chrono 软土沉陷与永久车辙', short: '软土沉陷', unit: 'mm' },
  sliding_tote: { name: '配重与偏心阻路货箱', short: '配重阻路箱', unit: 'kg' },
};
const regname = k => (REGIME[k] ? REGIME[k].short : k);
const regfull = k => (REGIME[k] ? REGIME[k].name : k);
const MAT = {
  dry_asphalt: '干燥沥青路面',
  wet_stone: '湿滑石板路',
  mud_soil: '松软褐泥土',
  brown_mud: '松软褐泥土',
  grass_verge: '自然草地路缘',
  indoor_concrete: '室内水泥装卸坪',
  concrete_bay: '室内水泥装卸坪',
};
const matname = k => MAT[k] || k;
const SOIL = { compact_dry_loam: '紧实干壤土', firm_sandy_loam: '坚实砂壤土', loose_dry_sand: '松散干沙', wet_soft_mud_sand: '湿软泥沙', saturated_peat_mud: '饱和泥炭泥' };
const soilname = k => SOIL[k] || k;
const WEATHER = { clear: '晴', light_fog: '轻雾', fog: '薄雾/浓雾', dense_fog: '浓雾', rain_wet: '雨后湿滑' };
const MODULE = { outdoor_trail_verge: '户外沥青步道', covered_loading_transition: '半室外装卸棚', indoor_service_bay: '室内水泥服务区' };
const BOUNDARY = { continuous: '同材质连续区域', seam: '可见材质接缝', uninformative: '无信息边界', known_independent: '已知独立地块' };
const FIELD_LABEL = {
  heldout_out_of_sample_verified: '净收益在留出（样本外）扰动场景上评估',
  heldout_episodes_evaluated: '留出评估局数',
  heldout_recipient_rollouts_executed: '留出接收端仿真次数',
  transferred_top1_exact_acc: '迁移后最优动作命中率（严格完全一致）',
  transferred_top1_within_0p05s_acc: '迁移后最优动作命中率（代价差 ≤ 0.05 s）',
  transferred_pairwise_ranking_acc: '迁移后动作两两排序准确率',
  transferred_top1_action_acc: '迁移后最优动作命中率',
  transferred_action_ranking_advantage_s: '迁移后按排序选动作的代价优势 (s)',
  transferred_in_domain_pgs_blind_advantage_s: 'PGS 域内相对盲选优势 (s)',
  transferred_first_decision_gain_before_probe_s: '试探成本前的首次决策收益 (s)',
  pgs_recipient_rollouts_evaluated: 'PGS 接收端仿真次数',
  paired_episodes_executed: '真实配对执行局数',
  synthetic_observations_used: '使用的合成观测数',
  total_simulated_time_s: '累计物理仿真时长 (s)',
  mean_first_decision_regret_saved_s: '平均节省首次决策遗憾 (s)',
  worker_window_valid_paired_decisions_per_hour: '有效配对决策/小时（仅 worker 运行窗口）',
  end_to_end_valid_paired_decisions_per_hour: '有效配对决策/小时（端到端，含启动/恢复）',
  metadata_scope_note: '元数据范围说明',
  max_shear_rel_err_pct: '水平剪切牵引最大误差 (%)',
  shear_traction_verified: '水平剪切牵引已验证',
  physx_panel_status: 'PhysX 标定板状态',
  physx_panel_verified: 'PhysX 标定板已验证',
  physx_calibration_pass: 'PhysX 标定通过',
};
const flabel = k => FIELD_LABEL[k] || k;

const GLOSS = {
  k1: ['k = 1 前哨试探', '一台前哨机器人（本次为 AGV）对试探区做一次时长和能量受限的接触动作（前进-驻留-后退），利用轮端扭矩和打滑等遥测估计物理参数。'],
  k0: ['k = 0 零试探决策', '接收端机器人自己不做试探，只依据无人机鸟瞰材质分区和前哨的试探结果，第一次就选定通行方式。'],
  deltae: ['CIE Lab ΔE（色差）', '人眼感知均匀色彩空间中两种材质平均颜色的欧氏距离。ΔE 越大，鸟瞰视觉下两种地面材质越容易区分（验收阈值以 metrics.json 中 thresholds 字段为准）。'],
  pbr: ['Poly Haven 2K PBR 材质', '真实拍摄的 CC0 开源物理渲染贴图（2048×2048，含漫反射 Diffuse、法线 Normal、粗糙度 Roughness），用于表现干沥青、湿石板、褐泥土、草边、水泥等不同地形。'],
  egl_vs_rtx: ['MuJoCo 3D EGL 与 Isaac RTX', '两者均为真实 3D 物理引擎渲染：MuJoCo 3.3.2 EGL 在 CPU/OpenGL 上渲染带 PBR 贴图与真实 3D 机器人网格的场景与运动回放；Isaac Sim 4.5.0 RTX 使用光线追踪、4K HDRI 与 PhysX（需单卡空闲显存 ≥ 4096 MiB 才允许启动）。'],
  snr: ['SNR 信噪比', '两种物理条件之间的试探信号差，除以刚性地面重复试验的噪声标准差。越大越易区分；验收要求每对条件 > 5×。'],
  nlos: ['NLOS 非视距遮挡', '从地面机器人眼睛高度看过去，目标区域或绕行道被货箱、围挡等挡住而不可见。'],
  scm: ['Project Chrono SCM', 'Project Chrono 10.0.0 的土壤接触模型（Soil Contact Model），用于离线标定轮/爪/足在五类软土上的沉陷、回弹、永久车辙与水平剪切牵引。'],
  ece: ['ECE 期望校准误差', '概率预测与实际命中频率之间的平均偏差；0 表示完美校准，验收要求 < 0.04。'],
  rtf: ['RTF 实时因子', '累计物理仿真时间 / 墙钟耗时。例如 15× 表示 1 秒墙钟可模拟 15 秒物理过程。'],
  bayes: ['空间贝叶斯校准', '结合无人机视觉边界（同材质连续区域 vs 可见材质接缝）更新"目标区与试探区物理一致"的后验概率，与解析贝叶斯公式对齐。'],
  regret: ['首次决策遗憾', '实际选择的动作比事后最优动作多付出的时间等效代价；"节省遗憾"即试探后决策相比盲选减少的代价。'],
  pending: ['待 GPU 复核 (PENDING_GPU_HEADROOM)', '该门禁的 CPU 侧（MuJoCo / Chrono / 2K PBR）检查已全部通过，仅需在服务器共享 GPU 空闲显存达到 ≥ 4096 MiB 安全护栏后运行 Isaac Sim 4.5.0 对照项即可完成最终复核。'],
};
function term(key, label) { const g = GLOSS[key]; return g ? `<span class="term" data-term="${key}" title="${esc(g[1])}">${esc(label || g[0])}</span>` : esc(label); }

/* ------------------------------------------------------------------ gate status */
function stOf(s) {
  if (s === 'PASS') return { cls: 'ok', txt: '通过', icon: '✅' };
  if (typeof s === 'string' && s.startsWith('PENDING')) return { cls: 'warn', txt: s === 'PENDING_GPU_HEADROOM' ? '待 GPU 复核' : '待完成', icon: '⏳' };
  if (s === null || s === undefined || s === '') return { cls: 'na', txt: '无数据', icon: '❔' };
  return { cls: 'err', txt: '未通过', icon: '❌' };
}
const GATE_KEYS = Object.keys(G).filter(k => /^gate_\d+$/.test(k)).sort((a, b) => Number(a.split('_')[1]) - Number(b.split('_')[1]));
const GATE_META = {
  gate_1: { short: '行走稳定 & 跨引擎一致', what: '天工人形与 Go2 四足在平地 10×20 s 行走是否零摔倒；加入 AGV 后人形策略输入输出是否逐位一致；天工在 Isaac Sim 与 MuJoCo 中的步速/步频是否一致。', crit: '0 摔倒；1000 步逐位一致；Isaac↔MuJoCo 步速/步频偏差 < 10%', cap: '机器人行走稳定，且不依赖单一物理引擎' },
  gate_2: { short: '物理标定 & 试探信号可分', what: '弹簧-阻尼标定板（MuJoCo 与 Isaac PhysX）及 Chrono 10.0.0 软土（静态沉陷、恢复时间、水平剪切牵引）是否达标；前哨试探能否分辨不同物理条件。', crit: '静沉 < 10%、恢复时间 < 15%、剪切 < 15%；每对条件 SNR > 5×', cap: '物理数值有标定依据，单次试探足以分辨隐藏参数' },
  gate_3: { short: '多材质鸟瞰视觉 & 遮挡/天气/风自检', what: '五类真实 Poly Haven 2K PBR 材质（及 Isaac Full-RTX 鸟瞰像素）是否清晰可分；地面视角是否存在真实遮挡而空中清晰可见；雾天 LiDAR/4D 雷达衰减及强风散落物物理是否合理。', crit: '5 材质最小 ΔE（阈值见 metrics.json thresholds）；Isaac Full-RTX 11 张 PNG + 4 机器人 + 3 热图；NLOS、4D 雷达与风场背风判据通过', cap: '鸟瞰材质分区有真实视觉意义，多传感器互补成立' },
  gate_4: { short: '最优动作反转 & 异构异策', what: '三种机制下各机器人的最优动作是否随隐藏参数反转；是否存在"同一块地、不同机器人该做不同选择"的连续区间；配重箱 3×2 析因子检查及留出扰动集团队净收益是否为正。', crit: '每机制 ≥ 2 种机器人反转 + 连续 ≥ 2 点异策 + 析因子通过 + 留出净收益 > 0', cap: '核心科学现象在仿真中真实存在并带来净收益' },
  gate_5: { short: '跨引擎迁移 & 空间概率校准', what: '冻结估计器迁移到 MuJoCo PGS 试探数据后，分类与动作排序优势是否保持；空间贝叶斯后验概率是否与解析参考对齐。', crit: '迁移准确率 ≥ 90%（Isaac 域训练）；ECE < 0.04；最大校准误差 < 0.05', cap: '物理推断可跨引擎迁移，概率输出校准可信' },
  gate_6: { short: '百局批量 & 资源红线', what: '100 局真实配对执行（含真实 SIGKILL 中断与检查点恢复、0 合成观测）是否零失败；内存、磁盘、热缓存全程满足资源护栏。', crit: '100 局零 OOM/错位/溢出（含强杀恢复）；RAM ≤ 48 GB、/ 剩余 ≥ 25 GB、/tmp 缓存 ≤ 8 GB', cap: '可稳定批量运行并可靠断点恢复' },
};

function minSnr() { const s = dig(G, 'gate_2', 'snr') || {}; const v = ['friction_snr', 'tote_snr', 'soil_snr'].map(k => num(s[k])); return v.every(x => x !== null) ? Math.min(...v) : null; }
function revCount() { const r = dig(G, 'gate_4', 'reversals') || {}; let n = 0, t = 0; Object.values(r).forEach(o => { if (o && typeof o === 'object') Object.values(o).forEach(v => { t++; if (v === true) n++; }); }); return { n, total: t }; }
function divCount() { const d = dig(G, 'gate_4', 'cross_morphology_divergence') || {}; const ks = Object.keys(d); return { n: ks.filter(k => num(dig(d, k, 'count')) > 0).length, total: ks.length }; }
function nlosVis(key) { const o = dig(G, 'gate_3', 'nlos_occlusion', key); if (!o) return null; const v = num(o.visible_ratio); if (v !== null) return v; const oc = num(o.occlusion_ratio); return oc === null ? null : 1 - oc; }
function nlosKeys() { return Object.keys(dig(G, 'gate_3', 'nlos_occlusion') || {}); }
function aerialKeys() { return nlosKeys().filter(k => /m350|aerial/i.test(k) && !/bypass/i.test(k)); }
function groundKeys() { return nlosKeys().filter(k => !/m350|aerial/i.test(k) && !/bypass/i.test(k)); }
function eyeLabel(k) {
  const h = (k.match(/([0-9.]+)m/) || [])[1];
  let who = k;
  if (/go2/i.test(k)) who = 'Go2 四足'; else if (/agv/i.test(k)) who = '全向 AGV'; else if (/tiangong|tk/i.test(k)) who = '天工人形'; else if (/m350|aerial/i.test(k)) who = 'M350 无人机';
  return `${who}${h ? `（视高 ${h} m）` : ''}${/bypass/i.test(k) ? ' · 绕行道' : ''}`;
}
function condLabel(c) {
  let m;
  if ((m = c.match(/^friction_mu_([0-9.]+)/))) return `μ = ${m[1]}`;
  if ((m = c.match(/^tote_([0-9.]+)kg_com([+-][0-9.]+)cm/))) return `${m[1]} kg · 偏心 ${m[2]} cm`;
  if ((m = c.match(/^soil_(.+)$/))) return soilname(m[1]);
  if (SOIL[c]) return SOIL[c];
  return c;
}
function xLabel(reg, x, i) {
  const c = dig(G, 'gate_4', 'curves', reg) || {};
  if (Array.isArray(c.soil_names) && c.soil_names[i]) return `${esc(soilname(c.soil_names[i]))}<br><span class="tiny">${f(x, 1)} mm</span>`;
  if (reg === 'friction') return `μ=${f(x, 2)}`;
  if (reg === 'sliding_tote') { const n = num(x); return n === null ? '—' : `${Number.isInteger(n) ? n.toFixed(0) : n.toFixed(1)} kg`; }
  return f(x, 2);
}

function gateKeyResult(k) {
  const g = G[k] || {};
  if (k === 'gate_1') return `天工摔倒 ${f(g.tiangong_falls, 0)}/${f(g.tiangong_trials, 0)} · Go2 摔倒 ${f(g.go2_edu_falls, 0)}/${f(g.go2_edu_mujoco_trials, 0)} · 逐位一致：${boolTxt(g.bit_for_bit_agv_coexistence_pass)} · Isaac↔MuJoCo 步速偏差：${num(g.speed_parity_err_pct) === null ? '尚未测' : f(g.speed_parity_err_pct, 1, '%')}`;
  if (k === 'gate_2') { const c = g.chrono_scm || {}; return `Chrono 静沉 ${f(c.max_rel_err_pct, 2, '%')} · 恢复 ${f(c.max_tau_rel_err_pct, 2, '%')} · 剪切 ${f(c.max_shear_rel_err_pct, 2, '%')} · 最小 SNR ${f(minSnr(), 1, '×')} · PhysX 标定板：${g.physx_panel_verified === true ? '通过' : esc(g.physx_panel_status || '未验证')}`; }
  if (k === 'gate_3') {
    const mm = g.aerial_multimaterial_distinguishability || {};
    const pbr = mm.pbr_2k_asset_baseline || {};
    const thrNote = `（阈值 ${thrTxt(pbrThr('min_pairwise_delta_e'))}）`;
    const rtxM = mm.rtx_aerial_metrics || {};
    const wm = g.weather_multimodal || {};
    const rtxTxt = mm.rtx_rendered === true ? `RTX 鸟瞰最小 ΔE ${f(rtxM.min_pairwise_delta_e, 1)}（5 类块精度 ${fp(rtxM.within_image_loo_5class_block_acc)}）` : 'Isaac Full-RTX 待 GPU 余量';
    return `2K PBR 5 材质最小 ΔE ${f(pbr.min_pairwise_delta_e, 1)}${thrNote}，均值 ${f(pbr.mean_pairwise_delta_e, 1)} · ${rtxTxt} · 浓雾 4D 雷达保留 ${fp(wm.radar_4d_fog_retention_ratio, 0)}`;
  }
  if (k === 'gate_4') { const rv = revCount(); const dv = divCount(); return `动作反转 ${rv.n}/${rv.total} · 异构异策 ${dv.n}/${dv.total} 种机制 · 留出净收益 ${fs(g.net_team_gain_after_scout_probe_s, 3, ' s/局')}`; }
  if (k === 'gate_5') return `PGS 迁移 ${fp(g.cross_engine_transfer_acc)} · 严格 Top-1 ${fp(g.transferred_top1_exact_acc)} · 排序优势 ${fs(g.transferred_action_ranking_advantage_s, 3, ' s')} · ECE ${f(g.posterior_ece_2level, 4)}`;
  if (k === 'gate_6') { const ra = g.resource_audit || {}; return `完成 ${f(g.episodes_completed, 0)} 局（合成观测 ${f(g.synthetic_observations_used, 0)}） · 强杀恢复：${boolTxt(g.restart_checkpoint_verified, '成功', '失败')} · RTF ${f(g.effective_rtf, 1, '×')} · 峰值内存 ${f(num(ra.total_job_peak_rss_mb) === null ? null : ra.total_job_peak_rss_mb / 1024, 2, ' GB')}`; }
  return '—';
}
function gateGap(k) {
  const g = G[k] || {};
  if (g.status === 'PASS') return '—';
  const parts = [];
  if (g.cpu_subgates_passed === true) parts.push('CPU（MuJoCo / Chrono / 2K PBR）子检查已全部通过。');
  if (k === 'gate_1' && g.isaac_parity_status) parts.push(`Isaac 行走对照：${g.isaac_parity_status}`);
  if (k === 'gate_2' && g.physx_panel_status && g.physx_panel_status !== 'PASS') parts.push(`PhysX 标定板：${g.physx_panel_status}`);
  if (k === 'gate_3') {
    const mm = g.aerial_multimaterial_distinguishability || {};
    if (mm.rtx_rendered !== true) parts.push(`Isaac Full-RTX：${mm.source || '等待单卡空闲显存 ≥ 4096 MiB 后渲染 14 项 RTX/LWIR 输出'}`);
  }
  if (k === 'gate_4') {
    const rv = g.reversals || {};
    const shortR = Object.keys(rv).filter(r => Object.values(rv[r] || {}).filter(v => v === true).length < 2);
    if (shortR.length) parts.push(`反转机器人不足 2 种的机制：${shortR.map(regname).join('、')}`);
  }
  if (k === 'gate_5' && g.training_domain) parts.push(`当前估计器训练域为 ${g.training_domain}，需在 Isaac PhysX 域重新训练后复核。`);
  if (typeof g.status === 'string' && g.status.startsWith('PENDING_GPU')) parts.push('需服务器任意 GPU 空闲显存 ≥ 4096 MiB 时运行 Isaac Sim 4.5.0 对照脚本。');
  return parts.length ? parts.join(' ') : `状态：${g.status || '无数据'}`;
}

/* ------------------------------------------------------------------ 1. header, verdict, KPIs */
function renderHeader() {
  document.title = `SC2I 具身物理仿真平台 · 运行报告 · ${D.run_id || ''}`;
  el('heroRun').textContent = D.run_id || '—';
  el('topMeta').innerHTML = `运行 <b>${esc(D.run_id)}</b> · 数据时间 ${esc(M.timestamp)} · 报告生成 ${esc(D.report_generated_at)}`;
  if (D.metrics_present) {
    const a = document.createElement('a');
    a.className = 'small';
    a.setAttribute('href', 'metrics.json');
    a.textContent = '原始数据 metrics.json';
    el('rawLink').appendChild(a);
  }
  const s = stOf(M.overall_status);
  el('topStatus').innerHTML = pill(s.cls, `${s.icon} 总体：${M.overall_status ? s.txt : '无数据'}`);
}

function vramStatusTxt() {
  const g1v = num(dig(G, 'gate_1', 'live_max_free_vram_mib'));
  const g6v = num(dig(G, 'gate_6', 'resource_audit', 'max_free_vram_mib'));
  if (g1v !== null && g1v < 4096 && g6v !== null && g6v >= 4096) {
    return `Gate 1 检查时共享 GPU 最空闲显存仅 ${f(g1v, 0)} MiB（低于 4096 MiB 启动护栏），Gate 6 结束快照回升至 ${f(g6v, 0)} MiB；共享卡显存波动下本次尚未运行 Isaac Sim 4.5.0 GPU 任务`;
  }
  const v = g1v ?? g6v;
  if (v !== null && v < 4096) return `共享 GPU 最空闲显存约 ${f(v, 0)} MiB（低于 4096 MiB 启动安全护栏）`;
  if (v !== null) return `最近采样最空闲显存约 ${f(v, 0)} MiB（本次运行未包含 Isaac Sim 4.5.0 GPU 输出，需在满足 4096 MiB 启动护栏与 1024 MiB 运行余量时补跑）`;
  return '本次运行未包含 Isaac Sim 4.5.0 GPU 输出（需在共享 GPU 空闲显存 ≥ 4096 MiB 时补跑）';
}

function renderVerdict() {
  const box = el('verdict');
  if (!D.metrics_present) {
    box.innerHTML = `<div class="verdict err"><div class="big">⚠️</div><div><h3>缺少 metrics.json，无法判定环境状态</h3><div class="small">期望路径：<code>${esc(D.run_dir)}/metrics.json</code></div></div></div>`;
    return;
  }
  const sts = GATE_KEYS.map(k => ({ k, st: stOf(dig(G, k, 'status')) }));
  const total = Math.max(6, GATE_KEYS.length, num(M.gates_total_count) || 0);
  const nMissing = total - GATE_KEYS.length;
  const nOk = sts.filter(x => x.st.cls === 'ok').length;
  const nWarn = sts.filter(x => x.st.cls === 'warn').length;
  const nErr = sts.filter(x => x.st.cls === 'err' || x.st.cls === 'na').length + nMissing;
  const allWarnCpuOk = sts.filter(x => x.st.cls === 'warn').every(x => dig(G, x.k, 'cpu_subgates_passed') === true);
  const rep3dLiveOk = R3D.all_sha256_verified === true;
  const rep3dMetricsOk = dig(M, 'replays_3d_summary', 'all_sha256_verified');
  const rep3dOk = rep3dLiveOk && rep3dMetricsOk !== false;
  let cls, icon, head, body;
  if (nErr === 0 && nWarn === 0 && nOk === total && M.overall_status === 'PASS') {
    cls = 'ok'; icon = '✅'; head = `已完全验收：${nOk}/${total} 道门禁全部通过，可全面开展下游实验`;
    body = `CPU（MuJoCo / Chrono）与 GPU（Isaac Sim 4.5.0 RTX / PhysX）两侧门禁均已通过；3D 静态视角与回放实时 SHA-256 核验：${boolTxt(rep3dOk, '全部一致', '存在未通过项')}。`;
  } else if (nErr === 0 && nWarn > 0 && M.overall_status === 'PENDING_GPU_HEADROOM' && allWarnCpuOk) {
    cls = 'warn'; icon = '🟡'; head = `有条件可用：CPU 侧 ${f(M.gates_cpu_verified_count, 0)}/${total} 已验证（${nOk}/${total} 门禁完全通过，${nWarn} 道仅待 GPU 显存余量）`;
    body = `<b>现在能做什么：</b>基于 MuJoCo 3.3.2 + Project Chrono 10.0.0 的动力学仿真、多形态决策实验、3D EGL 视觉渲染与百局压力验证均已就绪且 0 失败（3D 静态视角与回放实时 SHA-256 核验：${boolTxt(rep3dOk, '全部一致', '存在未通过项')}）。<br><b>还差什么：</b>${esc(vramStatusTxt())}，因此 Isaac Sim 4.5.0 Full-RTX / PhysX 标定板 / 行走对照 / PhysX 估计器训练暂标为 <code>PENDING_GPU_HEADROOM</code>；一旦显存稳定空出即可一键补齐。`;
  } else if (nErr === 0 && nWarn > 0) {
    cls = 'warn'; icon = '🟡'; head = `部分完成：${nOk}/${total} 道门禁通过，${nWarn} 道仍待完成`;
    body = '部分待完成门禁的 CPU 子项未全部确认通过或总体状态未对齐，请先核查下方"六道验收门禁"。';
  } else {
    cls = 'err'; icon = '🔴'; head = `尚未就绪：${nErr} 道门禁未通过或缺少记录（${nOk}/${total} 通过）`;
    body = `请先查看下方"六道验收门禁"中未通过项的具体原因。${nMissing > 0 ? `（缺少 ${nMissing} 道门禁记录）` : ''}`;
  }
  const caps = sts.map(x => `<li>${x.st.icon}<span><b>${esc((GATE_META[x.k] || {}).cap || x.k)}</b> <span class="muted small">（${esc(x.k.replace('gate_', 'Gate '))} · ${esc(x.st.txt)}）</span></span></li>`).join('');
  box.innerHTML = `<div class="verdict ${cls}"><div class="big">${icon}</div><div>
    <div class="small muted" style="font-weight:600">结论：这个仿真环境现在能不能用？</div>
    <h3>${esc(head)}</h3><div class="small" style="color:var(--ink2)">${body}</div>
    <ul class="caplist">${caps}</ul>
    ${srcNote('metrics.json → overall_status, gates.*.status, replays_3d_summary.all_sha256_verified')}
  </div></div>`;
}

function kpiCard(o) {
  return `<div class="card kpi ${o.cls}"><div class="st">${pill(o.cls, o.badge || (o.cls === 'ok' ? '达标' : o.cls === 'warn' ? '待复核' : o.cls === 'err' ? '未达标' : '无数据'))}</div>
    <div class="lbl">${o.lbl}</div><div class="val">${o.val}</div><div class="sub">${o.sub}</div>
    <div class="tiny" style="margin-top:6px"><a href="${o.href}">查看证据 →</a></div></div>`;
}
function renderKpis() {
  const mm = dig(G, 'gate_3', 'aerial_multimaterial_distinguishability') || {};
  const pbr = mm.pbr_2k_asset_baseline || {};
  const rtxM = mm.rtx_aerial_metrics || {};
  const rtxErr = typeof rtxM.error === 'string' && rtxM.error.trim() ? rtxM.error.trim() : null;
  const useRtx = mm.rtx_rendered === true && num(rtxM.min_pairwise_delta_e) !== null;
  const rtxFailed = (mm.rtx_rendered === true && (rtxM.distinguishable_pass === false || rtxErr !== null)) || rtxErr !== null;
  const minDE = useRtx ? num(rtxM.min_pairwise_delta_e) : num(pbr.min_pairwise_delta_e);
  const meanDE = useRtx ? num(rtxM.mean_pairwise_delta_e) : num(pbr.mean_pairwise_delta_e);
  const ms = minSnr();
  const dv = divCount();
  const aer = aerialKeys().map(nlosVis).filter(v => v !== null);
  const gnd = groundKeys().map(nlosVis).filter(v => v !== null);
  const aMax = aer.length ? Math.max(...aer) : null;
  const gMax = gnd.length ? Math.max(...gnd) : null;
  const g6 = G.gate_6 || {};
  const done = num(g6.episodes_completed), failed = num(g6.failed_episode_count);
  const cards = [
    {
      lbl: '① 五类真实材质鸟瞰可分',
      val: minDE === null ? '—' : `ΔE ${f(minDE, 1)}`,
      sub: rtxFailed
        ? `Isaac RTX 鸟瞰核验未通过（${rtxErr ? esc(rtxErr) : `最小 ΔE ${f(rtxM.min_pairwise_delta_e, 1)}`}；PBR 基线最小 ΔE ${f(pbr.min_pairwise_delta_e, 1)}）`
        : useRtx
          ? `Isaac RTX 鸟瞰最小色差（均值 ${f(meanDE, 1)}，5 类块精度 ${fp(rtxM.within_image_loo_5class_block_acc)}）`
          : `2K PBR 材质最小色差（均值 ${f(meanDE, 1)}，要求 ${thrTxt(pbrThr('min_pairwise_delta_e'))}；RTX 像素待 GPU）`,
      cls: rtxFailed ? 'err' : (minDE === null ? 'na' : (useRtx ? (rtxM.distinguishable_pass === true ? 'ok' : 'err') : (pbr.passed === true ? 'ok' : 'err'))),
      badge: rtxFailed ? 'RTX 未达标' : (useRtx ? (rtxM.distinguishable_pass === true ? 'RTX 达标' : '未达标') : (pbr.passed === true ? 'PBR 达标' : '未达标')),
      href: '#q1',
    },
    {
      lbl: '② 碰一次就能分辨物理',
      val: ms === null ? '—' : f(ms, 1, '×'),
      sub: `三种机制中最难区分一对条件的 ${term('snr', '信噪比')}（要求 > 5×）`,
      cls: ms === null ? 'na' : (ms > 5 ? 'ok' : 'err'),
      href: '#q2',
    },
    {
      lbl: '③ 不同机器人该做不同选择',
      val: dv.total ? `${dv.n}/${dv.total}` : '—',
      sub: `出现"同一块地、不同机器人最优动作不同"的机制数（留出净收益 ${fs(dig(G, 'gate_4', 'net_team_gain_after_scout_probe_s'), 3, ' s')}）`,
      cls: dv.total ? (dv.n === dv.total && dig(G, 'gate_4', 'status') === 'PASS' ? 'ok' : (dv.n > 0 ? 'warn' : 'err')) : 'na',
      href: '#q4',
    },
    {
      lbl: '④ 无人机看得到地面盲区',
      val: aMax === null ? '—' : fp(aMax, 0),
      sub: `无人机对目标区可见比例；地面机器人最高仅 ${gMax === null ? '—' : fp(gMax, 0)}`,
      cls: aMax === null || gMax === null ? 'na' : (aMax > gMax ? 'ok' : 'warn'),
      href: '#q5',
    },
    {
      lbl: '⑤ 可稳定批量运行',
      val: done === null ? '—' : `${f(done, 0)} 局`,
      sub: `失败 ${f(failed, 0)} · 强杀恢复：${boolTxt(g6.restart_checkpoint_verified, '成功', '失败')} · RTF ${f(g6.effective_rtf, 1, '×')}`,
      cls: done === null ? 'na' : (failed === 0 && g6.restart_checkpoint_verified === true ? 'ok' : 'err'),
      href: '#q8',
    },
  ];
  el('kpis').innerHTML = cards.map(kpiCard).join('');
}

/* ------------------------------------------------------------------ 2. 3D scene & replays */
function rtxRgbFile(canonicalName) { return dig(RTX, 'staged_rgb', canonicalName); }
function rtxThermalFile(wx) { return dig(RTX, 'staged_thermal', wx); }
function provTagFor(fname) {
  const p = dig(A, 'provenance', fname);
  if (!p) return pill('na', '未登记');
  if (p.kind === 'isaac_rtx') {
    const s = String(p.source || '');
    const lbl = /koschmieder|fog/i.test(s) ? 'Isaac RTX + 线性雾模型' : /wet|overcast/i.test(s) ? 'Isaac RTX 阴雨湿面' : /wind/i.test(s) ? 'Isaac RTX 风场帧' : 'Isaac Sim 4.5.0 Full-RTX';
    return `<span class="pill ok" title="${esc(s)}">${esc(lbl)}</span>`;
  }
  if (p.kind === 'isaac_thermal') return pill('ok', 'Isaac LWIR 温度场');
  if (p.kind === 'mujoco_egl_still') return pill('info', `MuJoCo ${R3D.mujoco_version || '3.3.2'} 3D EGL · WebP`);
  if (p.kind === 'mujoco_egl_video') return pill('info', `MuJoCo ${R3D.mujoco_version || '3.3.2'} 3D EGL · MP4`);
  if (p.kind === 'mujoco_egl_poster') return pill('info', `MuJoCo ${R3D.mujoco_version || '3.3.2'} 回放封面`);
  if (p.kind === 'mujoco_egl_gif') return pill('info', `MuJoCo ${R3D.mujoco_version || '3.3.2'} 3D EGL 回放`);
  if (p.kind === 'pbr_swatch') return pill('ok', 'Poly Haven CC0 2K PBR');
  if (p.kind === 'library') return pill('info', '本地离线库');
  if (p.kind === 'unverified') return pill('err', '原档核验未通过');
  return pill('warn', p.kind);
}

function renderSceneShowcase() {
  const box = el('sceneShowcase');
  const hasRtx = RTX.all_assets_verified === true && Boolean(assetUrl(rtxRgbFile('overview_3q_robots.png')));
  const stills = R3D.scene_stills || {};
  const ov = stills.overview_3q || {};
  const ae = stills.aerial_topdown || {};
  const replays = R3D.replays || {};
  const cs = A.compression_summary || {};
  const compNote = (num(cs.canonical_media_bytes) > 0 && num(cs.web_media_bytes) > 0)
    ? `；网页展示已压缩为 H.264 MP4 + WebP（${fmtBytes(cs.web_media_bytes)}，源自 ${fmtBytes(cs.canonical_media_bytes)} 已校验原档）`
    : '';
  const r3dShaSummary = R3D.all_sha256_verified === true
    ? `已核验 ${f(R3D.verified_stills_count, 0)}/${f(R3D.expected_stills_count, 0)} 张场景图与 ${f(R3D.verified_replays_count, 0)}/${f(R3D.expected_replays_count, 0)} 段回放，原档 SHA-256 全部一致${compNote}`
    : `场景图 ${f(R3D.verified_stills_count, 0)}/${f(R3D.expected_stills_count, 0)}、回放 ${f(R3D.verified_replays_count, 0)}/${f(R3D.expected_replays_count, 0)} 通过核验（存在缺失或核验异常，详见附录 B）`;

  const banner = hasRtx
    ? `<div class="hint" style="margin:0 0 14px;background:var(--ok-soft);border:1px solid #a7f3d0;color:#065f46"><b>双引擎 3D 实拍就绪：</b>本次运行同时包含 <b>Isaac Sim 4.5.0 Full-RTX</b>（4K HDRI + 2K PBR，14 项素材 SHA-256 全部一致）与 <b>MuJoCo ${esc(R3D.mujoco_version || '3.3.2')} 3D EGL</b> 实拍（${esc(r3dShaSummary)}），可在下方自由切换对比。</div>`
    : `<div class="banner-pending"><span>⏳</span><div><b>渲染来源如实说明：</b>下方展示的 3D 场景图与机器人动态回放均来自 <b>MuJoCo ${esc(R3D.mujoco_version || '3.3.2')} 3D EGL 实时渲染</b>（Poly Haven 2K PBR 地面贴图 + 官方 3D 机器人网格；${esc(r3dShaSummary)}）。<b>Isaac Sim 4.5.0 Full-RTX</b>：${RTX.present ? '检测到部分输出但未全部通过 SHA-256/Schema 校验，已按 fail-closed 拦截' : esc(vramStatusTxt())}，不伪造、不生成占位图。</div></div>`;

  const modeBar = hasRtx
    ? `<div class="ctrl"><label>场景视角渲染来源</label><div class="seg" id="sceneSrcSeg"><button class="on" data-m="rtx">Isaac Sim 4.5.0 Full-RTX</button><button data-m="egl">MuJoCo 3D EGL 预览</button></div></div>`
    : '';

  const phys = PHYS();
  const wetMu = num(phys.wet_stone_mu), dryMu = num(phys.dry_asphalt_mu);
  const wetTag = (r) => (r.wet_contact_verified === true
    ? `✅ 实测湿石板接触 μ = ${f(r.observed_wet_contact_mu, 3)}（${f(r.wet_contact_steps, 0)} 步接触）`
    : `❌ 湿石板接触摩擦未核验（实测 ${f(r.observed_wet_contact_mu, 3)}）`);
  const fileTag = (r) => {
    const webSz = fmtBytes(r.web_size_bytes ?? r.size_bytes);
    const srcSz = num(r.source_size_bytes) !== null ? `（原 GIF ${fmtBytes(r.source_size_bytes)}）` : '';
    return `${f(r.decoded_n_frames ?? r.n_frames, 0)} 帧 · ${f(r.decoded_frame_ms, 0)} ms/帧 · MP4 ${webSz}${srcSz} · 原档 SHA-256 ${boolTxt(r.sha256_verified, '✅', '❌')}`;
  };
  const replayCards = {
    agv_blind_skid: {
      title: '① 不试探：AGV 额定速度直接驶入湿石板',
      sub: '盲选"额定直行"：在白色停止线前紧急制动并微转向（纯 MuJoCo 动力学，无外力注入）',
      metrics: r => [
        ['湿滑后果', `轮端打滑峰值 ${f(r.peak_wheel_slip_mps, 2, ' m/s')} · 偏航漂移 ${f(r.peak_yaw_drift_deg, 1, '°')}`],
        ['制动结果', `目标停止 x = ${f(r.target_stop_x_m, 2, ' m')} → 实际停在 ${f(r.actual_stop_x_m, 2, ' m')}（冲过 ${fs(r.brake_overrun_m, 2, ' m')}）`],
        ['湿面滑行距离', f(r.wet_skid_distance_m, 2, ' m')],
        ['接触物理', wetTag(r)],
        ['回放媒体', fileTag(r)],
      ],
    },
    agv_probe: {
      title: '② 先试探：AGV k=1 横向剪切试探 → 退回 → 4WS 绕行',
      sub: '轮端扭矩低于阈值 → 判定低摩擦 → 退回干沥青 → 横移绕开湿石板',
      metrics: r => [
        ['试探实测扭矩', `${f(r.wet_stone_probe_mean_torque_nm, 2, ' N·m')}（低摩擦阈值 ${f(r.low_friction_threshold_nm, 1, ' N·m')}，${f(r.probe_confirmed_sample_count, 0)} 个四轮接触样本）`],
        ['决策与执行', `${esc(r.measured_decision || '—')} · 退回至 x = ${f(r.retreat_cleared_to_dry_asphalt_x_m, 2, ' m')}`],
        ['绕行全程踩湿次数', `${f(r.bypass_wet_stone_contacts, 0)} 次 · 终点 (${f(r.final_x_m, 2)}, ${f(r.final_y_m, 2)}) m · ${esc(matname(r.final_surface || '—'))}`],
        ['接触物理', wetTag(r)],
        ['回放媒体', fileTag(r)],
      ],
    },
    tiangong_walk: {
      title: '③ 天工 2.0 人形：同一湿石板上滑倒',
      sub: '官方 TienKung-Lab walk.pt 闭环策略，干沥青上直立行走后进入湿石板',
      metrics: r => [
        ['足底打滑', `峰值 ${f(r.max_wet_foot_slip_mps, 2, ' m/s')} · 累计滑移 ${f(r.wet_slip_integral_m, 2, ' m')}`],
        ['是否摔倒', r.fell_on_wet_stone === true ? `是，t = ${f(r.fall_time_s, 2, ' s')} 失衡倒地（最终躯干高度 ${f(r.final_z_m, 2, ' m')}）` : (r.fell_on_wet_stone === false ? `否（最终躯干高度 ${f(r.final_z_m, 2, ' m')}）` : '—')],
        ['前进距离', `最远 x = ${f(r.max_x_m, 2, ' m')}`],
        ['接触物理', wetTag(r)],
        ['回放媒体', fileTag(r)],
      ],
    },
    go2_trot: {
      title: '④ Go2 四足：同一湿石板上打滑但保持站立',
      sub: '官方 Menagerie 16 个 3D 网格，干沥青小跑后进入湿石板',
      metrics: r => [
        ['足端打滑', `峰值 ${f(r.max_wet_foot_slip_mps, 2, ' m/s')} · 累计滑移 ${f(r.wet_slip_integral_m, 2, ' m')}`],
        ['是否摔倒', r.fell_on_wet_stone === true ? '是' : (r.fell_on_wet_stone === false ? `否（机身高度保持 ${f(r.final_z_m, 2, ' m')}）` : '—')],
        ['平均速度 干 → 湿', `${f(r.dry_mean_vx_mps, 2, ' m/s')} → ${f(r.wet_mean_vx_mps, 2, ' m/s')}（最远 x = ${f(r.max_x_m, 2, ' m')}）`],
        ['接触物理', wetTag(r)],
        ['回放媒体', fileTag(r)],
      ],
    },
  };
  const card = (key) => {
    const rc = replayCards[key];
    const r = replays[key] || {};
    const u = r.staged ? assetUrl(r.file) : null;
    const pUrl = (r.staged && r.poster_file) ? assetUrl(r.poster_file) : null;
    const mediaHtml = u
      ? `<video autoplay loop muted playsinline controls preload="metadata"${pUrl ? ` poster="${esc(pUrl)}"` : ''} aria-label="${esc(rc.title)}"><source src="${esc(u)}" type="video/mp4" />当前浏览器不支持 MP4 视频播放。</video>`
      : emptyBox(`3D 回放缺失或未通过核验（${key}）`);
    return `<div class="card replay-card">
      <div class="replay-head"><h3 style="margin:0;font-size:15px">${esc(rc.title)}</h3>${r.file ? provTagFor(r.file) : pill('na', '缺失')}</div>
      <div class="small muted">${esc(rc.sub)}</div>
      ${mediaHtml}
      <ul class="facts">${rc.metrics(r).map(([a, b]) => `<li><span>${esc(a)}</span><span>${esc(b)}</span></li>`).join('')}</ul>
    </div>`;
  };
  const rb = replays.agv_blind_skid || {}, rp = replays.agv_probe || {}, rt = replays.tiangong_walk || {}, rg = replays.go2_trot || {};
  const cmpRows = [
    ['全向 AGV · 不试探直接驶入', `冲过停止线 ${fs(rb.brake_overrun_m, 2, ' m')}，偏航 ${f(rb.peak_yaw_drift_deg, 1, '°')}`, rb],
    ['全向 AGV · 先试探再绕行', `绕行踩湿 ${f(rp.bypass_wet_stone_contacts, 0)} 次，终点在${esc(matname(rp.final_surface || '—'))}`, rp],
    ['天工 2.0 人形 · 直行', rt.fell_on_wet_stone === true ? `滑倒（t = ${f(rt.fall_time_s, 2, ' s')}）` : '未摔倒', rt],
    ['Go2 四足 · 直行', rg.fell_on_wet_stone === false ? `打滑 ${f(rg.wet_slip_integral_m, 2, ' m')} 但未摔倒` : (rg.fell_on_wet_stone === true ? '摔倒' : '—'), rg],
  ];
  const cmpTable = `<div class="card" style="margin-bottom:14px;padding:0;overflow:auto"><table class="t">
    <tr><th>回放</th><th>同一块湿石板上的实测结果</th><th>实测接触 μ（干 ${f(dryMu, 2)} / 湿 ${f(wetMu, 2)}）</th></tr>
    ${cmpRows.map(([a, b, r]) => `<tr><td><b>${esc(a)}</b></td><td>${esc(b)}</td><td>${r.wet_contact_verified === true ? '✅ ' : '❌ '}${f(r.observed_wet_contact_mu, 3)}</td></tr>`).join('')}
  </table></div>`;
  const physNote = `<div class="hint" style="margin:0 0 12px"><b>四段回放使用同一套地面物理：</b>干沥青 μ = ${f(dryMu, 2)}，湿石板 μ = ${f(wetMu, 2)}，软泥 μ = ${f(phys.mud_soil_mu, 2)}，地面接触优先级 ${esc(phys.terrain_priority)}（高于机器人足端/轮胎默认值，因此由地面材质决定接触摩擦）；每段回放都在运行时读取 MuJoCo 实际接触摩擦并核验与 μ = ${f(wetMu, 2)} 一致，未对任何机器人单独改摩擦或施加外力。湿面实测核验：${boolTxt(R3D.all_wet_contact_verified, '4/4 全部一致', '存在未通过项')}。</div>`;

  box.innerHTML = `${banner}${modeBar}
    <div class="grid g2" id="sceneStillsGrid" style="margin-bottom:18px"></div>
    <h3 style="margin:6px 0 6px">同一块湿石板，四段真实 3D 物理回放（${esc(R3D.render_backend || 'MuJoCo 3D EGL')} · H.264 MP4）</h3>
    <p class="small muted" style="margin:0 0 10px">上排对比"不试探直接走"与"先试探再决策"；下排对比不同形态机器人踩上同一块湿石板的不同后果——支持自动循环、暂停与进度条逐帧核对。</p>
    ${physNote}
    ${cmpTable}
    <div class="grid g2" style="margin-bottom:16px">${card('agv_blind_skid')}${card('agv_probe')}</div>
    <div class="grid g2">${card('tiangong_walk')}${card('go2_trot')}</div>
    ${srcNote('replays_3d/replays_manifest.json（canonical_terrain_physics、replays.*）', '原档 replays_3d/*.png, *.gif → 网页 assets/*.webp, *.mp4', hasRtx ? 'isaac_rtx/isaac_verify_summary.json' : 'isaac_rtx/ (PENDING_GPU_HEADROOM)')}`;

  const renderStills = (mode) => {
    const grid = el('sceneStillsGrid');
    if (mode === 'rtx' && hasRtx) {
      const cards = [
        [rtxRgbFile('overview_3q_robots.png'), '3/4 全局视角：四类真实 3D 机器人与多材质场地（Isaac Sim 4.5.0 Full-RTX）'],
        [rtxRgbFile('aerial_rgb_clear.png'), 'M350 高空鸟瞰视角：五类真实 2K PBR 地形清晰可分（Isaac Sim 4.5.0 Full-RTX）'],
        [rtxRgbFile('closeup_robots.png'), '地面近景特写：天工 2.0 + Unitree Go2 + SC2I 全向 AGV（Isaac Sim 4.5.0 Full-RTX）'],
        [rtxRgbFile('ego_rgb_clear.png'), '地面机器人第一视角走廊画面（Isaac Sim 4.5.0 Full-RTX）'],
      ].filter(([fn]) => Boolean(assetUrl(fn)));
      grid.innerHTML = cards.map(([fn, cap]) => `<div class="card"><figure class="scene-fig"><img src="${esc(assetUrl(fn))}" alt="${esc(cap)}" /><figcaption><span>${esc(cap)}</span>${provTagFor(fn)}</figcaption></figure></div>`).join('');
    } else {
      const ovUrl = ov.staged ? assetUrl(ov.file) : null;
      const aeUrl = ae.staged ? assetUrl(ae.file) : null;
      const gz = ov.robot_grounding_min_z_m || {};
      const gzTxt = Object.keys(gz).length ? `着地高度检查 min_z：${Object.entries(gz).map(([k, v]) => `${k}=${f(v, 3)} m`).join('，')}` : '';
      const tv = Array.isArray(ae.terrains_visible) ? ae.terrains_visible.map(matname).join('、') : '';
      const ovSz = num(ov.web_size_bytes) !== null ? ` · WebP ${fmtBytes(ov.web_size_bytes)}（原 PNG ${fmtBytes(ov.source_size_bytes)}）` : '';
      const aeSz = num(ae.web_size_bytes) !== null ? ` · WebP ${fmtBytes(ae.web_size_bytes)}（原 PNG ${fmtBytes(ae.source_size_bytes)}）` : '';
      grid.innerHTML = `
        <div class="card"><figure class="scene-fig">
          ${ovUrl ? `<img src="${esc(ovUrl)}" alt="3/4 3D 全景" />` : emptyBox('scene_overview_3d_egl.png 缺失或未通过核验')}
          <figcaption><span><b>3/4 全景实拍：</b>天工 2.0 + Unitree Go2 + SC2I 全向 AGV + 悬停 M350 无人机（${f(ov.width, 0)}×${f(ov.height, 0)}）</span>${ov.file ? provTagFor(ov.file) : ''}</figcaption>
        </figure><div class="tiny muted" style="margin-top:6px">${esc(gzTxt)}${esc(ovSz)}${ov.sha256_verified ? ' · 原档 SHA-256 ✅ 一致' : ''}</div></div>
        <div class="card"><figure class="scene-fig">
          ${aeUrl ? `<img src="${esc(aeUrl)}" alt="鸟瞰 3D 俯视" />` : emptyBox('scene_aerial_3d_egl.png 缺失或未通过核验')}
          <figcaption><span><b>M350 鸟瞰俯视：</b>五类真实 PBR 地形一眼可分（${f(ae.width, 0)}×${f(ae.height, 0)}）</span>${ae.file ? provTagFor(ae.file) : ''}</figcaption>
        </figure><div class="tiny muted" style="margin-top:6px">可见材质：${esc(tv || '—')}${esc(aeSz)}${ae.sha256_verified ? ' · 原档 SHA-256 ✅ 一致' : ''}</div></div>`;
    }
  };

  renderStills(hasRtx ? 'rtx' : 'egl');
  const seg = el('sceneSrcSeg');
  if (seg) {
    seg.querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
      seg.querySelectorAll('button').forEach(x => x.classList.remove('on'));
      b.classList.add('on');
      renderStills(b.dataset.m);
    }));
  }
}

/* ------------------------------------------------------------------ 3. loop */
const ICON = {
  uav: '<svg width="44" height="30" viewBox="0 0 44 30" fill="none" stroke="#059669" stroke-width="2"><circle cx="8" cy="7" r="5"/><circle cx="36" cy="7" r="5"/><path d="M12 9l7 5h6l7-5"/><rect x="17" y="12" width="10" height="7" rx="2"/><path d="M22 19v4M14 28l8-5 8 5" stroke-dasharray="2 2"/></svg>',
  probe: '<svg width="44" height="30" viewBox="0 0 44 30" fill="none" stroke="#d97706" stroke-width="2"><rect x="4" y="9" width="20" height="10" rx="2"/><circle cx="9" cy="22" r="3"/><circle cx="19" cy="22" r="3"/><path d="M27 14h8m-3-3l3 3-3 3"/><path d="M38 5v20" stroke-dasharray="2 2"/></svg>',
  infer: '<svg width="44" height="30" viewBox="0 0 44 30" fill="none" stroke="#3730a3" stroke-width="2"><rect x="3" y="8" width="14" height="14"/><rect x="27" y="8" width="14" height="14"/><path d="M18 15h8" stroke-dasharray="2 2"/><text x="19" y="11" font-size="8" fill="#3730a3" stroke="none">P</text></svg>',
  decide: '<svg width="44" height="30" viewBox="0 0 44 30" fill="none" stroke-width="2"><path d="M4 26V4" stroke="#2563eb"/><path d="M4 15h18l10-9" stroke="#10b981"/><path d="M4 15h34" stroke="#2563eb"/><path d="M22 15l10 9" stroke="#f59e0b"/></svg>',
};
function renderLoop() {
  const dur = dig(D, 'scout', 'duration_s');
  const ak = aerialKeys()[0], gks = groundKeys();
  const gMax = gks.length ? Math.max(...gks.map(nlosVis).filter(v => v !== null)) : null;
  const pbr = dig(G, 'gate_3', 'aerial_multimaterial_distinguishability', 'pbr_2k_asset_baseline') || {};
  const sb = dig(G, 'gate_5', 'max_calibration_err');
  const net = dig(G, 'gate_4', 'net_team_gain_after_scout_probe_s');
  const steps = [
    { icon: ICON.uav, t: '空中鸟瞰分区与补盲', who: 'DJI M350 RTK（H30T 可见光/热红外 + L2 激光雷达）', what: '高空俯视区分干沥青、湿石板、软泥土、草边、水泥五类真实材质，看清地面被货箱挡住的盲区与绕行通道。', ev: `目标区可见：无人机 <b>${fp(nlosVis(ak), 0)}</b> vs 地面最高 <b>${gMax === null ? '—' : fp(gMax, 0)}</b>；5 材质最小 ΔE <b>${f(pbr.min_pairwise_delta_e, 1)}</b>`, href: '#q1' },
    { icon: ICON.probe, t: '前哨轻碰一次（k = 1）', who: '前哨：SC2I 全向 AGV（亦支持 Go2）', what: `在独立试探区执行一次有界试探（${dur === null ? '—' : f(dur, 1)} s：前进 → 驻留 → 后退），实测轮端扭矩与滑移，锚定精确物理参数。`, ev: `三种机制最难区分一对条件信噪比仍达 <b>${f(minSnr(), 1, '×')}</b>`, href: '#q2' },
    { icon: ICON.infer, t: '区域扩散与贝叶斯推断', who: '冻结估计器 + 空间材质边界概率更新', what: '结合无人机看到的连续材质区域或接缝，把试探结果扩散到目标区，并给出校准后的同质概率。', ev: `概率最大校准偏差 <b>${f(sb, 3)}</b>；跨引擎 PGS 准确率 <b>${fp(dig(G, 'gate_5', 'cross_engine_transfer_acc'), 0)}</b>`, href: '#q7' },
    { icon: ICON.decide, t: '异构队友零试探决策（k = 0）', who: '接收端：Go2 四足 / 全向 AGV / 天工 2.0 人形', what: '队友直接根据自身形态选 {额定直行、降速/调步态、刚性绕行}，避免不必要试探与摔倒陷车风险。', ev: `计入试探耗时后留出团队净收益 <b>${fs(net, 3, ' s/局')}</b>`, href: '#q4' },
  ];
  el('flow').innerHTML = steps.map((s, i) => `<div class="step">${s.icon}<span class="n">${i + 1}</span><h4>${esc(s.t)}</h4><div class="who">${esc(s.who)}</div><p class="what">${esc(s.what)}</p><div class="ev">${s.ev}</div><a class="go" href="${s.href}">查看证据 →</a></div>`).join('');
}

/* ------------------------------------------------------------------ 4. robots */
function renderRobots() {
  const g1 = G.gate_1 || {};
  const wm = dig(G, 'gate_3', 'weather_multimodal') || {};
  const scoutN = Object.keys(dig(D, 'scout', 'series') || {}).length;
  const ak = aerialKeys()[0];
  const gk = (re) => groundKeys().find(k => re.test(k));
  const nl = k => (k ? fp(nlosVis(k), 0) : '—');
  const tkEmb = dig(RTX, 'summary', 'tiangong_usd_embodiment') || '官方 TienKung-Lab 20-DoF tienkung2_lite（详看下方说明）';
  const cards = [
    { cls: 'uav', role: '空中全局观测端 · 现有', name: 'DJI M350 RTK', hw: '挂载禅思 H30T（可见光 + 热红外）与禅思 L2 激光雷达', sim: '俯视 RGB（1280×720）、LWIR 热红外（640×512）、机载 LiDAR 点云；3D 模型已合入场景', facts: [['对目标区可见比例', nl(ak)], ['晴天 LiDAR 点数', f(wm.lidar_points_clear, 0)], ['浓雾 LiDAR 保留', fp(wm.lidar_fog_retention_ratio, 0)]] },
    { cls: 'go2', role: '四足前哨 / 接收端 · 拟采购', name: 'Unitree Go2 EDU', hw: '12 关节编码器、4 足端接触、IMU；前置 RGB-D + L1 激光雷达', sim: '官方 Menagerie 16 个 3D 网格（MuJoCo EGL）+ 官方 go2.usd（Isaac Sim）', facts: [['平地 20 s 行走摔倒', `${f(g1.go2_edu_falls, 0)} / ${f(g1.go2_edu_mujoco_trials, 0)} 次`], ['平均步速', f(g1.go2_edu_mean_vx_mps, 3, ' m/s')], ['步频', f(g1.go2_edu_mean_cadence_hz, 2, ' Hz')], ['决策点目标区可见', nl(gk(/go2/i))]] },
    { cls: 'agv', role: '轮式前哨 / 接收端 · 现有 ×2', name: 'SC2I 4WD4WS 全向 AGV', hw: '4 转向 + 4 驱动轮、轮速/电流反馈、IMU；32 线 LiDAR + 77 GHz 4D 雷达', sim: '工业多部件 3D 模型（LiDAR 桅杆/减震支柱/1:1 圆柱胎），完整 55.0 kg 四驱四转动力学', facts: [['前哨试探条件数', scoutN ? `${scoutN} 种` : '—'], ['试探最大前进距离', f(g1.agv_4wd4ws_probe_max_x_m, 2, ' m')], ['浓雾 4D 雷达保留', fp(wm.radar_4d_fog_retention_ratio, 0)], ['决策点目标区可见', nl(gk(/agv/i))]] },
    { cls: 'tk', role: '人形高风险接收端 · 现有', name: '天工 2.0 Pro（目标真机）', hw: '全身关节编码器、躯干 IMU、足底接触；头部 RGB-D', sim: `实际仿真模型：${tkEmb}；策略为 TienKung-Lab walk.pt（200 Hz 物理 / 50 Hz 策略）`, facts: [['平地 20 s 行走摔倒', `${f(g1.tiangong_falls, 0)} / ${f(g1.tiangong_trials, 0)} 次`], ['平均步速', f(g1.tiangong_mean_vx_mps, 3, ' m/s')], ['步频', f(g1.tiangong_mean_cadence_hz, 2, ' Hz')], ['加入 AGV 后逐位一致', boolTxt(g1.bit_for_bit_agv_coexistence_pass)]], note: g1.embodiment_disclosure },
  ];
  el('robots').innerHTML = cards.map(c => `<div class="card robot ${c.cls}"><div class="role">${esc(c.role)}</div><h3>${esc(c.name)}</h3><div class="hw">${esc(c.hw)}</div>
    <div class="small" style="margin-bottom:8px"><b>仿真建模：</b>${esc(c.sim)}</div>
    <ul class="facts">${c.facts.map(([a, b]) => `<li><span>${esc(a)}</span><span>${esc(b)}</span></li>`).join('')}</ul>
    ${c.note ? `<details class="note"><summary style="color:var(--warn)">⚠ 建模范围说明（点击展开）</summary><div style="margin-top:6px">${esc(c.note)}</div></details>` : ''}</div>`).join('') + `<div style="grid-column:1/-1">${srcNote('metrics.json → gates.gate_1', 'gates.gate_3.nlos_occlusion / weather_multimodal', 'scout_telemetry.parquet')}</div>`;
}

/* ------------------------------------------------------------------ 5. mechanisms */
function renderMechs() {
  const curves = dig(G, 'gate_4', 'curves') || {};
  const rev = dig(G, 'gate_4', 'reversals') || {};
  const g2 = G.gate_2 || {};
  const defs = [
    { reg: 'friction', scene: `干沥青（高摩擦）↔ 湿石板（低摩擦）等不同材质路段；鸟瞰可识别材质边界，但精确摩擦系数仍需接触试探锚定。${num(PHYS().wet_stone_mu) !== null ? `3D 回放场景统一使用 干沥青 μ=${f(PHYS().dry_asphalt_mu, 2)} / 湿石板 μ=${f(PHYS().wet_stone_mu, 2)}（MuJoCo 接触优先级 ${esc(PHYS().terrain_priority)}，运行时实测接触摩擦核验）。` : ''}`, why: '摩擦低时轮式 AGV 易打滑、人形易摔倒，需切刚性干沥青绕行；四足相对耐滑。', probe: g2.scout_probe_summary, pk: 'shear_plateau_torque_mean_nm', snr: dig(g2, 'snr', 'friction_snr') },
    { reg: 'deformable_damping', scene: '室外泥土区（Poly Haven brown_mud_02 贴图）；内部采用 Chrono 10.0.0 SCM 标定的 5 级真实土壤沉陷与车辙力学。', why: '软土会让轮/爪/足产生截然不同的沉陷与推行阻力，并留下永久车辙。', probe: g2.soil_probe_summary, pk: 'forward_mean_torque_nm', extra: 'max_rut_mm', elbl: '车辙', snr: dig(g2, 'snr', 'soil_snr') },
    { reg: 'sliding_tote', scene: '通道中的阻路货箱（纸箱 / 工业箱）；箱内货物配重（3–15 kg）、偏心（±5 cm）与底面阻力单靠视觉难以直接读数。', why: '轻箱可直接推开，重箱或偏心箱推开代价陡增甚至引起打转，应改选绕行。', probe: g2.tote_probe_summary, pk: 'forward_mean_torque_nm', extra: 'tote_disp_m', elbl: '箱体位移', snr: dig(g2, 'snr', 'tote_snr') },
  ];
  el('mechs').innerHTML = defs.map(d => {
    const c = curves[d.reg] || {};
    const xs = Array.isArray(c.x) ? c.x : [];
    const grid = xs.map((x, i) => `<span class="chip">${xLabel(d.reg, x, i).replace('<br>', ' ')}</span>`).join('') || '—';
    const probe = d.probe && typeof d.probe === 'object' ? Object.entries(d.probe).map(([k, v]) => `<span class="chip">${esc(condLabel(k))}：${f(dig(v, d.pk), 2, ' N·m')}${d.extra ? ` · ${d.elbl} ${f(dig(v, d.extra), d.extra.endsWith('_mm') ? 1 : 2, d.extra.endsWith('_mm') ? ' mm' : ' m')}` : ''}</span>`).join('') : '—';
    const rv = rev[d.reg] || {};
    const revTxt = Object.keys(rv).length ? Object.entries(rv).map(([r, v]) => `<span class="chip" style="color:${v ? 'var(--ok)' : 'var(--muted)'}">${esc(rname(r))}：${v ? '会反转' : '不反转'}</span>`).join('') : '—';
    return `<div class="card mech"><h3>${esc(regfull(d.reg))}</h3>
      <div class="row"><div class="k">现实对应</div><div>${esc(d.scene)}</div></div>
      <div class="row"><div class="k">参数网格</div><div>${grid}<div class="tiny muted">${esc(c.x_axis_label || '')}</div></div></div>
      <div class="row"><div class="k">为何重要</div><div>${esc(d.why)}</div></div>
      <div class="row"><div class="k">试探测到</div><div>${probe}<div class="tiny muted">最小成对信噪比 ${f(d.snr, 1, '×')}</div></div></div>
      <div class="row"><div class="k">动作反转</div><div>${revTxt}<div class="tiny muted">"会反转"= 随参数变化，该机器人最优策略发生切换</div></div></div>
    </div>`;
  }).join('') + `<div style="grid-column:1/-1">${srcNote('metrics.json → gates.gate_4.curves / reversals', 'gates.gate_2.*_probe_summary / snr')}</div>`;
}

/* ------------------------------------------------------------------ 6. Q1-Q8 evidence */
function qHead(n, title, ans, st) { return `<div class="q-head"><span class="qn">Q${n}</span><div><h3>${title}</h3><div class="ans">${ans}</div></div><div class="st">${st ? pill(st.cls, st.txt) : ''}</div></div>`; }

/* Q1: Multi-material aerial distinguishability */
function renderQ1() {
  const mm = dig(G, 'gate_3', 'aerial_multimaterial_distinguishability') || {};
  const pbr = mm.pbr_2k_asset_baseline || {};
  const rtxM = mm.rtx_aerial_metrics || {};
  const rtxErr = typeof rtxM.error === 'string' && rtxM.error.trim() ? rtxM.error.trim() : null;
  const hasRtxM = mm.rtx_rendered === true && typeof rtxM === 'object' && Object.keys(rtxM).length > 0 && num(rtxM.min_pairwise_delta_e) !== null;
  const rtxFailed = (mm.rtx_rendered === true && (rtxM.distinguishable_pass === false || rtxErr !== null)) || rtxErr !== null;
  const perMat = (hasRtxM && rtxM.per_material) ? rtxM.per_material : (pbr.per_material || {});
  const pw = (hasRtxM && rtxM.pairwise_delta_e_lab) ? rtxM.pairwise_delta_e_lab : (pbr.pairwise_delta_e_lab || {});
  const mats = Object.keys(perMat);
  const swatches = A.pbr_swatches || {};
  const pbrOk = pbr.passed === true;
  const pThr = { de: pbrThr('min_pairwise_delta_e'), mean: pbrThr('mean_pairwise_delta_e'), grad: pbrThr('min_texture_grad_rms') };
  const rThr = { de: rtxThr('min_pairwise_delta_e'), mean: rtxThr('mean_pairwise_delta_e'), grad: rtxThr('min_texture_grad_rms'), acc: rtxThr('within_image_loo_5class_block_acc') };
  const rtxPass = hasRtxM ? rtxM.distinguishable_pass : null;
  const pbrLine = `五类 Poly Haven CC0 2K PBR 地面贴图（SHA-256 校验：${boolTxt(pbr.all_sha256_verified, '一致', '未通过')}）任意两类最小 ${term('deltae', 'ΔE')} = ${f(pbr.min_pairwise_delta_e, 2)}（阈值 ${thrTxt(pThr.de)}），平均 ΔE = ${f(pbr.mean_pairwise_delta_e, 2)}（阈值 ${thrTxt(pThr.mean)}），最小纹理梯度 RMS = ${f(pbr.min_texture_grad_rms, 2)}（阈值 ${thrTxt(pThr.grad)}）`;
  const rtxLine = `Isaac Sim 4.5.0 Full-RTX 鸟瞰像素：最小 ΔE = ${f(rtxM.min_pairwise_delta_e, 2)}（阈值 ${thrTxt(rThr.de)}），5 类留一块分类精度 ${fp(rtxM.within_image_loo_5class_block_acc)}（阈值 ${rThr.acc === null ? '未记录' : '≥ ' + fp(rThr.acc, 0)}）`;
  let st, ans;
  if (rtxFailed) {
    st = { cls: 'err', txt: 'RTX 鸟瞰未达标' };
    const rtxFailDetail = rtxErr ? `RTX 鸟瞰评估报错：<code>${esc(rtxErr)}</code>` : rtxLine;
    ans = `<b>未通过：Isaac RTX 鸟瞰实拍像素中材质区分度核验失败。</b>${rtxFailDetail}。（材质资产层：${pbrLine}。）需排查 RTX 渲染/光照/地形贴图映射后重新运行。`;
  } else if (rtxPass === true) {
    st = { cls: 'ok', txt: 'RTX + PBR 均达标' };
    ans = `<b>是的。</b>${pbrLine}；${rtxLine}，全部达到阈值。`;
  } else if (pbrOk) {
    st = { cls: 'warn', txt: '2K PBR 达标 · RTX 待 GPU' };
    ans = `<b>材质资产层已验证清晰可分，Isaac RTX 像素层待 GPU 复核。</b>${pbrLine}；鸟瞰视角下不同地形天然可区分，视觉分割具有真实意义。`;
  } else if (pbr.passed === false) {
    st = { cls: 'err', txt: 'PBR 未达标' };
    ans = `<b>未通过：材质资产层区分度未达到阈值。</b>${pbrLine}。`;
  } else {
    st = { cls: 'na', txt: '无数据' };
    ans = '<b>无数据。</b>metrics.json 中缺少多材质区分度结果。';
  }

  const swHtml = mats.map(k => {
    const m = perMat[k] || {};
    const swFile = swatches[k];
    const swUrl = swFile ? assetUrl(swFile) : null;
    const rgb = Array.isArray(m.mean_rgb) ? `rgb(${m.mean_rgb.map(x => Math.round(x)).join(',')})` : '#cbd5e1';
    const res = Array.isArray(m.resolution_wh) && m.resolution_wh.length === 2 ? `${f(m.resolution_wh[0], 0)}×${f(m.resolution_wh[1], 0)}` : '';
    return `<div class="swatch">${swUrl ? `<img src="${esc(swUrl)}" alt="${esc(matname(k))}" />` : `<div class="sw-color" style="background:${rgb}"></div>`}
      <div class="sw-body"><b>${esc(matname(k))}</b>
      <div class="muted">${esc(k)}${res ? ` · ${esc(res)}` : ''}</div>
      <div>纹理梯度 RMS：<b>${f(m.texture_grad_rms, 2)}</b></div>
      <div class="tiny muted">均值 RGB (${Array.isArray(m.mean_rgb) ? m.mean_rgb.map(v => f(v, 0)).join(', ') : '—'})</div></div></div>`;
  }).join('');

  const rtxAe = rtxRgbFile('aerial_rgb_clear.png');
  const eglAe = dig(R3D, 'scene_stills', 'aerial_topdown', 'staged') ? dig(R3D, 'scene_stills', 'aerial_topdown', 'file') : null;
  const aeName = (rtxAe && assetUrl(rtxAe)) ? rtxAe : (eglAe && assetUrl(eglAe) ? eglAe : null);
  const aeUrl = aeName ? assetUrl(aeName) : null;

  el('q1').innerHTML = qHead(1, '五类真实地面材质在鸟瞰视角下是否清晰可分？', ans, st) +
    (mats.length ? `<div class="swatch-grid">${swHtml}</div>` : '') +
    `<div class="grid g2">
      <div><div class="plot" id="q1heat"></div></div>
      <div>${aeUrl ? `<figure><img src="${esc(aeUrl)}" alt="鸟瞰多材质实拍" /><figcaption><span>鸟瞰视角下五类材质分区实拍</span>${provTagFor(aeName)}</figcaption></figure>` : emptyBox('鸟瞰图缺失')}
      <div class="hint"><b>怎么读：</b>上方是五类真实 Poly Haven CC0 2K 地面贴图的实际样本；左图是五类材质两两之间的 CIE Lab 色差 ΔE 矩阵（数值越高、颜色越深，代表鸟瞰视觉越容易区分）。干沥青、湿石板、软泥土、草边和室内水泥在视觉上各具真实纹理特征，使鸟瞰区域分割具有直接的物理与几何意义。</div></div>
    </div>` + srcNote('metrics.json → gates.gate_3.aerial_multimaterial_distinguishability', 'assets/realistic_assets_manifest.json', aeName ? `assets/${aeName}` : 'replays_3d/scene_aerial_3d_egl.png');

  if (mats.length) {
    const z = mats.map(r => mats.map(c => {
      if (r === c) return 0;
      const v = num(pw[`${r}__vs__${c}`]) ?? num(pw[`${c}__vs__${r}`]);
      return v;
    }));
    const txt = z.map(row => row.map(v => (v === null ? '—' : v === 0 ? '0' : v.toFixed(1))));
    plot('q1heat', [{
      type: 'heatmap', x: mats.map(matname), y: mats.map(matname), z, text: txt, texttemplate: '%{text}',
      colorscale: [[0, '#f8fafc'], [0.25, '#c7d2fe'], [0.6, '#6366f1'], [1, '#1e1b4b']],
      colorbar: { title: 'ΔE', thickness: 12 }, hovertemplate: '%{y} vs %{x}<br>CIE Lab ΔE = %{z:.2f}<extra></extra>',
    }], { title: { text: `五类地面材质两两色差矩阵 ΔE（${hasRtxM ? 'Isaac RTX 鸟瞰像素' : '2K PBR 漫反射贴图基线'}）`, font: { size: 13 } }, margin: { l: 120, r: 24, t: 36, b: 80 }, yaxis: { autorange: 'reversed' } });
  } else {
    el('q1heat').innerHTML = emptyBox('多材质色差数据缺失');
  }
}

/* Q2: Scout probe separability */
function renderQ2() {
  const series = dig(D, 'scout', 'series') || {};
  const regs = [...new Set(Object.values(series).map(s => s.regime))];
  const snr = dig(G, 'gate_2', 'snr') || {};
  const ms = minSnr();
  el('q2').innerHTML = qHead(2, '前哨只碰一次，能分辨出精确的隐藏物理参数吗？', `<b>${ms === null ? '无数据。' : ms > 5 ? '能。' : '区分度不足。'}</b>即使鸟瞰识别出"这是湿石板"或"这是泥土"，精确的摩擦系数、沉陷刚度或货箱配重仍需接触测量。AGV 执行 ${f(dig(D, 'scout', 'duration_s'), 1)} s 有界试探后，不同物理参数下的轮端扭矩曲线明显分离；三种机制最难区分一对条件的 ${term('snr', '信噪比')} 仍达 ${f(ms, 1, '×')}（要求 > 5×）。`, ms === null ? { cls: 'na', txt: '无数据' } : (ms > 5 ? { cls: 'ok', txt: '可区分' } : { cls: 'err', txt: '不足' })) +
  (regs.length ? `<div class="ctrl"><label>物理机制</label><div class="seg" id="q2seg">${regs.map((r, i) => `<button data-r="${esc(r)}" class="${i === 0 ? 'on' : ''}">${esc(regname(r))}</button>`).join('')}</div></div>
  <div class="grid g2"><div class="plot" id="q2plot"></div><div class="plot" id="q2snr"></div></div>
  <div class="hint"><b>怎么读：</b>左图每条曲线是一种隐藏物理条件下的轮端地面反力矩（底色：<span style="color:#2563eb">前进</span> / 驻留 / <span style="color:#d97706">后退</span>，按指令速度划分）。右图为每一对条件之间的信噪比，红虚线为 5× 验收线。</div>` : emptyBox('scout_telemetry.parquet 缺失或为空')) + srcNote('scout_telemetry.parquet', 'metrics.json → gates.gate_2.snr');
  if (!regs.length) return;
  const snrKey = r => (/fric/.test(r) ? 'pairwise_friction_snr' : /tote/.test(r) ? 'pairwise_tote_snr' : 'pairwise_soil_snr');
  const pal = ['#2563eb', '#f59e0b', '#dc2626', '#10b981', '#7c3aed'];
  const draw = (reg) => {
    const ents = Object.entries(series).filter(([, s]) => s.regime === reg).sort((a, b) => a[0].localeCompare(b[0], undefined, { numeric: true }));
    const shapes = [];
    if (ents.length && Array.isArray(ents[0][1].v_cmd)) {
      const t = ents[0][1].t, v = ents[0][1].v_cmd;
      let s0 = 0;
      const ph = x => (x > 0.05 ? 1 : x < -0.05 ? -1 : 0);
      for (let i = 1; i <= t.length; i++) {
        if (i === t.length || ph(v[i]) !== ph(v[s0])) {
          const p = ph(v[s0]);
          shapes.push({ type: 'rect', xref: 'x', yref: 'paper', x0: t[s0], x1: t[Math.min(i, t.length - 1)], y0: 0, y1: 1, fillcolor: p > 0 ? 'rgba(37,99,235,.06)' : p < 0 ? 'rgba(217,119,6,.07)' : 'rgba(100,116,139,.07)', line: { width: 0 }, layer: 'below' });
          s0 = i;
        }
      }
    }
    plot('q2plot', ents.map(([k, s], i) => ({ x: s.t, y: s.torque, mode: 'lines', name: condLabel(k), line: { width: 2.4, color: pal[i % pal.length] } })),
      { title: { text: `试探遥测：轮端地面扭矩（${esc(regname(reg))}）`, font: { size: 13 } }, xaxis: { title: '时间 (s)' }, yaxis: { title: '扭矩 (N·m)' }, shapes });
    const pw = snr[snrKey(reg)] || {};
    const pk = Object.keys(pw);
    plot('q2snr', [{ type: 'bar', orientation: 'h', y: pk.map(k => k.split('__vs__').map(condLabel).join(' vs ')), x: pk.map(k => num(pw[k])), marker: { color: pk.map(k => (num(pw[k]) > 5 ? '#059669' : '#dc2626')) }, text: pk.map(k => f(pw[k], 1, '×')), textposition: 'outside', cliponaxis: false }],
      { title: { text: '两两信噪比', font: { size: 13 } }, margin: { l: 195, r: 52, t: 36, b: 40 }, xaxis: { title: 'SNR (×)', range: [0, Math.max(6, ...pk.map(k => num(pw[k]) || 0)) * 1.22] }, showlegend: false,
        shapes: [{ type: 'line', yref: 'paper', y0: 0, y1: 1, x0: 5, x1: 5, line: { color: '#dc2626', dash: 'dash', width: 2 } }] });
  };
  draw(regs[0]);
  el('q2seg').querySelectorAll('button').forEach(b => b.addEventListener('click', () => { el('q2seg').querySelectorAll('button').forEach(x => x.classList.remove('on')); b.classList.add('on'); draw(b.dataset.r); }));
}

/* Q3: Calibration */
function renderQ3() {
  const g2 = G.gate_2 || {};
  const c = g2.chrono_scm || {};
  const cc = g2.calibration_curves || {};
  const pa = g2.panel_class_A || {}, pb = g2.panel_class_B || {};
  const px = RTX.physx_panel_scalars || {};
  const hasPx = cc.physx_stepped === true && ['static_sinkage_A_mm', 'static_sinkage_B_mm'].some(k => num(px[k]) !== null);
  const sOk = num(c.max_rel_err_pct) !== null && num(c.max_rel_err_pct) < 10;
  const tOk = num(c.max_tau_rel_err_pct) !== null && num(c.max_tau_rel_err_pct) < 15;
  const hoS = num(c.heldout_static_max_err_pct), hoT = num(c.heldout_tau_max_err_pct);
  const hoOk = hoS !== null && hoT !== null ? (hoS < 10 && hoT < 15) : null;
  const chronoOk = c.chrono_pass === true || (c.chrono_pass === undefined && c.available === true && sOk && tOk && hoOk !== false);
  const g2St = stOf(g2.status);
  const shearKeys = Object.keys(c).filter(k => /shear/i.test(k) && (num(c[k]) !== null || typeof c[k] === 'boolean'));
  const pxNote = cc.physx_stepped === true
    ? '<div class="small muted" style="margin-top:6px">Isaac PhysX 标定板曲线已纳入本次验收（physx_stepped = true），图中虚线为 PhysX 实测曲线。</div>'
    : cc.physx_stepped === false
      ? '<div class="note">Isaac PhysX 标定板未通过或未步进（physx_stepped = false），当前图仅含 MuJoCo 与解析参考。</div>'
      : `<div class="note">Isaac PhysX 标定板暂待 GPU 余量（physx_stepped = null${cc.physx_panel_status || g2.physx_panel_status ? '；状态：' + esc(cc.physx_panel_status || g2.physx_panel_status) : ''}），当前图展示 MuJoCo 与解析参考。</div>`;

  el('q3').innerHTML = qHead(3, '仿真里的物理数值有没有标定依据？', `<b>${chronoOk ? 'CPU 侧（Chrono + MuJoCo）已严格标定。' : (c.available === undefined ? '无数据。' : '标定未完成或超差。')}</b>软土由 ${esc(c.engine || 'Project Chrono SCM')} 离线标定，实时代理模型静沉最大误差 ${f(c.max_rel_err_pct, 2, '%')}（要求 < 10%）、恢复时间最大误差 ${f(c.max_tau_rel_err_pct, 2, '%')}（要求 < 15%）；留出载荷（200 N / 600 N）静沉 ${f(hoS, 2, '%')} / 恢复 ${f(hoT, 2, '%')}${hoOk === true ? '，全部达标' : hoOk === false ? '，<b>未达标</b>' : ''}${shearKeys.length ? '；' + shearKeys.map(k => `${esc(flabel(k))}：${typeof c[k] === 'boolean' ? boolTxt(c[k]) : f(c[k], 2)}`).join('，') : ''}。弹簧-阻尼标定板在 MuJoCo${hasPx ? ' 与 Isaac PhysX' : ''} 中复现了目标沉陷与恢复时间。`, g2St) +
  `<div class="grid g2">
    <div><div class="plot" id="q3panel"></div>
      <table class="t small" style="margin-top:6px"><tr><th>标定板</th><th>目标沉陷</th><th>MuJoCo</th>${hasPx ? '<th>Isaac PhysX</th>' : ''}<th>目标恢复时间</th><th>MuJoCo</th>${hasPx ? '<th>Isaac PhysX</th>' : ''}</tr>
      ${[['A 档（低阻尼）', pa, 'A'], ['B 档（高阻尼）', pb, 'B']].map(([n, p, K]) => `<tr><td>${n}</td><td>${f(p.target_sinkage_mm, 1, ' mm')}</td><td>${f(p.mujoco_sinkage_mm, 3, ' mm')} <span class="muted">(${f(p.sinkage_err_pct, 2, '%')})</span></td>${hasPx ? `<td>${f(px['static_sinkage_' + K + '_mm'], 3, ' mm')} <span class="muted">(${f(px['sinkage_err_' + K + '_pct'], 2, '%')})</span></td>` : ''}<td>${f(p.target_tau_ms, 0, ' ms')}</td><td>${f(p.mujoco_tau_ms, 0, ' ms')} <span class="muted">(${f(p.tau_err_pct, 2, '%')})</span></td>${hasPx ? `<td>${f(px['recovery_tau_' + K + '_ms'], 1, ' ms')} <span class="muted">(${f(px['tau_err_' + K + '_pct'], 2, '%')})</span></td>` : ''}</tr>`).join('')}</table>
      ${pxNote}
      ${c.calibration_scope_disclosure ? `<details style="margin-top:8px"><summary>Chrono 标定范围说明（calibration_scope_disclosure）</summary><div class="small muted mono" style="margin-top:6px;white-space:pre-wrap;word-break:break-word">${esc(typeof c.calibration_scope_disclosure === 'string' ? c.calibration_scope_disclosure : JSON.stringify(c.calibration_scope_disclosure, null, 2))}</div></details>` : ''}
    </div>
    <div><div class="ctrl"><div class="seg" id="q3seg"><button class="on" data-m="sink">不同脚型的沉陷</button><button data-m="par">代理模型 vs Chrono</button></div></div><div class="plot" id="q3chrono" style="height:310px"></div></div>
  </div>
  <div class="hint"><b>怎么读：</b>左图：0→400 N 加载后释放，实线（MuJoCo）应紧贴虚线（解析参考）。右图"不同脚型的沉陷"：同一块软土上，Go2 小足垫、AGV 轮子、人形足底下沉差异悬殊，这正是"不同机器人面对同一块地应做不同选择"的物理根源。</div>` + srcNote('metrics.json → gates.gate_2.calibration_curves / panel_class_A/B / chrono_scm');

  const tr = [];
  if (Array.isArray(cc.t_s)) {
    [['mujoco_A_mm', 'MuJoCo · A 档', '#2563eb', 'solid'], ['analytic_A_mm', '解析参考 · A 档', '#93c5fd', 'dot'], ['mujoco_B_mm', 'MuJoCo · B 档', '#db2777', 'solid'], ['analytic_B_mm', '解析参考 · B 档', '#f9a8d4', 'dot']].forEach(([k, n, col, dash]) => { if (Array.isArray(cc[k])) tr.push({ x: cc.t_s, y: cc[k], mode: 'lines', name: n, line: { color: col, dash, width: dash === 'solid' ? 2.6 : 2 } }); });
    if (cc.physx_stepped === true && Array.isArray(cc.physx_t_s)) [['physx_A_mm', 'Isaac PhysX · A 档', '#059669'], ['physx_B_mm', 'Isaac PhysX · B 档', '#d97706']].forEach(([k, n, col]) => { if (Array.isArray(cc[k])) tr.push({ x: cc.physx_t_s, y: cc[k], mode: 'lines', name: n, line: { color: col, dash: 'dash' } }); });
  }
  if (tr.length) plot('q3panel', tr, { title: { text: '标定板 0→400 N 加载与卸载恢复', font: { size: 13 } }, xaxis: { title: '时间 (s)' }, yaxis: { title: '下沉量 (mm)' } }); else el('q3panel').innerHTML = emptyBox('标定曲线缺失');
  const profs = c.profiles || {};
  const soils = Object.keys(profs);
  const fps = [...new Set(soils.flatMap(s => Object.keys(profs[s] || {})))];
  const FP = { agv_wheel: ['AGV 轮子', '#d97706'], go2_paw: ['Go2 足垫', '#0284c7'], humanoid_foot: ['人形足底', '#7c3aed'] };
  const drawC = (m) => {
    if (!soils.length) { el('q3chrono').innerHTML = emptyBox('Chrono 标定数据缺失'); return; }
    if (m === 'sink') {
      plot('q3chrono', fps.map(fp => ({ type: 'bar', name: (FP[fp] || [fp])[0], marker: { color: (FP[fp] || [0, '#64748b'])[1] }, x: soils.map(soilname), y: soils.map(s => { const v = num(dig(profs, s, fp, 'sinkage_400n_chrono_m')); return v === null ? null : v * 1000; }) })),
        { barmode: 'group', title: { text: `400 N 下的平衡沉陷（${esc(c.engine || 'Chrono')}）`, font: { size: 13 } }, yaxis: { title: '沉陷 (mm)' } });
    } else {
      const pts = fps.map(fp => ({ mode: 'markers', name: (FP[fp] || [fp])[0], marker: { size: 10, color: (FP[fp] || [0, '#64748b'])[1] }, x: soils.map(s => { const v = num(dig(profs, s, fp, 'sinkage_400n_chrono_m')); return v === null ? null : v * 1000; }), y: soils.map(s => { const v = num(dig(profs, s, fp, 'sinkage_400n_surrogate_m')); return v === null ? null : v * 1000; }), text: soils.map(soilname), hovertemplate: '%{text}<br>Chrono %{x:.2f} mm<br>代理 %{y:.2f} mm<extra></extra>' }));
      const all = pts.flatMap(p => p.x.concat(p.y)).filter(v => v !== null);
      const mx = all.length ? Math.max(...all) * 1.08 : 1;
      pts.push({ mode: 'lines', x: [0, mx], y: [0, mx], name: '完全一致', line: { color: '#94a3b8', dash: 'dash' } });
      plot('q3chrono', pts, { title: { text: '代理模型 vs Chrono 标定（400 N 沉陷）', font: { size: 13 } }, xaxis: { title: 'Chrono 沉陷 (mm)' }, yaxis: { title: '仿真代理模型沉陷 (mm)' } });
    }
  };
  drawC('sink');
  el('q3seg').querySelectorAll('button').forEach(b => b.addEventListener('click', () => { el('q3seg').querySelectorAll('button').forEach(x => x.classList.remove('on')); b.classList.add('on'); drawC(b.dataset.m); }));
}

/* Q4: Decision reversal & cross-morphology divergence */
function renderQ4() {
  const g4 = G.gate_4 || {};
  const curves = g4.curves || {};
  const regs = Object.keys(curves);
  const dv = divCount(), rv = revCount();
  const net = num(g4.net_team_gain_after_scout_probe_s);
  el('q4').innerHTML = qHead(4, '★ 不同形态的机器人，面对同一块地，真的该做不同选择吗？（核心现象）', `<b>${dv.n > 0 ? '是的。' : '本次未观察到。'}</b>在 ${dv.n}/${dv.total} 种机制中都出现了"同一块地、不同机器人最优动作不同"的稳定区间；${rv.n}/${rv.total} 个(机器人×机制)的最优策略会随物理参数反转。接收端盲选平均代价 ${f(g4.blind_mean_cost_s, 3, ' s')}，结合前哨试探结果后降至 ${f(g4.estimated_k1_mean_cost_s, 3, ' s')}，计入试探耗时后团队净收益 ${fs(net, 3, ' s/局')}${g4.heldout_out_of_sample_verified === true ? `（在 ${f(g4.heldout_episodes_evaluated, 0)} 局留出扰动场景、${f(g4.heldout_recipient_rollouts_executed, 0)} 次接收端仿真上评估）` : ''}。`, stOf(g4.status)) +
  (regs.length ? `<div class="ctrl"><label>机制</label><div class="seg" id="q4seg">${regs.map((r, i) => `<button data-r="${esc(r)}" class="${i === 0 ? 'on' : ''}">${esc(regname(r))}</button>`).join('')}</div></div>
  <div id="q4grid"></div>
  <div class="legend"><span><i style="background:var(--a-nom)"></i>${aname('direct_nominal')}</span><span><i style="background:var(--a-slow)"></i>${aname('direct_slow')}</span><span><i style="background:var(--a-byp)"></i>${aname('rigid_bypass')}</span><span><i style="background:#fff;border:1.5px dashed #94a3b8"></i>不试探时的固定选择（盲选）</span><span>↻ = 试探后改变决策</span><span><i style="background:#e0e7ff"></i>异构异策区间</span></div>
  <p class="small" id="q4text" style="margin:10px 0 14px"></p>
  <div class="grid g2"><div><div class="ctrl"><label>代价曲线</label><div class="seg" id="q4rob"></div></div><div class="plot" id="q4cost"></div></div>
  <div><div class="ctrl"><label>实际仿真轨迹（俯视）</label></div><div class="plot" id="q4traj" style="height:340px"></div></div></div>
  <div class="hint"><b>怎么读：</b>上方格子每一行是一种接收端，每一列是一种物理参数取值。<b>同一列颜色不同</b> = 同一块地不同形态机器人该选不同动作；<b>同一行颜色变化</b> = 最优动作随参数反转。左下：三条代价曲线交叉处即反转点；右下：μ=${esc(dig(g4, 'representative_trajectories', 'scenario_mu'))} 场景下的实测仿真轨迹。</div>` : emptyBox('gate_4.curves 缺失')) + srcNote('metrics.json → gates.gate_4.curves / cross_morphology_divergence / tote_yaml_contract / representative_trajectories');
  if (!regs.length) return;
  let curReg = regs[0], curRob = null;
  const drawGrid = (reg) => {
    const c = curves[reg] || {};
    const xs = Array.isArray(c.x) ? c.x : [];
    const robots = Object.keys(c.robots || {});
    const blind = g4.prior_optimal_blind_actions || {};
    const div = dig(g4, 'cross_morphology_divergence', reg) || {};
    const dpts = Array.isArray(div.points) ? div.points.map(num) : [];
    const isDiv = x => dpts.some(p => p !== null && Math.abs(p - x) < 1e-6 * Math.max(1, Math.abs(x)));
    let h = `<div style="overflow:auto"><table class="dgrid"><tr><th class="rob">接收端</th><th>不试探时<br>固定选择</th>${xs.map((x, i) => `<th class="${isDiv(x) ? 'div' : ''}">${xLabel(reg, x, i)}${isDiv(x) ? '<br><span class="tiny">异策</span>' : ''}</th>`).join('')}</tr>`;
    robots.forEach(r => {
      const opt = dig(c, 'robots', r, 'optimal_action') || [];
      const b = blind[r];
      h += `<tr><td class="rob"><span style="color:${rcolor(r)}">●</span> ${esc(rname(r))}</td><td class="def">${esc(ashort(b))}</td>${xs.map((x, i) => { const a = opt[i]; const k = ACTION[a] ? a : 'unknown'; return `<td class="a-${k}" title="${esc(aname(a))}">${esc(ashort(a))}${b && a && a !== b ? '<span class="chg">↻</span>' : ''}</td>`; }).join('')}</tr>`;
    });
    h += `</table></div><div class="tiny muted">横轴：${esc(c.x_axis_label || '')}</div>`;
    el('q4grid').innerHTML = h;
    const rvs = dig(g4, 'reversals', reg) || {};
    const revR = Object.keys(rvs).filter(k => rvs[k] === true).map(rname);
    const rng = Array.isArray(div.range) && div.range.length === 2 ? `${f(div.range[0], reg === 'friction' ? 2 : 1)} – ${f(div.range[1], reg === 'friction' ? 2 : 1)}` : null;
    el('q4text').innerHTML = `在 <b>${esc(regname(reg))}</b> 下：${revR.length ? `<b>${esc(revR.join('、'))}</b> 的最优动作会随参数反转` : '没有机器人发生反转'}；${rng ? `在 <b>${esc(rng)}</b> 区间内存在异构异策（共 ${f(div.count, 0)} 个取值点）。` : '未发现异构异策区间。'}`;
    const seg = el('q4rob');
    if (!curRob || !robots.includes(curRob)) curRob = robots[0];
    seg.innerHTML = robots.map(r => `<button data-r="${esc(r)}" class="${r === curRob ? 'on' : ''}">${esc(rname(r))}</button>`).join('');
    seg.querySelectorAll('button').forEach(bt => bt.addEventListener('click', () => { seg.querySelectorAll('button').forEach(x => x.classList.remove('on')); bt.classList.add('on'); curRob = bt.dataset.r; drawCost(); }));
    drawCost();
  };
  const drawCost = () => {
    const c = curves[curReg] || {};
    const rc = dig(c, 'robots', curRob) || {};
    const div = dig(g4, 'cross_morphology_divergence', curReg) || {};
    const hov = Array.isArray(c.soil_names) ? c.soil_names.map(soilname) : null;
    const tr = ['direct_nominal', 'direct_slow', 'rigid_bypass'].filter(a => Array.isArray(rc[a])).map(a => ({ x: c.x, y: rc[a], mode: 'lines+markers', name: aname(a), line: { color: ACTION[a].color, width: 3, dash: a === 'rigid_bypass' ? 'dash' : 'solid' }, text: hov, hovertemplate: (hov ? '%{text}<br>' : '') + 'x=%{x}<br>代价 %{y:.2f} s<extra>' + aname(a) + '</extra>' }));
    const shapes = Array.isArray(div.range) && div.range.length === 2 ? [{ type: 'rect', xref: 'x', yref: 'paper', x0: div.range[0], x1: div.range[1], y0: 0, y1: 1, fillcolor: 'rgba(55,48,163,.08)', line: { width: 0 }, layer: 'below' }] : [];
    if (tr.length) plot('q4cost', tr, { title: { text: `${esc(rname(curRob))}：三种动作的总代价`, font: { size: 13 } }, xaxis: { title: c.x_axis_label || '' }, yaxis: { title: '总代价（秒等效，越低越好）' }, shapes });
    else el('q4cost').innerHTML = emptyBox('该机器人无代价曲线');
  };
  drawGrid(curReg);
  el('q4seg').querySelectorAll('button').forEach(b => b.addEventListener('click', () => { el('q4seg').querySelectorAll('button').forEach(x => x.classList.remove('on')); b.classList.add('on'); curReg = b.dataset.r; drawGrid(curReg); }));

  const ty = g4.tote_yaml_contract;
  if (ty && typeof ty === 'object') {
    const cells = Array.isArray(ty.factorial_cells) ? ty.factorial_cells : [];
    el('q4').insertAdjacentHTML('beforeend', `<details class="hint" style="margin-top:10px"><summary>配重箱质量曲线控制条件与 ${cells.length} 格析因子检查（${ty.factorial_subcheck_pass === true ? '✅ 通过' : ty.factorial_subcheck_pass === false ? '❌ 未通过' : '未记录'}）</summary>
      <div class="small" style="margin:6px 0">质量曲线固定偏心 com_y = ${f(ty.mass_curve_fixed_com_y_m, 2, ' m')}、底面摩擦 μ = ${f(ty.mass_curve_fixed_base_mu, 2)}，避免质量与偏心/摩擦混淆；配置取值：质量 ${esc((ty.mass_levels_kg || []).join(' / '))} kg，偏心 ${esc((ty.lateral_com_offset_m || []).join(' / '))} m，底面摩擦 ${esc((ty.base_friction_levels || []).join(' / '))}。</div>
      ${cells.length ? `<div style="overflow:auto"><table class="t small"><tr><th>质量</th><th>偏心 com_y</th><th>底面 μ</th><th>轻推后位移</th><th>轻推后偏航</th><th>AGV 直行</th><th>AGV 降速</th><th>AGV 绕行</th><th>AGV 最优动作</th></tr>${cells.map(c => `<tr><td>${f(c.mass_kg, 1, ' kg')}</td><td>${f(c.com_y_m, 2, ' m')}</td><td>${f(c.base_mu, 2)}</td><td>${f(c.post_nudge_disp_m, 3, ' m')}</td><td>${f(c.post_nudge_yaw_deg, 2, '°')}</td><td>${f(c.agv_direct_nominal_cost_s, 2, ' s')}</td><td>${f(c.agv_direct_slow_cost_s, 2, ' s')}</td><td>${f(c.agv_rigid_bypass_cost_s, 2, ' s')}</td><td><b style="color:${ACTION[c.agv_optimal_action] ? ACTION[c.agv_optimal_action].color : 'inherit'}">${esc(aname(c.agv_optimal_action))}</b></td></tr>`).join('')}</table></div>` : ''}
      <div class="src">数据来源：<code>metrics.json → gates.gate_4.tote_yaml_contract</code></div></details>`);
  }

  const rt = g4.representative_trajectories || {};
  const tt = [];
  Object.keys(rt).forEach(k => {
    if (!Array.isArray(rt[k])) return;
    const m = k.match(/^(go2_edu|sc2i_agv|tiangong2)_(direct_nominal|direct_slow|rigid_bypass)$/);
    const rob = m ? m[1] : k, act = m ? m[2] : '';
    const pts = rt[k].filter(p => Array.isArray(p) && p.length >= 3);
    tt.push({ x: pts.map(p => p[1]), y: pts.map(p => p[2]), mode: 'lines', name: `${rname(rob)} · ${ashort(act)}`, legendgroup: rob, line: { color: rcolor(rob), width: 2.5, dash: act === 'rigid_bypass' ? 'solid' : act === 'direct_slow' ? 'dot' : 'dash' } });
  });
  if (tt.length) plot('q4traj', tt, { title: { text: `μ = ${esc(rt.scenario_mu)} 场景实测轨迹（实线=绕行，虚线=直行，点线=降速）`, font: { size: 12 } }, xaxis: { title: 'x (m)' }, yaxis: { title: 'y (m)', scaleanchor: 'x' }, legend: { orientation: 'h', y: -0.28, font: { size: 11 } } });
  else el('q4traj').innerHTML = emptyBox('代表性轨迹缺失');
}

/* Q5: Aerial NLOS gain & multimodal weather complementarity */
function renderQ5() {
  const nl = dig(G, 'gate_3', 'nlos_occlusion') || {};
  const wm = dig(G, 'gate_3', 'weather_multimodal') || {};
  const keys = Object.keys(nl);
  const ak = aerialKeys(), gk = groundKeys();
  const aMax = ak.length ? Math.max(...ak.map(nlosVis).filter(v => v !== null)) : null;
  const gMax = gk.length ? Math.max(...gk.map(nlosVis).filter(v => v !== null)) : null;
  const ok = aMax !== null && gMax !== null && aMax > gMax;
  const hasRtxWx = ['clear', 'fog', 'rain_wet'].some(w => Boolean(assetUrl(rtxRgbFile(`aerial_rgb_${w}.png`))));
  const tr = RTX.thermal_range_c || [];

  const wxHtml = hasRtxWx
    ? `<h3 style="margin-top:14px">同一决策时刻、三种天气下的 Isaac Full-RTX 与 LWIR 热红外画面</h3>
       <div class="ctrl"><label>天气</label><div class="seg" id="q5w">${[['clear', '晴'], ['fog', '薄雾 (22 m)'], ['rain_wet', '雨后湿滑']].map(([w, n], i) => `<button data-w="${w}" class="${i === 0 ? 'on' : ''}">${n}</button>`).join('')}</div></div>
       <div class="grid g3" id="q5imgs"></div>
       ${tr.length === 2 ? `<div class="small muted" style="margin-top:6px">热红外统一色标（0.5–99.5 百分位，基于 ${esc((RTX.thermal_scale_basis || []).join('/'))}）：<span style="display:inline-block;width:160px;vertical-align:middle" class="thermal-scale"></span> ${f(tr[0], 1)} °C → ${f(tr[1], 1)} °C</div>` : ''}`
    : `<div class="note" style="margin-top:14px"><b>Isaac Sim 4.5.0 多天气 RTX 与 LWIR 热红外画面（clear / fog / rain_wet）：</b>待服务器 GPU 空闲显存 ≥ 4096 MiB 运行 <code>verify_isaac_headless.py</code> 后自动在此显示，本页不生成合成假图；下方可展开查看本次实测的 LiDAR 与 77 GHz 4D 雷达点云。</div>`;

  el('q5').innerHTML = qHead(5, '为什么需要无人机的俯视视角与多传感器互补？', `<b>${ok ? '因为地面机器人在决策点看不到关键区域。' : '本次数据不足。'}</b>在决策承诺点，地面机器人对目标区的可见比例最高仅 ${gMax === null ? '—' : fp(gMax, 0)}（Go2 视高 0.35 m 为 0%），而无人机高空俯视可见 ${aMax === null ? '—' : fp(aMax, 0)}。浓雾中光学 LiDAR 仅保留 ${fp(wm.lidar_fog_retention_ratio, 0)} 点数，AGV 77 GHz 4D 雷达保留 ${fp(wm.radar_4d_fog_retention_ratio, 0)}，形成穿雾互补。`, ok ? { cls: 'ok', txt: '空中与穿雾增益成立' } : { cls: 'na', txt: '无数据' }) +
  `<div class="grid g2"><div class="plot" id="q5nlos"></div><div class="plot" id="q5ret"></div></div>
  ${wxHtml}
  ${dig(RTX, 'summary', 'scene_scope_disclosure') ? `<div class="note">Isaac 场景范围说明：${esc(typeof RTX.summary.scene_scope_disclosure === 'string' ? RTX.summary.scene_scope_disclosure : JSON.stringify(RTX.summary.scene_scope_disclosure))}</div>` : ''}
  <details style="margin-top:12px" id="q5pc"><summary>展开查看原始点云（机载 LiDAR 与 AGV 77 GHz 4D 雷达，晴 vs 浓雾）</summary><div class="grid g2" style="margin-top:8px"><div class="plot" id="q5lidar"></div><div class="plot" id="q5radar"></div></div></details>
  <div class="hint"><b>怎么读：</b>左上：各视角在决策点对目标区/绕行道的射线可见比例（越高越好）。右上：浓雾相对晴天各传感器保留的点数比例。</div>` + srcNote('metrics.json → gates.gate_3.nlos_occlusion / weather_multimodal', 'media/multimodal_pointclouds.npz');

  const order = keys.slice().sort((a, b) => (nlosVis(a) ?? 0) - (nlosVis(b) ?? 0));
  if (order.length) plot('q5nlos', [{ type: 'bar', orientation: 'h', y: order.map(eyeLabel), x: order.map(nlosVis), marker: { color: order.map(k => (/m350|aerial/i.test(k) ? '#059669' : /go2/i.test(k) ? '#0284c7' : /agv/i.test(k) ? '#d97706' : /tiangong/i.test(k) ? '#7c3aed' : '#64748b')) }, text: order.map(k => fp(nlosVis(k), 0)), textposition: 'outside', cliponaxis: false, customdata: order.map(k => [dig(nl, k, 'samples_total'), dig(nl, k, 'samples_occluded'), dig(nl, k, 'mean_grazing_deg')]), hovertemplate: '%{y}<br>可见 %{x:.0%}<br>采样 %{customdata[0]}，被挡 %{customdata[1]}<br>平均掠射角 %{customdata[2]:.1f}°<extra></extra>' }],
    { title: { text: '决策点对目标区 / 绕行道的可见比例', font: { size: 13 } }, margin: { l: 205, r: 52, t: 36, b: 40 }, xaxis: { range: [0, 1.18], tickformat: '.0%' }, showlegend: false });
  else el('q5nlos').innerHTML = emptyBox('遮挡数据缺失');

  const ret = [['机载 LiDAR', wm.lidar_points_clear, wm.lidar_points_dense_fog, wm.lidar_fog_retention_ratio], ['AGV 77 GHz 4D 雷达', wm.radar_4d_points_clear, wm.radar_4d_points_dense_fog_rain, wm.radar_4d_fog_retention_ratio]];
  plot('q5ret', [{ type: 'bar', x: ret.map(r => r[0]), y: ret.map(r => num(r[3])), marker: { color: ['#64748b', '#059669'] }, text: ret.map(r => `${fp(r[3], 0)}<br>(${f(r[2], 0)}/${f(r[1], 0)} 点)`), textposition: 'outside', cliponaxis: false, width: 0.45 }],
    { title: { text: '浓雾中各传感器保留的点数比例', font: { size: 13 } }, yaxis: { range: [0, 1.24], tickformat: '.0%' }, showlegend: false });

  if (hasRtxWx) {
    const fig = (fn, cap) => (fn && assetUrl(fn)) ? `<figure><img src="${esc(assetUrl(fn))}" alt="${esc(cap)}" loading="lazy" /><figcaption><span>${esc(cap)}</span>${provTagFor(fn)}</figcaption></figure>` : emptyBox(`${cap} 未生成`);
    const drawW = (w) => {
      el('q5imgs').innerHTML = fig(rtxRgbFile(`aerial_rgb_${w}.png`), '无人机俯视 RGB') + fig(rtxThermalFile(w), '无人机热红外（LWIR）') + fig(rtxRgbFile(`ego_rgb_${w}.png`), '地面第一视角 RGB');
    };
    drawW('clear');
    el('q5w').querySelectorAll('button').forEach(b => b.addEventListener('click', () => { el('q5w').querySelectorAll('button').forEach(x => x.classList.remove('on')); b.classList.add('on'); drawW(b.dataset.w); }));
  }

  let pcDone = false;
  el('q5pc').addEventListener('toggle', () => {
    if (pcDone || !el('q5pc').open) return; pcDone = true;
    const pc = D.pointclouds || {};
    if (pc.lidar_clear || pc.lidar_fog) plot('q5lidar', [pc.lidar_clear && { x: pc.lidar_clear.x, y: pc.lidar_clear.y, mode: 'markers', name: `晴（${pc.lidar_clear.n} 点）`, marker: { size: 3, color: '#2563eb', opacity: .45 } }, pc.lidar_fog && { x: pc.lidar_fog.x, y: pc.lidar_fog.y, mode: 'markers', name: `浓雾（${pc.lidar_fog.n} 点）`, marker: { size: 4, color: '#d97706' } }].filter(Boolean), { title: { text: '机载 LiDAR 俯视投影', font: { size: 13 } }, xaxis: { title: 'x (m)' }, yaxis: { title: 'y (m)', scaleanchor: 'x' } });
    else el('q5lidar').innerHTML = emptyBox('LiDAR 点云缺失');
    if (pc.radar_clear || pc.radar_fog) plot('q5radar', [pc.radar_clear && { x: pc.radar_clear.x, y: pc.radar_clear.y, mode: 'markers', name: `晴（${pc.radar_clear.n} 点）`, marker: { size: 8, symbol: 'circle-open', color: '#64748b' } }, pc.radar_fog && { x: pc.radar_fog.x, y: pc.radar_fog.y, mode: 'markers', name: `浓雾+雨（${pc.radar_fog.n} 点）`, marker: { size: 7, color: pc.radar_fog.vr, colorscale: 'RdBu', showscale: true, colorbar: { title: '径向速度 m/s', thickness: 10 } } }].filter(Boolean), { title: { text: '4D 雷达点云（颜色 = 径向速度）', font: { size: 13 } }, xaxis: { title: 'x (m)' }, yaxis: { title: 'y (m)' } });
    else el('q5radar').innerHTML = emptyBox('雷达点云缺失');
  });
}

/* Q6: Wind & clutter density physics */
function renderQ6() {
  const w = dig(G, 'gate_3', 'wind_clutter_microburst') || {};
  const conds = Object.keys(w);
  const CL = { calm_0mps: '无风 0 m/s', breeze_4mps: '微风 4 m/s', strong_gust_10mps: '强阵风 10 m/s', leeward_shadow_10mps: '背风遮挡区 (10 m/s)' };
  const CC = { calm_0mps: '#cbd5e1', breeze_4mps: '#93c5fd', strong_gust_10mps: '#2563eb', leeward_shadow_10mps: '#f59e0b' };
  const OBJ = { dry_leaf: '干落叶 (0.01 kg)', wet_leaf_mat: '湿落叶层 (0.03 kg)', light_carton: '轻纸箱 (0.22 kg)', empty_carton: '空纸箱 (0.25 kg)', ballasted_crate: '配重货箱 (12 kg)', dense_rock: '实心石块 (12 kg)' };
  const objs = [...new Set(conds.flatMap(c => Object.keys(dig(w, c, 'displacements_1s_m') || {})))];
  const gust = dig(w, 'strong_gust_10mps', 'displacements_1s_m') || {};
  const emptyD = num(gust.empty_carton), heavyD = num(gust.ballasted_crate);
  const sup = dig(G, 'gate_3', 'leeward_motion_suppressed');
  const frames = (Array.isArray(RTX.wind_frames) ? RTX.wind_frames : []).filter(fr => fr && assetUrl(fr.file));
  const framesHtml = frames.length
    ? `<div class="grid g3" style="margin-bottom:12px">${frames.map(fr => `<figure><img src="${esc(assetUrl(fr.file))}" alt="t=${esc(fr.t_s)}s" loading="lazy" /><figcaption><span>t = ${num(fr.t_s) === null ? '—' : f(fr.t_s, 1)} s</span>${provTagFor(fr.file)}</figcaption></figure>`).join('')}</div>`
    : `<div class="small muted" style="margin-bottom:10px">（Isaac RTX 3 帧风场连拍图待 GPU 余量补齐；下方为本次 CPU 气动阻力物理模型实测的 1 秒位移对比。）</div>`;

  el('q6').innerHTML = qHead(6, '风能为判断地面散落物轻重提供线索吗？', `<b>${emptyD !== null && heavyD !== null ? (emptyD > heavyD ? '能，但在背风区失效。' : '本次未观察到差异。') : '无数据。'}</b>10 m/s 强阵风下，空纸箱 1 秒内被吹动 ${f(emptyD, 2, ' m')}、干落叶 ${f(gust.dry_leaf, 2, ' m')}，而配重货箱与实心石块移动 ${f(heavyD, 2, ' m')}；在围挡背风区，这种风致位移线索${sup === true ? '全部被抑制消失' : sup === false ? '未被抑制' : '状态未知'}，此时需要前哨接触试探接力。`, emptyD !== null && heavyD !== null ? (emptyD > heavyD && sup === true ? { cls: 'ok', txt: '风场物理自检通过' } : { cls: 'warn', txt: '需关注' }) : { cls: 'na', txt: '无数据' }) +
  framesHtml + `<div class="plot" id="q6plot"></div>
  <div class="hint"><b>怎么读：</b>每组柱子对比同一物体在无风、微风、强阵风和背风区下 1 秒内被风吹动的距离。轻物在强风下显著移动，重物静止；背风区里全部为 0，证明风致被动线索存在物理边界。</div>` + srcNote('metrics.json → gates.gate_3.wind_clutter_microburst / leeward_motion_suppressed');

  if (objs.length) plot('q6plot', conds.map(c => ({ type: 'bar', name: CL[c] || c, marker: { color: CC[c] || '#64748b' }, x: objs.map(o => OBJ[o] || o), y: objs.map(o => num(dig(w, c, 'displacements_1s_m', o))) })), { barmode: 'group', title: { text: '各类散落物 1 秒内的风致位移', font: { size: 13 } }, yaxis: { title: '位移 (m)' } });
  else el('q6plot').innerHTML = emptyBox('风场位移数据缺失');
}

/* Q7: Cross-engine transfer & Bayes calibration */
function renderQ7() {
  const g5 = G.gate_5 || {};
  const sb = g5.spatial_bayes_calibration || {};
  const ks = Object.keys(sb);
  const acc = num(g5.cross_engine_transfer_acc), ece = num(g5.posterior_ece_2level), mce = num(g5.max_calibration_err);
  const ok = acc !== null && ece !== null && acc >= 0.9 && ece < 0.04 && (mce === null || mce < 0.05);
  el('q7').innerHTML = qHead(7, '从试探推断出的结论，换一个物理引擎还成立吗？概率靠谱吗？', `<b>${ok ? 'CPU 侧检查成立。' : '未满足。'}</b>冻结估计器（当前训练域：<code>${esc(g5.training_domain)}</code>）直接用于 <code>${esc(g5.test_domain)}</code> 的 ${f(g5.mujoco_eval_trials, 0)} 次试探，分类准确率 ${fp(acc)}；后验概率 ${term('ece', 'ECE')} = ${f(ece, 4)}，与解析贝叶斯参考最大偏差 ${f(mce, 3)}。${String(g5.status || '').startsWith('PENDING') ? '（注：当前为回退训练域，Isaac PhysX 域训练版本待 GPU 余量复核。）' : ''}`, String(g5.status || '').startsWith('PENDING') ? { cls: 'warn', txt: 'CPU 通过 · 待 GPU 复核' } : stOf(g5.status)) +
  `<div class="grid g2"><div class="plot" id="q7plot"></div>
   <div><ul class="facts">
     <li><span>估计器冻结后再评测</span><span>${boolTxt(g5.pre_eval_freeze_verified)}</span></li>
     <li><span>跨引擎评测全部有效</span><span>${boolTxt(g5.all_pgs_trials_valid)}</span></li>
     <li><span>跨引擎分类准确率（要求 ≥ 90%）</span><span>${fp(acc)}</span></li>
     ${num(g5.transferred_top1_exact_acc) !== null || num(g5.transferred_top1_within_0p05s_acc) !== null ? `<li><span>迁移后最优动作命中率：严格 / ≤0.05 s</span><span>${fp(g5.transferred_top1_exact_acc)} / ${fp(g5.transferred_top1_within_0p05s_acc)}</span></li>` : ''}
     ${num(g5.transferred_pairwise_ranking_acc) !== null ? `<li><span>迁移后动作两两排序准确率（平局不计对）</span><span>${fp(g5.transferred_pairwise_ranking_acc)}</span></li>` : ''}
     ${num(g5.transferred_action_ranking_advantage_s) !== null ? `<li><span>迁移后按排序选动作的团队代价优势</span><span>${fs(g5.transferred_action_ranking_advantage_s, 3, ' s')}</span></li>` : ''}
     <li><span>ECE 两级 / 三级（要求 < 0.04）</span><span>${f(g5.posterior_ece_2level, 4)} / ${f(g5.posterior_ece_3level, 4)}</span></li>
     <li><span>最大校准误差（要求 < 0.05）</span><span>${f(mce, 3)}</span></li>
     <li><span>估计器 SHA-256</span><span class="mono">${esc(String(g5.estimator_sha256 || M.frozen_estimator_sha256 || '—').slice(0, 16))}…</span></li>
   </ul>${g5.parameter_provenance ? `<details style="margin-top:8px"><summary>估计器参数来源</summary><div class="small muted" style="margin-top:6px">${esc(g5.parameter_provenance)}</div></details>` : ''}</div></div>
  <div class="hint"><b>怎么读：</b>四组柱子对应四种空间边界：同材质连续区域时同质概率高，可见接缝时降低。三根柱子（解析参考 / 估计器预测 / 实际命中率）越接近，说明概率输出越可靠、无虚假外推。</div>` + srcNote('metrics.json → gates.gate_5');
  if (ks.length) plot('q7plot', [['analytic_ref', '解析贝叶斯参考', '#94a3b8'], ['mean_estimator_posterior', '估计器预测', '#3730a3'], ['empirical_mc', '实际命中频率', '#059669']].map(([k, n, col]) => ({ type: 'bar', name: n, marker: { color: col }, x: ks.map(b => BOUNDARY[b] || b), y: ks.map(b => num(dig(sb, b, k))) })), { barmode: 'group', title: { text: 'P(目标区与试探区同质 | 视觉边界类型)', font: { size: 13 } }, yaxis: { range: [0, 1.05], title: '概率' } });
  else el('q7plot').innerHTML = emptyBox('空间校准数据缺失');
}

/* Q8: 100-episode stress & resources */
function throughputTxt(g6) {
  const ww = num(g6.worker_window_valid_paired_decisions_per_hour), ee = num(g6.end_to_end_valid_paired_decisions_per_hour);
  if (ww !== null || ee !== null) return `端到端约 ${f(ee, 0)} 个有效配对决策 / 小时（含启动与强杀恢复；仅 worker 窗口为 ${f(ww, 0)} 个 / 小时）`;
  return `约 ${f(g6.valid_paired_decisions_per_hour, 0)} 个有效配对决策 / 小时`;
}
function renderQ8() {
  const g6 = G.gate_6 || {};
  const ra = g6.resource_audit || {};
  const gr = ra.guardrails || {};
  const eps = Array.isArray(D.episodes) ? D.episodes : [];
  const counts = [['OOM 内存溢出', g6.oom_count], ['进程错误', g6.worker_error_count], ['接触缓冲溢出', g6.contact_overflow_count], ['求解器警告', g6.solver_warning_count], ['帧错位', g6.frame_mismatch_count], ['失败局', g6.failed_episode_count]];
  const allZero = counts.every(([, v]) => num(v) === 0);
  const ok = g6.status === 'PASS';
  const ramGB = num(ra.total_job_peak_rss_mb) === null ? null : ra.total_job_peak_rss_mb / 1024;
  const rootFreeMin = num(ra.min_root_free_gb_observed) ?? num(ra.root_free_gb);
  const tmpCacheMaxMb = num(ra.max_tmp_cache_mb_observed) ?? num(ra.tmp_cache_mb);
  const bars = [
    { n: '峰值内存（上限 48 GB）', v: ramGB, max: 48, lim: 48, unit: 'GB', good: ramGB !== null && ramGB <= 48, d: 2 },
    { n: '/ 最低剩余空间（下限 25 GB）', v: rootFreeMin, max: Math.max(100, rootFreeMin || 0), lim: 25, unit: 'GB', good: rootFreeMin !== null && rootFreeMin >= 25, d: 1 },
    { n: '/tmp 峰值热缓存（上限 8 GB）', v: tmpCacheMaxMb === null ? null : tmpCacheMaxMb / 1024, max: 8, lim: 8, unit: 'GB', good: tmpCacheMaxMb !== null && tmpCacheMaxMb <= 8192, d: 3 },
  ];
  const changed = eps.filter(e => e.blind_action && e.optimal_action && e.blind_action !== e.optimal_action).length;

  el('q8').innerHTML = qHead(8, '能不能稳定地批量跑实验？', `<b>${ok ? '能。' : (g6.status ? '未达标。' : '无数据。')}</b>连续 ${f(g6.episodes_completed, 0)} 局覆盖 ${esc((g6.robots_stepped || []).map(rname).join(' / '))}，中途对第一个进程发送真实 SIGKILL（rc=${esc(g6.worker_1_sigkill_returncode)}），第二个进程从检查点无缝接续（rc=${esc(g6.worker_2_resume_returncode)}）；${allZero ? '各类错误计数全部为 0' : '存在非零错误'}。物理时钟仿真速度为实时的 ${f(g6.effective_rtf, 1)} 倍（${term('rtf', 'RTF')}），${throughputTxt(g6)}。${g6.metadata_scope_note ? `<div class="note" style="margin-top:8px"><b>元数据范围说明：</b>${esc(g6.metadata_scope_note)}</div>` : ''}`, stOf(g6.status)) +
  `<div class="grid g3">
    <div><h3 style="font-size:15px">可靠性与错误计数</h3><ul class="facts">${counts.map(([n, v]) => `<li><span>${n}</span><span style="color:${num(v) === 0 ? 'var(--ok)' : 'var(--err)'}">${f(v, 0)}</span></li>`).join('')}<li><span>强杀后检查点恢复</span><span>${boolTxt(g6.restart_checkpoint_verified, '成功', '失败')}</span></li>${num(g6.synthetic_observations_used) !== null ? `<li><span>使用的合成观测数</span><span style="color:${num(g6.synthetic_observations_used) === 0 ? 'var(--ok)' : 'var(--warn)'}">${f(g6.synthetic_observations_used, 0)}</span></li>` : ''}${num(g6.paired_episodes_executed) !== null ? `<li><span>真实配对执行局数</span><span>${f(g6.paired_episodes_executed, 0)}</span></li>` : ''}<li><span>两进程 50/50 接力</span><span>${boolTxt(g6.exact_50_50_pid_partition)}</span></li></ul></div>
    <div><h3 style="font-size:15px">主机资源红线（全程轮询）</h3><div class="bars">${bars.map(b => `<div class="b"><div class="h"><span>${b.n}</span><b style="color:${b.v === null ? 'var(--muted)' : b.good ? 'var(--ok)' : 'var(--err)'}">${b.v === null ? '—' : b.v.toFixed(b.d) + ' ' + b.unit}</b></div><div class="track"><div class="fill" style="width:${b.v === null ? 0 : Math.min(100, b.v / b.max * 100)}%;background:${b.good ? 'var(--ok)' : 'var(--err)'}"></div><div class="lim" style="left:${Math.min(100, b.lim / b.max * 100)}%"></div></div></div>`).join('')}</div>
      <div class="small muted" style="margin-top:8px">红线自检：${Object.keys(gr).length ? Object.entries(gr).map(([k, v]) => `${v === true ? '✅' : '❌'} ${esc(k)}`).join(' · ') : '—'}</div></div>
    <div><h3 style="font-size:15px">GPU 显存快照（4 卡共享，独立于 Gate 6 CPU 判据）</h3><div class="small muted">Isaac Sim 启动需单卡空闲 ≥ 4 GB（4096 MiB）；当前最空闲卡：${f(num(ra.max_free_vram_mib) === null ? null : ra.max_free_vram_mib / 1024, 2, ' GB')} · 启动余量就绪：${boolTxt(ra.isaac_rtx_launch_headroom_ready)}</div><div class="plot short" id="q8gpu"></div></div>
  </div>
  <h3 style="margin-top:16px;font-size:15px">100 局结果：前哨试探改变了多少决策？</h3>
  <p class="small muted" style="margin-top:0">${eps.length ? `${eps.length} 局中有 <b>${changed}</b> 局（${fp(changed / eps.length, 0)}）试探后的决策与盲选不同。下图为各机器人 × 机制的平均节省遗憾（正值 = 试探后更好）。` : 'episodes_100.parquet 缺失'}</p>
  <div class="plot" id="q8eps"></div>` + srcNote('metrics.json → gates.gate_6', 'episodes_100.parquet');

  const gp = Array.isArray(ra.gpus) ? ra.gpus : [];
  if (gp.length) plot('q8gpu', [{ type: 'bar', name: '已占用（全组共享）', x: gp.map(g => 'GPU ' + g.gpu), y: gp.map(g => num(g.used_mib) === null ? null : g.used_mib / 1024), marker: { color: '#cbd5e1' } }, { type: 'bar', name: '空闲（绿 ≥ 4 GB）', x: gp.map(g => 'GPU ' + g.gpu), y: gp.map(g => num(g.free_mib) === null ? null : g.free_mib / 1024), marker: { color: gp.map(g => (num(g.free_mib) >= 4096 ? '#059669' : '#f59e0b')) } }],
    { barmode: 'stack', margin: { l: 44, r: 10, t: 10, b: 50 }, yaxis: { title: 'GB' }, legend: { orientation: 'h', y: -0.32 } });
  else el('q8gpu').innerHTML = emptyBox('GPU 审计数据缺失');

  if (eps.length) {
    const robs = [...new Set(eps.map(e => e.robot))], regsE = [...new Set(eps.map(e => e.regime))];
    const meanOf = (r, g) => { const s = eps.filter(e => e.robot === r && e.regime === g && num(e.first_decision_regret_saved_s) !== null); return s.length ? s.reduce((a, e) => a + num(e.first_decision_regret_saved_s), 0) / s.length : null; };
    const nOf = (r, g) => eps.filter(e => e.robot === r && e.regime === g).length;
    plot('q8eps', robs.map(r => ({ type: 'bar', name: rname(r), marker: { color: rcolor(r) }, x: regsE.map(regname), y: regsE.map(g => meanOf(r, g)), text: regsE.map(g => `${fs(meanOf(r, g), 3)}<br>n=${nOf(r, g)}`), textposition: 'outside', cliponaxis: false, hovertemplate: '%{x}<br>平均节省 %{y:.3f} s<extra>' + rname(r) + '</extra>' })),
      { barmode: 'group', yaxis: { title: '平均节省遗憾 (s)' }, margin: { l: 58, r: 18, t: 20, b: 50 } });
  } else el('q8eps').innerHTML = emptyBox('无逐局数据');
}

/* ------------------------------------------------------------------ extras & gates */
function extraFacts(obj, re, exclude) {
  if (!obj || typeof obj !== 'object') return [];
  return Object.keys(obj).filter(k => re.test(k) && !(exclude || []).includes(k) && (num(obj[k]) !== null || typeof obj[k] === 'boolean' || (typeof obj[k] === 'string' && obj[k].length < 140)));
}
function extrasBox(obj, keys, title) {
  if (!keys.length) return '';
  return `<div class="hint"><b>${esc(title)}</b><ul class="facts">${keys.map(k => `<li><span title="${esc(k)}">${esc(flabel(k))}</span><span>${typeof obj[k] === 'boolean' ? boolTxt(obj[k], '✅ true', '❌ false') : esc(num(obj[k]) !== null ? Number(num(obj[k]).toFixed(4)) : obj[k])}</span></li>`).join('')}</ul></div>`;
}
function renderExtras() {
  const g4 = G.gate_4 || {}, g5 = G.gate_5 || {}, g6 = G.gate_6 || {};
  const k4 = extraFacts(g4, /held.?out|gain/i, ['net_team_gain_after_scout_probe_s']);
  const k5 = extraFacts(g5, /advantage|ranking|rank_|transferred|pgs_recipient/i, ['transferred_top1_exact_acc', 'transferred_top1_within_0p05s_acc', 'transferred_pairwise_ranking_acc', 'transferred_action_ranking_advantage_s']);
  const k6 = extraFacts(g6, /throughput|per_hour|paired|synthetic|simulated_time|regret/i, ['valid_paired_decisions_per_hour', 'exact_50_50_pid_partition', 'metadata_scope_note']);
  if (k4.length) el('q4').insertAdjacentHTML('beforeend', extrasBox(g4, k4, '附加指标（metrics.json → gates.gate_4）'));
  if (k5.length) el('q7').insertAdjacentHTML('beforeend', extrasBox(g5, k5, '附加指标（metrics.json → gates.gate_5）'));
  if (k6.length) el('q8').insertAdjacentHTML('beforeend', extrasBox(g6, k6, '附加指标（metrics.json → gates.gate_6）'));
}
function renderGates() {
  if (!GATE_KEYS.length) { el('gateTable').innerHTML = `<tr><td>${emptyBox('metrics.json 中没有门禁结果')}</td></tr>`; return; }
  el('gateTable').innerHTML = `<tr><th style="width:165px">门禁</th><th>检查目标（通俗）</th><th>验收标准</th><th>本次关键结果</th><th style="width:115px">状态</th><th>若未通过：还差什么</th></tr>` +
    GATE_KEYS.map(k => { const g = G[k] || {}; const m = GATE_META[k] || {}; const s = stOf(g.status); return `<tr><td><b>${esc(k.replace('gate_', 'Gate '))}</b><br><span class="small">${esc(m.short || g.gate || '')}</span></td><td class="small">${esc(m.what || g.gate || '')}</td><td class="small muted">${esc(m.crit || '—')}</td><td class="small">${esc(gateKeyResult(k))}</td><td>${pill(s.cls, s.icon + ' ' + s.txt)}</td><td class="small">${esc(gateGap(k))}</td></tr>`; }).join('');
}
function renderRawGates() {
  const box = el('rawGates');
  if (!box || !GATE_KEYS.length) return;
  box.innerHTML = '<summary>展开查看每道门禁在 metrics.json 中的全部标量字段</summary>' + GATE_KEYS.map(k => {
    const g = G[k] || {};
    const ks = Object.keys(g).filter(x => g[x] === null || typeof g[x] !== 'object');
    return `<h3 style="font-size:14px;margin:14px 0 4px">${esc(g.gate || k)}</h3><table class="t small"><tr><th style="width:38%">字段</th><th>值</th></tr>${ks.map(x => `<tr><td class="mono">${esc(x)}</td><td class="mono" style="word-break:break-all">${esc(g[x] === null ? 'null' : typeof g[x] === 'number' ? (Number.isFinite(g[x]) ? g[x] : '—') : String(g[x]))}</td></tr>`).join('')}</table>`;
  }).join('');
}

/* ------------------------------------------------------------------ 8. limitations */
function renderLimits() {
  const out = [];
  const add = (lvl, txt) => out.push([lvl, txt]);
  (D.missing_inputs || []).forEach(m => add('err', `输入文件缺失：${m}`));
  (R3D.errors || []).forEach(e => add('err', `3D 回放/静态图核验异常：${e}`));
  (RTX.errors || []).forEach(e => add('err', `Isaac RTX 素材核验异常：${e}`));
  GATE_KEYS.forEach(k => { const g = G[k] || {}; if (g.status !== 'PASS') add(stOf(g.status).cls, `${k.replace('gate_', 'Gate ')}（${(GATE_META[k] || {}).short || ''}）状态为 ${g.status || '无数据'}：${gateGap(k)}`); });
  if (!RTX.present) add('warn', `本次运行尚未包含 Isaac Sim 4.5.0 Full-RTX 输出（${vramStatusTxt()}），当前 3D 场景与动态回放由 MuJoCo ${R3D.mujoco_version || '3.3.2'} 3D EGL 真实渲染提供。`);
  const g1 = G.gate_1 || {};
  if (g1.embodiment_disclosure) add('info', `天工建模范围：${g1.embodiment_disclosure}`);
  if (/fallback/i.test(String(dig(G, 'gate_5', 'training_domain') || ''))) add('warn', `冻结估计器目前在回退域 "${dig(G, 'gate_5', 'training_domain')}" 上训练，Isaac PhysX 域训练版本待 GPU 余量补齐。`);
  if (dig(G, 'gate_6', 'metadata_scope_note')) add('info', `Gate 6 元数据范围：${dig(G, 'gate_6', 'metadata_scope_note')}`);
  const ss = dig(RTX, 'summary', 'scene_scope_disclosure');
  if (ss) add('info', `Isaac 场景范围说明：${typeof ss === 'string' ? ss : JSON.stringify(ss)}`);
  add('info', '真机标定参数（拟采购 Go2 到货实测、SC2I AGV 轮距/噪底、天工关节映射、H30T 相机内参/热像标定）待真机实测回填。');
  const IC = { err: '❌', warn: '⏳', info: 'ℹ️', ok: '✅', na: '❔' };
  el('limits').innerHTML = out.map(([l, t]) => `<li><span>${IC[l] || 'ℹ️'}</span><span>${esc(t)}</span></li>`).join('');
}

/* ------------------------------------------------------------------ 9. appendix */
function renderEpisodes() {
  const eps = Array.isArray(D.episodes) ? D.episodes : [];
  if (!eps.length) { el('epFilters').innerHTML = ''; el('epTable').innerHTML = `<tr><td>${emptyBox('episodes_100.parquet 缺失')}</td></tr>`; return; }
  const dims = [['regime', '机制', regname], ['robot', '接收端', rname], ['weather', '天气', w => WEATHER[w] || w], ['boundary_type', '边界', b => BOUNDARY[b] || b], ['status', '状态', s => s]];
  el('epFilters').innerHTML = dims.map(([k, n, fn]) => `<label>${n}</label><select data-k="${k}"><option value="">全部</option>${[...new Set(eps.map(e => e[k]))].map(v => `<option value="${esc(v)}">${esc(fn(v))}</option>`).join('')}</select>`).join('') + '<label><input type="checkbox" id="epChg"/> 只看试探改变决策的局</label><span class="small muted" id="epCnt" style="margin-left:auto"></span>';
  const draw = () => {
    const sel = {}; el('epFilters').querySelectorAll('select').forEach(s => { if (s.value) sel[s.dataset.k] = s.value; });
    const chg = el('epChg').checked;
    const rows = eps.filter(e => Object.entries(sel).every(([k, v]) => String(e[k]) === v) && (!chg || (e.blind_action !== e.optimal_action)));
    el('epCnt').textContent = `显示 ${rows.length} / ${eps.length} 局${dig(G, 'gate_6', 'metadata_scope_note') ? '（场地/天气为排程覆盖标签，见 Q8 说明）' : ''}`;
    el('epTable').innerHTML = `<tr><th>#</th><th>机制</th><th>场地</th><th>接收端</th><th>天气</th><th>边界</th><th>试探区 → 目标区</th><th>盲选动作</th><th>试探后动作</th><th>盲选代价</th><th>试探后代价</th><th>节省遗憾</th><th>状态</th></tr>` +
      rows.map(e => { const r = num(e.first_decision_regret_saved_s); const s = stOf(e.status); return `<tr><td>${esc(e.episode_id)}</td><td>${esc(regname(e.regime))}</td><td>${esc(MODULE[e.module] || e.module)}</td><td style="color:${rcolor(e.robot)};font-weight:600">${esc(rname(e.robot))}</td><td>${esc(WEATHER[e.weather] || e.weather)}</td><td>${esc(BOUNDARY[e.boundary_type] || e.boundary_type)}</td><td>${f(e.probe_param, 2)} → ${f(e.query_param, 2)}</td><td>${esc(aname(e.blind_action))}</td><td style="${e.blind_action !== e.optimal_action ? 'font-weight:700;color:var(--accent)' : ''}">${esc(aname(e.optimal_action))}</td><td>${f(e.blind_cost_s, 2, ' s')}</td><td>${f(e.k1_cost_s, 2, ' s')}</td><td style="color:${r === null ? 'var(--muted)' : r > 0 ? 'var(--ok)' : r < 0 ? 'var(--err)' : 'var(--ink2)'};font-weight:600">${fs(r, 3)}</td><td>${pill(s.cls, s.txt)}</td></tr>`; }).join('');
  };
  el('epFilters').querySelectorAll('select, input').forEach(x => x.addEventListener('change', draw));
  draw();
}
function renderProv() {
  const p = A.provenance || {};
  const ks = Object.keys(p).sort();
  const cs = A.compression_summary || {};
  const sumEl = el('provSummary');
  if (sumEl && num(cs.assets_dir_total_bytes) !== null) {
    const mediaNote = num(cs.canonical_media_bytes) > 0
      ? `（其中网页压缩媒体 ${fmtBytes(cs.web_media_bytes)}，源自 ${fmtBytes(cs.canonical_media_bytes)} 已核验原档；另含离线 plotly.min.js）`
      : '';
    sumEl.textContent = `当前 assets/ 共 ${f(cs.staged_file_count, 0)} 个本地文件，总占用 ${fmtBytes(cs.assets_dir_total_bytes)}${mediaNote}。`;
  }
  el('provTable').innerHTML = `<tr><th>网页文件</th><th>类别</th><th>分辨率 / 体积</th><th>来源说明与原档</th><th>原档 SHA-256</th></tr>` + ks.map(k => {
    const it = p[k] || {};
    const res = Array.isArray(it.resolution_wh) && it.resolution_wh.length === 2 ? `${it.resolution_wh[0]}×${it.resolution_wh[1]}` : '—';
    const webSz = fmtBytes(it.web_size_bytes ?? it.size_bytes);
    const srcSz = num(it.source_size_bytes) !== null ? `（原 ${fmtBytes(it.source_size_bytes)}）` : '';
    const srcFileHtml = it.source_file ? `<br><span class="tiny muted">原档：<code>${esc(it.source_file)}</code></span>` : '';
    return `<tr><td class="mono">${esc(k)}</td><td>${provTagFor(k)}</td><td class="small">${esc(res)}<br><span class="muted">${esc(webSz)}${esc(srcSz)}</span></td><td class="small"><span class="mono">${esc(it.source)}</span>${srcFileHtml}${it.detail ? `<br><span class="muted">${esc(it.detail)}</span>` : ''}</td><td class="small">${it.sha256_verified === true ? '✅ 一致' : it.sha256_verified === false ? '❌ 不一致' : '<span class="muted">—</span>'}</td></tr>`;
  }).join('');
}
function renderGloss() {
  el('gloss').innerHTML = Object.values(GLOSS).map(([t, d]) => `<dt>${esc(t)}</dt><dd>${esc(d)}</dd>`).join('');
  const rtxFootTxt = RTX.all_assets_verified === true
    ? `已全部核验 (${esc(dig(RTX, 'summary', 'isaac_sim_version'))})`
    : (RTX.present ? '部分素材缺失或校验未通过' : 'PENDING_GPU_HEADROOM');
  el('footSrc').innerHTML = `本报告由 <code>scripts/generate_acceptance_report.py</code> 读取 <code>${esc(D.run_dir)}</code> 自动生成；总运行耗时 ${f(M.total_runtime_s, 1, ' s')}；MuJoCo 版本 ${esc(R3D.mujoco_version)}；Isaac Sim RTX 状态：${rtxFootTxt}。页面完全离线，全部脚本与媒体均来自本目录 <code>assets/</code>。`;
}
function initToc() {
  const links = [...document.querySelectorAll('nav.toc a')];
  const map = new Map(links.map(a => [a.getAttribute('href').slice(1), a]));
  const obs = new IntersectionObserver(ents => {
    ents.forEach(en => { if (en.isIntersecting) { links.forEach(a => a.classList.remove('active')); const a = map.get(en.target.id); if (a) a.classList.add('active'); } });
  }, { rootMargin: '-15% 0px -75% 0px' });
  map.forEach((a, id) => { const t = el(id); if (t) obs.observe(t); });
}

safe(renderHeader, 'verdict');
safe(renderVerdict, 'verdict');
safe(renderKpis, 'kpis');
safe(renderSceneShowcase, 'sceneShowcase');
safe(renderLoop, 'flow');
safe(renderRobots, 'robots');
safe(renderMechs, 'mechs');
safe(renderQ1, 'q1');
safe(renderQ2, 'q2');
safe(renderQ3, 'q3');
safe(renderQ4, 'q4');
safe(renderQ5, 'q5');
safe(renderQ6, 'q6');
safe(renderQ7, 'q7');
safe(renderQ8, 'q8');
safe(renderGates, 'gateTable');
safe(renderExtras, 's-evidence');
safe(renderRawGates, 'rawGates');
safe(renderLimits, 'limits');
safe(renderEpisodes, 'epCard');
safe(renderProv, 'provTable');
safe(renderGloss, 'gloss');
safe(initToc, 'toc');
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Phase 2 grounded HTML run report.")
    parser.add_argument("--run-id", type=str, default="realistic_v1")
    parser.add_argument("--no-root-redirect", action="store_true", help="Do not update /mnt/nas/zhiweiw/reports/index.html.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id or ""):
        raise ValueError(f"Invalid --run-id='{args.run_id}': must match ^[A-Za-z0-9_-]+$.")
    run_dir = _enforce_nas_dir(EPISODES_ROOT / args.run_id, must_exist=True)
    report_dir = _enforce_nas_dir(REPORTS_ROOT / args.run_id, must_exist=False)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    report_dir.mkdir(parents=True, exist_ok=True)
    build_html_dashboard(run_dir, report_dir, update_root_redirect=not args.no_root_redirect)


if __name__ == "__main__":
    main()
