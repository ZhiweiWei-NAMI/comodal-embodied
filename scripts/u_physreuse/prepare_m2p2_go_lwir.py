#!/usr/bin/env python3
"""Prepare Real-World LWIR Field Datasets: M2P2 (Husky 50 kg) & GO: Great Outdoors (Warthog 280 kg).

Zero-dependency ROS1 Bag v2.0 streaming parser (handles none/bz2/lz4 via /usr/bin/lz4) +
GO: Great Outdoors co-observed RGB/LWIR semantic patch extractor.

Strict Guardrails:
- ZERO writes to / (all outputs strictly under /mnt/nas/zhiweiw/).
- Fail-closed os.nice(0) >= 10 enforced on local CPU execution.
- Strict zero-leakage splits:
  * M2P2: geographically disjoint outdoor sites (Train: burke_lake + lake_royal;
    Eval: lake_braddock + west_campus_1), zero shared runs/frames, future-horizon
    physical slip labels strictly from [t+0.5s, t+2.0s], and strictly causal j < t
    proprioceptive history.
  * GO: Great Outdoors: exact filename-matched pairs (00001..01198), strict temporal/spatial
    contiguous block split with 45-frame exclusion buffer (Train: 1..920; Excluded: 921..965;
    Eval: 966..1198), and pure interior terrain crops (>= 55% target class purity in BOTH
    LWIR and RGB masks to eliminate all mask-warping boundary noise).
- Outputs compact allow_pickle=False .npz bundles under /mnt/nas/zhiweiw/data/u_physreuse_caches/
  plus < 1.5 MB visual audit preview PNGs for manual verification.
"""

from __future__ import annotations

import os

os.environ["TMPDIR"] = "/mnt/nas/zhiweiw/scratch/tmp"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import bz2
import hashlib
import io
import json
import math
import struct
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
DEFAULT_GO_ZIPS_DIR = NAS_ROOT / "data" / "public" / "go_great_outdoors" / "raw_zips"
DEFAULT_M2P2_BAGS_DIR = NAS_ROOT / "data" / "public" / "m2p2" / "raw_bags"
DEFAULT_CACHE_DIR = NAS_ROOT / "data" / "u_physreuse_caches"
DEFAULT_PREVIEW_DIR = NAS_ROOT / "scratch" / "u_physreuse_tmp"

GO_CLASS_NAMES: Dict[int, str] = {
    0: "void",
    1: "dirt",
    3: "grass",
    4: "trees",
    5: "pole",
    6: "water",
    7: "sky",
    8: "vehicle",
    9: "object",
    10: "asphalt",
    12: "building",
    15: "log",
    17: "person",
    18: "fence",
    19: "bush",
    23: "concrete",
    27: "barrier",
    31: "puddle",
    33: "mud",
    34: "rubble",
    35: "mulch",
    36: "gravel",
}

GO_WET_CLASSES = frozenset({6, 31, 33})  # water, puddle, mud
GO_DRY_CLASSES = frozenset({1, 3, 10, 23, 35, 36})  # dirt, grass, asphalt, concrete, mulch, gravel

M2P2_TRAIN_SITES = frozenset({"burke_lake", "lake_royal"})
M2P2_EVAL_SITES = frozenset({"lake_braddock", "west_campus_1", "main_campus"})

M2P2_WANTED_TOPICS = frozenset(
    {
        "/sensor_suite/lwir/lwir/image_raw/compressed",
        "/sensor_suite/left_camera_optical/image_color/compressed",
        "/husky_velocity_controller/cmd_vel",
        "/husky_velocity_controller/cmd_vel_out",
        "/joy_teleop/cmd_vel",
        "/husky_velocity_controller/odom",
        "/odometry/filtered",
        "/sensor_suite/witmotion_imu/imu",
        "/sensor_suite/ouster/imu",
        "/sensor_suite/f9p_rover/fix",
        "/sensor_suite/f9p_rover/fix_velocity",
    }
)


def enforce_nice_ge_10() -> int:
    cur = os.nice(0)
    if cur < 10:
        cur = os.nice(10 - cur)
    if cur < 10:
        raise RuntimeError(f"Failed to enforce os.nice >= 10 (got {cur})")
    return cur


def require_nas_path(p: Path) -> Path:
    resolved = p.resolve()
    try:
        resolved.relative_to(NAS_ROOT)
    except ValueError as exc:
        raise ValueError(f"Refusing non-NAS path (zero / writes policy): {resolved}") from exc
    return resolved


# ---------------------------------------------------------------------------
# Pure-Python ROS1 Bag v2.0 Streaming Parser (none / bz2 / lz4)
# ---------------------------------------------------------------------------

def _parse_rosbag_fields(buf: bytes) -> Dict[bytes, bytes]:
    fields: Dict[bytes, bytes] = {}
    pos = 0
    n = len(buf)
    while pos + 4 <= n:
        flen = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        if pos + flen > n:
            break
        item = buf[pos : pos + flen]
        pos += flen
        eq = item.find(b"=")
        if eq > 0:
            fields[item[:eq]] = item[eq + 1 :]
    return fields


def _decompress_chunk(compression: str, data: bytes) -> bytes:
    if compression == "none":
        return data
    if compression == "bz2":
        return bz2.decompress(data)
    if compression == "lz4":
        proc = subprocess.run(
            ["/usr/bin/lz4", "-d", "-c"],
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        return proc.stdout
    raise ValueError(f"Unsupported ROS1 bag chunk compression: {compression!r}")


def iter_ros1_bag_messages(
    bag_path: Path,
    wanted_topics: Optional[frozenset] = None,
) -> Iterator[Tuple[str, str, float, bytes]]:
    """Yield (topic, msg_type, stamp_sec, raw_payload) for wanted topics only."""
    with open(bag_path, "rb") as f:
        magic = f.readline()
        if not magic.startswith(b"#ROSBAG V2.0"):
            raise ValueError(f"Not a ROS1 V2.0 bag: {bag_path} (header={magic!r})")

        conns: Dict[int, Tuple[str, str]] = {}

        while True:
            hlen_b = f.read(4)
            if len(hlen_b) < 4:
                break
            hlen = struct.unpack("<I", hlen_b)[0]
            hbuf = f.read(hlen)
            if len(hbuf) < hlen:
                break
            hdr = _parse_rosbag_fields(hbuf)
            dlen_b = f.read(4)
            if len(dlen_b) < 4:
                break
            dlen = struct.unpack("<I", dlen_b)[0]
            op = hdr.get(b"op", b"\x00")[0]

            if op == 7:  # Connection
                data = f.read(dlen)
                conn_id = struct.unpack("<I", hdr[b"conn"])[0]
                topic = hdr[b"topic"].decode("utf-8", errors="replace")
                chdr = _parse_rosbag_fields(data)
                mtype = chdr.get(b"type", b"").decode("utf-8", errors="replace")
                conns[conn_id] = (topic, mtype)
            elif op == 5:  # Chunk
                comp = hdr.get(b"compression", b"none").decode("utf-8", errors="replace")
                cdata = f.read(dlen)
                raw = _decompress_chunk(comp, cdata)
                pos = 0
                rlen = len(raw)
                while pos + 4 <= rlen:
                    shlen = struct.unpack_from("<I", raw, pos)[0]
                    pos += 4
                    if pos + shlen + 4 > rlen:
                        break
                    shdr = _parse_rosbag_fields(raw[pos : pos + shlen])
                    pos += shlen
                    sdlen = struct.unpack_from("<I", raw, pos)[0]
                    pos += 4
                    if pos + sdlen > rlen:
                        break
                    sop = shdr.get(b"op", b"\x00")[0]
                    if sop == 7:
                        cid = struct.unpack("<I", shdr[b"conn"])[0]
                        topic = shdr[b"topic"].decode("utf-8", errors="replace")
                        chdr = _parse_rosbag_fields(raw[pos : pos + sdlen])
                        mtype = chdr.get(b"type", b"").decode("utf-8", errors="replace")
                        conns[cid] = (topic, mtype)
                    elif sop == 2:
                        cid = struct.unpack("<I", shdr[b"conn"])[0]
                        tinfo = conns.get(cid)
                        if tinfo is not None:
                            topic, mtype = tinfo
                            if wanted_topics is None or topic in wanted_topics:
                                sec, nsec = struct.unpack("<II", shdr[b"time"])
                                yield (topic, mtype, float(sec) + float(nsec) * 1e-9, raw[pos : pos + sdlen])
                    pos += sdlen
            else:
                f.seek(dlen, os.SEEK_CUR)


def inspect_ros1_bag_topics(bag_path: Path) -> Dict[str, Dict[str, Any]]:
    """Fast scan of topics, message types, and counts in a ROS1 bag."""
    counts: Dict[str, Dict[str, Any]] = {}
    with open(bag_path, "rb") as f:
        magic = f.readline()
        if not magic.startswith(b"#ROSBAG V2.0"):
            raise ValueError(f"Not ROS1 V2.0: {bag_path}")
        conns: Dict[int, Tuple[str, str]] = {}
        compressions: set = set()
        while True:
            hlen_b = f.read(4)
            if len(hlen_b) < 4:
                break
            hlen = struct.unpack("<I", hlen_b)[0]
            hdr = _parse_rosbag_fields(f.read(hlen))
            dlen_b = f.read(4)
            if len(dlen_b) < 4:
                break
            dlen = struct.unpack("<I", dlen_b)[0]
            op = hdr.get(b"op", b"\x00")[0]
            if op == 7:
                data = f.read(dlen)
                cid = struct.unpack("<I", hdr[b"conn"])[0]
                topic = hdr[b"topic"].decode("utf-8", errors="replace")
                mtype = _parse_rosbag_fields(data).get(b"type", b"").decode("utf-8", errors="replace")
                conns[cid] = (topic, mtype)
                counts.setdefault(topic, {"type": mtype, "count": 0})
            elif op == 4:  # IndexData (super fast, no chunk decompression needed!)
                cid = struct.unpack("<I", hdr[b"conn"])[0]
                cnt = struct.unpack("<I", hdr[b"count"])[0]
                f.seek(dlen, os.SEEK_CUR)
                if cid in conns:
                    topic, mtype = conns[cid]
                    counts.setdefault(topic, {"type": mtype, "count": 0})
                    counts[topic]["count"] += int(cnt)
            elif op == 5:
                compressions.add(hdr.get(b"compression", b"none").decode("utf-8", errors="replace"))
                f.seek(dlen, os.SEEK_CUR)
            else:
                f.seek(dlen, os.SEEK_CUR)
    return {"topics": counts, "compressions": sorted(compressions)}


# --- ROS1 Binary Message Decoders ---

def _skip_ros_header(buf: bytes, pos: int = 0) -> Tuple[float, int]:
    # uint32 seq, uint32 sec, uint32 nsec, string frame_id
    _, sec, nsec, slen = struct.unpack_from("<IIII", buf, pos)
    pos += 16 + slen
    return float(sec) + float(nsec) * 1e-9, pos


def decode_compressed_image(buf: bytes) -> Tuple[float, str, bytes]:
    stamp, pos = _skip_ros_header(buf, 0)
    flen = struct.unpack_from("<I", buf, pos)[0]
    pos += 4
    fmt = buf[pos : pos + flen].decode("utf-8", errors="replace")
    pos += flen
    dlen = struct.unpack_from("<I", buf, pos)[0]
    pos += 4
    return stamp, fmt, buf[pos : pos + dlen]


def decode_twist(buf: bytes) -> Tuple[float, float]:
    lx, _, _, _, _, az = struct.unpack_from("<6d", buf, 0)
    return float(lx), float(az)


def decode_twist_stamped(buf: bytes) -> Tuple[float, float, float]:
    stamp, pos = _skip_ros_header(buf, 0)
    lx, _, _, _, _, az = struct.unpack_from("<6d", buf, pos)
    return stamp, float(lx), float(az)


def decode_odometry(buf: bytes) -> Tuple[float, float, float, float, float, float]:
    stamp, pos = _skip_ros_header(buf, 0)
    clen = struct.unpack_from("<I", buf, pos)[0]
    pos += 4 + clen
    px, py, pz = struct.unpack_from("<3d", buf, pos)
    # PoseWithCovariance: 3 pos + 4 quat + 36 cov = 43 float64 = 344 bytes
    pos += 43 * 8
    vx, vy, _, _, _, wz = struct.unpack_from("<6d", buf, pos)
    return stamp, float(px), float(py), float(vx), float(vy), float(wz)


def decode_imu(buf: bytes) -> Tuple[float, float, float, float, float, float, float]:
    stamp, pos = _skip_ros_header(buf, 0)
    # quat (4) + cov (9) = 13 float64
    pos += 13 * 8
    wx, wy, wz = struct.unpack_from("<3d", buf, pos)
    pos += (3 + 9) * 8
    ax, ay, az = struct.unpack_from("<3d", buf, pos)
    return stamp, float(wx), float(wy), float(wz), float(ax), float(ay), float(az)


def decode_navsatfix(buf: bytes) -> Tuple[float, int, float, float, float]:
    stamp, pos = _skip_ros_header(buf, 0)
    status, _service = struct.unpack_from("<bH", buf, pos)
    pos += 3
    lat, lon, alt = struct.unpack_from("<3d", buf, pos)
    return stamp, int(status), float(lat), float(lon), float(alt)


def decode_twist_cov_stamped(buf: bytes) -> Tuple[float, float, float, float]:
    stamp, pos = _skip_ros_header(buf, 0)
    vx, vy, vz = struct.unpack_from("<3d", buf, pos)
    return stamp, float(vx), float(vy), float(vz)


# ---------------------------------------------------------------------------
# Dataset 1: GO: Great Outdoors (Warthog 280 kg, Boson 640 LWIR + Basler RGB)
# ---------------------------------------------------------------------------

def _extract_pure_crop(
    img_arr: np.ndarray,
    mask_arr: np.ndarray,
    target_cid: int,
    crop_size: int,
    min_purity: float = 0.55,
    rng: Optional[np.random.Generator] = None,
) -> Optional[Tuple[np.ndarray, float, Tuple[int, int]]]:
    """Find a crop of size crop_size x crop_size with >= min_purity of target_cid."""
    H, W = mask_arr.shape[:2]
    binary = (mask_arr == target_cid).astype(np.int32)
    if int(binary.sum()) < int(crop_size * crop_size * min_purity):
        return None
    # Fast 2D summed-area table (integral image) for exact purity at every (y, x)
    ii = np.pad(binary, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    cs = crop_size
    sums = ii[cs:, cs:] - ii[:-cs, cs:] - ii[cs:, :-cs] + ii[:-cs, :-cs]
    purities = sums / float(cs * cs)
    max_p = float(purities.max())
    if max_p < min_purity:
        return None
    # Pick from top-performing interior candidates (deterministic given rng)
    thresh = max(min_purity, max_p - 0.08)
    ys, xs = np.where(purities >= thresh)
    if len(ys) == 0:
        return None
    if rng is not None and len(ys) > 1:
        idx = int(rng.integers(0, len(ys)))
    else:
        idx = int(len(ys) // 2)
    y0, x0 = int(ys[idx]), int(xs[idx])
    crop = img_arr[y0 : y0 + cs, x0 : x0 + cs]
    return crop, float(purities[y0, x0]), (y0 + cs // 2, x0 + cs // 2)


def _resize_rgb_u8(arr: np.ndarray, out_size: int = 96) -> np.ndarray:
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.shape[2] == 4:
        arr = arr[:, :, :3]
    im = Image.fromarray(arr.astype(np.uint8))
    if im.size != (out_size, out_size):
        im = im.resize((out_size, out_size), Image.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def _normalize_lwir_to_u8_rgb(arr: np.ndarray) -> np.ndarray:
    """Convert 8-bit or 16-bit thermal array into 3-channel uint8 preserving local contrast."""
    if arr.ndim == 3:
        gray = arr.astype(np.float32).mean(axis=2)
    else:
        gray = arr.astype(np.float32)
    lo, hi = float(np.percentile(gray, 1.0)), float(np.percentile(gray, 99.0))
    if hi - lo < 1e-3:
        lo, hi = float(gray.min()), float(gray.max())
    norm = np.clip((gray - lo) / max(hi - lo, 1e-3), 0.0, 1.0)
    u8 = (norm * 255.0).round().astype(np.uint8)
    return np.repeat(u8[:, :, None], 3, axis=2)


def _fit_go_lwir_to_rgb_transform(
    zips_dir: Path,
    lidl_z: zipfile.ZipFile,
    ridl_z: zipfile.ZipFile,
    lidl_map: Dict[str, str],
    ridl_map: Dict[str, str],
    train_names: Sequence[str],
) -> Tuple[float, float, float, float, float]:
    """Fit 4-DOF LWIR->RGB spatial mapping T(y_l, x_l) = (sy*y_l + by, sx*x_l + bx) strictly on train frames."""
    from scipy.optimize import minimize

    # Load official camera intrinsics for physically grounded pinhole initialization
    intr_zip_path = zips_dir / "camera_intrinsic.zip"
    if not intr_zip_path.is_file():
        raise FileNotFoundError(f"Missing GO camera intrinsics archive: {intr_zip_path}")
    with zipfile.ZipFile(intr_zip_path) as iz:
        left_txt = next(n for n in iz.namelist() if n.endswith("left_cam_intrinsic.txt"))
        therm_txt = next(n for n in iz.namelist() if n.endswith("thermal_cam_intrinsic.txt"))
        fx_r, fy_r, cx_r, cy_r = [float(v) for v in iz.read(left_txt).decode("utf-8").split()[:4]]
        fx_l, fy_l, cx_l, cy_l = [float(v) for v in iz.read(therm_txt).decode("utf-8").split()[:4]]

    sy0 = fy_r / fy_l
    sx0 = fx_r / fx_l
    by0 = cy_r - sy0 * cy_l
    bx0 = cx_r - sx0 * cx_l
    p0 = np.array([sy0, sx0, by0, bx0], dtype=np.float64)

    sample_fns = list(train_names[::20])
    if len(sample_fns) < 10:
        sample_fns = list(train_names)
    train_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    for fn in sample_fns:
        lid = np.asarray(Image.open(io.BytesIO(lidl_z.read(lidl_map[fn]))))
        rid = np.asarray(Image.open(io.BytesIO(ridl_z.read(ridl_map[fn]))))
        train_pairs.append((lid, rid))

    Hl, Wl = train_pairs[0][0].shape[:2]
    Hr, Wr = train_pairs[0][1].shape[:2]
    ys, xs = np.mgrid[24 : Hl - 24 : 12, 24 : Wl - 24 : 12]
    yf = ys.ravel().astype(np.float64)
    xf = xs.ravel().astype(np.float64)
    yi = ys.ravel()
    xi = xs.ravel()

    def _agreement(params: np.ndarray) -> float:
        sy, sx, by, bx = float(params[0]), float(params[1]), float(params[2]), float(params[3])
        if not (1.0 <= sy <= 2.5 and 1.0 <= sx <= 2.5):
            return 0.0
        yr = np.round(sy * yf + by).astype(np.int32)
        xr = np.round(sx * xf + bx).astype(np.int32)
        v = (yr >= 0) & (yr < Hr) & (xr >= 0) & (xr < Wr)
        if float(v.mean()) < 0.85:
            return 0.0
        yl_v, xl_v = yi[v], xi[v]
        yr_v, xr_v = yr[v], xr[v]
        return float(np.mean([float((lid[yl_v, xl_v] == rid[yr_v, xr_v]).mean()) for lid, rid in train_pairs]))

    # Deterministic initial simplex covering focal/parallax refinement
    simplex = np.tile(p0, (5, 1))
    simplex[1, 0] += 0.08
    simplex[2, 1] += 0.08
    simplex[3, 2] += 25.0
    simplex[4, 3] -= 35.0
    res = minimize(
        lambda p: -_agreement(p),
        p0,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "xatol": 0.25, "fatol": 1e-4, "maxiter": 300},
    )
    sy, sx, by, bx = [float(v) for v in res.x]
    train_acc = float(_agreement(res.x))
    if train_acc < 0.95:
        raise RuntimeError(f"GO LWIR->RGB train geometric registration failed (acc={train_acc:.4f} < 0.95)")
    return sy, sx, by, bx, train_acc


def _extract_colocated_pure_pair(
    lwir_img: np.ndarray,
    lid: np.ndarray,
    rgb_img: np.ndarray,
    rid: np.ndarray,
    target_cid: int,
    cs_l: int,
    transform: Tuple[float, float, float, float],
    min_purity: float = 0.55,
    rng: Optional[np.random.Generator] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, float, float, Tuple[int, int], Tuple[int, int]]]:
    """Extract a spatially co-located (LWIR, RGB) crop pair via deterministic geometric mapping T."""
    sy, sx, by, bx = transform
    cs_ry = int(round(cs_l * sy))
    cs_rx = int(round(cs_l * sx))

    bin_l = (lid == target_cid).astype(np.int32)
    if int(bin_l.sum()) < int(cs_l * cs_l * min_purity):
        return None
    bin_r = (rid == target_cid).astype(np.int32)
    if int(bin_r.sum()) < int(cs_ry * cs_rx * min_purity):
        return None

    # Exact 2D summed-area purity maps for both modalities
    ii_l = np.pad(bin_l, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    pur_l = (ii_l[cs_l:, cs_l:] - ii_l[:-cs_l, cs_l:] - ii_l[cs_l:, :-cs_l] + ii_l[:-cs_l, :-cs_l]) / float(cs_l * cs_l)

    ys_l, xs_l = np.where(pur_l >= min_purity)
    if len(ys_l) == 0:
        return None

    ii_r = np.pad(bin_r, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    pur_r = (ii_r[cs_ry:, cs_rx:] - ii_r[:-cs_ry, cs_rx:] - ii_r[cs_ry:, :-cs_rx] + ii_r[:-cs_ry, :-cs_rx]) / float(
        cs_ry * cs_rx
    )
    max_yr, max_xr = pur_r.shape[0] - 1, pur_r.shape[1] - 1

    # Deterministically map every LWIR candidate center to its exact physical RGB box
    cy_l = ys_l.astype(np.float64) + 0.5 * cs_l
    cx_l = xs_l.astype(np.float64) + 0.5 * cs_l
    y0_r = np.round(sy * cy_l + by - 0.5 * cs_ry).astype(np.int32)
    x0_r = np.round(sx * cx_l + bx - 0.5 * cs_rx).astype(np.int32)

    in_bounds = (y0_r >= 0) & (y0_r <= max_yr) & (x0_r >= 0) & (x0_r <= max_xr)
    if not np.any(in_bounds):
        return None

    ys_l = ys_l[in_bounds]
    xs_l = xs_l[in_bounds]
    y0_r = y0_r[in_bounds]
    x0_r = x0_r[in_bounds]

    pl_cand = pur_l[ys_l, xs_l]
    pr_cand = pur_r[y0_r, x0_r]
    joint_pur = np.minimum(pl_cand, pr_cand)
    max_jp = float(joint_pur.max())
    if max_jp < min_purity:
        return None

    thresh = max(min_purity, max_jp - 0.08)
    keep = np.where(joint_pur >= thresh)[0]
    if len(keep) == 0:
        return None
    if rng is not None and len(keep) > 1:
        k_i = int(keep[int(rng.integers(0, len(keep)))])
    else:
        k_i = int(keep[len(keep) // 2])

    yl0, xl0 = int(ys_l[k_i]), int(xs_l[k_i])
    yr0, xr0 = int(y0_r[k_i]), int(x0_r[k_i])
    l_crop = lwir_img[yl0 : yl0 + cs_l, xl0 : xl0 + cs_l]
    r_crop = rgb_img[yr0 : yr0 + cs_ry, xr0 : xr0 + cs_rx]
    return (
        l_crop,
        r_crop,
        float(pl_cand[k_i]),
        float(pr_cand[k_i]),
        (yl0 + cs_l // 2, xl0 + cs_l // 2),
        (yr0 + cs_ry // 2, xr0 + cs_rx // 2),
    )


def prepare_go_great_outdoors(
    zips_dir: Path = DEFAULT_GO_ZIPS_DIR,
    out_bundle: Path = DEFAULT_CACHE_DIR / "go_warthog_lwir_rgb_bundle.npz",
    preview_path: Path = DEFAULT_PREVIEW_DIR / "go_warthog_patches_preview.png",
    patch_size: int = 96,
    train_max_frame: int = 920,
    eval_min_frame: int = 966,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build leak-free co-observed Warthog LWIR + RGB terrain patch bundle from GO zips."""
    zips_dir = require_nas_path(zips_dir)
    out_bundle = require_nas_path(out_bundle)
    preview_path = require_nas_path(preview_path)
    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    preview_path.parent.mkdir(parents=True, exist_ok=True)

    required = [
        "lwir_camera_node.zip",
        "lwir_camera_node_label_id.zip",
        "pylon_camera_node.zip",
        "pylon_camera_node_label_id.zip",
    ]
    for fn in required:
        if not (zips_dir / fn).is_file():
            raise FileNotFoundError(f"Missing GO zip archive: {zips_dir / fn}")

    rng = np.random.default_rng(seed)
    t0 = time.time()

    lwir_z = zipfile.ZipFile(zips_dir / "lwir_camera_node.zip")
    lidl_z = zipfile.ZipFile(zips_dir / "lwir_camera_node_label_id.zip")
    rgb_z = zipfile.ZipFile(zips_dir / "pylon_camera_node.zip")
    ridl_z = zipfile.ZipFile(zips_dir / "pylon_camera_node_label_id.zip")

    # Map basename -> full member path for exact filename matching (00001.png .. 01198.png)
    def _index_zip(zf: zipfile.ZipFile) -> Dict[str, str]:
        return {Path(n).name: n for n in zf.namelist() if n.endswith(".png")}

    lwir_map = _index_zip(lwir_z)
    lidl_map = _index_zip(lidl_z)
    rgb_map = _index_zip(rgb_z)
    ridl_map = _index_zip(ridl_z)

    common_names = sorted(set(lwir_map) & set(lidl_map) & set(rgb_map) & set(ridl_map))
    if len(common_names) < 1000:
        raise RuntimeError(f"Expected >= 1000 filename-matched GO frames, got {len(common_names)}")

    # Fit LWIR->RGB spatial registration STRICTLY on train frames (fnum <= train_max_frame)
    train_names = [fn for fn in common_names if int(Path(fn).stem) <= train_max_frame]
    sy, sx, by, bx, train_pixel_agreement = _fit_go_lwir_to_rgb_transform(
        zips_dir, lidl_z, ridl_z, lidl_map, ridl_map, train_names
    )
    spatial_transform = (sy, sx, by, bx)
    cs_l = 36
    cs_ry = int(round(cs_l * sy))
    cs_rx = int(round(cs_l * sx))

    records: List[Dict[str, Any]] = []
    # Stride dry classes so we keep dataset compact & balanced; sample every wet frame
    dry_stride_counter = 0

    for fname in common_names:
        fnum = int(Path(fname).stem)
        if fnum <= train_max_frame:
            split = 0  # train
        elif fnum >= eval_min_frame:
            split = 1  # eval
        else:
            continue  # strict 45-frame exclusion buffer

        lid = np.asarray(Image.open(io.BytesIO(lidl_z.read(lidl_map[fname]))))
        rid = np.asarray(Image.open(io.BytesIO(ridl_z.read(ridl_map[fname]))))

        # Check co-observed wet hazard classes (water=6, mud=33, puddle=31)
        wet_found: List[int] = []
        for cid in (33, 31, 6):
            if int((lid == cid).sum()) >= 350 and int((rid == cid).sum()) >= 700:
                wet_found.append(cid)

        # Check co-observed dry terrain classes (dirt=1, grass=3, mulch=35, gravel=36)
        dry_found: List[int] = []
        if not wet_found:
            dry_stride_counter += 1
            if dry_stride_counter % 4 != 0:
                continue
        for cid in (1, 3, 35, 36):
            if int((lid == cid).sum()) >= 2500 and int((rid == cid).sum()) >= 10000:
                dry_found.append(cid)

        if not wet_found and not dry_found:
            continue

        lwir_img = np.asarray(Image.open(io.BytesIO(lwir_z.read(lwir_map[fname]))))
        rgb_img = np.asarray(Image.open(io.BytesIO(rgb_z.read(rgb_map[fname]))))

        # Spatially co-located equal-FOV crops (36x36 LWIR <-> T-mapped cs_ry x cs_rx RGB -> 96x96)
        for cid in wet_found:
            pair = _extract_colocated_pure_pair(
                lwir_img, lid, rgb_img, rid, cid, cs_l, spatial_transform, min_purity=0.55, rng=rng
            )
            if pair is not None:
                l_crop, r_crop, l_pur, r_pur, l_ctr, r_ctr = pair
                records.append(
                    {
                        "frame_num": fnum,
                        "split": split,
                        "class_id": cid,
                        "is_wet": 1,
                        "lwir_patch": _resize_rgb_u8(l_crop, patch_size),
                        "rgb_patch": _resize_rgb_u8(r_crop, patch_size),
                        "lwir_purity": l_pur,
                        "rgb_purity": r_pur,
                        "lwir_cy": l_ctr[0],
                        "lwir_cx": l_ctr[1],
                        "rgb_cy": r_ctr[0],
                        "rgb_cx": r_ctr[1],
                    }
                )

        # Extract up to 1 pure spatially co-located dry crop per selected frame
        if dry_found:
            # Prefer rarer classes (mulch, gravel, dirt) over ubiquitous grass
            prio = sorted(dry_found, key=lambda c: {35: 0, 36: 1, 1: 2, 3: 3}.get(c, 9))
            cid = prio[0] if rng.random() < 0.72 else int(rng.choice(dry_found))
            pair = _extract_colocated_pure_pair(
                lwir_img, lid, rgb_img, rid, cid, cs_l, spatial_transform, min_purity=0.70, rng=rng
            )
            if pair is not None:
                l_crop, r_crop, l_pur, r_pur, l_ctr, r_ctr = pair
                records.append(
                    {
                        "frame_num": fnum,
                        "split": split,
                        "class_id": cid,
                        "is_wet": 0,
                        "lwir_patch": _resize_rgb_u8(l_crop, patch_size),
                        "rgb_patch": _resize_rgb_u8(r_crop, patch_size),
                        "lwir_purity": l_pur,
                        "rgb_purity": r_pur,
                        "lwir_cy": l_ctr[0],
                        "lwir_cx": l_ctr[1],
                        "rgb_cy": r_ctr[0],
                        "rgb_cx": r_ctr[1],
                    }
                )

    lwir_z.close()
    lidl_z.close()
    rgb_z.close()
    ridl_z.close()

    if not records:
        raise RuntimeError("No valid co-observed GO patches extracted!")

    frame_nums = np.array([r["frame_num"] for r in records], dtype=np.int32)
    splits = np.array([r["split"] for r in records], dtype=np.int32)
    class_ids = np.array([r["class_id"] for r in records], dtype=np.int32)
    is_wet = np.array([r["is_wet"] for r in records], dtype=np.int32)
    lwir_patches = np.stack([r["lwir_patch"] for r in records], axis=0)
    rgb_patches = np.stack([r["rgb_patch"] for r in records], axis=0)
    lwir_purity = np.array([r["lwir_purity"] for r in records], dtype=np.float32)
    rgb_purity = np.array([r["rgb_purity"] for r in records], dtype=np.float32)
    lwir_centers_yx = np.array([[r["lwir_cy"], r["lwir_cx"]] for r in records], dtype=np.int32)
    rgb_centers_yx = np.array([[r["rgb_cy"], r["rgb_cx"]] for r in records], dtype=np.int32)

    # Zero-leakage assertion: train frames and eval frames strictly disjoint with >= 45-frame gap
    tr_frames = set(frame_nums[splits == 0].tolist())
    ev_frames = set(frame_nums[splits == 1].tolist())
    assert len(tr_frames & ev_frames) == 0, "Train/eval frame overlap detected!"
    assert max(tr_frames) + 45 <= min(ev_frames), "Buffer gap violated!"

    tmp_npz = out_bundle.with_suffix(".npz.tmp")
    with open(tmp_npz, "wb") as f:
        np.savez_compressed(
            f,
            frame_nums=frame_nums,
            splits=splits,
            class_ids=class_ids,
            is_wet=is_wet,
            lwir_patches=lwir_patches,
            rgb_patches=rgb_patches,
            lwir_purity=lwir_purity,
            rgb_purity=rgb_purity,
            lwir_centers_yx=lwir_centers_yx,
            rgb_centers_yx=rgb_centers_yx,
            spatial_transform_sy_sx_by_bx=np.array([sy, sx, by, bx], dtype=np.float64),
            train_pixel_agreement=np.array([train_pixel_agreement], dtype=np.float32),
            crop_hw_lwir=np.array([cs_l, cs_l], dtype=np.int32),
            crop_hw_rgb=np.array([cs_ry, cs_rx], dtype=np.int32),
        )
    os.replace(tmp_npz, out_bundle)

    # Save crisp visual audit preview grid (6 wet + 6 dry spatially co-located pairs: LWIR top, RGB bottom)
    wet_idxs = np.where(is_wet == 1)[0]
    dry_idxs = np.where(is_wet == 0)[0]
    pick_w = wet_idxs[np.linspace(0, len(wet_idxs) - 1, min(6, len(wet_idxs)), dtype=int)]
    pick_d = dry_idxs[np.linspace(0, len(dry_idxs) - 1, min(6, len(dry_idxs)), dtype=int)]
    picks = np.concatenate([pick_w, pick_d])
    row_l = np.concatenate([lwir_patches[i] for i in picks], axis=1)
    row_r = np.concatenate([rgb_patches[i] for i in picks], axis=1)
    grid = np.concatenate([row_l, row_r], axis=0)
    Image.fromarray(grid).save(preview_path, optimize=True)

    summary = {
        "dataset": "GO_Great_Outdoors_Warthog_280kg",
        "bundle_path": str(out_bundle),
        "bundle_mb": round(out_bundle.stat().st_size / 1e6, 2),
        "preview_path": str(preview_path),
        "elapsed_sec": round(time.time() - t0, 2),
        "total_patches": int(len(records)),
        "train_patches": int((splits == 0).sum()),
        "eval_patches": int((splits == 1).sum()),
        "train_wet": int(((splits == 0) & (is_wet == 1)).sum()),
        "train_dry": int(((splits == 0) & (is_wet == 0)).sum()),
        "eval_wet": int(((splits == 1) & (is_wet == 1)).sum()),
        "eval_dry": int(((splits == 1) & (is_wet == 0)).sum()),
        "buffer_gap_frames": int(min(ev_frames) - max(tr_frames) - 1),
        "leak_free": True,
        "spatial_co_located": True,
        "spatial_transform_sy_sx_by_bx": [round(sy, 4), round(sx, 4), round(by, 2), round(bx, 2)],
        "train_pixel_agreement": round(train_pixel_agreement, 4),
        "crop_hw_lwir": [cs_l, cs_l],
        "crop_hw_rgb": [cs_ry, cs_rx],
        "class_counts": {
            GO_CLASS_NAMES.get(int(c), str(int(c))): int((class_ids == c).sum())
            for c in sorted(set(class_ids.tolist()))
        },
        "mean_lwir_purity": round(float(lwir_purity.mean()), 4),
        "mean_rgb_purity": round(float(rgb_purity.mean()), 4),
    }
    return summary


# ---------------------------------------------------------------------------
# Dataset 2: M2P2 (Clearpath Husky A200 50 kg, 1280x1024 LWIR + Stereo RGB)
# ---------------------------------------------------------------------------

def _nearest_series(
    times: np.ndarray,
    vals: np.ndarray,
    t_query: float,
    max_dt: float = 0.5,
) -> Optional[np.ndarray]:
    if len(times) == 0:
        return None
    idx = int(np.searchsorted(times, t_query))
    best_i = -1
    best_dt = max_dt
    for cand in (idx - 1, idx):
        if 0 <= cand < len(times):
            dt = abs(float(times[cand]) - t_query)
            if dt <= best_dt:
                best_dt = dt
                best_i = cand
    if best_i < 0:
        return None
    return vals[best_i]


def _extract_forward_ground_patch(
    img_arr: np.ndarray,
    patch_size: int = 96,
    y_frac: Tuple[float, float] = (0.56, 0.88),
    x_frac: Tuple[float, float] = (0.30, 0.70),
) -> np.ndarray:
    """Crop forward ground corridor strictly ahead of Husky bumper (zero sky/chassis)."""
    H, W = img_arr.shape[:2]
    y0, y1 = int(round(H * y_frac[0])), int(round(H * y_frac[1]))
    x0, x1 = int(round(W * x_frac[0])), int(round(W * x_frac[1]))
    crop = img_arr[y0:y1, x0:x1]
    return _resize_rgb_u8(crop, patch_size)


def _parse_single_m2p2_bag(
    bag_path: Path,
    site: str,
    split: int,
    patch_size: int,
    sample_hz: float,
    lead_sec: float,
    horizon_sec: float,
    min_cmd_speed: float,
) -> Tuple[str, List[Dict[str, Any]], Dict[str, int]]:
    enforce_nice_ge_10()
    lwir_frames: List[Tuple[float, bytes]] = []
    rgb_frames: List[Tuple[float, bytes]] = []
    cmd_list: List[Tuple[float, float, float]] = []
    odom_list: List[Tuple[float, float, float, float, float]] = []
    imu_list: List[Tuple[float, float, float, float, float]] = []
    gnss_vel_list: List[Tuple[float, float]] = []

    for topic, mtype, bag_t, payload in iter_ros1_bag_messages(bag_path, M2P2_WANTED_TOPICS):
        if topic == "/sensor_suite/lwir/lwir/image_raw/compressed":
            st, _fmt, data = decode_compressed_image(payload)
            lwir_frames.append((bag_t if st <= 0 else st, data))
        elif topic == "/sensor_suite/left_camera_optical/image_color/compressed":
            st, _fmt, data = decode_compressed_image(payload)
            rgb_frames.append((bag_t if st <= 0 else st, data))
        elif topic == "/husky_velocity_controller/cmd_vel_out":
            st, lx, az = decode_twist_stamped(payload)
            cmd_list.append((bag_t if st <= 0 else st, lx, az))
        elif topic == "/husky_velocity_controller/odom":
            st, px, py, vx, vy, wz = decode_odometry(payload)
            odom_list.append((bag_t if st <= 0 else st, vx, wz, px, py))
        elif topic in ("/sensor_suite/witmotion_imu/imu", "/sensor_suite/ouster/imu"):
            st, wx, wy, wz, ax, ay, az = decode_imu(payload)
            imu_list.append((bag_t if st <= 0 else st, wz, ax, ay, az))
        elif topic == "/sensor_suite/f9p_rover/fix_velocity":
            st, vx, vy, vz = decode_twist_cov_stamped(payload)
            gnss_vel_list.append((bag_t if st <= 0 else st, math.hypot(vx, vy)))

    lwir_frames.sort(key=lambda x: x[0])
    rgb_frames.sort(key=lambda x: x[0])
    cmd_arr = np.array(sorted(cmd_list, key=lambda x: x[0]), dtype=np.float64) if cmd_list else np.zeros((0, 3))
    odom_arr = np.array(sorted(odom_list, key=lambda x: x[0]), dtype=np.float64) if odom_list else np.zeros((0, 5))
    imu_arr = np.array(sorted(imu_list, key=lambda x: x[0]), dtype=np.float64) if imu_list else np.zeros((0, 5))
    gnss_arr = np.array(sorted(gnss_vel_list, key=lambda x: x[0]), dtype=np.float64) if gnss_vel_list else np.zeros((0, 2))

    rgb_times = np.array([x[0] for x in rgb_frames], dtype=np.float64)
    min_dt_sample = 1.0 / max(sample_hz, 0.1)
    last_kept_t = -1e18
    samples: List[Dict[str, Any]] = []

    for lt, lbytes in lwir_frames:
        if lt - last_kept_t < min_dt_sample:
            continue
        r_idx = int(np.searchsorted(rgb_times, lt))
        best_r = -1
        best_rdt = 0.25
        for cand in (r_idx - 1, r_idx):
            if 0 <= cand < len(rgb_times):
                rdt = abs(float(rgb_times[cand]) - lt)
                if rdt <= best_rdt:
                    best_rdt = rdt
                    best_r = cand
        if best_r < 0:
            continue

        # Future traversal window [t + lead_sec, t + lead_sec + horizon_sec]
        t_w0 = lt + lead_sec
        t_w1 = t_w0 + horizon_sec
        cmd_m = (cmd_arr[:, 0] >= t_w0) & (cmd_arr[:, 0] <= t_w1) if len(cmd_arr) else np.zeros(0, dtype=bool)
        odom_m = (odom_arr[:, 0] >= t_w0) & (odom_arr[:, 0] <= t_w1) if len(odom_arr) else np.zeros(0, dtype=bool)
        imu_m = (imu_arr[:, 0] >= t_w0) & (imu_arr[:, 0] <= t_w1) if len(imu_arr) else np.zeros(0, dtype=bool)
        gnss_m = (gnss_arr[:, 0] >= t_w0) & (gnss_arr[:, 0] <= t_w1) if len(gnss_arr) else np.zeros(0, dtype=bool)

        if int(imu_m.sum()) < 5 or (int(odom_m.sum()) < 2 and int(gnss_m.sum()) < 2):
            continue

        v_odom_mean = float(np.mean(np.abs(odom_arr[odom_m, 1]))) if int(odom_m.sum()) >= 2 else 0.0
        w_odom_mean = float(np.mean(odom_arr[odom_m, 2])) if int(odom_m.sum()) >= 2 else 0.0
        # Future-window cmd_vel used ONLY as denominator fallback in target label construction (NEVER as input feature!)
        v_cmd_future = float(np.mean(np.abs(cmd_arr[cmd_m, 1]))) if int(cmd_m.sum()) >= 2 else v_odom_mean
        w_cmd_future = float(np.mean(cmd_arr[cmd_m, 2])) if int(cmd_m.sum()) >= 2 else w_odom_mean
        v_gnss_mean = float(np.mean(gnss_arr[gnss_m, 1])) if int(gnss_m.sum()) >= 2 else -1.0

        # Require actual physical motion (either wheel odom or RTK GNSS velocity >= min_cmd_speed)
        if max(v_odom_mean, v_gnss_mean) < min_cmd_speed:
            continue

        # Clean physical longitudinal slip:
        # 1) When wheel encoders are active (v_odom > 0.05) & GNSS available: wheel-odom vs RTK-GNSS ground speed
        # 2) When wheel encoder froze (v_odom <= 0.05) & cmd_vel_out + GNSS active: cmd_vel_out vs RTK-GNSS ground speed
        # 3) Fallback if GNSS absent: cmd_vel_out vs wheel-odom
        if v_odom_mean > 0.05 and v_gnss_mean >= 0.0:
            slip_long = abs(v_odom_mean - v_gnss_mean) / max(v_odom_mean, v_gnss_mean, 0.25)
        elif v_cmd_future > 0.05 and v_gnss_mean >= 0.0:
            slip_long = abs(v_cmd_future - v_gnss_mean) / max(v_cmd_future, v_gnss_mean, 0.25)
        else:
            slip_long = abs(v_cmd_future - v_odom_mean) / max(v_cmd_future, 0.25)
        slip_long = float(np.clip(slip_long, 0.0, 1.5))

        w_imu_mean = float(np.mean(imu_arr[imu_m, 1]))
        ref_w = w_odom_mean if v_odom_mean > 0.05 else w_cmd_future
        slip_yaw = float(np.clip(abs(ref_w - w_imu_mean) / max(abs(ref_w), abs(w_imu_mean), 0.25), 0.0, 1.5))

        imu_ax_std = float(np.std(imu_arr[imu_m, 2]))
        imu_ay_std = float(np.std(imu_arr[imu_m, 3]))
        imu_az_std = float(np.std(imu_arr[imu_m, 4]))
        imu_rough = float(math.sqrt(imu_ax_std**2 + imu_ay_std**2 + imu_az_std**2))

        # Strictly causal past proprioception ONLY from [t - 2.0s, t - 0.05s] (ZERO future/frame-t leak!)
        p_cmd_m = (cmd_arr[:, 0] >= lt - 2.0) & (cmd_arr[:, 0] < lt - 0.05) if len(cmd_arr) else np.zeros(0, dtype=bool)
        p_odom_m = (odom_arr[:, 0] >= lt - 2.0) & (odom_arr[:, 0] < lt - 0.05)
        p_imu_m = (imu_arr[:, 0] >= lt - 2.0) & (imu_arr[:, 0] < lt - 0.05)
        past_v = float(np.mean(np.abs(odom_arr[p_odom_m, 1]))) if int(p_odom_m.sum()) >= 2 else 0.0
        past_w = float(np.mean(odom_arr[p_odom_m, 2])) if int(p_odom_m.sum()) >= 2 else 0.0
        past_v_cmd = float(np.mean(np.abs(cmd_arr[p_cmd_m, 1]))) if int(p_cmd_m.sum()) >= 2 else past_v
        past_rough = (
            float(math.sqrt(np.var(imu_arr[p_imu_m, 2]) + np.var(imu_arr[p_imu_m, 3]) + np.var(imu_arr[p_imu_m, 4])))
            if int(p_imu_m.sum()) >= 5
            else 0.0
        )
        past_proprio = np.array([past_v, past_w, past_rough, past_v_cmd], dtype=np.float32)

        try:
            l_raw = np.asarray(Image.open(io.BytesIO(lbytes)))
            r_raw = np.asarray(Image.open(io.BytesIO(rgb_frames[best_r][1])))
        except Exception:
            continue

        # STRICTLY CAUSAL (`tau <= lt`) command & velocity for lookahead ROI alignment and action conditioning
        # (ZERO reads of future [lt + lead_sec, lt + lead_sec + horizon_sec] realized GNSS/odom velocities!)
        c_cmd_m = (cmd_arr[:, 0] >= lt - 0.50) & (cmd_arr[:, 0] <= lt) if len(cmd_arr) else np.zeros(0, dtype=bool)
        causal_v_cmd = float(np.mean(np.abs(cmd_arr[c_cmd_m, 1]))) if int(c_cmd_m.sum()) >= 1 else past_v_cmd
        causal_w_cmd = float(np.mean(cmd_arr[c_cmd_m, 2])) if int(c_cmd_m.sum()) >= 1 else past_w

        v_causal_align = max(causal_v_cmd, past_v, 0.15)
        t_mid = lead_sec + 0.5 * horizon_sec
        est_contact_dist_m = float(v_causal_align * t_mid)
        est_heading_shift_rad = float(causal_w_cmd * t_mid)
        dist_norm = float(np.clip((est_contact_dist_m - 1.0) / 2.8, 0.0, 1.0))
        row_center_frac = 0.72 - 0.16 * dist_norm
        col_center_frac = float(np.clip(0.50 - 0.18 * est_heading_shift_rad, 0.32, 0.68))

        # Apply identical causal row/col fractional shift to BOTH LWIR and RGB so cross-modal spatial co-location holds
        y_lo, y_hi = max(0.36, row_center_frac - 0.16), min(0.92, row_center_frac + 0.16)
        x_lo, x_hi = max(0.12, col_center_frac - 0.20), min(0.88, col_center_frac + 0.20)
        lH, lW = l_raw.shape[:2]
        l_crop_raw = l_raw[int(round(lH * y_lo)) : int(round(lH * y_hi)), int(round(lW * x_lo)) : int(round(lW * x_hi))]
        l_patch = _resize_rgb_u8(_normalize_lwir_to_u8_rgb(l_crop_raw), patch_size)
        r_patch = _extract_forward_ground_patch(r_raw, patch_size=patch_size, y_frac=(y_lo, y_hi), x_frac=(x_lo, x_hi))

        # Exact 4-D schema matching ACTION_CONDITIONED_EXPERIENCE_DTYPE: [v_cmd_mps, yaw_rate_rps, duration_s, mode(0=wheeled)]
        action_summary = np.array([causal_v_cmd, causal_w_cmd, float(horizon_sec), 0.0], dtype=np.float32)

        samples.append(
            {
                "site": site,
                "bag": bag_path.name,
                "split": split,
                "timestamp": float(lt),
                "lwir_patch": l_patch,
                "rgb_patch": r_patch,
                "slip_long": slip_long,
                "slip_yaw": slip_yaw,
                "imu_roughness": imu_rough,
                "v_cmd": causal_v_cmd,
                "w_cmd": causal_w_cmd,
                "v_odom": v_odom_mean,
                "w_odom": w_odom_mean,
                "est_contact_dist_m": est_contact_dist_m,
                "action_summary": action_summary,
                "past_proprio": past_proprio,
            }
        )
        last_kept_t = lt

    stats = {"bags": 1, "samples": len(samples), "lwir_raw": len(lwir_frames), "rgb_raw": len(rgb_frames)}
    return site, samples, stats


def prepare_m2p2_husky(
    bags_dir: Path = DEFAULT_M2P2_BAGS_DIR,
    out_bundle: Path = DEFAULT_CACHE_DIR / "m2p2_husky_lwir_bundle.npz",
    preview_path: Path = DEFAULT_PREVIEW_DIR / "m2p2_husky_patches_preview.png",
    patch_size: int = 96,
    sample_hz: float = 2.0,
    lead_sec: float = 0.5,
    horizon_sec: float = 1.5,
    min_cmd_speed: float = 0.12,
) -> Dict[str, Any]:
    """Parse multi-site M2P2 ROS1 .bag chunks in parallel into leak-free cross-site slip bundle."""
    from concurrent.futures import ProcessPoolExecutor

    bags_dir = require_nas_path(bags_dir)
    out_bundle = require_nas_path(out_bundle)
    preview_path = require_nas_path(preview_path)
    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    preview_path.parent.mkdir(parents=True, exist_ok=True)

    bag_files = sorted(bags_dir.glob("*/*.bag"))
    if not bag_files:
        raise FileNotFoundError(f"No .bag files found under {bags_dir}")

    t0 = time.time()
    jobs: List[Tuple[Path, str, int]] = []
    for bp in bag_files:
        site = bp.parent.name
        if site in M2P2_TRAIN_SITES:
            jobs.append((bp, site, 0))
        elif site in M2P2_EVAL_SITES:
            jobs.append((bp, site, 1))

    all_samples: List[Dict[str, Any]] = []
    site_stats: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(4, max(1, len(jobs)))) as ex:
        futs = [
            ex.submit(
                _parse_single_m2p2_bag,
                bp, site, split, patch_size, sample_hz, lead_sec, horizon_sec, min_cmd_speed,
            )
            for bp, site, split in jobs
        ]
        for fut in futs:
            site, samples, st = fut.result()
            all_samples.extend(samples)
            entry = site_stats.setdefault(site, {"bags": 0, "samples": 0, "lwir_raw": 0, "rgb_raw": 0})
            for k, v in st.items():
                entry[k] += v

    if not all_samples:
        raise RuntimeError("No valid M2P2 samples extracted!")

    splits = np.array([s["split"] for s in all_samples], dtype=np.int32)
    sites = np.array([s["site"] for s in all_samples], dtype="<U32")
    bags = np.array([s["bag"] for s in all_samples], dtype="<U64")
    timestamps = np.array([s["timestamp"] for s in all_samples], dtype=np.float64)
    lwir_patches = np.stack([s["lwir_patch"] for s in all_samples], axis=0)
    rgb_patches = np.stack([s["rgb_patch"] for s in all_samples], axis=0)
    slip_long = np.array([s["slip_long"] for s in all_samples], dtype=np.float32)
    slip_yaw = np.array([s["slip_yaw"] for s in all_samples], dtype=np.float32)
    imu_roughness = np.array([s["imu_roughness"] for s in all_samples], dtype=np.float32)
    v_cmd = np.array([s["v_cmd"] for s in all_samples], dtype=np.float32)
    w_cmd = np.array([s["w_cmd"] for s in all_samples], dtype=np.float32)
    v_odom = np.array([s["v_odom"] for s in all_samples], dtype=np.float32)
    w_odom = np.array([s["w_odom"] for s in all_samples], dtype=np.float32)
    est_contact_dist_m = np.array([s["est_contact_dist_m"] for s in all_samples], dtype=np.float32)
    action_summary = np.stack([s["action_summary"] for s in all_samples], axis=0)
    past_proprio = np.stack([s["past_proprio"] for s in all_samples], axis=0)

    # Fit composite slip/traction risk z-score & binary threshold STRICTLY on Train Sites (zero leakage!)
    tr_mask = splits == 0
    ev_mask = splits == 1
    assert int(tr_mask.sum()) >= 20 and int(ev_mask.sum()) >= 20, f"Insufficient train/eval M2P2 samples: {tr_mask.sum()} / {ev_mask.sum()}"
    assert len(set(sites[tr_mask].tolist()) & set(sites[ev_mask].tolist())) == 0, "Site leakage detected!"

    sl_mu, sl_sd = float(slip_long[tr_mask].mean()), max(float(slip_long[tr_mask].std()), 1e-4)
    sy_mu, sy_sd = float(slip_yaw[tr_mask].mean()), max(float(slip_yaw[tr_mask].std()), 1e-4)
    ir_mu, ir_sd = float(imu_roughness[tr_mask].mean()), max(float(imu_roughness[tr_mask].std()), 1e-4)

    # Continuous physical slip-traction risk score (z-standardized strictly by Train statistics)
    z_long = (slip_long - sl_mu) / sl_sd
    z_yaw = (slip_yaw - sy_mu) / sy_sd
    z_rough = (imu_roughness - ir_mu) / ir_sd
    slip_risk_score = (0.50 * z_long + 0.25 * z_yaw + 0.25 * z_rough).astype(np.float32)
    # Train-fitted 65th percentile threshold (high-slip / degraded-traction hazard = 1)
    risk_thresh = float(np.percentile(slip_risk_score[tr_mask], 65.0))
    high_slip_label = (slip_risk_score >= risk_thresh).astype(np.int32)

    tmp_npz = out_bundle.with_suffix(".npz.tmp")
    with open(tmp_npz, "wb") as f:
        np.savez_compressed(
            f,
            splits=splits,
            sites=sites,
            bags=bags,
            timestamps=timestamps,
            lwir_patches=lwir_patches,
            rgb_patches=rgb_patches,
            slip_long=slip_long,
            slip_yaw=slip_yaw,
            imu_roughness=imu_roughness,
            slip_risk_score=slip_risk_score,
            high_slip_label=high_slip_label,
            v_cmd=v_cmd,
            w_cmd=w_cmd,
            v_odom=v_odom,
            w_odom=w_odom,
            est_contact_dist_m=est_contact_dist_m,
            action_summary=action_summary,
            past_proprio=past_proprio,
            train_risk_threshold=np.array([risk_thresh], dtype=np.float32),
            lead_sec=np.array([lead_sec], dtype=np.float32),
            horizon_sec=np.array([horizon_sec], dtype=np.float32),
        )
    os.replace(tmp_npz, out_bundle)

    # Save visual audit preview grid (12 evenly spaced samples across sites: LWIR top, RGB bottom)
    picks = np.linspace(0, len(all_samples) - 1, min(12, len(all_samples)), dtype=int)
    row_l = np.concatenate([lwir_patches[i] for i in picks], axis=1)
    row_r = np.concatenate([rgb_patches[i] for i in picks], axis=1)
    Image.fromarray(np.concatenate([row_l, row_r], axis=0)).save(preview_path, optimize=True)

    return {
        "dataset": "M2P2_Clearpath_Husky_A200_50kg",
        "bundle_path": str(out_bundle),
        "bundle_mb": round(out_bundle.stat().st_size / 1e6, 2),
        "preview_path": str(preview_path),
        "elapsed_sec": round(time.time() - t0, 2),
        "total_samples": int(len(all_samples)),
        "train_samples": int(tr_mask.sum()),
        "eval_samples": int(ev_mask.sum()),
        "train_high_slip": int(high_slip_label[tr_mask].sum()),
        "eval_high_slip": int(high_slip_label[ev_mask].sum()),
        "train_sites": sorted(set(sites[tr_mask].tolist())),
        "eval_sites": sorted(set(sites[ev_mask].tolist())),
        "leak_free": True,
        "site_stats": site_stats,
        "train_risk_threshold": round(risk_thresh, 4),
        "mean_slip_long_train": round(sl_mu, 4),
        "mean_slip_long_eval": round(float(slip_long[ev_mask].mean()), 4),
        "mean_imu_rough_train": round(ir_mu, 4),
        "mean_imu_rough_eval": round(float(imu_roughness[ev_mask].mean()), 4),
    }


def main() -> None:
    enforce_nice_ge_10()
    parser = argparse.ArgumentParser(description="Prepare M2P2 Husky & GO Warthog Real LWIR Bundles")
    parser.add_argument("--dataset", choices=["all", "go", "m2p2", "inspect-bag"], default="all")
    parser.add_argument("--bag-path", type=Path, default=None)
    parser.add_argument("--go-zips-dir", type=Path, default=DEFAULT_GO_ZIPS_DIR)
    parser.add_argument("--m2p2-bags-dir", type=Path, default=DEFAULT_M2P2_BAGS_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()

    if args.dataset == "inspect-bag":
        if args.bag_path is None:
            raise SystemExit("--bag-path required for --dataset inspect-bag")
        print(json.dumps(inspect_ros1_bag_topics(args.bag_path), indent=2))
        return

    out: Dict[str, Any] = {}
    if args.dataset in ("all", "go"):
        out["go"] = prepare_go_great_outdoors(
            zips_dir=args.go_zips_dir,
            out_bundle=args.cache_dir / "go_warthog_lwir_rgb_bundle.npz",
        )
    if args.dataset in ("all", "m2p2"):
        out["m2p2"] = prepare_m2p2_husky(
            bags_dir=args.m2p2_bags_dir,
            out_bundle=args.cache_dir / "m2p2_husky_lwir_bundle.npz",
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
