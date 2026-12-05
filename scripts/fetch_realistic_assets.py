#!/usr/bin/env python3
"""Idempotent downloader and SHA-256 verifier for Phase 2 realistic_v1 assets.

Caches all realistic 3D robot models, 4K HDRI skies, Poly Haven CC0 2K PBR texture
sets, and MuJoCo Menagerie Unitree Go2 meshes locally under:
    /mnt/nas/zhiweiw/projects/embodied_sim/assets/

Design guarantees:
  - Enforces strict NAS containment under `/mnt/nas/zhiweiw/projects/embodied_sim/assets`.
  - Uses explicit HTTPS proxy (`https_proxy` / `HTTPS_PROXY`, defaulting to
    `http://127.0.0.1:18809`) with allowlisted upstream hosts only.
  - Performs atomic writes (`.part.<pid>` -> validation -> `os.replace`) and validates
    non-empty size, file format signatures (JPEG/HDR/USD/XML/OBJ/STL), and upstream MD5
    (for Poly Haven textures).
  - Inspects downloaded NVIDIA Isaac USD files recursively via OpenUSD `pxr.Sdf`
    (directly if running under Isaac Sim Python, or via CPU-only `SKIP_VRAM_CHECK=1`
    `docker/run_isaac.sh` helper) to download every referenced relative USD layer,
    material, and texture dependency.
  - Writes a canonical SHA-256 manifest to `assets/realistic_assets_manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

NAS_USER_ROOT = Path("/mnt/nas/zhiweiw").resolve()
PROJECT_ROOT = (NAS_USER_ROOT / "projects" / "embodied_sim").resolve()
ASSETS_ROOT = (PROJECT_ROOT / "assets").resolve()
MANIFEST_PATH = ASSETS_ROOT / "realistic_assets_manifest.json"
RUN_ISAAC_SH = PROJECT_ROOT / "docker" / "run_isaac.sh"
ISAAC_PYTHON_SH = NAS_USER_ROOT / "envs" / "isaac_sim_4.5.0" / "python.sh"

DEFAULT_PROXY = "http://127.0.0.1:18809"

ALLOWED_HOSTS: Set[str] = {
    "omniverse-content-production.s3-us-west-2.amazonaws.com",
    "api.polyhaven.com",
    "dl.polyhaven.org",
    "raw.githubusercontent.com",
}

ISAAC_USD_ASSETS: List[Tuple[str, str, str]] = [
    (
        "robot_go2_usd",
        "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
        "Assets/Isaac/4.5/Isaac/Robots/Unitree/Go2/go2.usd",
        "robots/go2/go2.usd",
    ),
    (
        "robot_m350_usd",
        "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
        "Assets/Isaac/4.5/Isaac/Robots/Quadcopter/quadcopter.usd",
        "robots/m350/quadcopter.usd",
    ),
]

SKY_HDRI_ASSETS: List[Tuple[str, str, str]] = [
    (
        "sky_hdri_clear",
        "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
        "Assets/Isaac/4.5/NVIDIA/Assets/Skies/Clear/noon_grass_4k.hdr",
        "skies/noon_grass_4k.hdr",
    ),
    (
        "sky_hdri_cloudy",
        "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
        "Assets/Isaac/4.5/NVIDIA/Assets/Skies/Cloudy/kloofendal_48d_partly_cloudy_4k.hdr",
        "skies/kloofendal_48d_partly_cloudy_4k.hdr",
    ),
    (
        "sky_hdri_storm",
        "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
        "Assets/Isaac/4.5/NVIDIA/Assets/Skies/Storm/approaching_storm_4k.hdr",
        "skies/approaching_storm_4k.hdr",
    ),
]

POLYHAVEN_TEXTURE_IDS: List[str] = [
    "asphalt_02",
    "cobblestone_floor_05",
    "brown_mud_02",
    "grass_path_2",
    "concrete_floor_02",
    "rocky_terrain_02",
    "cardboard_box_01",
    "corrugated_iron",
]

POLYHAVEN_CHANNELS: List[Tuple[str, str]] = [
    ("Diffuse", "diffuse.jpg"),
    ("nor_gl", "nor_gl.jpg"),
    ("Rough", "rough.jpg"),
]

MENAGERIE_GO2_BASE_URL = (
    "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main/unitree_go2/"
)


def _enforce_under_root(path: Path, root: Path = ASSETS_ROOT) -> Path:
    """Resolve target path and verify strict containment under `root` with no symlinks."""
    resolved_root = root.resolve()
    # Reject symlinks anywhere along existing prefixes below root
    cur = Path(path)
    for part in [cur, *cur.parents]:
        if part == resolved_root:
            break
        if part.is_symlink():
            raise ValueError(f"Refusing symlink path component: '{part}'")
    resolved = cur.resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ValueError(
            f"Refusing path outside '{resolved_root}': resolved target is '{resolved}'"
        )
    return resolved


def _validate_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"Refusing non-HTTPS URL: '{url}'")
    if parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"Refusing host '{parsed.hostname}' outside allowlist: '{url}'")


class _AllowlistedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail closed if any HTTP redirect leaves the HTTPS host allowlist."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        _validate_url(resolved)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _build_opener(proxy_url: str) -> urllib.request.OpenerDirector:
    handlers: List[urllib.request.BaseHandler] = [_AllowlistedRedirectHandler()]
    if proxy_url:
        handlers.append(
            urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        )
    opener = urllib.request.build_opener(*handlers)
    opener.addheaders = [("User-Agent", "sc2i-embodied-sim-asset-fetcher/2.0")]
    return opener


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_file_format(path: Path, expected_suffix: Optional[str] = None) -> None:
    """Validate non-empty size and basic format signature for downloaded assets."""
    if not path.is_file():
        raise ValueError(f"Expected file does not exist: {path}")
    size = path.stat().st_size
    if size <= 0:
        raise ValueError(f"File is empty (0 bytes): {path}")

    suffix = (expected_suffix if expected_suffix is not None else path.suffix).lower()
    with path.open("rb") as f:
        head = f.read(64)

    if suffix in (".jpg", ".jpeg"):
        if not head.startswith(b"\xff\xd8\xff"):
            raise ValueError(f"Invalid JPEG header in {path}")
        try:
            from PIL import Image

            with Image.open(path) as img:
                img.verify()
        except ImportError:
            pass
    elif suffix == ".png":
        if not head.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Invalid PNG header in {path}")
    elif suffix == ".hdr":
        if not (head.startswith(b"#?RADIANCE") or head.startswith(b"#?RGBE")):
            raise ValueError(f"Invalid Radiance HDR header in {path}: {head[:24]!r}")
    elif suffix in (".usd", ".usdc", ".usda"):
        if not (head.startswith(b"PXR-USDC") or head.lstrip().startswith(b"#usda")):
            raise ValueError(f"Invalid USD header in {path}: {head[:24]!r}")
    elif suffix == ".xml":
        ET.parse(str(path))
    elif suffix in (".obj", ".stl"):
        if size < 16:
            raise ValueError(f"Suspiciously tiny mesh file ({size} B): {path}")


def _fetch_bytes(
    opener: urllib.request.OpenerDirector,
    url: str,
    timeout_s: float = 45.0,
    retries: int = 3,
) -> bytes:
    _validate_url(url)
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            with opener.open(url, timeout=timeout_s) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    raise urllib.error.HTTPError(url, status, "Non-200 response", resp.headers, None)
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to fetch '{url}' after {retries} attempts: {last_err}")


def _download_file(
    opener: urllib.request.OpenerDirector,
    url: str,
    dest: Path,
    *,
    force: bool = False,
    expected_md5: Optional[str] = None,
    existing_manifest_sha256: Optional[str] = None,
    timeout_s: float = 90.0,
    retries: int = 3,
) -> Tuple[str, int, bool]:
    """Download `url` to `dest` atomically. Returns `(sha256, size_bytes, downloaded_now)`."""
    safe_dest = _enforce_under_root(dest)
    _validate_url(url)

    if not force and safe_dest.is_file() and safe_dest.stat().st_size > 0:
        try:
            _validate_file_format(safe_dest)
            cur_sha = _sha256_file(safe_dest)
            md5_ok = expected_md5 is None or _md5_file(safe_dest).lower() == expected_md5.lower()
            sha_ok = (
                existing_manifest_sha256 is None
                or cur_sha.lower() == existing_manifest_sha256.lower()
            )
            if md5_ok and sha_ok:
                return cur_sha, safe_dest.stat().st_size, False
        except Exception:
            pass

    safe_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _enforce_under_root(safe_dest.parent / f".{safe_dest.name}.part.{os.getpid()}")

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            with opener.open(url, timeout=timeout_s) as resp:
                status = getattr(resp, "status", 200)
                if status != 200:
                    raise urllib.error.HTTPError(url, status, "Non-200 status", resp.headers, None)
                with tmp_path.open("wb") as out:
                    shutil.copyfileobj(resp, out, length=1024 * 256)
            if expected_md5 is not None:
                got_md5 = _md5_file(tmp_path)
                if got_md5.lower() != expected_md5.lower():
                    raise ValueError(
                        f"MD5 mismatch for {safe_dest.name}: expected {expected_md5}, got {got_md5}"
                    )
            _validate_file_format(tmp_path, expected_suffix=safe_dest.suffix)
            sha = _sha256_file(tmp_path)
            size = tmp_path.stat().st_size
            os.replace(tmp_path, safe_dest)
            return sha, size, True
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2.0 * attempt)

    raise RuntimeError(f"Failed downloading '{url}' -> '{safe_dest}': {last_err}")


def _extract_usd_asset_refs_with_pxr(usd_path: Path) -> List[str]:
    """Extract all external USD references, sublayers, payloads, and AssetPath attributes via `pxr`."""
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(str(usd_path))
    if layer is None:
        raise RuntimeError(f"pxr.Sdf.Layer.FindOrOpen failed on '{usd_path}'")

    refs: Set[str] = set()
    for ref in layer.GetExternalReferences():
        if ref:
            refs.add(str(ref))

    def _collect_asset_paths(val: object) -> None:
        if isinstance(val, Sdf.AssetPath):
            if val.path:
                refs.add(str(val.path))
        elif isinstance(val, (list, tuple)):
            for item in val:
                _collect_asset_paths(item)
        else:
            # Sdf.AssetPathArray is iterable
            try:
                if type(val).__name__ == "AssetPathArray":
                    for item in val:
                        if isinstance(item, Sdf.AssetPath) and item.path:
                            refs.add(str(item.path))
            except Exception:
                pass

    def _visit(path: "Sdf.Path") -> None:
        if path.IsPropertyPath():
            prop = layer.GetPropertyAtPath(path)
            if prop is not None:
                _collect_asset_paths(prop.default)
                if hasattr(prop, "GetInfo"):
                    try:
                        ts = prop.GetInfo("timeSamples")
                        if isinstance(ts, dict):
                            for v in ts.values():
                                _collect_asset_paths(v)
                    except Exception:
                        pass

    layer.Traverse(Sdf.Path.absoluteRootPath, _visit)
    return sorted(refs)


def _extract_usd_asset_refs(usd_path: Path) -> List[str]:
    """Inspect external USD references using `pxr` directly or via CPU-only `run_isaac.sh`."""
    safe_usd = _enforce_under_root(usd_path)
    try:
        return _extract_usd_asset_refs_with_pxr(safe_usd)
    except ImportError:
        pass

    if not RUN_ISAAC_SH.is_file() or not ISAAC_PYTHON_SH.is_file():
        raise RuntimeError(
            "OpenUSD `pxr` is unavailable in current Python and CPU-only Isaac container "
            f"launcher was not found at '{RUN_ISAAC_SH}'."
        )

    env = os.environ.copy()
    env["SKIP_VRAM_CHECK"] = "1"
    env["JOB_ID"] = f"usd_inspect_{os.getpid()}"
    cmd = [
        str(RUN_ISAAC_SH),
        f"{shlex.quote(str(ISAAC_PYTHON_SH))} {shlex.quote(str(Path(__file__).resolve()))} "
        f"--inspect-usd {shlex.quote(str(safe_usd))}",
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"USD dependency inspection failed (rc={proc.returncode}) for '{safe_usd}':\n"
            f"STDOUT:\n{proc.stdout[-1200:]}\nSTDERR:\n{proc.stderr[-1200:]}"
        )

    marker = "USD_REFS_JSON:"
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            payload = json.loads(line[len(marker):])
            if not isinstance(payload, list):
                raise RuntimeError(f"Malformed USD_REFS_JSON output: {payload!r}")
            return [str(x) for x in payload]
    raise RuntimeError(
        f"USD dependency inspection produced no '{marker}' line for '{safe_usd}':\n{proc.stdout[-1200:]}"
    )


BUILTIN_OMNI_MDLS: Set[str] = {
    "omnipbr.mdl",
    "omnipbr_clearcoat.mdl",
    "omniglass.mdl",
    "omnisurface.mdl",
    "omnisurfacelite.mdl",
    "omnisurfacepresetbase.mdl",
    "omnipbrbase.mdl",
    "usdpreviewsurface.mdl",
}


def _normalize_relative_ref(ref: str) -> Optional[str]:
    """Filter a USD asset path to a clean relative path, returning None for URIs/built-ins."""
    cleaned = ref.strip()
    if not cleaned:
        return None
    if "://" in cleaned or cleaned.startswith("omniverse:") or cleaned.startswith("/"):
        return None
    if "/" not in cleaned and cleaned.lower() in BUILTIN_OMNI_MDLS:
        return None
    return cleaned


def _fetch_usd_tree(
    opener: urllib.request.OpenerDirector,
    category: str,
    root_url: str,
    root_rel_dest: str,
    existing_map: Dict[str, str],
    records: List[Dict[str, object]],
    *,
    force: bool = False,
) -> None:
    """Download a root USD file and recursively fetch all relative external dependencies."""
    root_dest = _enforce_under_root(ASSETS_ROOT / root_rel_dest)
    root_dir = root_dest.parent
    visited_rel_dests: Set[str] = set()
    queue: List[Tuple[str, Path]] = [(root_url, root_dest)]

    while queue:
        cur_url, cur_dest = queue.pop(0)
        cur_dest = _enforce_under_root(cur_dest)
        rel_key = cur_dest.relative_to(ASSETS_ROOT).as_posix()
        if rel_key in visited_rel_dests:
            continue
        visited_rel_dests.add(rel_key)

        sha, size, downloaded = _download_file(
            opener,
            cur_url,
            cur_dest,
            force=force,
            existing_manifest_sha256=existing_map.get(rel_key),
        )
        action = "DOWNLOADED" if downloaded else "CACHED"
        print(f"  [{action}] {rel_key} ({size:,} B, sha256={sha[:12]}...)")
        records.append(
            {
                "category": category,
                "rel_path": rel_key,
                "url": cur_url,
                "size_bytes": size,
                "sha256": sha,
            }
        )

        if cur_dest.suffix.lower() in (".usd", ".usdc", ".usda"):
            refs = _extract_usd_asset_refs(cur_dest)
            parsed_cur = urllib.parse.urlparse(cur_url)
            cur_url_dir = posixpath.dirname(parsed_cur.path)

            for raw_ref in refs:
                rel_ref = _normalize_relative_ref(raw_ref)
                if rel_ref is None:
                    continue
                # Resolve URL cleanly relative to current USD's S3 directory
                norm_url_path = posixpath.normpath(posixpath.join(cur_url_dir, rel_ref))
                if not norm_url_path.startswith("/Assets/Isaac/4.5/"):
                    raise ValueError(
                        f"Refusing USD reference escaping Isaac 4.5 tree: '{raw_ref}' -> '{norm_url_path}'"
                    )
                child_url = urllib.parse.urlunparse(parsed_cur._replace(path=norm_url_path))

                # Resolve local destination relative to current USD's directory;
                # require containment under ASSETS_ROOT (and ideally under root_dir)
                child_dest = _enforce_under_root(cur_dest.parent / rel_ref, root=ASSETS_ROOT)
                if root_dir not in child_dest.parents and child_dest.parent != root_dir:
                    print(
                        f"  [INFO] External shared USD dependency resolved under assets/: "
                        f"{child_dest.relative_to(ASSETS_ROOT).as_posix()}"
                    )
                queue.append((child_url, child_dest))


def _fetch_polyhaven_pbr(
    opener: urllib.request.OpenerDirector,
    existing_map: Dict[str, str],
    records: List[Dict[str, object]],
    *,
    force: bool = False,
) -> None:
    """Download 2K JPG Diffuse / nor_gl / Rough maps for all 8 Poly Haven CC0 PBR sets."""
    for tex_id in POLYHAVEN_TEXTURE_IDS:
        api_url = f"https://api.polyhaven.com/files/{tex_id}"
        api_data = json.loads(_fetch_bytes(opener, api_url, timeout_s=30.0).decode("utf-8"))
        for channel_key, filename in POLYHAVEN_CHANNELS:
            try:
                entry = api_data[channel_key]["2k"]["jpg"]
                dl_url = str(entry["url"])
                expected_md5 = str(entry["md5"]).strip()
            except KeyError as exc:
                raise KeyError(
                    f"Poly Haven texture '{tex_id}' missing 2K JPG channel/md5 '{channel_key}'"
                ) from exc
            if not re.fullmatch(r"[0-9a-fA-F]{32}", expected_md5):
                raise ValueError(
                    f"Malformed Poly Haven MD5 for '{tex_id}/{channel_key}': {expected_md5!r}"
                )

            dest = _enforce_under_root(ASSETS_ROOT / "pbr_textures" / tex_id / filename)
            rel_key = dest.relative_to(ASSETS_ROOT).as_posix()
            sha, size, downloaded = _download_file(
                opener,
                dl_url,
                dest,
                force=force,
                expected_md5=expected_md5,
                existing_manifest_sha256=existing_map.get(rel_key),
            )
            action = "DOWNLOADED" if downloaded else "CACHED"
            print(f"  [{action}] {rel_key} ({size:,} B, sha256={sha[:12]}...)")
            records.append(
                {
                    "category": f"pbr_polyhaven_{tex_id}",
                    "rel_path": rel_key,
                    "url": dl_url,
                    "license": "CC0",
                    "size_bytes": size,
                    "sha256": sha,
                }
            )


def _fetch_go2_menagerie_mjcf(
    opener: urllib.request.OpenerDirector,
    existing_map: Dict[str, str],
    records: List[Dict[str, object]],
    *,
    force: bool = False,
) -> None:
    """Download `mujoco_menagerie` `unitree_go2` (`go2.xml`, `LICENSE`, and all referenced meshes)."""
    go2_dir = _enforce_under_root(ASSETS_ROOT / "robots" / "go2_mjcf")
    xml_url = MENAGERIE_GO2_BASE_URL + "go2.xml"
    xml_dest = _enforce_under_root(go2_dir / "go2.xml")
    xml_rel = xml_dest.relative_to(ASSETS_ROOT).as_posix()
    sha, size, downloaded = _download_file(
        opener,
        xml_url,
        xml_dest,
        force=force,
        existing_manifest_sha256=existing_map.get(xml_rel),
    )
    print(f"  [{'DOWNLOADED' if downloaded else 'CACHED'}] {xml_rel} ({size:,} B, sha256={sha[:12]}...)")
    records.append(
        {
            "category": "robot_go2_mjcf",
            "rel_path": xml_rel,
            "url": xml_url,
            "size_bytes": size,
            "sha256": sha,
        }
    )

    # Fetch LICENSE alongside XML for provenance hygiene
    lic_url = MENAGERIE_GO2_BASE_URL + "LICENSE"
    lic_dest = _enforce_under_root(go2_dir / "LICENSE")
    lic_rel = lic_dest.relative_to(ASSETS_ROOT).as_posix()
    l_sha, l_size, l_dl = _download_file(
        opener,
        lic_url,
        lic_dest,
        force=force,
        existing_manifest_sha256=existing_map.get(lic_rel),
    )
    print(f"  [{'DOWNLOADED' if l_dl else 'CACHED'}] {lic_rel} ({l_size:,} B, sha256={l_sha[:12]}...)")
    records.append(
        {
            "category": "robot_go2_mjcf",
            "rel_path": lic_rel,
            "url": lic_url,
            "size_bytes": l_size,
            "sha256": l_sha,
        }
    )

    # Parse `go2.xml` to discover exact `meshdir` and every referenced mesh file
    tree = ET.parse(str(xml_dest))
    root = tree.getroot()
    compiler = root.find("compiler")
    meshdir = (compiler.attrib.get("meshdir", "assets") if compiler is not None else "assets").strip("/")
    mesh_files: List[str] = []
    for mesh_el in root.findall(".//asset/mesh"):
        fname = mesh_el.attrib.get("file", "").strip()
        if fname:
            mesh_files.append(fname)
    if not mesh_files:
        raise RuntimeError(f"No <mesh file='...'> entries found in '{xml_dest}'")

    seen_meshes: Set[str] = set()
    for fname in sorted(set(mesh_files)):
        rel_mesh = posixpath.normpath(posixpath.join(meshdir, fname)) if meshdir else posixpath.normpath(fname)
        if rel_mesh.startswith("..") or rel_mesh.startswith("/"):
            raise ValueError(f"Refusing unsafe mesh path in go2.xml: '{fname}' -> '{rel_mesh}'")
        if rel_mesh in seen_meshes:
            continue
        seen_meshes.add(rel_mesh)

        mesh_url = MENAGERIE_GO2_BASE_URL + rel_mesh
        mesh_dest = _enforce_under_root(go2_dir / rel_mesh, root=go2_dir)
        mesh_rel = mesh_dest.relative_to(ASSETS_ROOT).as_posix()
        m_sha, m_size, m_dl = _download_file(
            opener,
            mesh_url,
            mesh_dest,
            force=force,
            existing_manifest_sha256=existing_map.get(mesh_rel),
        )
        print(f"  [{'DOWNLOADED' if m_dl else 'CACHED'}] {mesh_rel} ({m_size:,} B, sha256={m_sha[:12]}...)")
        records.append(
            {
                "category": "robot_go2_mjcf_mesh",
                "rel_path": mesh_rel,
                "url": mesh_url,
                "size_bytes": m_size,
                "sha256": m_sha,
            }
        )


def _verify_existing_manifest() -> int:
    if not MANIFEST_PATH.is_file():
        print(f"[ERROR] Manifest missing: {MANIFEST_PATH}", file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assets = manifest.get("assets", [])
    if not assets:
        print("[ERROR] Manifest contains zero assets.", file=sys.stderr)
        return 1
    failures = 0
    for entry in assets:
        rel_path = str(entry["rel_path"])
        target = _enforce_under_root(ASSETS_ROOT / rel_path)
        if not target.is_file():
            print(f"[FAIL] Missing asset: {rel_path}", file=sys.stderr)
            failures += 1
            continue
        try:
            _validate_file_format(target)
        except Exception as exc:
            print(f"[FAIL] Invalid format for {rel_path}: {exc}", file=sys.stderr)
            failures += 1
            continue
        got_sha = _sha256_file(target)
        if got_sha != entry["sha256"]:
            print(
                f"[FAIL] SHA-256 mismatch for {rel_path}: expected {entry['sha256']}, got {got_sha}",
                file=sys.stderr,
            )
            failures += 1
    if failures:
        print(f"[ERROR] Verification failed with {failures} broken asset(s).", file=sys.stderr)
        return 1
    print(f"[OK] Verified all {len(assets)} assets against {MANIFEST_PATH}")
    return 0


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch & verify Phase 2 realistic_v1 assets.")
    parser.add_argument(
        "--proxy",
        default=(
            os.environ.get("https_proxy")
            or os.environ.get("HTTPS_PROXY")
            or DEFAULT_PROXY
        ),
        help=f"HTTPS proxy URL (default: env https_proxy or {DEFAULT_PROXY})",
    )
    parser.add_argument("--force", action="store_true", help="Re-download all files even if cached.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing manifest and local files without network access.",
    )
    parser.add_argument(
        "--inspect-usd",
        default="",
        help="Internal helper: extract external asset paths from a local USD file using pxr.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.inspect_usd:
        refs = _extract_usd_asset_refs_with_pxr(_enforce_under_root(Path(args.inspect_usd)))
        print("USD_REFS_JSON:" + json.dumps(refs))
        return 0

    if args.verify_only:
        return _verify_existing_manifest()

    ASSETS_ROOT.mkdir(parents=True, exist_ok=True)
    existing_map: Dict[str, str] = {}
    if MANIFEST_PATH.is_file():
        try:
            old_m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            for item in old_m.get("assets", []):
                if "rel_path" in item and "sha256" in item:
                    existing_map[str(item["rel_path"])] = str(item["sha256"])
        except Exception:
            existing_map = {}

    opener = _build_opener(args.proxy)
    records: List[Dict[str, object]] = []

    print(f"[1/4] Fetching NVIDIA Isaac 4.5 Robot USDs (+ recursive refs) via proxy '{args.proxy}'...")
    for category, url, rel_dest in ISAAC_USD_ASSETS:
        _fetch_usd_tree(opener, category, url, rel_dest, existing_map, records, force=args.force)

    print("[2/4] Fetching 4K Sky HDRIs (clear, partly cloudy, approaching storm)...")
    for category, url, rel_dest in SKY_HDRI_ASSETS:
        dest = _enforce_under_root(ASSETS_ROOT / rel_dest)
        rel_key = dest.relative_to(ASSETS_ROOT).as_posix()
        sha, size, downloaded = _download_file(
            opener,
            url,
            dest,
            force=args.force,
            existing_manifest_sha256=existing_map.get(rel_key),
        )
        print(f"  [{'DOWNLOADED' if downloaded else 'CACHED'}] {rel_key} ({size:,} B, sha256={sha[:12]}...)")
        records.append(
            {
                "category": category,
                "rel_path": rel_key,
                "url": url,
                "size_bytes": size,
                "sha256": sha,
            }
        )

    print(f"[3/4] Fetching {len(POLYHAVEN_TEXTURE_IDS)} Poly Haven CC0 2K PBR texture sets...")
    _fetch_polyhaven_pbr(opener, existing_map, records, force=args.force)

    print("[4/4] Fetching MuJoCo Menagerie unitree_go2 MJCF + meshes...")
    _fetch_go2_menagerie_mjcf(opener, existing_map, records, force=args.force)

    # Deduplicate by rel_path preserving deterministic order
    dedup: Dict[str, Dict[str, object]] = {}
    for rec in records:
        dedup[str(rec["rel_path"])] = rec
    sorted_records = [dedup[k] for k in sorted(dedup)]
    total_bytes = sum(int(r["size_bytes"]) for r in sorted_records)

    manifest = {
        "schema_version": "realistic_v1_assets_manifest_v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "assets_root": str(ASSETS_ROOT),
        "asset_count": len(sorted_records),
        "total_bytes": total_bytes,
        "polyhaven_pbr_ids": POLYHAVEN_TEXTURE_IDS,
        "assets": sorted_records,
    }
    tmp_manifest = _enforce_under_root(MANIFEST_PATH.parent / f".{MANIFEST_PATH.name}.part.{os.getpid()}")
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, MANIFEST_PATH)

    print(
        f"[OK] Cached & verified {len(sorted_records)} realistic assets "
        f"({total_bytes / (1024 * 1024):.2f} MiB) -> {MANIFEST_PATH}"
    )
    return _verify_existing_manifest()


if __name__ == "__main__":
    raise SystemExit(main())
