#!/usr/bin/env python3
"""Stage B (`node_041b-v2`) — Build Multi-Source Isaac Lab VB ARD Student-t GP + Official WVN Bundles.

Reads Stage A genuine PhysX 5 multi-source rollouts (`a1_rough`, `go2_flat`, `anymal_c_rough`
— 3 distinct quadrupeds, ZERO humanoid data, ZERO target embodiments, strictly parity-disjoint
training courses `seed < 100` vs evaluation courses `seed >= 100`) and for each seed:

  1. Renders noisy overhead LWIR patches (scene-local AGC +-0.6 C drift + NETD noise) at real
     source contact points and extracts frozen `CLIP-ViT-B/32` mid-layer features.
  2. Fits Physics-Anchored FFM (96-D L2-normalized latent) + official `PQ8Codebook` (20 B/cell).
  3. Fits the EXACT certified `UnifiedARDStudentTGP` (`u_physreuse/memory/student_t_ard_gp.py`)
     — ZERO magic numbers, ZERO extra modules, exact VB Student-t Type-II ML:
       - `gp_slip_vel`: models stance slip in m/s against the Hof et al. (2005)
         XCoM threshold `(w_sup/2) * sqrt(g / h_com)` in m/s.
       - `gp_vdef`: models dimensionless velocity deficit `clip((v_cmd - vx) / max(v_cmd, 1e-2), 0, 1)`.
       - `gp_slip_perm`: identical GP fit on outcome-permuted source targets (`B1_Permuted_Outcomes`).
       - `gp_slip_poison30_st` & `gp_slip_poison30_gauss`: fitted FROM SCRATCH on 30% uniform-random
         Byzantine `+2.5 m/s` sensor-spike source data (closed-loop Byzantine robustness test).
  4. Trains 100% unmodified official `wild_visual_navigation` (`3d6d9d95`, `SimpleMLP [256, 32, 1]`
     + `TraversabilityLoss`, `Adam lr=0.001`, `1000` steps, 100% continuous source traversability
     velocity-tracking labels on decoded WebP+CLIP features).
  5. Runs offline 0%..40% uniform-random Byzantine sensor-spike and safe-spoof OOD slip MAE comparison (Student-t vs Gaussian)
     using Leave-One-Source-Out (`anymal_c_rough` held out) AND measures exact end-to-end 24-cell
     CPU receiver latency (PQ-8 decode + VB-GP vs WebP decode + CLIP-ViT-B/32 + Official WVN).
  6. Pre-encodes 16x16 (`1.0 m x 0.5 m`) overhead LWIR tile maps for all 4 unseen eval courses
     (`seed + 100`) for BOTH raw LWIR -> CLIP -> FFM (`z_raw`) and real Pillow `<= 240 B` WebP ->
     CLIP (`feat_webp_clip` for WVN, `z_webp` for `B2_MultiRegion_WebP_CLIP`, exact `webp_bytes`).
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import pickle
import subprocess
import sys
import types
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from u_physreuse.alignment.ffm_pq8_aligner import CodecPacketizer, PQ8Codebook
from u_physreuse.memory.student_t_ard_gp import UnifiedARDStudentTGP
from u_physreuse.perception.midlayer_extractor import FrozenMidLayerExtractor
from u_physreuse.real_sim.isaac_hetero_nav import (
    IsaacNavCourse,
    build_randomized_isaac_course,
    encode_decode_webp_patch,
    render_isaac_overhead_lwir_patch,
)

VELOCITY_DEFICIT_CMD_FLOOR_MPS: float = 1e-2
WVN_REPO_ROOT = Path("/mnt/nas/zhiweiw/scratch/third_party_sota/wild_visual_navigation")
SOURCE_ROBOTS: Tuple[str, ...] = ("a1_rough", "go2_flat", "anymal_c_rough")


def geom_to_mu_4d(geom: Dict[str, float]) -> np.ndarray:
    """Return the four positive SI quantities used by the Hof morphology kernel."""
    mu = np.array(
        [
            float(geom["mass_kg"]),
            float(geom["com_height_m"]),
            float(geom["support_width_m"]),
            float(geom["v_crit_hof_mps"]),
        ],
        dtype=np.float64,
    )

    if not np.all(np.isfinite(mu) & (mu > 0.0)):
        raise ValueError(f"Expected positive finite Hof morphology, got {mu}")
    return mu


def wvn_official_traversability(v_cmd: float, vx_actual: float, fell: bool, max_velocity: float = 1.0) -> float:
    if fell:
        return 0.001
    err = ((vx_actual - v_cmd) ** 2) / max_velocity
    trav = 1.0 / (1.0 + math.exp(30.0 * (err - 0.2)))
    return float(np.clip(trav, 0.001, 1.0))


def build_v2_bifurcated_eval_course(seed: int, course_idx: int) -> IsaacNavCourse:
    course = build_randomized_isaac_course(seed=seed, course_idx=course_idx)
    side1 = 1.0 if course.patches[0].cy > 0 else -1.0
    return replace(course, start_xy=(-6.8, side1 * 2.25), goal_xy=(10.0, side1 * 2.25))


def _load_official_wvn_modules() -> Tuple[Any, Any, Any, str]:
    """Load unmodified official `wild_visual_navigation` PyTorch classes without ROS/lightning."""
    commit_sha = subprocess.check_output(
        ["git", "-C", str(WVN_REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()

    def _pkg(name: str, rel: str) -> None:
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(WVN_REPO_ROOT / rel)]
            sys.modules[name] = mod

    _pkg("wild_visual_navigation", "wild_visual_navigation")
    pkg = sys.modules["wild_visual_navigation"]
    pkg.WVN_ROOT_DIR = str(WVN_REPO_ROOT)
    _pkg("wild_visual_navigation.utils", "wild_visual_navigation/utils")
    upkg = sys.modules["wild_visual_navigation.utils"]
    _pkg("wild_visual_navigation.model", "wild_visual_navigation/model")
    _pkg("wild_visual_navigation.visu", "wild_visual_navigation/visu")

    if "wild_visual_navigation.visu.paper_colors" not in sys.modules:
        pc = types.ModuleType("wild_visual_navigation.visu.paper_colors")
        pc.PaperColors = object
        sys.modules["wild_visual_navigation.visu.paper_colors"] = pc

    def _exec(mod_name: str, rel_file: str) -> Any:
        if mod_name in sys.modules:
            return sys.modules[mod_name]
        spec = importlib.util.spec_from_file_location(mod_name, str(WVN_REPO_ROOT / rel_file))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    m_data = _exec("wild_visual_navigation.utils.data", "wild_visual_navigation/utils/data.py")
    upkg.Data = m_data.Data
    m_kf = _exec("wild_visual_navigation.utils.kalman_filter", "wild_visual_navigation/utils/kalman_filter.py")
    upkg.KalmanFilter = m_kf.KalmanFilter
    m_cg = _exec("wild_visual_navigation.utils.confidence_generator", "wild_visual_navigation/utils/confidence_generator.py")
    upkg.ConfidenceGenerator = m_cg.ConfidenceGenerator
    m_loss = _exec("wild_visual_navigation.utils.loss", "wild_visual_navigation/utils/loss.py")
    m_mlp = _exec("wild_visual_navigation.model.simple_mlp", "wild_visual_navigation/model/simple_mlp.py")
    return m_mlp.SimpleMLP, m_loss.TraversabilityLoss, m_data.Data, commit_sha


class OfficialWVNAdapter:
    """Thin wrapper running unmodified official `wild_visual_navigation` SimpleMLP + TraversabilityLoss."""

    def __init__(self, input_dim: int, seed: int) -> None:
        SimpleMLP, TraversabilityLoss, DataCls, commit_sha = _load_official_wvn_modules()
        self.DataCls = DataCls
        self.commit_sha = commit_sha
        self.input_dim = int(input_dim)
        torch.manual_seed(int(seed))
        self.model = SimpleMLP(input_size=int(input_dim), hidden_sizes=[256, 32, 1], reconstruction=True)
        self.loss_fn = TraversabilityLoss(
            w_trav=0.03,
            w_reco=0.5,
            w_temp=0.0,
            anomaly_balanced=False,
            model=self.model,
            method="latest_measurement",
            confidence_std_factor=0.5,
            log_enabled=False,
            log_folder="/mnt/nas/zhiweiw/scratch/u_physreuse_tmp",
            trav_cross_entropy=False,
        )
        self.train_summary: Dict[str, Any] = {}
        self._buf_x: Optional[torch.Tensor] = None
        self._buf_y: Optional[torch.Tensor] = None

    def fit_source(self, X_src: np.ndarray, trav_labels: np.ndarray, max_steps: int = 1000) -> Dict[str, Any]:
        x_t = torch.from_numpy(np.asarray(X_src, dtype=np.float32))
        y_t = torch.from_numpy(np.clip(np.asarray(trav_labels, dtype=np.float32), 0.0, 1.0))
        self._buf_x = x_t.clone()
        self._buf_y = y_t.clone()
        yv_t = torch.ones(len(y_t), dtype=torch.bool)
        graph = self.DataCls(x=x_t, y=y_t, y_valid=yv_t)

        opt = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.model.train()
        last_loss = last_trav = last_reco = 0.0
        for step_i in range(int(max_steps)):
            opt.zero_grad()
            res = self.model(graph)
            loss, aux, _ = self.loss_fn(graph, res, update_generator=True, step=step_i)
            loss.backward()
            opt.step()
            last_loss = float(loss.detach().item())
            last_trav = float(aux["loss_trav"].detach().item())
            last_reco = float(aux["loss_reco"].detach().item())
        self.model.eval()
        self.train_summary = {
            "repo": "https://github.com/leggedrobotics/wild_visual_navigation",
            "commit_sha": self.commit_sha,
            "architecture": "SimpleMLP(hidden_sizes=[256, 32, 1], reconstruction=True)",
            "optimizer": "Adam(lr=0.001)",
            "loss": "TraversabilityLoss(w_trav=0.03, w_reco=0.5, anomaly_balanced=False, method='latest_measurement', confidence_std_factor=0.5)",
            "input_dim": int(self.input_dim),
            "n_samples": int(len(y_t)),
            "max_steps": int(max_steps),
            "final_total_loss": round(last_loss, 6),
            "final_trav_mse": round(last_trav, 6),
            "final_reco_mse": round(last_reco, 6),
        }
        return self.train_summary

    def save_state(self, path: Path) -> None:
        torch.save(
            {
                "input_dim": self.input_dim,
                "commit_sha": self.commit_sha,
                "model_state": self.model.state_dict(),
                "buf_x": self._buf_x,
                "buf_y": self._buf_y,
                "train_summary": self.train_summary,
                "cg_state": self.loss_fn._confidence_generator.state_dict(),
            },
            path,
        )

    @classmethod
    def load_state(cls, path: Path, seed: int = 0) -> "OfficialWVNAdapter":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(input_dim=int(ckpt["input_dim"]), seed=seed)
        obj.model.load_state_dict(ckpt["model_state"])
        obj.model.eval()
        obj._buf_x = ckpt["buf_x"].clone()
        obj._buf_y = ckpt["buf_y"].clone()
        obj.train_summary = dict(ckpt["train_summary"])
        obj.loss_fn._confidence_generator.load_state_dict(ckpt["cg_state"])
        return obj

    def clone(self) -> "OfficialWVNAdapter":
        out = OfficialWVNAdapter.__new__(OfficialWVNAdapter)
        out.DataCls = self.DataCls
        out.commit_sha = self.commit_sha
        out.input_dim = self.input_dim
        out.model = copy.deepcopy(self.model)
        out.loss_fn = copy.deepcopy(self.loss_fn)
        out.loss_fn._model = out.model
        out.train_summary = dict(self.train_summary)
        out._buf_x = None if self._buf_x is None else self._buf_x.clone()
        out._buf_y = None if self._buf_y is None else self._buf_y.clone()
        return out

    def add_online_observation(self, x_obs: np.ndarray, trav_obs: float, online_steps: int = 50) -> None:
        assert self._buf_x is not None and self._buf_y is not None
        x_new = torch.from_numpy(np.asarray(x_obs, dtype=np.float32).reshape(1, -1))
        y_new = torch.tensor([float(np.clip(trav_obs, 0.0, 1.0))], dtype=torch.float32)
        self._buf_x = torch.cat([self._buf_x, x_new], dim=0)
        self._buf_y = torch.cat([self._buf_y, y_new], dim=0)
        yv_t = torch.ones(len(self._buf_y), dtype=torch.bool)
        graph = self.DataCls(x=self._buf_x, y=self._buf_y, y_valid=yv_t)
        opt = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.model.train()
        for step_i in range(int(online_steps)):
            opt.zero_grad()
            res = self.model(graph)
            loss, _, _ = self.loss_fn(graph, res, update_generator=True, step=step_i)
            loss.backward()
            opt.step()
        self.model.eval()

    def predict_failure_probs(self, x_cells: np.ndarray) -> np.ndarray:
        x_t = torch.from_numpy(np.asarray(x_cells, dtype=np.float32))
        with torch.no_grad():
            res = self.model(self.DataCls(x=x_t))
            trav = res[:, 0].clamp(0.0, 1.0)
            p_fail = 1.0 - trav
        return p_fail.cpu().numpy().astype(np.float64)


def _extract_mid_batched(extractor: FrozenMidLayerExtractor, patches_u8: np.ndarray, batch_size: int = 64) -> np.ndarray:
    chunks = []
    with torch.no_grad():
        for i in range(0, len(patches_u8), batch_size):
            sub = patches_u8[i : i + batch_size]
            out = extractor.extract_multidepth(sub)
            mid = out["mid"]
            if isinstance(mid, torch.Tensor):
                mid = mid.detach().cpu().numpy()
            if mid.ndim == 3:
                vec = mid.mean(axis=1)
            elif mid.ndim == 4:
                vec = mid.mean(axis=(2, 3))
            else:
                vec = mid
            vec = np.asarray(vec, dtype=np.float32)
            vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-8)
            chunks.append(vec)
    return np.concatenate(chunks, axis=0)


def _corrupt_uniform_byzantine(y: np.ndarray, frac: float, seed: int, corrupt_val: float = 2.5) -> np.ndarray:
    out = y.astype(np.float64).copy()
    n_cor = int(round(float(frac) * len(out)))
    if n_cor <= 0:
        return out
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(len(out), size=n_cor, replace=False)
    out[idx] = float(corrupt_val)
    return out


def _subsample_stratified(
    records: List[Dict[str, Any]], max_per_robot: int, seed: int
) -> List[Dict[str, Any]]:
    """Keep balanced GP dataset size (~300-360 pts across 3 source robots) for fast exact Cholesky VB ML."""
    rng = np.random.default_rng(int(seed))
    by_robot: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_robot.setdefault(r["source_embodiment"], []).append(r)
    selected: List[Dict[str, Any]] = []
    for rk in sorted(by_robot.keys()):
        rows = by_robot[rk]
        if len(rows) <= max_per_robot:
            selected.extend(rows)
        else:
            # Stratified by (surface_gt_audit_only, v_cmd) so dry/wet/ice & slow/fast remain balanced
            buckets: Dict[Tuple[str, float], List[Dict[str, Any]]] = {}
            for r in rows:
                buckets.setdefault((r["surface_gt_audit_only"], float(r["v_cmd"])), []).append(r)
            per_b = max(1, max_per_robot // max(1, len(buckets)))
            chosen: List[Dict[str, Any]] = []
            for bk in sorted(buckets.keys()):
                b_rows = buckets[bk]
                if len(b_rows) <= per_b:
                    chosen.extend(b_rows)
                else:
                    idx = rng.choice(len(b_rows), size=per_b, replace=False)
                    chosen.extend([b_rows[int(i)] for i in sorted(idx)])
            selected.extend(chosen[:max_per_robot])
    return selected


def _benchmark_rx_latency_24cells(
    extractor: FrozenMidLayerExtractor,
    codebook: PQ8Codebook,
    packetizer: CodecPacketizer,
    gp_slip: UnifiedARDStudentTGP,
    gp_vdef: UnifiedARDStudentTGP,
    wvn: OfficialWVNAdapter,
    sample_patches_u8: np.ndarray,
    sample_z_raw: np.ndarray,
    mu_target: np.ndarray,
    v_crit_target: float,
    n_repeats: int = 8,
) -> Dict[str, float]:
    """Measure matched end-to-end 24-cell receiver latency (PQ-8 + VB-GP vs WebP + CLIP + Official WVN)."""
    m = 24
    patches = sample_patches_u8[:m]
    z_cont = sample_z_raw[:m].astype(np.float32)
    anchors = np.zeros((m, 3), dtype=np.float32)
    with torch.no_grad():
        _, idx_t, _ = codebook(torch.from_numpy(z_cont))
        pq_pkt, pq_stats = packetizer.encode_pq8_frame(
            indices=idx_t.cpu().numpy(),
            anchor_xyz=anchors,
            anchor_radius=np.full(m, 1.0, dtype=np.float32),
        )
    webp_raws: List[bytes] = []
    import io
    from PIL import Image
    for p in patches:
        orig_w = p.shape[1]
        img_full = Image.fromarray(p.astype(np.uint8), mode="RGB")
        for sz in (orig_w, 48, 32, 24, 16, 12):
            im = img_full if sz == orig_w else img_full.resize((sz, sz), Image.BILINEAR)
            for q in (75, 55, 40, 30, 20, 12, 6, 2):
                buf = io.BytesIO()
                im.save(buf, format="WEBP", quality=q, method=4)
                raw = buf.getvalue()
                if len(raw) <= 240:
                    webp_raws.append(raw)
                    break
            else:
                continue
            break
        else:
            raise AssertionError(f"WebP patch exceeded hard budget 240 B: {len(raw)} B")

    mu_rep = np.repeat(mu_target[None, :], m, axis=0)
    act_slow = np.repeat(np.array([[0.45, 0.0]], dtype=np.float64), m, axis=0)
    act_fast = np.repeat(np.array([[0.95, 0.0]], dtype=np.float64), m, axis=0)

    t_pq_ms, t_wvn_ms = [], []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        with torch.no_grad():
            z_q, _, _, _ = packetizer.decode_pq8_frame(packet=pq_pkt, num_regions=m, codebook=codebook)
            z_q_np = F.normalize(z_q, dim=-1).cpu().numpy().astype(np.float64)
        for act in (act_slow, act_fast):
            gp_slip.predict_exceedance_prob(z_q_np, mu_rep, act, v_crit_target)
            gp_vdef.predict_batch(z_q_np, mu_rep, act)
        t_pq_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        dec_list = []
        for raw, patch in zip(webp_raws, patches):
            orig_h, orig_w = patch.shape[:2]
            dec = Image.open(io.BytesIO(raw)).convert("RGB")
            if dec.size != (orig_w, orig_h):
                dec = dec.resize((orig_w, orig_h), Image.BILINEAR)
            dec_list.append(np.asarray(dec, dtype=np.uint8))
        dec_arr = np.stack(dec_list, axis=0)
        feat_w = _extract_mid_batched(extractor, dec_arr, batch_size=24)
        wvn.predict_failure_probs(feat_w)
        t_wvn_ms.append((time.perf_counter() - t1) * 1000.0)

    pq_med = float(np.median(t_pq_ms))
    wvn_med = float(np.median(t_wvn_ms))
    return {
        "n_cells": m,
        "pq8_wire_bytes_24cells": int(pq_stats["actual_bytes"]),
        "webp_wire_bytes_24cells": int(sum(len(b) for b in webp_raws)),
        "ours_pq8_vb_gp_median_ms": round(pq_med, 3),
        "official_wvn_webp_clip_median_ms": round(wvn_med, 3),
        "rx_speedup_x": round(wvn_med / max(pq_med, 1e-6), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage_a_dir", type=str, default="/mnt/nas/zhiweiw/scratch/u_physreuse_tmp/node041b_stage_a")
    parser.add_argument("--out_dir", type=str, default="/mnt/nas/zhiweiw/scratch/u_physreuse_tmp/node041b_v2_bundles")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--eval_courses_per_seed", type=int, default=4)
    parser.add_argument("--max_per_source_robot", type=int, default=120)
    parser.add_argument("--z_dim", type=int, default=96)
    args = parser.parse_args()

    t0 = time.perf_counter()
    stage_a_dir = Path(args.stage_a_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Load all 3 multi-source PhysX 5 rollout JSONs
    src_payloads: Dict[str, Dict[str, Any]] = {}
    src_geoms: Dict[str, Dict[str, float]] = {}
    for rk in SOURCE_ROBOTS:
        p = stage_a_dir / f"src_{rk}.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        src_payloads[rk] = d
        src_geoms[rk] = dict(d["measured_geometry"])

    extractor = FrozenMidLayerExtractor(backbone_name="clip_vit_b32", device="cpu")

    summary: Dict[str, Any] = {}
    offline_byzantine: Dict[str, Any] = {}
    latency_benchmark: Optional[Dict[str, float]] = None

    # 16 x 16 spatial overhead tile grid: 1.0 m in X (half-integers), 0.50 m in Y (never on y=0.0 seam!)
    xs = np.linspace(-6.5, 10.5, 18, dtype=np.float32)
    ys = np.linspace(-3.75, 3.75, 16, dtype=np.float32)

    for s in args.seeds:
        t_s = time.perf_counter()
        seed_dir = out_root / f"seed_{s}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        raw_records: List[Dict[str, Any]] = []
        for rk in SOURCE_ROBOTS:
            raw_records.extend(src_payloads[rk]["records_by_seed"][str(s)])
        recs = _subsample_stratified(raw_records, max_per_robot=int(args.max_per_source_robot), seed=5000 + int(s))

        n_train_courses = int(src_payloads[SOURCE_ROBOTS[0]]["train_courses_per_seed"])
        train_courses = {c_i: build_randomized_isaac_course(seed=int(s), course_idx=c_i) for c_i in range(n_train_courses)}
        rng = np.random.default_rng(700 + int(s))

        lwir_raw_list: List[np.ndarray] = []
        lwir_webp_list: List[np.ndarray] = []
        mu_list: List[np.ndarray] = []
        act_list: List[np.ndarray] = []
        y_slip_list: List[float] = []
        y_vdef_list: List[float] = []
        y_wvn_trav_list: List[float] = []
        src_robot_names: List[str] = []

        for r in recs:
            rk = r["source_embodiment"]
            geom = src_geoms[rk]
            course = train_courses[int(r["course_idx"])]
            lp = render_isaac_overhead_lwir_patch(course, float(r["x"]), float(r["y"]), rng=rng)
            wp, _ = encode_decode_webp_patch(lp, max_bytes=240)
            slip_mps = max(0.0, float(r["stance_slip_mps"]))
            v_cmd = float(r["v_cmd"])
            w_cmd = abs(float(r["w_cmd"]))
            vx_act = float(r["vx_actual"])
            fell = bool(r["fell_natural"])
            v_def = float(np.clip((v_cmd - vx_act) / max(v_cmd, VELOCITY_DEFICIT_CMD_FLOOR_MPS), 0.0, 1.0))
            trav_src = wvn_official_traversability(v_cmd, vx_act, fell)

            lwir_raw_list.append(lp)
            lwir_webp_list.append(wp)
            mu_list.append(geom_to_mu_4d(geom))
            act_list.append(np.array([v_cmd, w_cmd], dtype=np.float64))
            y_slip_list.append(slip_mps)
            y_vdef_list.append(v_def)
            y_wvn_trav_list.append(trav_src)
            src_robot_names.append(rk)

        lwir_raw_arr = np.stack(lwir_raw_list, axis=0)
        lwir_webp_arr = np.stack(lwir_webp_list, axis=0)
        feat_raw = _extract_mid_batched(extractor, lwir_raw_arr)
        feat_webp = _extract_mid_batched(extractor, lwir_webp_arr)
        d_in = int(feat_raw.shape[1])

        MU_arr = np.stack(mu_list, axis=0).astype(np.float64)
        A_arr = np.stack(act_list, axis=0).astype(np.float64)
        Y_slip = np.asarray(y_slip_list, dtype=np.float64)
        Y_vdef = np.asarray(y_vdef_list, dtype=np.float64)
        Y_trav = np.asarray(y_wvn_trav_list, dtype=np.float64)

        perm_idx = np.random.default_rng(9000 + int(s)).permutation(len(Y_slip))
        is_holdout = np.array([rk == "anymal_c_rough" for rk in src_robot_names], dtype=bool)
        is_tr = ~is_holdout

        # Fit separate physics-anchored projections for the source, permutation, and LOEO arms.
        projections = []
        for feat_train, y_slip_train, y_vdef_train in (
            (feat_raw, Y_slip, Y_vdef),
            (feat_raw, Y_slip[perm_idx], Y_vdef[perm_idx]),
            (feat_raw[is_tr], Y_slip[is_tr], Y_vdef[is_tr]),
        ):
            x_t = torch.from_numpy(feat_train)
            torch.manual_seed(int(s))
            proj = nn.Sequential(
                nn.Linear(d_in, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Linear(192, args.z_dim),
            )
            phys_head = nn.Linear(args.z_dim, 2)
            y_slip_std = (y_slip_train - y_slip_train.mean()) / max(float(y_slip_train.std()), 1e-6)
            y_t = torch.from_numpy(np.column_stack([y_slip_std, y_vdef_train]).astype(np.float32))
            opt = torch.optim.AdamW(list(proj.parameters()) + list(phys_head.parameters()), lr=3e-3, weight_decay=1e-3)
            proj.train()
            phys_head.train()
            for _ in range(150):
                z = F.normalize(proj(x_t), dim=-1)
                loss = F.mse_loss(phys_head(z), y_t)
                opt.zero_grad()
                loss.backward()
                opt.step()
            projections.append((proj.eval(), float(loss.item())))
        (proj, ffm_final_mse), (proj_perm, _), (proj_loeo, _) = projections
        with torch.no_grad():
            x_t = torch.from_numpy(feat_raw)
            Z_src = F.normalize(proj(x_t), dim=-1).numpy().astype(np.float64)
            Z_src_perm = F.normalize(proj_perm(x_t), dim=-1).numpy().astype(np.float64)
            Z_loeo = F.normalize(proj_loeo(x_t), dim=-1).numpy().astype(np.float64)

        # Official PQ-8 codebook (20 B/cell)
        cb = PQ8Codebook(latent_dim=args.z_dim, num_subspaces=8, num_codewords=1024)
        cb.init_from_latents(torch.from_numpy(Z_src.astype(np.float32)), seed=int(s))
        cb_perm = PQ8Codebook(latent_dim=args.z_dim, num_subspaces=8, num_codewords=1024)
        cb_perm.init_from_latents(torch.from_numpy(Z_src_perm.astype(np.float32)), seed=int(s))
        packetizer = CodecPacketizer(latent_dim=args.z_dim)

        # 1. Fit certified UnifiedARDStudentTGP (exact VB Type-II ML, zero magic numbers!)
        gp_slip = UnifiedARDStudentTGP(likelihood="student_t", max_points=512)
        hp_gp_slip = gp_slip.fit_source(Z_src, MU_arr, A_arr, Y_slip)
        gp_vdef = UnifiedARDStudentTGP(likelihood="student_t", max_points=512)
        hp_gp_vdef = gp_vdef.fit_source(Z_src, MU_arr, A_arr, Y_vdef)

        # 2. Permuted-outcomes GP (B1_Permuted_Outcomes)
        gp_slip_perm = UnifiedARDStudentTGP(likelihood="student_t", max_points=512)
        gp_slip_perm.fit_source(Z_src_perm, MU_arr, A_arr, Y_slip[perm_idx])
        gp_vdef_perm = UnifiedARDStudentTGP(likelihood="student_t", max_points=512)
        gp_vdef_perm.fit_source(Z_src_perm, MU_arr, A_arr, Y_vdef[perm_idx])

        # 3. Closed-loop 30% uniform-random Byzantine +2.5 m/s sensor spikes (from-scratch refit)
        Y_slip_p30 = _corrupt_uniform_byzantine(Y_slip, frac=0.30, seed=3100 + int(s), corrupt_val=2.5)
        gp_slip_p30_st = UnifiedARDStudentTGP(likelihood="student_t", max_points=512)
        hp_gp_slip_p30_st = gp_slip_p30_st.fit_source(Z_src, MU_arr, A_arr, Y_slip_p30)
        gp_slip_p30_gauss = UnifiedARDStudentTGP(likelihood="gaussian", max_points=512)
        hp_gp_slip_p30_gauss = gp_slip_p30_gauss.fit_source(Z_src, MU_arr, A_arr, Y_slip_p30)

        # 4. Unmodified Official wild_visual_navigation (3d6d9d95) trained on decoded WebP+CLIP features
        wvn = OfficialWVNAdapter(input_dim=d_in, seed=int(s))
        wvn_summary = wvn.fit_source(feat_webp, Y_trav, max_steps=1000)

        # 5. Offline LOEO slip MAE in m/s, with matched corruption indices across attacks.
        byz_seed_res: Dict[str, Any] = {}
        for attack, corrupt_val in (("sensor_spike_2p5mps", 2.5), ("safe_spoof_0p0mps", 0.0)):
            attack_res = {}
            for rate in (0.0, 0.1, 0.2, 0.3, 0.4):
                pct = int(round(rate * 100))
                y_tr_cor = _corrupt_uniform_byzantine(
                    Y_slip[is_tr], frac=rate, seed=7100 + int(s) * 100 + pct, corrupt_val=corrupt_val,
                )
                g_st = UnifiedARDStudentTGP(likelihood="student_t", max_points=512)
                hp_g_st = g_st.fit_source(Z_loeo[is_tr], MU_arr[is_tr], A_arr[is_tr], y_tr_cor)
                g_ga = UnifiedARDStudentTGP(likelihood="gaussian", max_points=512)
                g_ga.fit_source(Z_loeo[is_tr], MU_arr[is_tr], A_arr[is_tr], y_tr_cor)
                m_st, _ = g_st.predict_batch(Z_loeo[is_holdout], MU_arr[is_holdout], A_arr[is_holdout])
                m_ga, _ = g_ga.predict_batch(Z_loeo[is_holdout], MU_arr[is_holdout], A_arr[is_holdout])
                mae_st = float(np.mean(np.abs(m_st - Y_slip[is_holdout])))
                mae_ga = float(np.mean(np.abs(m_ga - Y_slip[is_holdout])))
                attack_res[f"{pct}pct"] = {
                    "student_t_mae": round(mae_st, 4),
                    "gaussian_mae": round(mae_ga, 4),
                    "mae_ratio_gauss_over_st": round(mae_ga / max(mae_st, 1e-6), 3),
                    "student_t_nu": round(float(hp_g_st.nu), 3),
                    "student_t_sigma_n": round(float(hp_g_st.sigma_n), 4),
                }
            byz_seed_res[attack] = attack_res
        offline_byzantine[f"seed_{s}"] = byz_seed_res

        if latency_benchmark is None:
            latency_benchmark = _benchmark_rx_latency_24cells(
                extractor=extractor,
                codebook=cb,
                packetizer=packetizer,
                gp_slip=gp_slip,
                gp_vdef=gp_vdef,
                wvn=wvn,
                sample_patches_u8=lwir_raw_arr,
                sample_z_raw=Z_src,
                mu_target=geom_to_mu_4d(src_geoms["anymal_c_rough"]),
                v_crit_target=float(src_geoms["anymal_c_rough"]["v_crit_hof_mps"]),
            )

        # 6. Pre-encode all 4 unseen eval courses (seed + 100) on 16x16 grid
        eval_courses_meta = []
        for c_i in range(args.eval_courses_per_seed):
            ec = build_v2_bifurcated_eval_course(seed=int(s) + 100, course_idx=c_i)
            rng_e = np.random.default_rng(int(s) * 997 + c_i * 37 + 13)
            raw_p, webp_p, webp_b = [], [], []
            for xv in xs:
                for yv in ys:
                    lp = render_isaac_overhead_lwir_patch(ec, float(xv), float(yv), rng=rng_e)
                    wp, wb = encode_decode_webp_patch(lp, max_bytes=240)
                    raw_p.append(lp)
                    webp_p.append(wp)
                    webp_b.append(wb)
            f_raw = _extract_mid_batched(extractor, np.stack(raw_p, axis=0))
            f_web = _extract_mid_batched(extractor, np.stack(webp_p, axis=0))
            with torch.no_grad():
                z_raw = F.normalize(proj(torch.from_numpy(f_raw)), dim=-1).numpy().astype(np.float32).reshape(len(xs), len(ys), args.z_dim)
                z_perm_raw = F.normalize(proj_perm(torch.from_numpy(f_raw)), dim=-1).numpy().astype(np.float32).reshape(len(xs), len(ys), args.z_dim)
                z_web = F.normalize(proj(torch.from_numpy(f_web)), dim=-1).numpy().astype(np.float32).reshape(len(xs), len(ys), args.z_dim)
            f_web_grid = f_web.astype(np.float32).reshape(len(xs), len(ys), d_in)
            np.savez_compressed(
                seed_dir / f"eval_course_{c_i}.npz",
                xs=xs,
                ys=ys,
                z_raw=z_raw,
                z_perm_raw=z_perm_raw,
                z_webp=z_web,
                feat_webp_clip=f_web_grid,
                webp_bytes=np.asarray(webp_b, dtype=np.int32).reshape(len(xs), len(ys)),
            )
            eval_courses_meta.append({
                "course_idx": c_i,
                "course_id": ec.course_id,
                "start_xy": list(ec.start_xy),
                "goal_xy": list(ec.goal_xy),
                "mean_webp_bytes_per_cell": round(float(np.mean(webp_b)), 1),
            })

        # Persist models cleanly
        torch.save({"codebook_state": cb.state_dict(), "codebook_perm_state": cb_perm.state_dict(), "z_dim": args.z_dim}, seed_dir / "pq8_codebook.pt")
        wvn.save_state(seed_dir / "official_wvn.pt")
        with open(seed_dir / "gps.pkl", "wb") as f:
            pickle.dump(
                {
                    "gp_slip": gp_slip,
                    "gp_vdef": gp_vdef,
                    "gp_slip_perm": gp_slip_perm,
                    "gp_vdef_perm": gp_vdef_perm,
                    "gp_slip_p30_st": gp_slip_p30_st,
                    "gp_slip_p30_gauss": gp_slip_p30_gauss,
                    "src_geoms": src_geoms,
                },
                f,
            )

        summary[f"seed_{s}"] = {
            "n_source_records": int(len(recs)),
            "counts_by_source": {rk: int(sum(1 for n in src_robot_names if n == rk)) for rk in SOURCE_ROBOTS},
            "ffm_final_mse": round(ffm_final_mse, 5),
            "gp_slip": hp_gp_slip.to_dict(),
            "gp_vdef": hp_gp_vdef.to_dict(),
            "gp_slip_p30_st": hp_gp_slip_p30_st.to_dict(),
            "gp_slip_p30_gauss": hp_gp_slip_p30_gauss.to_dict(),
            "official_wvn": wvn_summary,
            "eval_courses": eval_courses_meta,
            "elapsed_sec": round(time.perf_counter() - t_s, 2),
        }
        print(
            f"  [Seed {s}] n={len(recs)} | gp_slip nu={hp_gp_slip.nu:.3f} grad={hp_gp_slip.max_abs_grad_at_opt:.2e} "
            f"| gp_vdef nu={hp_gp_vdef.nu:.3f} grad={hp_gp_vdef.max_abs_grad_at_opt:.2e} "
            f"| p30_st nu={hp_gp_slip_p30_st.nu:.3f} | wvn_loss={wvn_summary['final_total_loss']:.4f} | {summary[f'seed_{s}']['elapsed_sec']}s",
            flush=True,
        )

    manifest = {
        "benchmark": "node_041b-v2 Multi-Source Isaac Lab 2.1.0 PhysX 5 VB ARD Student-t GP + Official WVN",
        "source_robots": list(SOURCE_ROBOTS),
        "source_geometries": src_geoms,
        "velocity_deficit_cmd_floor_mps": VELOCITY_DEFICIT_CMD_FLOOR_MPS,
        "seeds": [int(s) for s in args.seeds],
        "eval_courses_per_seed": int(args.eval_courses_per_seed),
        "z_dim": int(args.z_dim),
        "latency_benchmark_24cells": latency_benchmark,
        "offline_byzantine_loeo_anymal_c": offline_byzantine,
        "seeds_summary": summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_root / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"=== NODE041B_STAGE_B_COMPLETE in {manifest['elapsed_sec']}s -> {out_root} ===", flush=True)
    if latency_benchmark:
        print(f"  Latency 24-cell: PQ8+VB-GP={latency_benchmark['ours_pq8_vb_gp_median_ms']}ms ({latency_benchmark['pq8_wire_bytes_24cells']}B) vs WVN+WebP+CLIP={latency_benchmark['official_wvn_webp_clip_median_ms']}ms ({latency_benchmark['webp_wire_bytes_24cells']}B) -> {latency_benchmark['rx_speedup_x']}x speedup", flush=True)


if __name__ == "__main__":
    main()
