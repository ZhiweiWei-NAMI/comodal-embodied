#!/usr/bin/env python3
"""Host Orchestrator & Statistical Aggregator (`node_041b-v2`) — Multi-Source Isaac Lab 2.1.0 PhysX 5.

Runs `scripts/u_physreuse/run_node041b_isaac_gp_worker.py` sequentially inside `docker/run_isaac.sh`
(strictly `max_gpus_per_job=1`, `MIN_RUNTIME_RESERVE_MIB=4096`, `CPU_LIMIT=4`) across all 4 unseen
held-out target embodiments (`g1_flat`, `g1_rough`, `h1_rough`, `go2_rough`) and 3 seeds (`0, 1, 2`)
= 576 genuine PhysX 5 closed-loop episodes, then writes the unified report with per-embodiment
Wilson 95% CIs and pooled course-clustered 95% Bootstrap CIs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path("/home/zhiweiw/nas/projects/embodied_sim")
NAS_PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim")
PARTIAL_DIR = Path("/mnt/nas/zhiweiw/scratch/u_physreuse_tmp/node041b_v2_eval_partials")
BUNDLE_DIR = Path("/mnt/nas/zhiweiw/scratch/u_physreuse_tmp/node041b_v2_bundles")

METHODS: Tuple[str, ...] = (
    "B0_Blind_Local",
    "B1_Permuted_Outcomes",
    "B2_MultiRegion_WebP_CLIP",
    "B3_Uniform_Conservative",
    "B4_Mismatched_Target_Morph",
    "B5_Source_Evaluated_32B_Scalar",
    "B6_Official_WVN_WebP",
    "B6_Official_WVN_k3",
    "Ours_ARD_StudentT_GP_k0",
    "Ours_ARD_StudentT_GP_k3",
    "Poison30_Ours_StudentT_GP",
    "Poison30_Gaussian_GP",
)


def _wilson_ci95(k: int, n: int) -> List[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / float(n)
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    rad = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den
    return [round(max(0.0, ctr - rad) * 100.0, 2), round(min(1.0, ctr + rad) * 100.0, 2)]


def _cluster_boot_ci95(episodes: List[Dict[str, Any]], key: str, n_boot: int = 10000, seed: int = 42) -> List[float]:
    by_cluster: Dict[str, List[float]] = {}
    for e in episodes:
        cid = f"{e['seed']}_{e['course_id']}"
        by_cluster.setdefault(cid, []).append(1.0 if bool(e[key]) else 0.0)
    clusters = list(by_cluster.values())
    m = len(clusters)
    if m == 0:
        return [0.0, 0.0]
    c_means = np.asarray([float(np.mean(c)) for c in clusters], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    boot = c_means[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def _pick_idle_gpu(preferred: str = "0") -> str:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    cands = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            idx, free_mib, util = parts[0], int(parts[1]), int(parts[2])
            if free_mib >= 10000 and util <= 30:
                cands.append((idx == preferred, free_mib, -util, idx))
    if not cands:
        raise RuntimeError(f"No idle GPU with >=10 GiB free VRAM found!\n{out}")
    cands.sort(reverse=True)
    return cands[0][3]


def _summarize_group(sub: List[Dict[str, Any]], clustered: bool = False) -> Dict[str, Any]:
    n = len(sub)
    k_reach = sum(1 for e in sub if e["goal_reached"])
    k_fall = sum(1 for e in sub if e["fell_natural"])
    succ_times = [float(e["time_to_goal_s"]) for e in sub if e["goal_reached"] and e.get("time_to_goal_s") is not None]
    out: Dict[str, Any] = {
        "n": n,
        "k_reach": k_reach,
        "k_fall": k_fall,
        "goal_reach_pct": round(100.0 * k_reach / max(1, n), 2),
        "failure_rate_pct": round(100.0 * (n - k_reach) / max(1, n), 2),
        "natural_fall_pct": round(100.0 * k_fall / max(1, n), 2),
        "mean_progress_m": round(float(np.mean([e["net_progress_m"] for e in sub])), 2) if n else 0.0,
        "mean_stance_slip_mps": round(float(np.mean([e["mean_stance_slip_mps"] for e in sub])), 3) if n else 0.0,
        "mean_energy_kj": round(float(np.mean([e["total_mech_energy_kj"] for e in sub])), 3) if n else 0.0,
        "mean_time_to_goal_success_only_s": round(float(np.mean(succ_times)), 2) if succ_times else None,
        "mean_wire_bytes_per_planning_frame": round(float(np.mean([e["mean_wire_bytes_per_planning_frame"] for e in sub])), 2) if n else 0.0,
    }
    if clustered:
        out["goal_reach_cluster_boot95_pct"] = _cluster_boot_ci95(sub, "goal_reached")
        out["natural_fall_cluster_boot95_pct"] = _cluster_boot_ci95(sub, "fell_natural")
    else:
        out["goal_reach_wilson95_pct"] = _wilson_ci95(k_reach, n)
        out["natural_fall_wilson95_pct"] = _wilson_ci95(k_fall, n)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--embodiments", type=str, nargs="+", default=["g1_flat", "g1_rough", "h1_rough", "go2_rough"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--courses_per_seed", type=int, default=4)
    parser.add_argument("--preferred_gpu", type=str, default="0")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--bundle_dir", type=str, default=str(BUNDLE_DIR))
    parser.add_argument("--partial_dir", type=str, default=str(PARTIAL_DIR))
    parser.add_argument("--out_json", type=str, default=str(PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "node041b_v2_isaac_ard_student_t_gp_report.json"))
    args = parser.parse_args()
    bundle_dir = Path(args.bundle_dir)
    partial_dir = Path(args.partial_dir)

    t0 = time.perf_counter()
    partial_dir.mkdir(parents=True, exist_ok=True)
    all_episodes: List[Dict[str, Any]] = []
    target_geometries: Dict[str, Any] = {}
    run_timings: Dict[str, float] = {}

    for emb_id in args.embodiments:
        for seed in args.seeds:
            out_part = partial_dir / f"eval_{emb_id}_seed{seed}.json"
            if args.skip_existing and out_part.is_file():
                payload = json.loads(out_part.read_text(encoding="utf-8"))
                if payload.get("courses_per_seed") == int(args.courses_per_seed):
                    all_episodes.extend(payload["episodes"])
                    target_geometries[emb_id] = payload.get("measured_geometry", {})
                    run_timings[f"{emb_id}_s{seed}"] = float(payload.get("elapsed_sec", 0.0))
                    print(f">>> Reused completed partial: {out_part.name}", flush=True)
                    continue

            gpu_id = _pick_idle_gpu(args.preferred_gpu)
            env = os.environ.copy()
            env["GPU_ID"] = gpu_id
            env["MIN_RUNTIME_RESERVE_MIB"] = "4096"
            env["CPU_LIMIT"] = "4"
            env["JOB_ID"] = f"n041b_{emb_id}_s{seed}"

            cmd = [
                "bash",
                str(PROJECT_ROOT / "docker" / "run_isaac.sh"),
                "/mnt/nas/zhiweiw/envs/isaac_sim_4.5.0/python.sh",
                str(NAS_PROJECT_ROOT / "scripts" / "u_physreuse" / "run_node041b_isaac_gp_worker.py"),
                "--embodiment", emb_id,
                "--seed", str(seed),
                "--bundle_dir", str(bundle_dir),
                "--courses_per_seed", str(args.courses_per_seed),
                "--out_json", str(out_part),
            ]
            print(f"\n>>> Launching node_041b PhysX 5: {emb_id} seed={seed} on idle GPU {gpu_id}...", flush=True)
            t_run = time.perf_counter()
            res = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if res.returncode != 0 or not out_part.is_file():
                print(res.stdout[-2500:])
                print(res.stderr[-2500:])
                raise RuntimeError(f"node_041b worker failed for {emb_id} seed={seed} (rc={res.returncode})")
            for line in res.stdout.splitlines():
                if "NODE041B_WORKER_DONE" in line or "reach=" in line:
                    print(line, flush=True)
            payload = json.loads(out_part.read_text(encoding="utf-8"))
            all_episodes.extend(payload["episodes"])
            target_geometries[emb_id] = payload.get("measured_geometry", {})
            run_timings[f"{emb_id}_s{seed}"] = round(time.perf_counter() - t_run, 1)

    summary_by_emb: Dict[str, Dict[str, Any]] = {}
    for emb_id in args.embodiments:
        summary_by_emb[emb_id] = {
            m: _summarize_group([e for e in all_episodes if e["embodiment"] == emb_id and e["method"] == m], clustered=False)
            for m in METHODS
        }

    summary_targets = {
        "pooled_unseen_humanoids_all3_summary": {"g1_flat", "g1_rough", "h1_rough"},
        "pooled_unseen_humanoids_2bodies_summary": {"g1_flat", "h1_rough"},
        "cross_policy_quad_go2_rough_summary": {"go2_rough"},
    }
    grouped_summaries = {
        key: {
            m: _summarize_group(
                [e for e in all_episodes if e["embodiment"] in targets and e["method"] == m],
                clustered=True,
            )
            for m in METHODS
        }
        for key, targets in summary_targets.items()
    }

    bundle_manifest = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    report = {
        "benchmark": "node_041b-v2 Multi-Source Isaac Lab 2.1.0 (PhysX 5) VB ARD Student-t GP + Hof (2005) XCoM + Official WVN",
        "engine": "Isaac Lab 2.1.0 / PhysX 5 (official NVIDIA pre-trained rsl_rl checkpoints, zero hardcoded failure rules, zero cheat forces)",
        "source_embodiments": bundle_manifest["source_robots"],
        "eval_embodiments": list(args.embodiments),
        "target_geometries": target_geometries,
        "seeds": list(args.seeds),
        "courses_per_seed": int(args.courses_per_seed),
        "total_episodes": len(all_episodes),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "run_timings_sec": run_timings,
        "stage_b_manifest": bundle_manifest,
        **grouped_summaries,
        "anymal_d_archived_limitation": {
            "anymal_d_flat": "1/8 dry-apron stall in v1",
            "anymal_d_rough": "dry_firm v=0.95 w=0.45 FALL in probe",
        },
        "summary_by_embodiment": summary_by_emb,
        "episodes": all_episodes,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for label, pooled in grouped_summaries.items():
        print(f"\n=== NODE_041B-V2 {label} ===", flush=True)
        for m in METHODS:
            s = pooled[m]
            print(
                f"  {m:30s} | n={s['n']:2d} | reach={s['goal_reach_pct']:5.1f}% {s['goal_reach_cluster_boot95_pct']} | fall={s['natural_fall_pct']:5.1f}% | slip={s['mean_stance_slip_mps']:.3f} | B={s['mean_wire_bytes_per_planning_frame']:6.1f}",
                flush=True,
            )
    print(f"Saved report -> {out_p} (elapsed {report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
