#!/usr/bin/env python3
"""Multi-Seed Statistical Aggregator for Phase 3 Closed-Loop MuJoCo Benchmark.

Reads per-seed `closed_loop_benchmark_report.json` files produced by the Astra-PASS
`scripts/u_physreuse/run_closed_loop_benchmark.py` (without modifying it), validates
identical experimental configuration & distinct seeds, and computes exact multi-seed
`mean ± std` (`ddof=1` for N >= 2) plus pooled episode/MDBI totals across:
  - 5-Arm Causal Audit (`Delta_causal = Arm 2 - Arm 3`)
  - 5 Griffin Field Perturbation Conditions
  - Multi-Embodiment Cohort (`sc2i_agv_4wd4ws`, `quadruped_anymal_d_ood_id`, `heavy_warthog_ugv_ood_extrap`)
  - 5 Competitive Baselines evaluated in the identical 200 Hz MuJoCo + Chrono SCM corridor

Outputs atomic JSON + Markdown reports under `/mnt/nas/zhiweiw/projects/embodied_sim/assets/u_physreuse/reports/`.
"""

from __future__ import annotations

import os

# Guardrail: zero writes to root partition /
os.environ.setdefault("TMPDIR", "/mnt/nas/zhiweiw/scratch/tmp")
os.environ.setdefault("TEMP", "/mnt/nas/zhiweiw/scratch/tmp")
os.environ.setdefault("TMP", "/mnt/nas/zhiweiw/scratch/tmp")
os.environ.setdefault("HF_HOME", "/mnt/nas/zhiweiw/scratch/hf_cache")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
DEFAULT_SEED_DIR = NAS_ROOT / "scratch" / "phase3_seeds"
DEFAULT_REPORT_DIR = NAS_ROOT / "projects" / "embodied_sim" / "assets" / "u_physreuse" / "reports"
DEFAULT_JSON_OUT = DEFAULT_REPORT_DIR / "phase3_multiseed_3seeds_report.json"
DEFAULT_MD_OUT = DEFAULT_REPORT_DIR / "phase3_multiseed_3seeds_summary.md"

SCALAR_GROUP_METRICS: Tuple[str, ...] = (
    "sr_pct",
    "autonomy_pct",
    "catastrophic_failure_pct",
    "energy_mp_mean",
    "peak_slip_mean",
    "peak_mz_mean",
)


def _assert_under_nas(path: Path, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(NAS_ROOT)
    except ValueError as exc:
        raise ValueError(f"{label} ({resolved}) must reside under {NAS_ROOT} (zero writes to /)") from exc
    return resolved


def _atomic_write_text(path: Path, text: str) -> None:
    _assert_under_nas(path, "Output path")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_finite(val: float, name: str) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Non-finite value for '{name}': {val!r}")
    return fval


def _mean_std(values: Sequence[float], name: str, decimals: int = 4) -> Dict[str, Any]:
    arr = np.array([_check_finite(v, name) for v in values], dtype=np.float64)
    if arr.size == 0:
        raise ValueError(f"Empty value sequence for '{name}'")
    ddof = 1 if arr.size >= 2 else 0
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=ddof))
    return {
        "mean": round(mean_v, decimals),
        "std": round(std_v, decimals),
        "min": round(float(np.min(arr)), decimals),
        "max": round(float(np.max(arr)), decimals),
        "per_seed": [round(float(x), decimals) for x in arr.tolist()],
        "std_ddof": ddof,
    }


def _aggregate_group_dicts(per_seed_dicts: Sequence[Dict[str, Any]], group_label: str) -> Dict[str, Any]:
    """Aggregate identical-schema `ClosedLoopMetricsAggregator` summary dicts across seeds."""
    if not per_seed_dicts:
        raise ValueError(f"No seed dicts provided for group '{group_label}'")

    counts = [int(d["count"]) for d in per_seed_dicts]
    total_episodes = int(sum(counts))
    auto_dists = [_check_finite(d["autonomous_distance_m"], f"{group_label}.autonomous_distance_m") for d in per_seed_dicts]
    interventions = [int(d["total_interventions"]) for d in per_seed_dicts]
    total_interventions = int(sum(interventions))
    zero_int_all = all(bool(d.get("zero_interventions", int(d["total_interventions"]) == 0)) for d in per_seed_dicts)

    out: Dict[str, Any] = {
        "num_seeds": len(per_seed_dicts),
        "total_episodes": total_episodes,
        "episodes_per_seed": counts,
        "autonomous_distance_m_total": round(float(sum(auto_dists)), 2),
        "autonomous_distance_m": _mean_std(auto_dists, f"{group_label}.autonomous_distance_m", decimals=2),
        "total_interventions_sum": total_interventions,
        "total_interventions_per_seed": interventions,
        "zero_interventions_all_seeds": zero_int_all,
        "pooled_mdbi_m": round(float(sum(auto_dists)) / float(total_interventions), 2) if total_interventions > 0 else None,
    }

    # Finite MDBI across seeds (never replace None with 0.0)
    finite_mdbis = [
        _check_finite(d["mdbi_m"], f"{group_label}.mdbi_m")
        for d in per_seed_dicts
        if d.get("mdbi_m") is not None
    ]
    out["mdbi_finite_seed_count"] = len(finite_mdbis)
    if finite_mdbis:
        ms_mdbi = _mean_std(finite_mdbis, f"{group_label}.mdbi_m", decimals=2)
        out["mdbi_m_mean"] = ms_mdbi["mean"]
        out["mdbi_m_std"] = ms_mdbi["std"]
        out["mdbi_m_per_seed"] = [
            round(float(d["mdbi_m"]), 2) if d.get("mdbi_m") is not None else None for d in per_seed_dicts
        ]
    else:
        out["mdbi_m_mean"] = None
        out["mdbi_m_std"] = None
        out["mdbi_m_per_seed"] = [None for _ in per_seed_dicts]

    for metric in SCALAR_GROUP_METRICS:
        vals = [_check_finite(d[metric], f"{group_label}.{metric}") for d in per_seed_dicts]
        decimals = 2 if metric.endswith("_pct") else 4
        ms = _mean_std(vals, f"{group_label}.{metric}", decimals=decimals)
        out[f"{metric}_mean"] = ms["mean"]
        out[f"{metric}_std"] = ms["std"]
        out[f"{metric}_per_seed"] = ms["per_seed"]

    # Pooled extremes across all seeds
    out["peak_slip_max"] = round(
        max(_check_finite(d["peak_slip_max"], f"{group_label}.peak_slip_max") for d in per_seed_dicts), 4
    )
    out["peak_mz_max"] = round(
        max(_check_finite(d["peak_mz_max"], f"{group_label}.peak_mz_max") for d in per_seed_dicts), 4
    )
    return out


def _aggregate_keyed_section(
    reports: Sequence[Dict[str, Any]],
    parent_key: str,
    section_key: str,
) -> Dict[str, Any]:
    """Validate matching keys across all seed reports and aggregate each sub-group."""
    ref_section = reports[0][parent_key][section_key]
    ref_keys = list(ref_section.keys())
    ref_key_set = set(ref_keys)
    for idx, rep in enumerate(reports[1:], start=1):
        cur_keys = set(rep[parent_key][section_key].keys())
        if cur_keys != ref_key_set:
            raise ValueError(
                f"Key mismatch in {parent_key}.{section_key} between seed[0] ({sorted(ref_key_set)}) "
                f"and seed[{idx}] ({sorted(cur_keys)})"
            )
    return {
        k: _aggregate_group_dicts(
            [rep[parent_key][section_key][k] for rep in reports],
            group_label=f"{parent_key}.{section_key}.{k}",
        )
        for k in ref_keys
    }


def _validate_reports_compatible(reports: Sequence[Tuple[Path, Dict[str, Any]]]) -> List[int]:
    if not reports:
        raise ValueError("At least one per-seed report is required")

    seeds_seen: List[int] = []
    ref_path, ref = reports[0]
    compat_fields = (
        "mode",
        "embodiments",
        "corridor_goal_m",
        "arms_evaluated",
        "drift_enabled",
        "griffin_conditions",
        "closed_loop_command_hz",
    )

    for path, rep in reports:
        rep_seeds = rep.get("seeds")
        if not isinstance(rep_seeds, list) or len(rep_seeds) != 1:
            raise ValueError(
                f"Expected single-seed report (len(seeds)==1) in {path}, got seeds={rep_seeds!r}"
            )
        seed_val = int(rep_seeds[0])
        if seed_val in seeds_seen:
            raise ValueError(f"Duplicate seed {seed_val} detected in {path}")
        seeds_seen.append(seed_val)

        for field in compat_fields:
            if rep.get(field) != ref.get(field):
                raise ValueError(
                    f"Config mismatch on '{field}' between {ref_path} ({ref.get(field)!r}) "
                    f"and {path} ({rep.get(field)!r})"
                )

        # Cross-check delta_causal_pp consistency with Arm 2 - Arm 3
        arms_dict = rep["u_physreuse_summary"]["by_causal_arm"]
        if "arm2_true_aligned" in arms_dict and "arm3_mismatched_audit" in arms_dict:
            expected_delta = float(arms_dict["arm2_true_aligned"]["sr_pct"]) - float(
                arms_dict["arm3_mismatched_audit"]["sr_pct"]
            )
            reported_delta = _check_finite(rep["u_physreuse_summary"]["delta_causal_pp"], f"{path}.delta_causal_pp")
            if abs(expected_delta - reported_delta) > 0.05:
                raise ValueError(
                    f"Delta_causal mismatch in {path}: reported {reported_delta} vs Arm2-Arm3 {expected_delta}"
                )

    return seeds_seen


def aggregate_phase3_reports(
    input_paths: Sequence[Path],
    json_out: Optional[Path] = None,
    md_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load, validate, aggregate, and optionally persist multi-seed Phase 3 benchmark stats."""
    loaded: List[Tuple[Path, Dict[str, Any]]] = []
    for p in input_paths:
        rp = p.resolve()
        if not rp.is_file():
            raise FileNotFoundError(f"Missing per-seed report: {rp}")
        loaded.append((rp, json.loads(rp.read_text(encoding="utf-8"))))

    # Sort deterministically by seed value
    loaded.sort(key=lambda item: int(item[1]["seeds"][0]))
    seeds = _validate_reports_compatible(loaded)
    reports = [rep for _, rep in loaded]
    ref = reports[0]

    delta_vals = [float(r["u_physreuse_summary"]["delta_causal_pp"]) for r in reports]
    policy_hz_vals = [float(r["median_policy_inference_hz"]) for r in reports]
    cmd_hz_vals = [float(r["closed_loop_command_hz"]) for r in reports]
    elapsed_vals = [float(r["elapsed_sec"]) for r in reports]

    aggregated: Dict[str, Any] = {
        "benchmark": "U-PhysReuse Phase 3 Closed-Loop Multi-Seed Benchmark",
        "mode": ref["mode"],
        "num_seeds": len(seeds),
        "seeds": seeds,
        "std_convention": "unbiased_sample_std_ddof_1" if len(seeds) >= 2 else "single_seed_std_0",
        "std_ddof": 1 if len(seeds) >= 2 else 0,
        "embodiments": ref["embodiments"],
        "corridor_goal_m": ref["corridor_goal_m"],
        "arms_evaluated": ref["arms_evaluated"],
        "drift_enabled": ref["drift_enabled"],
        "griffin_conditions": ref["griffin_conditions"],
        "elapsed_sec": _mean_std(elapsed_vals, "elapsed_sec", decimals=2),
        "median_policy_inference_hz": _mean_std(policy_hz_vals, "median_policy_inference_hz", decimals=2),
        "closed_loop_command_hz": _mean_std(cmd_hz_vals, "closed_loop_command_hz", decimals=2),
        "delta_causal_pp": _mean_std(delta_vals, "delta_causal_pp", decimals=2),
        "u_physreuse_summary": {
            "overall": _aggregate_group_dicts(
                [r["u_physreuse_summary"]["overall"] for r in reports],
                group_label="u_physreuse_summary.overall",
            ),
            "by_causal_arm": _aggregate_keyed_section(reports, "u_physreuse_summary", "by_causal_arm"),
            "by_condition": _aggregate_keyed_section(reports, "u_physreuse_summary", "by_condition"),
            "by_embodiment": _aggregate_keyed_section(reports, "u_physreuse_summary", "by_embodiment"),
        },
        "baselines_summary": {
            "overall": _aggregate_group_dicts(
                [r["baselines_summary"]["overall"] for r in reports],
                group_label="baselines_summary.overall",
            ),
            "by_condition": _aggregate_keyed_section(reports, "baselines_summary", "by_condition"),
            "by_embodiment": _aggregate_keyed_section(reports, "baselines_summary", "by_embodiment"),
        },
        "per_seed_provenance": [
            {
                "seed": int(rep["seeds"][0]),
                "path": str(path),
                "sha256": _sha256_file(path),
                "elapsed_sec": float(rep["elapsed_sec"]),
                "delta_causal_pp": float(rep["u_physreuse_summary"]["delta_causal_pp"]),
                "arm2_sr_pct": float(rep["u_physreuse_summary"]["by_causal_arm"]["arm2_true_aligned"]["sr_pct"]),
                "arm3_sr_pct": float(rep["u_physreuse_summary"]["by_causal_arm"]["arm3_mismatched_audit"]["sr_pct"]),
                "median_policy_inference_hz": float(rep["median_policy_inference_hz"]),
            }
            for path, rep in loaded
        ],
    }

    if json_out is not None:
        _atomic_write_text(json_out, json.dumps(aggregated, indent=2) + "\n")
    if md_out is not None:
        _atomic_write_text(md_out, render_markdown_summary(aggregated))
    return aggregated


def _fmt_pm(mean_v: float, std_v: float, decimals: int = 2) -> str:
    return f"{mean_v:.{decimals}f} ± {std_v:.{decimals}f}"


def _fmt_mdbi(group: Dict[str, Any]) -> str:
    if group.get("zero_interventions_all_seeds") or group.get("pooled_mdbi_m") is None:
        return "∞ (0 int.)"
    if group.get("mdbi_m_mean") is not None and group.get("mdbi_finite_seed_count", 0) == group["num_seeds"]:
        return f"{group['mdbi_m_mean']:.2f} ± {group['mdbi_m_std']:.2f} (pooled {group['pooled_mdbi_m']:.2f})"
    return f"pooled {group['pooled_mdbi_m']:.2f}"


def render_markdown_summary(agg: Dict[str, Any]) -> str:
    dc = agg["delta_causal_pp"]
    phz = agg["median_policy_inference_hz"]
    chz = agg["closed_loop_command_hz"]
    lines: List[str] = [
        f"# U-PhysReuse Phase 3 Closed-Loop Multi-Seed Benchmark ({agg['num_seeds']} Seeds: {agg['seeds']})",
        "",
        f"- **Mode**: `{agg['mode']}` | **Seeds**: `{agg['seeds']}` (`ddof={agg['std_ddof']}`) | "
        f"**Corridor Goal**: `{agg['corridor_goal_m']} m` | **Runtime Drift**: `{agg['drift_enabled']}`",
        f"- **Median Policy Inference Rate**: `{_fmt_pm(phz['mean'], phz['std'])} Hz` | "
        f"**Closed-Loop Command Rate**: `{chz['mean']:.2f} Hz`",
        f"- **Embodiments**: `{', '.join(agg['embodiments'])}`",
        f"- **Griffin Conditions**: `{', '.join(agg['griffin_conditions'])}`",
        f"- **Delta_causal (Arm 2 − Arm 3)**: **`{_fmt_pm(dc['mean'], dc['std'])} pp`** (per-seed: `{dc['per_seed']}`)",
        "",
        "## 1. 5-Arm Causal Audit (U-PhysReuse, Mean ± Std Across Seeds)",
        "",
        "| Causal Arm | Total Eps | SR (%) | Autonomy (%) | Catastrophic (%) | MDBI (m) | Energy M_p | Peak Slip |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm, g in agg["u_physreuse_summary"]["by_causal_arm"].items():
        lines.append(
            f"| `{arm}` | {g['total_episodes']} | {_fmt_pm(g['sr_pct_mean'], g['sr_pct_std'])} | "
            f"{_fmt_pm(g['autonomy_pct_mean'], g['autonomy_pct_std'])} | "
            f"{_fmt_pm(g['catastrophic_failure_pct_mean'], g['catastrophic_failure_pct_std'])} | "
            f"{_fmt_mdbi(g)} | {_fmt_pm(g['energy_mp_mean_mean'], g['energy_mp_mean_std'])} | "
            f"{_fmt_pm(g['peak_slip_mean_mean'], g['peak_slip_mean_std'], 4)} |"
        )

    lines.extend([
        "",
        "## 2. Griffin Field Perturbation Sweep (All 5 Arms Pooled per Condition)",
        "",
        "| Griffin Condition | Total Eps | SR (%) | Autonomy (%) | Catastrophic (%) | MDBI (m) | Energy M_p |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cond, g in agg["u_physreuse_summary"]["by_condition"].items():
        lines.append(
            f"| `{cond}` | {g['total_episodes']} | {_fmt_pm(g['sr_pct_mean'], g['sr_pct_std'])} | "
            f"{_fmt_pm(g['autonomy_pct_mean'], g['autonomy_pct_std'])} | "
            f"{_fmt_pm(g['catastrophic_failure_pct_mean'], g['catastrophic_failure_pct_std'])} | "
            f"{_fmt_mdbi(g)} | {_fmt_pm(g['energy_mp_mean_mean'], g['energy_mp_mean_std'])} |"
        )

    lines.extend([
        "",
        "## 3. Multi-Embodiment Cohort Breakdown (All 5 Arms × 5 Griffin Conditions)",
        "",
        "| Embodiment | Total Eps | SR (%) | Autonomy (%) | Catastrophic (%) | MDBI (m) | Energy M_p |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for emb, g in agg["u_physreuse_summary"]["by_embodiment"].items():
        lines.append(
            f"| `{emb}` | {g['total_episodes']} | {_fmt_pm(g['sr_pct_mean'], g['sr_pct_std'])} | "
            f"{_fmt_pm(g['autonomy_pct_mean'], g['autonomy_pct_std'])} | "
            f"{_fmt_pm(g['catastrophic_failure_pct_mean'], g['catastrophic_failure_pct_std'])} | "
            f"{_fmt_mdbi(g)} | {_fmt_pm(g['energy_mp_mean_mean'], g['energy_mp_mean_std'])} |"
        )

    lines.extend([
        "",
        "## 4. Five Competitive Baselines (Identical 200 Hz MuJoCo + Chrono SCM Corridor)",
        "",
        "| Baseline | Total Eps | SR (%) | Autonomy (%) | Catastrophic (%) | MDBI (m) | Energy M_p | Peak Slip |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for bname, g in agg["baselines_summary"]["by_condition"].items():
        lines.append(
            f"| `{bname}` | {g['total_episodes']} | {_fmt_pm(g['sr_pct_mean'], g['sr_pct_std'])} | "
            f"{_fmt_pm(g['autonomy_pct_mean'], g['autonomy_pct_std'])} | "
            f"{_fmt_pm(g['catastrophic_failure_pct_mean'], g['catastrophic_failure_pct_std'])} | "
            f"{_fmt_mdbi(g)} | {_fmt_pm(g['energy_mp_mean_mean'], g['energy_mp_mean_std'])} | "
            f"{_fmt_pm(g['peak_slip_mean_mean'], g['peak_slip_mean_std'], 4)} |"
        )

    lines.extend([
        "",
        "## 5. Per-Seed Provenance",
        "",
        "| Seed | Elapsed (s) | Arm 2 SR (%) | Arm 3 SR (%) | Delta_causal (pp) | Policy Hz | SHA-256 (prefix) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for p in agg["per_seed_provenance"]:
        lines.append(
            f"| {p['seed']} | {p['elapsed_sec']:.1f} | {p['arm2_sr_pct']:.2f} | {p['arm3_sr_pct']:.2f} | "
            f"{p['delta_causal_pp']:.2f} | {p['median_policy_inference_hz']:.2f} | `{p['sha256'][:12]}` |"
        )
    return "\n".join(lines) + "\n"


def _resolve_default_inputs(seed_dir: Path, seeds: Sequence[int]) -> List[Path]:
    return [seed_dir / f"seed_{int(s)}" / "closed_loop_benchmark_report.json" for s in seeds]


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate multi-seed Phase 3 closed-loop MuJoCo reports.")
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="*",
        default=None,
        help="Explicit list of per-seed closed_loop_benchmark_report.json paths.",
    )
    parser.add_argument(
        "--seed-dir",
        type=Path,
        default=DEFAULT_SEED_DIR,
        help="Base directory containing seed_<k>/closed_loop_benchmark_report.json when --inputs is omitted.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="Seeds to locate under --seed-dir when --inputs is omitted.",
    )
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_OUT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_OUT)
    args = parser.parse_args()

    inputs = list(args.inputs) if args.inputs else _resolve_default_inputs(args.seed_dir, args.seeds)
    agg = aggregate_phase3_reports(inputs, json_out=args.json_out, md_out=args.md_out)
    print(
        json.dumps(
            {
                "num_seeds": agg["num_seeds"],
                "seeds": agg["seeds"],
                "std_ddof": agg["std_ddof"],
                "delta_causal_pp": agg["delta_causal_pp"],
                "arm1_sr_pct": {
                    "mean": agg["u_physreuse_summary"]["by_causal_arm"]["arm1_oracle_modality_upper_bound"]["sr_pct_mean"],
                    "std": agg["u_physreuse_summary"]["by_causal_arm"]["arm1_oracle_modality_upper_bound"]["sr_pct_std"],
                },
                "arm2_sr_pct": {
                    "mean": agg["u_physreuse_summary"]["by_causal_arm"]["arm2_true_aligned"]["sr_pct_mean"],
                    "std": agg["u_physreuse_summary"]["by_causal_arm"]["arm2_true_aligned"]["sr_pct_std"],
                },
                "arm3_sr_pct": {
                    "mean": agg["u_physreuse_summary"]["by_causal_arm"]["arm3_mismatched_audit"]["sr_pct_mean"],
                    "std": agg["u_physreuse_summary"]["by_causal_arm"]["arm3_mismatched_audit"]["sr_pct_std"],
                },
                "json_out": str(args.json_out),
                "md_out": str(args.md_out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
