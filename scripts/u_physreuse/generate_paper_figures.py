#!/usr/bin/env python3
"""Publication-Quality 300-DPI Figure Generator for U-PhysReuse Experiments.

Generates crisp, publication-ready 300-DPI figures under `assets/u_physreuse/figures/`
from verified JSON experiment reports (zero writes to `/`, `os.nice >= 10` enforced):
  1. `fig2_real_agtcv_multibackbone_depth_and_recal.png`
     <- `phase1_real_agtcv_multibackbone_a100.json`
  2. `fig3_phase2_arn_ablation_a100.png`
     <- `phase2_arn_ablation_a100.json`
  3. `fig4_phase1_4trap_multibackbone_a100.png`
     <- `phase1_real_a100_report.json` (modular auto-hook; plots all `status == "ok"` backbones)
  4. `fig5_phase2_ood_embodiments.png`
     <- `phase2_ood_embodiment_eval.json` (modular auto-hook when present)
  5. `fig6_phase3_closed_loop_causal_griffin.png`
     <- `phase3_multiseed_3seeds_report.json` (falls back to `closed_loop_benchmark_report.json`)
  6. `fig7_phase1_pareto_and_ablation.png`
     <- `phase1_pareto_ablation_a100.json`
  7. `fig8_phase2_joint_proprio_tradeoff.png`
     <- `phase2_joint_proprio_ood_eval.json`

Run with `/usr/bin/python3` (has matplotlib) or any Python environment with matplotlib + numpy.
"""

from __future__ import annotations

import os

# Enforce NAS-only matplotlib/temp caches before importing matplotlib (ZERO writes to /)
os.environ["MPLCONFIGDIR"] = "/mnt/nas/zhiweiw/scratch/mpl_cache"
os.environ["XDG_CACHE_HOME"] = "/mnt/nas/zhiweiw/scratch/xdg_cache"
os.environ["TMPDIR"] = "/mnt/nas/zhiweiw/scratch/tmp"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "assets" / "u_physreuse" / "reports"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "assets" / "u_physreuse" / "figures"

# Consistent publication-ready palette (colorblind-friendly Okabe-Ito inspired)
PALETTE = {
    "navy": "#1B4965",
    "teal": "#2A9D8F",
    "amber": "#E9A03B",
    "coral": "#D95D39",
    "purple": "#6D597A",
    "slate": "#5C6B73",
    "gray": "#9AA5B1",
    "sky": "#4EA8DE",
    "crimson": "#B5174E",
}

BACKBONE_LABELS = {
    "dinov2_b14": "DINOv2-B/14",
    "dinov2_l14": "DINOv2-L/14",
    "clip_vit_b32": "CLIP ViT-B/32",
    "convnext_s_lwir": "ConvNeXt-S",
}


def _require_nas_path(path: Path) -> Path:
    res = path.expanduser().resolve()
    if os.path.commonpath([str(res), str(NAS_ROOT)]) != str(NAS_ROOT):
        raise ValueError(f"Path {res} is outside allowed NAS root {NAS_ROOT}")
    return res


def _enforce_nice_ge_10() -> int:
    cur = os.nice(0)
    if cur < 10:
        os.nice(10 - cur)
    eff = os.nice(0)
    if eff < 10:
        raise RuntimeError(f"Failed to enforce os.nice(0) >= 10 (got {eff})")
    return eff


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def _atomic_savefig(fig: plt.Figure, out_path: Path) -> Path:
    safe = _require_nas_path(out_path)
    safe.parent.mkdir(parents=True, exist_ok=True)
    tmp = safe.with_name(f".{safe.stem}.tmp{safe.suffix}")
    fig.savefig(str(tmp), dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    os.replace(tmp, safe)
    return safe


def _annotate_bars(
    ax: plt.Axes,
    bars: Any,
    fmt: str = "{:.2f}",
    dy: float = 0.015,
    fontsize: float = 7.8,
    yerrs: Optional[List[float]] = None,
    dx: float = 0.0,
) -> None:
    for idx, b in enumerate(bars):
        h = float(b.get_height())
        if not np.isfinite(h):
            continue
        err = float(yerrs[idx]) if (yerrs is not None and idx < len(yerrs) and np.isfinite(yerrs[idx])) else 0.0
        ax.text(
            b.get_x() + b.get_width() / 2.0 + dx,
            h + err + dy,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold",
            color="#222222",
        )


# ---------------------------------------------------------------------------
# Figure 2: Real-World AGT-CV 4-Backbone Depth Sweep, Retrieval, & Causal Recal
# ---------------------------------------------------------------------------

def plot_fig2_real_agtcv_multibackbone(report_path: Path, out_path: Path) -> Dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    bb_keys = [k for k in ("convnext_s_lwir", "clip_vit_b32", "dinov2_l14", "dinov2_b14") if k in data["backbones"] and data["backbones"][k].get("available")]
    if not bb_keys:
        raise ValueError("No available backbones in phase1_real_agtcv_multibackbone_a100.json")
    labels = [BACKBONE_LABELS.get(k, k) for k in bb_keys]
    x = np.arange(len(bb_keys), dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.4))
    fig.suptitle(
        "Real-World 8.2 km Disjoint Field Benchmark (AGT-CV: Wissahickon \u2192 Fairmount, 4 Backbones \u00d7 3 Seeds on A100)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )

    # Panel (a): Zero-Shot Cross-Site Slip ROC-AUC Depth Sweep + 1.0 KB PQ-8
    ax = axes[0, 0]
    series_a = [
        ("Shallow (0\u201325%)", "shallow_probe_uav", PALETTE["gray"]),
        ("Mid Probe (55\u201375%)", "mid_probe_uav", PALETTE["sky"]),
        ("Final (100%)", "final_probe_uav", PALETTE["purple"]),
        ("Random Control", "random_probe_uav", PALETTE["slate"]),
        ("1 KB Mid FFM PQ-8", "mid_ffm_pq8_uav", PALETTE["teal"]),
        ("1 KB Low-Rank PQ-8", "pca_residual_lowrank_ffm_pq8_uav", PALETTE["navy"]),
    ]
    w = 0.13
    for i, (sname, skey, col) in enumerate(series_a):
        means = [float(data["backbones"][b]["depth_sweep_zero_shot_slip"][skey]["roc_auc_mean"]) for b in bb_keys]
        stds = [float(data["backbones"][b]["depth_sweep_zero_shot_slip"][skey]["roc_auc_std"] or 0.0) for b in bb_keys]
        pos = x + (i - (len(series_a) - 1) / 2.0) * w
        bars = ax.bar(pos, means, width=w * 0.92, yerr=stds, capsize=2.2, color=col, label=sname, edgecolor="white", linewidth=0.5, error_kw={"elinewidth": 0.9})
        if skey == "mid_ffm_pq8_uav":
            _annotate_bars(ax, bars, fmt="{:.2f}", dy=0.012, fontsize=6.4, yerrs=stds, dx=-0.025)
        elif skey == "pca_residual_lowrank_ffm_pq8_uav":
            _annotate_bars(ax, bars, fmt="{:.2f}", dy=0.020, fontsize=6.4, yerrs=stds, dx=0.032)

    jpeg_auc = float(data["equal_byte_jpeg_baselines"]["jpeg_10kb_per_region_640b"]["roc_auc_mean"])
    ax.axhline(jpeg_auc, color=PALETTE["coral"], linestyle="--", linewidth=1.3, label=f"640 B/reg JPEG (32\u00d7 bytes): {jpeg_auc:.2f}")
    ax.axhline(0.50, color="#666666", linestyle=":", linewidth=1.0, label="Chance (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.25, 0.96)
    ax.set_yticks(np.arange(0.30, 0.95, 0.10))
    ax.set_ylabel("Zero-Shot Cross-Site Slip ROC-AUC")
    ax.set_title("(a) Depth Sweep & 1.0 KB PQ-8 Zero-Shot Slip Transfer (8.2 km)", pad=8)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, fontsize=7.6)

    # Panel (b): Pure-Feature ~90 deg UAV->Husky Retrieval MRR (Aha Moment #4: Low-Rank/PCA beats MLP 4/4!)
    ax = axes[0, 1]
    series_b = [
        ("1 KB Unconstrained MLP PQ-8", ["unconstrained_mlp_ffm_pq8", "pure_feature", "mrr"], PALETTE["coral"]),
        ("1 KB Low-Rank PCA-Res PQ-8", ["pca_residual_lowrank_ffm_pq8", "pure_feature", "mrr"], PALETTE["navy"]),
        ("1 KB Frozen PCA PQ-8", ["pca_frozen_basis_pq8", "pure_feature", "mrr"], PALETTE["teal"]),
        ("Uncompressed Raw Mid (61 KB)", ["uncompressed_references", "raw_mid_cosine", "pure_feature", "mrr"], PALETTE["amber"]),
    ]
    wb = 0.19
    for i, (sname, path_k, col) in enumerate(series_b):
        vals = []
        for b in bb_keys:
            cur = data["backbones"][b]["crossview_retrieval_90deg"]
            for pk in path_k:
                cur = cur[pk]
            vals.append(float(cur))
        pos = x + (i - (len(series_b) - 1) / 2.0) * wb
        bars = ax.bar(pos, vals, width=wb * 0.92, color=col, label=sname, edgecolor="white", linewidth=0.6)
        _annotate_bars(ax, bars, fmt="{:.3f}", dy=0.007, fontsize=7.2)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 0.44)
    ax.set_yticks(np.arange(0.0, 0.45, 0.05))
    ax.set_ylabel("Pure-Feature ~90\u00b0 Retrieval MRR (No Anchor)")
    ax.set_title("(b) Pure-Feature ~90\u00b0 UAV\u2192Husky Retrieval: Low-Rank/PCA Beats MLP 4/4", pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.2)

    # Panel (c): Causal Online Episodic Recalibration Stream ROC-AUC (k = 0, 1, 3, 5, 8)
    ax = axes[1, 0]
    ks = [0, 1, 3, 5, 8]
    bb_colors = {
        "convnext_s_lwir": PALETTE["coral"],
        "clip_vit_b32": PALETTE["navy"],
        "dinov2_l14": PALETTE["teal"],
        "dinov2_b14": PALETTE["purple"],
    }
    bb_markers = {"convnext_s_lwir": "s", "clip_vit_b32": "o", "dinov2_l14": "^", "dinov2_b14": "D"}
    for b in bb_keys:
        bk = data["backbones"][b]["causal_episodic_recalibration"]["unconstrained_mlp_ffm_pq8"]["by_k"]
        aucs = [float(bk[f"k_{k}"]["full_causal_stream_n26"]["experience_store_retriever"]["roc_auc_mean"]) for k in ks]
        ax.plot(ks, aucs, marker=bb_markers[b], linewidth=2.2, markersize=6.5, color=bb_colors[b], label=f"{BACKBONE_LABELS[b]} ({aucs[0]:.2f} \u2192 {aucs[-1]:.2f})")
    ax.axhline(0.50, color="#666666", linestyle=":", linewidth=1.0, label="Chance (0.50)")
    ax.set_xticks(ks)
    ax.set_ylim(0.38, 0.98)
    ax.set_yticks(np.arange(0.40, 1.00, 0.10))
    ax.set_xlabel("Causal Past Site-2 Husky Contacts k (Strictly j < t)")
    ax.set_ylabel("Online Slip ROC-AUC (Full Stream, n=26)")
    ax.set_title("(c) Causal Episodic Recalibration: Slip Ranking AUC vs Past Contacts k", pad=8)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.3)

    # Panel (d): Causal Online Episodic Recalibration Shared-Cohort MAE (t=8..25, n=18)
    ax = axes[1, 1]
    for b in bb_keys:
        bk = data["backbones"][b]["causal_episodic_recalibration"]["unconstrained_mlp_ffm_pq8"]["by_k"]
        maes = [float(bk[f"k_{k}"]["shared_full_history_cohort_t8_25_n18"]["experience_store_retriever"]["mae_mean"]) for k in ks]
        pct = (maes[2] - maes[0]) / maes[0] * 100.0
        ax.plot(ks, maes, marker=bb_markers[b], linewidth=2.2, markersize=6.5, color=bb_colors[b], label=f"{BACKBONE_LABELS[b]} (k=3: {pct:+.1f}%)")
    # Blind running mean baseline (shared across backbones)
    bk0 = data["backbones"][bb_keys[0]]["causal_episodic_recalibration"]["unconstrained_mlp_ffm_pq8"]["by_k"]
    blind_maes = [float(bk0[f"k_{k}"]["shared_full_history_cohort_t8_25_n18"]["blind_running_mean_control"]["mae_mean"]) for k in ks]
    ax.plot(ks, blind_maes, linestyle="--", marker="x", linewidth=1.8, markersize=6.0, color="#444444", label="Blind Running Mean (No Vision)")
    ax.set_xticks(ks)
    ax.set_ylim(0.06, 0.25)
    ax.set_yticks(np.arange(0.06, 0.25, 0.03))
    ax.set_xlabel("Causal Past Site-2 Husky Contacts k (Strictly j < t)")
    ax.set_ylabel("Shared-Cohort Slip MAE (n=18, Lower = Better)")
    ax.set_title("(d) Causal Episodic Recalibration Cuts Unseen-Park MAE ~50% in k=3 Contacts", pad=8)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=8.3)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    saved = _atomic_savefig(fig, out_path)
    return {"figure": str(saved), "source": str(report_path), "backbones": bb_keys}


# ---------------------------------------------------------------------------
# Figure 3: Phase 2 ARN vs No-ARN 3-Seed A100-40GB Ablation
# ---------------------------------------------------------------------------

def plot_fig3_phase2_arn_ablation(report_path: Path, out_path: Path) -> Dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    s_arn = data["summary"]["with_arn"]
    s_no = data["summary"]["without_arn"]

    embs = ["quadruped_medium_anymalc", "tracked_rover_light", "sc2i_agv_4wd4ws"]
    emb_labels = ["ANYmal-C\n(Quadruped 32 kg)", "Tracked Rover\n(Skid 22 kg)", "SC2I AGV\n(4WD 55 kg)"]
    x = np.arange(len(embs), dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.2))
    fig.suptitle(
        "Phase 2 Multi-Embodiment Adaptive Reward Normalization (ARN) Ablation (3 Seeds \u00d7 150 Epochs on A100-40GB)",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )

    # Panel (a): Unweighted Per-Embodiment DiT-CFM Policy Loss (Lower is Better)
    ax = axes[0]
    w = 0.34
    arn_m = [float(s_arn["per_embodiment"][e]["cfm_loss_mean"]) for e in embs]
    arn_s = [float(s_arn["per_embodiment"][e]["cfm_loss_std"]) for e in embs]
    no_m = [float(s_no["per_embodiment"][e]["cfm_loss_mean"]) for e in embs]
    no_s = [float(s_no["per_embodiment"][e]["cfm_loss_std"]) for e in embs]

    b1 = ax.bar(x - w / 2, arn_m, width=w, yerr=arn_s, capsize=3.5, color=PALETTE["teal"], label="With ARN (Ours)", edgecolor="white")
    b2 = ax.bar(x + w / 2, no_m, width=w, yerr=no_s, capsize=3.5, color=PALETTE["coral"], label="Without ARN", edgecolor="white")
    for i in range(len(embs)):
        red = (arn_m[i] - no_m[i]) / no_m[i] * 100.0
        top = max(arn_m[i] + arn_s[i], no_m[i] + no_s[i])
        ax.text(x[i], top + 0.0008, f"{red:+.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PALETTE["navy"])
    ax.set_xticks(x)
    ax.set_xticklabels(emb_labels)
    ax.set_ylim(0.0, 0.0175)
    ax.set_yticks(np.arange(0.0, 0.018, 0.003))
    ax.set_ylabel("Unweighted DiT-CFM Policy Loss (Lower = Better)")
    ax.set_title("(a) Per-Embodiment Unweighted Policy Error")
    ax.legend(loc="upper left", frameon=True)

    # Panel (b): Advantage Weight Mean +/- Std (Bimodal Saturation Diagnostic)
    ax = axes[1]
    aw_arn_m = [float(s_arn["per_embodiment"][e]["adv_weight_mean"]) for e in embs]
    aw_arn_s = [float(s_arn["per_embodiment"][e]["adv_weight_std"]) for e in embs]
    aw_no_m = [float(s_no["per_embodiment"][e]["adv_weight_mean"]) for e in embs]
    aw_no_s = [float(s_no["per_embodiment"][e]["adv_weight_std"]) for e in embs]

    b1 = ax.bar(x - w / 2, aw_arn_m, width=w, yerr=aw_arn_s, capsize=3.5, color=PALETTE["teal"], label=f"With ARN (max/min={s_arn['adv_weight_ratio_mean']:.3f})", edgecolor="white")
    b2 = ax.bar(x + w / 2, aw_no_m, width=w, yerr=aw_no_s, capsize=3.5, color=PALETTE["coral"], label=f"No ARN (max/min={s_no['adv_weight_ratio_mean']:.3f})", edgecolor="white")
    ax.axhline(1.0, color="#555555", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(emb_labels)
    ax.set_ylim(0.0, 3.25)
    ax.set_yticks(np.arange(0.0, 3.2, 0.5))
    ax.set_ylabel("Sample Advantage Weight (Mean \u00b1 Std)")
    ax.set_title("(b) ARN Prevents ~10\u00d7 Bimodal Weight Explosion")
    ax.legend(loc="upper left", frameon=True, fontsize=8.3)

    # Panel (c): Weighted Train Loss Illusion vs True Unweighted Mean CFM Loss
    ax = axes[2]
    cats = ["Weighted Train\nCFM Loss", "True Unweighted\n3-Emb Mean CFM"]
    xc = np.arange(len(cats), dtype=np.float64)
    arn_agg = [float(s_arn["final_cfm_loss_mean"]), float(np.mean(arn_m))]
    no_agg = [float(s_no["final_cfm_loss_mean"]), float(np.mean(no_m))]

    b1 = ax.bar(xc - w / 2, arn_agg, width=w, color=PALETTE["teal"], label="With ARN (Ours)", edgecolor="white")
    b2 = ax.bar(xc + w / 2, no_agg, width=w, color=PALETTE["coral"], label="Without ARN", edgecolor="white")
    _annotate_bars(ax, b1, fmt="{:.4f}", dy=0.0003, fontsize=8.2)
    _annotate_bars(ax, b2, fmt="{:.4f}", dy=0.0003, fontsize=8.2)
    ax.annotate(
        "-22.4% true error\nwith ARN!",
        xy=(1.0 - w / 2, arn_agg[1] + 0.0008),
        xytext=(0.72, 0.0132),
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"], "lw": 1.3},
        fontsize=8.5,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylim(0.0, 0.0155)
    ax.set_yticks(np.arange(0.0, 0.016, 0.003))
    ax.set_ylabel("DiT-CFM Flow-Matching MSE")
    ax.set_title("(c) Weighted-Loss Illusion vs True Unweighted Error")
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    saved = _atomic_savefig(fig, out_path)
    return {"figure": str(saved), "source": str(report_path), "embodiments": embs}


# ---------------------------------------------------------------------------
# Figure 4 (Auto-Hook): Phase 1 4-Trap Multi-Backbone Go/No-Go Gates (1-3)
# ---------------------------------------------------------------------------

def plot_fig4_phase1_4trap_multibackbone(report_path: Path, out_path: Path) -> Dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    ok_bbs = [k for k, v in data.get("backbones", {}).items() if isinstance(v, dict) and str(v.get("status", "")).lower() == "ok"]
    if not ok_bbs:
        raise ValueError("No status=='ok' backbones in phase1_real_a100_report.json")
    labels = [BACKBONE_LABELS.get(k, k) for k in ok_bbs]
    x = np.arange(len(ok_bbs), dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.5))
    fig.suptitle(
        f"Phase 1 4-Trap Real-Sensor Multi-Backbone Go/No-Go Gates (1\u20133) on A100 ({len(ok_bbs)} Completed Backbones)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )

    # Panel (a): Gate 1 Same-Semantic Macro ROC-AUC (UAV LWIR & Joint)
    ax = axes[0]
    g1_methods = [
        ("Mid FFM PQ-8 (UAV LWIR)", "mid_layer_ffm_pq8", "per_modality", PALETTE["navy"]),
        ("Mid FFM PQ-8 (All)", "mid_layer_ffm_pq8", "macro", PALETTE["teal"]),
        ("Shallow (0\u201325%)", "shallow_0_25_pct", "macro", PALETTE["amber"]),
        ("Random Control", "untrained_random_encoder", "macro", PALETTE["gray"]),
        ("Self-Stitch Control", "self_stitch_capacity_control", "macro", PALETTE["purple"]),
    ]
    w = 0.16
    for i, (sname, mkey, mode, col) in enumerate(g1_methods):
        vals = []
        for b in ok_bbs:
            md = data["backbones"][b]["gate1_shallow_vs_midlayer"]["methods"].get(mkey, {})
            if mode == "per_modality":
                val = md.get("per_modality_same_semantic_auc", {}).get("uav_lwir", md.get("same_semantic_macro_auc", 0.0))
            else:
                val = md.get("same_semantic_macro_auc", 0.0)
            vals.append(float(val or 0.0))
        pos = x + (i - (len(g1_methods) - 1) / 2.0) * w
        bars = ax.bar(pos, vals, width=w * 0.92, color=col, label=sname, edgecolor="white")
        if mkey == "mid_layer_ffm_pq8" and mode == "per_modality":
            _annotate_bars(ax, bars, fmt="{:.2f}", dy=0.015, fontsize=7.5)
    ax.axhline(0.50, color="#666666", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.35, 1.12)
    ax.set_yticks(np.arange(0.40, 1.05, 0.10))
    ax.set_ylabel("Same-Semantic Macro ROC-AUC")
    ax.set_title("(a) Gate 1: Defeat Shallow Linear Illusion", pad=8)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94, fontsize=7.3)

    # Panel (b): Gate 2 Extreme Cross-View (90-120 deg) Recall@5
    ax = axes[1]
    g2_series = [
        ("3D-Anchored FCF/PQ-8", "anchored_fcf_pq8", PALETTE["navy"]),
        ("Anchor-Only Control", "anchor_only_control", PALETTE["amber"]),
        ("Semantic Baseline", "semantic_baseline", PALETTE["teal"]),
        ("Pure 2D Shallow Proj", "pure_2d_shallow_proj", PALETTE["coral"]),
    ]
    w2 = 0.19
    for i, (sname, mkey, col) in enumerate(g2_series):
        vals = [float(data["backbones"][b]["gate2_crossview_retrieval"]["by_view_angle"]["90-120_deg"][mkey]["recall@5"]) for b in ok_bbs]
        pos = x + (i - (len(g2_series) - 1) / 2.0) * w2
        bars = ax.bar(pos, vals, width=w2 * 0.92, color=col, label=sname, edgecolor="white")
        if mkey in ("anchored_fcf_pq8", "pure_2d_shallow_proj"):
            _annotate_bars(ax, bars, fmt="{:.2f}", dy=0.012, fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 0.65)
    ax.set_ylabel("90\u00b0\u2013120\u00b0 Cross-View Recall@5")
    ax.set_title("(b) Gate 2: Extreme 90\u00b0\u2013120\u00b0 Cross-View Retrieval")
    ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    # Panel (c): Gate 3 5-Arm Causal Audit + Equal-Byte <=10 KB JPEG
    ax = axes[2]
    g3_series = [
        ("Arm 1 (Lossless Oracle)", ("arms_summary", "arm1_oracle_modality_upper_bound", "mean"), PALETTE["purple"]),
        ("Arm 2 (1 KB PQ-8, Ours)", ("arms_summary", "arm2_true_aligned", "mean"), PALETTE["navy"]),
        ("Arm 3 (Mismatched Swap)", ("arms_summary", "arm3_mismatched_audit", "mean"), PALETTE["crimson"]),
        ("Arm 5 (Zeroed Local)", ("arms_summary", "arm5_zeroed_local_only", "mean"), PALETTE["gray"]),
        ("<=10 KB JPEG Fused", ("jpeg_10kb_summary", "mean_score"), PALETTE["amber"]),
    ]
    w3 = 0.16
    for i, (sname, pkeys, col) in enumerate(g3_series):
        vals = []
        for b in ok_bbs:
            cur: Any = data["backbones"][b]["gate3_causal_audit_and_jpeg"]
            for pk in pkeys:
                cur = cur[pk]
            vals.append(float(cur))
        pos = x + (i - (len(g3_series) - 1) / 2.0) * w3
        bars = ax.bar(pos, vals, width=w3 * 0.92, color=col, label=sname, edgecolor="white")
        if sname.startswith("Arm 2"):
            _annotate_bars(ax, bars, fmt="{:.2f}", dy=0.015, fontsize=7.5)
        elif sname.startswith("Arm 3"):
            _annotate_bars(ax, bars, fmt="{:.2f}", dy=0.014, fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.05, 1.08)
    ax.set_yticks(np.arange(0.10, 1.05, 0.10))
    ax.set_ylabel("Hazard Prediction Accuracy")
    ax.set_title("(c) Gate 3: 5-Arm Causal Audit & <=10 KB JPEG", pad=8)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.94, fontsize=7.2)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    saved = _atomic_savefig(fig, out_path)
    return {"figure": str(saved), "source": str(report_path), "backbones": ok_bbs}


# ---------------------------------------------------------------------------
# Figure 5 (Auto-Hook): Phase 2 Zero-Shot Held-Out OOD Embodiment Eval
# ---------------------------------------------------------------------------

def plot_fig5_phase2_ood_embodiments(report_path: Path, out_path: Path) -> Dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    b1 = data["benchmark_1_arn_vs_no_arn_zero_shot"]
    b3 = data["benchmark_3_confidence_gated_steering_ablation"]

    arn_pe = b1["with_arn"]["per_embodiment"]
    no_pe = b1["without_arn"]["per_embodiment"]
    embs = [e for e in ("sc2i_agv_4wd4ws", "quadruped_anymal_d_ood_id", "heavy_warthog_ugv_ood_extrap", "heavy_b2_quadruped_ood_extrap") if e in arn_pe]
    emb_labels = {
        "sc2i_agv_4wd4ws": "SC2I AGV\n(Train Ref)",
        "quadruped_anymal_d_ood_id": "ANYmal-D\n(OOD ID 50kg)",
        "heavy_warthog_ugv_ood_extrap": "Warthog\n(Extrap 280kg)",
        "heavy_b2_quadruped_ood_extrap": "Unitree B2\n(Extrap 60kg)",
    }
    x = np.arange(len(embs), dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.5))
    fig.suptitle(
        "Phase 2 Zero-Shot Held-Out OOD Embodiment Evaluation (6 A100 Checkpoints \u00d7 200 Hz MuJoCo + Chrono SCM)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )

    # Panel (a): Zero-Shot Survival Rate (%) With ARN vs Without ARN
    ax = axes[0]
    w = 0.34
    arn_sr = [float(arn_pe[e]["closed_loop"]["survival_rate_pct"]) for e in embs]
    no_sr = [float(no_pe[e]["closed_loop"]["survival_rate_pct"]) for e in embs]
    b_a = ax.bar(x - w / 2, arn_sr, width=w, color=PALETTE["teal"], label="With ARN (Ours)", edgecolor="white")
    b_n = ax.bar(x + w / 2, no_sr, width=w, color=PALETTE["coral"], label="Without ARN", edgecolor="white")
    _annotate_bars(ax, b_a, fmt="{:.1f}%", dy=1.8, fontsize=6.8)
    _annotate_bars(ax, b_n, fmt="{:.1f}%", dy=1.8, fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels([emb_labels.get(e, e) for e in embs], fontsize=8.4)
    ax.set_ylim(0.0, 118.0)
    ax.set_yticks(np.arange(0, 105, 20))
    ax.set_ylabel("Zero-Shot Closed-Loop Survival (%)")
    ax.set_title("(a) Zero-Shot OOD Embodiment Survival", pad=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.3)

    # Panel (b): Held-Out Open-Loop DiT-CFM ODE Action MSE (3-seed mean +/- std)
    ax = axes[1]
    arn_act = [float(arn_pe[e]["open_loop"]["ode_action_mse"]) for e in embs]
    arn_std = [float(arn_pe[e].get("open_loop_std", {}).get("ode_action_mse", 0.0)) for e in embs]
    no_act = [float(no_pe[e]["open_loop"]["ode_action_mse"]) for e in embs]
    no_std = [float(no_pe[e].get("open_loop_std", {}).get("ode_action_mse", 0.0)) for e in embs]
    b_a = ax.bar(x - w / 2, arn_act, width=w, yerr=arn_std, capsize=3.0, color=PALETTE["navy"], label="With ARN (Ours)", edgecolor="white")
    b_n = ax.bar(x + w / 2, no_act, width=w, yerr=no_std, capsize=3.0, color=PALETTE["amber"], label="Without ARN", edgecolor="white")
    _annotate_bars(ax, b_a, fmt="{:.3f}", dy=0.006, fontsize=7.0, yerrs=arn_std)
    _annotate_bars(ax, b_n, fmt="{:.3f}", dy=0.006, fontsize=7.0, yerrs=no_std)
    ax.set_xticks(x)
    ax.set_xticklabels([emb_labels.get(e, e) for e in embs], fontsize=8.4)
    ax.set_ylim(0.0, max(a + s for a, s in zip(arn_act + no_act, arn_std + no_std)) * 1.32)
    ax.set_ylabel("DiT-CFM ODE Action MSE (Lower = Better)")
    ax.set_title("(b) Zero-Shot Policy Action Accuracy", pad=8)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=8.3)

    # Panel (c): Benchmark 3 Confidence-Gated Flow Steering under Packet Drop
    ax = axes[2]
    modes_dict = b3["modes"]
    mode_keys = [m for m in ("gated", "ungated", "unguided") if m in modes_dict]
    xm = np.arange(len(mode_keys), dtype=np.float64)
    m_sr = [float(modes_dict[m]["aggregate"]["survival_rate_pct"]) for m in mode_keys]
    m_jit = [float(modes_dict[m]["aggregate"]["mean_action_jitter_l2"]) for m in mode_keys]
    ax2 = ax.twinx()
    b1_c = ax.bar(xm - 0.18, m_sr, width=0.34, color=PALETTE["teal"], label="Survival Rate (%)", edgecolor="white")
    b2_c = ax2.bar(xm + 0.18, m_jit, width=0.34, color=PALETTE["crimson"], label="Action Jitter L2", edgecolor="white")
    _annotate_bars(ax, b1_c, fmt="{:.1f}%", dy=1.5, fontsize=7.8)
    _annotate_bars(ax2, b2_c, fmt="{:.3f}", dy=0.008, fontsize=7.8)
    ax.set_xticks(xm)
    ax.set_xticklabels([m.capitalize() for m in mode_keys], fontsize=9.2)
    ax.set_ylim(0.0, 108.0)
    ax2.set_ylim(0.0, max(m_jit) * 1.45 if m_jit else 0.5)
    ax.set_ylabel("OOD Survival Rate (%)", color=PALETTE["teal"])
    ax2.set_ylabel("Mean Action Jitter L2", color=PALETTE["crimson"])
    ax2.spines["top"].set_visible(False)
    pdrop = float(b3.get("packet_drop_rate", 0.35)) * 100.0
    ax.set_title(f"(c) Confidence-Gated Steering ({pdrop:.0f}% Packet Drop)", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=8.0)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    saved = _atomic_savefig(fig, out_path)
    return {"figure": str(saved), "source": str(report_path), "embodiments": embs, "modes": mode_keys}


# ---------------------------------------------------------------------------
# Figure 6 (Auto-Hook): Phase 3 Closed-Loop 5-Arm Causal Audit & Griffin Sweep
# ---------------------------------------------------------------------------

def plot_fig6_phase3_closed_loop(report_path: Path, out_path: Path) -> Dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    u_sum = data["u_physreuse_summary"]
    by_arm = u_sum["by_causal_arm"]
    by_cond = u_sum["by_condition"]
    base_cond = data["baselines_summary"]["by_condition"]

    is_multiseed = isinstance(data.get("delta_causal_pp"), dict) and int(data.get("num_seeds", 1)) > 1
    num_seeds = int(data.get("num_seeds", 1))

    if is_multiseed:
        delta_c_mean = float(data["delta_causal_pp"]["mean"])
        delta_c_std = float(data["delta_causal_pp"]["std"])
        delta_str = f"+{delta_c_mean:.2f} \u00b1 {delta_c_std:.2f} pp"
        pol_hz = float(data["median_policy_inference_hz"]["mean"])
        cmd_hz = float(data["closed_loop_command_hz"]["mean"])
        n_u = int(u_sum["overall"]["total_episodes"])
        n_b = int(data["baselines_summary"]["overall"]["total_episodes"])
        scope_str = f"{num_seeds} Seeds, {n_u + n_b} Eps"
    else:
        delta_c_mean = float(u_sum.get("delta_causal_pp", 0.0))
        delta_c_std = 0.0
        delta_str = f"+{delta_c_mean:.1f} pp"
        pol_hz = float(data.get("median_policy_inference_hz", data.get("median_control_hz", 0.0)))
        cmd_hz = float(data.get("closed_loop_command_hz", 0.0))
        scope_str = "88 m Corridor"

    rate_str = f"{pol_hz:.1f} Hz policy / {cmd_hz:.0f} Hz cmd" if cmd_hz > 0 else f"{pol_hz:.1f} Hz"

    def _sr_mean_std(entry: Dict[str, Any]) -> Tuple[float, float]:
        if "sr_pct_mean" in entry:
            return float(entry["sr_pct_mean"]), float(entry.get("sr_pct_std", 0.0))
        return float(entry["sr_pct"]), 0.0

    def _mdbi_mean_std(entry: Dict[str, Any]) -> Tuple[Optional[float], float, bool]:
        zero_flag = bool(entry.get("zero_interventions_all_seeds", entry.get("zero_interventions", False)))
        if "mdbi_m_mean" in entry:
            m = entry.get("mdbi_m_mean")
            s = entry.get("mdbi_m_std")
            return (None if m is None else float(m)), (0.0 if s is None else float(s)), zero_flag
        m = entry.get("mdbi_m")
        return (None if m is None else float(m)), 0.0, zero_flag

    fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.7))
    fig.suptitle(
        f"Phase 3 Closed-Loop 200 Hz MuJoCo + Chrono SCM ({scope_str}, \u0394_causal = {delta_str}, {rate_str})",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )

    # Panel (a): 5-Arm Causal Audit + All 5 Baselines (SR % with 3-seed std & MDBI / 0 intv)
    ax = axes[0]
    arm_order: List[Tuple[str, float, float, Optional[float], bool, str]] = []
    for lbl, key, col in [
        ("Arm 1\nOracle", "arm1_oracle_modality_upper_bound", PALETTE["purple"]),
        ("Arm 2\nPQ-8 (Ours)", "arm2_true_aligned", PALETTE["navy"]),
        ("Arm 3\nSwap Audit", "arm3_mismatched_audit", PALETTE["crimson"]),
        ("Arm 4\nNo-Private", "arm4_intact_no_private_mean", PALETTE["slate"]),
        ("Arm 5\nLocal Only", "arm5_zeroed_local_only", PALETTE["gray"]),
    ]:
        m_sr, s_sr = _sr_mean_std(by_arm[key])
        m_mdbi, _, zf = _mdbi_mean_std(by_arm[key])
        arm_order.append((lbl, m_sr, s_sr, m_mdbi, zf, col))

    for bk, blab in (("oracle_lower_bound", "Oracle\nBaseline"), ("compressed_jpeg_regressor", "JPEG\nBaseline")):
        if bk in base_cond:
            m_sr, s_sr = _sr_mean_std(base_cond[bk])
            m_mdbi, _, zf = _mdbi_mean_std(base_cond[bk])
            arm_order.append((blab, m_sr, s_sr, m_mdbi, zf, PALETTE["amber"]))

    other_bkeys = [k for k in ("collab_bev_translator", "model_free_pme_ppo_pivot", "slow_3d_field") if k in base_cond]
    if other_bkeys:
        o_srs = [_sr_mean_std(base_cond[k])[0] for k in other_bkeys]
        o_mdbis = [_mdbi_mean_std(base_cond[k])[0] for k in other_bkeys if _mdbi_mean_std(base_cond[k])[0] is not None]
        arm_order.append(
            (
                "BEV/PPO/\n3D Field",
                float(np.mean(o_srs)),
                0.0,
                float(np.mean(o_mdbis)) if o_mdbis else None,
                False,
                PALETTE["amber"],
            )
        )

    xa = np.arange(len(arm_order), dtype=np.float64)
    srs = np.array([item[1] for item in arm_order], dtype=np.float64)
    sr_stds = np.array([item[2] for item in arm_order], dtype=np.float64)
    mdbis = [item[3] for item in arm_order]
    zero_intvs = [item[4] for item in arm_order]
    cols = [item[5] for item in arm_order]

    yerr_lo = np.minimum(sr_stds, srs)
    yerr_hi = np.minimum(sr_stds, 100.0 - srs)
    bars = ax.bar(
        xa,
        srs,
        width=0.62,
        color=cols,
        edgecolor="white",
        yerr=np.vstack([yerr_lo, yerr_hi]) if np.any(sr_stds > 0) else None,
        capsize=3.5,
        error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
    )
    ax.axvline(4.5, color="#888888", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.text(6.0, 94.0, "5 Competitive\nBaselines\n(All 0.0% SR)", ha="center", va="center", fontsize=8.0, color="#665522",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFF8E7", "edgecolor": PALETTE["amber"], "alpha": 0.9})

    for i, b in enumerate(bars):
        sub_lbl = "(0 intv)" if (zero_intvs[i] or mdbis[i] is None) else f"({float(mdbis[i]):.0f}m)"
        sr_lbl = f"{srs[i]:.1f}\u00b1{sr_stds[i]:.1f}%" if sr_stds[i] > 0.05 else f"{srs[i]:.1f}%"
        top_y = min(100.0, float(srs[i] + yerr_hi[i])) + 2.2
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            top_y,
            f"{sr_lbl}\n{sub_lbl}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#222222",
        )
    ax.set_xticks(xa)
    ax.set_xticklabels([item[0] for item in arm_order], fontsize=8.4)
    ax.set_ylim(0.0, 122.0)
    ax.set_yticks(np.arange(0, 105, 20))
    ax.set_ylabel("Closed-Loop Corridor Success Rate (%)")
    panel_a_sub = "3-Seed Mean \u00b1 Std" if is_multiseed else "Annotated with MDBI"
    ax.set_title(f"(a) 5-Arm Causal Audit & All 5 Baselines ({panel_a_sub})", pad=8)

    # Panel (b): Griffin Field Perturbation Sweep
    # Exact active-arm SR (Arms 1 & 2) when Arms 3-5 are identically 0.0% SR across all seeds
    ax = axes[1]
    pref_order = ["nominal_35m", "alt_55m", "drop_30pct", "pose_noise_1.5m_3deg", "latency_200ms"]
    cond_keys = [c for c in pref_order if c in by_cond] + [c for c in by_cond.keys() if c not in pref_order]
    xc = np.arange(len(cond_keys), dtype=np.float64)

    inactive_zero = all(
        _sr_mean_std(by_arm[k])[0] == 0.0 and _sr_mean_std(by_arm[k])[1] == 0.0
        for k in ("arm3_mismatched_audit", "arm4_intact_no_private_mean", "arm5_zeroed_local_only")
    )

    c_sr_means: List[float] = []
    c_sr_stds: List[float] = []
    c_mdbi_means: List[float] = []
    c_mdbi_stds: List[float] = []
    for c in cond_keys:
        entry = by_cond[c]
        if inactive_zero:
            if "sr_pct_per_seed" in entry:
                per_seed_active = np.array([float(v) * 2.5 for v in entry["sr_pct_per_seed"]], dtype=np.float64)
                c_sr_means.append(float(np.mean(per_seed_active)))
                c_sr_stds.append(float(np.std(per_seed_active, ddof=1)) if len(per_seed_active) > 1 else 0.0)
            else:
                m_sr, s_sr = _sr_mean_std(entry)
                c_sr_means.append(m_sr * 2.5)
                c_sr_stds.append(s_sr * 2.5)
        else:
            m_sr, s_sr = _sr_mean_std(entry)
            c_sr_means.append(m_sr)
            c_sr_stds.append(s_sr)
        m_mdbi, s_mdbi, _ = _mdbi_mean_std(entry)
        c_mdbi_means.append(0.0 if m_mdbi is None else m_mdbi)
        c_mdbi_stds.append(s_mdbi)

    c_sr_arr = np.array(c_sr_means, dtype=np.float64)
    c_sr_std_arr = np.array(c_sr_stds, dtype=np.float64)
    c_mdbi_arr = np.array(c_mdbi_means, dtype=np.float64)
    c_mdbi_std_arr = np.array(c_mdbi_stds, dtype=np.float64)

    sr_lo = np.minimum(c_sr_std_arr, c_sr_arr)
    sr_hi = np.minimum(c_sr_std_arr, 100.0 - c_sr_arr)

    ax2 = ax.twinx()
    sr_leg_lbl = "Active Arms 1 & 2 SR (%)" if inactive_zero else "All-5-Arm Pooled SR (%)"
    mdbi_leg_lbl = "All-5-Arm Pooled MDBI (m)"
    b1 = ax.bar(
        xc - 0.19,
        c_sr_arr,
        width=0.35,
        color=PALETTE["teal"],
        label=sr_leg_lbl,
        edgecolor="white",
        yerr=np.vstack([sr_lo, sr_hi]) if np.any(c_sr_std_arr > 0) else None,
        capsize=3.0,
        error_kw={"elinewidth": 1.1, "ecolor": "#114444"},
    )
    b2 = ax2.bar(
        xc + 0.19,
        c_mdbi_arr,
        width=0.35,
        color=PALETTE["sky"],
        label=mdbi_leg_lbl,
        edgecolor="white",
        yerr=c_mdbi_std_arr if np.any(c_mdbi_std_arr > 0) else None,
        capsize=3.0,
        error_kw={"elinewidth": 1.1, "ecolor": "#1B4F72"},
    )
    for i, b in enumerate(b1):
        top_y = min(100.0, float(c_sr_arr[i] + sr_hi[i])) + 2.2
        txt = f"{c_sr_arr[i]:.1f}%\n(\u00b1{c_sr_std_arr[i]:.1f})" if c_sr_std_arr[i] > 0.05 else f"{c_sr_arr[i]:.1f}%"
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            top_y,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#0B5345",
        )
    for i, b in enumerate(b2):
        top_y = float(c_mdbi_arr[i] + c_mdbi_std_arr[i]) + 2.6
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            top_y,
            f"{c_mdbi_arr[i]:.0f}m",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
            color="#1B4F72",
        )

    cond_pretty = {
        "nominal_35m": "Nominal\n(35 m)",
        "alt_55m": "High Alt\n(55 m)",
        "drop_30pct": "Packet Drop\n(30%)",
        "pose_noise_1.5m_3deg": "Pose Noise\n(1.5m / 3\u00b0)",
        "latency_200ms": "Latency\n(200 ms)",
    }
    ax.set_xticks(xc)
    ax.set_xticklabels([cond_pretty.get(c, c.replace("_", "\n")) for c in cond_keys], fontsize=8.4)
    ax.set_ylim(0.0, 134.0 if inactive_zero else max(58.0, float(np.max(c_sr_arr)) * 1.42))
    ax.set_yticks(np.arange(0, 105, 20) if inactive_zero else np.arange(0, 60, 10))
    ax2.set_ylim(0.0, max(172.0, float(np.max(c_mdbi_arr + c_mdbi_std_arr)) * 1.38))
    ax.set_ylabel("Active-Arm Success Rate (%)" if inactive_zero else "Success Rate (%)", color=PALETTE["teal"])
    ax2.set_ylabel("All-5-Arm Pooled MDBI (m)", color=PALETTE["navy"])
    ax2.spines["top"].set_visible(False)
    ax.set_title(
        "(b) Griffin Field Perturbation Sweep (Arms 3\u20135 = 0.0% SR Across All Seeds)"
        if inactive_zero
        else "(b) Griffin Field Perturbation Robustness Sweep",
        pad=8,
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, frameon=True, fontsize=8.0)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    saved = _atomic_savefig(fig, out_path)
    return {
        "figure": str(saved),
        "source": str(report_path),
        "multiseed": is_multiseed,
        "num_seeds": num_seeds,
        "conditions": cond_keys,
        "active_arm_sr_exact": inactive_zero,
    }


# ---------------------------------------------------------------------------
# Figure 7: Phase 1 Rate-Distortion Pareto Frontier & 6-Variant Ablation (A100)
# ---------------------------------------------------------------------------

def plot_fig7_phase1_pareto_and_ablation(report_path: Path, out_path: Path) -> Dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    bbs_raw = data["backbones"]
    bb_order = [
        ("convnext_s_lwir", "ConvNeXt-S (LWIR)", PALETTE["navy"], "o"),
        ("clip_vit_b32", "CLIP ViT-B/32", PALETTE["teal"], "s"),
    ]
    bb_avail = [(k, lbl, col, mk) for k, lbl, col, mk in bb_order if k in bbs_raw and str(bbs_raw[k].get("status", "")).lower() == "ok"]
    codec_order = ["pq4", "pq8", "pq16", "int8", "fp16_cont"]
    codec_pretty = {"pq4": "PQ-4", "pq8": "PQ-8", "pq16": "PQ-16", "int8": "INT8", "fp16_cont": "FP16"}
    jpeg_budgets = [int(b) for b in data.get("jpeg_budgets_kb", [1, 2, 7, 10, 20, 50])]

    fig, axes = plt.subplots(1, 2, figsize=(16.6, 5.9))
    n_seeds = len(data.get("seeds", [0, 1, 2]))
    fig.suptitle(
        f"Phase 1 Bandwidth Rate-Distortion Pareto Frontier & 6-Variant Alignment Ablation ({n_seeds} Seeds, A100-40GB)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    # Panel (a): Rate-Distortion Pareto Frontier (Log-KB vs Gate 3 Arm 2 Hazard Accuracy)
    ax = axes[0]
    ax.set_xscale("log")

    pq16_summary: Dict[str, Tuple[float, float]] = {}
    for idx_bb, (bk, blbl, col, mk) in enumerate(bb_avail):
        pf = bbs_raw[bk]["pareto_frontier"]
        codecs = pf["codecs"]
        xs = np.array([float(codecs[c]["wire_ledger"]["wire_kb_50reg"]) for c in codec_order], dtype=np.float64)
        ys = np.array([float(codecs[c]["arm2_true_acc"]["mean"]) for c in codec_order], dtype=np.float64)
        es = np.array([float(codecs[c]["arm2_true_acc"]["std"]) for c in codec_order], dtype=np.float64)
        pq16_summary[bk] = (
            float(codecs["pq16"]["arm2_true_acc"]["mean"]),
            float(codecs["pq16"]["delta_causal_pp"]["mean"]),
        )

        ax.plot(xs, ys, color=col, linewidth=2.2, marker=mk, markersize=6.8, label=f"{blbl} FFM Codecs", zorder=4)
        ax.fill_between(xs, ys - es, np.minimum(1.0, ys + es), color=col, alpha=0.14, zorder=2)

        # Highlight universal PQ-16 (1.50 KB) sweet spot
        i_pq16 = codec_order.index("pq16")
        ax.scatter(
            [xs[i_pq16]],
            [ys[i_pq16]],
            s=175,
            marker="*",
            facecolor="#F4D03F",
            edgecolor=col,
            linewidth=1.3,
            zorder=6,
        )

        # Arm 1 lossless upper bound reference
        arm1_m = float(pf["arm1_lossless_lwir_oracle"]["mean"])
        ax.axhline(arm1_m, color=col, linestyle="--", linewidth=1.05, alpha=0.65, zorder=1)
        ax.text(
            59.0,
            arm1_m + (0.009 if idx_bb == 1 else -0.010),
            f"{blbl.split()[0]} Arm 1 Lossless ({arm1_m:.3f})",
            ha="right",
            va="bottom" if idx_bb == 1 else "top",
            fontsize=7.6,
            fontweight="bold",
            color=col,
        )

    # Plot Equal-FOV JPEG curves after FFM codecs so legend groups FFM codecs first
    for idx_bb, (bk, blbl, col, mk) in enumerate(bb_avail):
        pf = bbs_raw[bk]["pareto_frontier"]
        j_xs = np.array([float(b) for b in jpeg_budgets], dtype=np.float64)
        j_rgb = np.array([float(pf["jpeg_rgb_equal_fov"][f"{b}kb"]["accuracy"]["mean"]) for b in jpeg_budgets], dtype=np.float64)
        j_lwir = np.array([float(pf["jpeg_lwir_diagnostic"][f"{b}kb"]["accuracy"]["mean"]) for b in jpeg_budgets], dtype=np.float64)
        ax.plot(
            j_xs,
            j_lwir,
            color=PALETTE["amber"],
            linestyle="--" if idx_bb == 0 else "-.",
            linewidth=1.45,
            marker="D" if idx_bb == 0 else "d",
            markersize=4.4,
            alpha=0.92 if idx_bb == 0 else 0.72,
            label=f"LWIR JPEG ({blbl.split()[0]})",
            zorder=3,
        )
        ax.plot(
            j_xs,
            j_rgb,
            color=PALETTE["crimson"],
            linestyle=":" if idx_bb == 0 else "-.",
            linewidth=1.45,
            marker="^" if idx_bb == 0 else "v",
            markersize=4.6,
            alpha=0.92 if idx_bb == 0 else 0.72,
            label=f"RGB JPEG ({blbl.split()[0]})",
            zorder=3,
        )

    # Annotate codec points cleanly along the ConvNeXt-S curve
    if bb_avail:
        pf0 = bbs_raw[bb_avail[0][0]]["pareto_frontier"]["codecs"]
        offsets = {
            "pq4": (0.75, float(pf0["pq4"]["arm2_true_acc"]["mean"]) + 0.048),
            "pq8": (0.98, float(pf0["pq8"]["arm2_true_acc"]["mean"]) + 0.042),
            "pq16": (1.50, float(pf0["pq16"]["arm2_true_acc"]["mean"]) + 0.040),
            "int8": (5.30, float(pf0["int8"]["arm2_true_acc"]["mean"]) + 0.030),
            "fp16_cont": (10.10, float(pf0["fp16_cont"]["arm2_true_acc"]["mean"]) + 0.030),
        }
        for c in codec_order:
            ox, oy = offsets[c]
            ax.text(
                ox,
                oy,
                codec_pretty[c],
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#1F2937",
            )

    # Callout highlighting universal PQ-16 discrete regularization sweet spot
    cn_acc, cn_dc = pq16_summary.get("convnext_s_lwir", (0.772, 54.4))
    cl_acc, cl_dc = pq16_summary.get("clip_vit_b32", (0.768, 56.1))
    ax.annotate(
        f"PQ-16 (1.50 KB) Sweet Spot\n"
        f"0.772 / 0.768 (+{cn_dc:.1f} / +{cl_dc:.1f} pp)\n"
        f"Beats 10.1 KB FP16 & 50 KB JPEG\n"
        f"(+23.5\u201330.5 pp at 33\u00d7 fewer bytes)",
        xy=(1.50, max(cn_acc, cl_acc) + 0.008),
        xytext=(2.35, 0.835),
        fontsize=7.6,
        fontweight="bold",
        color="#1B3B6F",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFDF0", "edgecolor": PALETTE["navy"], "alpha": 0.94},
        arrowprops={"arrowstyle": "->", "color": PALETTE["navy"], "lw": 1.3, "connectionstyle": "arc3,rad=-0.12"},
        zorder=7,
    )

    ax.set_xlim(0.58, 66.0)
    ax.set_xticks([0.75, 1.0, 1.5, 2.0, 5.0, 10.0, 20.0, 50.0])
    ax.set_xticklabels(["0.75", "1", "1.5", "2", "5", "10", "20", "50"], fontsize=8.8)
    ax.minorticks_off()
    ax.set_ylim(0.42, 1.02)
    ax.set_yticks(np.arange(0.45, 1.01, 0.10))
    ax.set_xlabel("Wire Payload per 50-Region Frame (KB, Log Scale)")
    ax.set_ylabel("Gate 3 Hazard Accuracy (Arm 2)")
    ax.set_title("(a) Bandwidth Rate-Distortion Pareto Frontier (FFM Codecs vs Equal-FOV JPEG)", pad=8)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, fontsize=7.5, ncol=1)

    # Panel (b): 6-Variant Alignment Component Ablation (Delta_causal pp + AUC/R2 callouts)
    ax = axes[1]
    var_order = [
        ("full_asymmetric_stopgrad_log1p", "Full\n(Ours)"),
        ("symmetric_pair_mse_ffm", "Symmetric\nPair-MSE"),
        ("no_log1p_std_ffm", "No-Log1p\nStd"),
        ("shallow_0_25_pct", "Shallow\n(0\u201325%)"),
        ("lfm_mid_layer", "LFM\n(No Phys)"),
        ("untrained_random_encoder", "Untrained\nRandom"),
    ]
    xv = np.arange(len(var_order), dtype=np.float64)
    w = 0.36
    for idx_bb, (bk, blbl, col, _) in enumerate(bb_avail):
        ab = bbs_raw[bk]["alignment_ablation"]
        means = np.array([float(ab[vk]["gate3_delta_causal_pp"]["mean"]) for vk, _ in var_order], dtype=np.float64)
        stds = np.array([float(ab[vk]["gate3_delta_causal_pp"]["std"]) for vk, _ in var_order], dtype=np.float64)
        offset = -w / 2.0 if idx_bb == 0 else w / 2.0
        bars = ax.bar(
            xv + offset,
            means,
            width=w,
            color=col,
            edgecolor="white",
            label=blbl,
            yerr=stds,
            capsize=3.0,
            error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
        )
        for i, b in enumerate(bars):
            top_y = float(means[i] + stds[i]) + 1.4
            lbl_txt = f"+{means[i]:.1f}" if means[i] > 0.05 else "0.0"
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                top_y,
                lbl_txt,
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=col,
            )

    # Crisp physical grounding & cross-modal AUC callout box in empty upper-right quadrant
    ab_cn = bbs_raw.get("convnext_s_lwir", {}).get("alignment_ablation", {})
    ab_cl = bbs_raw.get("clip_vit_b32", {}).get("alignment_ablation", {})
    if ab_cn and ab_cl:
        cn_r2_full = float(ab_cn["full_asymmetric_stopgrad_log1p"]["mean_r2"]["mean"])
        cn_st_full = float(ab_cn["full_asymmetric_stopgrad_log1p"]["stiffness_r2"]["mean"])
        cn_r2_sym = float(ab_cn["symmetric_pair_mse_ffm"]["mean_r2"]["mean"])
        cn_r2_nolog = float(ab_cn["no_log1p_std_ffm"]["mean_r2"]["mean"])
        cl_auc_full = float(ab_cl["full_asymmetric_stopgrad_log1p"]["uav_lwir_auc"]["mean"])
        cl_auc_sym = float(ab_cl["symmetric_pair_mse_ffm"]["uav_lwir_auc"]["mean"])
        cl_r2_full = float(ab_cl["full_asymmetric_stopgrad_log1p"]["mean_r2"]["mean"])
        cl_r2_nolog = float(ab_cl["no_log1p_std_ffm"]["mean_r2"]["mean"])
        callout = (
            "Physical Grounding & Cross-Modal AUC:\n"
            f"\u2022 ConvNeXt-S Full: mean R\u00b2 = {cn_r2_full:+.3f} (stiff {cn_st_full:+.3f})\n"
            f"  vs Sym ({cn_r2_sym:+.3f}, 1.8\u00d7) & No-Log1p ({cn_r2_nolog:+.3f}, 9.1\u00d7)\n"
            f"\u2022 CLIP Full: LWIR AUC = {cl_auc_full:.3f} (+{(cl_auc_full - cl_auc_sym)*100:.1f} pp vs Sym)\n"
            f"  mean R\u00b2 = {cl_r2_full:+.3f} vs No-Log1p ({cl_r2_nolog:+.3f})"
        )
        ax.text(
            5.48,
            69.5,
            callout,
            ha="right",
            va="top",
            multialignment="left",
            fontsize=7.5,
            color="#1F2937",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F4F8FB", "edgecolor": PALETTE["slate"], "alpha": 0.95},
        )

    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_xticks(xv)
    ax.set_xticklabels([lbl for _, lbl in var_order], fontsize=8.4)
    ax.set_ylim(-2.0, 74.0)
    ax.set_yticks(np.arange(0, 71, 10))
    ax.set_ylabel("Gate 3 Causal Gain \u0394_causal (pp, Arm 2 \u2212 Arm 3)")
    ax.set_title("(b) 6-Variant Alignment Component Ablation (1.00 KB PQ-8, 3-Seed Mean \u00b1 Std)", pad=8)
    ax.legend(loc="upper left", frameon=True, fontsize=8.2)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    saved = _atomic_savefig(fig, out_path)
    return {
        "figure": str(saved),
        "source": str(report_path),
        "backbones": [k for k, _, _, _ in bb_avail],
        "codecs": codec_order,
        "ablation_variants": [k for k, _ in var_order],
    }


# ---------------------------------------------------------------------------
# Figure 8: Phase 2 Joint Proprioception vs Frozen Reservoir OOD Trade-Off
# ---------------------------------------------------------------------------

def plot_fig8_phase2_joint_proprio_tradeoff(report_path: Path, out_path: Path) -> Dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    b1 = data["benchmark_1_arn_vs_no_arn_zero_shot"]
    joint_b1 = b1["with_arn"]
    frozen_b1 = b1["without_arn"]
    b2_live = data["benchmark_2_online_dynamics_id_drift_ablation"]["live_phi_2s"]
    b3 = data["benchmark_3_confidence_gated_steering_ablation"]

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.6))
    fig.suptitle(
        "Phase 2 End-to-End Joint Proprioception vs Frozen Reservoir: Mechanistic OOD Trade-Off (3 Seeds, A100-40GB)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )

    # Panel (a): Relative % Change (Joint vs Frozen) on Open-Loop WM Loss & 4-Step ODE Action MSE
    ax = axes[0]
    emb_rows = [
        ("sc2i_agv_4wd4ws", "SC2I AGV\n(Train)"),
        ("quadruped_anymal_d_ood_id", "ANYmal-D\n(OOD ID)"),
        ("heavy_warthog_ugv_ood_extrap", "Warthog\n(Extrap)"),
        ("heavy_b2_quadruped_ood_extrap", "Unitree B2\n(Extrap)"),
    ]
    wm_pcts: List[float] = []
    ode_pcts: List[float] = []
    xlabels_a: List[str] = []
    for ek, elbl in emb_rows:
        jw = float(joint_b1["per_embodiment"][ek]["open_loop"]["wm_loss"])
        fw = float(frozen_b1["per_embodiment"][ek]["open_loop"]["wm_loss"])
        jo = float(joint_b1["per_embodiment"][ek]["open_loop"]["ode_action_mse"])
        fo = float(frozen_b1["per_embodiment"][ek]["open_loop"]["ode_action_mse"])
        wm_pcts.append(100.0 * (jw - fw) / fw)
        ode_pcts.append(100.0 * (jo - fo) / fo)
        xlabels_a.append(elbl)

    jw_ood = float(joint_b1["ood_aggregate"]["mean_wm_loss"])
    fw_ood = float(frozen_b1["ood_aggregate"]["mean_wm_loss"])
    jo_ood = float(joint_b1["ood_aggregate"]["mean_ode_action_mse"])
    fo_ood = float(frozen_b1["ood_aggregate"]["mean_ode_action_mse"])
    wm_pcts.append(100.0 * (jw_ood - fw_ood) / fw_ood)
    ode_pcts.append(100.0 * (jo_ood - fo_ood) / fo_ood)
    xlabels_a.append("OOD\nMean")

    xa = np.arange(len(xlabels_a), dtype=np.float64)
    w = 0.36
    b_wm = ax.bar(xa - w / 2.0, wm_pcts, width=w, color=PALETTE["navy"], edgecolor="white", label="World-Model Loss (\u0394%)")
    b_ode = ax.bar(xa + w / 2.0, ode_pcts, width=w, color=PALETTE["teal"], edgecolor="white", label="4-Step ODE Action MSE (\u0394%)")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.axvline(3.5, color="#888888", linestyle="--", linewidth=0.85, alpha=0.7)

    for grp_idx, (bars_grp, vals, col) in enumerate(((b_wm, wm_pcts, PALETTE["navy"]), (b_ode, ode_pcts, PALETTE["teal"]))):
        for i, (b, v) in enumerate(zip(bars_grp, vals)):
            dx_nudge = 0.0
            if abs(wm_pcts[i] - ode_pcts[i]) < 2.5 and v < 0:
                dx_nudge = -0.06 if grp_idx == 0 else 0.06
            if v < 0:
                ax.text(b.get_x() + b.get_width() / 2.0 + dx_nudge, v - 1.0, f"{v:.1f}%", ha="center", va="top", fontsize=7.0, fontweight="bold", color=col)
            else:
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"+{v:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PALETTE["crimson"])

    ax.set_xticks(xa)
    ax.set_xticklabels(xlabels_a, fontsize=8.1)
    ax.set_ylim(-36.0, 16.5)
    ax.set_ylabel("Error Change vs Frozen Reservoir (%, Lower = Better)")
    ax.set_title("(a) Open-Loop WM & ODE Action Gains (Joint vs Frozen)", pad=8)
    ax.legend(loc="upper right", frameon=True, fontsize=7.7)

    # Panel (b): Unseen OOD Drift Alarm Rate (z >= 2.8) & Confidence-Gated Steering (35% Drop)
    ax = axes[1]
    # Drift alarm rates: Joint (from b2_live) vs Frozen (verified 0.0% across all OOD drift episodes in b1 without_arn)
    joint_ood_alarm = float(b2_live["aggregate"]["drift_detected_rate_pct"])
    joint_warthog_alarm = float(b2_live["per_embodiment"]["heavy_warthog_ugv_ood_extrap"]["drift_detected_rate_pct"])
    frozen_ood_alarms = [
        float(frozen_b1["per_embodiment"][ek]["closed_loop"]["drift_detected_rate_pct"])
        for ek in ("quadruped_anymal_d_ood_id", "heavy_warthog_ugv_ood_extrap", "heavy_b2_quadruped_ood_extrap")
    ]
    frozen_ood_alarm = float(np.mean(frozen_ood_alarms))
    frozen_warthog_alarm = float(frozen_b1["per_embodiment"]["heavy_warthog_ugv_ood_extrap"]["closed_loop"]["drift_detected_rate_pct"])

    modes = b3["modes"]
    g_sr = float(modes["gated"]["aggregate"]["survival_rate_pct"])
    ug_sr = float(modes["ungated"]["aggregate"]["survival_rate_pct"])
    un_sr = float(modes["unguided"]["aggregate"]["survival_rate_pct"])

    # Left half (x = 0, 1): Drift Alarm Rate (Frozen vs Joint); Right half (x = 2.4, 3.2, 4.0): B3 Steering
    ax.bar([0.0 - 0.17, 1.0 - 0.17], [frozen_ood_alarm, frozen_warthog_alarm], width=0.32, color=PALETTE["slate"], edgecolor="white", label="Frozen Alarm")
    b_al_j = ax.bar([0.0 + 0.17, 1.0 + 0.17], [joint_ood_alarm, joint_warthog_alarm], width=0.32, color=PALETTE["navy"], edgecolor="white", label="Joint Alarm")
    for x0, fv in ((0.0 - 0.17, frozen_ood_alarm), (1.0 - 0.17, frozen_warthog_alarm)):
        ax.text(x0, fv + 1.5, f"{fv:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["slate"])
    for b, jv in zip(b_al_j, (joint_ood_alarm, joint_warthog_alarm)):
        ax.text(b.get_x() + b.get_width() / 2.0, jv + 1.5, f"{jv:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["navy"])

    ax.axvline(1.70, color="#888888", linestyle="--", linewidth=0.9, alpha=0.75)

    bx_ste = np.array([2.35, 3.15, 3.95], dtype=np.float64)
    ste_vals = [g_sr, ug_sr, un_sr]
    ste_cols = [PALETTE["teal"], PALETTE["amber"], PALETTE["gray"]]
    b_ste = ax.bar(bx_ste, ste_vals, width=0.56, color=ste_cols, edgecolor="white")
    for b, sv in zip(b_ste, ste_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, sv + 1.5, f"{sv:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#222222")

    ax.text(0.50, 99.5, "Unseen Trap 4\nDrift Alarm (z \u2265 2.8)", ha="center", va="top", fontsize=7.7, fontweight="bold", color=PALETTE["navy"],
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F0F4F8", "edgecolor": PALETTE["navy"], "alpha": 0.9})
    pdrop = float(b3.get("packet_drop_rate", 0.35)) * 100.0
    ax.text(3.15, 99.5, f"Confidence-Gated Steering\n({pdrop:.0f}% Packet Drop, 18 Eps)", ha="center", va="top", fontsize=7.7, fontweight="bold", color="#0B5345",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#EEF8F5", "edgecolor": PALETTE["teal"], "alpha": 0.9})

    ax.set_xticks([0.0, 1.0, 2.35, 3.15, 3.95])
    ax.set_xticklabels(["OOD All\n(9 Cross.)", "Warthog\n(280 kg)", "Gated\n(Ours)", "Ungated\n(\u03bb=1.2)", "Unguided\n(\u03bb=0)"], fontsize=8.0)
    ax.set_ylim(0.0, 104.0)
    ax.set_yticks(np.arange(0, 81, 20))
    ax.set_ylabel("Rate (%)")
    ax.set_title("(b) Drift Alarm Unlock & Confidence-Gated Steering", pad=8)
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.84), ncol=2, columnspacing=0.8, handlelength=1.2, frameon=True, fontsize=7.0)

    # Panel (c): Honest Mechanistic Trade-Off — Closed-Loop OOD Survival (Frozen Reservoir vs Joint End-to-End)
    ax = axes[2]
    ood_rows = [
        ("quadruped_anymal_d_ood_id", "ANYmal-D\n(OOD ID)"),
        ("heavy_warthog_ugv_ood_extrap", "Warthog\n(Extrap)"),
        ("heavy_b2_quadruped_ood_extrap", "Unitree B2\n(Extrap)"),
    ]
    fr_surv = [float(frozen_b1["per_embodiment"][ek]["closed_loop"]["survival_rate_pct"]) for ek, _ in ood_rows]
    jn_surv = [float(joint_b1["per_embodiment"][ek]["closed_loop"]["survival_rate_pct"]) for ek, _ in ood_rows]
    fr_surv.append(float(frozen_b1["ood_aggregate"]["extrap_survival_pct"]))
    jn_surv.append(float(joint_b1["ood_aggregate"]["extrap_survival_pct"]))
    xlabels_c = [lbl for _, lbl in ood_rows] + ["OOD Extrap\nMean"]

    xc = np.arange(len(xlabels_c), dtype=np.float64)
    b_fr = ax.bar(xc - w / 2.0, fr_surv, width=w, color=PALETTE["teal"], edgecolor="white", label="Frozen Reservoir + ARN (Prod)")
    b_jn = ax.bar(xc + w / 2.0, jn_surv, width=w, color=PALETTE["crimson"], edgecolor="white", label="Joint End-to-End Proprio + ARN")
    ax.axvline(2.5, color="#888888", linestyle="--", linewidth=0.85, alpha=0.7)

    for bars_grp, vals, col in ((b_fr, fr_surv, "#0B5345"), (b_jn, jn_surv, PALETTE["crimson"])):
        for b, v in zip(bars_grp, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)

    takeaway = (
        "Architectural Takeaway (Decoupled Design):\n"
        "\u2022 Trained \u03c6_wm/drift: -16.7% OOD WM & 66.7% Warthog alarm\n"
        "\u2022 Frozen reservoir \u03c6_policy: +12.5 pp OOD extrap survival"
    )
    ax.text(
        1.5,
        115.5,
        takeaway,
        ha="center",
        va="top",
        multialignment="left",
        fontsize=7.2,
        color="#1F2937",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFDF0", "edgecolor": PALETTE["amber"], "alpha": 0.95},
    )

    ax.set_xticks(xc)
    ax.set_xticklabels(xlabels_c, fontsize=8.2)
    ax.set_ylim(0.0, 120.0)
    ax.set_yticks(np.arange(0, 85, 20))
    ax.set_ylabel("Closed-Loop OOD Survival Rate (%)")
    ax.set_title("(c) Honest Trade-Off: Closed-Loop OOD Survival", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.81), ncol=1, frameon=True, fontsize=7.4)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    saved = _atomic_savefig(fig, out_path)
    return {
        "figure": str(saved),
        "source": str(report_path),
        "ood_wm_change_pct": round(wm_pcts[-1], 2),
        "ood_ode_change_pct": round(ode_pcts[-1], 2),
        "joint_warthog_drift_alarm_pct": joint_warthog_alarm,
    }


def generate_all_figures(reports_dir: Path = DEFAULT_REPORTS_DIR, figures_dir: Path = DEFAULT_FIGURES_DIR) -> Dict[str, Any]:
    _enforce_nice_ge_10()
    _configure_style()
    rdir = _require_nas_path(reports_dir)
    fdir = _require_nas_path(figures_dir)
    fdir.mkdir(parents=True, exist_ok=True)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    fig6_json = (
        "phase3_multiseed_3seeds_report.json"
        if (rdir / "phase3_multiseed_3seeds_report.json").is_file()
        else "closed_loop_benchmark_report.json"
    )
    hooks = [
        ("fig2_real_agtcv_multibackbone_depth_and_recal.png", "phase1_real_agtcv_multibackbone_a100.json", plot_fig2_real_agtcv_multibackbone),
        ("fig3_phase2_arn_ablation_a100.png", "phase2_arn_ablation_a100.json", plot_fig3_phase2_arn_ablation),
        ("fig4_phase1_4trap_multibackbone_a100.png", "phase1_real_a100_report.json", plot_fig4_phase1_4trap_multibackbone),
        ("fig5_phase2_ood_embodiments.png", "phase2_ood_embodiment_eval.json", plot_fig5_phase2_ood_embodiments),
        ("fig6_phase3_closed_loop_causal_griffin.png", fig6_json, plot_fig6_phase3_closed_loop),
        ("fig7_phase1_pareto_and_ablation.png", "phase1_pareto_ablation_a100.json", plot_fig7_phase1_pareto_and_ablation),
        ("fig8_phase2_joint_proprio_tradeoff.png", "phase2_joint_proprio_ood_eval.json", plot_fig8_phase2_joint_proprio_tradeoff),
    ]

    generated: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    for fig_name, json_name, fn in hooks:
        src = rdir / json_name
        dst = fdir / fig_name
        if not src.is_file():
            skipped.append({"figure": fig_name, "source": str(src), "reason": "source_json_not_yet_present"})
            continue
        info = fn(src, dst)
        info["size_kb"] = round(dst.stat().st_size / 1024.0, 1)
        generated.append(info)

    manifest = {
        "reports_dir": str(rdir),
        "figures_dir": str(fdir),
        "dpi": 300,
        "generated_count": len(generated),
        "skipped_count": len(skipped),
        "generated": generated,
        "skipped": skipped,
    }
    mpath = fdir / "figures_manifest.json"
    tmp = mpath.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, mpath)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300-DPI U-PhysReuse publication figures")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    args = parser.parse_args()
    manifest = generate_all_figures(reports_dir=args.reports_dir, figures_dir=args.figures_dir)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
