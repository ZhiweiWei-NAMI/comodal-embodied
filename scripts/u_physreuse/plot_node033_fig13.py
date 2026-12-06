#!/usr/bin/env python3
"""Generate Publication Figure 13 (`node_033`): WebP / AVIF / JPEG vs U-PhysReuse.

Compatible with `/usr/bin/python3` (Python < 3.12, `matplotlib 3.1.2`, `PIL`).
Produces `/home/zhiweiw/nas/projects/embodied_sim/assets/u_physreuse/figures/fig13_node033_webp_avif_baselines.png`
strictly < 1.7 MiB with zero writes outside `/mnt/nas/zhiweiw/`.
"""

from __future__ import annotations

import os

_NAS_ROOT = "/mnt/nas/zhiweiw"
_SCRATCH_ROOT = "%s/scratch" % _NAS_ROOT
os.environ["TMPDIR"] = "%s/tmp" % _SCRATCH_ROOT
os.environ["TEMP"] = "%s/tmp" % _SCRATCH_ROOT
os.environ["TMP"] = "%s/tmp" % _SCRATCH_ROOT
os.environ["HF_HOME"] = "%s/hf_cache" % _SCRATCH_ROOT
os.environ["MPLCONFIGDIR"] = "%s/mpl_cache" % _SCRATCH_ROOT
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MUJOCO_GL"] = "osmesa"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

if os.path.isdir(_NAS_ROOT):
    for _d in (
        "%s/tmp" % _SCRATCH_ROOT,
        "%s/hf_cache" % _SCRATCH_ROOT,
        "%s/mpl_cache" % _SCRATCH_ROOT,
    ):
        os.makedirs(_d, exist_ok=True)
else:
    os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache_node033"
    os.makedirs("/tmp/mpl_cache_node033", exist_ok=True)

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from PIL import Image

NAS_ROOT = Path(_NAS_ROOT).resolve()
PROJECT_ROOT = (
    Path("/mnt/nas/zhiweiw/projects/embodied_sim").resolve()
    if Path("/mnt/nas/zhiweiw/projects/embodied_sim").exists()
    else Path(__file__).resolve().parents[2]
)

DEFAULT_NODE033_JSON = PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "node033_webp_avif_baselines.json"
DEFAULT_NODE016_JSON = PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "phase1_pareto_ablation_a100.json"
DEFAULT_NODE024_JSON = PROJECT_ROOT / "assets" / "u_physreuse" / "reports" / "node024_gilbert_elliott_burst_report.json"
DEFAULT_OUT_PNG = PROJECT_ROOT / "assets" / "u_physreuse" / "figures" / "fig13_node033_webp_avif_baselines.png"

MAX_PNG_BYTES = int(1.7 * 1024 * 1024)

# Okabe-Ito colorblind-safe palette
PALETTE = {
    "uphys_pq": "#0072B2",      # deep blue
    "pq8": "#009E73",           # bluish green
    "pq16": "#0072B2",          # deep blue
    "jpeg": "#D55E00",          # vermilion
    "webp": "#E69F00",          # amber/orange
    "avif": "#CC79A7",          # reddish purple
    "oracle": "#333333",        # dark gray
    "chance": "#7F7F7F",        # mid gray
    "mtu": "#2B2B2B",           # charcoal
}


def _enforce_nice_ge_10() -> int:
    cur = int(os.nice(0))
    if cur < 10:
        cur = int(os.nice(10 - cur))
    final = int(os.nice(0))
    if final < 10:
        raise RuntimeError("Failed to enforce os.nice >= 10 (got %d)" % final)
    return final


def _require_nas_path(path: Path) -> Path:
    resolved = path.resolve()
    allowed = [NAS_ROOT] if NAS_ROOT.exists() else [PROJECT_ROOT, Path("/tmp").resolve()]
    for root in allowed:
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue
    raise ValueError("Refusing path outside allowed roots %s: %s" % (allowed, resolved))


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _atomic_save_png(fig: Any, out_png: Path, dpi: int = 300) -> int:
    safe = _require_nas_path(out_png)
    safe.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = safe.with_name(".%s.%d.raw.png" % (safe.stem, os.getpid()))
    tmp_opt = safe.with_name(".%s.%d.opt.png" % (safe.stem, os.getpid()))

    fig.savefig(str(tmp_raw), dpi=dpi, facecolor="white", edgecolor="none")
    size_bytes = tmp_raw.stat().st_size

    if size_bytes >= MAX_PNG_BYTES:
        with Image.open(str(tmp_raw)) as im:
            im.convert("RGB").save(str(tmp_opt), format="PNG", optimize=True)
        if tmp_opt.stat().st_size < size_bytes:
            os.replace(str(tmp_opt), str(tmp_raw))
        else:
            if tmp_opt.exists():
                tmp_opt.unlink()
        size_bytes = tmp_raw.stat().st_size

    if size_bytes >= MAX_PNG_BYTES:
        # Palette quantization fallback only if needed to strictly enforce < 1.7 MiB
        with Image.open(str(tmp_raw)) as im:
            q_im = im.convert("RGB").quantize(colors=256)
            q_im.save(str(tmp_opt), format="PNG", optimize=True)
        os.replace(str(tmp_opt), str(tmp_raw))
        size_bytes = tmp_raw.stat().st_size

    if size_bytes >= MAX_PNG_BYTES:
        raise RuntimeError(
            "Output PNG %s exceeds strict 1.7 MiB limit (%d >= %d bytes)" % (safe, size_bytes, MAX_PNG_BYTES)
        )

    os.replace(str(tmp_raw), str(safe))
    return int(size_bytes)


def _plot_panel_a(ax: Any, part_a: Dict[str, Any], p1: Dict[str, Any]) -> None:
    """Panel (a): Offline Equal-Byte Rate-Distortion Pareto (0.75-50 KB vs Hazard Acc %)."""
    clip_pf = p1["backbones"]["clip_vit_b32"]["pareto_frontier"]
    arm1_pct = 100.0 * float(clip_pf["arm1_lossless_lwir_oracle"]["mean"])
    arm5_pct = 100.0 * float(clip_pf["codecs"]["pq8"]["arm5_zero_acc"]["mean"])

    ax.axhline(arm1_pct, color=PALETTE["oracle"], linestyle="--", linewidth=1.2, zorder=2)
    ax.text(
        0.65,
        arm1_pct + 1.0,
        "Arm 1 Lossless Oracle (%.1f%%)" % arm1_pct,
        fontsize=8.0,
        color=PALETTE["oracle"],
        fontweight="bold",
        va="bottom",
        ha="left",
    )
    ax.axhline(arm5_pct, color=PALETTE["chance"], linestyle=":", linewidth=1.1, zorder=2)
    ax.text(
        52.0,
        45.5,
        "Arm 5 Zero/Local (%.1f%%)" % arm5_pct,
        fontsize=7.8,
        color=PALETTE["chance"],
        va="top",
        ha="right",
    )
    ax.axvline(1.5, color=PALETTE["mtu"], linestyle="-.", linewidth=1.0, alpha=0.75, zorder=2)
    ax.text(
        1.58,
        38.5,
        "1.50 KB\n(1 MTU)",
        fontsize=7.5,
        color=PALETTE["mtu"],
        va="bottom",
        ha="left",
    )

    # U-PhysReuse Pareto curve (PQ-4, PQ-8, PQ-16, INT8, FP16)
    codec_order = ("pq4", "pq8", "pq16", "int8", "fp16_cont")
    codec_labels = {"pq4": "PQ-4", "pq8": "PQ-8", "pq16": "PQ-16", "int8": "INT8", "fp16_cont": "FP16"}
    u_kb: List[float] = []
    u_acc: List[float] = []
    u_std: List[float] = []
    for ck in codec_order:
        cblk = clip_pf["codecs"][ck]
        u_kb.append(float(cblk["wire_ledger"]["wire_kb_50reg"]))
        u_acc.append(100.0 * float(cblk["arm2_true_acc"]["mean"]))
        u_std.append(100.0 * float(cblk["arm2_true_acc"]["std"]))

    ax.errorbar(
        u_kb,
        u_acc,
        yerr=u_std,
        color=PALETTE["uphys_pq"],
        marker="*",
        markersize=9.5,
        linewidth=2.2,
        capsize=3.0,
        zorder=6,
        label="U-PhysReuse (PQ-4/8/16, INT8, FP16)",
    )
    label_offsets = {
        "pq4": (0.0, -4.5),
        "pq8": (-0.12, 3.0),
        "pq16": (0.20, 2.8),
        "int8": (0.0, 2.8),
        "fp16_cont": (0.0, -4.8),
    }
    for ck, xk, yv in zip(codec_order, u_kb, u_acc):
        dx, dy = label_offsets[ck]
        ax.annotate(
            codec_labels[ck],
            xy=(xk, yv),
            xytext=(xk + dx, yv + dy),
            fontsize=7.5,
            fontweight="bold",
            color=PALETTE["uphys_pq"],
            ha="center",
        )

    # Modern codecs (JPEG, WebP, AVIF): LWIR (primary solid) & RGB (secondary thin) across Protocol A2 & A1
    budgets = part_a["budgets_bytes"]
    results = part_a["results"]
    codec_meta = [
        ("jpeg", "JPEG", PALETTE["jpeg"], "o"),
        ("webp", "WebP", PALETTE["webp"], "s"),
        ("avif", "AVIF", PALETTE["avif"], "^"),
    ]
    for ck, cname, col, mk in codec_meta:
        # Protocol A2 (Decode-Then-CLIP-Mid, LWIR) - ultra-strong anti-strawman
        x_lw_a2: List[float] = []
        y_lw_a2: List[float] = []
        e_lw_a2: List[float] = []
        # Protocol A1 (Lightweight CNN, LWIR)
        x_lw_a1: List[float] = []
        y_lw_a1: List[float] = []
        # Protocol A2 (Decode-Then-CLIP-Mid, RGB)
        x_rg_a2: List[float] = []
        y_rg_a2: List[float] = []
        for b in budgets:
            b_key = "%db" % int(b)
            ent_lw = results[ck]["lwir"][b_key]
            kb_lw = float(ent_lw["wire_stats_eval"]["mean_measured_frame_bytes"]) / 1000.0
            x_lw_a2.append(kb_lw)
            y_lw_a2.append(100.0 * float(ent_lw["protocol_a2_decode_then_clip_mid"]["arm2_true_acc"]["mean"]))
            e_lw_a2.append(100.0 * float(ent_lw["protocol_a2_decode_then_clip_mid"]["arm2_true_acc"]["std"]))
            x_lw_a1.append(kb_lw)
            y_lw_a1.append(100.0 * float(ent_lw["protocol_a1_lightweight_cnn"]["arm2_true_acc"]["mean"]))

            ent_rg = results[ck]["rgb"][b_key]
            kb_rg = float(ent_rg["wire_stats_eval"]["mean_measured_frame_bytes"]) / 1000.0
            x_rg_a2.append(kb_rg)
            y_rg_a2.append(100.0 * float(ent_rg["protocol_a2_decode_then_clip_mid"]["arm2_true_acc"]["mean"]))

        ax.errorbar(
            x_lw_a2,
            y_lw_a2,
            yerr=e_lw_a2,
            color=col,
            marker=mk,
            markersize=5.5,
            linewidth=1.7,
            linestyle="-",
            capsize=2.2,
            zorder=5,
            label="%s LWIR (Decode+CLIP-Mid)" % cname,
        )
        ax.plot(
            x_lw_a1,
            y_lw_a1,
            color=col,
            marker=mk,
            markersize=4.0,
            linewidth=1.1,
            linestyle="--",
            alpha=0.75,
            zorder=4,
            label="%s LWIR (Light CNN)" % cname,
        )
        ax.plot(
            x_rg_a2,
            y_rg_a2,
            color=col,
            marker=mk,
            markersize=3.8,
            linewidth=1.0,
            linestyle=":",
            alpha=0.65,
            zorder=3,
            label="%s RGB (Decode+CLIP-Mid)" % cname,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.58, 62.0)
    ax.set_ylim(37.0, 102.0)
    ax.set_xticks([0.75, 1.0, 1.5, 2.0, 5.0, 10.0, 20.0, 50.0])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_xticklabels(["0.75", "1", "1.5", "2", "5", "10", "20", "50"])
    ax.set_xlabel("Wire Bandwidth (KB / frame, log scale)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Same-Semantic Hazard Accuracy (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(a) Equal-Byte Rate-Distortion Pareto", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, which="both", linestyle="-", linewidth=0.45, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, -0.17),
        ncol=2,
        fontsize=6.6,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
    )


def _plot_panel_b(ax: Any, part_a: Dict[str, Any]) -> None:
    """Panel (b): Receiver Decode + Vision-Compute Latency vs Wire Bandwidth (ms/frame, log-log)."""
    pq_lat = part_a["pq_latency_benchmark"]
    pq8_kb_8 = float(pq_lat["pq8"]["8_regions"]["bytes_per_frame"]) / 1000.0
    pq16_kb_8 = float(pq_lat["pq16"]["8_regions"]["bytes_per_frame"]) / 1000.0
    pq8_ms_8 = float(pq_lat["pq8"]["8_regions"]["unpack_lookup_ms_mean"])
    pq16_ms_8 = float(pq_lat["pq16"]["8_regions"]["unpack_lookup_ms_mean"])

    pq8_kb_50 = float(pq_lat["pq8"]["50_regions"]["bytes_per_frame"]) / 1000.0
    pq16_kb_50 = float(pq_lat["pq16"]["50_regions"]["bytes_per_frame"]) / 1000.0
    pq8_ms_50 = float(pq_lat["pq8"]["50_regions"]["unpack_lookup_ms_mean"])
    pq16_ms_50 = float(pq_lat["pq16"]["50_regions"]["unpack_lookup_ms_mean"])

    ax.scatter(
        [pq8_kb_8, pq16_kb_8],
        [pq8_ms_8, pq16_ms_8],
        color=PALETTE["uphys_pq"],
        marker="*",
        s=160,
        zorder=6,
        label="U-PhysReuse PQ-8/16 (8-reg lookup)",
    )
    ax.scatter(
        [pq8_kb_50, pq16_kb_50],
        [pq8_ms_50, pq16_ms_50],
        color=PALETTE["pq8"],
        marker="D",
        s=55,
        zorder=6,
        label="U-PhysReuse PQ-8/16 (50-reg lookup)",
    )
    ax.annotate(
        "PQ-8 (8-reg: %.2f ms)" % pq8_ms_8,
        xy=(pq8_kb_8, pq8_ms_8),
        xytext=(pq8_kb_8 * 1.15, pq8_ms_8 * 0.48),
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["uphys_pq"],
    )
    ax.annotate(
        "PQ-16 (50-reg: %.2f ms)" % pq16_ms_50,
        xy=(pq16_kb_50, pq16_ms_50),
        xytext=(pq16_kb_50 * 1.35, pq16_ms_50 * 1.55),
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["pq8"],
    )

    budgets = part_a["budgets_bytes"]
    results = part_a["results"]
    codec_meta = [
        ("jpeg", "JPEG", PALETTE["jpeg"], "o"),
        ("webp", "WebP", PALETTE["webp"], "s"),
        ("avif", "AVIF", PALETTE["avif"], "^"),
    ]
    ref_lat_samples: List[float] = []
    for ck, cname, col, mk in codec_meta:
        xs: List[float] = []
        ys_rx: List[float] = []
        ys_e2e: List[float] = []
        for b in budgets:
            ent = results[ck]["lwir"]["%db" % int(b)]
            xs.append(float(ent["wire_stats_eval"]["mean_measured_frame_bytes"]) / 1000.0)
            a2 = ent["protocol_a2_decode_then_clip_mid"]
            rx_ms = float(a2["receiver_compute_ms_8crop_frame"] if "receiver_compute_ms_8crop_frame" in a2 else a2["total_rx_compute_ms_per_8crop_frame"])
            e2e_ms = float(ent["protocol_a2_decode_then_clip_mid"]["total_e2e_codec_plus_clip_ms_per_8crop_frame"])
            ys_rx.append(rx_ms)
            ys_e2e.append(e2e_ms)
            ref_lat_samples.append(rx_ms)
        ax.plot(
            xs,
            ys_rx,
            color=col,
            marker=mk,
            markersize=5.2,
            linewidth=1.6,
            linestyle="-",
            zorder=5,
            label="%s + Decode + CLIP (Rx)" % cname,
        )
        ax.plot(
            xs,
            ys_e2e,
            color=col,
            marker=mk,
            markersize=3.8,
            linewidth=1.1,
            linestyle="--",
            alpha=0.72,
            zorder=4,
            label="%s E2E (Enc+Dec+CLIP)" % cname,
        )

    mean_clip_rx = float(np.mean(ref_lat_samples)) if ref_lat_samples else 400.0
    speedup_vs_pq16 = mean_clip_rx / max(pq16_ms_8, 1e-6)
    ax.annotate(
        "PQ-16 Rx ~%.0fx faster\n(8 regions %.2f ms vs Decode+CLIP %.1f ms)" % (speedup_vs_pq16, pq16_ms_8, mean_clip_rx),
        xy=(1.5, mean_clip_rx),
        xytext=(0.42, 16.0),
        ha="left",
        fontsize=8.0,
        fontweight="bold",
        color="#1A1A1A",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4F6F8", edgecolor="#B0BEC5", lw=0.8),
        arrowprops=dict(arrowstyle="<->", color="#455A64", lw=1.2),
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.12, 62.0)
    ax.set_ylim(0.03, 2400.0)
    ax.set_xticks([0.16, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_xticklabels(["0.16", "0.5", "1", "2", "5", "10", "20", "50"])
    ax.set_xlabel("Wire Bandwidth (KB / frame, log scale)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("CPU Compute Latency (ms / 8-crop frame, log)", fontsize=9.5, fontweight="bold")
    ax.set_title("(b) Component Rx Decode+CLIP vs PQ Lookup Latency", fontsize=10.2, fontweight="bold", pad=8)
    ax.grid(True, which="both", linestyle="-", linewidth=0.45, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, -0.17),
        ncol=2,
        fontsize=6.6,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
    )


def _plot_panel_c(ax: Any, part_b: Dict[str, Any], n24: Dict[str, Any]) -> None:
    """Panel (c): Closed-Loop 200 Hz MuJoCo + Chrono SCM Gilbert-Elliott Burst Stress."""
    burst_lengths = [int(lb) for lb in part_b["burst_lengths"]]
    x_pos = np.arange(len(burst_lengths), dtype=np.float64)

    n24_specs = [
        ("arm2_pq16_aoi", "Arm 2 PQ-16 (AoI, node_024)", PALETTE["pq16"], "*", "-", 9.0, 0.0),
        ("arm2_pq8_aoi", "Arm 2 PQ-8 (AoI, node_024)", PALETTE["pq8"], "D", "-", 5.8, -0.05),
        ("jpeg_wvn_50kb_uav_lwir", "50KB JPEG+WVN (Multi-MTU, n24)", PALETTE["jpeg"], "o", ":", 5.2, 0.05),
    ]
    for m, lbl, col, mk, ls, ms, dx in n24_specs:
        xs: List[float] = []
        ys: List[float] = []
        es: List[float] = []
        for i, lb in enumerate(burst_lengths):
            lb_key = "L_burst=%d" % lb
            reference = part_b["by_l_burst"][lb_key].get("node024_reference", {})
            if m not in reference:
                continue
            ent = reference[m]
            xs.append(x_pos[i] + dx)
            ys.append(float(ent["sr_pct_mean"]))
            es.append(float(ent["sr_pct_std"]))
        if not xs:
            continue
        ax.errorbar(
            xs,
            ys,
            yerr=[es, np.minimum(es, np.maximum(0.0, 105.0 - np.asarray(ys)))],
            color=col,
            marker=mk,
            markersize=ms,
            linestyle=ls,
            linewidth=1.9 if ls == "-" else 1.5,
            capsize=2.5,
            zorder=5 if ls == "-" else 3,
            label=lbl,
        )

    n33_specs = [
        ("jpeg_wvn_1500b_uav_lwir", "1.5KB JPEG+WVN (1-MTU)", PALETTE["jpeg"], "o", "-", 5.5, -0.04),
        ("webp_wvn_1500b_uav_lwir", "1.5KB WebP+WVN (1-MTU)", PALETTE["webp"], "s", "-", 5.2, 0.04),
        ("avif_wvn_1500b_uav_lwir", "1.5KB AVIF+WVN (1-MTU)", PALETTE["avif"], "^", "-", 5.6, 0.08),
        ("webp_wvn_50kb_uav_lwir", "50KB WebP+WVN (Multi-MTU)", PALETTE["webp"], "s", ":", 4.6, -0.08),
        ("avif_wvn_50kb_uav_lwir", "50KB AVIF+WVN (Multi-MTU)", PALETTE["avif"], "^", ":", 4.8, 0.12),
    ]
    for m, lbl, col, mk, ls, ms, dx in n33_specs:
        if m not in part_b["methods"]:
            continue
        ys = []
        es = []
        for lb in burst_lengths:
            ent = part_b["by_l_burst"]["L_burst=%d" % lb]["methods"][m]
            ys.append(float(ent["sr_pct_mean"]))
            es.append(float(ent["sr_pct_std"]))
        ax.errorbar(
            x_pos + dx,
            ys,
            yerr=[es, np.minimum(es, np.maximum(0.0, 105.0 - np.asarray(ys)))],
            color=col,
            marker=mk,
            markersize=ms,
            linestyle=ls,
            linewidth=1.6 if ls == "-" else 1.3,
            capsize=2.2,
            alpha=0.95 if ls == "-" else 0.78,
            zorder=4 if ls == "-" else 2,
            label=lbl,
        )

    mtu_bytes = part_b.get("shared_rf_mtu_bytes")
    callout_lines = [f"{mtu_bytes:,} B MTU budget" if mtu_bytes is not None else "RF MTU budget unavailable"]
    webp_episodes = [e for e in part_b.get("episodes", []) if e["method"] == "webp_wvn_1500b_uav_lwir"]
    cohort = {(e["l_burst"], e["seed"], e["embodiment_id"]) for e in webp_episodes}
    for method, label in (
        ("webp_wvn_1500b_uav_lwir", "1-MTU WebP"),
        ("arm2_pq8_aoi", "PQ-8+AoI"),
        ("arm2_pq16_aoi", "PQ-16+AoI"),
    ):
        if method == "webp_wvn_1500b_uav_lwir":
            episodes = webp_episodes
            frame_bytes = [e["mean_frame_bytes"] for e in episodes if e.get("mean_frame_bytes") is not None]
        else:
            episodes = [
                e for e in n24.get("episodes", [])
                if e["method"] == method and (e["l_burst"], e["seed"], e["embodiment_id"]) in cohort
            ]
            if len(episodes) != len(cohort) or {(e["l_burst"], e["seed"], e["embodiment_id"]) for e in episodes} != cohort:
                continue
            frame_bytes = [
                e["tx_wire_bytes_total"] / e["packets_sent"] for e in episodes
                if e.get("tx_wire_bytes_total") is not None and e.get("packets_sent", 0) > 0
            ]
        if not episodes:
            continue
        successes = sum(bool(e["success"]) for e in episodes)
        line = f"{label}  {successes}/{len(episodes)} successes"
        if len(frame_bytes) == len(episodes):
            line += f", {np.mean(frame_bytes):.1f} measured B/frame (2 lanes)"
        callout_lines.append(line)

    if len(callout_lines) > 1:
        ax.text(
            0.50,
            0.975,
            "\n".join(callout_lines),
            transform=ax.transAxes,
            fontsize=6.9,
            ha="center",
            va="top",
            color="#1A1A1A",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFDE7", edgecolor="#D4C26A", lw=0.8),
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(["L=%d%s" % (lb, "\n(i.i.d.)" if lb == 1 else "") for lb in burst_lengths], fontsize=8.8)
    ax.set_ylim(-6.0, 126.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Mean Burst Outage Length $L_{\\mathrm{burst}}$ (400 ms, 50% loss)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Closed-Loop Success Rate (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("(c) Closed-Loop Burst Stress", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, linestyle="-", linewidth=0.45, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, -0.17),
        ncol=2,
        fontsize=6.6,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
    )


def make_figure(
    node033_json: Path = DEFAULT_NODE033_JSON,
    node016_json: Path = DEFAULT_NODE016_JSON,
    node024_json: Path = DEFAULT_NODE024_JSON,
    out_png: Path = DEFAULT_OUT_PNG,
) -> int:
    _enforce_nice_ge_10()
    r33 = _load_json(node033_json)
    p1 = _load_json(node016_json)
    n24 = _load_json(node024_json)

    part_a = r33.get("part_a")
    part_b = r33.get("part_b")
    if not part_a or not part_b:
        raise RuntimeError("Expected both `part_a` and `part_b` in %s" % node033_json)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.8))
    fig.subplots_adjust(left=0.052, right=0.988, top=0.89, bottom=0.28, wspace=0.24)

    _plot_panel_a(axes[0], part_a, p1)
    _plot_panel_b(axes[1], part_a)
    _plot_panel_c(axes[2], part_b, n24)

    n_seeds_b = int(part_b.get("num_seeds", len(part_b.get("seeds", []))))
    n_eps_b = int(part_b.get("total_episodes", 0))
    fig.suptitle(
        "Sim-Rendered Codec & Closed-Loop Burst Comparison: PQ-8/16 vs 1-MTU WebP/JPEG/AVIF (%d eval seeds, %d episodes)"
        % (n_seeds_b, n_eps_b),
        fontsize=11.5,
        fontweight="bold",
        y=0.965,
    )

    size_bytes = _atomic_save_png(fig, out_png, dpi=300)
    plt.close(fig)
    print("Saved %s (%d bytes = %.2f KiB)" % (out_png, size_bytes, size_bytes / 1024.0))
    return size_bytes


def main() -> None:
    _enforce_nice_ge_10()
    p = argparse.ArgumentParser(description="Plot node_033 Figure 13 (WebP/AVIF/JPEG strong baselines)")
    p.add_argument("--report-json", type=Path, default=DEFAULT_NODE033_JSON)
    p.add_argument("--node016-json", type=Path, default=DEFAULT_NODE016_JSON)
    p.add_argument("--node024-json", type=Path, default=DEFAULT_NODE024_JSON)
    p.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    args = p.parse_args()
    make_figure(
        node033_json=args.report_json,
        node016_json=args.node016_json,
        node024_json=args.node024_json,
        out_png=args.out_png,
    )


if __name__ == "__main__":
    main()
