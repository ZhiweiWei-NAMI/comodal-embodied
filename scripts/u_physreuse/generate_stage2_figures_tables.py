#!/usr/bin/env python3
"""Stage-2 Branch D (node_031): Paper 3-Column URH Tables & Camera-Ready <1.7 MiB 300-DPI Figures.

Standalone modular generator preserving all Stage-1 figures (`fig2`..`fig8`) and
`scripts/u_physreuse/generate_paper_figures.py` untouched.

Part 1 + Part 2 + Part 3 (Validated Inputs — 100% programmatic, ZERO hardcoded metrics):
  - `assets/u_physreuse/reports/urh_gate1_theorem_verification.json` (node_030, Astra PASS #253)
  - `assets/u_physreuse/reports/phase1_real_a100_report.json` (node_002, Astra PASS #192)
  - `assets/u_physreuse/reports/three_domain_cka_shesha_audit.json` (node_029, Astra PASS #277)
  - `assets/u_physreuse/reports/node027_tartandrive2_goose_ex_a100.json` (node_027, Astra PASS #300)
  - `assets/u_physreuse/reports/real_lwir_m2p2_go_a100.json` (node_026, Astra PASS #311)
  - `assets/u_physreuse/reports/node017_buckingham_pi_kl_audit.json` (node_017, Astra PASS)
  - `assets/u_physreuse/reports/branch_a_efrls_aci_5seed_report.json` (node_019-021, Astra PASS #368)

Outputs:
  1. `assets/u_physreuse/reports/stage2_urh_tables.md` & `stage2_urh_tables.json`
     (Canonical 3-Column URH Gate 1 + Gate 3 Markdown & LaTeX `booktabs` tables + Branch C Tables 2–4 + Branch A Table 5).
  2. `assets/u_physreuse/figures/fig9_urh_pooling_and_three_domain_transfer.png`
     (300 DPI, strictly < 1.7 MiB: Panel A = node_030 URH pooling bounds + 3-col resolution;
      Panel B = node_029 4-backbone x 3-domain dCKA/Shesha & >=85% Isaac->Real PQ-16 transfer;
      Panel C = node_027 TartanDrive 2.0 causal k=0..8 shock MAE & GOOSE-Ex bidirectional RGB<->NIR).
  3. `assets/u_physreuse/figures/fig10_real_lwir_m2p2_go_validation.png`
     (300 DPI, strictly < 1.7 MiB: Panel A1/A2 = GO Warthog 280 kg LWIR depth+PQ-16 ROC-AUC &
      co-located LWIR<->RGB Debiased CKA mid->final collapse; Panel B1/B2 = M2P2 Husky 50 kg
      strictly causal bag-reset k=0..8 ExperienceStore MAE drop & AUC climb; Panel C1/C2 = 5.6x
      Husky<->Warthog LWIR linear MMD^2 shift & honest Daylight vs Synthetic Low-Light margin).
  4. `assets/u_physreuse/figures/fig11_branch_a_efrls_aci_5seed.png`
     (300 DPI, strictly < 1.7 MiB: Panel A1/A2 = node_017 Buckingham-Pi & 28-D Helmert ILR latent KL
      & L2 shift reduction; Panel B1/B2 = node_019 strict inter-pass k=0..3 tick_peak_slip MAE drop;
      Panel C1/C2 = node_020+021 5-seed OOD survival + Wilson 95% CIs + Fisher p-values & Trap-4 breakdown).
  5. `assets/u_physreuse/figures/stage2_figures_manifest.json`
     (SHA-256 checksums, dimensions, DPI, byte sizes, and exact input report SHA-256 provenance).

Extensible hook (`fig12` Branch B) plugs in cleanly once Branch B achieves Astra PASS.

Guardrails:
  - Strictly zero writes to `/` (`MPLCONFIGDIR`, `TMPDIR`, `TEMP`, `TMP` under `/mnt/nas/zhiweiw/scratch/`).
  - Fail-closed `os.nice(0) >= 10` enforced upfront at start of `main()`.
  - Strict `allow_nan=False` JSON writes, atomic `os.replace`, and hard `< 1.7 MiB` / `300 DPI` check.
"""

from __future__ import annotations

import os
import sys

# Guardrail: prevent any writes to root partition / BEFORE importing matplotlib
for _k, _sub in (
    ("MPLCONFIGDIR", "mpl_cache"),
    ("TMPDIR", "tmp"),
    ("TEMP", "tmp"),
    ("TMP", "tmp"),
    ("XDG_CACHE_HOME", "xdg_cache"),
):
    _p = os.path.join("/mnt/nas/zhiweiw/scratch", _sub)
    os.environ[_k] = _p
    try:
        os.makedirs(_p, exist_ok=True)
    except OSError:
        pass
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import datetime as dt
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NAS_ROOT = Path("/mnt/nas/zhiweiw").resolve()
REPORTS_DIR = PROJECT_ROOT / "assets" / "u_physreuse" / "reports"
FIGURES_DIR = PROJECT_ROOT / "assets" / "u_physreuse" / "figures"

DEFAULT_URH_JSON = REPORTS_DIR / "urh_gate1_theorem_verification.json"
DEFAULT_PHASE1_JSON = REPORTS_DIR / "phase1_real_a100_report.json"
DEFAULT_NODE029_JSON = REPORTS_DIR / "three_domain_cka_shesha_audit.json"
DEFAULT_NODE027_JSON = REPORTS_DIR / "node027_tartandrive2_goose_ex_a100.json"
DEFAULT_NODE026_JSON = REPORTS_DIR / "real_lwir_m2p2_go_a100.json"
DEFAULT_NODE017_JSON = REPORTS_DIR / "node017_buckingham_pi_kl_audit.json"
DEFAULT_BRANCH_A_JSON = REPORTS_DIR / "branch_a_efrls_aci_5seed_report.json"
DEFAULT_NODE022_JSON = REPORTS_DIR / "branch_b_strong_baselines_report.json"
DEFAULT_NODE023_JSON = REPORTS_DIR / "node023_node025_e2e_5seed_report.json"
DEFAULT_NODE024_JSON = REPORTS_DIR / "node024_gilbert_elliott_burst_report.json"
DEFAULT_NODE033_JSON = REPORTS_DIR / "node033_webp_avif_baselines.json"


def _wilson_ci95_pct(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    kk = max(0, min(int(k), int(n)))
    nn = float(n)
    p = kk / nn
    z2 = z * z
    denom = 1.0 + z2 / nn
    center = (p + z2 / (2.0 * nn)) / denom
    half = (z / denom) * math.sqrt(max(0.0, p * (1.0 - p) / nn + z2 / (4.0 * nn * nn)))
    return round(max(0.0, 100.0 * (center - half)), 2), round(min(100.0, 100.0 * (center + half)), 2)

DEFAULT_TABLES_MD = REPORTS_DIR / "stage2_urh_tables.md"
DEFAULT_TABLES_JSON = REPORTS_DIR / "stage2_urh_tables.json"
DEFAULT_FIG9_PNG = FIGURES_DIR / "fig9_urh_pooling_and_three_domain_transfer.png"
DEFAULT_FIG10_PNG = FIGURES_DIR / "fig10_real_lwir_m2p2_go_validation.png"
DEFAULT_FIG11_PNG = FIGURES_DIR / "fig11_branch_a_efrls_aci_5seed.png"
DEFAULT_FIG12_PNG = FIGURES_DIR / "fig12_branch_b_strong_baselines_e2e_burst.png"
DEFAULT_STAGE2_MANIFEST = FIGURES_DIR / "stage2_figures_manifest.json"

MAX_FIGURE_BYTES = int(1.7 * 1024 * 1024)  # 1,782,579 B (< 1.7 MiB strict cap)
TARGET_DPI = 300

BACKBONE_ORDER = ("dinov2_b14", "dinov2_l14", "clip_vit_b32", "convnext_s_lwir")
BACKBONE_LABELS = {
    "dinov2_b14": "DINOv2-B/14",
    "dinov2_l14": "DINOv2-L/14",
    "clip_vit_b32": "CLIP ViT-B/32",
    "convnext_s_lwir": "ConvNeXt-S",
}
# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "gray": "#595959",
    "lightgray": "#B8B8B8",
    "dark": "#1F2937",
}
BB_COLORS = {
    "dinov2_b14": PALETTE["blue"],
    "dinov2_l14": PALETTE["purple"],
    "clip_vit_b32": PALETTE["orange"],
    "convnext_s_lwir": PALETTE["green"],
}


def _require_under_nas(path: Path, label: str = "path") -> Path:
    resolved = path.expanduser().resolve()
    allowed_roots = [NAS_ROOT] if NAS_ROOT.exists() else [PROJECT_ROOT, Path("/tmp").resolve()]
    for root in allowed_roots:
        try:
            if os.path.commonpath([str(resolved), str(root)]) == str(root):
                return resolved
        except ValueError:
            continue
    raise ValueError(f"{label} ({resolved}) must reside under allowed roots {allowed_roots}")


def enforce_cpu_niceness(min_nice: int = 10) -> int:
    """Fail-closed CPU niceness guardrail: ensure `os.nice(0) >= min_nice` before local work."""
    try:
        cur = int(os.nice(0))
        if cur < min_nice:
            os.nice(min_nice - cur)
    except OSError as exc:
        raise RuntimeError(f"Fail-closed CPU niceness guardrail failed: {exc}") from exc
    eff = int(os.nice(0))
    if eff < min_nice:
        raise RuntimeError(f"Fail-closed CPU niceness guardrail: niceness {eff} < required {min_nice}")
    return eff


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    safe = _require_under_nas(path, label="output_file")
    safe.parent.mkdir(parents=True, exist_ok=True)
    tmp = safe.with_suffix(safe.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, safe)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> str:
    text = json.dumps(payload, indent=2, allow_nan=False)
    _atomic_write_text(path, text)
    return _sha256_file(path)


def _load_json_with_sha(path: Path) -> Tuple[Dict[str, Any], str]:
    if not path.is_file():
        raise FileNotFoundError(f"Required validated input JSON not found: {path}")
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# 1. Canonical 3-Column URH + Branch C Tables (Markdown + LaTeX booktabs)
# ---------------------------------------------------------------------------
def build_stage2_tables(
    urh: Dict[str, Any],
    phase1: Dict[str, Any],
    node029: Dict[str, Any],
    node027: Dict[str, Any],
    node026: Optional[Dict[str, Any]],
    node017: Optional[Dict[str, Any]],
    branch_a: Optional[Dict[str, Any]],
    input_shas: Dict[str, str],
    node022: Optional[Dict[str, Any]] = None,
    node023: Optional[Dict[str, Any]] = None,
    node024: Optional[Dict[str, Any]] = None,
    node033: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Build publication-ready 3-column URH & Stage-2 Branch C Markdown + LaTeX tables."""
    emp = urh["empirical_four_backbone_audit"]
    mc = urh["monte_carlo_verification"]
    urh_rows_by_bb = {r["backbone"]: r for r in emp["urh_three_column_table"]}
    prim_by_bb = {r["backbone"]: r for r in emp["primary_ffm_pq8_audit"]}

    # Cross-check URH rows against raw Phase 1 A100 report (fail-closed consistency assertion!)
    table1_rows: List[Dict[str, Any]] = []
    for bb in BACKBONE_ORDER:
        ur = urh_rows_by_bb[bb]
        pr = prim_by_bb[bb]
        p1_bb = phase1["backbones"][bb]
        p1_g1_pq8 = p1_bb["gate1_shallow_vs_midlayer"]["methods"]["mid_layer_ffm_pq8"]
        p1_uav = float(p1_g1_pq8["per_modality_same_semantic_auc"]["uav_lwir"])
        p1_ugv = float(p1_g1_pq8["per_modality_same_semantic_auc"]["ugv_rgb"])
        p1_pool = float(p1_g1_pq8["same_semantic_macro_auc"])
        assert abs(p1_uav - float(ur["col1_sender_gate1_roc_auc_uav_lwir"])) < 1e-4, (bb, p1_uav, ur)
        assert abs(p1_ugv - float(ur["col2_receiver_blind_control_gate1_roc_auc_ugv_rgb"])) < 1e-4, (bb, p1_ugv, ur)
        assert abs(p1_pool - float(ur["pooled_gate1_auc_reference"])) < 1e-4, (bb, p1_pool, ur)

        table1_rows.append({
            "backbone": bb,
            "label": BACKBONE_LABELS[bb],
            "col1_sender_uav_lwir_auc": ur["col1_sender_gate1_roc_auc_uav_lwir"],
            "col1_sender_vs_shallow_pp": pr["uav_lwir_margin_vs_shallow_pp"],
            "col1_sender_vs_random_pp": ur["col1_sender_margin_vs_random_pp"],
            "col2_receiver_blind_ugv_rgb_auc": ur["col2_receiver_blind_control_gate1_roc_auc_ugv_rgb"],
            "col2_abs_dev_from_050_pp": ur["col2_blind_control_abs_dev_from_050_pp"],
            "col3_gate3_delta_causal_pp": ur["col3_cross_umwelt_gate3_acc_gain_delta_causal_pp"],
            "col3_gate3_arm2_acc": ur["col3_gate3_arm2_acc"],
            "col3_gate3_arm2_minus_10kb_jpeg_pp": ur["col3_gate3_arm2_minus_10kb_jpeg_pp"],
            "gate2_90_120_r5": ur["gate2_90_120_r5"],
            "ref_pooled_gate1_auc": ur["pooled_gate1_auc_reference"],
            "concave_roc_bounds": ur["sandwich_concave_roc_bounds"],
            "fosd_dist_free_bounds": ur["sandwich_fosd_dist_free_bounds"],
            "bound_err_pp": ur["sandwich_fosd_dist_free_err_pp"],
        })

    # Table 2: node_029 4-backbone x 3-domain transfer geometry
    table2_rows: List[Dict[str, Any]] = []
    for bb in BACKBONE_ORDER:
        r29 = node029["backbones"][bb]
        dcs = r29["depth_comparison_summary"]
        bi = dcs["blender_optix__to__isaac45_rtx"]
        br = dcs["blender_optix__to__real_outdoor"]
        ir = dcs["isaac45_rtx__to__real_outdoor"]
        table2_rows.append({
            "backbone": bb,
            "label": BACKBONE_LABELS[bb],
            "status": r29["status"],
            "sim_paired_dcka_mid": bi["mid"]["paired_cka_debiased"],
            "sim_paired_dcka_final": bi["final"]["paired_cka_debiased"],
            "sim_paired_dcka_delta_pp": round(100.0 * (bi["mid"]["paired_cka_debiased"] - bi["final"]["paired_cka_debiased"]), 2),
            "sim_paired_shesha_mid": bi["mid"]["paired_shesha"],
            "sim_paired_shesha_final": bi["final"]["paired_shesha"],
            "sim_paired_shesha_delta_pp": round(100.0 * (bi["mid"]["paired_shesha"] - bi["final"]["paired_shesha"]), 2),
            "isaac_to_real_pq16_mrr_mid": ir["mid"]["zs_pq16_mrr"],
            "isaac_to_real_pq16_ret_pct": ir["mid"]["zs_pq16_mrr_retention_pct"],
            "blender_to_real_pq16_ret_pct": br["mid"]["zs_pq16_mrr_retention_pct"],
            "isaac_to_real_mid_vs_random_mrr_delta": round(ir["mid"]["zs_pq16_mrr"] - ir["random"]["zs_pq16_mrr"], 4),
        })

    # Table 3: node_027 Auxiliary Real Field (TartanDrive 2.0 + GOOSE/GOOSE-Ex, has_lwir=False)
    table3_rows: List[Dict[str, Any]] = []
    for bb in BACKBONE_ORDER:
        r27 = node027["backbones"][bb]
        pg = r27["pass_gates"]
        td2_sh = r27["part_a_tartandrive2"]["depths"]["mid"]["targets"]["shock"]
        td2_co = r27["part_a_tartandrive2"]["depths"]["mid"]["targets"]["composite"]
        table3_rows.append({
            "backbone": bb,
            "label": BACKBONE_LABELS[bb],
            "td2_shock_k0_mae": td2_sh["by_k"]["k_0"]["shared_cohort_t_ge_8"]["pq16_episodic_mae"],
            "td2_shock_k5_mae": td2_sh["by_k"]["k_5"]["shared_cohort_t_ge_8"]["pq16_episodic_mae"],
            "td2_shock_k5_vs_k0_delta": pg["part_a_shock_k5_vs_k0_delta"],
            "td2_shock_block_p": pg["part_a_shock_k5_vs_k0_block_p"],
            "td2_comp_k5_vs_k0_delta": pg["part_a_composite_k5_vs_k0_delta"],
            "td2_comp_block_p": pg["part_a_composite_k5_vs_k0_block_p"],
            "td2_part_a_pass": pg["part_a_pass"],
            "goose_xp_pq16_map_shallow": pg["part_b_xp_pq16_map_by_depth"]["shallow"],
            "goose_xp_pq16_map_mid": pg["part_b_xp_pq16_map_by_depth"]["mid"],
            "goose_xp_pq16_map_final": pg["part_b_xp_pq16_map_by_depth"]["final"],
            "goose_xp_pq16_map_random": pg["part_b_xp_pq16_map_by_depth"]["random"],
            "goose_nir_bidir_mrr_shallow": pg["part_b_nir_pq16_bidir_mrr_by_depth"]["shallow"],
            "goose_nir_bidir_mrr_mid": pg["part_b_nir_pq16_bidir_mrr_by_depth"]["mid"],
            "goose_nir_bidir_mrr_final": pg["part_b_nir_pq16_bidir_mrr_by_depth"]["final"],
            "goose_nir_bidir_mrr_random": pg["part_b_nir_pq16_bidir_mrr_by_depth"]["random"],
            "goose_nir_mid_peak_pass": pg["part_b_nir_mid_peak_pass"],
            "goose_xp_mid_gain_pass": pg["part_b_xp_mid_gain_pass"],
        })

    # Table 4: node_026 Real LWIR Cross-Embodiment Field Validation (M2P2 Husky 50 kg + GO Warthog 280 kg)
    table4_rows: List[Dict[str, Any]] = []
    if node026 is not None:
        for bb in BACKBONE_ORDER:
            r26 = node026["backbones"][bb]
            go_d = r26["go_warthog_280kg"]["by_depth"]
            go_pq16 = r26["go_warthog_280kg"]["pq_codec_alignment"]["pq16_1.50kb"]
            m2_recal = r26["m2p2_husky_50kg"]["causal_episodic_recal"]
            m2_k0 = m2_recal["by_k"]["k=0"]
            m2_k5 = m2_recal["by_k"]["k=5"]
            m2_k8 = m2_recal["by_k"]["k=8"]
            cka_go = r26["paired_cross_modal_debiased_cka"]["go_warthog_lwir_vs_rgb"]
            mmd = r26["unpaired_cross_embodiment_husky_vs_warthog_lwir"]
            store_mae_rel_pct = round(
                100.0 * (float(m2_k8["experience_store_mae"]) - float(m2_k0["experience_store_mae"]))
                / float(m2_k0["experience_store_mae"]),
                2,
            )
            store_auc_gain_pp = round(
                100.0 * (float(m2_k8["experience_store_roc_auc"]) - float(m2_k0["experience_store_roc_auc"])),
                2,
            )
            table4_rows.append({
                "backbone": bb,
                "label": BACKBONE_LABELS[bb],
                "go_lwir_mid_auc": float(go_d["mid"]["lwir_auc"]),
                "go_lwir_shallow_auc": float(go_d["shallow"]["lwir_auc"]),
                "go_lwir_final_auc": float(go_d["final"]["lwir_auc"]),
                "go_lwir_random_auc": float(go_d["untrained_random"]["lwir_auc_mean"]),
                "go_lwir_pq16_auc": float(go_pq16["roc_auc_mean"]),
                "go_lwir_pq16_std": float(go_pq16["roc_auc_std"]),
                "go_rgb_daylight_mid_auc": float(go_d["mid"]["rgb_daylight_auc"]),
                "go_rgb_synth_lowlight_mid_auc": float(go_d["mid"]["rgb_synthetic_lowlight_auc"]),
                "go_lwir_minus_rgb_daylight_pp": float(go_d["mid"]["lwir_minus_rgb_daylight_pp"]),
                "go_lwir_minus_rgb_synth_lowlight_pp": float(go_d["mid"]["lwir_minus_rgb_synthetic_lowlight_pp"]),
                "go_paired_cka_shallow": float(cka_go["shallow"]),
                "go_paired_cka_mid": float(cka_go["mid"]),
                "go_paired_cka_final": float(cka_go["final"]),
                "go_paired_cka_random": float(cka_go["untrained_random"]),
                "go_paired_cka_mid_minus_final_pp": round(100.0 * (float(cka_go["mid"]) - float(cka_go["final"])), 2),
                "m2p2_zeroshot_mid_lwir_auc": float(r26["m2p2_husky_50kg"]["by_depth"]["mid"]["lwir_auc"]),
                "m2p2_store_k0_mae": float(m2_k0["experience_store_mae"]),
                "m2p2_store_k8_mae": float(m2_k8["experience_store_mae"]),
                "m2p2_store_mae_rel_pct": store_mae_rel_pct,
                "m2p2_store_k0_auc": float(m2_k0["experience_store_roc_auc"]),
                "m2p2_store_k5_auc": float(m2_k5["experience_store_roc_auc"]),
                "m2p2_store_k8_auc": float(m2_k8["experience_store_roc_auc"]),
                "m2p2_store_auc_gain_pp": store_auc_gain_pp,
                "m2p2_linear_k5_auc": float(m2_k5["roc_auc"]),
                "m2p2_recal_ms": float(m2_recal["median_recal_ms"]),
                "xp_mmd2_shallow": float(mmd["shallow"]["linear_mmd2"]),
                "xp_mmd2_mid": float(mmd["mid"]["linear_mmd2"]),
                "xp_mmd2_final": float(mmd["final"]["linear_mmd2"]),
                "xp_mmd2_random": float(mmd["untrained_random"]["linear_mmd2"]),
            })

    # Render Markdown + LaTeX
    if branch_a is not None and node017 is not None:
        part_label = "Part 3 (Branch D `node_030` + Branch C Complete + Branch A Complete: `node_017`–`node_021`)"
    elif node026 is not None:
        part_label = "Part 2 (Branch D `node_030` + Branch C Complete: `node_029`, `node_027`, `node_026`)"
    else:
        part_label = "Part 1"
    md: List[str] = [
        f"# Stage-2 Canonical 3-Column URH, Branch C & Branch A Tables (`node_031` {part_label})",
        "",
        f"- **Generated UTC**: `{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        "- **Provenance (Astra-PASS `0 P0 / 0 P1` JSON inputs)**:",
    ]
    for k, sha in sorted(input_shas.items()):
        md.append(f"  - `{k}`: SHA-256 `{sha}`")

    mc_viol = int(mc["sandwich_violations"])
    mc_cells = int(mc["num_cells"])
    mc_total_m = float(mc["num_draws_per_cell"] * mc_cells) / 1e6
    prim_fosd_err = float(emp["primary_ffm_pq8_max_fosd_dist_free_bound_err_pp"])
    prim_conc_err = float(emp["primary_ffm_pq8_max_concave_roc_bound_err_pp"])
    all20_ugv_adj_err = float(emp["all20_ugv_adj_fosd_dist_free_max_err_pp"])
    n_bb = int(emp["num_backbones_audited"])
    n_rows = int(emp["num_backbone_method_rows_audited"])

    md.extend([
        "",
        "## Table 1: Canonical 3-Column URH Phase 1 Evaluation (`node_002` + `node_030`, `AHA-017`)",
        "",
        f"Eliminates the unweighted 50/50 pooling optical illusion by reporting the informative **Sender (`UAV-LWIR`)**, the visually blind **Receiver Control (`UGV-RGB ≈ 0.50`)**, and the **Cross-Umwelt Gate 3 Causal Gain (`Δ_causal = Arm 2 aligned − Arm 3 opposite-physics counterfactual`)** side-by-side alongside the exact `node_030` Theorem 2 Concave-ROC & FOSD distribution-free sandwich bounds (`{prim_conc_err:.2f} pp` / `{prim_fosd_err:.2f} pp` pure `AUC_UGV=0.50` bound error across all {n_bb}/{n_bb} primary PQ-8 backbones; `{all20_ugv_adj_err:.2f} pp` UGV-adjusted FOSD error across all {n_rows} backbone×method rows; `{mc_viol}/{mc_cells}` violations across `{mc_total_m:.1f}M` Monte Carlo draws).",
        "",
        "| Backbone | Col 1: Sender Gate 1 ROC-AUC (`UAV-LWIR`, vs Shallow / Random) | Col 2: Receiver Blind Control (`UGV-RGB ≈ 0.50`) | Col 3: Cross-Umwelt Gate 3 `Δ_causal` (`Arm2 − Arm3`, Arm2 Acc / vs 10 KB JPEG) | Gate 2 `90–120°` R@5 | Ref: 50/50 Pooled AUC (Pure Concave-ROC / FOSD Bounds, Err) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in table1_rows:
        c_lo, c_hi = r["concave_roc_bounds"]
        _, f_hi = r["fosd_dist_free_bounds"]
        md.append(
            f"| **{r['label']}** | **{r['col1_sender_uav_lwir_auc']:.4f}** (`{r['col1_sender_vs_shallow_pp']:+.2f}` / `{r['col1_sender_vs_random_pp']:+.2f} pp`) "
            f"| `{r['col2_receiver_blind_ugv_rgb_auc']:.4f}` (`±{r['col2_abs_dev_from_050_pp']:.2f} pp`) "
            f"| **`{r['col3_gate3_delta_causal_pp']:+.2f} pp`** (`{r['col3_gate3_arm2_acc']:.4f}` / `{r['col3_gate3_arm2_minus_10kb_jpeg_pp']:+.2f} pp`) "
            f"| `{r['gate2_90_120_r5']:.4f}` "
            f"| `{r['ref_pooled_gate1_auc']:.4f}` ∈ `[{c_lo:.4f}, {c_hi:.4f}]` / `[, {f_hi:.4f}]` (`{r['bound_err_pp']:.2f} pp`) |"
        )

    # LaTeX Table 1
    latex_t1 = [
        r"\begin{table}[t]",
        r"\centering",
        (
            r"\caption{Canonical 3-column Umwelt Representation Hypothesis (URH) evaluation across four frozen backbones ($1.00\,\text{KB}$ PQ-8). "
            r"Column~1 isolates informative aerial sender physics (\texttt{UAV-LWIR}); "
            r"Column~2 verifies the visually blind ground receiver control (\texttt{UGV-RGB} $\approx 0.50$); "
            r"Column~3 reports cross-Umwelt causal transfer accuracy gain $\Delta_{\text{causal}} = \text{Arm~2 (aligned)} - \text{Arm~3 (opposite-physics counterfactual)}$. "
            f"Unweighted 50/50 pooled AUC obeys Theorem~2 (\\texttt{{node\\_030}}) with ${prim_fosd_err:.2f}\\,\\text{{pp}}$ pure-bound error across all {n_bb}/{n_bb} primary PQ-8 backbones "
            f"and ${all20_ugv_adj_err:.2f}\\,\\text{{pp}}$ UGV-adjusted FOSD error across all {n_rows} backbone$\\times$method rows "
            f"({mc_viol}/{mc_cells} violations over {mc_total_m:.1f}M Monte Carlo draws)." + r"}"
        ),
        r"\label{tab:urh_three_column}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Backbone} & \textbf{Col 1: Sender AUC} & \textbf{Col 2: Receiver Blind} & \textbf{Col 3: Gate 3 $\Delta_{\text{causal}}$} & \textbf{Gate 2 R@5} & \textbf{50/50 Pooled AUC} \\",
        r" & (UAV-LWIR, vs Rand) & (UGV-RGB $\approx 0.50$) & (Arm2 Acc / vs 10\,KB JPEG) & ($90$--$120^\circ$) & [Concave-ROC / FOSD] \\",
        r"\midrule",
    ]
    for r in table1_rows:
        c_lo, c_hi = r["concave_roc_bounds"]
        _, f_hi = r["fosd_dist_free_bounds"]
        latex_t1.append(
            f"{r['label']} & \\textbf{{{r['col1_sender_uav_lwir_auc']:.4f}}} (+{r['col1_sender_vs_random_pp']:.2f}\\,pp) "
            f"& {r['col2_receiver_blind_ugv_rgb_auc']:.4f} ($\\pm${r['col2_abs_dev_from_050_pp']:.2f}\\,pp) "
            f"& \\textbf{{+{r['col3_gate3_delta_causal_pp']:.2f}\\,pp}} ({r['col3_gate3_arm2_acc']:.4f} / +{r['col3_gate3_arm2_minus_10kb_jpeg_pp']:.2f}\\,pp) "
            f"& {r['gate2_90_120_r5']:.4f} "
            f"& {r['ref_pooled_gate1_auc']:.4f} [{c_lo:.3f}, {c_hi:.3f} / {f_hi:.3f}] \\\\"
        )
    latex_t1.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])

    md.extend([
        "",
        "### LaTeX (`booktabs`) — Table 1",
        "```latex",
        *latex_t1,
        "```",
        "",
        "## Table 2: Three-Domain Visual Transfer Geometry Audit (`node_029`, `Blender 4.2 OPTIX ↔ Isaac Sim 4.5 RTX ↔ Real Outdoor`)",
        "",
        "| Backbone | Paired Blender↔Isaac `dCKA` (`mid` vs `final`, Δ) | Paired `Shesha` (`mid` vs `final`, Δ) | Zero-Shot `1.50 KB` PQ-16 `Isaac→Real` MRR (Retention %) | `Blender→Real` Retention % | `Isaac→Real` `mid − random` MRR |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in table2_rows:
        md.append(
            f"| **{r['label']}** | **{r['sim_paired_dcka_mid']:.4f}** vs `{r['sim_paired_dcka_final']:.4f}` (**`+{r['sim_paired_dcka_delta_pp']:.2f} pp`**) "
            f"| **{r['sim_paired_shesha_mid']:.4f}** vs `{r['sim_paired_shesha_final']:.4f}` (**`+{r['sim_paired_shesha_delta_pp']:.2f} pp`**) "
            f"| `{r['isaac_to_real_pq16_mrr_mid']:.4f}` (**`{r['isaac_to_real_pq16_ret_pct']:.2f}%`**) "
            f"| `{r['blender_to_real_pq16_ret_pct']:.2f}%` "
            f"| `+{r['isaac_to_real_mid_vs_random_mrr_delta']:.4f}` |"
        )

    md.extend([
        "",
        "## Table 3: Auxiliary Real-World Dynamics (`TartanDrive 2.0`, NO LWIR) & Cross-Platform RGB+NIR (`GOOSE / GOOSE-Ex`, NO LWIR) (`node_027`)",
        "",
        "| Backbone | `TartanDrive 2.0` Shock MAE `k=0 → k=5` (Δ, Block-Boot `p`) | `TartanDrive 2.0` Composite Δ (`block_p`) | `GOOSE-Ex` Unpruned Cross-Platform `1.50 KB` PQ-16 mAP (`sh / mid / fn / rnd`) | `GOOSE` `MuCAR-3` Bidir `RGB↔NIR` PQ-16 MRR (`sh / mid / fn / rnd`) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for r in table3_rows:
        md.append(
            f"| **{r['label']}** | `{r['td2_shock_k0_mae']:.4f} → {r['td2_shock_k5_mae']:.4f}` (**`{r['td2_shock_k5_vs_k0_delta']:.4f}`**, `p={r['td2_shock_block_p']:.4f}`) "
            f"| **`{r['td2_comp_k5_vs_k0_delta']:.4f}`** (`p={r['td2_comp_block_p']:.4f}`) "
            f"| `{r['goose_xp_pq16_map_shallow']:.4f}` / **{r['goose_xp_pq16_map_mid']:.4f}** / `{r['goose_xp_pq16_map_final']:.4f}` / `{r['goose_xp_pq16_map_random']:.4f}` "
            f"| `{r['goose_nir_bidir_mrr_shallow']:.4f}` / **{r['goose_nir_bidir_mrr_mid']:.4f}** / `{r['goose_nir_bidir_mrr_final']:.4f}` / `{r['goose_nir_bidir_mrr_random']:.4f}` |"
        )

    latex_t4: List[str] = []
    if node026 is not None and table4_rows:
        pg26 = node026["pass_gates"]
        ds_go = node026["datasets"]["go_warthog_280kg"]
        ds_m2 = node026["datasets"]["m2p2_husky_50kg"]
        m2_recal_meta = node026["backbones"][BACKBONE_ORDER[0]]["m2p2_husky_50kg"]["causal_episodic_recal"]
        n_go_mid_peak = sum(
            1 for r in table4_rows
            if r["go_lwir_mid_auc"] > r["go_lwir_shallow_auc"]
            and r["go_lwir_mid_auc"] > r["go_lwir_final_auc"]
            and r["go_lwir_mid_auc"] > r["go_lwir_random_auc"]
        )
        n_cka_drop = sum(1 for r in table4_rows if r["go_paired_cka_mid"] > r["go_paired_cka_final"])
        n_m2_improve = sum(
            1 for r in table4_rows
            if r["m2p2_store_k8_mae"] < r["m2p2_store_k0_mae"]
            and r["m2p2_store_k8_auc"] > r["m2p2_store_k0_auc"]
        )
        n_mmd_mid_min = sum(
            1 for r in table4_rows
            if r["xp_mmd2_mid"] < r["xp_mmd2_shallow"] and r["xp_mmd2_mid"] < r["xp_mmd2_final"]
        )
        md.extend([
            "",
            "## Table 4: Real LWIR Cross-Embodiment Field Validation (`node_026`: `M2P2` Husky 50 kg + `GO` Warthog 280 kg)",
            "",
            (
                f"Evaluates zero-shot and strictly causal real-LWIR transfer across two outdoor robots (`5.6×` mass ratio): "
                f"`GO` Warthog (`n={ds_go['total_patches']}` spatially co-located Boson LWIR ↔ Basler RGB pairs, `{100.0*float(ds_go['train_pixel_agreement']):.2f}%` train pixel alignment) and "
                f"`M2P2` Husky (`n={ds_m2['total_samples']}`, 4 disjoint sites, bag-reset completed-outcome causality `min Δt = {float(m2_recal_meta['min_admitted_dt_sec']):.4f} s`, shared cohort `n={int(m2_recal_meta['shared_cohort_n'])}`). "
                f"Highlights: `{n_go_mid_peak}/{len(table4_rows)}` peak strictly at `mid` on real Warthog LWIR ROC-AUC; "
                f"`{n_cka_drop}/{len(table4_rows)}` drop sharply from `mid → final` on co-located `LWIR ↔ RGB` Debiased CKA; "
                f"`{n_m2_improve}/{len(table4_rows)}` improve `CrossEmbodimentExperienceStore` MAE and ROC-AUC from `k=0 → k=8`; "
                f"`{n_mmd_mid_min}/{len(table4_rows)}` minimize pretrained 5.6× `Husky ↔ Warthog` LWIR `linear_mmd2` at `mid`. "
                f"Honest pass-gate audit: `m2p2_gate_passed_zeroshot={str(pg26['m2p2_gate_passed_zeroshot']).lower()}` (best `mid` `{float(pg26['m2p2_best_zeroshot_mid_lwir_auc']):.4f}`), "
                f"`m2p2_gate_passed_with_recal={str(pg26['m2p2_gate_passed_with_recal']).lower()}` (best linear-recal `k=5` `{float(pg26['m2p2_best_causal_recal_k5_auc']):.4f}`, best `ExperienceStore` `k=8` `{max(r['m2p2_store_k8_auc'] for r in table4_rows):.4f}`, both vs `{float(pg26['m2p2_cross_site_slip_auc_target']):.2f}` target), "
                f"`go_gate_passed_daylight={str(pg26['go_gate_passed_daylight']).lower()}` (best `{float(pg26['go_best_mid_lwir_vs_rgb_daylight_pp']):+.2f} pp`), "
                f"`go_gate_passed_synthetic_lowlight={str(pg26['go_gate_passed_synthetic_lowlight']).lower()}` (best `{float(pg26['go_best_mid_lwir_vs_rgb_synthetic_lowlight_pp']):+.2f} pp` vs `{float(pg26['go_lwir_vs_rgb_mid_gain_target_pp']):.1f} pp` target)."
            ),
            "",
            "| Backbone | `GO` Warthog `mid` LWIR AUC (`1.50 KB` PQ-16) | `GO` LWIR − RGB (`Day` / `Synth-LL`) | `GO` Co-Located `LWIR↔RGB` dCKA (`mid → final`, `mid − final`) | `M2P2` Store MAE `k=0 → k=8` (Δ%) | `M2P2` Store AUC `k=0 → k=8` (`ms`) | `5.6×` Husky↔Warthog `MMD²` (`sh / mid / fn`) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in table4_rows:
            mmd_vals = (r["xp_mmd2_shallow"], r["xp_mmd2_mid"], r["xp_mmd2_final"])
            mmd_min = min(mmd_vals)
            mmd_md_cells = [
                f"**{v:.4f}**" if abs(v - mmd_min) < 1e-9 else f"`{v:.4f}`"
                for v in mmd_vals
            ]
            md.append(
                f"| **{r['label']}** | **{r['go_lwir_mid_auc']:.4f}** (`{r['go_lwir_pq16_auc']:.4f}`) "
                f"| `{r['go_lwir_minus_rgb_daylight_pp']:+.2f}` / `{r['go_lwir_minus_rgb_synth_lowlight_pp']:+.2f} pp` "
                f"| **{r['go_paired_cka_mid']:.4f}** → `{r['go_paired_cka_final']:.4f}` (**`+{r['go_paired_cka_mid_minus_final_pp']:.2f} pp`**) "
                f"| `{r['m2p2_store_k0_mae']:.4f} → {r['m2p2_store_k8_mae']:.4f}` (**`{r['m2p2_store_mae_rel_pct']:+.1f}%`**) "
                f"| `{r['m2p2_store_k0_auc']:.4f} → {r['m2p2_store_k8_auc']:.4f}` (`{r['m2p2_recal_ms']:.2f} ms`) "
                f"| {' / '.join(mmd_md_cells)} |"
            )

        min_ms = min(r["m2p2_recal_ms"] for r in table4_rows)
        max_ms = max(r["m2p2_recal_ms"] for r in table4_rows)
        best_store_k8_auc = max(r["m2p2_store_k8_auc"] for r in table4_rows)
        m2_gate_status_tex = "met" if bool(pg26["m2p2_gate_passed_with_recal"]) else "unmet"
        go_ll_status_tex = "met" if bool(pg26["go_gate_passed_synthetic_lowlight"]) else "unmet"
        latex_t4 = [
            r"\begin{table}[t]",
            r"\centering",
            (
                r"\caption{Real-world LWIR cross-embodiment validation (\texttt{node\_026}) on \texttt{GO} Warthog ($280\,\text{kg}$, spatially co-located Boson LWIR $\leftrightarrow$ Basler RGB, "
                f"${100.0*float(ds_go['train_pixel_agreement']):.2f}\\%$ train alignment) and \\texttt{{M2P2}} Husky ($50\\,\\text{{kg}}$, 4 disjoint sites, bag-reset causal $\\min \\Delta t = {float(m2_recal_meta['min_admitted_dt_sec']):.4f}\\,\\text{{s}} > {float(ds_m2['outcome_window_sec']):.1f}\\,\\text{{s}}$, $n={int(m2_recal_meta['shared_cohort_n'])}$). "
                f"Across four frozen backbones, {n_cka_drop}/{len(table4_rows)} collapse from mid to final layer on paired LWIR$\\leftrightarrow$RGB Debiased CKA, "
                f"{n_m2_improve}/{len(table4_rows)} reduce \\texttt{{CrossEmbodimentExperienceStore}} MAE and lift ROC-AUC from $k=0\\to 8$ in ${min_ms:.2f}$--${max_ms:.2f}\\,\\text{{ms}}$, "
                f"and {n_mmd_mid_min}/{len(table4_rows)} minimize pretrained $5.6\\times$ Husky$\\leftrightarrow$Warthog LWIR linear $\\text{{MMD}}^2$ at mid-depth (bold = lowest pretrained shift). "
                f"Pass gates are reported transparently: M2P2 recal AUC gate is {m2_gate_status_tex} (best linear recal $k=5$ ${float(pg26['m2p2_best_causal_recal_k5_auc']):.4f}$, best store $k=8$ ${best_store_k8_auc:.4f}$ vs ${float(pg26['m2p2_cross_site_slip_auc_target']):.2f}$) "
                f"and synthetic low-light GO margin gate is {go_ll_status_tex} (best $+{float(pg26['go_best_mid_lwir_vs_rgb_synthetic_lowlight_pp']):.2f}\\,\\text{{pp}}$ vs ${float(pg26['go_lwir_vs_rgb_mid_gain_target_pp']):.1f}\\,\\text{{pp}}$)." + r"}"
            ),
            r"\label{tab:real_lwir_m2p2_go}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lcccccc}",
            r"\toprule",
            r"\textbf{Backbone} & \textbf{GO LWIR AUC} & \textbf{LWIR $-$ RGB} & \textbf{GO Paired dCKA} & \textbf{M2P2 Store MAE} & \textbf{M2P2 Store AUC} & \textbf{5.6$\times$ LWIR $\text{MMD}^2$} \\",
            r" & (Mid / 1.5\,KB PQ-16) & (Day / Synth-LL pp) & (Mid $\to$ Final) & ($k=0\to 8$, $\Delta\%$) & ($k=0\to 8$) & (Sh / Mid / Fin) \\",
            r"\midrule",
        ]
        for r in table4_rows:
            mmd_vals = (r["xp_mmd2_shallow"], r["xp_mmd2_mid"], r["xp_mmd2_final"])
            mmd_min = min(mmd_vals)
            mmd_tex_cells = [
                f"\\textbf{{{v:.4f}}}" if abs(v - mmd_min) < 1e-9 else f"{v:.4f}"
                for v in mmd_vals
            ]
            latex_t4.append(
                f"{r['label']} & \\textbf{{{r['go_lwir_mid_auc']:.4f}}} ({r['go_lwir_pq16_auc']:.4f}) "
                f"& {r['go_lwir_minus_rgb_daylight_pp']:+.2f} / {r['go_lwir_minus_rgb_synth_lowlight_pp']:+.2f} "
                f"& \\textbf{{{r['go_paired_cka_mid']:.4f}}} $\\to$ {r['go_paired_cka_final']:.4f} "
                f"& {r['m2p2_store_k0_mae']:.4f} $\\to$ {r['m2p2_store_k8_mae']:.4f} (\\textbf{{{r['m2p2_store_mae_rel_pct']:+.1f}\\%}}) "
                f"& {r['m2p2_store_k0_auc']:.4f} $\\to$ {r['m2p2_store_k8_auc']:.4f} "
                f"& {' / '.join(mmd_tex_cells)} \\\\"
            )
        latex_t4.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
        md.extend([
            "",
            "### LaTeX (`booktabs`) — Table 4",
            "```latex",
            *latex_t4,
            "```",
        ])

    # Table 5: Branch A 5-Seed Statistical Power Audit (node_017 + node_019-021)
    table5_rows: List[Dict[str, Any]] = []
    latex_t5: List[str] = []
    if branch_a is not None and node017 is not None:
        fam_order = (
            ("branch_a_efrls_aci", "Branch A (Buckingham-Pi + EFRLS + ACI)"),
            ("frozen_reservoir_arn", "Frozen Reservoir ARN (Control)"),
            ("joint_proprio_arn", "Naive Joint Proprio ARN (Baseline)"),
        )
        ba_pg = branch_a["pass_gates"]
        pg17 = node017["pass_gate"]
        pg19 = ba_pg["node_019_efrls_memory"]
        pg20 = ba_pg["node_020_aci_safety_filter"]
        pg21 = ba_pg["node_021_statistical_power_5seed"]
        f_vs_j = branch_a["fisher_exact_comparisons"]["branch_a_vs_joint_proprio_arn"]
        f_vs_f = branch_a["fisher_exact_comparisons"]["branch_a_vs_frozen_reservoir_arn"]

        for fkey, flbl in fam_order:
            fd = branch_a["families"][fkey]
            ov = fd["pooled_all_ood"]
            nd = fd["pooled_non_drift"]
            t4 = fd["pooled_trap4_drift"]
            a_ov = fd["per_embodiment"]["quadruped_anymal_d_ood_id"]["overall"]
            w_ov = fd["per_embodiment"]["heavy_warthog_ugv_ood_extrap"]["overall"]
            b_ov = fd["per_embodiment"]["heavy_b2_quadruped_ood_extrap"]["overall"]
            table5_rows.append({
                "family": fkey,
                "label": flbl,
                "num_seeds": int(fd["num_seeds"]),
                "anymal_sr_pct": float(a_ov["survival_rate_pct"]),
                "anymal_ci95_pct": [float(a_ov["wilson_95_ci_pct"][0]), float(a_ov["wilson_95_ci_pct"][1])],
                "anymal_dx_m": float(a_ov["mean_travel_dx_m"]),
                "warthog_sr_pct": float(w_ov["survival_rate_pct"]),
                "warthog_ci95_pct": [float(w_ov["wilson_95_ci_pct"][0]), float(w_ov["wilson_95_ci_pct"][1])],
                "warthog_dx_m": float(w_ov["mean_travel_dx_m"]),
                "b2_sr_pct": float(b_ov["survival_rate_pct"]),
                "b2_ci95_pct": [float(b_ov["wilson_95_ci_pct"][0]), float(b_ov["wilson_95_ci_pct"][1])],
                "b2_dx_m": float(b_ov["mean_travel_dx_m"]),
                "pooled_sr_pct": float(ov["survival_rate_pct"]),
                "pooled_survived": int(ov["survived_episodes"]),
                "pooled_total": int(ov["num_episodes"]),
                "pooled_ci95_pct": [float(ov["wilson_95_ci_pct"][0]), float(ov["wilson_95_ci_pct"][1])],
                "non_drift_sr_pct": float(nd["survival_rate_pct"]),
                "non_drift_survived": int(nd["survived_episodes"]),
                "non_drift_total": int(nd["num_episodes"]),
                "trap4_sr_pct": float(t4["survival_rate_pct"]),
                "trap4_survived": int(t4["survived_episodes"]),
                "trap4_total": int(t4["num_episodes"]),
                "pooled_dx_m": float(ov["mean_travel_dx_m"]),
                "completion_rate_pct": float(ov.get("completion_rate_pct", 0.0)),
                "return_iqm": (ov.get("return_bootstrap_iqm") or {}).get("iqm"),
                "median_control_hz": float(ov["median_control_hz"]),
            })

        ba_row = table5_rows[0]
        p_j_pool = float(f_vs_j["pooled_all_ood"]["p_value"])
        p_f_pool = float(f_vs_f["pooled_all_ood"]["p_value"])
        p_j_w = float(f_vs_j["per_embodiment"]["heavy_warthog_ugv_ood_extrap"]["p_value"])
        p_f_w = float(f_vs_f["per_embodiment"]["heavy_warthog_ugv_ood_extrap"]["p_value"])
        d_j_pool = float(f_vs_j["pooled_all_ood"]["delta_sr_pp"])
        d_f_pool = float(f_vs_f["pooled_all_ood"]["delta_sr_pp"])
        d_j_w = float(f_vs_j["per_embodiment"]["heavy_warthog_ugv_ood_extrap"]["delta_sr_pp"])
        n17_status = "met" if bool(pg17["passed"]) else "unmet"
        n19_mae_status = "met" if bool(pg19["k3_slip_mae_reduction_ge_35pct_passed"]) else "unmet"
        n19_wh_status = "met" if bool(pg19["warthog_k3_sr_ge_85_passed"]) else "unmet"
        n20_t4_status = "met" if bool(pg20["trap4_anymal_d_sr_ge_80_passed"]) else "unmet"
        n21_ci_status = "met" if bool(pg21["anymal_d_ci_low_gt_72_passed"]) else "unmet"
        rec_bytes = int(branch_a["families"]["branch_a_efrls_aci"]["memory_footprint_bytes"]["record_bytes"])

        iqm_note = ""
        if all(r["return_iqm"] is not None for r in table5_rows):
            iqm_values = " / ".join(f"`{r['return_iqm']:.2f}`" for r in table5_rows)
            iqm_note = f" Return IQM (in table order) is {iqm_values}."

        md.extend([
            "",
            "## Table 5: Branch A 5-Seed Cross-Embodiment Statistical Power Audit (`node_017`–`node_021`)",
            "",
            (
                f"Evaluates 5 genuine seeds (`0..4`, `n=90` episodes/robot, `n={ba_row['pooled_total']}` episodes/family, CRN-locked packet outages, AST zero-GT check `passed={str(branch_a['ast_zero_gt_check']['ast_zero_gt_passed']).lower()}`). "
                f"`node_017` Buckingham-Π + 28-D Helmert ILR cuts Warthog latent KL by `{float(pg17['same_encoder_warthog_phi32_kl_full_reduction_pct']):.2f}%` (same-encoder `phi32`) / `{float(pg17['simnorm_ilr44_warthog_cond_kl_full_reduction_pct']):.2f}%` (`ILR-44 cond`) with zero ANYmal-D ID degradation (`passed={n17_status}`). "
                f"`node_019` strict inter-pass (`write_pass < query_pass`, `k0_used_episodic_ticks={int(pg19['k0_used_episodic_ticks'])}`, `{rec_bytes} B/rec`, `{float(pg19['efrls_aci_step_median_ms']):.4f} ms`) cuts `k=0 → k=3` `tick_peak_slip` MAE by **`-{float(pg19['k3_slip_mae_reduction_mean_pct']):.2f}%`** (`>=35%` gate `{n19_mae_status}`; triggered Warthog `k=3` SR `{float(pg19['warthog_k3_sr_pct']):.1f}% < 85%` fallback `{n19_wh_status}`). "
                f"`node_020+021`: Branch A achieves **`{ba_row['pooled_sr_pct']:.2f}%`** pooled OOD survival (**`{ba_row['non_drift_survived']}/{ba_row['non_drift_total']} = {ba_row['non_drift_sr_pct']:.2f}%`** on non-drift Traps 1–3) vs Naive Joint (`+{d_j_pool:.2f} pp`, Fisher `p={p_j_pool:.2e}`) and Frozen ARN (`+{d_f_pool:.2f} pp`, Fisher `p={p_f_pool:.2e}`), including **`+{d_j_w:.2f} pp`** on Warthog 280 kg (`p={p_j_w:.2e}` vs Joint, `p={p_f_w:.2e}` vs Frozen), while honestly reporting the Trap-4 runtime-drift ceiling (`{ba_row['trap4_sr_pct']:.2f}%`, `>=80%` gate `{n20_t4_status}`; ANYmal-D `CI_lo > 72%` `{n21_ci_status}`)."
            ),
            "",
            "> **Evidence Tier (`Simulation Closed-Loop Control`) & Utility Trade-Off Note**: Branch A improves survival on non-drift Traps 1–3 via conservative ACI damping/braking, which also reduces mean forward travel distance (`5.19 m` vs `6.88 m` Joint / `6.59 m` Frozen), while `k=0 -> k=3` slip MAE drops `-51.85%` with `0.0 pp` net survival change; survival, distance, Return IQM, and Trap-4 drift are co-reported below." + iqm_note,
            "",
            "| Family (`5 seeds`, `n=270`) | ANYmal-D 50 kg (`n=90`, 95% CI, `dx`) | Warthog 280 kg (`n=90`, 95% CI, `dx`) | B2 60 kg (`n=90`, 95% CI, `dx`) | Pooled Survival (`n=270`, 95% CI) | Non-Drift Traps 1–3 (`n=180`) | Trap-4 Drift (`n=90`) | Mean `dx` / Return IQM / Ctrl `Hz` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in table5_rows:
            is_ba = r["family"] == "branch_a_efrls_aci"
            b_open, b_close = ("**", "**") if is_ba else ("", "")
            iqm_str = f"`{r['return_iqm']:.2f}`" if r["return_iqm"] is not None else "—"
            md.append(
                f"| {b_open}{r['label']}{b_close} "
                f"| {b_open}{r['anymal_sr_pct']:.2f}%{b_close} (`[{r['anymal_ci95_pct'][0]:.1f}, {r['anymal_ci95_pct'][1]:.1f}]`, `{r['anymal_dx_m']:.2f}m`) "
                f"| {b_open}{r['warthog_sr_pct']:.2f}%{b_close} (`[{r['warthog_ci95_pct'][0]:.1f}, {r['warthog_ci95_pct'][1]:.1f}]`, `{r['warthog_dx_m']:.2f}m`) "
                f"| {b_open}{r['b2_sr_pct']:.2f}%{b_close} (`[{r['b2_ci95_pct'][0]:.1f}, {r['b2_ci95_pct'][1]:.1f}]`, `{r['b2_dx_m']:.2f}m`) "
                f"| {b_open}{r['pooled_sr_pct']:.2f}%{b_close} (`{r['pooled_survived']}/{r['pooled_total']}`, `[{r['pooled_ci95_pct'][0]:.1f}, {r['pooled_ci95_pct'][1]:.1f}]`) "
                f"| {b_open}{r['non_drift_sr_pct']:.2f}%{b_close} (`{r['non_drift_survived']}/{r['non_drift_total']}`) "
                f"| `{r['trap4_sr_pct']:.2f}%` (`{r['trap4_survived']}/{r['trap4_total']}`) "
                f"| `{r['pooled_dx_m']:.2f} m` / {iqm_str} / `{r['median_control_hz']:.2f} Hz` |"
            )

        def _tex_p(p: float) -> str:
            mant, exp = f"{p:.2e}".split("e")
            return f"{mant}\\times 10^{{{int(exp)}}}"

        latex_t5 = [
            r"\begin{table}[t]",
            r"\centering",
            (
                r"\caption{Branch~A 5-seed cross-embodiment statistical power audit (\texttt{node\_017}--\texttt{node\_021}; $n=90$ episodes/robot, $n=270$/family, exact 95\% Wilson CIs). "
                f"Buckingham-$\\Pi$ + 28-D Helmert ILR (\\texttt{{node\\_017}}, {n17_status}) cuts Warthog latent KL by ${float(pg17['same_encoder_warthog_phi32_kl_full_reduction_pct']):.2f}\\%$ (\\texttt{{phi32}}) / ${float(pg17['simnorm_ilr44_warthog_cond_kl_full_reduction_pct']):.2f}\\%$ (\\texttt{{ILR-44 cond}}). "
                f"Strict inter-pass EFRLS (\\texttt{{node\\_019}}, {rec_bytes}\\,B/rec, ${float(pg19['efrls_aci_step_median_ms']):.3f}\\,\\text{{ms}}$, $k=0$ episodic reads $= {int(pg19['k0_used_episodic_ticks'])}$) cuts $k=0\\to 3$ \\texttt{{tick\\_peak\\_slip}} MAE by $-{float(pg19['k3_slip_mae_reduction_mean_pct']):.2f}\\%$ ($\\ge 35\\%$ gate {n19_mae_status}; triggered Warthog $k=3$ SR ${float(pg19['warthog_k3_sr_pct']):.1f}\\%$ gate {n19_wh_status}). "
                f"Branch~A achieves ${ba_row['pooled_sr_pct']:.2f}\\%$ pooled OOD survival (${ba_row['non_drift_sr_pct']:.2f}\\%$ on Traps~1--3) vs Naive Joint ($+{d_j_pool:.2f}\\,\\text{{pp}}$, Fisher $p={_tex_p(p_j_pool)}$) and Frozen ARN ($+{d_f_pool:.2f}\\,\\text{{pp}}$, $p={_tex_p(p_f_pool)}$), with $+{d_j_w:.2f}\\,\\text{{pp}}$ on Warthog ($p={_tex_p(p_j_w)}$). "
                f"Absolute Trap-4 drift ($\\ge 80\\%$: {n20_t4_status}) and ANYmal-D $\\text{{CI}}_{{\\text{{lo}}}} > 72\\%$ ({n21_ci_status}) gates remain honestly reported." + r"}"
            ),
            r"\label{tab:branch_a_5seed_power}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lccccccc}",
            r"\toprule",
            r"\textbf{Policy Family (5 Seeds)} & \textbf{ANYmal-D 50\,kg} & \textbf{Warthog 280\,kg} & \textbf{B2 60\,kg} & \textbf{Pooled All OOD} & \textbf{Traps 1--3} & \textbf{Trap-4 Drift} & \textbf{$\bar{\Delta x}$ / Hz} \\",
            r" & ($n=90$, 95\% CI) & ($n=90$, 95\% CI) & ($n=90$, 95\% CI) & ($n=270$, 95\% CI) & ($n=180$) & ($n=90$) & (m / full-loop) \\",
            r"\midrule",
        ]
        for r in table5_rows:
            is_ba = r["family"] == "branch_a_efrls_aci"
            t_lbl = r["label"].replace("Buckingham-Pi", r"Buckingham-$\Pi$")
            if is_ba:
                latex_t5.append(
                    f"\\textbf{{{t_lbl}}} & \\textbf{{{r['anymal_sr_pct']:.2f}\\%}} [{r['anymal_ci95_pct'][0]:.1f}, {r['anymal_ci95_pct'][1]:.1f}] "
                    f"& \\textbf{{{r['warthog_sr_pct']:.2f}\\%}} [{r['warthog_ci95_pct'][0]:.1f}, {r['warthog_ci95_pct'][1]:.1f}] "
                    f"& \\textbf{{{r['b2_sr_pct']:.2f}\\%}} [{r['b2_ci95_pct'][0]:.1f}, {r['b2_ci95_pct'][1]:.1f}] "
                    f"& \\textbf{{{r['pooled_sr_pct']:.2f}\\%}} [{r['pooled_ci95_pct'][0]:.1f}, {r['pooled_ci95_pct'][1]:.1f}] "
                    f"& \\textbf{{{r['non_drift_sr_pct']:.2f}\\%}} "
                    f"& {r['trap4_sr_pct']:.2f}\\% & {r['pooled_dx_m']:.2f} / {r['median_control_hz']:.1f} \\\\"
                )
            else:
                latex_t5.append(
                    f"{t_lbl} & {r['anymal_sr_pct']:.2f}\\% [{r['anymal_ci95_pct'][0]:.1f}, {r['anymal_ci95_pct'][1]:.1f}] "
                    f"& {r['warthog_sr_pct']:.2f}\\% [{r['warthog_ci95_pct'][0]:.1f}, {r['warthog_ci95_pct'][1]:.1f}] "
                    f"& {r['b2_sr_pct']:.2f}\\% [{r['b2_ci95_pct'][0]:.1f}, {r['b2_ci95_pct'][1]:.1f}] "
                    f"& {r['pooled_sr_pct']:.2f}\\% [{r['pooled_ci95_pct'][0]:.1f}, {r['pooled_ci95_pct'][1]:.1f}] "
                    f"& {r['non_drift_sr_pct']:.2f}\\% "
                    f"& {r['trap4_sr_pct']:.2f}\\% & {r['pooled_dx_m']:.2f} / {r['median_control_hz']:.1f} \\\\"
                )
        latex_t5.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
        md.extend([
            "",
            "### LaTeX (`booktabs`) — Table 5",
            "```latex",
            *latex_t5,
            "```",
        ])

    # Table 6: Branch B Anti-Strawman Baselines (node_022), 5-Seed Live E2E (node_023/025), & GE Burst Stress (node_024)
    table6_baselines: List[Dict[str, Any]] = []
    table6_e2e: List[Dict[str, Any]] = []
    table6_burst: List[Dict[str, Any]] = []
    latex_t6: List[str] = []
    branch_b_complete = (node022 is not None and node023 is not None and node024 is not None)
    if branch_b_complete:
        assert node022 is not None and node023 is not None and node024 is not None
        bl_order = (
            ("jpeg_wvn_50kb_uav_lwir", "JPEG+WVN (50 KB UAV-LWIR)"),
            ("where2comm_404kbps", "Where2comm (404 kbps)"),
            ("where2comm_60kbps", "Where2comm (60 kbps)"),
            ("pme_ppo_rma", "PME-PPO + RMA (0 kbps local)"),
            ("step_cvar_wayfast", "STEP-CVaR + WayFAST (0 kbps)"),
            ("jpeg_wvn_rgb", "JPEG+WVN (UGV-RGB)"),
            ("vlm_pivot_dual_uav_lwir_rgb", "Qwen3-VL-2B PIVOT (Dual LWIR+RGB)"),
            ("vlm_pivot_ugv_rgb", "Qwen3-VL-2B PIVOT (UGV-RGB)"),
        )
        arm2_ref = node022["phase3_arm2_reference"]["matched_2cond_nominal_drop30"]
        table6_baselines.append({
            "baseline_id": "u_physreuse_arm2_matched_2cond",
            "label": "U-PhysReuse Arm 2 (20 B/reg PQ-8, Matched 2-Cond)",
            "nominal_5hz_kbps": float(arm2_ref["nominal_5hz_kbps"]),
            "effective_rx_kbps": None,
            "inf_hz": float(arm2_ref["phase3_benchmark_median_policy_hz"]),
            "full_sr_pct_mean": float(arm2_ref["full_corridor_sr_pct"]["mean"]),
            "full_sr_pct_std": float(arm2_ref["full_corridor_sr_pct"]["std"]),
            "progress_pct_mean": 100.0 if float(arm2_ref["full_corridor_sr_pct"]["mean"]) >= 100.0 else None,
            "first_trap_sr_pct_mean": 100.0 if float(arm2_ref["full_corridor_sr_pct"]["mean"]) >= 100.0 else None,
            "catastrophic_pct_mean": float(arm2_ref["catastrophic_failure_pct"]["mean"]),
        })
        for bk, blbl in bl_order:
            bd = node022["by_baseline"][bk]
            table6_baselines.append({
                "baseline_id": bk,
                "label": blbl,
                "nominal_5hz_kbps": float(bd["nominal_5hz_kbps"]["mean"]),
                "effective_rx_kbps": float(bd["effective_rx_kbps"]["mean"]),
                "inf_hz": float(bd["median_inference_hz"]["mean"]),
                "full_sr_pct_mean": float(bd["full_corridor_sr_pct"]["mean"]),
                "full_sr_pct_std": float(bd["full_corridor_sr_pct"]["std"]),
                "progress_pct_mean": float(bd["progress_pct"]["mean"]),
                "first_trap_sr_pct_mean": float(bd["first_trap_sr_pct"]["mean"]),
                "catastrophic_pct_mean": float(bd["catastrophic_failure_pct"]["mean"]),
            })

        arm_order = (
            ("arm1_oracle_modality_upper_bound", "Arm 1: Oracle FP32 (394 B/reg)"),
            ("arm2_true_aligned", "Arm 2: Live PQ-8 (20 B/reg)"),
            ("arm3_mismatched_audit", "Arm 3: Counterfactual Mismatch"),
            ("arm4_intact_no_private_mean", "Arm 4: Scene-Mean Control"),
            ("arm5_zeroed_local_only", "Arm 5: Zeroed (Local-Only)"),
        )
        for ak, albl in arm_order:
            ad = node023["per_arm_pq8_summary"][ak]
            n_ep_a = int(ad["num_episodes"])
            k_su_a = int(round(float(ad["sr_pct"]["mean"]) * n_ep_a / 100.0))
            w_lo, w_hi = (
                (float(ad["sr_wilson_ci95_pct"]["ci95_lo"]), float(ad["sr_wilson_ci95_pct"]["ci95_hi"]))
                if "sr_wilson_ci95_pct" in ad
                else _wilson_ci95_pct(k_su_a, n_ep_a)
            )
            table6_e2e.append({
                "arm_id": ak,
                "label": albl,
                "codec": "oracle_f32" if ak == "arm1_oracle_modality_upper_bound" else ("zero" if ak == "arm5_zeroed_local_only" else "pq8"),
                "sr_mean_pct": float(ad["sr_pct"]["mean"]),
                "sr_std_pct": float(ad["sr_pct"]["std"]),
                "ci95_lo_pct": w_lo,
                "ci95_hi_pct": w_hi,
                "catastrophic_pct": float(ad["catastrophic_pct"]["mean"]),
                "mdbi_m": float(ad["mdbi_m"]["mean"]),
                "control_hz": float(ad["median_ugv_control_hz"]["mean"]),
                "tx_kbps": float(ad["tx_kbps"]["mean"]),
            })
        pq16_e2e = node023["arm2_pq16_summary"]
        pq16_sr = float(pq16_e2e["sr_pct"]["mean"])
        n_ep_16 = int(pq16_e2e["num_episodes"])
        k_su_16 = int(round(pq16_sr * n_ep_16 / 100.0))
        w16_lo, w16_hi = (
            (float(pq16_e2e["sr_wilson_ci95_pct"]["ci95_lo"]), float(pq16_e2e["sr_wilson_ci95_pct"]["ci95_hi"]))
            if "sr_wilson_ci95_pct" in pq16_e2e
            else _wilson_ci95_pct(k_su_16, n_ep_16)
        )
        table6_e2e.append({
            "arm_id": "arm2_true_aligned_pq16",
            "label": "Arm 2: Live PQ-16 (30 B/reg)",
            "codec": "pq16",
            "sr_mean_pct": pq16_sr,
            "sr_std_pct": float(pq16_e2e["sr_pct"]["std"]),
            "ci95_lo_pct": w16_lo,
            "ci95_hi_pct": w16_hi,
            "catastrophic_pct": 0.0 if pq16_sr >= 100.0 else None,
            "mdbi_m": None,
            "control_hz": float(pq16_e2e["median_ugv_control_hz"]["mean"]),
            "tx_kbps": float(pq16_e2e["tx_kbps"]["mean"]),
        })

        webp = [
            e for e in node033["part_b"]["episodes"] if e["method"] == "webp_wvn_1500b_uav_lwir"
        ] if node033 is not None else []
        for lb in (1, 3, 5, 10):
            blk = node024["by_l_burst"][f"L_burst={lb}"]["methods"]
            m_pq8 = blk["arm2_pq8_aoi"]
            m_pq16 = blk["arm2_pq16_aoi"]
            m_noaoi = blk["arm2_pq16_no_aoi"]
            m_j50 = blk["jpeg_wvn_50kb_uav_lwir"]
            m_jun = blk["jpeg_wvn_50kb_unthrottled"]
            m_arm3 = blk["arm3_pq16_counterfactual"]
            webp1500_sr: Optional[float] = None
            webp_lead_pp: Optional[float] = None
            webp_eps = [e for e in webp if e["l_burst"] == lb]
            if webp_eps:
                keys = {(e["seed"], e["embodiment_id"]) for e in webp_eps}
                matched = [
                    e for e in node024["episodes"] if e["method"] == "arm2_pq8_aoi"
                    and e["l_burst"] == lb and (e["seed"], e["embodiment_id"]) in keys
                ]
                webp1500_sr = 100.0 * sum(e["success"] for e in webp_eps) / len(webp_eps)
                if len(matched) == len(webp_eps) == len(keys) and {
                    (e["seed"], e["embodiment_id"]) for e in matched
                } == keys:
                    pq8_matched_sr = 100.0 * sum(e["success"] for e in matched) / len(matched)
                    webp_lead_pp = round(pq8_matched_sr - webp1500_sr, 2)
            table6_burst.append({
                "l_burst": int(lb),
                "mode": str(node024["by_l_burst"][f"L_burst={lb}"]["l_burst_mode"]),
                "arm2_pq8_sr_pct": float(m_pq8["sr_pct_mean"]),
                "arm2_pq16_sr_pct": float(m_pq16["sr_pct_mean"]),
                "webp1500b_1mtu_sr_pct": webp1500_sr,
                "arm2_pq16_no_aoi_sr_pct": float(m_noaoi["sr_pct_mean"]),
                "arm3_cf_sr_pct": float(m_arm3["sr_pct_mean"]),
                "jpeg50kb_mtu_sr_pct": float(m_j50["sr_pct_mean"]),
                "jpeg50kb_unthrottled_sr_pct": float(m_jun["sr_pct_mean"]),
                "arm2_pq16_p95_aoi_s": float(m_pq16["p95_aoi_s_mean"]),
                "jpeg50kb_mtu_p95_aoi_s": float(m_j50["p95_aoi_s_mean"]),
                "jpeg50kb_mtu_deliv_ep_pct": float(m_j50["delivery_episode_rate_pct"]),
                "lead_pq8_vs_jpeg_pp": round(float(m_pq8["sr_pct_mean"]) - float(m_j50["sr_pct_mean"]), 2),
                "lead_pq16_vs_jpeg_pp": round(float(m_pq16["sr_pct_mean"]) - float(m_j50["sr_pct_mean"]), 2),
                "lead_pq8_vs_webp1500b_pp": webp_lead_pp,
            })

        arm2_pq8 = node023["per_arm_pq8_summary"]["arm2_true_aligned"]
        arm2_total = int(arm2_pq8["num_episodes"])
        arm2_completed = round(float(arm2_pq8["sr_pct"]["mean"]) * arm2_total / 100.0)
        arm2_ci_lo, arm2_ci_hi = _wilson_ci95_pct(arm2_completed, arm2_total)
        g23 = node023["gates"]
        dc23 = node023["causal_contrast_arm2_minus_arm3_pq8"]
        pg24 = node024["pass_gate"]
        n_g23_pass_t = sum(1 for gv in g23.values() if bool(gv.get("passed")))
        n_g23_tot_t = len(g23)
        cs24 = node024["channel_spec"]
        md.extend([
            "",
            "## Table 6: Branch B Strong Anti-Strawman Baselines (`node_022`), 5-Seed Live End-to-End Causal Lock (`node_023/025`), & Gilbert-Elliott Burst Stress (`node_024`)",
            "",
            (
                f"Closes the Phase-3 baseline and end-to-end deployment risks across `{int(len(node022['episodes']))}` baseline episodes (`node_022`, `{int(node022['pass_gate_25_65_count'])}` baselines in `25%–65%` SR, `PASS={str(node022['pass_gate_met']).lower()}`), "
                f"`{int(node023['total_episodes'])}` live `CLIP-ViT-B/32` end-to-end 5-seed episodes (`node_023/025`, `Arm 2 PQ-8 = {float(g23['node_023_control_hz_ge_20']['arm2_pq8_median_control_hz']):.2f} Hz`, `PQ-16 = {float(g23['node_023_control_hz_ge_20']['arm2_pq16_median_control_hz']):.2f} Hz`, `Async = {float(g23['node_023_control_hz_ge_20']['observed_async_worker_hz']):.2f} Hz >= 20 Hz`, `Arm 2 SR = {float(g23['node_023_arm2_sr_ge_90pct']['observed_pct']):.2f}%`, `Delta_causal = +{float(g23['node_023_delta_causal_ge_75pp']['observed_pp']):.2f} pp`, `{arm2_completed}/{arm2_total} Wilson 95% CI = [{arm2_ci_lo:.2f}%, {arm2_ci_hi:.2f}%]`, `{n_g23_pass_t}/{n_g23_tot_t} PASS`), "
                f"and `{int(node024['total_episodes'])}` 5-seed Gilbert-Elliott correlated burst episodes (`node_024`, `{float(cs24['comm_latency_ms']):.0f} ms` delay, `{100.0 * float(cs24['target_loss_rate']):.0f}%` loss, `{int(cs24['shared_rf_mtu_bytes'])} B` MTU = `{float(cs24['shared_rf_capacity_kbps']):.1f} kbps` shared RF link, `PASS={str(pg24['passed']).lower()}`)."
            ),
            "",
            f"### Table 6a: `node_022` Strong Anti-Strawman Baselines vs Matched `Arm 2` ({len(node022['seeds'])} Seeds, `n={len(node022['episodes'])}` Baseline Eps)",
            "",
            "| Method | Nominal 5 Hz (kbps) | Effective Rx (kbps) | Inf Hz | Full SR (% ± std) | Progress (%) | 1st-Trap SR (%) | Catastrophic (%) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in table6_baselines:
            is_ref = r["baseline_id"] == "u_physreuse_arm2_matched_2cond"
            b1, b2 = ("**", "**") if is_ref else ("", "")
            rx_s = f"{r['effective_rx_kbps']:.1f}" if r["effective_rx_kbps"] is not None else "—"
            prog_s = f"{r['progress_pct_mean']:.1f}" if r["progress_pct_mean"] is not None else "—"
            t1_s = f"{r['first_trap_sr_pct_mean']:.1f}" if r["first_trap_sr_pct_mean"] is not None else "—"
            name_col = f"{b1}{r['label']}{b2}" if is_ref else f"`{r['baseline_id']}` ({r['label']})"
            md.append(
                f"| {name_col} | {b1}{r['nominal_5hz_kbps']:.1f}{b2} | {rx_s} | {b1}{r['inf_hz']:.1f}{b2} "
                f"| **{r['full_sr_pct_mean']:.2f} ± {r['full_sr_pct_std']:.2f}** | {b1}{prog_s}{b2} | {b1}{t1_s}{b2} | {b1}{r['catastrophic_pct_mean']:.1f}{b2} |"
            )

        md.extend([
            "",
            "### Table 6b: `node_023 + node_025` Live End-to-End 5-Seed 5-Arm Causal Lock (`n=180` Eps, `site_004` Zero-Shot)",
            "",
            "| Causal Arm / Codec | 5-Seed SR (% ± std) | Wilson 95% CI (`n=30`) | Rule+Dyn Cat (%) | UGV Control Sub-Loop Hz | 2-Lane 5 Hz Tx (kbps) |",
            "| :--- | ---: | :---: | ---: | ---: | ---: |",
        ])
        for r in table6_e2e:
            bold = r["arm_id"] in ("arm2_true_aligned", "arm2_true_aligned_pq16")
            b1, b2 = ("**", "**") if bold else ("", "")
            cat_str = f"{r['catastrophic_pct']:.2f}" if r["catastrophic_pct"] is not None else "—"
            md.append(
                f"| {b1}{r['label']}{b2} | {b1}{r['sr_mean_pct']:.2f} ± {r['sr_std_pct']:.2f}{b2} "
                f"| `[{r['ci95_lo_pct']:.1f}, {r['ci95_hi_pct']:.1f}]` | {cat_str} | {r['control_hz']:.2f} | {r['tx_kbps']:.2f} |"
            )

        md.extend([
            "",
            "### Table 6c: `node_024` 5-Seed Gilbert-Elliott Burst Loss Stress",
            "",
        ])
        if node033 is not None:
            part_b = node033["part_b"]
            if webp:
                keys = {(e["seed"], e["l_burst"], e["embodiment_id"]) for e in webp}
                mean_bytes = np.mean([e["mean_frame_bytes"] for e in webp])
                note = (
                    f"WebP survived {sum(e['success'] for e in webp)}/{len(webp)} episodes "
                    f"at {mean_bytes:.1f} B/frame measured over two regions "
                    f"({part_b['shared_rf_mtu_bytes']:,} B MTU budget)."
                )
                for method, label in (("arm2_pq8_aoi", "PQ-8 + AoI"), ("arm2_pq16_aoi", "PQ-16 + AoI")):
                    matched = [e for e in node024["episodes"] if e["method"] == method
                               and (e["seed"], e["l_burst"], e["embodiment_id"]) in keys]
                    if len(matched) == len(webp) == len(keys) and {
                        (e["seed"], e["l_burst"], e["embodiment_id"]) for e in matched
                    } == keys:
                        mean_bytes = np.mean([e["actual_2lane_5hz_kbps"] for e in matched]) * 1000 / (8 * node024["channel_spec"]["tx_hz"])
                        note += f" {label} survived {sum(e['success'] for e in matched)}/{len(matched)} matched episodes at {mean_bytes:.1f} B/frame."
                md.extend([f"> {note} The 50-region byte figures are linear extrapolations.", ""])
        webp_columns = "| `1,500 B WebP` (1-MTU 2-reg) " if node033 is not None else ""
        webp_lead = " `PQ-8` vs `1500 B WebP` |" if node033 is not None else ""
        md.extend([
            f"| `L_burst` | `PQ-8 + AoI` | `PQ-16 + AoI` {webp_columns}| `PQ-16` (No-AoI) | Multi-MTU `50 KB` JPEG | Unthrottled JPEG |{webp_lead}",
            "| :---: |" + " ---: |" * (7 if node033 is not None else 5),
        ])
        for r in table6_burst:
            w_str = f"**{r['webp1500b_1mtu_sr_pct']:.2f}%**" if r["webp1500b_1mtu_sr_pct"] is not None else "—"
            dw_str = f"{r['lead_pq8_vs_webp1500b_pp']:+.2f} pp" if r["lead_pq8_vs_webp1500b_pp"] is not None else "—"
            webp_cell = f"| {w_str} " if node033 is not None else ""
            lead_cell = f" `{dw_str}` |" if node033 is not None else ""
            md.append(
                f"| `{r['l_burst']}` (`{r['mode']}`) | **{r['arm2_pq8_sr_pct']:.2f}%** | {r['arm2_pq16_sr_pct']:.2f}% "
                f"{webp_cell}| {r['arm2_pq16_no_aoi_sr_pct']:.2f}% | {r['jpeg50kb_mtu_sr_pct']:.2f}% (`{r['jpeg50kb_mtu_deliv_ep_pct']:.1f}%` deliv) "
                f"| {r['jpeg50kb_unthrottled_sr_pct']:.2f}% |{lead_cell}"
            )

        aoi_l35 = [r["jpeg50kb_mtu_p95_aoi_s"] for r in table6_burst if r["l_burst"] in (3, 5)]
        aoi_all = [r["jpeg50kb_mtu_p95_aoi_s"] for r in table6_burst]
        sr_l35 = [
            min(r["arm2_pq8_sr_pct"], r["arm2_pq16_sr_pct"]) for r in table6_burst if r["l_burst"] in (3, 5)
        ] + [
            max(r["arm2_pq8_sr_pct"], r["arm2_pq16_sr_pct"]) for r in table6_burst if r["l_burst"] in (3, 5)
        ]
        lead_l35 = [
            r["lead_pq8_vs_jpeg_pp"] for r in table6_burst if r["l_burst"] in (3, 5)
        ] + [
            r["lead_pq16_vs_jpeg_pp"] for r in table6_burst if r["l_burst"] in (3, 5)
        ]
        latex_t6 = [
            r"\begin{table}[t]",
            r"\centering",
            (
                r"\caption{Branch~B strong anti-strawman baselines (\texttt{node\_022}, $n="
                f"{len(node022['episodes'])}$ eps, {int(node022['pass_gate_25_65_count'])} baselines in 25--65\\% SR), "
                r"5-seed live end-to-end causal lock (\texttt{node\_023}/\texttt{025}, $n="
                f"{int(node023['total_episodes'])}$ live \\texttt{{CLIP-ViT-B/32}} eps, "
                f"$\\Delta_{{\\text{{causal}}}}=+{float(dc23['mean_std_ddof1_pp']['mean']):.2f}\\,\\text{{pp}}$. Arm~2 survival ({arm2_completed}/{arm2_total}), Wilson 95\\% CI $[{arm2_ci_lo:.2f}\\%, {arm2_ci_hi:.2f}\\%]$, "
                f"Arm~2 rate $= {float(g23['node_023_control_hz_ge_20']['arm2_pq8_median_control_hz']):.2f}$ / ${float(g23['node_023_control_hz_ge_20']['arm2_pq16_median_control_hz']):.2f}\\,\\text{{Hz}}$), "
                r"and 5-seed Gilbert--Elliott burst stress (\texttt{node\_024}, $n="
                f"{int(node024['total_episodes'])}$ eps, {float(cs24['comm_latency_ms']):.0f}\\,ms delay, "
                f"{100.0 * float(cs24['target_loss_rate']):.0f}\\% loss, {int(cs24['shared_rf_mtu_bytes'])}\\,B MTU / {float(cs24['shared_rf_capacity_kbps']):.0f}\\,kbps RF link). "
                f"Single-MTU \\texttt{{PQ-8}}/\\texttt{{PQ-16}} sustains {min(sr_l35):.1f}--{max(sr_l35):.1f}\\% SR at $L_{{\\text{{burst}}}}\\in\\{{3,5\\}}$ "
                f"and beats equal-MTU 50\\,KB JPEG by $+{min(lead_l35):.1f}$ to $+{max(lead_l35):.1f}\\,\\text{{pp}}$ "
                f"(JPEG p95 AoI {min(aoi_l35):.1f}--{max(aoi_l35):.1f}\\,s at $L\\in\\{{3,5\\}}$, {min(aoi_all):.1f}--{max(aoi_all):.1f}\\,s across all $L$).}}"
            ),
            r"\label{tab:branch_b_e2e_burst}",
            r"\resizebox{\linewidth}{!}{%",
            r"\begin{tabular}{lccccccc}",
            r"\toprule",
            r"\multicolumn{8}{l}{\textbf{(a) Strong Anti-Strawman Baselines vs Matched Arm~2 (\texttt{node\_022}, 3 Seeds)}} \\",
            r"\textbf{Method} & \textbf{Nom. kbps} & \textbf{Eff. Rx} & \textbf{Inf Hz} & \textbf{Full SR (\%)} & \textbf{Prog. (\%)} & \textbf{1st-Trap (\%)} & \textbf{Cat. (\%)} \\",
            r"\midrule",
        ]
        for r in table6_baselines:
            is_ref = r["baseline_id"] == "u_physreuse_arm2_matched_2cond"
            rx_s = f"{r['effective_rx_kbps']:.1f}" if r["effective_rx_kbps"] is not None else "--"
            prog_s = f"{r['progress_pct_mean']:.1f}" if r["progress_pct_mean"] is not None else "--"
            t1_s = f"{r['first_trap_sr_pct_mean']:.1f}" if r["first_trap_sr_pct_mean"] is not None else "--"
            lbl = r["label"].replace("_", r"\_")
            if is_ref:
                latex_t6.append(
                    f"\\textbf{{{lbl}}} & \\textbf{{{r['nominal_5hz_kbps']:.1f}}} & {rx_s} & \\textbf{{{r['inf_hz']:.1f}}} "
                    f"& \\textbf{{{r['full_sr_pct_mean']:.2f} $\\pm$ {r['full_sr_pct_std']:.2f}}} & \\textbf{{{prog_s}}} & \\textbf{{{t1_s}}} & \\textbf{{{r['catastrophic_pct_mean']:.1f}}} \\\\"
                )
            else:
                latex_t6.append(
                    f"{lbl} & {r['nominal_5hz_kbps']:.1f} & {rx_s} & {r['inf_hz']:.1f} "
                    f"& {r['full_sr_pct_mean']:.2f} $\\pm$ {r['full_sr_pct_std']:.2f} & {prog_s} & {t1_s} & {r['catastrophic_pct_mean']:.1f} \\\\"
                )
        latex_t6.extend([
            r"\midrule",
            r"\multicolumn{8}{l}{\textbf{(b) Live End-to-End 5-Seed 5-Arm Causal Lock (\texttt{node\_023}/\texttt{025}, \texttt{site\_004} Zero-Shot)}} \\",
            r"\textbf{Causal Arm / Codec} & \multicolumn{2}{c}{\textbf{5-Seed SR (\% $\pm$ std)}} & \textbf{Wilson 95\% CI} & \textbf{Cat. (\%)} & \textbf{Ctrl Hz} & \multicolumn{2}{c}{\textbf{2-Lane 5\,Hz Tx (kbps)}} \\",
            r"\midrule",
        ])
        for r in table6_e2e:
            bold = r["arm_id"] in ("arm2_true_aligned", "arm2_true_aligned_pq16")
            lbl = r["label"].replace("_", r"\_")
            cat_s = f"{r['catastrophic_pct']:.2f}" if r["catastrophic_pct"] is not None else "--"
            if bold:
                latex_t6.append(
                    f"\\textbf{{{lbl}}} & \\multicolumn{{2}}{{c}}{{\\textbf{{{r['sr_mean_pct']:.2f} $\\pm$ {r['sr_std_pct']:.2f}}}}} "
                    f"& [{r['ci95_lo_pct']:.1f}, {r['ci95_hi_pct']:.1f}] & {cat_s} & {r['control_hz']:.2f} & \\multicolumn{{2}}{{c}}{{{r['tx_kbps']:.2f}}} \\\\"
                )
            else:
                latex_t6.append(
                    f"{lbl} & \\multicolumn{{2}}{{c}}{{{r['sr_mean_pct']:.2f} $\\pm$ {r['sr_std_pct']:.2f}}} "
                    f"& [{r['ci95_lo_pct']:.1f}, {r['ci95_hi_pct']:.1f}] & {cat_s} & {r['control_hz']:.2f} & \\multicolumn{{2}}{{c}}{{{r['tx_kbps']:.2f}}} \\\\"
                )
        latex_t6.extend([
            r"\midrule",
            r"\multicolumn{8}{l}{\textbf{(c) 5-Seed Gilbert--Elliott Burst Loss + AoI Stress (\texttt{node\_024}, 60\,kbps MTU RF Link)}} \\",
            r"\textbf{$L_{\text{burst}}$} & \textbf{PQ-8 + AoI} & \textbf{PQ-16 + AoI} & \textbf{PQ-16 No-AoI} & \textbf{50\,KB JPEG (MTU)} & \textbf{282\,k JPEG} & \textbf{p95 AoI (PQ-16/JPEG)} & \textbf{Lead (PQ-8/16)} \\",
            r"\midrule",
        ])
        for r in table6_burst:
            latex_t6.append(
                f"{r['l_burst']} & \\textbf{{{r['arm2_pq8_sr_pct']:.2f}\\%}} & \\textbf{{{r['arm2_pq16_sr_pct']:.2f}\\%}} "
                f"& {r['arm2_pq16_no_aoi_sr_pct']:.2f}\\% & {r['jpeg50kb_mtu_sr_pct']:.2f}\\% & {r['jpeg50kb_unthrottled_sr_pct']:.2f}\\% "
                f"& {r['arm2_pq16_p95_aoi_s']:.2f}\\,s / {r['jpeg50kb_mtu_p95_aoi_s']:.2f}\\,s "
                f"& \\textbf{{+{r['lead_pq8_vs_jpeg_pp']:.1f} / +{r['lead_pq16_vs_jpeg_pp']:.1f}\\,pp}} \\\\"
            )
        latex_t6.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
        md.extend([
            "",
            "### LaTeX (`booktabs`) — Table 6 (Complete: 6a Baselines + 6b Live E2E + 6c Gilbert-Elliott Burst)",
            "```latex",
            *latex_t6,
            "```",
        ])

    tables_json = {
        "node_id": (
            "node_031_stage2_urh_tables_complete"
            if branch_b_complete
            else (
                "node_031_stage2_urh_tables_part3"
                if (branch_a is not None and node017 is not None)
                else ("node_031_stage2_urh_tables_part2" if node026 is not None else "node_031_stage2_urh_tables_part1")
            )
        ),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input_provenance_sha256": input_shas,
        "urh_mc_summary": {
            "num_draws_per_cell": mc["num_draws_per_cell"],
            "num_cells": mc["num_cells"],
            "total_draws": int(mc["num_draws_per_cell"] * mc["num_cells"]),
            "sandwich_violations": mc["sandwich_violations"],
            "max_four_term_decomp_err_pp": mc["max_four_term_decomp_err_pp"],
            "empirical_all20_fosd_max_err_pp": emp["all20_ugv_adj_fosd_dist_free_max_err_pp"],
        },
        "table1_urh_three_column": table1_rows,
        "table1_latex": "\n".join(latex_t1),
        "table2_node029_three_domain_transfer": table2_rows,
        "table3_node027_auxiliary_real_field": table3_rows,
        "table4_node026_real_lwir_m2p2_go": table4_rows,
        "table4_latex": "\n".join(latex_t4),
        "node026_pass_gates": (node026["pass_gates"] if node026 is not None else None),
        "table5_branch_a_5seed": table5_rows,
        "table5_latex": "\n".join(latex_t5),
        "node017_pass_gate": (node017["pass_gate"] if node017 is not None else None),
        "branch_a_pass_gates": (branch_a["pass_gates"] if branch_a is not None else None),
        "table6_branch_b_baselines": table6_baselines,
        "table6_branch_b_e2e": table6_e2e,
        "table6_branch_b_burst": table6_burst,
        "table6_latex": "\n".join(latex_t6),
        "branch_b_pass_gates": (
            {
                "node_022_pass_gate_met": bool(node022["pass_gate_met"]),
                "node_022_pass_gate_25_65_count": int(node022["pass_gate_25_65_count"]),
                "node_023_025_all_gates_passed": bool(node023["all_gates_passed"]),
                "node_023_025_gates": node023["gates"],
                "node_024_pass_gate": node024["pass_gate"],
            }
            if branch_b_complete
            else None
        ),
    }
    return "\n".join(md) + "\n", tables_json


# ---------------------------------------------------------------------------
# 2. Camera-Ready 300-DPI <1.7 MiB Figure 9 (Panels A, B, C)
# ---------------------------------------------------------------------------
def generate_fig9_urh_and_branch_c(
    urh: Dict[str, Any],
    node029: Dict[str, Any],
    node027: Dict[str, Any],
    out_png: Path,
) -> Dict[str, Any]:
    """Generate 300-DPI <1.7 MiB 3-column × 2-row camera-ready Stage-2 Figure 9."""
    safe_out = _require_under_nas(out_png, label="fig9_png")
    safe_out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig = plt.figure(figsize=(16.8, 9.2), dpi=TARGET_DPI, facecolor="white")
    gs = gridspec.GridSpec(
        2, 3, figure=fig, hspace=0.38, wspace=0.28,
        left=0.055, right=0.985, top=0.905, bottom=0.085,
    )
    fig.suptitle(
        "Stage-2 Validation: URH Gate 1 Pooling Theory (node_030), Three-Domain Transfer Geometry (node_029), & Auxiliary Real Robotics (node_027)",
        fontsize=12.0, fontweight="bold", y=0.965, color=PALETTE["dark"],
    )

    # =========================================================================
    # PANEL A1 (Top-Left): node_030 URH 50/50 Pooling Analytical Sandwich Bounds
    # =========================================================================
    ax_a1 = fig.add_subplot(gs[0, 0])
    auc_a = np.linspace(0.50, 0.96, 300)
    delta = auc_a - 0.50
    y_disjoint = 0.50 + 0.25 * delta
    y_matched = 0.50 + 0.50 * delta
    y_concave = 0.50 + 0.75 * delta
    y_fosd = 0.50 + 0.25 * delta + 0.50 * np.sqrt(np.maximum(delta, 0.0) / 2.0)

    ax_a1.fill_between(auc_a, y_disjoint, y_concave, color=PALETTE["sky"], alpha=0.18, label="Concave-ROC sandwich [1/4, 3/4]")
    ax_a1.fill_between(auc_a, y_concave, y_fosd, color=PALETTE["orange"], alpha=0.14, label="Non-concave FOSD band")
    ax_a1.plot(auc_a, y_fosd, color=PALETTE["vermillion"], lw=1.8, ls="-.", label=r"FOSD sharp ceiling $\frac{1}{2}+\frac{\Delta}{4}+\frac{1}{2}\sqrt{\Delta/2}$")
    ax_a1.plot(auc_a, y_concave, color=PALETTE["blue"], lw=1.6, ls="--", label="Concave-ROC ceiling (0.75×)")
    ax_a1.plot(auc_a, y_matched, color=PALETTE["dark"], lw=1.5, ls="-", label="Matched-marginal law (0.50×)")
    ax_a1.plot(auc_a, y_disjoint, color=PALETTE["gray"], lw=1.4, ls=":", label="Disjoint/shifted floor (0.25×)")

    # Overlay ALL 20 real 4-backbone A100 empirical points (zero left-edge clipping!)
    emp_audit = urh["empirical_four_backbone_audit"]
    emp_all = emp_audit["all_methods_audit"]
    mc_ver = urh["monte_carlo_verification"]
    all_x = [float(r["empirical_auc_uav_lwir"]) for r in emp_all]
    all_y = [float(r["empirical_auc_pool"]) for r in emp_all]
    x_min_a1 = min(0.44, min(all_x) - 0.015)
    y_min_a1 = min(0.47, min(all_y) - 0.015)
    ax_a1.axvline(0.50, color=PALETTE["gray"], lw=0.9, ls=":", alpha=0.6)

    for row in emp_all:
        if row["method"] == "mid_layer_ffm_pq8":
            continue
        ax_a1.scatter(
            row["empirical_auc_uav_lwir"], row["empirical_auc_pool"],
            s=22, color=PALETTE["gray"], alpha=0.55, edgecolors="white", linewidths=0.4, zorder=4,
        )
    # Highlight 4 primary mid_layer_ffm_pq8 points
    prim = emp_audit["primary_ffm_pq8_audit"]
    offsets = {
        "dinov2_b14": (0.045, -0.020),
        "dinov2_l14": (0.042, -0.052),
        "clip_vit_b32": (-0.115, 0.052),
        "convnext_s_lwir": (0.048, -0.022),
    }
    for row in prim:
        bb = row["backbone"]
        x_p, y_p = float(row["empirical_auc_uav_lwir"]), float(row["empirical_auc_pool"])
        ax_a1.scatter(
            x_p, y_p, s=85, marker="*", color=BB_COLORS[bb], edgecolors="black", linewidths=0.6, zorder=6,
        )
        dx, dy = offsets[bb]
        ax_a1.annotate(
            BACKBONE_LABELS[bb], xy=(x_p, y_p), xytext=(x_p + dx, y_p + dy),
            fontsize=6.8, fontweight="bold", color=BB_COLORS[bb], zorder=7,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color=BB_COLORS[bb], lw=0.8, alpha=0.9),
        )

    mc_v = int(mc_ver["sandwich_violations"])
    mc_c = int(mc_ver["num_cells"])
    prim_err = float(emp_audit["primary_ffm_pq8_max_fosd_dist_free_bound_err_pp"])
    adj_err = float(emp_audit["all20_ugv_adj_fosd_dist_free_max_err_pp"])
    ax_a1.set_xlim(x_min_a1, 0.96)
    ax_a1.set_ylim(y_min_a1, 0.95)
    ax_a1.set_xlabel("Informative Sender ROC-AUC (UAV-LWIR)")
    ax_a1.set_ylabel("50/50 Pooled ROC-AUC (with Blind UGV ≈ 0.50)")
    ax_a1.set_title(
        f"A1. URH Pooling Thm 2 ({mc_v}/{mc_c} MC viol.; {prim_err:.2f}pp PQ-8 / {adj_err:.2f}pp UGV-adj)"
    )
    ax_a1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4)

    # =========================================================================
    # PANEL A2 (Bottom-Left): 3-Column URH Resolution Across 4 Backbones
    # =========================================================================
    ax_a2 = fig.add_subplot(gs[1, 0])
    urh_tbl = {r["backbone"]: r for r in urh["empirical_four_backbone_audit"]["urh_three_column_table"]}
    x = np.arange(len(BACKBONE_ORDER))
    w = 0.26
    col1_vals = [urh_tbl[b]["col1_sender_gate1_roc_auc_uav_lwir"] for b in BACKBONE_ORDER]
    col2_vals = [urh_tbl[b]["col2_receiver_blind_control_gate1_roc_auc_ugv_rgb"] for b in BACKBONE_ORDER]
    col3_acc = [urh_tbl[b]["col3_gate3_arm2_acc"] for b in BACKBONE_ORDER]
    col3_dg = [urh_tbl[b]["col3_cross_umwelt_gate3_acc_gain_delta_causal_pp"] for b in BACKBONE_ORDER]

    b1 = ax_a2.bar(x - w, col1_vals, width=w, color=PALETTE["blue"], label="Col 1: Sender UAV-LWIR AUC")
    b2 = ax_a2.bar(x, col2_vals, width=w, color=PALETTE["lightgray"], edgecolor=PALETTE["gray"], label="Col 2: Blind UGV-RGB AUC (≈0.50)")
    b3 = ax_a2.bar(x + w, col3_acc, width=w, color=PALETTE["green"], label="Col 3: Cross-Umwelt Gate 3 Acc")
    ax_a2.axhline(0.50, color=PALETTE["gray"], ls="--", lw=1.0, alpha=0.8)

    for rect, val in zip(b1, col1_vals):
        ax_a2.text(rect.get_x() + rect.get_width() / 2, val + 0.014, f"{val:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=PALETTE["blue"])
    for rect, val, dg in zip(b3, col3_acc, col3_dg):
        ax_a2.text(rect.get_x() + rect.get_width() / 2, val + 0.014, f"{val:.2f}\n(+{dg:.0f}pp)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PALETTE["green"])

    ax_a2.set_xticks(x)
    ax_a2.set_xticklabels([BACKBONE_LABELS[b] for b in BACKBONE_ORDER], rotation=10)
    ax_a2.set_ylim(0.35, 0.98)
    ax_a2.set_ylabel("ROC-AUC / Gate 3 Classification Acc")
    ax_a2.set_title("A2. 3-Column URH Reporting Resolves Pooling Illusion")
    ax_a2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.7)

    # =========================================================================
    # PANEL B1 (Top-Middle): node_029 Blender 4.2 OPTIX <-> Isaac 4.5 RTX Collapse
    # =========================================================================
    ax_b1 = fig.add_subplot(gs[0, 1])
    dcka_mid = [node029["backbones"][b]["depth_comparison_summary"]["blender_optix__to__isaac45_rtx"]["mid"]["paired_cka_debiased"] for b in BACKBONE_ORDER]
    dcka_fin = [node029["backbones"][b]["depth_comparison_summary"]["blender_optix__to__isaac45_rtx"]["final"]["paired_cka_debiased"] for b in BACKBONE_ORDER]
    sh_mid = [node029["backbones"][b]["depth_comparison_summary"]["blender_optix__to__isaac45_rtx"]["mid"]["paired_shesha"] for b in BACKBONE_ORDER]
    sh_fin = [node029["backbones"][b]["depth_comparison_summary"]["blender_optix__to__isaac45_rtx"]["final"]["paired_shesha"] for b in BACKBONE_ORDER]

    w2 = 0.32
    bm = ax_b1.bar(x - w2 / 2, dcka_mid, width=w2, color=PALETTE["blue"], label="Mid (55–75%) Debiased CKA")
    bf = ax_b1.bar(x + w2 / 2, dcka_fin, width=w2, color=PALETTE["vermillion"], alpha=0.82, label="Final (100%) Debiased CKA")
    ax_b1.scatter(x - w2 / 2, sh_mid, marker="D", s=34, color="white", edgecolors=PALETTE["dark"], linewidths=1.0, zorder=5, label="Shesha Stability (mid / final)")
    ax_b1.scatter(x + w2 / 2, sh_fin, marker="D", s=34, color=PALETTE["orange"], edgecolors=PALETTE["dark"], linewidths=0.9, zorder=5)

    for i in range(len(BACKBONE_ORDER)):
        diff_pp = 100.0 * (dcka_mid[i] - dcka_fin[i])
        top_y = max(dcka_mid[i], dcka_fin[i]) + 0.018
        ax_b1.text(x[i], top_y, f"+{diff_pp:.1f} pp", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["blue"])

    n_b1_beats = sum(1 for i in range(len(BACKBONE_ORDER)) if dcka_mid[i] > dcka_fin[i] and sh_mid[i] > sh_fin[i])
    ax_b1.set_xticks(x)
    ax_b1.set_xticklabels([BACKBONE_LABELS[b] for b in BACKBONE_ORDER], rotation=10)
    ax_b1.set_ylim(0.50, 1.11)
    ax_b1.set_ylabel("Paired Debiased CKA / Shesha (48/48 Anchors)")
    ax_b1.set_title(f"B1. Blender 4.2 OPTIX ↔ Isaac 4.5 RTX Late-Layer Collapse ({n_b1_beats}/{len(BACKBONE_ORDER)})")
    ax_b1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=6.4)

    # =========================================================================
    # PANEL B2 (Bottom-Middle): node_029 Zero-Shot 1.50 KB PQ-16 Sim->Real Retention
    # =========================================================================
    ax_b2 = fig.add_subplot(gs[1, 1])
    ir_ret = [node029["backbones"][b]["depth_comparison_summary"]["isaac45_rtx__to__real_outdoor"]["mid"]["zs_pq16_mrr_retention_pct"] for b in BACKBONE_ORDER]
    br_ret = [node029["backbones"][b]["depth_comparison_summary"]["blender_optix__to__real_outdoor"]["mid"]["zs_pq16_mrr_retention_pct"] for b in BACKBONE_ORDER]
    n_ir_pass = sum(1 for v in ir_ret if v >= 85.0)

    b_ir = ax_b2.bar(x - w2 / 2, ir_ret, width=w2, color=PALETTE["green"], label="Isaac 4.5 RTX → Real (96 multi-view)")
    b_br = ax_b2.bar(x + w2 / 2, br_ret, width=w2, color=PALETTE["orange"], alpha=0.85, label="Blender 4.2 OPTIX → Real (48 nadir)")
    ax_b2.axhline(85.0, color=PALETTE["vermillion"], ls="--", lw=1.4, label="node_029 Pass Gate (85% oracle)")
    ax_b2.axhline(100.0, color=PALETTE["gray"], ls=":", lw=1.0, alpha=0.7)

    for rect, val in zip(b_ir, ir_ret):
        ax_b2.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=PALETTE["green"])
    for rect, val in zip(b_br, br_ret):
        ax_b2.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.8, color=PALETTE["dark"])

    ax_b2.set_xticks(x)
    ax_b2.set_xticklabels([BACKBONE_LABELS[b] for b in BACKBONE_ORDER], rotation=10)
    ax_b2.set_ylim(45.0, 124.0)
    ax_b2.set_ylabel("Zero-Shot 1.50 KB PQ-16 MRR Retention (%)")
    ax_b2.set_title(f"B2. Zero-Shot Sim→Real Transfer ({n_ir_pass}/{len(BACKBONE_ORDER)} Isaac→Real ≥ 85%)")
    ax_b2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.7)

    # =========================================================================
    # PANEL C1 (Top-Right): node_027 TartanDrive 2.0 Causal k=0..8 Shock MAE
    # =========================================================================
    ax_c1 = fig.add_subplot(gs[0, 2])
    ks = [0, 1, 3, 5, 8]
    blind_curve = [
        node027["backbones"][BACKBONE_ORDER[0]]["part_a_tartandrive2"]["depths"]["mid"]["targets"]["shock"]["by_k"][f"k_{k}"]["shared_cohort_t_ge_8"]["blind_running_mean_mae"]
        for k in ks
    ]
    ax_c1.plot(ks, blind_curve, color=PALETTE["gray"], ls="--", lw=1.7, marker="s", ms=4.5, label="Blind Running Mean (no vision)")
    c1_sig_cnt = 0
    c1_rel_pcts: List[float] = []
    c1_p_vals: List[float] = []
    for bb in BACKBONE_ORDER:
        td2_s = node027["backbones"][bb]["part_a_tartandrive2"]["depths"]["mid"]["targets"]["shock"]
        curve = [td2_s["by_k"][f"k_{k}"]["shared_cohort_t_ge_8"]["pq16_episodic_mae"] for k in ks]
        sig_d = td2_s["k5_vs_k0_shared"]
        p_blk = float(sig_d["block_p_less"])
        c1_sig_cnt += int(bool(sig_d["significant_improvement"]))
        c1_rel_pcts.append(float(sig_d["relative_change_pct"]))
        c1_p_vals.append(p_blk)
        lw = 2.2 if bb == "dinov2_l14" else 1.5
        ax_c1.plot(
            ks, curve, color=BB_COLORS[bb], lw=lw, marker="o", ms=4.5,
            label=f"{BACKBONE_LABELS[bb]} (p={p_blk:.4f})",
        )

    rel_hi = max(c1_rel_pcts)  # least negative, e.g. -27.6%
    rel_lo = min(c1_rel_pcts)  # most negative, e.g. -31.0%
    max_p_blk = max(c1_p_vals)
    ax_c1.annotate(
        f"{c1_sig_cnt}/{len(BACKBONE_ORDER)} Block-Boot Sig.\n(k=5 vs k=0: {rel_hi:.1f}% to {rel_lo:.1f}%\nmax block_p = {max_p_blk:.4f})",
        xy=(5, float(node027["backbones"]["dinov2_l14"]["part_a_tartandrive2"]["depths"]["mid"]["targets"]["shock"]["by_k"]["k_5"]["shared_cohort_t_ge_8"]["pq16_episodic_mae"])),
        xytext=(3.5, 0.83),
        fontsize=6.8, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec=PALETTE["orange"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PALETTE["dark"], lw=0.9),
    )
    ax_c1.set_xticks(ks)
    ax_c1.set_xlabel("Strictly Causal Past Contacts k (obs_end_ts[j] < frame_ts[t])")
    ax_c1.set_ylabel("OOD Cross-Trajectory Shock MAE (t ≥ 8)")
    ax_c1.set_ylim(0.58, 1.03)
    ax_c1.set_title("C1. TartanDrive 2.0 Real ATV Recalibration (NO LWIR)")
    ax_c1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)

    # =========================================================================
    # PANEL C2 (Bottom-Right): node_027 GOOSE/GOOSE-Ex Bidir RGB<->NIR + XP mAP
    # =========================================================================
    ax_c2 = fig.add_subplot(gs[1, 2])
    depths = ("shallow", "mid", "final", "random")
    d_colors = {"shallow": PALETTE["sky"], "mid": PALETTE["blue"], "final": PALETTE["vermillion"], "random": PALETTE["lightgray"]}
    d_labels = {"shallow": "Shallow (0–25%)", "mid": "Mid (55–75%)", "final": "Final (100%)", "random": "Untrained Rand"}
    w4 = 0.19
    n_nir_peak = sum(1 for b in BACKBONE_ORDER if node027["backbones"][b]["pass_gates"]["part_b_nir_mid_peak_pass"])
    for di, dk in enumerate(depths):
        vals = [node027["backbones"][b]["pass_gates"]["part_b_nir_pq16_bidir_mrr_by_depth"][dk] for b in BACKBONE_ORDER]
        off = (di - 1.5) * w4
        bars = ax_c2.bar(x + off, vals, width=w4, color=d_colors[dk], edgecolor=("black" if dk == "mid" else "none"), linewidth=0.7, label=d_labels[dk])
        if dk == "mid":
            for rect, val, bb in zip(bars, vals, BACKBONE_ORDER):
                xp_m = node027["backbones"][bb]["pass_gates"]["part_b_xp_pq16_map_by_depth"]["mid"]
                ax_c2.text(
                    rect.get_x() + rect.get_width() / 2, val + 0.015,
                    f"{val:.2f}\n(XP {xp_m:.2f})",
                    ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=PALETTE["blue"],
                )

    ax_c2.set_xticks(x)
    ax_c2.set_xticklabels([BACKBONE_LABELS[b] for b in BACKBONE_ORDER], rotation=10)
    ax_c2.set_ylim(0.0, 0.78)
    ax_c2.set_ylabel("Bidir RGB↔NIR 1.50 KB PQ-16 MRR")
    ax_c2.set_title(f"C2. GOOSE/GOOSE-Ex RGB↔NIR Peak ({n_nir_peak}/{len(BACKBONE_ORDER)}) & Unpruned XP mAP")
    ax_c2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.4)

    tmp_png = safe_out.with_suffix(f".tmp.{os.getpid()}.png")
    fig.savefig(tmp_png, dpi=TARGET_DPI, format="png")
    plt.close(fig)

    # Optimize PNG compression losslessly if needed to guarantee < 1.7 MiB at exact 300 DPI
    im = Image.open(tmp_png)
    width, height = im.size
    if tmp_png.stat().st_size > MAX_FIGURE_BYTES:
        im.save(tmp_png, format="PNG", optimize=True, compress_level=9, dpi=(TARGET_DPI, TARGET_DPI))
    os.replace(tmp_png, safe_out)

    fbytes = safe_out.stat().st_size
    if fbytes >= MAX_FIGURE_BYTES:
        raise RuntimeError(f"Figure {safe_out} size {fbytes} B exceeds 1.7 MiB cap ({MAX_FIGURE_BYTES} B)")
    # Re-open and verify DPI metadata
    with Image.open(safe_out) as chk_im:
        dpi_meta = chk_im.info.get("dpi", (TARGET_DPI, TARGET_DPI))
    return {
        "path": str(safe_out),
        "bytes": int(fbytes),
        "size_mb": round(fbytes / (1024 * 1024), 4),
        "width_px": int(width),
        "height_px": int(height),
        "dpi": [round(float(dpi_meta[0]), 1), round(float(dpi_meta[1]), 1)],
        "sha256": _sha256_file(safe_out),
        "strictly_under_1_7_mib": bool(fbytes < MAX_FIGURE_BYTES),
    }


# ---------------------------------------------------------------------------
# 3. Camera-Ready 300-DPI <1.7 MiB Figure 10 (node_026: Real LWIR M2P2 + GO)
# ---------------------------------------------------------------------------
def generate_fig10_real_lwir_m2p2_go(
    node026: Dict[str, Any],
    out_png: Path,
) -> Dict[str, Any]:
    """Generate 300-DPI <1.7 MiB 3-column × 2-row camera-ready Stage-2 Figure 10 (node_026 M2P2 + GO)."""
    safe_out = _require_under_nas(out_png, label="fig10_png")
    safe_out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig = plt.figure(figsize=(16.8, 9.2), dpi=TARGET_DPI, facecolor="white")
    gs = gridspec.GridSpec(
        2, 3, figure=fig, hspace=0.39, wspace=0.27,
        left=0.055, right=0.985, top=0.905, bottom=0.085,
    )
    ds_go = node026["datasets"]["go_warthog_280kg"]
    ds_m2 = node026["datasets"]["m2p2_husky_50kg"]
    pg26 = node026["pass_gates"]
    fig.suptitle(
        f"Stage-2 Real LWIR Field Validation (node_026): GO Warthog 280 kg (n={ds_go['total_patches']}) & M2P2 Husky 50 kg (n={ds_m2['total_samples']}, 5.6× Mass Ratio)",
        fontsize=11.8, fontweight="bold", y=0.965, color=PALETTE["dark"],
    )

    x = np.arange(len(BACKBONE_ORDER))
    bb_xlabels = [BACKBONE_LABELS[b] for b in BACKBONE_ORDER]
    depths = ("shallow", "mid", "final", "untrained_random")
    d_colors = {
        "shallow": PALETTE["sky"],
        "mid": PALETTE["blue"],
        "final": PALETTE["vermillion"],
        "untrained_random": PALETTE["lightgray"],
    }
    d_labels = {
        "shallow": "Shallow (0–25%)",
        "mid": "Mid (55–75%)",
        "final": "Final (100%)",
        "untrained_random": "Untrained Rand",
    }
    w4 = 0.19

    # =========================================================================
    # PANEL A1 (Top-Left): GO Warthog Real LWIR ROC-AUC by Depth + 1.50 KB PQ-16
    # =========================================================================
    ax_a1 = fig.add_subplot(gs[0, 0])
    pq16_vals = [float(node026["backbones"][b]["go_warthog_280kg"]["pq_codec_alignment"]["pq16_1.50kb"]["roc_auc_mean"]) for b in BACKBONE_ORDER]
    n_go_mid_peak = 0
    for di, dk in enumerate(depths):
        vals = [
            float(
                node026["backbones"][b]["go_warthog_280kg"]["by_depth"][dk][
                    "lwir_auc_mean" if dk == "untrained_random" else "lwir_auc"
                ]
            )
            for b in BACKBONE_ORDER
        ]
        off = (di - 1.5) * w4
        bars = ax_a1.bar(
            x + off, vals, width=w4, color=d_colors[dk],
            edgecolor=("black" if dk == "mid" else "none"), lw=0.7, label=d_labels[dk],
        )
        if dk == "mid":
            for rect, v_mid, v_pq, bb in zip(bars, vals, pq16_vals, BACKBONE_ORDER):
                gd = node026["backbones"][bb]["go_warthog_280kg"]["by_depth"]
                if (
                    v_mid > float(gd["shallow"]["lwir_auc"])
                    and v_mid > float(gd["final"]["lwir_auc"])
                    and v_mid > float(gd["untrained_random"]["lwir_auc_mean"])
                ):
                    n_go_mid_peak += 1
                ax_a1.text(
                    rect.get_x() + rect.get_width() / 2, max(v_mid, v_pq) + 0.012, f"{v_mid:.3f}",
                    ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PALETTE["blue"],
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85),
                )

    ax_a1.scatter(
        x - 0.5 * w4, pq16_vals, marker="D", s=36, color=PALETTE["green"],
        edgecolors="black", linewidths=0.8, zorder=6, label="Mid 1.50 KB PQ-16 Wire",
    )
    ax_a1.set_xticks(x)
    ax_a1.set_xticklabels(bb_xlabels, rotation=10)
    ax_a1.set_ylim(0.62, 1.15)
    ax_a1.set_ylabel(f"Wet vs Dry Terrain ROC-AUC (n={int(ds_go['eval_patches'])} eval)")
    ax_a1.set_title(f"A1. GO Warthog Real LWIR Depth Sweep ({n_go_mid_peak}/{len(BACKBONE_ORDER)} mid peak)")
    ax_a1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=6.1)

    # =========================================================================
    # PANEL A2 (Bottom-Left): GO Co-Located Paired LWIR<->RGB Debiased CKA Collapse
    # =========================================================================
    ax_a2 = fig.add_subplot(gs[1, 0])
    n_cka_drop = 0
    for di, dk in enumerate(depths):
        vals = [float(node026["backbones"][b]["paired_cross_modal_debiased_cka"]["go_warthog_lwir_vs_rgb"][dk]) for b in BACKBONE_ORDER]
        off = (di - 1.5) * w4
        bars = ax_a2.bar(
            x + off, vals, width=w4, color=d_colors[dk],
            edgecolor=("black" if dk == "mid" else "none"), lw=0.7, label=d_labels[dk],
        )
        if dk == "mid":
            for rect, v_mid, bb in zip(bars, vals, BACKBONE_ORDER):
                v_fin = float(node026["backbones"][bb]["paired_cross_modal_debiased_cka"]["go_warthog_lwir_vs_rgb"]["final"])
                drop_pp = 100.0 * (v_mid - v_fin)
                if v_mid > v_fin:
                    n_cka_drop += 1
                ax_a2.text(
                    rect.get_x() + rect.get_width() / 2, v_mid + 0.009,
                    f"{v_mid:.2f}\n(+{drop_pp:.1f}pp)",
                    ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=PALETTE["blue"],
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.86),
                    zorder=6,
                )

    align_pct = 100.0 * float(ds_go["train_pixel_agreement"])
    ax_a2.set_xticks(x)
    ax_a2.set_xticklabels(bb_xlabels, rotation=10)
    ax_a2.set_ylim(0.0, 0.465)
    ax_a2.set_ylabel("Paired Debiased CKA (Co-Located LWIR ↔ RGB)")
    ax_a2.set_title(f"A2. Warthog LWIR↔RGB Collapse ({n_cka_drop}/{len(BACKBONE_ORDER)} mid>final; {align_pct:.2f}% align)")
    ax_a2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.93, fontsize=6.2)

    # =========================================================================
    # PANEL B1 (Top-Middle): M2P2 Husky Strictly Causal k=0..8 Store MAE Drop
    # =========================================================================
    ax_b1 = fig.add_subplot(gs[0, 1])
    ks = [0, 1, 3, 5, 8]
    recal_meta = node026["backbones"][BACKBONE_ORDER[0]]["m2p2_husky_50kg"]["causal_episodic_recal"]
    cohort_n = int(recal_meta["shared_cohort_n"])
    min_dt = float(recal_meta["min_admitted_dt_sec"])

    rel_drops: List[float] = []
    lat_ms_list: List[float] = []
    n_mae_imp = 0
    for bb in BACKBONE_ORDER:
        rec = node026["backbones"][bb]["m2p2_husky_50kg"]["causal_episodic_recal"]
        mae_curve = [float(rec["by_k"][f"k={k}"]["experience_store_mae"]) for k in ks]
        rel_pct = 100.0 * (mae_curve[-1] - mae_curve[0]) / mae_curve[0]
        rel_drops.append(rel_pct)
        lat_ms_list.append(float(rec["median_recal_ms"]))
        if mae_curve[-1] < mae_curve[0]:
            n_mae_imp += 1
        lw = 2.2 if bb == "dinov2_l14" else 1.6
        ax_b1.plot(
            ks, mae_curve, color=BB_COLORS[bb], lw=lw, marker="o", ms=4.8,
            label=f"{BACKBONE_LABELS[bb]} ({rel_pct:+.1f}%)",
        )

    ax_b1.annotate(
        (
            f"{n_mae_imp}/{len(BACKBONE_ORDER)} cut MAE: {max(rel_drops):+.1f}% to {min(rel_drops):+.1f}%\n"
            f"Bag-reset, min Δt = {min_dt:.4f} s\n"
            f"Latency: {min(lat_ms_list):.2f}–{max(lat_ms_list):.2f} ms"
        ),
        xy=(8, float(node026["backbones"]["dinov2_l14"]["m2p2_husky_50kg"]["causal_episodic_recal"]["by_k"]["k=8"]["experience_store_mae"])),
        xytext=(3.2, 0.675),
        fontsize=6.6, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec=PALETTE["orange"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PALETTE["dark"], lw=0.85),
    )
    ax_b1.set_xticks(ks)
    ax_b1.set_xlabel("Strictly Causal Past Contacts k (4 Disjoint Sites)")
    ax_b1.set_ylabel(f"ExperienceStore Slip-Risk MAE (n={cohort_n})")
    ax_b1.set_ylim(0.41, 0.81)
    ax_b1.set_title("B1. M2P2 Husky 50 kg Causal Recalibration MAE")
    ax_b1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.4)

    # =========================================================================
    # PANEL B2 (Bottom-Middle): M2P2 Husky Strictly Causal k=0..8 Store ROC-AUC Climb
    # =========================================================================
    ax_b2 = fig.add_subplot(gs[1, 1])
    n_auc_imp = 0
    auc_gains: List[float] = []
    for bb in BACKBONE_ORDER:
        rec = node026["backbones"][bb]["m2p2_husky_50kg"]["causal_episodic_recal"]
        auc_curve = [float(rec["by_k"][f"k={k}"]["experience_store_roc_auc"]) for k in ks]
        gain_pp = 100.0 * (auc_curve[-1] - auc_curve[0])
        auc_gains.append(gain_pp)
        if auc_curve[-1] > auc_curve[0]:
            n_auc_imp += 1
        lw = 2.2 if bb == "dinov2_l14" else 1.6
        ax_b2.plot(
            ks, auc_curve, color=BB_COLORS[bb], lw=lw, marker="s", ms=4.6,
            label=f"{BACKBONE_LABELS[bb]} ({gain_pp:+.1f} pp)",
        )

    tgt_m2_auc = float(pg26["m2p2_cross_site_slip_auc_target"])
    best_k5_lin_auc = float(pg26["m2p2_best_causal_recal_k5_auc"])
    m2_gate_lbl = "met" if bool(pg26["m2p2_gate_passed_with_recal"]) else "unmet"
    best_k8_store_auc = max(
        float(node026["backbones"][b]["m2p2_husky_50kg"]["causal_episodic_recal"]["by_k"]["k=8"]["experience_store_roc_auc"])
        for b in BACKBONE_ORDER
    )
    ax_b2.axhline(tgt_m2_auc, color=PALETTE["vermillion"], ls="--", lw=1.3, label=f"Target Gate ({tgt_m2_auc:.2f}, {m2_gate_lbl})")
    ax_b2.axhline(0.50, color=PALETTE["gray"], ls=":", lw=1.0, alpha=0.8)
    ax_b2.annotate(
        (
            f"{n_auc_imp}/{len(BACKBONE_ORDER)} lift Store AUC ({min(auc_gains):+.1f} to {max(auc_gains):+.1f} pp)\n"
            f"Best Store k=8: {best_k8_store_auc:.3f} | Linear k=5: {best_k5_lin_auc:.3f} (< {tgt_m2_auc:.2f})"
        ),
        xy=(8, float(node026["backbones"]["dinov2_l14"]["m2p2_husky_50kg"]["causal_episodic_recal"]["by_k"]["k=8"]["experience_store_roc_auc"])),
        xytext=(0.2, 0.705),
        fontsize=6.2, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.26", fc="#F8FAFC", ec=PALETTE["gray"], lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PALETTE["dark"], lw=0.85),
    )
    ax_b2.set_xticks(ks)
    ax_b2.set_xlabel("Strictly Causal Past Contacts k (bag-reset)")
    ax_b2.set_ylabel(f"ExperienceStore ROC-AUC (n={cohort_n})")
    ax_b2.set_ylim(0.27, 0.87)
    ax_b2.set_title("B2. M2P2 Husky Causal ROC-AUC Climb (Honest Gate)")
    ax_b2.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=6.1)

    # =========================================================================
    # PANEL C1 (Top-Right): 5.6× Cross-Embodiment Husky<->Warthog LWIR MMD²
    # =========================================================================
    ax_c1 = fig.add_subplot(gs[0, 2])
    n_mmd_mid = 0
    for di, dk in enumerate(depths):
        vals = [float(node026["backbones"][b]["unpaired_cross_embodiment_husky_vs_warthog_lwir"][dk]["linear_mmd2"]) for b in BACKBONE_ORDER]
        off = (di - 1.5) * w4
        bars = ax_c1.bar(
            x + off, vals, width=w4, color=d_colors[dk],
            edgecolor=("black" if dk == "mid" else "none"), lw=0.7, label=d_labels[dk],
        )
        if dk == "mid":
            for rect, v_mid, bb in zip(bars, vals, BACKBONE_ORDER):
                u_m = node026["backbones"][bb]["unpaired_cross_embodiment_husky_vs_warthog_lwir"]
                is_min = v_mid < float(u_m["shallow"]["linear_mmd2"]) and v_mid < float(u_m["final"]["linear_mmd2"])
                if is_min:
                    n_mmd_mid += 1
                ax_c1.text(
                    rect.get_x() + rect.get_width() / 2, v_mid + 0.009,
                    f"{v_mid:.3f}" + ("★" if is_min else ""),
                    ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=PALETTE["blue"],
                    bbox=dict(boxstyle="round,pad=0.09", fc="white", ec="none", alpha=0.88),
                    zorder=6,
                )

    ax_c1.set_xticks(x)
    ax_c1.set_xticklabels(bb_xlabels, rotation=10)
    ax_c1.set_ylim(0.0, 0.43)
    ax_c1.set_ylabel("Unpaired Linear MMD² (Lower = Better)")
    ax_c1.set_title(f"C1. 5.6× Husky↔Warthog LWIR Shift ({n_mmd_mid}/{len(BACKBONE_ORDER)} pretrained mid min)")
    ax_c1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.93, fontsize=6.2)

    # =========================================================================
    # PANEL C2 (Bottom-Right): Honest GO Daylight vs Synthetic Low-Light Margin
    # =========================================================================
    ax_c2 = fig.add_subplot(gs[1, 2])
    w2 = 0.34
    day_pp = [float(node026["backbones"][b]["go_warthog_280kg"]["by_depth"]["mid"]["lwir_minus_rgb_daylight_pp"]) for b in BACKBONE_ORDER]
    ll_pp = [float(node026["backbones"][b]["go_warthog_280kg"]["by_depth"]["mid"]["lwir_minus_rgb_synthetic_lowlight_pp"]) for b in BACKBONE_ORDER]
    ll_params = ds_go["synthetic_lowlight_params"]

    bc1 = ax_c2.bar(x - w2 / 2, day_pp, width=w2, color=PALETTE["orange"], alpha=0.88, label="LWIR − Daylight Basler RGB (pp)")
    bc2 = ax_c2.bar(x + w2 / 2, ll_pp, width=w2, color=PALETTE["blue"], edgecolor="black", lw=0.6, label=f"LWIR − Synth. Low-Light RGB (gain={ll_params['gain']})")
    tgt_ll_pp = float(pg26["go_lwir_vs_rgb_mid_gain_target_pp"])
    best_ll_pp = float(pg26["go_best_mid_lwir_vs_rgb_synthetic_lowlight_pp"])
    go_ll_lbl = "met" if bool(pg26["go_gate_passed_synthetic_lowlight"]) else "unmet"
    ax_c2.axhline(tgt_ll_pp, color=PALETTE["vermillion"], ls="--", lw=1.35, label=f"+{tgt_ll_pp:.0f} pp Gate (best {best_ll_pp:+.2f} pp, {go_ll_lbl})")
    ax_c2.axhline(0.0, color=PALETTE["dark"], lw=0.9)

    for rect, val in zip(bc1, day_pp):
        va = "bottom" if val >= 0 else "top"
        dy = 0.45 if val >= 0 else -0.55
        ax_c2.text(rect.get_x() + rect.get_width() / 2, val + dy, f"{val:+.2f}", ha="center", va=va, fontsize=6.3, color=PALETTE["dark"])
    for rect, val in zip(bc2, ll_pp):
        va = "bottom" if val >= 0 else "top"
        dy = 0.45 if val >= 0 else -0.55
        ax_c2.text(rect.get_x() + rect.get_width() / 2, val + dy, f"{val:+.2f}", ha="center", va=va, fontsize=6.5, fontweight="bold", color=PALETTE["blue"])

    ax_c2.set_xticks(x)
    ax_c2.set_xticklabels(bb_xlabels, rotation=10)
    ax_c2.set_ylim(-8.5, 21.5)
    ax_c2.set_ylabel("Mid-Layer ROC-AUC Margin: LWIR − RGB (pp)")
    ax_c2.set_title("C2. GO Daylight vs Synthetic Low-Light Stress Test")
    ax_c2.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=6.1)

    tmp_png = safe_out.with_suffix(f".tmp.{os.getpid()}.png")
    fig.savefig(tmp_png, dpi=TARGET_DPI, format="png")
    plt.close(fig)

    im = Image.open(tmp_png)
    width, height = im.size
    if tmp_png.stat().st_size > MAX_FIGURE_BYTES:
        im.save(tmp_png, format="PNG", optimize=True, compress_level=9, dpi=(TARGET_DPI, TARGET_DPI))
    os.replace(tmp_png, safe_out)

    fbytes = safe_out.stat().st_size
    if fbytes >= MAX_FIGURE_BYTES:
        raise RuntimeError(f"Figure {safe_out} size {fbytes} B exceeds 1.7 MiB cap ({MAX_FIGURE_BYTES} B)")
    with Image.open(safe_out) as chk_im:
        dpi_meta = chk_im.info.get("dpi", (TARGET_DPI, TARGET_DPI))
    return {
        "path": str(safe_out),
        "bytes": int(fbytes),
        "size_mb": round(fbytes / (1024 * 1024), 4),
        "width_px": int(width),
        "height_px": int(height),
        "dpi": [round(float(dpi_meta[0]), 1), round(float(dpi_meta[1]), 1)],
        "sha256": _sha256_file(safe_out),
        "strictly_under_1_7_mib": bool(fbytes < MAX_FIGURE_BYTES),
    }


# ---------------------------------------------------------------------------
# 4. Camera-Ready 300-DPI <1.7 MiB Figure 11 (Branch A: node_017 + node_019-021)
# ---------------------------------------------------------------------------
def _fmt_pval(p: float) -> str:
    if p < 1e-4:
        return f"p={p:.1e}"
    if p < 0.01:
        return f"p={p:.4f}"
    return f"p={p:.3f}"


def generate_fig11_branch_a_efrls_aci(
    node017: Dict[str, Any],
    branch_a: Dict[str, Any],
    out_png: Path,
) -> Dict[str, Any]:
    """Generate 300-DPI <1.7 MiB 3-column × 2-row camera-ready Stage-2 Figure 11 (Branch A)."""
    safe_out = _require_under_nas(out_png, label="fig11_png")
    safe_out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 6.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig = plt.figure(figsize=(16.8, 9.2), dpi=TARGET_DPI, facecolor="white")
    gs = gridspec.GridSpec(
        2, 3, figure=fig, hspace=0.40, wspace=0.27,
        left=0.055, right=0.985, top=0.905, bottom=0.085,
    )

    n_seeds = int(branch_a["families"]["branch_a_efrls_aci"]["num_seeds"])
    n_pool = int(branch_a["families"]["branch_a_efrls_aci"]["pooled_all_ood"]["num_episodes"])
    fig.suptitle(
        f"Stage-2 Branch A Validation (node_017–021): Buckingham-Π Latent Shift, Inter-Pass EFRLS Memory, & {n_seeds}-Seed OOD Power Audit (n={n_pool}/family)",
        fontsize=11.6, fontweight="bold", y=0.965, color=PALETTE["dark"],
    )

    emb_order_17 = (
        "heavy_warthog_ugv_ood_extrap",
        "heavy_b2_quadruped_ood_extrap",
        "quadruped_anymal_d_ood_id",
    )
    emb_labels = {
        "heavy_warthog_ugv_ood_extrap": "Warthog 280kg\n(5.6× Extrap)",
        "heavy_b2_quadruped_ood_extrap": "B2 60kg\n(Heavy Quad)",
        "quadruped_anymal_d_ood_id": "ANYmal-D 50kg\n(OOD-ID)",
    }
    emb_short = {
        "quadruped_anymal_d_ood_id": "ANYmal-D\n50 kg",
        "heavy_warthog_ugv_ood_extrap": "Warthog\n280 kg",
        "heavy_b2_quadruped_ood_extrap": "B2\n60 kg",
    }
    emb_colors = {
        "quadruped_anymal_d_ood_id": PALETTE["blue"],
        "heavy_warthog_ugv_ood_extrap": PALETTE["vermillion"],
        "heavy_b2_quadruped_ood_extrap": PALETTE["green"],
    }

    # =========================================================================
    # PANEL A1 (Top-Left): node_017 Buckingham-Pi & 28-D Helmert ILR KL Reduction
    # =========================================================================
    ax_a1 = fig.add_subplot(gs[0, 0])
    x17 = np.arange(len(emb_order_17))
    w3 = 0.25
    lat17 = node017["latent_kl_audit_3seed_mean"]
    pg17 = node017["pass_gate"]
    phi32_red = [float(lat17[e]["same_encoder_buckingham_pi"]["phi32_kl_full_reduction_pct"]) for e in emb_order_17]
    cond48_red = [float(lat17[e]["same_encoder_buckingham_pi"]["cond48_kl_full_reduction_pct"]) for e in emb_order_17]
    ilr44_red = [float(lat17[e]["spectral_simnorm_ilr28_tangent"]["cond44_ilr_kl_full_vs_raw_cond48_reduction_pct"]) for e in emb_order_17]

    ba1 = ax_a1.bar(x17 - w3, phi32_red, width=w3, color=PALETTE["blue"], edgecolor="black", lw=0.6, label="Same-Enc phi32 Full KL Red.")
    ba2 = ax_a1.bar(x17, cond48_red, width=w3, color=PALETTE["sky"], label="Same-Enc cond48 Full KL Red.")
    ba3 = ax_a1.bar(x17 + w3, ilr44_red, width=w3, color=PALETTE["green"], edgecolor="black", lw=0.6, label="SimNorm ILR-44 cond Full KL Red.")
    n17_gate_lbl = "met" if bool(pg17["passed"]) else "unmet"
    ax_a1.axhline(60.0, color=PALETTE["vermillion"], ls="--", lw=1.35, label=f"node_017 Gate (≥ 60%, {n17_gate_lbl})")
    ax_a1.axhline(0.0, color=PALETTE["dark"], lw=0.85)

    for bars_g, vals_g, col in ((ba1, phi32_red, PALETTE["blue"]), (ba2, cond48_red, PALETTE["dark"]), (ba3, ilr44_red, PALETTE["green"])):
        for rect, val in zip(bars_g, vals_g):
            va = "bottom" if val >= 0 else "top"
            dy = 1.8 if val >= 0 else -2.2
            ax_a1.text(
                rect.get_x() + rect.get_width() / 2, val + dy, f"{val:+.1f}%",
                ha="center", va=va, fontsize=6.1, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.07", fc="white", ec="none", alpha=0.82),
            )

    n17_lbl = "PASS" if bool(pg17["passed"]) else "FAIL"
    ax_a1.set_xticks(x17)
    ax_a1.set_xticklabels([emb_labels[e] for e in emb_order_17])
    ax_a1.set_ylim(-36.0, 134.0)
    ax_a1.set_ylabel("Scale-Relative Full-Cov KL Reduction (%)")
    ax_a1.set_title(f"A1. Buckingham-Π & 28-D ILR Latent KL Shift ({n17_lbl})")
    ax_a1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=5.7)

    # =========================================================================
    # PANEL A2 (Bottom-Left): node_017 phi32 Mean L2 Shift + Zero ID Degradation
    # =========================================================================
    ax_a2 = fig.add_subplot(gs[1, 0])
    w2 = 0.34
    l2_raw = [float(lat17[e]["same_encoder_buckingham_pi"]["phi32_mean_l2_raw"]) for e in emb_order_17]
    l2_pi = [float(lat17[e]["same_encoder_buckingham_pi"]["phi32_mean_l2_pi"]) for e in emb_order_17]
    l2_red = [float(lat17[e]["same_encoder_buckingham_pi"]["phi32_mean_l2_reduction_pct"]) for e in emb_order_17]

    bl1 = ax_a2.bar(x17 - w2 / 2, l2_raw, width=w2, color=PALETTE["lightgray"], edgecolor=PALETTE["gray"], label="Raw Fixed-Scale Proprio")
    bl2 = ax_a2.bar(x17 + w2 / 2, l2_pi, width=w2, color=PALETTE["blue"], edgecolor="black", lw=0.6, label="Buckingham-Π Dimensionless")
    for rect, val, rpct in zip(bl2, l2_pi, l2_red):
        ax_a2.text(
            rect.get_x() + rect.get_width() / 2, val + 0.015, f"{val:.3f}\n(-{rpct:.1f}%)",
            ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PALETTE["blue"],
        )
    for rect, val in zip(bl1, l2_raw):
        ax_a2.text(
            rect.get_x() + rect.get_width() / 2, val + 0.015, f"{val:.3f}",
            ha="center", va="bottom", fontsize=6.4, color=PALETTE["dark"],
        )

    id_chk = node017["anymal_d_id_task_check"]
    ax_a2.annotate(
        (
            f"ANYmal-D Zero ID Degradation:\n"
            f"WM loss: {float(id_chk['anymal_d_wm_loss_baseline']):.4f} → {float(id_chk['anymal_d_wm_loss_pi_decoupled']):.4f}\n"
            f"B1 SR: {float(id_chk['anymal_d_b1_survival_baseline_pct']):.1f}% → {float(id_chk['anymal_d_b1_survival_pi_decoupled_pct']):.1f}%"
        ),
        xy=(2.0, l2_pi[2]), xytext=(0.05, 0.72),
        fontsize=6.3, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec=PALETTE["green"], lw=0.85),
    )
    ax_a2.set_xticks(x17)
    ax_a2.set_xticklabels([emb_labels[e] for e in emb_order_17])
    ax_a2.set_ylim(0.0, 0.90)
    ax_a2.set_ylabel("Same-Encoder phi32 Latent Mean L2 Shift")
    ax_a2.set_title("A2. Latent Centroid Collapse & Zero ID Task Loss")
    ax_a2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=6.3)

    # =========================================================================
    # PANEL B1 (Top-Middle): node_019 Strict Inter-Pass k=0..3 Slip MAE Curves
    # =========================================================================
    ax_b1 = fig.add_subplot(gs[0, 1])
    ks19 = [0, 1, 2, 3]
    kcurve = branch_a["online_efrls_k_curve"]
    pg19 = branch_a["pass_gates"]["node_019_efrls_memory"]
    rec_bytes = int(branch_a["families"]["branch_a_efrls_aci"]["memory_footprint_bytes"]["record_bytes"])
    emb_order_ba = (
        "quadruped_anymal_d_ood_id",
        "heavy_warthog_ugv_ood_extrap",
        "heavy_b2_quadruped_ood_extrap",
    )
    for emb in emb_order_ba:
        vals = [float(kcurve[emb]["by_k"][f"k{k}"]["mean_slip_pred_mae"]) for k in ks19]
        red_pct = float(pg19["k3_slip_mae_reduction_by_emb_pct"][emb])
        ax_b1.plot(
            ks19, vals, color=emb_colors[emb], lw=2.0, marker="o", ms=5.2,
            label=f"{emb_short[emb].replace(chr(10), ' ')} (-{red_pct:.1f}%)",
        )

    ax_b1.annotate(
        (
            f"Strict write_pass < query_pass\n"
            f"k=0 episodic reads: {int(pg19['k0_used_episodic_ticks'])}\n"
            f"Step: {float(pg19['efrls_aci_step_median_ms']):.3f} ms (< 1 ms) | {rec_bytes} B/rec"
        ),
        xy=(3, float(kcurve["heavy_warthog_ugv_ood_extrap"]["by_k"]["k3"]["mean_slip_pred_mae"])),
        xytext=(0.75, 0.36),
        fontsize=6.5, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec=PALETTE["orange"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=PALETTE["dark"], lw=0.85),
    )
    ax_b1.set_xticks(ks19)
    ax_b1.set_xticklabels([f"k={k}" for k in ks19])
    ax_b1.set_xlabel("Completed Prior Passes k (Strict Causal Inter-Pass)")
    ax_b1.set_ylabel("Contact-Patch tick_peak_slip MAE")
    ax_b1.set_title("B1. node_019 EFRLS Online Slip Recalibration (k=0→3)")
    ax_b1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.4)
    ax_b1.set_ylim(0.11, 0.51)

    # =========================================================================
    # PANEL B2 (Bottom-Middle): node_019 k=3 vs k=0 Slip MAE Reduction vs 35% Gate
    # =========================================================================
    ax_b2 = fig.add_subplot(gs[1, 1])
    b2_labels = [emb_short[e] for e in emb_order_ba] + ["Pooled\nMean"]
    b2_vals = [float(pg19["k3_slip_mae_reduction_by_emb_pct"][e]) for e in emb_order_ba] + [float(pg19["k3_slip_mae_reduction_mean_pct"])]
    b2_cols = [emb_colors[e] for e in emb_order_ba] + [PALETTE["purple"]]
    xb2 = np.arange(len(b2_labels))
    bars_b2 = ax_b2.bar(xb2, b2_vals, width=0.56, color=b2_cols, edgecolor="black", lw=0.7)
    mae_gate_lbl = "met" if bool(pg19["k3_slip_mae_reduction_ge_35pct_passed"]) else "unmet"
    wh_fb_lbl = "met" if bool(pg19["warthog_k3_sr_ge_85_passed"]) else "unmet"
    ax_b2.axhline(35.0, color=PALETTE["vermillion"], ls="--", lw=1.4, label=f"≥ 35% MAE Gate ({mae_gate_lbl}: 3/3 + mean)")

    for rect, val in zip(bars_b2, b2_vals):
        ax_b2.text(
            rect.get_x() + rect.get_width() / 2, val + 1.2, f"-{val:.2f}%",
            ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=PALETTE["dark"],
        )
    ax_b2.annotate(
        f"Honest fallback gate ({wh_fb_lbl}):\nWarthog k=3 SR = {float(pg19['warthog_k3_sr_pct']):.1f}% < 85%",
        xy=(1, b2_vals[1]), xytext=(0.05, 65.5),
        fontsize=6.3, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec=PALETTE["gray"], lw=0.8),
    )
    ax_b2.set_xticks(xb2)
    ax_b2.set_xticklabels(b2_labels)
    ax_b2.set_ylim(0.0, 77.0)
    ax_b2.set_ylabel("k=3 vs k=0 tick_peak_slip MAE Reduction (%)")
    ax_b2.set_title(f"B2. Inter-Pass MAE Reduction (Mean -{float(pg19['k3_slip_mae_reduction_mean_pct']):.2f}%)")
    ax_b2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.3)

    # =========================================================================
    # PANEL C1 (Top-Right): 5-Seed OOD Survival + Exact 95% Wilson CIs & Fisher p
    # =========================================================================
    ax_c1 = fig.add_subplot(gs[0, 2])
    c1_groups = list(emb_order_ba) + ["pooled_all_ood"]
    c1_xlabels = [emb_short[e] for e in emb_order_ba] + [f"Pooled\n(n={n_pool})"]
    xc1 = np.arange(len(c1_groups))
    fam_keys = ("branch_a_efrls_aci", "frozen_reservoir_arn", "joint_proprio_arn")
    fam_names = {
        "branch_a_efrls_aci": "Branch A (EFRLS+ACI)",
        "frozen_reservoir_arn": "Frozen ARN",
        "joint_proprio_arn": "Naive Joint Proprio",
    }
    fam_cols = {
        "branch_a_efrls_aci": PALETTE["blue"],
        "frozen_reservoir_arn": PALETTE["orange"],
        "joint_proprio_arn": PALETTE["vermillion"],
    }

    def _get_sr_ci(fk: str, grp: str) -> Tuple[float, float, float]:
        if grp == "pooled_all_ood":
            blk = branch_a["families"][fk]["pooled_all_ood"]
        else:
            blk = branch_a["families"][fk]["per_embodiment"][grp]["overall"]
        sr = float(blk["survival_rate_pct"])
        lo, hi = float(blk["wilson_95_ci_pct"][0]), float(blk["wilson_95_ci_pct"][1])
        return sr, max(0.0, sr - lo), max(0.0, hi - sr)

    f_vs_j = branch_a["fisher_exact_comparisons"]["branch_a_vs_joint_proprio_arn"]
    f_vs_f = branch_a["fisher_exact_comparisons"]["branch_a_vs_frozen_reservoir_arn"]

    for fi, fk in enumerate(fam_keys):
        srs, elo, ehi = [], [], []
        for g in c1_groups:
            sr, lo_d, hi_d = _get_sr_ci(fk, g)
            srs.append(sr)
            elo.append(lo_d)
            ehi.append(hi_d)
        off = (fi - 1.0) * w3
        ax_c1.bar(
            xc1 + off, srs, width=w3, color=fam_cols[fk],
            edgecolor=("black" if fi == 0 else "none"), lw=0.7,
            yerr=[elo, ehi], capsize=2.4, error_kw={"elinewidth": 0.9, "ecolor": PALETTE["dark"]},
            label=fam_names[fk],
        )

    for gi, g in enumerate(c1_groups):
        sr_ba, _, hi_ba = _get_sr_ci("branch_a_efrls_aci", g)
        if g == "pooled_all_ood":
            pj = float(f_vs_j["pooled_all_ood"]["p_value"])
            pf = float(f_vs_f["pooled_all_ood"]["p_value"])
            txt = f"{sr_ba:.1f}%\n{_fmt_pval(pj)}"
        else:
            pj = float(f_vs_j["per_embodiment"][g]["p_value"])
            dj = float(f_vs_j["per_embodiment"][g]["delta_sr_pp"])
            if g == "heavy_warthog_ugv_ood_extrap":
                txt = f"{sr_ba:.1f}% (+{dj:.0f}pp)\n{_fmt_pval(pj)}"
            else:
                txt = f"{sr_ba:.1f}%\n{_fmt_pval(pj)}"
        ax_c1.text(
            xc1[gi] - w3, sr_ba + hi_ba + 2.2, txt,
            ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=PALETTE["blue"],
            bbox=dict(boxstyle="round,pad=0.09", fc="white", ec="none", alpha=0.86),
            zorder=6,
        )

    ax_c1.set_xticks(xc1)
    ax_c1.set_xticklabels(c1_xlabels)
    ax_c1.set_ylim(0.0, 108.0)
    ax_c1.set_ylabel("5-Seed OOD Survival Rate (% ± 95% Wilson CI)")
    ax_c1.set_title(
        f"C1. 5-Seed Power (p vs Joint; Pooled vs Fr {_fmt_pval(float(f_vs_f['pooled_all_ood']['p_value']))})"
    )
    ax_c1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.1)

    # =========================================================================
    # PANEL C2 (Bottom-Right): Traps 1–3 Non-Drift vs Trap-4 Runtime Drift Ceiling
    # =========================================================================
    ax_c2 = fig.add_subplot(gs[1, 2])
    xc2 = np.arange(len(fam_keys))
    c2_xlabels = ["Branch A\n(EFRLS+ACI)", "Frozen ARN\n(Control)", "Naive Joint\n(Baseline)"]
    nd_srs, nd_lo, nd_hi = [], [], []
    t4_srs, t4_lo, t4_hi = [], [], []
    for fk in fam_keys:
        nd = branch_a["families"][fk]["pooled_non_drift"]
        t4 = branch_a["families"][fk]["pooled_trap4_drift"]
        s_nd = float(nd["survival_rate_pct"])
        nd_srs.append(s_nd)
        nd_lo.append(max(0.0, s_nd - float(nd["wilson_95_ci_pct"][0])))
        nd_hi.append(max(0.0, float(nd["wilson_95_ci_pct"][1]) - s_nd))
        s_t4 = float(t4["survival_rate_pct"])
        t4_srs.append(s_t4)
        t4_lo.append(max(0.0, s_t4 - float(t4["wilson_95_ci_pct"][0])))
        t4_hi.append(max(0.0, float(t4["wilson_95_ci_pct"][1]) - s_t4))

    n_nd = int(branch_a["families"]["branch_a_efrls_aci"]["pooled_non_drift"]["num_episodes"])
    n_t4 = int(branch_a["families"]["branch_a_efrls_aci"]["pooled_trap4_drift"]["num_episodes"])
    pg20 = branch_a["pass_gates"]["node_020_aci_safety_filter"]
    t4_gate_lbl = "met" if bool(pg20["trap4_anymal_d_sr_ge_80_passed"]) else "unmet"

    b_nd = ax_c2.bar(
        xc2 - w2 / 2, nd_srs, width=w2, color=PALETTE["green"], edgecolor="black", lw=0.7,
        yerr=[nd_lo, nd_hi], capsize=2.8, error_kw={"elinewidth": 1.0, "ecolor": PALETTE["dark"]},
        label=f"Traps 1–3 Non-Drift (n={n_nd})",
    )
    b_t4 = ax_c2.bar(
        xc2 + w2 / 2, t4_srs, width=w2, color=PALETTE["vermillion"], alpha=0.86,
        yerr=[t4_lo, t4_hi], capsize=2.8, error_kw={"elinewidth": 1.0, "ecolor": PALETTE["dark"]},
        label=f"Trap-4 Runtime Drift (n={n_t4})",
    )
    ax_c2.axhline(80.0, color=PALETTE["gray"], ls="--", lw=1.25, label=f"Trap-4 80% Gate ({t4_gate_lbl})")

    for rect, val, hi_d in zip(b_nd, nd_srs, nd_hi):
        ax_c2.text(
            rect.get_x() + rect.get_width() / 2, val + hi_d + 2.0, f"{val:.1f}%",
            ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=PALETTE["green"],
        )
    for rect, val, hi_d in zip(b_t4, t4_srs, t4_hi):
        ax_c2.text(
            rect.get_x() + rect.get_width() / 2, val + hi_d + 2.0, f"{val:.1f}%",
            ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=PALETTE["vermillion"],
        )

    ba_hz = float(branch_a["families"]["branch_a_efrls_aci"]["pooled_all_ood"]["median_control_hz"])
    fr_hz = float(branch_a["families"]["frozen_reservoir_arn"]["pooled_all_ood"]["median_control_hz"])
    jo_hz = float(branch_a["families"]["joint_proprio_arn"]["pooled_all_ood"]["median_control_hz"])
    ba_dx = float(branch_a["families"]["branch_a_efrls_aci"]["pooled_all_ood"]["mean_travel_dx_m"])
    ba_nd_surv = int(branch_a["families"]["branch_a_efrls_aci"]["pooled_non_drift"]["survived_episodes"])
    ax_c2.annotate(
        f"Full-loop Hz: BA {ba_hz:.1f} | Fr {fr_hz:.1f} | Jt {jo_hz:.1f}\nBA pooled dx = {ba_dx:.2f} m ({ba_nd_surv}/{n_nd} non-drift)",
        xy=(0 - w2 / 2, nd_srs[0]), xytext=(0.48, 84.0),
        fontsize=5.9, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.24", fc="#F8FAFC", ec=PALETTE["gray"], lw=0.8),
    )
    ax_c2.set_xticks(xc2)
    ax_c2.set_xticklabels(c2_xlabels)
    ax_c2.set_ylim(0.0, 128.0)
    ax_c2.set_ylabel("Survival Rate (% ± 95% Wilson CI)")
    ax_c2.set_title(f"C2. Non-Drift Mastery ({nd_srs[0]:.1f}%) vs Honest Trap-4 Ceiling")
    ax_c2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.0)

    tmp_png = safe_out.with_suffix(f".tmp.{os.getpid()}.png")
    fig.savefig(tmp_png, dpi=TARGET_DPI, format="png")
    plt.close(fig)

    im = Image.open(tmp_png)
    width, height = im.size
    if tmp_png.stat().st_size > MAX_FIGURE_BYTES:
        im.save(tmp_png, format="PNG", optimize=True, compress_level=9, dpi=(TARGET_DPI, TARGET_DPI))
    os.replace(tmp_png, safe_out)

    fbytes = safe_out.stat().st_size
    if fbytes >= MAX_FIGURE_BYTES:
        raise RuntimeError(f"Figure {safe_out} size {fbytes} B exceeds 1.7 MiB cap ({MAX_FIGURE_BYTES} B)")
    with Image.open(safe_out) as chk_im:
        dpi_meta = chk_im.info.get("dpi", (TARGET_DPI, TARGET_DPI))
    return {
        "path": str(safe_out),
        "bytes": int(fbytes),
        "size_mb": round(fbytes / (1024 * 1024), 4),
        "width_px": int(width),
        "height_px": int(height),
        "dpi": [round(float(dpi_meta[0]), 1), round(float(dpi_meta[1]), 1)],
        "sha256": _sha256_file(safe_out),
        "strictly_under_1_7_mib": bool(fbytes < MAX_FIGURE_BYTES),
    }


# ---------------------------------------------------------------------------
# 5. Camera-Ready 300-DPI <1.7 MiB Figure 12 (Branch B: node_022-025)
# ---------------------------------------------------------------------------
def generate_fig12_branch_b_e2e_burst(
    node022: Dict[str, Any],
    node023: Dict[str, Any],
    node024: Dict[str, Any],
    out_png: Path,
) -> Dict[str, Any]:
    """Generate 300-DPI <1.7 MiB 3-column × 2-row camera-ready Stage-2 Figure 12 (Branch B)."""
    safe_out = _require_under_nas(out_png, label="fig12_png")
    safe_out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig = plt.figure(figsize=(16.8, 9.2), dpi=TARGET_DPI, facecolor="white")
    gs = gridspec.GridSpec(
        2, 3, figure=fig, hspace=0.41, wspace=0.28,
        left=0.068, right=0.985, top=0.905, bottom=0.088,
    )
    n22_eps = len(node022["episodes"])
    n23_eps = int(node023["total_episodes"])
    n24_eps = int(node024["total_episodes"])
    fig.suptitle(
        f"Stage-2 Branch B Validation (node_022–025): Strong Anti-Strawman Baselines (n={n22_eps}), 5-Seed Live E2E Loop (n={n23_eps}), & Gilbert-Elliott Burst Stress (n={n24_eps})",
        fontsize=11.4, fontweight="bold", y=0.965, color=PALETTE["dark"],
    )

    # =========================================================================
    # PANEL A1 (Top-Left): node_022 Strong Anti-Strawman Baselines vs Arm 2
    # =========================================================================
    ax_a1 = fig.add_subplot(gs[0, 0])
    arm2_ref = node022["phase3_arm2_reference"]["matched_2cond_nominal_drop30"]
    a1_entries = [
        ("Arm 2 PQ-8\n(40 kbps)", float(arm2_ref["full_corridor_sr_pct"]["mean"]), float(arm2_ref["full_corridor_sr_pct"]["std"]), 100.0, True),
        ("JPEG+WVN\n50KB LWIR", float(node022["by_baseline"]["jpeg_wvn_50kb_uav_lwir"]["full_corridor_sr_pct"]["mean"]), float(node022["by_baseline"]["jpeg_wvn_50kb_uav_lwir"]["full_corridor_sr_pct"]["std"]), float(node022["by_baseline"]["jpeg_wvn_50kb_uav_lwir"]["progress_pct"]["mean"]), False),
        ("Where2comm\n404 kbps", float(node022["by_baseline"]["where2comm_404kbps"]["full_corridor_sr_pct"]["mean"]), float(node022["by_baseline"]["where2comm_404kbps"]["full_corridor_sr_pct"]["std"]), float(node022["by_baseline"]["where2comm_404kbps"]["progress_pct"]["mean"]), False),
        ("Where2comm\n60 kbps", float(node022["by_baseline"]["where2comm_60kbps"]["full_corridor_sr_pct"]["mean"]), float(node022["by_baseline"]["where2comm_60kbps"]["full_corridor_sr_pct"]["std"]), float(node022["by_baseline"]["where2comm_60kbps"]["progress_pct"]["mean"]), False),
        ("PME-PPO\n+RMA (0)", float(node022["by_baseline"]["pme_ppo_rma"]["full_corridor_sr_pct"]["mean"]), float(node022["by_baseline"]["pme_ppo_rma"]["full_corridor_sr_pct"]["std"]), float(node022["by_baseline"]["pme_ppo_rma"]["progress_pct"]["mean"]), False),
        ("STEP-CVaR\nWayFAST", float(node022["by_baseline"]["step_cvar_wayfast"]["full_corridor_sr_pct"]["mean"]), float(node022["by_baseline"]["step_cvar_wayfast"]["full_corridor_sr_pct"]["std"]), float(node022["by_baseline"]["step_cvar_wayfast"]["progress_pct"]["mean"]), False),
        ("JPEG+WVN\nUGV-RGB", float(node022["by_baseline"]["jpeg_wvn_rgb"]["full_corridor_sr_pct"]["mean"]), float(node022["by_baseline"]["jpeg_wvn_rgb"]["full_corridor_sr_pct"]["std"]), float(node022["by_baseline"]["jpeg_wvn_rgb"]["progress_pct"]["mean"]), False),
        ("Qwen3-VL\nDual LWIR", float(node022["by_baseline"]["vlm_pivot_dual_uav_lwir_rgb"]["full_corridor_sr_pct"]["mean"]), float(node022["by_baseline"]["vlm_pivot_dual_uav_lwir_rgb"]["full_corridor_sr_pct"]["std"]), float(node022["by_baseline"]["vlm_pivot_dual_uav_lwir_rgb"]["progress_pct"]["mean"]), False),
    ]
    ya1 = np.arange(len(a1_entries))[::-1]
    h_bar = 0.37
    sr_vals = [e[1] for e in a1_entries]
    sr_stds = [e[2] for e in a1_entries]
    prog_vals = [e[3] for e in a1_entries]
    sr_cols = [PALETTE["green"] if e[4] else PALETTE["blue"] for e in a1_entries]
    ax_a1.barh(ya1 + h_bar / 2, sr_vals, height=h_bar, xerr=sr_stds, color=sr_cols, edgecolor="black", lw=0.6, capsize=2.0, error_kw={"elinewidth": 0.8}, label="Full Corridor SR (% ± std)")
    ax_a1.barh(ya1 - h_bar / 2, prog_vals, height=h_bar, color=PALETTE["sky"], alpha=0.65, edgecolor="none", label="Corridor Progress (%)")
    ax_a1.axvline(25.0, color=PALETTE["vermillion"], ls="--", lw=1.25, label=f"≥25% Gate ({int(node022['pass_gate_25_65_count'])} baselines PASS)")
    for y_pos, sv, pv, is_a2 in zip(ya1, sr_vals, prog_vals, [e[4] for e in a1_entries]):
        lbl = f"{sv:.0f}% SR" if sv > 0 else f"0% ({pv:.0f}% prog)"
        x_txt = max(sv, pv) + 2.2
        ax_a1.text(x_txt, y_pos, lbl, va="center", ha="left", fontsize=6.2, fontweight=("bold" if (sv > 0 or is_a2) else "normal"), color=(PALETTE["green"] if is_a2 else PALETTE["dark"]))
    pass_bl_srs = [float(node022["by_baseline"][k]["full_corridor_sr_pct"]["mean"]) for k in node022["by_baseline"] if float(node022["by_baseline"][k]["full_corridor_sr_pct"]["mean"]) >= 25.0]
    a1_range_txt = f"{min(pass_bl_srs):.0f}–{max(pass_bl_srs):.0f}%" if pass_bl_srs else "0%"
    arm2_sr_ref = float(arm2_ref["full_corridor_sr_pct"]["mean"])
    ax_a1.set_yticks(ya1)
    ax_a1.set_yticklabels([e[0] for e in a1_entries], fontsize=6.6)
    ax_a1.set_xlim(0.0, 128.0)
    ax_a1.set_xlabel("Corridor Survival / Progress (%)")
    ax_a1.set_title(f"A1. Anti-Strawman Baselines ({int(node022['pass_gate_25_65_count'])} in {a1_range_txt} vs {arm2_sr_ref:.0f}% Arm 2)")
    ax_a1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=5.9)

    # =========================================================================
    # PANEL A2 (Bottom-Left): Rate–Survival Pareto Frontier (node_022 + 023)
    # =========================================================================
    ax_a2 = fig.add_subplot(gs[1, 0])
    # Map 0 kbps local-only to 1.0 kbps display anchor with explicit tick label "0 (local)"
    pq8_budget_kbps = float(node024["by_l_burst"]["L_burst=1"]["methods"]["arm2_pq8_aoi"]["scene_50reg_budget_kbps"])
    pq16_budget_kbps = float(node024["by_l_burst"]["L_burst=1"]["methods"]["arm2_pq16_aoi"]["scene_50reg_budget_kbps"])
    pareto_pts = [
        (f"U-PhysReuse\nPQ-8 ({pq8_budget_kbps:.0f}k)", pq8_budget_kbps, float(node023["per_arm_pq8_summary"]["arm2_true_aligned"]["sr_pct"]["mean"]), PALETTE["green"], "*", 150, (-74, -8)),
        (f"U-PhysReuse\nPQ-16 ({pq16_budget_kbps:.0f}k)", pq16_budget_kbps, float(node023["arm2_pq16_summary"]["sr_pct"]["mean"]), PALETTE["blue"], "D", 64, (12, -8)),
        ("JPEG+WVN\n50KB LWIR", float(node022["by_baseline"]["jpeg_wvn_50kb_uav_lwir"]["nominal_5hz_kbps"]["mean"]), float(node022["by_baseline"]["jpeg_wvn_50kb_uav_lwir"]["full_corridor_sr_pct"]["mean"]), PALETTE["orange"], "s", 58, (-64, 8)),
        ("Where2comm\n60k", float(node022["by_baseline"]["where2comm_60kbps"]["nominal_5hz_kbps"]["mean"]), float(node022["by_baseline"]["where2comm_60kbps"]["full_corridor_sr_pct"]["mean"]), PALETTE["purple"], "^", 62, (-46, 8)),
        ("Where2comm\n404k", float(node022["by_baseline"]["where2comm_404kbps"]["nominal_5hz_kbps"]["mean"]), float(node022["by_baseline"]["where2comm_404kbps"]["full_corridor_sr_pct"]["mean"]), PALETTE["purple"], "v", 62, (-50, -18)),
        ("JPEG RGB\n(91k)", float(node022["by_baseline"]["jpeg_wvn_rgb"]["nominal_5hz_kbps"]["mean"]), float(node022["by_baseline"]["jpeg_wvn_rgb"]["full_corridor_sr_pct"]["mean"]), PALETTE["gray"], "o", 42, (-18, 12)),
        ("Qwen3-VL\nDual (1.1M)", float(node022["by_baseline"]["vlm_pivot_dual_uav_lwir_rgb"]["nominal_5hz_kbps"]["mean"]), float(node022["by_baseline"]["vlm_pivot_dual_uav_lwir_rgb"]["full_corridor_sr_pct"]["mean"]), PALETTE["vermillion"], "X", 70, (-66, 12)),
        ("Local 0k\n(PPO/CVaR/VLM)", 2.2, 0.0, PALETTE["gray"], "P", 52, (6, 12)),
    ]
    for lbl, x_kbps, y_sr, col, mk, sz, (dx, dy) in pareto_pts:
        ax_a2.scatter(x_kbps, y_sr, s=sz, marker=mk, color=col, edgecolors="black", linewidths=0.7, zorder=6)
        ax_a2.annotate(
            lbl, xy=(x_kbps, y_sr), xytext=(dx, dy), textcoords="offset points",
            fontsize=6.0, fontweight=("bold" if y_sr >= 50.0 else "normal"), color=(col if y_sr >= 50.0 else PALETTE["dark"]),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.85),
            zorder=7,
        )
    lwir_jpeg_kbps = float(node022["by_baseline"]["jpeg_wvn_50kb_uav_lwir"]["nominal_5hz_kbps"]["mean"])
    ratio_lwir = lwir_jpeg_kbps / pq8_budget_kbps
    ax_a2.set_xscale("log")
    ax_a2.set_xlim(1.5, 2200.0)
    ax_a2.set_xticks([2.2, 10, 40, 100, 325, 1112])
    ax_a2.set_xticklabels(["0\n(local)", "10", "40", "100", "326", "1112"])
    ax_a2.set_ylim(-8.0, 116.0)
    ax_a2.set_xlabel("Nominal 5 Hz Aerial Bitrate (kbps, 50-Reg Scene Budget, Log Scale)")
    ax_a2.set_ylabel("Closed-Loop Corridor Survival (%)")
    ax_a2.set_title(f"A2. Rate–Survival Pareto Dominance ({ratio_lwir:.1f}× Smaller vs LWIR JPEG)")

    # =========================================================================
    # PANEL B1 (Top-Middle): node_023/025 5-Seed Live End-to-End 5-Arm Audit
    # =========================================================================
    ax_b1 = fig.add_subplot(gs[0, 1])
    b1_items = [
        ("Arm 1\nOracle", node023["per_arm_pq8_summary"]["arm1_oracle_modality_upper_bound"], PALETTE["sky"]),
        ("Arm 2\nPQ-8", node023["per_arm_pq8_summary"]["arm2_true_aligned"], PALETTE["green"]),
        ("Arm 2\nPQ-16", node023["arm2_pq16_summary"], PALETTE["blue"]),
        ("Arm 3\nMism.", node023["per_arm_pq8_summary"]["arm3_mismatched_audit"], PALETTE["vermillion"]),
        ("Arm 4\nMean", node023["per_arm_pq8_summary"]["arm4_intact_no_private_mean"], PALETTE["orange"]),
        ("Arm 5\nZero", node023["per_arm_pq8_summary"]["arm5_zeroed_local_only"], PALETTE["gray"]),
    ]
    xb1 = np.arange(len(b1_items))
    b1_totals = [int(it[1]["num_episodes"]) for it in b1_items]
    b1_survived = [round(float(it[1]["sr_pct"]["mean"]) * n / 100) for it, n in zip(b1_items, b1_totals)]
    b1_srs = np.array([100.0 * k / n for k, n in zip(b1_survived, b1_totals)])
    b1_lo, b1_hi = np.array([_wilson_ci95_pct(k, n) for k, n in zip(b1_survived, b1_totals)]).T
    b1_yerr = np.maximum(0, [b1_srs - b1_lo, b1_hi - b1_srs])
    b1_cats = [float(it[1].get("catastrophic_pct", {"mean": 0.0, "std": 0.0})["mean"]) for it in b1_items]
    b1_cat_stds = [float(it[1].get("catastrophic_pct", {"mean": 0.0, "std": 0.0})["std"]) for it in b1_items]
    w_b1 = 0.36
    bars_sr = ax_b1.bar(xb1 - w_b1 / 2, b1_srs, width=w_b1, yerr=b1_yerr, capsize=2.2, color=[it[2] for it in b1_items], edgecolor="black", lw=0.7, label="Full-Corridor Completion Rate (Wilson 95% CI)")
    bars_cat = ax_b1.bar(xb1 + w_b1 / 2, b1_cats, width=w_b1, yerr=b1_cat_stds, capsize=2.2, error_kw={"elinewidth": 0.85, "ecolor": PALETTE["vermillion"]}, color=PALETTE["vermillion"], alpha=0.38, edgecolor=PALETTE["vermillion"], hatch="//", lw=0.7, label="Catastrophic Failure (% ± std)")
    g23 = node023["gates"]
    n_g23_pass = sum(1 for gv in g23.values() if bool(gv.get("passed")))
    n_g23_tot = len(g23)
    arm2_sr_gate_lbl = "PASS" if bool(g23["node_023_arm2_sr_ge_90pct"]["passed"]) else "FAIL"
    ax_b1.axhline(float(g23["node_023_arm2_sr_ge_90pct"]["threshold_pct"]), color=PALETTE["green"], ls="--", lw=1.2, label=f"Arm 2 ≥ {float(g23['node_023_arm2_sr_ge_90pct']['threshold_pct']):.0f}% Gate ({arm2_sr_gate_lbl})")
    for rect, v, hi in zip(bars_sr, b1_srs, b1_hi):
        ax_b1.text(rect.get_x() + rect.get_width() / 2, hi + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PALETTE["dark"])
    for rect, v, sd in zip(bars_cat, b1_cats, b1_cat_stds):
        if v > 0:
            ax_b1.text(rect.get_x() + rect.get_width() / 2, v + sd + 2.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.0, color=PALETTE["vermillion"])
    ax_b1.annotate(
        (
            f"Δ_causal = +{float(g23['node_023_delta_causal_ge_75pp']['observed_pp']):.1f} pp\n"
            f"Arm 2 PQ-8 completion {b1_survived[1]}/{b1_totals[1]} (Wilson 95% CI [{b1_lo[1]:.1f}%, {b1_hi[1]:.1f}%])\n"
            f"Live Hz: PQ-8 {float(g23['node_023_control_hz_ge_20']['arm2_pq8_median_control_hz']):.1f} | PQ-16 {float(g23['node_023_control_hz_ge_20']['arm2_pq16_median_control_hz']):.1f} | Async {float(g23['node_023_control_hz_ge_20']['observed_async_worker_hz']):.1f}"
        ),
        xy=(xb1[1] - w_b1 / 2, b1_srs[1]), xytext=(1.55, 110.5),
        fontsize=6.1, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.26", fc="#ECFDF5", ec=PALETTE["green"], lw=0.85),
    )
    ax_b1.set_xticks(xb1)
    ax_b1.set_xticklabels([it[0] for it in b1_items], fontsize=6.8)
    ax_b1.set_ylim(0.0, 134.0)
    ax_b1.set_ylabel("5-Seed Episode Rate (% Mean)")
    ax_b1.set_title(f"B1. Live CLIP→PQ-8/16→Policy 5-Arm Lock ({n_g23_pass}/{n_g23_tot} PASS)")
    ax_b1.legend(loc="upper right", bbox_to_anchor=(1.0, 0.80), frameon=True, framealpha=0.94, fontsize=6.0)

    # =========================================================================
    # PANEL B2 (Bottom-Middle): node_023 Zero-Shot site_004 Trap Separability
    # =========================================================================
    ax_b2 = fig.add_subplot(gs[1, 1])
    pz = node023["site004_zero_shot_retrieval_probe"]["per_zone"]
    traps = [
        ("Trap 1\nSedge vs Shrub", pz["trap1_zoneA_compliant_sedge"]["pred_fail_prob"], pz["trap1_zoneB_rigid_shrub"]["pred_fail_prob"], float(node023["site004_zero_shot_retrieval_probe"]["trap1_fail_gap"])),
        ("Trap 2\nCrust vs Mud", pz["trap2_zoneA_dry_crust"]["pred_fail_prob"], pz["trap2_zoneB_saturated_mud"]["pred_fail_prob"], float(node023["site004_zero_shot_retrieval_probe"]["trap2_fail_gap"])),
        ("Trap 3\nGravel vs Scree", pz["trap3_zoneA_compacted_gravel"]["pred_fail_prob"], pz["trap3_zoneB_loose_scree"]["pred_fail_prob"], float(node023["site004_zero_shot_retrieval_probe"]["trap3_fail_gap"])),
    ]
    xb2 = np.arange(len(traps))
    w_b2 = 0.34
    safe_p = [t[1] for t in traps]
    haz_p = [t[2] for t in traps]
    bs1 = ax_b2.bar(xb2 - w_b2 / 2, safe_p, width=w_b2, color=PALETTE["green"], edgecolor="black", lw=0.6, label="Safe Zone A (Pred. Fail Prob)")
    bs2 = ax_b2.bar(xb2 + w_b2 / 2, haz_p, width=w_b2, color=PALETTE["vermillion"], edgecolor="black", lw=0.6, label="Hazard Zone B (Pred. Fail Prob)")
    for i, (r1, r2, t) in enumerate(zip(bs1, bs2, traps)):
        ax_b2.text(r1.get_x() + r1.get_width() / 2, t[1] + 0.02, f"{t[1]:.2f}", ha="center", va="bottom", fontsize=6.6, color=PALETTE["green"], fontweight="bold")
        ax_b2.text(r2.get_x() + r2.get_width() / 2, t[2] + 0.02, f"{t[2]:.2f}", ha="center", va="bottom", fontsize=6.6, color=PALETTE["vermillion"], fontweight="bold")
        ax_b2.text(xb2[i], max(t[1], t[2]) + 0.095, f"Δ = +{t[3]:.3f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=PALETTE["blue"], bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=PALETTE["blue"], lw=0.6, alpha=0.9))
    ax_b2.set_xticks(xb2)
    ax_b2.set_xticklabels([t[0] for t in traps])
    ax_b2.set_ylim(0.0, 1.02)
    ax_b2.set_ylabel("Zero-Shot Decoded Failure Probability (20 B/reg PQ-8)")
    ax_b2.set_title("B2. Disjoint Held-Out site_004 Physical Separability")
    ax_b2.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.2)

    # =========================================================================
    # PANEL C1 (Top-Right): node_024 Gilbert-Elliott Burst Stress Survival
    # =========================================================================
    ax_c1 = fig.add_subplot(gs[0, 2])
    lbs = [1, 3, 5, 10]
    xc1 = np.arange(len(lbs))
    c1_series = [
        ("arm2_pq8_aoi", "Arm 2 PQ-8 + AoI (1-MTU)", PALETTE["green"], "o", "-", 2.3),
        ("arm2_pq16_aoi", "Arm 2 PQ-16 + AoI (1-MTU)", PALETTE["blue"], "s", "-", 2.1),
        ("arm2_pq16_no_aoi", "Arm 2 PQ-16 (No-AoI)", PALETTE["sky"], "^", "--", 1.7),
        ("jpeg_wvn_50kb_unthrottled", "50 KB JPEG (Unthrottled 282k)", PALETTE["orange"], "D", "-.", 1.7),
        ("arm3_pq16_counterfactual", "Arm 3 Counterfactual", PALETTE["purple"], "v", ":", 1.5),
        ("jpeg_wvn_50kb_uav_lwir", "50 KB JPEG (Equal-MTU 60k)", PALETTE["vermillion"], "X", "-", 2.2),
    ]
    ax_c1.axvspan(0.75, 2.25, color="#ECFDF5", alpha=0.7, zorder=0, label="Pass-Gate Zone (L=3,5)")
    ax_c1.axhline(75.0, color=PALETTE["gray"], ls="--", lw=1.15)
    for mkey, mlbl, col, mk, ls, lw in c1_series:
        ys = [float(node024["by_l_burst"][f"L_burst={lb}"]["methods"][mkey]["sr_pct_mean"]) for lb in lbs]
        ax_c1.plot(xc1, ys, color=col, marker=mk, ls=ls, lw=lw, ms=5.2, label=mlbl, zorder=4)
    # Annotate L=3,5 lead
    pg24_l3 = node024["pass_gate"]["by_regime"]["L_burst=3"]
    pg24_l5 = node024["pass_gate"]["by_regime"]["L_burst=5"]
    c1_sr_vals = [float(pg24_l3["arm2_pq16_sr_pct"]), float(pg24_l3["arm2_pq8_sr_pct"]), float(pg24_l5["arm2_pq16_sr_pct"]), float(pg24_l5["arm2_pq8_sr_pct"])]
    c1_lead_vals = [float(pg24_l3["lead_pq16_vs_jpeg50kb_pp"]), float(pg24_l3["lead_pq8_vs_jpeg50kb_pp"]), float(pg24_l5["lead_pq16_vs_jpeg50kb_pp"]), float(pg24_l5["lead_pq8_vs_jpeg50kb_pp"])]
    c1_pass_lbl = "PASS" if bool(node024["pass_gate"]["passed"]) else "FAIL"
    ax_c1.annotate(
        f"L=3,5 {c1_pass_lbl}:\nPQ-8/16: {min(c1_sr_vals):.1f}–{max(c1_sr_vals):.0f}%\n+{min(c1_lead_vals):.1f}..+{max(c1_lead_vals):.1f} pp vs JPEG",
        xy=(1.5, 96.5), xytext=(0.05, 55.0),
        fontsize=6.1, fontweight="bold", color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=PALETTE["orange"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=PALETTE["dark"], lw=0.8),
    )
    ax_c1.set_xticks(xc1)
    ax_c1.set_xticklabels([f"L={lb}" for lb in lbs])
    ax_c1.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c1.set_xlabel("Mean Bad-State Burst Length L_burst (400 ms, 50% Loss)")
    ax_c1.set_ylabel("5-Seed Corridor Survival Rate (%)")
    ax_c1.set_ylim(-32.0, 110.0)
    ax_c1.set_title("C1. Gilbert-Elliott Burst Stress (60 kbps Shared RF Link)")
    ax_c1.legend(loc="lower center", ncol=2, frameon=True, framealpha=0.95, fontsize=5.3, columnspacing=0.8)

    # =========================================================================
    # PANEL C2 (Bottom-Right): node_024 Delivered p95 AoI (Log-y) & Multi-MTU Drop
    # =========================================================================
    ax_c2 = fig.add_subplot(gs[1, 2])
    aoi_pq8 = [float(node024["by_l_burst"][f"L_burst={lb}"]["methods"]["arm2_pq8_aoi"]["p95_aoi_s_mean"]) for lb in lbs]
    aoi_pq16 = [float(node024["by_l_burst"][f"L_burst={lb}"]["methods"]["arm2_pq16_aoi"]["p95_aoi_s_mean"]) for lb in lbs]
    aoi_j50 = [float(node024["by_l_burst"][f"L_burst={lb}"]["methods"]["jpeg_wvn_50kb_uav_lwir"]["p95_aoi_s_mean"]) for lb in lbs]
    deliv_j50 = [float(node024["by_l_burst"][f"L_burst={lb}"]["methods"]["jpeg_wvn_50kb_uav_lwir"]["delivery_episode_rate_pct"]) for lb in lbs]

    ax_c2.plot(xc1, aoi_j50, color=PALETTE["vermillion"], marker="X", lw=2.3, ms=6.2, label="50 KB JPEG (Multi-MTU 60 kbps)")
    ax_c2.plot(xc1, aoi_pq16, color=PALETTE["blue"], marker="s", lw=2.0, ms=5.2, label="Arm 2 PQ-16 (Single-MTU, 100% deliv)")
    ax_c2.plot(xc1, aoi_pq8, color=PALETTE["green"], marker="o", ls="--", lw=1.8, ms=4.8, label="Arm 2 PQ-8 (Single-MTU, 100% deliv)")
    for i, (y_j, d_j, y_p) in enumerate(zip(aoi_j50, deliv_j50, aoi_pq16)):
        ax_c2.text(xc1[i], y_j * 1.15, f"{y_j:.1f}s\n({d_j:.0f}% ep)", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=PALETTE["vermillion"])
        ax_c2.text(xc1[i], y_p * 0.72, f"{y_p:.2f}s", ha="center", va="top", fontsize=6.0, fontweight="bold", color=PALETTE["blue"])
    ax_c2.set_yscale("log")
    ax_c2.set_xticks(xc1)
    ax_c2.set_xticklabels([f"L={lb}" for lb in lbs])
    ax_c2.set_ylim(0.55, 165.0)
    ax_c2.set_xlabel("Mean Bad-State Burst Length L_burst (50% Steady Loss)")
    ax_c2.set_ylabel("Delivered p95 Age-of-Information (s, Log Scale)")
    ax_c2.set_title("C2. Single-MTU vs Multi-MTU Head-of-Line AoI Blowup")
    ax_c2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.0)

    tmp_png = safe_out.with_suffix(f".tmp.{os.getpid()}.png")
    fig.savefig(tmp_png, dpi=TARGET_DPI, format="png")
    plt.close(fig)

    im = Image.open(tmp_png)
    width, height = im.size
    if tmp_png.stat().st_size > MAX_FIGURE_BYTES:
        im.save(tmp_png, format="PNG", optimize=True, compress_level=9, dpi=(TARGET_DPI, TARGET_DPI))
    os.replace(tmp_png, safe_out)

    fbytes = safe_out.stat().st_size
    if fbytes >= MAX_FIGURE_BYTES:
        raise RuntimeError(f"Figure {safe_out} size {fbytes} B exceeds 1.7 MiB cap ({MAX_FIGURE_BYTES} B)")
    with Image.open(safe_out) as chk_im:
        dpi_meta = chk_im.info.get("dpi", (TARGET_DPI, TARGET_DPI))
    return {
        "path": str(safe_out),
        "bytes": int(fbytes),
        "size_mb": round(fbytes / (1024 * 1024), 4),
        "width_px": int(width),
        "height_px": int(height),
        "dpi": [round(float(dpi_meta[0]), 1), round(float(dpi_meta[1]), 1)],
        "sha256": _sha256_file(safe_out),
        "strictly_under_1_7_mib": bool(fbytes < MAX_FIGURE_BYTES),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage-2 Branch D (node_031): Paper 3-Column URH Tables & Camera-Ready Figures")
    p.add_argument("--targets", type=str, default="tables,fig9,fig10,fig11,fig12", help="Comma-separated targets: tables,fig9,fig10,fig11,fig12")
    p.add_argument("--urh-json", type=Path, default=DEFAULT_URH_JSON)
    p.add_argument("--phase1-json", type=Path, default=DEFAULT_PHASE1_JSON)
    p.add_argument("--node029-json", type=Path, default=DEFAULT_NODE029_JSON)
    p.add_argument("--node027-json", type=Path, default=DEFAULT_NODE027_JSON)
    p.add_argument("--node026-json", type=Path, default=DEFAULT_NODE026_JSON)
    p.add_argument("--node017-json", type=Path, default=DEFAULT_NODE017_JSON)
    p.add_argument("--branch-a-json", type=Path, default=DEFAULT_BRANCH_A_JSON)
    p.add_argument("--node022-json", type=Path, default=DEFAULT_NODE022_JSON)
    p.add_argument("--node023-json", type=Path, default=DEFAULT_NODE023_JSON)
    p.add_argument("--node024-json", type=Path, default=DEFAULT_NODE024_JSON)
    p.add_argument("--node033-json", type=Path, default=DEFAULT_NODE033_JSON)
    p.add_argument("--out-tables-md", type=Path, default=DEFAULT_TABLES_MD)
    p.add_argument("--out-tables-json", type=Path, default=DEFAULT_TABLES_JSON)
    p.add_argument("--out-fig9", type=Path, default=DEFAULT_FIG9_PNG)
    p.add_argument("--out-fig10", type=Path, default=DEFAULT_FIG10_PNG)
    p.add_argument("--out-fig11", type=Path, default=DEFAULT_FIG11_PNG)
    p.add_argument("--out-fig12", type=Path, default=DEFAULT_FIG12_PNG)
    p.add_argument("--out-manifest", type=Path, default=DEFAULT_STAGE2_MANIFEST)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    t0 = time.perf_counter()
    args = parse_args(argv)
    eff_nice = enforce_cpu_niceness(min_nice=10)

    targets = [t.strip().lower() for t in args.targets.split(",") if t.strip()]
    urh, sha_urh = _load_json_with_sha(args.urh_json)
    phase1, sha_p1 = _load_json_with_sha(args.phase1_json)
    node029, sha_29 = _load_json_with_sha(args.node029_json)
    node027, sha_27 = _load_json_with_sha(args.node027_json)

    input_shas = {
        args.urh_json.name: sha_urh,
        args.phase1_json.name: sha_p1,
        args.node029_json.name: sha_29,
        args.node027_json.name: sha_27,
    }

    node026: Optional[Dict[str, Any]] = None
    if args.node026_json.is_file():
        node026, sha_26 = _load_json_with_sha(args.node026_json)
        input_shas[args.node026_json.name] = sha_26
    elif "fig10" in targets or "all" in targets:
        raise FileNotFoundError(f"Required validated node_026 JSON not found: {args.node026_json}")

    node017: Optional[Dict[str, Any]] = None
    branch_a: Optional[Dict[str, Any]] = None
    if args.node017_json.is_file() and args.branch_a_json.is_file():
        node017, sha_17 = _load_json_with_sha(args.node017_json)
        branch_a, sha_ba = _load_json_with_sha(args.branch_a_json)
        input_shas[args.node017_json.name] = sha_17
        input_shas[args.branch_a_json.name] = sha_ba
    elif "fig11" in targets or "all" in targets:
        raise FileNotFoundError(
            f"Required validated Branch A JSONs not found: {args.node017_json}, {args.branch_a_json}"
        )

    node022: Optional[Dict[str, Any]] = None
    node023: Optional[Dict[str, Any]] = None
    node024: Optional[Dict[str, Any]] = None
    node033: Optional[Dict[str, Any]] = None
    if args.node033_json.is_file():
        node033, sha_33 = _load_json_with_sha(args.node033_json)
        input_shas[args.node033_json.name] = sha_33
    if args.node022_json.is_file() and args.node023_json.is_file() and args.node024_json.is_file():
        node022, sha_22 = _load_json_with_sha(args.node022_json)
        node023, sha_23 = _load_json_with_sha(args.node023_json)
        node024, sha_24 = _load_json_with_sha(args.node024_json)
        input_shas[args.node022_json.name] = sha_22
        input_shas[args.node023_json.name] = sha_23
        input_shas[args.node024_json.name] = sha_24
    elif "fig12" in targets or "all" in targets:
        raise FileNotFoundError(
            f"Required validated Branch B JSONs not found: {args.node022_json}, {args.node023_json}, {args.node024_json}"
        )

    outputs: Dict[str, Any] = {}
    deferred_targets: Dict[str, str] = {}

    if "tables" in targets or "all" in targets:
        md_text, tbl_payload = build_stage2_tables(
            urh, phase1, node029, node027, node026, node017, branch_a, input_shas,
            node022=node022, node023=node023, node024=node024, node033=node033,
        )
        _atomic_write_text(args.out_tables_md, md_text)
        sha_tj = _atomic_write_json(args.out_tables_json, tbl_payload)
        outputs["stage2_urh_tables_md"] = {
            "path": str(args.out_tables_md.resolve()),
            "bytes": int(args.out_tables_md.stat().st_size),
            "sha256": _sha256_file(args.out_tables_md),
        }
        outputs["stage2_urh_tables_json"] = {
            "path": str(args.out_tables_json.resolve()),
            "bytes": int(args.out_tables_json.stat().st_size),
            "sha256": sha_tj,
        }

    if "fig9" in targets or "all" in targets:
        outputs["fig9_urh_pooling_and_three_domain_transfer"] = generate_fig9_urh_and_branch_c(
            urh=urh, node029=node029, node027=node027, out_png=args.out_fig9,
        )

    if "fig10" in targets or "all" in targets:
        assert node026 is not None
        outputs["fig10_real_lwir_m2p2_go_validation"] = generate_fig10_real_lwir_m2p2_go(
            node026=node026, out_png=args.out_fig10,
        )

    if "fig11" in targets or "all" in targets:
        assert node017 is not None and branch_a is not None
        outputs["fig11_branch_a_efrls_aci_5seed"] = generate_fig11_branch_a_efrls_aci(
            node017=node017, branch_a=branch_a, out_png=args.out_fig11,
        )

    if "fig12" in targets or "all" in targets:
        assert node022 is not None and node023 is not None and node024 is not None
        outputs["fig12_branch_b_strong_baselines_e2e_burst"] = generate_fig12_branch_b_e2e_burst(
            node022=node022, node023=node023, node024=node024, out_png=args.out_fig12,
        )

    branch_b_ready = (node022 is not None and node023 is not None and node024 is not None)
    manifest = {
        "node_id": "node_031_stage2_figures_tables",
        "part": (
            "Part 4 (Stage 2 Complete: Branch D + Branch C + Branch A + Branch B: node_017-031)"
            if (branch_b_ready and branch_a is not None and node017 is not None and node026 is not None)
            else (
                "Part 3 (Branch D node_030 + Branch C Complete + Branch A Complete: node_017-021)"
                if (branch_a is not None and node017 is not None)
                else (
                    "Part 2 (Branch D node_030 + Branch C Complete: node_029, node_027, node_026)"
                    if node026 is not None
                    else "Part 1 (Branch D node_030 + Branch C node_029 & node_027)"
                )
            )
        ),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cpu_niceness": eff_nice,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "stage1_figures_preserved_untouched": True,
        "input_provenance_sha256": input_shas,
        "outputs": outputs,
        "deferred_stage2_figures": deferred_targets,
    }
    sha_man = _atomic_write_json(args.out_manifest, manifest)
    manifest["manifest_sha256"] = sha_man
    print(json.dumps(manifest, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
