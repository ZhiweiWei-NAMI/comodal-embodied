#!/usr/bin/env python3
"""Offline Project Chrono 10.0.0 SCM Soil Calibration, Held-Out Validation & Surrogate Fitting.

Invokes the native Project Chrono 10.0.0 `chrono10_scm_probe` binary (linked directly
against official Project Chrono 10.0.0 `libChrono_vehicle.so` + `libChrono_core.so`
with `ChCollisionSystem::Type::BULLET` and `chrono::vehicle::SCMTerrain`) across:
  - 5 soil profiles (`compact_dry_loam`, `firm_sandy_loam`, `loose_dry_sand`,
    `wet_soft_mud_sand`, `saturated_peat_mud`)
  - 3 circular contact footprints (`agv_wheel`, `go2_paw`, `humanoid_foot`)
  - Calibration loads (`100, 300, 400, 500 N`) + disjoint held-out validation loads (`200, 600 N`)

Fits effective Bekker-Wong parameters (`k_phi`, `k_c`, `n_exp`), elastic stiffness (`k_elastic`),
and viscous damping (`damping_ns_m3`) strictly on calibration loads via `scipy.optimize`,
then audits frozen `DeformableSoilGrid.run_plate_step_unloading_protocol()` at `0.2 ms`
(`<= 1.0 ms`) resolution on BOTH calibration (`400 N`) and held-out (`200 N`, `600 N`) loads.
Aborts with a nonzero error BEFORE writing `calibration_summary.json` if any soil/footprint
violates `< 10%` static sinkage error or `< 15%` unloading recovery `tau` error.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize_scalar

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.physics_regimes import DeformableSoilGrid, SoilProfileParams

OUT_DIR = (PROJECT_ROOT / "assets" / "chrono_tables").resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHRONO_PROBE_BIN = Path("/mnt/nas/zhiweiw/envs/chrono10_build/bin/chrono10_scm_probe")

# 5 genuine Project Chrono 10.0.0 SCM soil configurations spanning firm loam -> saturated peat mud
# (monotonic compliance across 400 N wheel sinkage: ~10 mm -> ~22 mm -> ~35 mm -> ~49 mm -> ~66 mm)
SOIL_INPUT_CONFIGS = {
    "compact_dry_loam": {
        "k_phi": 2.8e6,
        "k_c": 1.8e4,
        "n_exp": 0.95,
        "cohesion_pa": 6500.0,
        "phi_deg": 31.0,
        "janosi_k_m": 0.018,
        "k_elastic": 4.5e7,
        "damping_ns_m3": 2.8e5,
        "moisture_fraction": 0.10,
    },
    "firm_sandy_loam": {
        "k_phi": 1.65e6,
        "k_c": 9.0e3,
        "n_exp": 1.00,
        "cohesion_pa": 3800.0,
        "phi_deg": 30.0,
        "janosi_k_m": 0.021,
        "k_elastic": 3.2e7,
        "damping_ns_m3": 3.4e5,
        "moisture_fraction": 0.16,
    },
    "loose_dry_sand": {
        "k_phi": 1.15e6,
        "k_c": 1.5e3,
        "n_exp": 1.05,
        "cohesion_pa": 1100.0,
        "phi_deg": 29.0,
        "janosi_k_m": 0.025,
        "k_elastic": 2.2e7,
        "damping_ns_m3": 3.8e5,
        "moisture_fraction": 0.05,
    },
    "wet_soft_mud_sand": {
        "k_phi": 5.2e5,
        "k_c": 4.5e3,
        "n_exp": 0.90,
        "cohesion_pa": 3200.0,
        "phi_deg": 17.5,
        "janosi_k_m": 0.042,
        "k_elastic": 1.2e7,
        "damping_ns_m3": 5.0e5,
        "moisture_fraction": 0.42,
    },
    "saturated_peat_mud": {
        "k_phi": 3.8e5,
        "k_c": 3.5e3,
        "n_exp": 0.88,
        "cohesion_pa": 2400.0,
        "phi_deg": 13.0,
        "janosi_k_m": 0.055,
        "k_elastic": 8.5e6,
        "damping_ns_m3": 6.2e5,
        "moisture_fraction": 0.58,
    },
}

# Exact 64-sector circular disk footprints: area = pi * R^2, Chrono SCM hydraulic width b = 2*area/perimeter = R
FOOTPRINTS = {
    "agv_wheel": {"radius_m": 0.055, "width_b_m": 0.055, "grid_delta_m": 0.014},
    "go2_paw": {"radius_m": 0.028, "width_b_m": 0.028, "grid_delta_m": 0.010},
    "humanoid_foot": {"radius_m": 0.095, "width_b_m": 0.095, "grid_delta_m": 0.024},
}

CALIBRATION_LOADS_N = (100.0, 300.0, 400.0, 500.0)
HELDOUT_LOADS_N = (200.0, 600.0)
ALL_LOADS_N = (100.0, 200.0, 300.0, 400.0, 500.0, 600.0)


def run_chrono10_probe_single(
    soil_cfg: dict,
    radius_m: float,
    grid_delta_m: float,
    load_n: float,
    shear_speed_mps: float = 0.0,
) -> dict:
    if not CHRONO_PROBE_BIN.exists():
        raise FileNotFoundError(f"Native Chrono 10.0.0 SCM binary not found at {CHRONO_PROBE_BIN}")
    cmd = [
        str(CHRONO_PROBE_BIN),
        str(soil_cfg["k_phi"]),
        str(soil_cfg["k_c"]),
        str(soil_cfg["n_exp"]),
        str(soil_cfg["cohesion_pa"]),
        str(soil_cfg["phi_deg"]),
        str(soil_cfg["janosi_k_m"]),
        str(soil_cfg["k_elastic"]),
        str(soil_cfg["damping_ns_m3"]),
        str(radius_m),
        str(grid_delta_m),
        str(load_n),
    ]
    if shear_speed_mps > 0.0:
        cmd.append(str(shear_speed_mps))
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)
    out = json.loads(proc.stdout)
    if int(out["peak_ray_hits"]) <= 0:
        raise RuntimeError(
            f"Chrono 10.0.0 SCMTerrain recorded 0 Bullet ray hits for r={radius_m}, dx={grid_delta_m}!"
        )
    return out


def fit_bekker_and_elastic_to_chrono(calib_samples: List[dict], init_cfg: dict) -> dict:
    """Nonlinear least-squares fit of `(k_phi, k_c, n_exp)` and `k_elastic` strictly on
    disjoint calibration-split Chrono 10.0.0 measurements (no input-config fallback)."""
    loads = np.array([s["load_n"] for s in calib_samples], dtype=np.float64)
    areas = np.array([s["area_m2"] for s in calib_samples], dtype=np.float64)
    bs = np.array([s["width_b_m"] for s in calib_samples], dtype=np.float64)
    z_meas = np.array([max(1e-5, s["chrono_sinkage_m"]) for s in calib_samples], dtype=np.float64)
    sigmas_meas = loads / areas

    x0 = np.array(
        [math.log(init_cfg["k_phi"]), math.log(max(1.0, init_cfg["k_c"])), init_cfg["n_exp"]],
        dtype=np.float64,
    )
    lb = np.array([math.log(init_cfg["k_phi"] * 0.25), math.log(10.0), 0.50])
    ub = np.array([math.log(init_cfg["k_phi"] * 4.00), math.log(init_cfg["k_c"] * 8.0 + 1e5), 1.50])

    def residuals(theta: np.ndarray) -> np.ndarray:
        kp = math.exp(float(theta[0]))
        kc = math.exp(float(theta[1]))
        n = float(theta[2])
        k_eq = (kc / bs) + kp
        z_pred = (sigmas_meas / k_eq) ** (1.0 / n)
        return (z_pred - z_meas) / np.maximum(z_meas, 5e-4)

    sol = least_squares(residuals, x0, bounds=(lb, ub), method="trf")
    kp_fit = float(math.exp(sol.x[0]))
    kc_fit = float(math.exp(sol.x[1]))
    n_fit = float(sol.x[2])

    # Fit k_elastic via nonlinear least-squares on elastic rebound z_elastic = sigma_geom / k_elastic
    rebound_pts = [
        (float(s["load_n"]) / float(s["area_m2"]), float(s["chrono_sinkage_m"] - s["rut_retained_m"]))
        for s in calib_samples
        if float(s["chrono_sinkage_m"] - s["rut_retained_m"]) > 1e-5
    ]
    if len(rebound_pts) < 6:
        raise RuntimeError(
            f"Insufficient elastic rebound points ({len(rebound_pts)} < 6) in Chrono calibration split; refusing fallback."
        )
    sig_r = np.array([p[0] for p in rebound_pts], dtype=np.float64)
    ze_r = np.array([p[1] for p in rebound_pts], dtype=np.float64)
    ke_init = math.log(float(np.median(sig_r / ze_r)))

    def ke_res(theta_ke: np.ndarray) -> np.ndarray:
        ke_val = math.exp(float(theta_ke[0]))
        return ((sig_r / ke_val) - ze_r) / np.maximum(ze_r, 1e-5)

    sol_ke = least_squares(
        ke_res,
        np.array([ke_init], dtype=np.float64),
        bounds=(np.array([ke_init - math.log(4.0)]), np.array([ke_init + math.log(4.0)])),
        method="trf",
    )
    ke_fit = float(math.exp(sol_ke.x[0]))

    return {
        "k_phi": round(kp_fit, 3),
        "k_c": round(kc_fit, 3),
        "n_exp": round(n_fit, 5),
        "cohesion_pa": float(init_cfg["cohesion_pa"]),
        "phi_deg": float(init_cfg["phi_deg"]),
        "janosi_k_m": float(init_cfg["janosi_k_m"]),
        "k_elastic": round(ke_fit, 3),
        "damping_ns_m3": float(init_cfg["damping_ns_m3"]),
        "moisture_fraction": float(init_cfg["moisture_fraction"]),
        "fit_optimality": float(sol.optimality),
        "fit_nfev": int(sol.nfev),
        "ke_fit_optimality": float(sol_ke.optimality),
    }


def _make_inmemory_grid(soil_name: str, params_dict: dict) -> DeformableSoilGrid:
    tmp_grid = DeformableSoilGrid.__new__(DeformableSoilGrid)
    tmp_grid.profile_name = soil_name
    tmp_grid.origin_x, tmp_grid.origin_y = 0.0, 0.0
    tmp_grid.size_x, tmp_grid.size_y = 1.0, 1.0
    tmp_grid.cell_size = 0.05
    tmp_grid.nx, tmp_grid.ny = 20, 20
    tmp_grid.cell_area = 0.0025
    tmp_grid.plastic_rut_m = np.zeros((20, 20), dtype=np.float64)
    tmp_grid.max_load_pa = np.zeros((20, 20), dtype=np.float64)
    tmp_grid.last_shear_disp = np.zeros((20, 20), dtype=np.float64)
    tmp_grid.params = SoilProfileParams(
        name=soil_name,
        k_phi=params_dict["k_phi"],
        k_c=params_dict["k_c"],
        n_exp=params_dict["n_exp"],
        cohesion_pa=params_dict["cohesion_pa"],
        phi_deg=params_dict["phi_deg"],
        janosi_k_m=params_dict["janosi_k_m"],
        k_elastic=params_dict["k_elastic"],
        damping_ns_m3=params_dict["damping_ns_m3"],
        moisture_fraction=params_dict["moisture_fraction"],
    )
    return tmp_grid


def augment_existing_tables_with_shear_validation() -> None:
    """Run native Project Chrono 10.0.0 `SCMTerrain` horizontal shear-traction probes (`0.05 m/s` @ `400 N`)
    across all 5 soils x 3 footprints (`15` runs) and validate against `DeformableSoilGrid.run_plate_shear_traction_protocol()`."""
    sum_path = OUT_DIR / "calibration_summary.json"
    if not sum_path.is_file():
        raise FileNotFoundError(f"Missing {sum_path}; run full calibration first.")
    with open(sum_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    max_shear_err = 0.0
    staged_fit_docs: Dict[Path, dict] = {}
    for soil_name, cfg in SOIL_INPUT_CONFIGS.items():
        fit_path = OUT_DIR / f"{soil_name}_scm_fit.json"
        with open(fit_path, "r", encoding="utf-8") as f:
            fit_doc = json.load(f)
        grid = DeformableSoilGrid(profile_name=soil_name, table_dir=OUT_DIR)
        for fp_name, fp in FOOTPRINTS.items():
            sh_chrono = run_chrono10_probe_single(
                soil_cfg=cfg,
                radius_m=fp["radius_m"],
                grid_delta_m=fp["grid_delta_m"],
                load_n=400.0,
                shear_speed_mps=0.05,
            )
            valid_samples = int(sh_chrono.get("plateau_valid_samples", 0))
            expected_samples = int(sh_chrono.get("plateau_expected_samples", 0))
            peak_hits = int(sh_chrono.get("peak_ray_hits", 0))
            if peak_hits <= 0 or expected_samples <= 0 or valid_samples != expected_samples:
                raise RuntimeError(
                    f"[SHEAR SAMPLE FAIL] {soil_name}/{fp_name}: hits={peak_hits}, "
                    f"plateau_samples={valid_samples}/{expected_samples}"
                )
            sh_surr = grid.run_plate_shear_traction_protocol(
                fp["radius_m"], fp["width_b_m"], load_n=400.0, shear_speed_mps=0.05
            )
            c_fx = float(sh_chrono["chrono_shear_400n_n"])
            s_fx = float(sh_surr["surrogate_shear_400n_n"])
            sh_err = abs(s_fx - c_fx) / max(c_fx, 1.0)
            if not math.isfinite(sh_err) or sh_err >= 0.15:
                raise RuntimeError(
                    f"[SHEAR VALIDATION FAIL] {soil_name}/{fp_name}: surr={s_fx:.2f} N vs chrono={c_fx:.2f} N (err={sh_err*100:.2f}%)"
                )
            max_shear_err = max(max_shear_err, sh_err)
            for target_fp in (summary["profiles"][soil_name][fp_name], fit_doc["footprints"][fp_name]):
                target_fp["shear_400n_chrono_n"] = round(c_fx, 4)
                target_fp["shear_400n_surrogate_n"] = round(s_fx, 4)
                target_fp["shear_400n_rel_error"] = round(sh_err, 5)
                target_fp["shear_400n_plateau_valid_samples"] = valid_samples
                target_fp["shear_400n_plateau_expected_samples"] = expected_samples
            print(
                f"  [SHEAR 400N] {soil_name}/{fp_name}: chrono={c_fx:.2f} N, surr={s_fx:.2f} N, "
                f"err={sh_err*100:.2f}%, samples={valid_samples}/{expected_samples}"
            )
        fit_doc["calibration_scope_disclosure"] = {
            "vertically_fitted_params": ["k_phi", "k_c", "n_exp", "k_elastic", "damping_ns_m3"],
            "horizontally_shear_verified_params": ["cohesion_pa", "phi_deg", "janosi_k_m"],
            "shear_protocol": "400N_settle_1.6s_then_0.05mps_planar_shear_1.6s_SCMTerrain_GetContactForceBody",
            "rolling_vs_planar_note": (
                "Planar contact-patch shear ceiling uses shared _mohr_coulomb_janosi_stress validated (<15% error) "
                "against Chrono 10.0.0 SCMTerrain::GetContactForceBody; 3D sunken wheel/paw motion adds normal-to-rut-wall "
                "Bekker compaction resistance and viscous mud displacement alongside the planar shear ceiling."
            ),
        }
        staged_fit_docs[fit_path] = fit_doc

    summary["max_shear_400n_rel_error"] = round(max_shear_err, 5)
    summary["shear_traction_verified"] = True
    summary["calibration_scope_disclosure"] = {
        "vertically_fitted_params": ["k_phi", "k_c", "n_exp", "k_elastic", "damping_ns_m3"],
        "horizontally_shear_verified_params": ["cohesion_pa", "phi_deg", "janosi_k_m"],
        "shear_protocol": "400N_settle_1.6s_then_0.05mps_planar_shear_1.6s_SCMTerrain_GetContactForceBody",
        "rolling_footprint_note": (
            "Planar contact-patch shear ceiling uses shared _mohr_coulomb_janosi_stress validated (<15% error) "
            "against Chrono 10.0.0 SCMTerrain::GetContactForceBody; 3D rolling wheel/paw motion adds normal-to-rut-wall "
            "Bekker compaction bulldozing & viscous mud displacement alongside the planar shear ceiling."
        ),
    }
    # Publish all 5 fit JSONs and summary atomically only after all 15 shear checks succeed
    for fit_path, fit_doc in staged_fit_docs.items():
        tmp_fit = fit_path.with_suffix(".json.tmp")
        with open(tmp_fit, "w", encoding="utf-8") as f:
            json.dump(fit_doc, f, indent=2)
        tmp_fit.replace(fit_path)
    tmp_sum = sum_path.with_suffix(".json.tmp")
    with open(tmp_sum, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    tmp_sum.replace(sum_path)
    print(f"[OK] Augmented all 5 Chrono 10.0.0 SCM soil profiles with verified 400N shear traction (max err={max_shear_err*100:.2f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/verify Project Chrono 10.0.0 SCM soil tables.")
    parser.add_argument("--augment-shear-only", "--shear-only", dest="augment_shear_only", action="store_true")
    args = parser.parse_args()
    if args.augment_shear_only:
        augment_existing_tables_with_shear_validation()
        return
    chrono_ver_detected = None
    staged_tables: Dict[str, pd.DataFrame] = {}
    staged_fits: Dict[str, dict] = {}
    summary: Dict[str, object] = {
        "engine": "",
        "chrono_version": "",
        "binary_path": str(CHRONO_PROBE_BIN),
        "collision_system": "ChCollisionSystem::Type::BULLET",
        "unload_sampling_dt_ms": 0.2,
        "calibration_loads_n": list(CALIBRATION_LOADS_N),
        "heldout_validation_loads_n": list(HELDOUT_LOADS_N),
        "max_static_rel_error_calib_400n": 0.0,
        "max_tau_rel_error_calib_400n": 0.0,
        "max_static_rel_error_heldout": 0.0,
        "max_tau_rel_error_heldout": 0.0,
        "profiles": {},
    }

    global_max_static_400 = 0.0
    global_max_tau_400 = 0.0
    global_max_static_ho = 0.0
    global_max_tau_ho = 0.0

    for soil_name, cfg in SOIL_INPUT_CONFIGS.items():
        print(f"[INFO] Running Project Chrono 10.0.0 SCMTerrain calibration & held-out audit for soil={soil_name} ...")
        calib_samples: List[dict] = []
        per_fp_raw: Dict[str, List[dict]] = {}

        for fp_name, fp in FOOTPRINTS.items():
            fp_list = []
            area = math.pi * (fp["radius_m"] ** 2)
            for load_n in ALL_LOADS_N:
                res = run_chrono10_probe_single(
                    soil_cfg=cfg,
                    radius_m=fp["radius_m"],
                    grid_delta_m=fp["grid_delta_m"],
                    load_n=load_n,
                )
                chrono_ver_detected = res["chrono_version"]
                is_heldout = any(abs(load_n - hl) < 1e-3 for hl in HELDOUT_LOADS_N)
                rec = {
                    "footprint": fp_name,
                    "radius_m": fp["radius_m"],
                    "width_b_m": fp["width_b_m"],
                    "area_m2": area,
                    "grid_delta_m": fp["grid_delta_m"],
                    "split": "heldout" if is_heldout else "calibration",
                    **res,
                }
                if not is_heldout:
                    calib_samples.append(rec)
                fp_list.append(rec)
            per_fp_raw[fp_name] = fp_list

        # 1. Fit Bekker-Wong + k_elastic strictly on calibration split (100, 300, 400, 500 N)
        fitted_params = fit_bekker_and_elastic_to_chrono(calib_samples, cfg)

        # 2. Fit damping_ns_m3 strictly on calibration 400 N unloading traces
        ref_400 = {
            fp_n: next(r for r in per_fp_raw[fp_n] if abs(r["load_n"] - 400.0) < 1e-3)
            for fp_n in FOOTPRINTS
        }

        def _damp_loss(log_d: float) -> float:
            cand = dict(fitted_params, damping_ns_m3=math.exp(float(log_d)))
            tmp_grid = _make_inmemory_grid(soil_name, cand)
            sq = 0.0
            for fp_n, fp_d in FOOTPRINTS.items():
                c_tau = max(0.5, float(ref_400[fp_n]["recovery_tau_ms"]))
                s_res = tmp_grid.run_plate_step_unloading_protocol(fp_d["radius_m"], fp_d["width_b_m"], load_n=400.0)
                sq += ((s_res["surrogate_recovery_tau_ms"] - c_tau) / c_tau) ** 2
            return sq

        d0 = float(cfg["damping_ns_m3"])
        opt_d = minimize_scalar(_damp_loss, bounds=(math.log(d0 * 0.40), math.log(d0 * 2.50)), method="bounded")
        fitted_params["damping_ns_m3"] = round(float(math.exp(opt_d.x)), 3)

        engine_tag = f"ProjectChrono_SCMTerrain_{chrono_ver_detected}"
        summary["engine"] = engine_tag
        summary["chrono_version"] = str(chrono_ver_detected)

        verified_grid = _make_inmemory_grid(soil_name, fitted_params)
        rows = []
        fp_summary = {}

        for fp_name, fp in FOOTPRINTS.items():
            k_eq_fit = (fitted_params["k_c"] / fp["width_b_m"]) + fitted_params["k_phi"]
            calib_errs = []
            ho_static_errs = []
            ho_tau_errs = []
            ho_details = {}

            surr_400 = verified_grid.run_plate_step_unloading_protocol(
                fp["radius_m"], fp["width_b_m"], load_n=400.0
            )
            r400 = ref_400[fp_name]
            sink_400_m = float(r400["chrono_sinkage_m"])
            rut_400_m = float(r400["rut_retained_m"])
            rebound_400_m = float(r400["node_sinkage_elastic_m"])
            tau_400_ms = float(r400["recovery_tau_ms"])
            ray_hits_400 = int(r400["peak_ray_hits"])
            z_trace_400 = r400["z_trace"]

            static_400_err = abs(surr_400["surrogate_sinkage_m"] - sink_400_m) / max(sink_400_m, 5e-4)
            tau_400_err = abs(surr_400["surrogate_recovery_tau_ms"] - tau_400_ms) / max(tau_400_ms, 0.5)

            for r in per_fp_raw[fp_name]:
                surrogate_z_analytic = ((r["load_n"] / r["area_m2"]) / k_eq_fit) ** (1.0 / fitted_params["n_exp"])
                rel_err_analytic = abs(r["chrono_sinkage_m"] - surrogate_z_analytic) / max(r["chrono_sinkage_m"], 5e-4)
                if r["split"] == "calibration":
                    calib_errs.append(rel_err_analytic)
                else:
                    # Run full dynamic step-unloading protocol with FROZEN parameters on held-out loads (200, 600 N)!
                    surr_ho = verified_grid.run_plate_step_unloading_protocol(
                        fp["radius_m"], fp["width_b_m"], load_n=float(r["load_n"])
                    )
                    st_ho_err = abs(surr_ho["surrogate_sinkage_m"] - float(r["chrono_sinkage_m"])) / max(
                        float(r["chrono_sinkage_m"]), 5e-4
                    )
                    tau_ho_err = abs(surr_ho["surrogate_recovery_tau_ms"] - float(r["recovery_tau_ms"])) / max(
                        float(r["recovery_tau_ms"]), 0.5
                    )
                    ho_static_errs.append(st_ho_err)
                    ho_tau_errs.append(tau_ho_err)
                    ho_details[f"{int(round(r['load_n']))}N"] = {
                        "chrono_sinkage_m": float(r["chrono_sinkage_m"]),
                        "surrogate_sinkage_m": float(surr_ho["surrogate_sinkage_m"]),
                        "static_rel_error": float(st_ho_err),
                        "chrono_tau_ms": round(float(r["recovery_tau_ms"]), 3),
                        "surrogate_tau_ms": round(float(surr_ho["surrogate_recovery_tau_ms"]), 3),
                        "tau_rel_error": float(tau_ho_err),
                    }

                rows.append(
                    {
                        "soil": soil_name,
                        "footprint": fp_name,
                        "split": r["split"],
                        "grid_delta_m": fp["grid_delta_m"],
                        "load_n": r["load_n"],
                        "chrono_sinkage_m": r["chrono_sinkage_m"],
                        "node_sinkage_plastic_m": r["node_sinkage_plastic_m"],
                        "node_sinkage_elastic_m": r["node_sinkage_elastic_m"],
                        "rut_retained_m": r["rut_retained_m"],
                        "recovery_tau_ms": r["recovery_tau_ms"],
                        "peak_ray_hits": r["peak_ray_hits"],
                        "surrogate_sinkage_m": surrogate_z_analytic,
                        "rel_error": rel_err_analytic,
                    }
                )

            max_ho_static = float(np.max(ho_static_errs))
            max_ho_tau = float(np.max(ho_tau_errs))
            global_max_static_400 = max(global_max_static_400, float(static_400_err))
            global_max_tau_400 = max(global_max_tau_400, float(tau_400_err))
            global_max_static_ho = max(global_max_static_ho, max_ho_static)
            global_max_tau_ho = max(global_max_tau_ho, max_ho_tau)

            # Enforce strict < 10% static error and < 15% tau error on BOTH calibration and held-out splits!
            if static_400_err >= 0.10 or max_ho_static >= 0.10:
                raise RuntimeError(
                    f"[CALIBRATION GATE FAIL] {soil_name}/{fp_name} static sinkage error exceeds 10%: "
                    f"calib_400n={static_400_err*100:.2f}%, heldout_max={max_ho_static*100:.2f}%"
                )
            if tau_400_err >= 0.15 or max_ho_tau >= 0.15:
                raise RuntimeError(
                    f"[CALIBRATION GATE FAIL] {soil_name}/{fp_name} unloading tau error exceeds 15%: "
                    f"calib_400n={tau_400_err*100:.2f}% ({surr_400['surrogate_recovery_tau_ms']:.2f} vs {tau_400_ms:.2f} ms), "
                    f"heldout_max={max_ho_tau*100:.2f}%"
                )

            fp_summary[fp_name] = {
                "grid_delta_m": fp["grid_delta_m"],
                "peak_ray_hits_400n": ray_hits_400,
                "sinkage_400n_chrono_m": sink_400_m,
                "sinkage_400n_surrogate_m": surr_400["surrogate_sinkage_m"],
                "calib_400n_static_rel_error": float(static_400_err),
                "static_400n_rel_error": float(static_400_err),
                "elastic_rebound_400n_m": rebound_400_m,
                "rut_retained_400n_m": rut_400_m,
                "rut_retained_400n_surrogate_m": surr_400["surrogate_rut_retained_m"],
                "recovery_tau_400n_ms": round(tau_400_ms, 3),
                "surrogate_recovery_tau_400n_ms": round(surr_400["surrogate_recovery_tau_ms"], 3),
                "calib_400n_tau_rel_error": float(tau_400_err),
                "tau_400n_rel_error": float(tau_400_err),
                "heldout_validation": ho_details,
                "heldout_static_max_rel_error": max_ho_static,
                "heldout_tau_max_rel_error": max_ho_tau,
                "mean_rel_error": float(np.mean(calib_errs)),
                "max_rel_error": float(np.max(calib_errs)),
                "z_trace_400n": z_trace_400,
            }
            print(
                f"  - {fp_name} (dx={fp['grid_delta_m']*100:.2f}cm, hits={ray_hits_400}): "
                f"z(400N)={sink_400_m*1000:.2f} mm (surr {surr_400['surrogate_sinkage_m']*1000:.2f} mm, err={static_400_err*100:.2f}%), "
                f"tau={tau_400_ms:.2f} ms (surr {surr_400['surrogate_recovery_tau_ms']:.2f} ms, err={tau_400_err*100:.2f}%), "
                f"heldout_max(static={max_ho_static*100:.2f}%, tau={max_ho_tau*100:.2f}%)"
            )

        staged_tables[soil_name] = pd.DataFrame(rows)
        staged_fits[soil_name] = {
            "soil_name": soil_name,
            "engine": engine_tag,
            "chrono_version": str(chrono_ver_detected),
            "chrono_input_scm_params": cfg,
            "bekker_wong_fit": fitted_params,
            "footprints": fp_summary,
        }
        summary["profiles"][soil_name] = fp_summary

    summary["max_static_rel_error_calib_400n"] = float(global_max_static_400)
    summary["max_tau_rel_error_calib_400n"] = float(global_max_tau_400)
    summary["max_static_rel_error_heldout"] = float(global_max_static_ho)
    summary["max_tau_rel_error_heldout"] = float(global_max_tau_ho)

    # Atomic commit: write all parquets, fit JSONs, and calibration_summary.json ONLY after all 5 soils pass!
    for soil_name, df in staged_tables.items():
        df.to_parquet(OUT_DIR / f"{soil_name}_scm_table.parquet", index=False)
        with open(OUT_DIR / f"{soil_name}_scm_fit.json", "w", encoding="utf-8") as f:
            json.dump(staged_fits[soil_name], f, indent=2)

    with open(OUT_DIR / "calibration_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"[OK] Saved verified Project Chrono {chrono_ver_detected} SCM tables & held-out fits to {OUT_DIR} "
        f"(max heldout static={global_max_static_ho*100:.2f}%, max heldout tau={global_max_tau_ho*100:.2f}%)"
    )
    augment_existing_tables_with_shear_validation()


if __name__ == "__main__":
    main()
