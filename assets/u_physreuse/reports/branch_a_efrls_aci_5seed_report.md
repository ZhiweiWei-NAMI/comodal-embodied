# Stage 2 Branch A Closed-Loop Evaluation & 5-Seed Statistical Power Audit (`node_019` + `node_020` + `node_021`)

- **Schema**: `u_physreuse_branch_a_efrls_aci_v1`
- **Zero-GT Controller AST Audit**: `True`
- **Training Cohort (Calibration & Checkpoints ONLY)**: `sc2i_agv_4wd4ws, tracked_rover_light, quadruped_medium_anymalc`
- **Held-Out Unseen OOD Embodiments**: `quadruped_anymal_d_ood_id, heavy_warthog_ugv_ood_extrap, heavy_b2_quadruped_ood_extrap`

## 1. Zero-Shot 5-Seed x 18-Episode (`n = 90 / robot`) Survival Rate & Wilson 95% CI

| Embodiment | Branch A (`EFRLS+ACI`) SR (95% CI) | Naive Joint Proprio (`node_015`) SR (95% CI) | Frozen Reservoir ARN SR (95% CI) | Fisher `p` vs Joint | Fisher `p` vs Frozen |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `quadruped_anymal_d_ood_id` | **66.67%** (60/90, [56.4, 75.5], dx=5.26m) | **50.00%** (45/90, [39.9, 60.1], dx=6.69m) | **56.67%** (51/90, [46.4, 66.4], dx=6.38m) | `0.0339723` | `0.219917` |
| `heavy_warthog_ugv_ood_extrap` | **67.78%** (61/90, [57.6, 76.5], dx=5.87m) | **17.78%** (16/90, [11.2, 26.9], dx=7.23m) | **28.89%** (26/90, [20.5, 39.0], dx=7.37m) | `1.12831e-11` | `2.85582e-07` |
| `heavy_b2_quadruped_ood_extrap` | **73.33%** (66/90, [63.4, 81.4], dx=4.43m) | **51.11%** (46/90, [41.0, 61.2], dx=6.70m) | **56.67%** (51/90, [46.4, 66.4], dx=6.01m) | `0.00334612` | `0.0282964` |
| **Pooled All OOD (`n=270`)** | **69.26%** (187/270, [63.5, 74.5], dx=5.19m) | **39.63%** (107/270, [34.0, 45.6], dx=6.88m) | **47.41%** (128/270, [41.5, 53.4], dx=6.59m) | `6.08955e-12` | `3.68492e-07` |
| **Pooled Trap 4 Drift (`n=90`)** | **8.89%** (8/90, [4.6, 16.6], dx=4.85m) | **13.33%** (12/90, [7.8, 21.9], dx=5.67m) | **10.00%** (9/90, [5.3, 17.9], dx=5.00m) | `0.477609` | `1.0` |

## 2. Bootstrap IQM (10,000 Resamples) & Real-Time Safety Telemetry

| Family | Pooled Return IQM (95% CI) | Pooled Seed SR IQM (95% CI) | EFRLS+ACI Latency (ms) | Closed-Loop Hz | Max `|d_kappa|` | `obs[5]` Drift Inject |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `branch_a_efrls_aci` | -51.373 [-56.845, -45.298] | 68.52% [66.67, 73.46] | 0.8743 (p95 1.2598) | 15.7 Hz | 0.1200 | 0.0000 |
| `frozen_reservoir_arn` | -50.556 [-55.827, -44.937] | 48.77% [28.40, 66.05] | 0.0000 (p95 0.0000) | 20.0 Hz | 0.0000 | 1.0000 |
| `joint_proprio_arn` | -48.665 [-53.921, -43.036] | 40.12% [32.10, 47.53] | 0.0000 (p95 0.0000) | 20.6 Hz | 0.0000 | 0.9998 |

## 3. Online EFRLS `k = 0 -> 1 -> 2 -> 3` Self-Calibration Curve (`296 B` Causal Memory)

| Embodiment | `k=0` SR / Slip MAE | `k=1` SR / Slip MAE | `k=2` SR / Slip MAE | `k=3` SR / Slip MAE | `k3 - k0` SR | `k3` MAE Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `quadruped_anymal_d_ood_id` | 75.0% / 0.3701 | 80.0% / 0.1753 | 80.0% / 0.1777 | 75.0% / 0.1812 | +0.00 pp | +51.04% |
| `heavy_warthog_ugv_ood_extrap` | 75.0% / 0.4545 | 75.0% / 0.1939 | 75.0% / 0.1946 | 75.0% / 0.2024 | +0.00 pp | +55.47% |
| `heavy_b2_quadruped_ood_extrap` | 80.0% / 0.3497 | 80.0% / 0.1458 | 80.0% / 0.1818 | 80.0% / 0.1782 | +0.00 pp | +49.04% |

## 4. Explicit Pass Gates Summary

```json
{
  "node_019_efrls_memory": {
    "efrls_aci_step_median_ms": 0.8743,
    "latency_lt_1ms_passed": true,
    "record_bytes_296_passed": true,
    "k0_used_episodic_ticks": 0,
    "k0_used_episodic_ticks_zero_passed": true,
    "k3_slip_mae_reduction_by_emb_pct": {
      "quadruped_anymal_d_ood_id": 51.04,
      "heavy_warthog_ugv_ood_extrap": 55.47,
      "heavy_b2_quadruped_ood_extrap": 49.04
    },
    "k3_slip_mae_reduction_mean_pct": 51.85,
    "k3_slip_mae_reduction_ge_35pct_passed": true,
    "warthog_zero_shot_sr_pct": 67.78,
    "warthog_k3_sr_pct": 75.0,
    "warthog_kill_fallback_triggered": true,
    "warthog_k3_sr_ge_85_passed": false,
    "passed": false
  },
  "node_020_aci_safety_filter": {
    "median_control_hz": 15.69,
    "control_hz_ge_20_passed": false,
    "max_dkappa_per_tick": 0.12,
    "smooth_dkappa_le_0_12_passed": true,
    "zero_drift_injection_into_dit_cfm_passed": true,
    "mean_aci_miscoverage": 0.2175,
    "trap4_anymal_d_sr_pct": 3.33,
    "trap4_anymal_d_sr_ge_80_passed": false,
    "trap4_warthog_sr_pct": 3.33,
    "trap4_warthog_sr_ge_70_passed": false,
    "pooled_catastrophic_rate_pct": 30.74,
    "catastrophic_rate_lt_5pct_passed": false,
    "passed": false
  },
  "node_021_statistical_power_5seed": {
    "anymal_d_sr_pct": 66.67,
    "anymal_d_wilson_95_ci_pct": [
      56.42,
      75.55
    ],
    "anymal_d_sr_ge_80_passed": false,
    "anymal_d_ci_low_gt_72_passed": false,
    "b2_sr_pct": 73.33,
    "b2_wilson_95_ci_pct": [
      63.38,
      81.38
    ],
    "warthog_sr_pct": 67.78,
    "warthog_wilson_95_ci_pct": [
      57.57,
      76.53
    ],
    "pooled_sr_pct": 69.26,
    "pooled_wilson_95_ci_pct": [
      63.52,
      74.46
    ],
    "fisher_pooled_vs_joint_p": 6.08955e-12,
    "fisher_pooled_vs_joint_p_lt_0_05": true,
    "fisher_pooled_vs_frozen_p": 3.68492e-07,
    "fisher_pooled_vs_frozen_p_lt_0_05": true,
    "passed": false
  }
}
```
