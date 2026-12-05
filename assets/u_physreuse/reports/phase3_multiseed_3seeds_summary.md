# U-PhysReuse Phase 3 Closed-Loop Multi-Seed Benchmark (3 Seeds: [0, 1, 2])

- **Mode**: `smoke` | **Seeds**: `[0, 1, 2]` (`ddof=1`) | **Corridor Goal**: `88.0 m` | **Runtime Drift**: `True`
- **Median Policy Inference Rate**: `175.61 ± 2.20 Hz` | **Closed-Loop Command Rate**: `4.00 Hz`
- **Embodiments**: `sc2i_agv_4wd4ws, quadruped_anymal_d_ood_id, heavy_warthog_ugv_ood_extrap`
- **Griffin Conditions**: `nominal_35m, alt_55m, latency_200ms, drop_30pct, pose_noise_1.5m_3deg`
- **Delta_causal (Arm 2 − Arm 3)**: **`95.55 ± 3.85 pp`** (per-seed: `[93.33, 100.0, 93.33]`)

## 1. 5-Arm Causal Audit (U-PhysReuse, Mean ± Std Across Seeds)

| Causal Arm | Total Eps | SR (%) | Autonomy (%) | Catastrophic (%) | MDBI (m) | Energy M_p | Peak Slip |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm1_oracle_modality_upper_bound` | 45 | 97.78 ± 3.85 | 100.00 ± 0.00 | 0.00 ± 0.00 | ∞ (0 int.) | 289.39 ± 2.03 | 0.8613 ± 0.0087 |
| `arm2_true_aligned` | 45 | 95.55 ± 3.85 | 100.00 ± 0.00 | 0.00 ± 0.00 | ∞ (0 int.) | 292.36 ± 1.78 | 0.8638 ± 0.0099 |
| `arm3_mismatched_audit` | 45 | 0.00 ± 0.00 | 99.88 ± 0.03 | 66.67 ± 0.00 | 27.11 ± 2.28 (pooled 27.11) | 175.12 ± 58.58 | 0.9458 ± 0.0080 |
| `arm4_intact_no_private_mean` | 45 | 0.00 ± 0.00 | 99.52 ± 0.12 | 66.67 ± 0.00 | 16.14 ± 2.26 (pooled 16.14) | 135.36 ± 26.81 | 0.8949 ± 0.0062 |
| `arm5_zeroed_local_only` | 45 | 0.00 ± 0.00 | 99.53 ± 0.17 | 66.67 ± 0.00 | 16.55 ± 2.06 (pooled 16.55) | 183.25 ± 15.37 | 0.8966 ± 0.0082 |

## 2. Griffin Field Perturbation Sweep (All 5 Arms Pooled per Condition)

| Griffin Condition | Total Eps | SR (%) | Autonomy (%) | Catastrophic (%) | MDBI (m) | Energy M_p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `alt_55m` | 45 | 40.00 ± 0.00 | 99.95 ± 0.00 | 40.00 ± 0.00 | 112.45 ± 2.06 (pooled 112.45) | 224.48 ± 34.12 |
| `drop_30pct` | 45 | 40.00 ± 0.00 | 99.93 ± 0.01 | 40.00 ± 0.00 | 111.45 ± 0.12 (pooled 111.45) | 197.03 ± 5.85 |
| `latency_200ms` | 45 | 35.56 ± 7.70 | 99.96 ± 0.01 | 40.00 ± 0.00 | 116.13 ± 7.96 (pooled 116.13) | 238.85 ± 80.65 |
| `nominal_35m` | 45 | 40.00 ± 0.00 | 99.95 ± 0.03 | 40.00 ± 0.00 | 111.55 ± 0.11 (pooled 111.55) | 201.58 ± 8.61 |
| `pose_noise_1.5m_3deg` | 45 | 37.78 ± 3.85 | 99.94 ± 0.02 | 40.00 ± 0.00 | 112.54 ± 1.53 (pooled 112.53) | 213.53 ± 1.02 |

## 3. Multi-Embodiment Cohort Breakdown (All 5 Arms × 5 Griffin Conditions)

| Embodiment | Total Eps | SR (%) | Autonomy (%) | Catastrophic (%) | MDBI (m) | Energy M_p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `heavy_warthog_ugv_ood_extrap` | 75 | 36.00 ± 4.00 | 99.93 ± 0.01 | 60.00 ± 0.00 | 80.17 ± 4.12 (pooled 80.17) | 120.17 ± 64.68 |
| `quadruped_anymal_d_ood_id` | 75 | 40.00 ± 0.00 | 100.00 ± 0.00 | 0.00 ± 0.00 | ∞ (0 int.) | 396.73 ± 9.62 |
| `sc2i_agv_4wd4ws` | 75 | 40.00 ± 0.00 | 99.90 ± 0.03 | 60.00 ± 0.00 | 71.59 ± 0.34 (pooled 71.59) | 128.38 ± 7.01 |

## 4. Five Competitive Baselines (Identical 200 Hz MuJoCo + Chrono SCM Corridor)

| Baseline | Total Eps | SR (%) | Autonomy (%) | Catastrophic (%) | MDBI (m) | Energy M_p | Peak Slip |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `collab_bev_translator` | 9 | 0.00 ± 0.00 | 99.16 ± 0.35 | 66.67 ± 0.00 | 15.38 ± 0.10 (pooled 15.38) | 191.72 ± 26.70 | 0.8927 ± 0.0000 |
| `compressed_jpeg_regressor` | 9 | 0.00 ± 0.00 | 99.24 ± 0.27 | 66.67 ± 0.00 | 15.32 ± 0.05 (pooled 15.32) | 207.07 ± 0.22 | 0.8925 ± 0.0000 |
| `model_free_pme_ppo_pivot` | 9 | 0.00 ± 0.00 | 98.43 ± 0.44 | 66.67 ± 0.00 | 15.06 ± 0.05 (pooled 15.06) | 205.86 ± 8.84 | 0.8927 ± 0.0001 |
| `oracle_lower_bound` | 9 | 0.00 ± 0.00 | 100.00 ± 0.00 | 0.00 ± 0.00 | 8.44 ± 0.00 (pooled 8.43) | 34.25 ± 0.00 | 0.9284 ± 0.0000 |
| `slow_3d_field` | 9 | 0.00 ± 0.00 | 99.33 ± 0.05 | 66.67 ± 0.00 | 15.38 ± 0.01 (pooled 15.38) | 184.77 ± 1.57 | 0.8925 ± 0.0001 |

## 5. Per-Seed Provenance

| Seed | Elapsed (s) | Arm 2 SR (%) | Arm 3 SR (%) | Delta_causal (pp) | Policy Hz | SHA-256 (prefix) |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 | 2409.4 | 93.33 | 0.00 | 93.33 | 177.89 | `8578b82e9a48` |
| 1 | 2409.1 | 100.00 | 0.00 | 100.00 | 173.49 | `9ff2fabaf9f5` |
| 2 | 2436.3 | 93.33 | 0.00 | 93.33 | 175.45 | `eafb89bbf609` |
