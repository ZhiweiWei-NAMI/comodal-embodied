# U-PhysReuse Closed-Loop Multi-Embodiment & 5-Arm Causal Benchmark

- **Mode**: `smoke` | **Elapsed**: `2409.4 s` | **Median Policy Inference Rate**: `177.89 Hz` | **Closed-Loop Command Rate**: `4.0 Hz`
- **Embodiments**: `sc2i_agv_4wd4ws, quadruped_anymal_d_ood_id, heavy_warthog_ugv_ood_extrap`
- **Corridor Goal**: `88.0 m` | **Griffin Conditions**: `nominal_35m, alt_55m, latency_200ms, drop_30pct, pose_noise_1.5m_3deg`
- **Delta_causal (Arm 2 - Arm 3)**: `93.33 pp`

## 5-Arm Causal Audit (U-PhysReuse)

| Causal Arm | SR (%) | Autonomy (%) | MDBI (m) | Catastrophic (%) | Energy M_p | Peak Slip | Peak M_z |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm1_oracle_modality_upper_bound` | 93.33 | 100.0 | None | 0.0 | 290.1371 | 0.8705 | 26.1395 |
| `arm2_true_aligned` | 93.33 | 100.0 | None | 0.0 | 294.3144 | 0.873 | 24.1775 |
| `arm3_mismatched_audit` | 0.0 | 99.85 | 29.58 | 66.67 | 241.9849 | 0.955 | 37.2259 |
| `arm4_intact_no_private_mean` | 0.0 | 99.64 | 18.75 | 66.67 | 166.3067 | 0.9021 | 18.7143 |
| `arm5_zeroed_local_only` | 0.0 | 99.69 | 18.93 | 66.67 | 200.5857 | 0.9061 | 20.3559 |

## Five Competitive Baselines (Identical 200 Hz MuJoCo + Chrono SCM Corridor)

| Baseline | SR (%) | Autonomy (%) | MDBI (m) | Catastrophic (%) | Energy M_p | Peak Slip |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `collab_bev_translator` | 0.0 | 98.78 | 15.26 | 66.67 | 162.4297 | 0.8927 |
| `compressed_jpeg_regressor` | 0.0 | 99.52 | 15.37 | 66.67 | 207.2833 | 0.8925 |
| `model_free_pme_ppo_pivot` | 0.0 | 98.64 | 15.08 | 66.67 | 210.892 | 0.8928 |
| `oracle_lower_bound` | 0.0 | 100.0 | 8.44 | 0.0 | 34.249 | 0.9284 |
| `slow_3d_field` | 0.0 | 99.27 | 15.37 | 66.67 | 182.9547 | 0.8924 |
