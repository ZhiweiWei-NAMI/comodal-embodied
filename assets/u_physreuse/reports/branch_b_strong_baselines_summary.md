# Branch B (node_022): Anti-Strawman Strong Baselines on 200 Hz MuJoCo + Chrono SCM

- **Seeds**: `[0, 1, 2]` (`ddof=1`) | **Embodiments**: `sc2i_agv_4wd4ws, quadruped_anymal_d_ood_id, heavy_warthog_ugv_ood_extrap`
- **Griffin Conditions**: `nominal_35m, drop_30pct` | **Corridor**: `88.0 m` | **Runtime Drift**: `True`
- **Real VLM Backend**: `Qwen/Qwen3-VL-2B-Instruct` on `NVIDIA GeForce RTX 4090` (cache SHA-256: `3302094d411ad6f6...`)
- **Pass Gate (`>=3` baselines in `25%–65%+` SR)**: **`3` baselines `>= 25%` SR (`PASS=True`)**
- **U-PhysReuse Phase 3 Matched 2-Condition Reference** (`nominal_35m + drop_30pct`, `18` eps across 3 seeds, derived from `phase3_multiseed_3seeds_report.json` Astra PASS `#218`): `Arm 2 [20 B/region PQ-8, nominal 40.0 kbps @ 5 Hz, Phase-3 benchmark pooled median policy rate 175.61 Hz]` = **`100.00 ± 0.00%` SR**, `0.00 ± 0.00%` catastrophic, `∞` MDBI (`5`-condition 45-ep Phase 3 full sweep: **`95.55 ± 3.85%` SR**, `0.00 ± 0.00%` catastrophic).

## 1. Progressive Diagnostics & Bandwidth Comparison (Mean ± Std Across Seeds)

| Baseline | Nominal @ 5 Hz (Frame B) | Effective Rx (kbps) | Inf Hz | Full SR (%) | Progress (%) | 1st-Trap SR (%) | Post-Contact Rec (%) | Catastrophic (%) | Pooled MDBI (m) | Energy M_p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vlm_pivot_ugv_rgb` | 0.0 kbps (0 B) | 0.0 | 0.6 | **0.00 ± 0.00** | 10.8 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 66.7 ± 0.0 | 14.52 | 102.9 ± 0.0 |
| `vlm_pivot_dual_uav_lwir_rgb` | 1111.9 kbps (27797 B) | 97.1 | 0.4 | **0.00 ± 0.00** | 10.8 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 66.7 ± 0.0 | 14.62 | 99.8 ± 0.0 |
| `jpeg_wvn_rgb` | 91.2 kbps (2281 B) | 63.2 | 36.2 | **0.00 ± 0.00** | 16.2 ± 1.6 | 27.8 ± 9.6 | 38.9 ± 9.6 | 66.7 ± 0.0 | 22.52 | 142.1 ± 22.9 |
| `jpeg_wvn_50kb_uav_lwir` | 325.6 kbps (8140 B) | 224.2 | 17.7 | **50.00 ± 16.67** | 77.6 ± 20.9 | 100.0 ± 0.0 | 94.4 ± 9.6 | 50.0 ± 16.7 | 146.56 | 245.3 ± 68.0 |
| `pme_ppo_rma` | 0.0 kbps (0 B) | 0.0 | 2056.0 | **0.00 ± 0.00** | 23.9 ± 0.1 | 33.3 ± 0.0 | 44.4 ± 19.2 | 66.7 ± 0.0 | 32.84 | 200.4 ± 53.2 |
| `step_cvar_wayfast` | 0.0 kbps (0 B) | 0.0 | 1725.5 | **0.00 ± 0.00** | 23.8 ± 0.0 | 33.3 ± 0.0 | 66.7 ± 0.0 | 66.7 ± 0.0 | 33.05 | 281.2 ± 0.0 |
| `where2comm_60kbps` | 59.6 kbps (1489 B) | 41.3 | 512.1 | **33.33 ± 0.00** | 83.3 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 66.7 ± 0.0 | 116.35 | 272.6 ± 3.3 |
| `where2comm_404kbps` | 338.4 kbps (8461 B) | 234.6 | 348.6 | **33.33 ± 0.00** | 83.3 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 66.7 ± 0.0 | 116.49 | 280.1 ± 3.7 |

## 2. Per-Embodiment Breakdown (Full SR % / Mean Progress %)

| Baseline | `sc2i_agv_4wd4ws` | `quadruped_anymal_d_ood_id` | `heavy_warthog_ugv_ood_extrap` |
| :--- | ---: | ---: | ---: |
| `vlm_pivot_ugv_rgb` | 0.0% (10.2% prog) | 0.0% (12.1% prog) | 0.0% (10.2% prog) |
| `vlm_pivot_dual_uav_lwir_rgb` | 0.0% (10.2% prog) | 0.0% (12.0% prog) | 0.0% (10.2% prog) |
| `jpeg_wvn_rgb` | 0.0% (11.2% prog) | 0.0% (26.8% prog) | 0.0% (10.8% prog) |
| `jpeg_wvn_50kb_uav_lwir` | 0.0% (60.2% prog) | 66.7% (76.7% prog) | 83.3% (95.8% prog) |
| `pme_ppo_rma` | 0.0% (11.9% prog) | 0.0% (12.0% prog) | 0.0% (47.7% prog) |
| `step_cvar_wayfast` | 0.0% (11.8% prog) | 0.0% (11.9% prog) | 0.0% (47.7% prog) |
| `where2comm_60kbps` | 0.0% (75.0% prog) | 100.0% (100.0% prog) | 0.0% (75.0% prog) |
| `where2comm_404kbps` | 0.0% (75.0% prog) | 100.0% (100.0% prog) | 0.0% (75.0% prog) |
