# Stage 2 Branch B (`node_023` + `node_025`): End-to-End Full-Pipeline Merge & 5-Seed 5-Arm Causal Lock

- **Seeds**: `[0, 1, 2, 3, 4]` (`N=5` seeds, `180` real 200 Hz MuJoCo + Chrono 10.0.0 SCM episodes: `150` PQ-8 + `30` PQ-16)
- **Embodiments**: `['heavy_warthog_ugv_ood_extrap', 'quadruped_anymal_d_ood_id', 'sc2i_agv_4wd4ws']`
- **Conditions**: `['drop_30pct', 'nominal_35m']` (`vision_hz = 12.0`, common `tx_hz = 5.0` Markov clock)
- **All Gates Passed**: **`True`**

## Pass Gates (`node_023` + `node_025`)

| Gate | Observed | Threshold | Status |
| :--- | ---: | ---: | :---: |
| Full-loop UGV control rate | Arm 2 PQ-8 `22.30 Hz`, Arm 2 PQ-16 `22.32 Hz`, async `20.13 Hz` | `>= 20.0 Hz` | `PASS` |
| Arm 2 (`PQ-8` 20 B/reg) SR | `100.00%` | `>= 90.0%` | `PASS` |
| `Delta_causal (Arm 2 - Arm 3)` | `+100.00 pp` (`p = 0.0625`) | `>= +75.0 pp` | `PASS` |
| 5-Seed 95% Bootstrap CI width | seed `0.00 pp` / ep `0.00 pp` | `< 10.0 pp` | `PASS` |

## 5-Arm Causal Protocol (`PQ-8`, `20 B/reg`, Real `site_004` LWIR -> OpenCLIP ViT-B/32 -> Phase 2 UC-WM + Store)

| Causal Arm | SR (% mean ± std) | 95% Boot CI (%) | Catastrophic (%) | MDBI (m) | Energy `M_p` | Control Hz | Tx kbps |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm1_oracle_modality_upper_bound` | `100.00 ± 0.00` | `[100.00, 100.00]` | `0.00` | `91.7` | `275.1` | `21.9` | `31.54` |
| `arm2_true_aligned` | `100.00 ± 0.00` | `[100.00, 100.00]` | `0.00` | `92.5` | `290.5` | `22.3` | `1.60` |
| `arm3_mismatched_audit` | `0.00 ± 0.00` | `[0.00, 0.00]` | `66.67` | `10.3` | `160.9` | `101.5` | `1.62` |
| `arm4_intact_no_private_mean` | `0.00 ± 0.00` | `[0.00, 0.00]` | `63.33` | `23.1` | `643.4` | `22.2` | `1.61` |
| `arm5_zeroed_local_only` | `0.00 ± 0.00` | `[0.00, 0.00]` | `66.67` | `10.3` | `170.4` | `120.5` | `0.00` |

## `PQ-16` (`30 B/reg`, `1.50 KB @ 50 reg`) Arm 2 Verification

- **Arm 2 (`PQ-16`) SR**: `100.00 ± 0.00%` (95% Boot CI `[100.00, 100.00]%`, `tx_kbps = 2.40`, `control_hz = 22.3 Hz`)

## Disjoint `site_004` Zero-Shot Retrieval Separation (`PQ-8`)

- Trap 1 (Shrub - Sedge): `+0.619`, Trap 2 (Mud - Crust): `+0.599`, Trap 3 (Scree - Gravel): `+0.400`
