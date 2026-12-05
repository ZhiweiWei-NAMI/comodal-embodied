# Stage 2 Branch B (`node_024`): Gilbert-Elliott Burst Loss + AoI Stress Summary

- **Channel**: `400 ms` latency, `50%` steady loss, `5 Hz` Tx clock (`1,500 B` MTU = `60.0 kbps` shared RF link), `L_burst in [1, 3, 5, 10]`
- **Design**: `5` seeds (`[0, 1, 2, 3, 4]`) × `3` embodiments × `6` methods = **`360` real 200 Hz MuJoCo + Chrono 10.0.0 SCM episodes** (`CLIP-ViT-B/32` on held-out `site_004` tiles, adapters & WVN priors fitted strictly on `site_000..003`).
- **Pass Gate (`L_burst in {3, 5}`: `Arm 2 >= 75%` & `>= +30 pp` vs `50 KB JPEG`)**: **`PASS`**

| `L_burst` | Mode | Method | 2-Lane 5 Hz | Air Tx | 50-Reg Budget | SR (%) | Cat (%) | Drop | Deliv Ep% | Delivered AoI p50 / p95 / Max (s) | Δ vs 50 KB JPEG | Δ_causal |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `1` | `iid_control` | `arm2_pq16_aoi` | 2.40 kbps | 2.40 kbps | 60.0 kbps | **100.00 ± 0.00** | 0.0 | 0.500 | 100.0% | 0.49 / 1.19 / 2.23 | +100.0 pp | +60.0 pp |
| `1` | `iid_control` | `arm2_pq8_aoi` | 1.60 kbps | 1.60 kbps | 40.0 kbps | **100.00 ± 0.00** | 0.0 | 0.499 | 100.0% | 0.49 / 1.19 / 2.23 | +100.0 pp | — |
| `1` | `iid_control` | `arm2_pq16_no_aoi` | 2.40 kbps | 2.40 kbps | 60.0 kbps | **100.00 ± 0.00** | 0.0 | 0.500 | 100.0% | 0.48 / 1.20 / 2.23 | — | — |
| `1` | `iid_control` | `arm3_pq16_counterfactual` | 2.40 kbps | 2.40 kbps | 60.0 kbps | **40.00 ± 27.89** | 33.3 | 0.496 | 100.0% | 0.45 / 1.19 / 2.13 | — | — |
| `1` | `iid_control` | `jpeg_wvn_50kb_uav_lwir` | 275.80 kbps | 53.87 kbps | — | **0.00 ± 0.00** | 73.3 | 0.494 | 46.7% | 21.89 / 57.63 / 62.94 | — | — |
| `1` | `iid_control` | `jpeg_wvn_50kb_unthrottled` | 283.12 kbps | 283.17 kbps | — | **93.33 ± 14.91** | 6.7 | 0.499 | 100.0% | 0.49 / 1.20 / 2.23 | — | — |
| `3` | `markov_burst` | `arm2_pq16_aoi` | 2.40 kbps | 2.40 kbps | 60.0 kbps | **93.33 ± 14.91** | 6.7 | 0.505 | 100.0% | 0.55 / 1.63 / 3.13 | +86.7 pp | +53.3 pp |
| `3` | `markov_burst` | `arm2_pq8_aoi` | 1.60 kbps | 1.60 kbps | 40.0 kbps | **100.00 ± 0.00** | 0.0 | 0.506 | 100.0% | 0.55 / 1.64 / 3.13 | +93.3 pp | — |
| `3` | `markov_burst` | `arm2_pq16_no_aoi` | 2.40 kbps | 2.40 kbps | 60.0 kbps | **100.00 ± 0.00** | 0.0 | 0.504 | 100.0% | 0.54 / 1.65 / 3.13 | — | — |
| `3` | `markov_burst` | `arm3_pq16_counterfactual` | 2.40 kbps | 2.40 kbps | 60.0 kbps | **40.00 ± 27.89** | 46.7 | 0.506 | 100.0% | 0.52 / 1.65 / 2.97 | — | — |
| `3` | `markov_burst` | `jpeg_wvn_50kb_uav_lwir` | 277.19 kbps | 54.20 kbps | — | **6.67 ± 14.91** | 73.3 | 0.523 | 53.3% | 8.54 / 26.04 / 30.43 | — | — |
| `3` | `markov_burst` | `jpeg_wvn_50kb_unthrottled` | 282.76 kbps | 282.76 kbps | — | **100.00 ± 0.00** | 0.0 | 0.501 | 100.0% | 0.53 / 1.63 / 3.08 | — | — |
| `5` | `markov_burst` | `arm2_pq16_aoi` | 2.40 kbps | 2.40 kbps | 60.0 kbps | **100.00 ± 0.00** | 0.0 | 0.494 | 100.0% | 0.48 / 2.49 / 4.92 | +86.7 pp | +60.0 pp |
| `5` | `markov_burst` | `arm2_pq8_aoi` | 1.60 kbps | 1.60 kbps | 40.0 kbps | **100.00 ± 0.00** | 0.0 | 0.496 | 100.0% | 0.48 / 2.51 / 4.92 | +86.7 pp | — |
| `5` | `markov_burst` | `arm2_pq16_no_aoi` | 2.40 kbps | 2.40 kbps | 60.0 kbps | **100.00 ± 0.00** | 0.0 | 0.492 | 100.0% | 0.48 / 2.53 / 4.91 | — | — |
| `5` | `markov_burst` | `arm3_pq16_counterfactual` | 2.40 kbps | 2.40 kbps | 60.0 kbps | **40.00 ± 14.91** | 46.7 | 0.498 | 100.0% | 0.52 / 2.60 / 4.76 | — | — |
| `5` | `markov_burst` | `jpeg_wvn_50kb_uav_lwir` | 277.44 kbps | 55.16 kbps | — | **13.33 ± 18.26** | 73.3 | 0.515 | 66.7% | 3.69 / 11.28 / 14.24 | — | — |
| `5` | `markov_burst` | `jpeg_wvn_50kb_unthrottled` | 281.65 kbps | 281.81 kbps | — | **93.33 ± 14.91** | 6.7 | 0.504 | 100.0% | 0.49 / 2.51 / 4.65 | — | — |
| `10` | `markov_burst` | `arm2_pq16_aoi` | 2.40 kbps | 2.40 kbps | 60.0 kbps | **66.67 ± 0.00** | 20.0 | 0.503 | 100.0% | 0.51 / 4.70 / 8.37 | +40.0 pp | +46.7 pp |
| `10` | `markov_burst` | `arm2_pq8_aoi` | 1.60 kbps | 1.60 kbps | 40.0 kbps | **86.67 ± 18.26** | 6.7 | 0.501 | 100.0% | 0.53 / 4.72 / 8.37 | +60.0 pp | — |
| `10` | `markov_burst` | `arm2_pq16_no_aoi` | 2.40 kbps | 2.40 kbps | 60.0 kbps | **93.33 ± 14.91** | 6.7 | 0.517 | 100.0% | 0.51 / 4.45 / 7.69 | — | — |
| `10` | `markov_burst` | `arm3_pq16_counterfactual` | 2.40 kbps | 2.41 kbps | 60.0 kbps | **20.00 ± 29.81** | 66.7 | 0.506 | 100.0% | 0.61 / 4.73 / 7.40 | — | — |
| `10` | `markov_burst` | `jpeg_wvn_50kb_uav_lwir` | 275.68 kbps | 55.12 kbps | — | **26.67 ± 27.89** | 60.0 | 0.570 | 80.0% | 2.85 / 9.47 / 12.28 | — | — |
| `10` | `markov_burst` | `jpeg_wvn_50kb_unthrottled` | 281.87 kbps | 282.18 kbps | — | **73.33 ± 27.89** | 26.7 | 0.554 | 93.3% | 0.57 / 4.62 / 6.99 | — | — |
