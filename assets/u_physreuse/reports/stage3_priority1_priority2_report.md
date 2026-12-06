# Stage 3 Empirical Report: Priority 1 (`2×2×2` Factorial + Companions + Sample Efficiency) & Priority 2 (Strictly Causal M2P2 Action-Conditioned LOSO)

> **Evidence-Tier Boundary**:
> - **Priority 1** (`factorial_8cell_ablation_report.json`): **`sim_closed_loop_control`** on `sim_rendered_sensor` (`Isaac 4.5 RTX` held-out `site_004` + live `CLIP-ViT-B/32` @ `2.5 Hz` + `200 Hz MuJoCo 3.3.2` + `Chrono 10.0.0 SCM`, `3` eval seeds `0,1,2`, fixed `train_seed=0`, `420` total episodes: `156` factorial/companion + `264` sample-efficiency).
> - **Priority 2** (`stage3_real_lwir_m2p2_causal_action_eval.json`): **`real_world_offline_prediction`** on real outdoor `M2P2` (50 kg Clearpath Husky night LWIR+RGB, `n=209` strictly causal past-only RGB `<= lt`, action-aligned lookahead crop, `cmd_vel` action summary, bag-grouped inner CV, OOF Platt ECE, fold-recomputed leak-free LOSO) + `GO: Great Outdoors` (`n=425`).

---

## 1. Priority 1: `2×2×2` Factorial Module Isolation (`13` Cells × `3` Seeds × `2` Unseen Robots × `2` Burst Lengths = `156` Eps)

Target unseen embodiments (**excluded from cross-embodiment memory via dtype-matched `exclude_mu`**): `quadruped_anymal_d_ood_id` (50 kg quadruped) and `heavy_warthog_ugv_ood_extrap` (280 kg wheeled UGV, `5.1×` mass extrapolation). Matched Gilbert-Elliott link (`30%` loss, `L_burst in {1, 5}`), matched `2.5 Hz` live `CLIP-ViT-B/32` aerial capture, strictly matched precomputed lane risks & anchors for `risk_mpc` vs `cfm_ucwm`.

### 1.1 Complete 13-Cell Results (`n=12` episodes/cell; `n=6`/embodiment)

| Cell | Comm | Memory | Controller | Completion (`k/12`) | Wilson 95% CI | `ANYmal-D` | `Warthog 280 kg` | Safety Viol (%) | Nat Dyn Fail (%) | Timeout (%) | Mean `x` (m) | Episode Wire (KB) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `cell_01` | `pq8_latent` | `no_retrieval_parametric` | `risk_mpc` | `0/12` (`0.0%`) | `[0.0, 24.2]` | `0/6` | `0/6` | `41.7` | `50.0` | `58.3` | `14.8` | `26.2` |
| `cell_02` | `pq8_latent` | `no_retrieval_parametric` | `cfm_ucwm` | `0/12` (`0.0%`) | `[0.0, 24.2]` | `0/6` | `0/6` | `58.3` | `41.7` | `41.7` | `12.2` | `18.7` |
| `cell_03` | `pq8_latent` | `cross_embodiment_only` | `risk_mpc` | `6/12` (`50.0%`) | `[25.4, 74.6]` | `6/6` | `0/6` | `50.0` | `0.0` | `0.0` | `48.5` | `17.1` |
| **`cell_04`** | **`pq8_latent`** | **`cross_embodiment_only`** | **`cfm_ucwm`** | **`11/12` (`91.7%`)** | **`[64.6, 98.5]`** | **`6/6`** | **`5/6`** | **`0.0`** | **`0.0`** | `8.3` | **`88.0`** | **`27.4`** |
| `cell_05` | `webp_1500b` | `no_retrieval_parametric` | `risk_mpc` | `1/12` (`8.3%`) | `[1.5, 35.4]` | `1/6` | `0/6` | `16.7` | `0.0` | `75.0` | `65.5` | `755.9` |
| `cell_06` | `webp_1500b` | `no_retrieval_parametric` | `cfm_ucwm` | `0/12` (`0.0%`) | `[0.0, 24.2]` | `0/6` | `0/6` | `100.0` | `0.0` | `0.0` | `18.7` | `108.0` |
| `cell_07` | `webp_1500b` | `cross_embodiment_only` | `risk_mpc` | `6/12` (`50.0%`) | `[25.4, 74.6]` | `6/6` | `0/6` | `50.0` | `0.0` | `0.0` | `48.5` | `383.5` |
| **`cell_08`** | **`webp_1500b`** | **`cross_embodiment_only`** | **`cfm_ucwm`** | **`12/12` (`100.0%`)** | **`[75.8, 100.0]`** | **`6/6`** | **`6/6`** | **`0.0`** | **`0.0`** | `0.0` | **`88.0`** | `600.9` |
| `comp_scalar_mpc` | `scalar_risk_wire` (32 B) | `cross_embodiment_only` | `risk_mpc` | `6/12` (`50.0%`) | `[25.4, 74.6]` | `6/6` | `0/6` | `50.0` | `0.0` | `0.0` | `48.5` | `13.8` |
| `comp_scalar_cfm` | `scalar_risk_wire` (32 B) | `cross_embodiment_only` | `cfm_ucwm` | `11/12` (`91.7%`) | `[64.6, 98.5]` | `6/6` | `5/6` | `0.0` | `0.0` | `8.3` | `88.0` | `21.9` |
| `comp_perm_out` | `pq8_latent` | **`permuted_outcomes`** | `cfm_ucwm` | **`2/12` (`16.7%`)** | `[4.7, 44.8]` | `2/6` | `0/6` | `58.3` | `16.7` | `25.0` | `37.0` | `16.0` |
| `comp_perm_morph` | `pq8_latent` | **`permuted_morphology`** | `cfm_ucwm` | **`12/12` (`100.0%`)** | `[75.8, 100.0]` | `6/6` | `6/6` | `0.0` | `0.0` | `0.0` | `88.0` | `28.1` |
| `comp_threshold` | `pq8_latent` | `no_retrieval_parametric` | `handcoded_threshold` | `0/12` (`0.0%`) | `[0.0, 24.2]` | `0/6` | `0/6` | `50.0` | `50.0` | `50.0` | `11.0` | `22.2` |

### 1.2 Exact `2×2×2` Factorial Main Effects & Interactions (Completion SR %)
- **Main Effect — Cross-Embodiment Memory (`Cross-Emb` − `No-Retrieval`)**: **`+70.84 pp`** (`95.8%` vs `0.0%` under CFM; `50.0%` vs `4.2%` under MPC).
- **Main Effect — Controller (`CFM+UCWM` − `Matched-Input Risk-MPC`) — [RETRACTED / INVALIDATED BY AUDIT]**: Raw numbers showed `+20.84 pp` overall (`Warthog 11/12` vs `0/12`, `ANYmal-D 12/12` vs `12/12`), **HOWEVER** per-episode audit (`baselines.py:1662-1683`) proved `MatchedInputRiskMPCPlanner` hit `x = 9.00 m` (`safeV=True, natF=False, slip=0.17–0.24`) on `6/6` `Warthog` runs because `Warthog` (`vmax=2.2 m/s`) kept full forward speed while `turn_speed_pen` suppressed yaw rate during the `7 m` lane switch, whereas `CFM` fine-tuning demos explicitly included lane-change deceleration. **This `+45.8 pp` controller contrast is therefore a baseline tuning mismatch and is formally retracted.**
- **Interaction — `Memory × Controller` — [RETRACTED / INVALIDATED BY AUDIT]**: Raw interaction (`+25.00 pp`) was computed directly from the invalidated `MatchedInputRiskMPCPlanner` Warthog cells (`0/6` due to high-speed lane-switch yaw suppression in `baselines.py:1662-1683`) and is formally retracted alongside the `CFM − Risk-MPC` main effect.
- **Main Effect — Communication (`PQ-8` − `1-MTU WebP`)**: **`-4.17 pp`** (`11/12` vs `12/12` with CFM; `6/12` vs `6/12` with MPC; `32 B scalar_risk_wire` also achieves `11/12` with CFM). **Honest conclusion**: on 2-lane completion, `PQ-8`, `1-MTU WebP`, and `32 B scalar_risk_wire` are statistically tied; `PQ-8`'s advantage over `1-MTU WebP` is strictly **`21.9×` lower episode wire traffic (`27.4 KB` vs `600.9 KB`)** and receiver CPU compute (`6,692×` faster Rx decode), and over `32 B` scalar wire is multi-embodiment receiver-side re-evaluation.
- **Honest Diagnostic — `Shuffled-Exp` (`-75.0 pp`) vs `Shuffled-Morph` (`0.0 pp`)**: Permuting outcomes collapses completion (`91.7% -> 16.7%`), confirming genuine physical-outcome retrieval. Permuting ONLY `mu` does **not** degrade completion (`12/12 = 100%`) because all 4 corridor traps are universal hazards (unsafe for every robot); morphology-divergent tests require physics regimes where small/legged robots pass safely while heavy/wheeled robots fail (addressed separately in `node_035`–`node_037`).

---

## 2. Priority 1B: Unseen-Embodiment Sample-Efficiency Curve (`264` Eps across `3` Seeds, `N_self ∈ {0, 1, 2, 4, 8, 16}`)

| Arm | `N_self = 0` | `N_self = 1` | `N_self = 2` | `N_self = 4` | `N_self = 8` | `N_self = 16` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`with_cross_embodiment_prior`** | **`6/6 (100.0%)`** (`0%` viol) | `0/6 (0.0%)` (`66.7%` viol) | `0/6 (0.0%)` (`100%` viol) | `0/6 (0.0%)` (`100%` viol) | `0/6 (0.0%)` (`100%` viol) | `0/6 (0.0%)` (`100%` viol) |
| **`without_prior_scratch`** | `0/6 (0.0%)` (`50%` viol) | `0/6 (0.0%)` (`50%` viol) | `0/6 (0.0%)` (`50%` viol) | `0/6 (0.0%)` (`50%` viol) | `0/6 (0.0%)` (`50%` viol) | `0/6 (0.0%)` (`50%` viol) |

- **Critical Diagnostic (`AHA-027` — Episodic Buffer Flooding)**:
  1. Pure cross-embodiment prior (`N_self = 0`) achieves **`100.0%` (`6/6`, Wilson `[60.97%, 100.0%]`, `0%` violation)** with zero target-robot trials, while training from scratch (`without_prior_scratch`) remains at **`0/6 (0.0%)`** across all `16` corridor interactions.
  2. However, enabling naive unweighted episodic writes of successful safe-lane contacts (`record_successful_contacts=True`) immediately degrades `with_cross_embodiment_prior` from **`100%` (`N_self=0`) -> `0%` (`N_self=1..16`)**: high-priority episodic slots fill with safe-lane `0.0` failure records that override long-term cross-embodiment trap warnings on nearest-neighbor lookup. Online continual self-adaptation therefore requires **cosine-similarity gating + surprise/residual-triggered episodic writes** (not indiscriminate safe-contact flooding).

---

## 3. Priority 2: Real-World M2P2 Strictly Causal Lookahead + Action-Conditioned Regression & Leak-Free LOSO (`clip_vit_b32`, `n=209`)

Rebuilt directly from local raw ROS1 bags (`/mnt/nas/zhiweiw/data/public/m2p2/raw_bags/`) with strictly past-only RGB matching (`0 <= lt - rgb_t <= 0.25 s`), action-aligned lookahead footprint crops (`vision_crop_mode = "causal_action_aligned_lookahead"`), commanded `cmd_vel` `action_summary`, bag-grouped inner CV, OOF Platt scaling, and per-fold raw-component target re-standardization (`loso_label_source = "fold_train_raw_components"`):

| Modality Feature Set (Disjoint `burke_lake+lake_royal` -> `main_campus+west_campus_1`, `118 -> 91`) | Continuous $R^2$ | MAE | Spearman $\rho$ | OOF-Platt Calibrated AUC | 10-Bin ECE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `vision_only_lwir` | `-0.9651` | `0.6222` | `+0.0159` | `0.5270` | `0.0809` |
| `proprio_plus_action_only` | `-1.9027` | `0.7235` | `-0.0131` | `0.4915` | `0.0708` |
| `vision_plus_proprio_plus_action` | `-1.1082` | `0.6468` | `+0.0105` | `0.4670` | **`0.0577`** |

- **Honest Real-World Conclusion**: Fixing spatio-temporal alignment and adding linear `cmd_vel` action conditioning **does not cure** negative zero-shot continuous $R^2$ across only 2 training sites (`n=118`) in real night M2P2 (all 4 leak-free LOSO folds also have $R^2 < 0$). Three-modality fusion yields the lowest calibration error (`ECE 0.0577`) and improves LOSO calibrated AUC on `main_campus` (`0.6818` vs `0.3030` vision-only / `0.4091` proprio-only), while online causal `store k=5` recalibration lifts AUC from `0.3579 -> 0.6361` (still short of `0.82`, and per `node_034` `AHA-025` largely driven by site-offset tracking on LWIR). Meanwhile, `GO: Great Outdoors` wet/dry LWIR AUC remains `0.9811` vs `0.9584` daylight RGB / `0.8329` synthetic low-light RGB.
