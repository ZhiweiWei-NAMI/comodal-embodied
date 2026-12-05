# U-PhysReuse Exploration Tree (`exploration_tree.md`)

> Synchronized 1:1 with [exploration_tree.json](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/exploration_tree.json) (`33` total nodes: `16` Stage-1 + `16` Stage-2 `node_017`–`node_032` + `1` Stage-2+ extension `node_033`; see [03_next_stage_plan_node017_032.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/03_next_stage_plan_node017_032.md)). Rooted at **`node_000_shallow_linear_illusion`**.
> **Mandatory Tree-Review Rule**: Whenever a new scientific *Aha Moment* or falsification emerges, review the **entire** tree top-down from `node_000_shallow_linear_illusion` before attaching new pivot/falsification branches.

---

## 1. Visual Exploration Lineage

```mermaid
flowchart TD
    N0["node_000_shallow_linear_illusion<br/>[FALSIFIED] Legacy Shallow Linear Alignment (518 turns)"]
    N0A["node_000a_shallow_v47_codec_overfit<br/>[FALSIFIED] V4.7 v2 Overfit & 08B->2B 2-3x SV Amp"]
    N0B["node_000b_gmrf_residual_falsification<br/>[FALSIFIED] 8KB Residual Whitened (GMRF <3.5%)"]
    N0C["node_000c_h1_h2_depth_falsification<br/>[VALIDATED] H1 RandViT Illusion & H2 Mid-Late 58-75% Peak"]

    N1["node_001_midlayer_3d_anchor_phys_ffm<br/>[VALIDATED PASS #120/#157 | Sim Gate 2 5.5x + Real 3.5m Patch Mid 0.672 > Final 0.473 > Shallow 0.411]"]
    N10["node_010_aha_asymmetric_umwelt_collapse<br/>[AHA PASS #192] Stop-Grad FFM + log1p(Stiff) R2 +0.544 & 4/4 Gate 3 PASS (+63.5pp)"]
    N11["node_011_aha_random_thermal_dc_illusion<br/>[AHA VALIDATED] RandViT Caught LWIR Median DC Shortcut (#120 PASS)"]
    N12["node_012_aha_real_agtcv_cross_site_recalibration<br/>[4/4 BACKBONES #180] Causal Recal MAE -48.9%..-55.9% & AUC 0.850..0.913 (ConvNeXt k=0 0.751)"]
    N13["node_013_aha_small_n_adapter_regularization<br/>[4/4 BACKBONES #180] Low-Rank/PCA 1KB PQ-8 Beats MLP on 4/4 (+50..80% MRR, 2.7..3.5x R@1)"]

    N2["node_002_cross_umwelt_codec_pq8_flow<br/>[VALIDATED PASS #192] 4/4 Gate 2 PASS (14x) & 4/4 Gate 3 PASS (+21.8..+63.5pp vs Arm 3)"]
    N16["node_016_aha_pq16_discrete_bottleneck_pareto<br/>[AHA PASS #225] 1.5KB PQ-16 Beats 10.1KB FP16 & 50KB JPEG (+23.5..+30.5pp); Full R2 2x Sym / 9x No-Log1p"]
    N3["node_003_mujoco_chrono_blender_sim<br/>[Astra PASS #88/#94/#98/#125/#167] Real-3D Sim + Hero RGB/LWIR & 6-Robot Plates"]
    N4["node_004_ucwm_cfm_embodiment_reuse<br/>[VALIDATED PASS #197 | OOD B2 75% / ANYmal-D 66.7% / Warthog 41.7% (+16.7pp Extrap) @ 27.2Hz]"]
    N14["node_014_aha_arn_bimodal_saturation_illusion<br/>[AHA PASS #173] 3-Seed ARN Weight Ratio 1.02 vs 1.36 & -22.4% CFM Error (-30.1% Quad)"]
    N15["node_015_aha_joint_proprio_encoder_training<br/>[PARTIALLY_VALIDATED_TRADEOFF #232] Joint Proprio WM -16.7% & Warthog Alarm 66.7%, Reservoir Wins OOD Policy"]
    N5["node_005_five_arm_causal_audit_baselines<br/>[VALIDATED 3-SEED PASS #218 | +95.55±3.85pp Delta_causal, Arm 2 95.55% SR (0% Cat) vs 0% Baselines]"]

    N17["node_017_buckingham_pi_dimensionless_proprio<br/>[VALIDATED PASS #349] Buckingham-Pi + ILR28 (Warthog KL -63.3%..-91.9%, 0 ID Regress)"]
    N18["node_018_decoupled_dual_branch_proprio<br/>[PARTIALLY_VALIDATED_TRADEOFF #349] Frozen Ortho SimNorm Cures OOD Drop (61.1%==61.1%, WM -9.4%); Pure Proprio Ambiguity -> node_019/020"]
    N19["node_019_efrls_rma_296b_online_writeback<br/>[VALIDATED PASS #368] 2s EFRLS + 296B Memory (0.87ms, -51.9% k=3 Slip MAE Across All 3 OOD)"]
    N20["node_020_aci_conformal_flow_safety_filter<br/>[PARTIALLY_VALIDATED_TRADEOFF #368] ACI Envelope: 99.4% Traps 1-3 & +50pp Warthog (Honest Trap-4 Ceiling)"]
    N21["node_021_five_seed_n90_power_audit<br/>[PARTIALLY_VALIDATED_TRADEOFF #368 | n=1,095] 69.3% vs 39.6% Joint (p=6.1e-12) & 47.4% Frozen (p=3.7e-7)"]

    N22["node_022_strong_anti_strawman_baselines<br/>[VALIDATED PASS #329 | 3-Seed 144 Ep] 3 Strong Baselines 33.3-50.0% SR vs 100% Matched Arm 2"]
    N23["node_023_phase3_end_to_end_pipeline_merge<br/>[VALIDATED PASS R4 | 180 Ep] Live CLIP+PQ-8/16+Policy 22.3/22.3Hz (20.1Hz Async), 100% SR, +100pp"]
    N24["node_024_gilbert_elliott_burst_aoi_stress<br/>[VALIDATED PASS R3 | 360 Ep] GE Burst L=3,5: 93.3-100% SR (+86.7..+93.3pp vs Equal-MTU JPEG)"]
    N25["node_025_phase3_five_seed_causal_pareto_lock<br/>[VALIDATED PASS R4 | 5 Seeds] 5-Arm Causal Lock (0.00pp CI Width, 684 Branch B Eps)"]

    N26["node_026_real_lwir_m2p2_great_outdoors<br/>[VALIDATED PASS #311 | 4/4 A100] Real LWIR GO AUC 0.981 (4/4 dCKA Mid>Final) & M2P2 Store MAE -37.7%"]
    N27["node_027_tartandrive2_goose_ex_aux_field<br/>[VALIDATED PASS #300 | 4/4 A100] TartanDrive2 Block-Boot p=0.0005 & GOOSE RGB<->NIR 4/4 Mid Peak"]
    N28["node_028_isaac45_local_rtx4090_4trap_renders<br/>[VALIDATED PASS #263 | Local RTX 4090] Isaac 4.5 RTX 3,000 Pairs (LWIR r=0.9919, MAE=0.294C)"]
    N29["node_029_three_domain_cka_shesha_transfer<br/>[VALIDATED PASS #277 | 4/4 A100-80GB] Mid +13.3pp dCKA / +8.3pp Shesha & 4/4 Isaac->Real >=85% PASS (ConvNeXt 109.7%)"]

    N30["node_030_urh_gate1_pooling_theorem<br/>[VALIDATED PASS #253 | 6.4M MC] URH Gate 1 50/50 Pooling Theorem (0.00pp Max Err)"]
    N31["node_031_urh_tables_and_camera_ready_figures<br/>[VALIDATED PASS Parts 1-4] Tables 1-6 (MD+LaTeX) + Fig 9-12 (<1.1MiB, 13 Figs <1.7MiB)"]
    N32["node_032_final_regression_astra_lock_release<br/>[VALIDATED | 32/32 Closed] 5-Seed Core Lock (3-Seed node_022), 94/94 SHA-256 & Global Astra PASS"]
    N33["node_033_webp_avif_strong_codec_baselines<br/>[VALIDATED PASS 0P0/0P1 | 300 Eps] PQ-16 Beats WebP/AVIF+CLIP (+15.8..19.7pp, 6692x Rx) & 50-Reg Scaling (1 vs 18-24 Frags)"]

    N0 --> N0A
    N0 --> N0B
    N0 --> N0C
    N0 --> N3
    N0C --> N1
    N1 --> N2
    N1 --> N10
    N1 --> N11
    N1 --> N12
    N1 --> N13
    N10 --> N2
    N11 --> N2
    N13 --> N2
    N12 --> N4
    N2 --> N16
    N2 --> N4
    N16 --> N4
    N3 --> N4
    N4 --> N14
    N4 --> N15
    N4 --> N5
    N14 --> N5
    N15 --> N5

    N15 --> N17 --> N18 --> N19 --> N20 --> N21
    N5 --> N22 --> N23 --> N24 --> N25
    N20 --> N23
    N12 --> N26 --> N27
    N3 --> N28 --> N29
    N26 --> N29
    N2 --> N30 --> N31
    N21 --> N32
    N25 --> N32
    N27 --> N32
    N29 --> N32
    N31 --> N32
    N16 --> N33
    N24 --> N33
```

---

## 2. Node Ledger (Negative Results First + Active 3-Week Branches)

| Node ID | Parent | Status | Window / Stage | Model Route | Core Verdict / Metrics |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`node_000_shallow_linear_illusion`** | `null` | `falsified` | Legacy (`11-21 ~ 12-03`) | Historical (7 sessions / 518 turns) | Root anchor: shallow LFM is retinal pixel transport, not semantic alignment; reusable math distilled in [SHALLOW_LEGACY_ASSETS.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/SHALLOW_LEGACY_ASSETS.md). |
| `node_000a_shallow_v47_codec_overfit` | `node_000` | `falsified` | Legacy Phase 4–6 | `astra R1/R2 -> A100` | `1 KB` beat AVIF (`+5.25 pp`), `4/8 KB` lost (`41.25% -> 38.75%` ep20->49 overfit vs AVIF `46.0%`); `08B->2B` `sv_max=6.60` (`KL 3.1×`). |
| `node_000b_gmrf_residual_falsification` | `node_000` | `falsified` | Legacy Phase 6 | First-principles OOS probe | `8 KB` neural residual spatially whitened (`r(d=1)=+0.185`, DC `1.71%`); GMRF removes `< 3.5%` variance. |
| `node_000c_h1_h2_depth_falsification` | `node_000` | `validated` | Legacy Phase 6 | First-principles probe | Confirmed H1 (`RandViT` LFM `R^2=0.38–0.56`) & H2 (FFM zeros random `0.05`, trained peaks `58.3%–91.7%`; `MMStar`/`MMVP` peak `58.3%–75.0%`). |
| **`node_001_midlayer_3d_anchor_phys_ffm`** | `node_000c` | **`validated` (#120/#157 PASS)** | **Phase 1 Prelim (Days 1–3)** | `hydrogen R1 -> astra PASS (#87/#120/#157) -> neon-r2` | Sim Gate 2 PASS (`2.67× -> 5.5×`); on real 8.2 km `3.5 m` forward-offset chassis-free patches (`#153`), `mid` (`0.6473`, low-rank **`0.6715`**) beats `shallow` (`0.4106`, `+23.67 pp`), `final` (`0.4734`, `+17.39 pp` late-layer collapse!), & `random` (`0.4058`, `+24.15 pp`), with `2.0×` `90–120°` R@5. |
| **`node_010_aha_asymmetric_umwelt_collapse`** | `node_001` | **`validated` (AHA #185)** | **Phase 1 Breakthrough** | `neon-r2 -> neon-align Colab A100 (#185)` | **VALIDATED on `4/4` A100 backbones**: Stop-grad asymmetric FFM + `log1p(stiffness)` cured stiffness `R²` (`-1.18 -> +0.5443`, `self_stitch = 0.8645 AUC`) and hit **`Delta_causal = +63.51 pp`** (`80-bit PQ-8 = 97.9%` of lossless Arm 1)! |
| **`node_011_aha_random_thermal_dc_illusion`** | `node_001` | **`validated` (AHA)** | **Phase 1 Falsification** | `neon-r2 -> astra PASS #120` | Mandatory `untrained_random` caught LWIR full-frame median DC shortcut (`0.8438`); clean `#120` cache verified `mid = 0.8112 > shallow = 0.6472 (+16.40 pp)`. |
| **`node_012_aha_real_agtcv_cross_site_recalibration`** | `node_001` | **`validated` (4/4 Backbones #180)** | **Phase 1 Real Field A100** | `neon-r2 -> Colab A100-40GB (#180)` | **UNIVERSAL 4/4 VALIDATION**: `convnext_small` zero-shot champion (`1.0 KB` `mid_ffm_pq8 = 0.7174`, `k=0` stream `0.7512` matching `32×`-larger JPEG `0.7633`; `mid > final +15.46 pp, > shallow +16.91 pp`); honest DINOv2 RGB-park contrast (`~5×` `eRank` vs random); strictly causal `j < t` recalibration cuts MAE **`-48.9%` to `-55.9%`** & boosts `k=5` AUC to **`0.8503–0.9130`** across **all `4/4` backbones**! |
| **`node_013_aha_small_n_adapter_regularization`** | `node_001` | **`validated` (4/4 Backbones #180)** | **Phase 1 Real Field A100** | `neon-r2 -> Colab A100-40GB (#180)` | **UNIVERSAL 4/4 VALIDATION**: Low-Rank / PCA `1.0 KB` PQ-8 beats unconstrained MLP on pure-feature `~90°` retrieval across **all `4/4` backbones** (`dinov2_b14 +79.6%`, `dinov2_l14 +77.2%`, `convnext_s 3.50× R@1 / MRR 0.2447`, `clip 2.66× R@1 / MRR 0.2079`), plus highest GPS `R@1 = 0.5769`! |
| **`node_002_cross_umwelt_codec_pq8_flow`** | `node_010`, `node_013` | **`validated` (Astra PASS #192)** | **Phase 1 Complete (Days 4–7)** | `neon-align (#185/#191) -> astra PASS #192` | **`4/4` A100 Backbones VALIDATED & `0 P0 / 0 P1` PASS**: **Gate 2 `4/4` PASS** (`clip 0.6087 = 14.0×` shallow) & **Gate 3 `4/4` PASS** (`convnext_s +63.51 pp` `Delta_causal`, `+31.58 pp` vs 10 KB JPEG; `clip +40.00 pp`; `dinov2_l14 +23.86 pp`; `dinov2_b14 +21.75 pp`); spawned `node_016`. |
| **`node_016_aha_pq16_discrete_bottleneck_pareto`** | `node_002` | **`validated` (Astra PASS #225)** | **Phase 1 Pareto & Ablation** | `neon-align (#224 A100) -> astra PASS #225` | **VALIDATED & PASS (`0 P0 / 0 P1`)**: **`1.50 KB` `PQ-16` (`0.7719 / 0.7684`, `+54.39..+56.14 pp`)** beats `5.30 KB` INT8 (`3.53×`) & `10.10 KB` FP16 (`6.73×`) & crushes `50 KB`-cap RGB/LWIR JPEG (`+23.51..+30.52 pp`, `11.9×–18.3×` measured / `33.3×` vs cap); `ConvNeXt-S Full` `mean R² = +0.2076` (`~2×` Sym, `9×` No-Log1p); `CLIP Full` (`0.7435 AUC`) beats `Sym` (`+9.47 pp`), `Shallow`, `LFM`, `Rand` with positive `mean R² = +0.0461` vs `No-Log1p -0.1208` (`0.7642 AUC`) & `+43.16 vs +38.95 pp` `Delta_causal`. |
| **`node_003_mujoco_chrono_blender_sim`** | `node_000` | **`validated` (#125/#167 PASS)** | **Phase 1–2** | `sol fast -> astra PASS (#88/#94/#98/#125/#167)` | Full real-3D MuJoCo 3.3.2 + Chrono SCM + Blender 4.2.23 OPTIX stack & publication hero figures (`fig_4traps_rgb_vs_lwir_plate.png`, `fig_robot_cohort_lineup.png`) **100% 0 P0 / 0 P1 Astra PASS**. |
| **`node_004_ucwm_cfm_embodiment_reuse`** | `node_002`, `node_003`, `node_012` | **`validated` (Astra PASS #197)** | **Phase 2 (Week 2)** | `neon-p2-train (#150/#195) -> astra PASS #197` | **VALIDATED & `0 P0 / 0 P1` PASS**: With ARN beats No-ARN on `3/3` OOD robots (`B2 75.0% vs 58.3% [+16.7 pp]`, `Warthog 41.7% vs 25.0% [+16.7 pp]`, `ANYmal-D 66.7% vs 58.3% [+8.3 pp]`); matched `9/9` Trap 4 drift `live_phi_2s` **`22.22% vs 0.00%`** (`-9.6%` WM MSE) @ **`27.22 Hz`**. |
| **`node_014_aha_arn_bimodal_saturation_illusion`** | `node_004` | **`validated` (Astra PASS #173)** | **Phase 2 3-Seed Ablation (`#171`)** | `neon-p2-train (6x A100-40GB) -> astra PASS #173` | **VALIDATED & PASS (3 seeds)**: No-ARN bimodal weight saturation (`{0.4, 2.5}`, `max/min` weight `1.3603` vs **`1.0194`** with ARN, `~10×` std explosion) hid worse unweighted CFM error behind lower weighted train loss; **ARN cuts unweighted DiT-CFM error `-22.4%` mean** (`-30.1%` quadruped, `-24.3%` AGV, `-13.4%` rover)! |
| **`node_015_aha_joint_proprio_encoder_training`** | `node_004` | **`partially_validated_tradeoff` (Astra PASS #232)** | **Phase 2 3-Seed Ablation** | `neon-p2-train (#231 A100) -> astra PASS #232` | **PARTIALLY VALIDATED TRADE-OFF (`0 P0 / 0 P1`, `AHA-013b`)**: Within-ep bounded Mahalanobis joint proprio cuts 3-OOD mean WM loss **`-16.7%`** (all `4/4` incl. train ref improve), ODE MSE **`-8.1%`**, lifts `Warthog` drift alarms `0% -> 66.7%`, & wins gated steering (`55.6% > 50.0% > 44.4%`), while frozen 1D-CNN+GRU reservoir preserves higher closed-loop OOD policy extrapolation (`58.3% vs 45.8%`)! |
| **`node_005_five_arm_causal_audit_baselines`** | `node_004`, `node_014`, `node_015` | **`validated` (3-Seed PASS #218)** | **Phase 3 (Week 3)** | `neon-mem-pol -> astra PASS (#107/#201/#218)` | **VALIDATED ACROSS 3 SEEDS (`225+45` eps, `0 P0 / 0 P1`)**: **`Delta_causal = +95.55 ± 3.85 pp`** (`Arm 2` `20 B/reg` PQ-8 **`95.55 ± 3.85% SR` = `97.7%` of Arm 1 @ `19.3×` compression, `0.00 ± 0.00%` cat** vs `Arms 3–5` & all `5` baselines **`0.00 ± 0.00% SR`**, `175.61 ± 2.20 Hz` policy)! |
| **`node_017_buckingham_pi_dimensionless_proprio`** | `node_015` | **`validated` (Astra PASS #349)** | **Stage 2 Branch A (`2d`, `A100-1`+CPU)** | `neon-p2-train (#348) -> astra PASS #349` | **VALIDATED (`0 P0 / 0 P1`, `passed=true`)**: Buckingham-$\Pi$ + `28-D` Helmert ILR tangent KL cuts `280 kg` Warthog shift **`-63.25%` (`phi32`), `-66.71%` (`cond48`), `-91.87%` Full / `-64.26%` Diag (`cond44_ilr`)**, zero `ANYmal-D` ID regression (`66.67% == 66.67%`)! |
| **`node_018_decoupled_dual_branch_proprio`** | `node_017` | **`partially_validated_tradeoff` (Astra PASS #349)** | **Stage 2 Branch A (`3d`, 5 Seeds)** | `neon-p2-train (#348) -> astra PASS #349` | **PARTIALLY VALIDATED TRADE-OFF (`0 P0 / 0 P1`, `AHA-021`)**: Frozen orthogonal pre-`spectral_norm` `SimNorm` Branch A cures `node_015`'s `-13.9 pp` OOD drop (**`22/36 = 61.11%` tying frozen baseline**, WM `-9.4%`, B3 `gated 61.11% > 55.56%`), while low-FPR pure-proprio calibration exposes rough-terrain-vs-drift ambiguity (`b1_fp=25.9%`, `b2_post=11.1%` -> motivates `node_019/020`)! |
| **`node_019_efrls_rma_296b_online_writeback`** | `node_018` | **`validated` (Astra PASS #344/#368)** | **Stage 2 Branch A (`3d`, 5 Seeds)** | `neon-p2-train (#366) -> astra PASS #368` | **VALIDATED ON LATENCY, SCHEMA, & SLIP-MAE (`0 P0 / 0 P1`)**: `0.8743 ms < 1.0 ms`, `296 B`, `k0_used=0`, **`-51.85%` mean `k=0->3` `tick_peak_slip` MAE cut** (`ANYmal-D -51.04%`, `Warthog -55.47%`, `B2 -49.04%`; honest Warthog `k=3` `75.0% < 85%` fallback boolean)! |
| **`node_020_aci_conformal_flow_safety_filter`** | `node_019` | **`partially_validated_tradeoff` (Astra PASS #344/#368)** | **Stage 2 Branch A (`3d`, `1,095` Eps)** | `neon-p2-train (#366) -> astra PASS #368` | **PARTIALLY VALIDATED TRADE-OFF (`0 P0 / 0 P1`, `AHA-022`)**: External ACI + risk-damped guidance clamp + quadruped `kp` scaling hits **`179/180 = 99.44%` on Traps 1–3** (`Warthog 60/60=100%`, `B2 60/60=100%`) and rescues `Warthog` **`+50.00 pp` (`67.78%`, `p=1.13e-11`)**, while exposing full-width Trap-4 mud+payload drift ceiling (`8.89%`)! |
| **`node_021_five_seed_n90_power_audit`** | `node_020` | **`partially_validated_tradeoff` (Astra PASS #368)** | **Stage 2 Branch A (`2d`, `n=270`/fam)** | `neon-p2-train (#366) -> astra PASS #368` | **POWERED `p < 1e-6` WIN (`0 P0 / 0 P1`, `1,095` eps)**: Pooled OOD **`69.26%` `[63.5, 74.5]` (IQM `68.52%`)** vs Naive Joint **`39.63%` (`+29.63 pp, p = 6.09e-12`, all 3 robots `p < 0.05`!)** & Frozen ARN **`47.41%` (`+21.85 pp, p = 3.68e-07`)** (honest `ANYmal-D` all-trap CI low `56.4% <= 72%` from Trap 4)! |
| **`node_022_strong_anti_strawman_baselines`** | `node_005` | **`validated` (Astra PASS #329)** | **Stage 2 Branch B (`5d`, Local 4090+CPU)** | `neon-mem-pol (#326) -> astra PASS #329` | **VALIDATED ACROSS 3 SEEDS (`144` eps, `0 P0 / 0 P1`, `pass_gate_met=true`)**: **`3` strong baselines in `33.33%–50.00%` SR** (`jpeg_wvn_50kb_uav_lwir 50.00 ± 16.67%` @ `325.6 kbps`, `where2comm_404kbps 33.33%` @ `338.4 kbps`, `where2comm_60kbps 33.33%` @ `59.6 kbps`; `77.6%–83.3%` prog, `100%` 1st-Trap) vs matched 2-cond **`Arm 2 = 100.00 ± 0.00%` @ `40.0 kbps`**; scene-agnostic `Qwen3-VL-2B` (`0.00%`, `10.8%` prog) proves VLMs require physics-anchored alignment! |
| **`node_023_phase3_end_to_end_pipeline_merge`** | `node_022`, `node_020` | **`validated` (Astra PASS Round-4)** | **Stage 2 Branch B (`3d`, `180` Eps)** | `neon-r2 (#337) -> neon-mem-pol -> astra PASS Round-4` | **VALIDATED (`0 P0 / 0 P1`, `4/4` PASS)**: Live `CLIP-ViT-B/32` (`site_004` zero-shot) + `20 B/reg PQ-8` / `30 B/reg PQ-16` + A100 policy hits **`22.30 / 22.325 Hz`** (`20.13 Hz` async `>= 20 Hz`), **`Arm 2 SR = 100.00%`**, **`Delta_causal = +100.00 pp`**, zero GT violations! |
| **`node_024_gilbert_elliott_burst_aoi_stress`** | `node_023` | **`validated` (Astra PASS Round-3)** | **Stage 2 Branch B (`2d`, `360` Eps)** | `neon-r2 (20 shards) -> astra PASS Round-3` | **VALIDATED (`0 P0 / 0 P1`, `AHA-023`)**: Under `400 ms` + `50%` loss (`60 kbps` MTU RF link), `L=3,5` single-MTU `Arm 2` holds **`93.3%–100.0%` SR** (`p95 AoI 1.63–2.49 s`), crushing equal-MTU `50 KB` JPEG (`6.7%–13.3%`, `p95 AoI 11.3–26.0 s`) by **`+86.7..+93.3 pp`** (`L=10`: `86.7%` vs `26.7%`, `+60.0 pp`)! |
| **`node_025_phase3_five_seed_causal_pareto_lock`** | `node_024` | **`validated` (Astra PASS Round-4)** | **Stage 2 Branch B (`2d`, 5 Seeds)** | `neon-mem-pol (15 shards) -> astra PASS Round-4` | **VALIDATED (`0 P0 / 0 P1`, `684` Branch B eps)**: 5-seed (`0..4`) 95% Bootstrap CI width **`0.00 pp` (`< 10 pp` PASS)** across seed-level & episode-level `Delta_causal = +100.00 pp` (`Arm 1/2 PQ-8 & PQ-16 100.00%` vs `Arms 3–5 0.00%`)! |
| **`node_026_real_lwir_m2p2_great_outdoors`** | `node_012` | **`validated` (Astra PASS #311)** | **Stage 2 Branch C1 (`4d`, `A100-40GB`+NAS)** | `neon-r2 (#309) -> astra PASS #311` | **VALIDATED ON `4/4` BACKBONES (`0 P0 / 0 P1`, `8.5 GB` NAS — Branch C `4/4` 100% PASS!)**: Co-located (`99.55%`) `GO` Warthog `280 kg` LWIR Wet AUC `0.930–0.981` (`1.50 KB` PQ-16 `0.894–0.963`) & **`4/4` sharp `mid -> final` `LWIR<->RGB` dCKA drop (`0.283–0.364 -> 0.146–0.185`)**; `M2P2` Husky `50 kg` (`dt >= 2.10 s` bag-reset causal) `4/4` store MAE cut `-6.4%..-37.7%`; `3/4` `5.6×` cross-camera LWIR MMD min at `mid` (honest daylight `+2.41 pp` & synth low-light `+14.85 pp` flags)! |
| **`node_027_tartandrive2_goose_ex_aux_field`** | `node_026` | **`validated` (Astra PASS #300)** | **Stage 2 Branch C1 (`4d`, `A100-40GB`+NAS)** | `neon-align (#299) -> astra PASS #300` | **VALIDATED ON `4/4` BACKBONES (`0 P0 / 0 P1`, `has_lwir=false`)**: `TartanDrive 2.0` moving-block bootstrap (`block_len=5`) `k=5 vs k=0` `4/4` significant on `shock` (`p = 0.0005`, `dinov2_l14 -27.6%` `part_a_pass=True`) & `composite` (`p <= 0.0035`); `GOOSE/GOOSE-Ex` bidirectional `MuCAR-3 RGB<->NIR` `1.50 KB` PQ-16 `4/4` strict `mid` peak (`0.4526–0.6435`) + unpruned cross-platform (`MuCAR-3/Spot/ALICE`) `4/4` `mid > shallow & random` (`clip 0.5326` & `convnext_s 0.4160` beat all 3)! |
| **`node_028_isaac45_local_rtx4090_4trap_renders`** | `node_003` | **`validated` (Astra PASS #263)** | **Stage 2 Branch C2 (`3d`, Local `bld` RTX 4090)** | `sol-scene-integ (#257) -> astra PASS #263` | **VALIDATED & `0 P0 / 0 P1` PASS**: Single local RTX 4090 (`GPU 1`, `4.76 GiB` VRAM, `ov_cache 312.5 MiB -> 204 KiB`, `0` `/` writes) official `isaacsim` 4.5 PathTracing (`36 spp`): **`3,000` leak-free RGB+`uint16` LWIR pairs** (`2,000` train / `1,000` eval), **`r = 0.9919` / `MAE = 0.294 °C`** LWIR parity vs Blender 4.2 OPTIX, all previews `< 1.7 MB`! |
| **`node_029_three_domain_cka_shesha_transfer`** | `node_028`, `node_026` | **`validated` (Astra PASS #277)** | **Stage 2 Branch C (`2d`, `A100-80GB`)** | `neon-align (#275) -> astra PASS #273/#277` | **VALIDATED ON `4/4` BACKBONES × 3 DOMAINS (`0 P0 / 0 P1`)**: `mid` beats `final` on `4/4` backbones (**avg `+13.25 pp` Debiased CKA, `+8.34 pp` Shesha**); **`4/4` backbones pass `>= 85%` Isaac 4.5 RTX -> Real Outdoor `[AGT-CV+M2P2+GO]` zero-shot `1.50 KB` PQ-16 MRR retention** (`convnext_s 109.68%` FULL 3-DOMAIN PASS, `dinov2_l14 109.55%`, `dinov2_b14 91.78%`, `clip 88.48%`)! |
| **`node_030_urh_gate1_pooling_theorem`** | `node_002` | **`validated` (Astra PASS #253)** | **Stage 2 Branch D (`1d`, Local CPU)** | `hydrogen R1 (AHA-017) -> neon-align (#252) -> astra PASS #253` | **VALIDATED & `0 P0 / 0 P1` PASS (`6.4M` MC samples, `32` cells)**: Exact tie-aware $H(A,B)$ 4-term decomp (`0.000000 pp` err, `0/32` violations across `1/4` disjoint, `1/2` matched, `3/4` concave-ROC, & `0.0014 pp` non-concave FOSD ceiling); **`0.00 pp` max err** (`< 1.5 pp`) across `4/4` A100 backbones & all `20` rows! |
| **`node_031_urh_tables_and_camera_ready_figures`** | `node_030` | **`validated` (Parts 1–4 PASS)** | **Stage 2 Branch D (`3d`, Local `bld`)** | `neon-align + coord -> astra PASS (#310/#322/#371/Part4-R2)` | **ALL 4 PARTS `0 P0 / 0 P1` PASS**: Tables 1–6 (Markdown + LaTeX `booktabs` + JSON) & `fig9` (`1.05 MiB`), `fig10` (`0.92 MiB`), `fig11` (`0.92 MiB`), `fig12` (`1.00 MiB`, 300 DPI) — all `13` publication figures `< 1.7 MiB`, Stage-1 `fig2`–`fig8` untouched! |
| **`node_032_final_regression_astra_lock_release`** | `node_025`, `node_021`, `node_027`, `node_029`, `node_031` | **`validated` (32/32 Closed)** | **Stage 2 Convergence (`All Nodes`)** | `all branches -> global gpt-6.2-astra -> release lock` | **`32/32` NODES CLOSED (`25 validated`, `4 partially_validated_tradeoff`, `3 falsified` legacy)**: `1,779` Stage-2 certified 200 Hz episodes, `94/94` bit-exact catalog SHA-256s, all 4 reviewer risks closed, global Astra sign-off & verified NAS release tarball! |
| **`node_033_webp_avif_strong_codec_baselines`** | `node_024`, `node_016` | **`validated` (Astra PASS 0 P0 / 0 P1)** | **Stage 2+ Extension (`2026-12-05`)** | `hydrogen R1 -> astra fast -> strict sol -> astra PASS` | **VALIDATED (`0 P0 / 0 P1`, `AHA-024`, `fig13 802 KiB`)**: **Part A (`42` cells × `3` seeds)**: Even with anti-strawman `Decode-then-CLIP` (`AVIF 2 KB 61.05%`, `WebP 1.5 KB 58.60%` > `JPEG 55.44%`; RGB blind `46–51%`), **`1.50 KB PQ-16` (`76.84%`, `+56.14 pp`)** leads by **`+15.8..+19.7 pp`** at **`~6,692×` faster CPU Rx (`0.133` vs `888 ms`)**! **Part B (`300` 200 Hz eps, 5 seeds)**: Multi-MTU `50 KB` WebP (`0–53.3%`) & AVIF (`0–20.0%`) collapse under HoL; 1-MTU 2-lane WebP recovers (`93.33%` mean, `51 ms`) vs 1-MTU AVIF (`66.67%`, `178 ms` Enc+Dec!) & **`Arm 2 PQ-8` (`96.67%` #1)** while burning `17.3×–35.1×` per-region bytes (`25.8–35.1 KB / 18–24` frags for 50-region scene vs `1` MTU PQ)! |
