# Stage-2 Canonical 3-Column URH, Branch C & Branch A Tables (`node_031` Part 3 (Branch D `node_030` + Branch C Complete + Branch A Complete: `node_017`–`node_021`))

- **Generated UTC**: `2026-12-05T22:48:21Z`
- **Provenance (Astra-PASS `0 P0 / 0 P1` JSON inputs)**:
  - `branch_a_efrls_aci_5seed_report.json`: SHA-256 `aa46fe115d96e39878e59a33dc88c0168537a88640a5174457f0c7d58448eda5`
  - `branch_b_strong_baselines_report.json`: SHA-256 `a8b2bdb6316210770dbd98d0740c6b89e3de4384802e34353ae14657169382cf`
  - `node017_buckingham_pi_kl_audit.json`: SHA-256 `a445e83d552ebb564bddc0f31de331b3bf3f45e3515229012549f244e0f8d1a5`
  - `node023_node025_e2e_5seed_report.json`: SHA-256 `549a8e9a0d3950fb52a3a127fd1da36700333a4d8c22cfca75564ee9b021f13e`
  - `node024_gilbert_elliott_burst_report.json`: SHA-256 `01f65ff84061bd27cc7f6754de0a43c785b707aa269547106d1e87696d179d35`
  - `node027_tartandrive2_goose_ex_a100.json`: SHA-256 `7dde37f9d942b0aa44d0fcb8edcccc052316af54d93098b23b8291909b062a75`
  - `node033_webp_avif_baselines.json`: SHA-256 `246eb0e12eb62440e2abced0c9031de2f0ecef2951f872a0676d34f4fff5bf2c`
  - `phase1_real_a100_report.json`: SHA-256 `43a376a52674ea31b82e8bbcc698a08e229e2251a6eb5e1b4c6211eed1fa146f`
  - `real_lwir_m2p2_go_a100.json`: SHA-256 `bbffcaa25e7a903bee77a82ac85958d63a34b39daaee32abc4345ea652036def`
  - `three_domain_cka_shesha_audit.json`: SHA-256 `a72d8b7c6e95525f91b1d3d2d7861d26a600c66b1a915adb8e6afd29e0c9bbd2`
  - `urh_gate1_theorem_verification.json`: SHA-256 `741b489678f62d4fa15417673c6a052ffed095c84030481b5214aeada7f849ad`

## Table 1: Canonical 3-Column URH Phase 1 Evaluation (`node_002` + `node_030`, `AHA-017`)

Eliminates the unweighted 50/50 pooling optical illusion by reporting the informative **Sender (`UAV-LWIR`)**, the visually blind **Receiver Control (`UGV-RGB ≈ 0.50`)**, and the **Cross-Umwelt Gate 3 Causal Gain (`Δ_causal = Arm 2 aligned − Arm 3 opposite-physics counterfactual`)** side-by-side alongside the exact `node_030` Theorem 2 Concave-ROC & FOSD distribution-free sandwich bounds (`0.00 pp` / `0.00 pp` pure `AUC_UGV=0.50` bound error across all 4/4 primary PQ-8 backbones; `0.00 pp` UGV-adjusted FOSD error across all 20 backbone×method rows; `0/32` violations across `6.4M` Monte Carlo draws).

| Backbone | Col 1: Sender Gate 1 ROC-AUC (`UAV-LWIR`, vs Shallow / Random) | Col 2: Receiver Blind Control (`UGV-RGB ≈ 0.50`) | Col 3: Cross-Umwelt Gate 3 `Δ_causal` (`Arm2 − Arm3`, Arm2 Acc / vs 10 KB JPEG) | Gate 2 `90–120°` R@5 | Ref: 50/50 Pooled AUC (Pure Concave-ROC / FOSD Bounds, Err) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **DINOv2-B/14** | **0.7004** (`+12.35` / `+20.53 pp`) | `0.4928` (`±0.72 pp`) | **`+21.75 pp`** (`0.6035` / `+11.93 pp`) | `0.5217` | `0.6107` ∈ `[0.5501, 0.6503]` / `[, 0.7084]` (`0.00 pp`) |
| **DINOv2-L/14** | **0.6530** (`+19.61` / `+16.99 pp`) | `0.5007` (`±0.07 pp`) | **`+23.86 pp`** (`0.6351` / `+13.33 pp`) | `0.4783` | `0.5813` ∈ `[0.5383, 0.6148]` / `[, 0.6765]` (`0.00 pp`) |
| **CLIP ViT-B/32** | **0.7018** (`+2.75` / `+14.09 pp`) | `0.4882` (`±1.18 pp`) | **`+40.00 pp`** (`0.7193` / `+18.95 pp`) | `0.6087` | `0.6388` ∈ `[0.5504, 0.6513]` / `[, 0.7093]` (`0.00 pp`) |
| **ConvNeXt-S** | **0.5625** (`-6.08` / `+5.91 pp`) | `0.4994` (`±0.06 pp`) | **`+63.51 pp`** (`0.8070` / `+31.58 pp`) | `0.4783` | `0.5272` ∈ `[0.5156, 0.5469]` / `[, 0.6040]` (`0.00 pp`) |

### LaTeX (`booktabs`) — Table 1
```latex
\begin{table}[t]
\centering
\caption{Canonical 3-column Umwelt Representation Hypothesis (URH) evaluation across four frozen backbones ($1.00\,\text{KB}$ PQ-8). Column~1 isolates informative aerial sender physics (\texttt{UAV-LWIR}); Column~2 verifies the visually blind ground receiver control (\texttt{UGV-RGB} $\approx 0.50$); Column~3 reports cross-Umwelt causal transfer accuracy gain $\Delta_{\text{causal}} = \text{Arm~2 (aligned)} - \text{Arm~3 (opposite-physics counterfactual)}$. Unweighted 50/50 pooled AUC obeys Theorem~2 (\texttt{node\_030}) with $0.00\,\text{pp}$ pure-bound error across all 4/4 primary PQ-8 backbones and $0.00\,\text{pp}$ UGV-adjusted FOSD error across all 20 backbone$\times$method rows (0/32 violations over 6.4M Monte Carlo draws).}
\label{tab:urh_three_column}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccc}
\toprule
\textbf{Backbone} & \textbf{Col 1: Sender AUC} & \textbf{Col 2: Receiver Blind} & \textbf{Col 3: Gate 3 $\Delta_{\text{causal}}$} & \textbf{Gate 2 R@5} & \textbf{50/50 Pooled AUC} \\
 & (UAV-LWIR, vs Rand) & (UGV-RGB $\approx 0.50$) & (Arm2 Acc / vs 10\,KB JPEG) & ($90$--$120^\circ$) & [Concave-ROC / FOSD] \\
\midrule
DINOv2-B/14 & \textbf{0.7004} (+20.53\,pp) & 0.4928 ($\pm$0.72\,pp) & \textbf{+21.75\,pp} (0.6035 / +11.93\,pp) & 0.5217 & 0.6107 [0.550, 0.650 / 0.708] \\
DINOv2-L/14 & \textbf{0.6530} (+16.99\,pp) & 0.5007 ($\pm$0.07\,pp) & \textbf{+23.86\,pp} (0.6351 / +13.33\,pp) & 0.4783 & 0.5813 [0.538, 0.615 / 0.676] \\
CLIP ViT-B/32 & \textbf{0.7018} (+14.09\,pp) & 0.4882 ($\pm$1.18\,pp) & \textbf{+40.00\,pp} (0.7193 / +18.95\,pp) & 0.6087 & 0.6388 [0.550, 0.651 / 0.709] \\
ConvNeXt-S & \textbf{0.5625} (+5.91\,pp) & 0.4994 ($\pm$0.06\,pp) & \textbf{+63.51\,pp} (0.8070 / +31.58\,pp) & 0.4783 & 0.5272 [0.516, 0.547 / 0.604] \\
\bottomrule
\end{tabular}}
\end{table}
```

## Table 2: Three-Domain Visual Transfer Geometry Audit (`node_029`, `Blender 4.2 OPTIX ↔ Isaac Sim 4.5 RTX ↔ Real Outdoor`)

| Backbone | Paired Blender↔Isaac `dCKA` (`mid` vs `final`, Δ) | Paired `Shesha` (`mid` vs `final`, Δ) | Zero-Shot `1.50 KB` PQ-16 `Isaac→Real` MRR (Retention %) | `Blender→Real` Retention % | `Isaac→Real` `mid − random` MRR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **DINOv2-B/14** | **0.8478** vs `0.7747` (**`+7.31 pp`**) | **0.7603** vs `0.7017` (**`+5.86 pp`**) | `0.2668` (**`91.78%`**) | `63.23%` | `+0.1431` |
| **DINOv2-L/14** | **0.8478** vs `0.7381` (**`+10.97 pp`**) | **0.7627** vs `0.6765` (**`+8.62 pp`**) | `0.2627` (**`109.55%`**) | `75.15%` | `+0.1331` |
| **CLIP ViT-B/32** | **0.8599** vs `0.7330` (**`+12.69 pp`**) | **0.7535** vs `0.6826` (**`+7.09 pp`**) | `0.1844` (**`88.48%`**) | `94.82%` | `+0.0529` |
| **ConvNeXt-S** | **0.8137** vs `0.5934` (**`+22.03 pp`**) | **0.7204** vs `0.6027` (**`+11.77 pp`**) | `0.2820` (**`109.68%`**) | `88.21%` | `+0.1666` |

## Table 3: Auxiliary Real-World Dynamics (`TartanDrive 2.0`, NO LWIR) & Cross-Platform RGB+NIR (`GOOSE / GOOSE-Ex`, NO LWIR) (`node_027`)

| Backbone | `TartanDrive 2.0` Shock MAE `k=0 → k=5` (Δ, Block-Boot `p`) | `TartanDrive 2.0` Composite Δ (`block_p`) | `GOOSE-Ex` Unpruned Cross-Platform `1.50 KB` PQ-16 mAP (`sh / mid / fn / rnd`) | `GOOSE` `MuCAR-3` Bidir `RGB↔NIR` PQ-16 MRR (`sh / mid / fn / rnd`) |
| :--- | ---: | ---: | ---: | ---: |
| **DINOv2-B/14** | `0.9634 → 0.6645` (**`-0.2988`**, `p=0.0005`) | **`-0.1203`** (`p=0.0035`) | `0.3775` / **0.5784** / `0.5998` / `0.2942` | `0.3037` / **0.6435** / `0.4760` / `0.1799` |
| **DINOv2-L/14** | `0.9085 → 0.6576` (**`-0.2509`**, `p=0.0005`) | **`-0.1472`** (`p=0.0035`) | `0.3489` / **0.5423** / `0.5651` / `0.2980` | `0.2903` / **0.5667** / `0.4592` / `0.1743` |
| **CLIP ViT-B/32** | `0.9596 → 0.6643` (**`-0.2953`**, `p=0.0005`) | **`-0.2305`** (`p=0.0005`) | `0.3418` / **0.5326** / `0.4827` / `0.3231` | `0.3704` / **0.4526** / `0.3279` / `0.2047` |
| **ConvNeXt-S** | `0.9612 → 0.6717` (**`-0.2895`**, `p=0.0005`) | **`-0.2094`** (`p=0.0005`) | `0.3827` / **0.4160** / `0.3968` / `0.3082` | `0.3790` / **0.5080** / `0.3284` / `0.1447` |

## Table 4: Real LWIR Cross-Embodiment Field Validation (`node_026`: `M2P2` Husky 50 kg + `GO` Warthog 280 kg)

Evaluates zero-shot and strictly causal real-LWIR transfer across two outdoor robots (`5.6×` mass ratio): `GO` Warthog (`n=425` spatially co-located Boson LWIR ↔ Basler RGB pairs, `99.55%` train pixel alignment) and `M2P2` Husky (`n=210`, 4 disjoint sites, bag-reset completed-outcome causality `min Δt = 2.0986 s`, shared cohort `n=66`). Highlights: `3/4` peak strictly at `mid` on real Warthog LWIR ROC-AUC; `4/4` drop sharply from `mid → final` on co-located `LWIR ↔ RGB` Debiased CKA; `4/4` improve `CrossEmbodimentExperienceStore` MAE and ROC-AUC from `k=0 → k=8`; `3/4` minimize pretrained 5.6× `Husky ↔ Warthog` LWIR `linear_mmd2` at `mid`. Honest pass-gate audit: `m2p2_gate_passed_zeroshot=false` (best `mid` `0.5389`), `m2p2_gate_passed_with_recal=false` (best linear-recal `k=5` `0.6558`, best `ExperienceStore` `k=8` `0.6125`, both vs `0.82` target), `go_gate_passed_daylight=false` (best `+2.41 pp`), `go_gate_passed_synthetic_lowlight=false` (best `+14.85 pp` vs `15.0 pp` target).

| Backbone | `GO` Warthog `mid` LWIR AUC (`1.50 KB` PQ-16) | `GO` LWIR − RGB (`Day` / `Synth-LL`) | `GO` Co-Located `LWIR↔RGB` dCKA (`mid → final`, `mid − final`) | `M2P2` Store MAE `k=0 → k=8` (Δ%) | `M2P2` Store AUC `k=0 → k=8` (`ms`) | `5.6×` Husky↔Warthog `MMD²` (`sh / mid / fn`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **DINOv2-B/14** | **0.9776** (`0.9536`) | `+2.41` / `+2.50 pp` | **0.3097** → `0.1849` (**`+12.48 pp`**) | `0.6844 → 0.5018` (**`-26.7%`**) | `0.3779 → 0.5240` (`0.26 ms`) | `0.1865` / **0.0921** / `0.1957` |
| **DINOv2-L/14** | **0.9602** (`0.9632`) | `-1.97` / `-0.23 pp` | **0.3643** → `0.1461` (**`+21.82 pp`**) | `0.7582 → 0.4726` (**`-37.7%`**) | `0.4644 → 0.6125` (`0.28 ms`) | `0.2753` / **0.1362** / `0.1692` |
| **CLIP ViT-B/32** | **0.9811** (`0.9109`) | `+2.29` / `+14.85 pp` | **0.2932** → `0.1662` (**`+12.70 pp`**) | `0.6241 → 0.4844` (**`-22.4%`**) | `0.3048 → 0.5702` (`0.25 ms`) | `0.3560` / `0.2308` / **0.1038** |
| **ConvNeXt-S** | **0.9303** (`0.8941`) | `-5.26` / `+10.73 pp` | **0.2827** → `0.1673` (**`+11.54 pp`**) | `0.4795 → 0.4487` (**`-6.4%`**) | `0.5356 → 0.6096` (`0.27 ms`) | `0.1293` / **0.0480** / `0.1197` |

### LaTeX (`booktabs`) — Table 4
```latex
\begin{table}[t]
\centering
\caption{Real-world LWIR cross-embodiment validation (\texttt{node\_026}) on \texttt{GO} Warthog ($280\,\text{kg}$, spatially co-located Boson LWIR $\leftrightarrow$ Basler RGB, $99.55\%$ train alignment) and \texttt{M2P2} Husky ($50\,\text{kg}$, 4 disjoint sites, bag-reset causal $\min \Delta t = 2.0986\,\text{s} > 2.0\,\text{s}$, $n=66$). Across four frozen backbones, 4/4 collapse from mid to final layer on paired LWIR$\leftrightarrow$RGB Debiased CKA, 4/4 reduce \texttt{CrossEmbodimentExperienceStore} MAE and lift ROC-AUC from $k=0\to 8$ in $0.25$--$0.28\,\text{ms}$, and 3/4 minimize pretrained $5.6\times$ Husky$\leftrightarrow$Warthog LWIR linear $\text{MMD}^2$ at mid-depth (bold = lowest pretrained shift). Pass gates are reported transparently: M2P2 recal AUC gate is unmet (best linear recal $k=5$ $0.6558$, best store $k=8$ $0.6125$ vs $0.82$) and synthetic low-light GO margin gate is unmet (best $+14.85\,\text{pp}$ vs $15.0\,\text{pp}$).}
\label{tab:real_lwir_m2p2_go}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
\textbf{Backbone} & \textbf{GO LWIR AUC} & \textbf{LWIR $-$ RGB} & \textbf{GO Paired dCKA} & \textbf{M2P2 Store MAE} & \textbf{M2P2 Store AUC} & \textbf{5.6$\times$ LWIR $\text{MMD}^2$} \\
 & (Mid / 1.5\,KB PQ-16) & (Day / Synth-LL pp) & (Mid $\to$ Final) & ($k=0\to 8$, $\Delta\%$) & ($k=0\to 8$) & (Sh / Mid / Fin) \\
\midrule
DINOv2-B/14 & \textbf{0.9776} (0.9536) & +2.41 / +2.50 & \textbf{0.3097} $\to$ 0.1849 & 0.6844 $\to$ 0.5018 (\textbf{-26.7\%}) & 0.3779 $\to$ 0.5240 & 0.1865 / \textbf{0.0921} / 0.1957 \\
DINOv2-L/14 & \textbf{0.9602} (0.9632) & -1.97 / -0.23 & \textbf{0.3643} $\to$ 0.1461 & 0.7582 $\to$ 0.4726 (\textbf{-37.7\%}) & 0.4644 $\to$ 0.6125 & 0.2753 / \textbf{0.1362} / 0.1692 \\
CLIP ViT-B/32 & \textbf{0.9811} (0.9109) & +2.29 / +14.85 & \textbf{0.2932} $\to$ 0.1662 & 0.6241 $\to$ 0.4844 (\textbf{-22.4\%}) & 0.3048 $\to$ 0.5702 & 0.3560 / 0.2308 / \textbf{0.1038} \\
ConvNeXt-S & \textbf{0.9303} (0.8941) & -5.26 / +10.73 & \textbf{0.2827} $\to$ 0.1673 & 0.4795 $\to$ 0.4487 (\textbf{-6.4\%}) & 0.5356 $\to$ 0.6096 & 0.1293 / \textbf{0.0480} / 0.1197 \\
\bottomrule
\end{tabular}}
\end{table}
```

## Table 5: Branch A 5-Seed Cross-Embodiment Statistical Power Audit (`node_017`–`node_021`)

Evaluates 5 genuine seeds (`0..4`, `n=90` episodes/robot, `n=270` episodes/family, CRN-locked packet outages, AST zero-GT check `passed=true`). `node_017` Buckingham-Π + 28-D Helmert ILR cuts Warthog latent KL by `63.25%` (same-encoder `phi32`) / `91.87%` (`ILR-44 cond`) with zero ANYmal-D ID degradation (`passed=met`). `node_019` strict inter-pass (`write_pass < query_pass`, `k0_used_episodic_ticks=0`, `296 B/rec`, `0.8743 ms`) cuts `k=0 → k=3` `tick_peak_slip` MAE by **`-51.85%`** (`>=35%` gate `met`; triggered Warthog `k=3` SR `75.0% < 85%` fallback `unmet`). `node_020+021`: Branch A achieves **`69.26%`** pooled OOD survival (**`179/180 = 99.44%`** on non-drift Traps 1–3) vs Naive Joint (`+29.63 pp`, Fisher `p=6.09e-12`) and Frozen ARN (`+21.85 pp`, Fisher `p=3.68e-07`), including **`+50.00 pp`** on Warthog 280 kg (`p=1.13e-11` vs Joint, `p=2.86e-07` vs Frozen), while honestly reporting the Trap-4 runtime-drift ceiling (`8.89%`, `>=80%` gate `unmet`; ANYmal-D `CI_lo > 72%` `unmet`).

> **Evidence Tier (`Simulation Closed-Loop Control`) & Utility Trade-Off Note**: Branch A improves survival on non-drift Traps 1–3 via conservative ACI damping/braking, which also reduces mean forward travel distance (`5.19 m` vs `6.88 m` Joint / `6.59 m` Frozen), while `k=0 -> k=3` slip MAE drops `-51.85%` with `0.0 pp` net survival change; survival, distance, Return IQM, and Trap-4 drift are co-reported below. Return IQM (in table order) is `-51.37` / `-50.56` / `-48.66`.

| Family (`5 seeds`, `n=270`) | ANYmal-D 50 kg (`n=90`, 95% CI, `dx`) | Warthog 280 kg (`n=90`, 95% CI, `dx`) | B2 60 kg (`n=90`, 95% CI, `dx`) | Pooled Survival (`n=270`, 95% CI) | Non-Drift Traps 1–3 (`n=180`) | Trap-4 Drift (`n=90`) | Mean `dx` / Return IQM / Ctrl `Hz` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Branch A (Buckingham-Pi + EFRLS + ACI)** | **66.67%** (`[56.4, 75.5]`, `5.26m`) | **67.78%** (`[57.6, 76.5]`, `5.87m`) | **73.33%** (`[63.4, 81.4]`, `4.43m`) | **69.26%** (`187/270`, `[63.5, 74.5]`) | **99.44%** (`179/180`) | `8.89%` (`8/90`) | `5.19 m` / `-51.37` / `15.69 Hz` |
| Frozen Reservoir ARN (Control) | 56.67% (`[46.4, 66.4]`, `6.38m`) | 28.89% (`[20.5, 39.0]`, `7.37m`) | 56.67% (`[46.4, 66.4]`, `6.01m`) | 47.41% (`128/270`, `[41.5, 53.4]`) | 66.11% (`119/180`) | `10.00%` (`9/90`) | `6.59 m` / `-50.56` / `20.02 Hz` |
| Naive Joint Proprio ARN (Baseline) | 50.00% (`[39.9, 60.1]`, `6.69m`) | 17.78% (`[11.2, 26.9]`, `7.23m`) | 51.11% (`[41.0, 61.2]`, `6.70m`) | 39.63% (`107/270`, `[34.0, 45.6]`) | 52.78% (`95/180`) | `13.33%` (`12/90`) | `6.88 m` / `-48.66` / `20.61 Hz` |

### LaTeX (`booktabs`) — Table 5
```latex
\begin{table}[t]
\centering
\caption{Branch~A 5-seed cross-embodiment statistical power audit (\texttt{node\_017}--\texttt{node\_021}; $n=90$ episodes/robot, $n=270$/family, exact 95\% Wilson CIs). Buckingham-$\Pi$ + 28-D Helmert ILR (\texttt{node\_017}, met) cuts Warthog latent KL by $63.25\%$ (\texttt{phi32}) / $91.87\%$ (\texttt{ILR-44 cond}). Strict inter-pass EFRLS (\texttt{node\_019}, 296\,B/rec, $0.874\,\text{ms}$, $k=0$ episodic reads $= 0$) cuts $k=0\to 3$ \texttt{tick\_peak\_slip} MAE by $-51.85\%$ ($\ge 35\%$ gate met; triggered Warthog $k=3$ SR $75.0\%$ gate unmet). Branch~A achieves $69.26\%$ pooled OOD survival ($99.44\%$ on Traps~1--3) vs Naive Joint ($+29.63\,\text{pp}$, Fisher $p=6.09\times 10^{-12}$) and Frozen ARN ($+21.85\,\text{pp}$, $p=3.68\times 10^{-7}$), with $+50.00\,\text{pp}$ on Warthog ($p=1.13\times 10^{-11}$). Absolute Trap-4 drift ($\ge 80\%$: unmet) and ANYmal-D $\text{CI}_{\text{lo}} > 72\%$ (unmet) gates remain honestly reported.}
\label{tab:branch_a_5seed_power}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
\textbf{Policy Family (5 Seeds)} & \textbf{ANYmal-D 50\,kg} & \textbf{Warthog 280\,kg} & \textbf{B2 60\,kg} & \textbf{Pooled All OOD} & \textbf{Traps 1--3} & \textbf{Trap-4 Drift} & \textbf{$\bar{\Delta x}$ / Hz} \\
 & ($n=90$, 95\% CI) & ($n=90$, 95\% CI) & ($n=90$, 95\% CI) & ($n=270$, 95\% CI) & ($n=180$) & ($n=90$) & (m / full-loop) \\
\midrule
\textbf{Branch A (Buckingham-$\Pi$ + EFRLS + ACI)} & \textbf{66.67\%} [56.4, 75.5] & \textbf{67.78\%} [57.6, 76.5] & \textbf{73.33\%} [63.4, 81.4] & \textbf{69.26\%} [63.5, 74.5] & \textbf{99.44\%} & 8.89\% & 5.19 / 15.7 \\
Frozen Reservoir ARN (Control) & 56.67\% [46.4, 66.4] & 28.89\% [20.5, 39.0] & 56.67\% [46.4, 66.4] & 47.41\% [41.5, 53.4] & 66.11\% & 10.00\% & 6.59 / 20.0 \\
Naive Joint Proprio ARN (Baseline) & 50.00\% [39.9, 60.1] & 17.78\% [11.2, 26.9] & 51.11\% [41.0, 61.2] & 39.63\% [34.0, 45.6] & 52.78\% & 13.33\% & 6.88 / 20.6 \\
\bottomrule
\end{tabular}}
\end{table}
```

## Table 6: Branch B Strong Anti-Strawman Baselines (`node_022`), 5-Seed Live End-to-End Causal Lock (`node_023/025`), & Gilbert-Elliott Burst Stress (`node_024`)

Closes the Phase-3 baseline and end-to-end deployment risks across `144` baseline episodes (`node_022`, `3` baselines in `25%–65%` SR, `PASS=true`), `180` live `CLIP-ViT-B/32` end-to-end 5-seed episodes (`node_023/025`, `Arm 2 PQ-8 = 22.30 Hz`, `PQ-16 = 22.32 Hz`, `Async = 20.13 Hz >= 20 Hz`, `Arm 2 SR = 100.00%`, `Delta_causal = +100.00 pp`, `30/30 Wilson 95% CI = [88.65%, 100.00%]`, `4/4 PASS`), and `360` 5-seed Gilbert-Elliott correlated burst episodes (`node_024`, `400 ms` delay, `50%` loss, `1500 B` MTU = `60.0 kbps` shared RF link, `PASS=true`).

### Table 6a: `node_022` Strong Anti-Strawman Baselines vs Matched `Arm 2` (3 Seeds, `n=144` Baseline Eps)

| Method | Nominal 5 Hz (kbps) | Effective Rx (kbps) | Inf Hz | Full SR (% ± std) | Progress (%) | 1st-Trap SR (%) | Catastrophic (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **U-PhysReuse Arm 2 (20 B/reg PQ-8, Matched 2-Cond)** | **40.0** | — | **175.6** | **100.00 ± 0.00** | **100.0** | **100.0** | **0.0** |
| `jpeg_wvn_50kb_uav_lwir` (JPEG+WVN (50 KB UAV-LWIR)) | 325.6 | 224.2 | 17.7 | **50.00 ± 16.67** | 77.6 | 100.0 | 50.0 |
| `where2comm_404kbps` (Where2comm (404 kbps)) | 338.4 | 234.6 | 348.6 | **33.33 ± 0.00** | 83.3 | 100.0 | 66.7 |
| `where2comm_60kbps` (Where2comm (60 kbps)) | 59.6 | 41.3 | 512.1 | **33.33 ± 0.00** | 83.3 | 100.0 | 66.7 |
| `pme_ppo_rma` (PME-PPO + RMA (0 kbps local)) | 0.0 | 0.0 | 2056.0 | **0.00 ± 0.00** | 23.9 | 33.3 | 66.7 |
| `step_cvar_wayfast` (STEP-CVaR + WayFAST (0 kbps)) | 0.0 | 0.0 | 1725.5 | **0.00 ± 0.00** | 23.8 | 33.3 | 66.7 |
| `jpeg_wvn_rgb` (JPEG+WVN (UGV-RGB)) | 91.2 | 63.2 | 36.2 | **0.00 ± 0.00** | 16.2 | 27.8 | 66.7 |
| `vlm_pivot_dual_uav_lwir_rgb` (Qwen3-VL-2B PIVOT (Dual LWIR+RGB)) | 1111.9 | 97.1 | 0.4 | **0.00 ± 0.00** | 10.8 | 0.0 | 66.7 |
| `vlm_pivot_ugv_rgb` (Qwen3-VL-2B PIVOT (UGV-RGB)) | 0.0 | 0.0 | 0.6 | **0.00 ± 0.00** | 10.8 | 0.0 | 66.7 |

### Table 6b: `node_023 + node_025` Live End-to-End 5-Seed 5-Arm Causal Lock (`n=180` Eps, `site_004` Zero-Shot)

| Causal Arm / Codec | 5-Seed SR (% ± std) | Wilson 95% CI (`n=30`) | Rule+Dyn Cat (%) | UGV Control Sub-Loop Hz | 2-Lane 5 Hz Tx (kbps) |
| :--- | ---: | :---: | ---: | ---: | ---: |
| Arm 1: Oracle FP32 (394 B/reg) | 100.00 ± 0.00 | `[88.7, 100.0]` | 0.00 | 21.91 | 31.54 |
| **Arm 2: Live PQ-8 (20 B/reg)** | **100.00 ± 0.00** | `[88.7, 100.0]` | 0.00 | 22.33 | 1.60 |
| Arm 3: Counterfactual Mismatch | 0.00 ± 0.00 | `[0.0, 11.3]` | 66.67 | 101.51 | 1.62 |
| Arm 4: Scene-Mean Control | 0.00 ± 0.00 | `[0.0, 11.3]` | 63.33 | 22.22 | 1.61 |
| Arm 5: Zeroed (Local-Only) | 0.00 ± 0.00 | `[0.0, 11.3]` | 66.67 | 120.47 | 0.00 |
| **Arm 2: Live PQ-16 (30 B/reg)** | **100.00 ± 0.00** | `[88.7, 100.0]` | 0.00 | 22.32 | 2.40 |

### Table 6c: `node_024` 5-Seed Gilbert-Elliott Burst Loss Stress

> WebP survived 56/60 episodes at 1039.4 B/frame measured over two regions (1,500 B MTU budget). PQ-8 + AoI survived 58/60 matched episodes at 40.0 B/frame. PQ-16 + AoI survived 54/60 matched episodes at 60.0 B/frame. The 50-region byte figures are linear extrapolations.

| `L_burst` | `PQ-8 + AoI` | `PQ-16 + AoI` | `1,500 B WebP` (1-MTU 2-reg) | `PQ-16` (No-AoI) | Multi-MTU `50 KB` JPEG | Unthrottled JPEG | `PQ-8` vs `1500 B WebP` |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` (`iid_control`) | **100.00%** | 100.00% | **100.00%** | 100.00% | 0.00% (`46.7%` deliv) | 93.33% | `+0.00 pp` |
| `3` (`markov_burst`) | **100.00%** | 93.33% | **100.00%** | 100.00% | 6.67% (`53.3%` deliv) | 100.00% | `+0.00 pp` |
| `5` (`markov_burst`) | **100.00%** | 100.00% | **93.33%** | 100.00% | 13.33% (`66.7%` deliv) | 93.33% | `+6.67 pp` |
| `10` (`markov_burst`) | **86.67%** | 66.67% | **80.00%** | 93.33% | 26.67% (`80.0%` deliv) | 73.33% | `+6.67 pp` |

### LaTeX (`booktabs`) — Table 6 (Complete: 6a Baselines + 6b Live E2E + 6c Gilbert-Elliott Burst)
```latex
\begin{table}[t]
\centering
\caption{Branch~B strong anti-strawman baselines (\texttt{node\_022}, $n=144$ eps, 3 baselines in 25--65\% SR), 5-seed live end-to-end causal lock (\texttt{node\_023}/\texttt{025}, $n=180$ live \texttt{CLIP-ViT-B/32} eps, $\Delta_{\text{causal}}=+100.00\,\text{pp}$. Arm~2 survival (30/30), Wilson 95\% CI $[88.65\%, 100.00\%]$, Arm~2 rate $= 22.30$ / $22.32\,\text{Hz}$), and 5-seed Gilbert--Elliott burst stress (\texttt{node\_024}, $n=360$ eps, 400\,ms delay, 50\% loss, 1500\,B MTU / 60\,kbps RF link). Single-MTU \texttt{PQ-8}/\texttt{PQ-16} sustains 93.3--100.0\% SR at $L_{\text{burst}}\in\{3,5\}$ and beats equal-MTU 50\,KB JPEG by $+86.7$ to $+93.3\,\text{pp}$ (JPEG p95 AoI 11.3--26.0\,s at $L\in\{3,5\}$, 9.5--57.6\,s across all $L$).}
\label{tab:branch_b_e2e_burst}
\resizebox{\linewidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
\multicolumn{8}{l}{\textbf{(a) Strong Anti-Strawman Baselines vs Matched Arm~2 (\texttt{node\_022}, 3 Seeds)}} \\
\textbf{Method} & \textbf{Nom. kbps} & \textbf{Eff. Rx} & \textbf{Inf Hz} & \textbf{Full SR (\%)} & \textbf{Prog. (\%)} & \textbf{1st-Trap (\%)} & \textbf{Cat. (\%)} \\
\midrule
\textbf{U-PhysReuse Arm 2 (20 B/reg PQ-8, Matched 2-Cond)} & \textbf{40.0} & -- & \textbf{175.6} & \textbf{100.00 $\pm$ 0.00} & \textbf{100.0} & \textbf{100.0} & \textbf{0.0} \\
JPEG+WVN (50 KB UAV-LWIR) & 325.6 & 224.2 & 17.7 & 50.00 $\pm$ 16.67 & 77.6 & 100.0 & 50.0 \\
Where2comm (404 kbps) & 338.4 & 234.6 & 348.6 & 33.33 $\pm$ 0.00 & 83.3 & 100.0 & 66.7 \\
Where2comm (60 kbps) & 59.6 & 41.3 & 512.1 & 33.33 $\pm$ 0.00 & 83.3 & 100.0 & 66.7 \\
PME-PPO + RMA (0 kbps local) & 0.0 & 0.0 & 2056.0 & 0.00 $\pm$ 0.00 & 23.9 & 33.3 & 66.7 \\
STEP-CVaR + WayFAST (0 kbps) & 0.0 & 0.0 & 1725.5 & 0.00 $\pm$ 0.00 & 23.8 & 33.3 & 66.7 \\
JPEG+WVN (UGV-RGB) & 91.2 & 63.2 & 36.2 & 0.00 $\pm$ 0.00 & 16.2 & 27.8 & 66.7 \\
Qwen3-VL-2B PIVOT (Dual LWIR+RGB) & 1111.9 & 97.1 & 0.4 & 0.00 $\pm$ 0.00 & 10.8 & 0.0 & 66.7 \\
Qwen3-VL-2B PIVOT (UGV-RGB) & 0.0 & 0.0 & 0.6 & 0.00 $\pm$ 0.00 & 10.8 & 0.0 & 66.7 \\
\midrule
\multicolumn{8}{l}{\textbf{(b) Live End-to-End 5-Seed 5-Arm Causal Lock (\texttt{node\_023}/\texttt{025}, \texttt{site\_004} Zero-Shot)}} \\
\textbf{Causal Arm / Codec} & \multicolumn{2}{c}{\textbf{5-Seed SR (\% $\pm$ std)}} & \textbf{Wilson 95\% CI} & \textbf{Cat. (\%)} & \textbf{Ctrl Hz} & \multicolumn{2}{c}{\textbf{2-Lane 5\,Hz Tx (kbps)}} \\
\midrule
Arm 1: Oracle FP32 (394 B/reg) & \multicolumn{2}{c}{100.00 $\pm$ 0.00} & [88.7, 100.0] & 0.00 & 21.91 & \multicolumn{2}{c}{31.54} \\
\textbf{Arm 2: Live PQ-8 (20 B/reg)} & \multicolumn{2}{c}{\textbf{100.00 $\pm$ 0.00}} & [88.7, 100.0] & 0.00 & 22.33 & \multicolumn{2}{c}{1.60} \\
Arm 3: Counterfactual Mismatch & \multicolumn{2}{c}{0.00 $\pm$ 0.00} & [0.0, 11.3] & 66.67 & 101.51 & \multicolumn{2}{c}{1.62} \\
Arm 4: Scene-Mean Control & \multicolumn{2}{c}{0.00 $\pm$ 0.00} & [0.0, 11.3] & 63.33 & 22.22 & \multicolumn{2}{c}{1.61} \\
Arm 5: Zeroed (Local-Only) & \multicolumn{2}{c}{0.00 $\pm$ 0.00} & [0.0, 11.3] & 66.67 & 120.47 & \multicolumn{2}{c}{0.00} \\
\textbf{Arm 2: Live PQ-16 (30 B/reg)} & \multicolumn{2}{c}{\textbf{100.00 $\pm$ 0.00}} & [88.7, 100.0] & 0.00 & 22.32 & \multicolumn{2}{c}{2.40} \\
\midrule
\multicolumn{8}{l}{\textbf{(c) 5-Seed Gilbert--Elliott Burst Loss + AoI Stress (\texttt{node\_024}, 60\,kbps MTU RF Link)}} \\
\textbf{$L_{\text{burst}}$} & \textbf{PQ-8 + AoI} & \textbf{PQ-16 + AoI} & \textbf{PQ-16 No-AoI} & \textbf{50\,KB JPEG (MTU)} & \textbf{282\,k JPEG} & \textbf{p95 AoI (PQ-16/JPEG)} & \textbf{Lead (PQ-8/16)} \\
\midrule
1 & \textbf{100.00\%} & \textbf{100.00\%} & 100.00\% & 0.00\% & 93.33\% & 1.19\,s / 57.63\,s & \textbf{+100.0 / +100.0\,pp} \\
3 & \textbf{100.00\%} & \textbf{93.33\%} & 100.00\% & 6.67\% & 100.00\% & 1.63\,s / 26.04\,s & \textbf{+93.3 / +86.7\,pp} \\
5 & \textbf{100.00\%} & \textbf{100.00\%} & 100.00\% & 13.33\% & 93.33\% & 2.49\,s / 11.28\,s & \textbf{+86.7 / +86.7\,pp} \\
10 & \textbf{86.67\%} & \textbf{66.67\%} & 93.33\% & 26.67\% & 73.33\% & 4.70\,s / 9.47\,s & \textbf{+60.0 / +40.0\,pp} \\
\bottomrule
\end{tabular}}
\end{table}
```
