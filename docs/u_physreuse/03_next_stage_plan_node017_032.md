# U-PhysReuse Stage 2 Execution Plan: 4-Branch Parallel-Convergent Sprint (`node_017`–`node_032`)

> **Stage 2 Launch Mandate (`2026-12-04`)**: Following `0 P0 / 0 P1` Astra Global Sign-Off on Stage 1 (`node_000`–`node_016`, 16 nodes), Stage 2 launches **16 structured nodes (`node_017`–`node_032`, bringing the canonical DAG in [exploration_tree.json](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/exploration_tree.json) to 32 nodes)** across **4 parallel research branches (`Branches A–D`)** that converge into a 5-seed full-pipeline regression lock (`node_032`).
>
> **Companion Documents**: [01_research_motivation.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/01_research_motivation.md) · [02_execution_plan.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/02_execution_plan.md) · [HANDOFF.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/HANDOFF.md) · [WORKFLOW_RULES.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/WORKFLOW_RULES.md) · [exploration_tree.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/exploration_tree.md) · [aha_moments.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/aha_moments.md)

---

## 1. Scientific Diagnosis: The 4 Stage-1 Open Questions Closed by Stage 2

Stage 1 (`node_000`–`node_016`) established cross-umwelt mid-layer alignment (`4/4` backbones passing Gate 2 & Gate 3 up to `+63.51 pp`, `1.50 KB` `PQ-16` beating `10.10 KB` FP16 & `50 KB`-cap RGB/LWIR JPEG), real-world `8.2 km` AGT-CV causal recalibration (`4/4` backbones cutting slip MAE `-48.9%` to `-55.9%`), ARN-stabilized multi-embodiment world-model/policy training (`-22.4%` unweighted DiT-CFM error, `+16.68 pp` OOD extrapolation survival), and 3-seed 200 Hz closed-loop causal dominance (`+95.55 ± 3.85 pp`). At the same time, our honest negative-results-first discipline surfaced **four concrete scientific/reviewer vulnerabilities** that Stage 2 resolves in parallel:

1. **Issue A — Bidirectional Dimensional Mismatch & Joint Proprio Specialization (`node_015`, `AHA-013` / `AHA-016`)**:
   - End-to-end joint proprio training (`node_015`) unlocked `66.67%` Warthog drift alarms and cut 3-OOD open-loop WM error `-16.7%`, yet trailed the frozen 1D-CNN+GRU reservoir on closed-loop OOD extrapolation (`45.83%` vs `58.34%`).
   - First-principles dimensional audit (`AHA-016`) revealed a **bidirectional raw-SI scale mismatch** relative to the `22–55 kg` wheeled/tracked/32-kg-quadruped training cohort: `Warthog` (`280 kg`) exhibits `5.6×` mass, `~16.5×` yaw inertia $I_{zz}$, and Froude regime $Fr_{\max} = 1.29$, whereas `ANYmal-D` (`50 kg` on `4 × 15 mm` hemispherical point feet) exhibits **`~5.2×` higher ground contact pressure (`42.5 kPa` vs `~8.1 kPa` wheeled)** driving nonlinear Bekker-Wong sinkage $z = (p/k_{\text{eq}})^{1/n}$. Furthermore, `n=24` (`18` Extrap) episodes lacked statistical power (`p = 0.5639`, two-sided Fisher exact).
   - **Branch A Fix (`node_017`–`node_021`)**: Buckingham-$\Pi$ dimensionless proprioception ($\Pi_v, \Pi_\omega, \Pi_\tau, \Pi_p, a/g$) + decoupled dual-branch control/drift architecture (`SpectralNorm + SimNorm` control vs `stop-grad` drift monitor) + `2 s` EFRLS/RMA online ID & `296 B` memory write-back + Adaptive Conformal Inference (ACI) safety filter + powered `5-seed × 18-ep` (`n=90/robot`) audit.

2. **Issue B — All-Zero Baseline Optics & Cached-vs-Live Closed-Loop Pipeline (`node_005`)**:
   - In Stage 1 (`#218`), all 5 fitted baselines scored `0.00 ± 0.00%` SR on the `88.0 m` 4-trap corridor because single-trap uncalibrated traversability or synchronous visual blind spots caused `66.67%` catastrophic entrapment (or `8.44 m` conservative halt). Reviewers will suspect strawman tuning unless competitive VLM/RL/communication baselines achieve non-trivial `25%–65%` corridor survival and progressive partial-credit metrics are reported alongside end-to-end live vision->codec->policy execution and bursty packet loss.
   - **Branch B Fix (`node_022`–`node_025`)**: Refactor 5 genuinely strong anti-strawman baselines (`Async Qwen3-VL-8B / Qwen2.5-VL-7B PIVOT Slow-Fast-Brain`, strong `JPEG+WVN` w/ `50 KB` LWIR variant, privileged-critic `PME-PPO`+RMA, `STEP-CVaR + WayFAST`, `Where2comm` @ `60 / 404 kbps`) + progressive metrics (`Progress %`, `First-Trap SR`, `Post-Contact Recovery`), merge the full end-to-end live vision + `PQ-8/PQ-16` + A100 policy loop (`>= 20 Hz`), stress-test Gilbert-Elliott correlated burst loss + AoI (`p95 AoI 1.4–3.2 s`), and lock a 5-seed 5-Arm causal audit.

3. **Issue C — Real-World LWIR Cross-Embodiment Field Data & Hardware-RT Photoreal Sim-to-Real (`node_012`, `node_003`)**:
   - Stage 1's `8.2 km` `AGT-CV / GA3T` field sweep validated cross-site RGB+GPS+IMU recalibration on Husky, while real outdoor **LWIR + proprioception** across heterogeneous robot masses and Tier 2 Isaac Sim 4.5.0 RTX photoreal+thermal rendering remained open.
   - **Factual Dataset & Hardware Rules Locked for Stage 2** (synchronized in [02_execution_plan.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/02_execution_plan.md)):
     - **P0 Real LWIR Field Datasets**: **`M2P2`** (Clearpath Husky `50 kg`, calibrated `1280×1024` thermal LWIR + `/cmd_vel` + `/odom` + IMU) and **`GO: Great Outdoors`** (Clearpath Warthog `280 kg`, FLIR Boson `640` LWIR + stereo RGB + 23 off-road terrain classes incl. mud/puddles — enabling a real **`5.6×` mass-ratio Husky ↔ Warthog LWIR transfer test**!).
     - **P1 Auxiliary Non-LWIR Field Datasets**: **`TartanDrive 2.0`** (NO LWIR -> high-speed Yamaha Viking ATV aggressive off-road dynamics) and **`GOOSE / GOOSE-Ex`** (NO LWIR -> RGB+NIR + LiDAR across Spot quadruped, wheeled platforms, and `24-ton` excavator).
     - **P2 Non-Blocking Datasets (`Hard Day-18 Cut-Off`)**: **`MS-DOTT`** and **`SC2I`** (automatically decoupled from the critical path if unavailable by Day 18).
     - **Strict Hardware Pinning for Tier 2 Isaac Sim 4.5.0**: Isaac Sim 4.5.0 RTX ray-traced rendering (`isaacsim.*` 4.5 APIs + `ThermalAOV`) **MUST run strictly on local `bld` single RTX 4090 (`max_gpus_per_job: 1`, `>= 4 GB` free VRAM, hardware RT Cores)** and **MUST NEVER be dispatched to RT-core-less Colab datacenter A100/H100 GPUs**.
   - **Branch C Fix (`node_026`–`node_029`)**: Real `M2P2` + `GO` LWIR cross-embodiment validation (`node_026`) + `TartanDrive 2.0` / `GOOSE-Ex` auxiliary validation (`node_027`) + local RTX 4090 Isaac Sim 4.5.0 `>= 2,000`-pair offline RTX RGB+`ThermalAOV` rendering (`node_028`) + 3-domain (`Blender 4.2 OPTIX` ↔ `Isaac Sim 4.5 RTX` ↔ `Real M2P2/GO/AGT-CV`) CKA & Shesha geometric transfer audit (`node_029`).

4. **Issue D — URH Gate 1 50/50 Pooling Attenuation Optics & Camera-Ready Synthesis (`node_002`, `AHA-012` / `AHA-017`)**:
   - In Stage 1 (`#185`), informative `uav_lwir` mid-layer probes cleared `+12.35..+20.53 pp` over shallow/random, yet unweighted 50/50 pooling with visually blind `ugv_rgb` ($\text{AUC} \approx 0.50$) attenuated pooled Gate 1 margins below `+10 pp`.
   - **Branch D Fix (`node_030`–`node_032`)**: Formalize and Monte-Carlo-verify the **URH Gate 1 50/50 Pooling Theorem (`AHA-017`)** (exact `1/2` accuracy halving & tie-aware ROC-AUC sandwich bounds: `1/4` excess-AUC floor on disjoint/shifted supports, `1/2` on matched marginals, `3/4` concave-ROC ceiling, and `1/4*Delta + 1/2*sqrt(Delta/2)` general FOSD ceiling matching 4-backbone empirical A100 logs within `< 1.5 pp`), refactor all paper tables into transparent 3-column URH reporting (`Sender ROC-AUC` | `Receiver Blind ROC-AUC ≈ 0.50` | `Cross-Umwelt Gate 3 Acc Gain Delta_causal`) alongside updated `< 1.7 MiB` 300-DPI figures (`node_031`), and execute the 5-seed full-pipeline regression lock + Astra `0 P0 / 0 P1` final sign-off + Google Drive release archive (`node_032`).

---

## 2. Parallel-Convergent DAG (`node_017`–`node_032` Anchored to Stage 1)

```mermaid
flowchart TD
    subgraph S1["Stage 1 Validated Anchors (node_000..016)"]
        N2["node_002: 4/4 A100 FFM+PQ-8"]
        N3["node_003: MuJoCo+Chrono+Blender 4.2"]
        N5["node_005: 3-Seed Closed-Loop (+95.6pp)"]
        N12["node_012: Real AGT-CV 8.2km Recal"]
        N15["node_015: Joint Proprio Trade-Off"]
    end

    subgraph BA["Branch A: Dimensionless & Decoupled Proprio OOD (A100-1)"]
        N17["node_017 [VALIDATED]: Buckingham-Pi Proprio"]
        N18["node_018 [TRADEOFF]: Decoupled Dual-Branch"]
        N19["node_019 [VALIDATED]: 2s EFRLS/RMA + 296B Write-Back"]
        N20["node_020 [TRADEOFF]: ACI Conformal + Flow Safety Filter"]
        N21["node_021 [TRADEOFF]: 5-Seed x 18-Ep (n=90) Power Audit"]
    end

    subgraph BB["Branch B: Strong Anti-Strawman Baselines & Full Loop (A100-2 / Dual)"]
        N22["node_022 [VALIDATED]: 5 Strong Baselines (33-50% SR, 3-Seed)"]
        N23["node_023 [VALIDATED]: End-to-End Vision+PQ+Policy Merge (22.3Hz)"]
        N24["node_024 [VALIDATED]: Gilbert-Elliott Burst + AoI Stress (5-Seed)"]
        N25["node_025 [VALIDATED]: 5-Seed Full-Pipeline 5-Arm Audit (0.0pp CI)"]
    end

    subgraph BC["Branch C: Real LWIR Field & Local RTX 4090 Isaac 4.5 (A100-2 + bld 4090)"]
        N26["node_026 [VALIDATED]: Real LWIR M2P2 (50kg) + GO (280kg)"]
        N27["node_027 [VALIDATED]: TartanDrive 2.0 + GOOSE-Ex (+ P2 Cut-Off)"]
        N28["node_028 [VALIDATED]: Local RTX 4090 Isaac Sim 4.5 (3k Pairs)"]
        N29["node_029 [VALIDATED]: 3-Domain CKA & Shesha Transfer Audit"]
    end

    subgraph BD["Branch D: URH Theorem, Paper Refactor & Final Lock (Local CPU/bld -> All)"]
        N30["node_030 [VALIDATED]: URH Gate 1 Pooling Theorem (0.00pp)"]
        N31["node_031 [VALIDATED]: Tables 1-6 & 13 Figures (<1.7MiB)"]
        N32["node_032 [VALIDATED]: 32/32 Lock, Global Astra PASS & NAS Release"]
    end

    N15 --> N17 --> N18 --> N19 --> N20 --> N21
    N5 --> N22 --> N23 --> N24 --> N25
    N20 -.-> N23
    N12 --> N26 --> N27
    N3 --> N28 --> N29
    N26 -.-> N29
    N2 --> N30 --> N31
    N21 -.-> N32
    N25 --> N32
    N27 -.-> N32
    N29 -.-> N32
    N31 -.-> N32
```

---

## 3. Compute Pool & Resource Routing ("尽可能并行")

| Compute Resource | Session / Guardrail | Assigned Stage-2 Nodes | Hard Constraints |
| :--- | :--- | :--- | :--- |
| **Colab A100 Branch 1 (`A100-1`)** | `u_physreuse_a100` (`--config /mnt/nas/zhiweiw/scratch/logs/colab_daemon/colab_sessions.json`, PID `3602343`, `A100-SXM4-40GB`) | `node_017` -> `node_018` -> `node_019` -> `node_020`, `node_029` (PASS), + Dual-A100 `node_021`, `node_023`, `node_025` | `>= A100 40GB` (`min_vram_mib: 38000`); NEVER run Isaac Sim RTX here. |
| **Colab A100 Branch 2 (`A100-2`)** | `u_physreuse_a100_b2` (`--config /mnt/nas/zhiweiw/scratch/logs/colab_daemon/pool/u_physreuse_a100_b2/colab_sessions.json`, PID `3602344`, `A100-SXM4-40GB`) | `node_022` (Qwen-VL PIVOT + RL/WVN baselines), `node_026` (`M2P2` + `GO` LWIR), `node_027` (PASS), `node_024`, + Dual-A100 `node_021`, `node_023`, `node_025` | `>= A100 40GB`; coordinate execution windows between `@neon-mem-pol` and `@neon-r2` so kernels do not collide. |
| **Local `bld` Single RTX 4090** | Shared 4× RTX 4090 (`max_gpus_per_job: 1`, `>= 4 GB` free VRAM, Docker `48g` RAM cap) | `node_028` (Tier 2 Isaac Sim 4.5.0 RTX + `ThermalAOV` offline rendering), lightweight local policy/baseline rollouts, `node_031` renders | **Hardware RT Cores required** for Isaac 4.5 RTX; zero writes to `/` (`/` free `>= 25 GB`, `/tmp/zhiweiw_ov_cache <= 8 GB`). |
| **Local `bld` EPYC CPU Pool** | `4–8` workers, `nice -n 10`, `OMP_NUM_THREADS=1`, Python `-B` | `node_030` (`200,000`-draw URH Monte Carlo), MuJoCo 3.3.2 + Chrono 10.0.0 SCM physics rollouts, `node_031` figure generation, `node_032` packaging | Strictly persist caches/datasets/outputs under `/mnt/nas/zhiweiw/...`. |

---

## 4. Canonical 16-Node Specification (`node_017`–`node_032`)

| Node ID | Branch | Status | Primary `parent_id` (`extra_parent_ids`) | Compute & Window | Title & Technical Scope | Quantitative Pass Gate | Kill / Fallback Plan |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| **`node_017`** | **A** | `validated` (`#349`) | `node_015` | `A100-1` + CPU · `2d` | **Buckingham-$\Pi$ Dimensionless Proprio Normalization** (**Astra PASS `#349` `0 P0 / 0 P1`, `passed: true`**): Dimensionless groups + `28-D` Helmert ILR tangent projection cut `280 kg` Warthog KL shift **`-63.25%` (`phi32`), `-66.71%` (`cond48`), `-91.87%` Full / `-64.26%` Diag (`cond44_ilr`)**, zero ID `ANYmal-D` regression. | Warthog zero-shot latent KL shift reduced `>= 60%` (`-63.25%..-91.87%` achieved) with **zero** ID accuracy regression (`66.67% == 66.67%`). | Single unified Buckingham-$\Pi$ normalization succeeded without family bucketing. |
| **`node_018`** | **A** | `partially_validated_tradeoff` (`#349`) | `node_017` | `A100-1` + CPU · `3d` | **Decoupled Dual-Branch Architecture** (**Astra PASS `#349` `0 P0 / 0 P1`**, `5` seeds `decoupled_ortho_seed0..4`): Frozen pre-`spectral_norm` orthogonal `SimNorm` Branch A cures `node_015` OOD drop (`61.11% == 61.11%`, WM `-9.4%`, B3 `gated 61.11% > 55.56%`); low-FPR pure-proprio calibration exposes terrain-vs-drift ambiguity (`b1_fp=25.9%`, `b2_post=11.1%`). | `survival_ge_baseline_met: true` (`22/36 == 22/36`); `drift_alarm_85pct_low_fpr_met: false` (motivates terrain-conditioned `node_019/020`). | **Kill/Fallback executed & validated**: reverted Branch A to strict orthogonal frozen projection while training Branch B only (`decoupled_ortho_seed0..4`). |
| **`node_019`** | **A** | `validated` (`#344/#368`) | `node_018` | CPU Pool · `3d` | **2 s EFRLS + RMA Online Identification & 296 B Online Memory Write-Back** (**Astra PASS `#344/#368` `0 P0 / 0 P1`**): `0.8743 ms < 1.0 ms`, `296 B`, strict `k0_used=0`, **`-51.85%` mean `k=0->3` `tick_peak_slip` MAE reduction** (`ANYmal-D -51.04%`, `Warthog -55.47%`, `B2 -49.04%`). | `< 1.0 ms` (`0.874 ms` PASS) & `k=3` slip MAE `-35%` (`-51.85%` PASS; honest Warthog `k=3` SR `75.0% < 85%` fallback boolean). | EMA damping (`alpha=0.45*c_t`) & coupled morphology+surface confidence gating verified. |
| **`node_020`** | **A** | `partially_validated_tradeoff` (`#344/#368`) | `node_019` | CPU Pool · `3d` | **Adaptive Conformal Inference (ACI) + Static Flow-Norm Safety Filter** (**Astra PASS `#344/#368` `0 P0 / 0 P1`**): `0.0000` `obs[5]` injection, `179/180 = 99.44%` Traps 1–3 OOD SR, `Warthog 67.78%` (`+50.00 pp, p=1.13e-11`); honest isolated single-lane Trap-4 drift ceiling (`8.89%`). | Traps 1–3 `99.44%` & Warthog `67.78%` (`k=3` `75.0%`); single-lane Trap-4 `80%/70%` unmet (`passed: false` honest tradeoff). | Adopted `k=0..3` local-contact self-calibration curve (`75.0%` Warthog, `85.0%` B2). |
| **`node_021`** | **A** | `partially_validated_tradeoff` (`#368`) | `node_020` | 5 Seeds (`1,095` Eps) · `2d` | **5-Seed × 18-Episode (`n=90/robot`, `n=270/family`) Statistical Power Audit** (**Astra PASS `#368` `0 P0 / 0 P1`**): Pooled OOD **`69.26%` `[63.5, 74.5]` (IQM `68.52%`)** vs Naive Joint `39.63%` (`p=6.09e-12`) & Frozen `47.41%` (`p=3.68e-07`). | Dual-branch+ACI vs Joint **`p = 6.09e-12 < 0.05` PASS** (all 3 robots `p < 0.05`); `ANYmal-D` all-trap CI low `56.4% <= 72%` (`98.33%` Traps 1–3). | Tight `68.52% [66.67, 73.46]` 5-seed IQM verified zero single-seed collapse. |
| **`node_022`** | **B** | `validated` (`#329`) | `node_005` | Local 4090 + CPU · `5d` | **5 Strong Anti-Strawman Baselines Refactor** (**Astra PASS `#329` `0 P0 / 0 P1`**, `144` eps): `jpeg_wvn_50kb_uav_lwir` (`50.00 ± 16.67%` @ `325.6 kbps`), `where2comm_404kbps` (`33.33%`), `where2comm_60kbps` (`33.33%`), scene-agnostic `Qwen3-VL-2B` (`0.00%`), `PME-PPO`+RMA, & `STEP-CVaR+WayFAST` + progressive metrics. | `>= 3` strong baselines achieve **`25%–65%` SR** (`3` achieved `33.33%–50.00%` vs `100.00%` matched `Arm 2` @ `40.0 kbps`). | Async Slow Brain / Fast Planner interface (`0.4 Hz` measured latency) verified cleanly. |
| **`node_023`** | **B** | `validated` (`R4`) | `node_022` (`node_020`) | Local CPU/GPU · `3d` | **Phase 3 End-to-End Full-Pipeline Merge** (**Astra PASS Round-4 `0 P0 / 0 P1`**, `180` eps): Live `CLIP-ViT-B/32` (`site_004` zero-shot) + `20 B/reg PQ-8` / `30 B/reg PQ-16` + A100 policy hits **`22.30 / 22.325 Hz` (`20.13 Hz` async)**, **`100.00%` Arm 2 SR**, **`+100.00 pp` `Delta_causal`**. | Full-loop rate `>= 20 Hz` (`22.30 / 22.325 / 20.13 Hz` PASS); `Arm 2` SR `>= 90%` (`100.0%` PASS), $\Delta_{\text{causal}} \ge +75\text{ pp}$ (`+100.0 pp` PASS). | Async `AsyncVisionPQWorker` (`20.13 Hz`) + uncontended execution verified cleanly. |
| **`node_024`** | **B** | `validated` (`R3`) | `node_023` | Local CPU/GPU · `2d` | **Gilbert-Elliott Correlated Burst Loss + AoI Stress** (**Astra PASS Round-3 `0 P0 / 0 P1`**, `360` eps, `AHA-023`): `400 ms` + `50%` loss (`60 kbps` MTU RF link): `L=3,5` `Arm 2` **`93.3%–100.0%` SR** (`p95 AoI 1.63–2.49 s`), **`+86.7..+93.3 pp`** over equal-MTU `50 KB` JPEG (`6.7%–13.3%`); `L=10` `86.7%`/`93.3%` vs `26.7%` (`73.3%` unthrottled). | `L=3,5`: `Arm 2` SR `>= 75%` (`93.3%–100%` PASS) & lead vs `50 KB` JPEG `>= +30 pp` (`+86.7..+93.3 pp` PASS). | Explicit AoI uncertainty-inflation fallback implemented & ablated alongside `No-AoI`. |
| **`node_025`** | **B** | `validated` (`R4`) | `node_024` | 5 Seeds (`684` Branch B Eps) · `2d` | **Phase 3 Full-Pipeline 5-Seed 5-Arm Causal Audit & Equal-Byte Pareto Lock** (**Astra PASS Round-4 `0 P0 / 0 P1`**): `5` seeds (`0..4`), `0.00 pp` 95% Bootstrap CI width across seed-level & episode-level `Delta_causal = +100.00 pp`, uniform 64-hex shard provenance verified across all `15` shards. | 95% Bootstrap CI width `< 10 pp` (`0.00 pp` PASS); `0 P0 / 0 P1` Astra PASS. | Fail-closed shard hash & episode uniqueness verification enforced in aggregator. |
| **`node_026`** | **C** | `validated` (`#311`) | `node_012` | `A100-1` + NAS · `4d` | **Real LWIR Cross-Embodiment Field Validation (`M2P2` Husky 50 kg + `GO: Great Outdoors` Warthog 280 kg)** (**Astra PASS `#311` `0 P0 / 0 P1` — Branch C `4/4` 100% PASS!**, `8.5 GB` NAS): Co-located (`99.55%`) `GO` LWIR Wet AUC `0.930–0.981` & `4/4` `LWIR<->RGB` `mid->final` dCKA drop; `M2P2` (`dt >= 2.10 s` bag-reset) `4/4` store MAE `-6.4%..-37.7%`; `3/4` `5.6×` LWIR MMD min at `mid`. | `GO` LWIR AUC `0.930–0.981` + `4/4` co-located dCKA mid peak + `4/4` M2P2 store MAE cut (honestly logging daylight `+2.41 pp`, synth low-light `+14.85 pp`, & zeroshot teleop slip `0.36–0.54`). | INS/RTK motion residuals + 23 real mud/water terrain classes used cleanly on `GO`. |
| **`node_027`** | **C** | `validated` (`#300`) | `node_026` | `A100-2` (`40GB`) · `4d` | **Auxiliary Real Dynamics (`TartanDrive 2.0` ATV, NO LWIR) + Cross-Platform RGB+NIR (`GOOSE-Ex` Spot/Excavator, NO LWIR) + Non-Blocking `MS-DOTT`/`SC2I` Track** (**Astra PASS `#300` `0 P0 / 0 P1`**: `4/4` block-bootstrap `k=5` shock/composite MAE cut `p <= 0.0035`; `4/4` bidirectional `RGB <-> NIR` `mid` peak + unpruned cross-platform PQ-16 mAP). | `TartanDrive 2.0` `k=5` contacts significantly cut cross-segment slip/shock MAE (`4/4` PASS); `GOOSE-Ex` confirms mid-layer retrieval gain (`4/4` `RGB <-> NIR` PASS, `4/4` `mid > shallow & random`). | **Hard Day-18 cut-off** for non-blocking `SC2I` & `MS-DOTT` — explicitly logged in `non_blocking_p2_deferred`. |
| **`node_028`** | **C** | `validated` (`#263`) | `node_003` | Local `bld` RTX 4090 · `3d` | **Tier 2 Isaac Sim 4.5.0 Hardware Verification & Offline RTX 4-Trap Rendering**: Hardware-RT-core PathTracing (`36 spp`, official `isaacsim.*` 4.5 APIs, **NEVER on A100/H100**) geometrically aligned to Blender 4.2 OPTIX (**Astra PASS `#263` `0 P0 / 0 P1`**: `3,000` leak-free pairs, `r = 0.9919` / `MAE = 0.294 °C` LWIR parity, previews `< 1.7 MB`). | `>= 2,000` geometrically aligned RTX RGB + `ThermalAOV` anchor view pairs (`3,000` achieved, `< 2 MB` preview PNGs). | Rent 24–48 h cloud RTX 4090/L40S **only** if local `bld` RTX 4090 Isaac container hits an unrecoverable driver block. |
| **`node_029`** | **C** | `validated` (`#277`) | `node_028` (`node_026`) | `A100-2` (`80GB`) · `2d` | **Three-Domain Visual Transfer Geometry Audit (`Blender OPTIX` ↔ `Isaac Sim 4.5 RTX` ↔ `Real M2P2/GO/AGT-CV`)**: `4/4`-backbone × 3-domain Debiased CKA, Shesha, & zero-shot `1.50 KB` `PQ-16` retrieval (**Astra PASS `#277` `0 P0 / 0 P1`**: `mid` `+13.25 pp` dCKA / `+8.34 pp` Shesha vs `final`; `4/4` Isaac->Real `>= 85%` PASS, `ConvNeXt-S 109.68%` full 3-domain PASS). | Mid-layer (`55%–75%`) cross-domain decay significantly smaller than shallow/final (`4/4` PASS); zero-shot Sim->Real transfer `>= 85%` (`88.48%–109.68%` across `4/4` backbones). | Lock main method to highest-Shesha-stability backbone (`CLIP` / `ConvNeXt-S`) if `DINOv2` shows lower Shesha under shift. |
| **`node_030`** | **D** | `validated` (`#253`) | `node_002` | Local CPU · `1d` | **Gate 1 50/50 Pooling Analytical Upper/Lower Bound Theorem (URH)**: Formal tie-aware proof + `6.4M`-sample (`32`-cell) Monte Carlo + empirical validation against 4-backbone A100 logs (`0.00 pp` max error, **Astra PASS `#253` `0 P0 / 0 P1`**, `AHA-017`). | Analytical non-parametric bounds match 4-backbone empirical pooled results within `max_err < 1.5 pp` (`0.00 pp` achieved). | Pure theory + log audit, zero failure risk. |
| **`node_031`** | **D** | `validated` (`Parts 1–4 PASS`) | `node_030` | Local `bld` · `3d` | **Paper Table & Camera-Ready Figure Refactor** (**Astra PASS `#310/#322/#371/Part4-R2` `0 P0 / 0 P1`**): Complete Tables 1–6 (Markdown + LaTeX `booktabs` + JSON) + `fig9` (`1.05 MiB`), `fig10` (`0.92 MiB`), `fig11` (`0.92 MiB`), `fig12` (`1.00 MiB`, 300 DPI), preserving Stage-1 `fig2`–`fig8` untouched (`13` total figs `< 1.7 MiB`). | Fully self-consistent figures/tables eliminating Gate 1 pooling ambiguity & all-zero baseline optics (PASS). | All 9 Stage-1 figures preserved byte-for-byte untouched. |
| **`node_032`** | **Conv.** | `validated` (`32/32 Closed`) | `node_025` (`node_021`, `node_027`, `node_029`, `node_031`) | All Nodes · `2d` | **Full-Pipeline Regression Lock, Global Astra `0 P0 / 0 P1` Final Sign-Off & Verified Release Archive**: `32/32` DAG nodes closed (`25 validated`, `4 partially_validated_tradeoff`, `3 falsified` legacy), `1,779` Stage-2 200 Hz episodes (5-seed `node_018..021`/`023..025`, 3-seed `node_022`), `94/94` catalog SHA-256s verified. | Core Stage-2 OOD power/E2E/burst locks verified at 5 seeds (3-seed `node_022` baselines documented), all 4 core issues closed, `0 P0 / 0 P1` global Astra PASS. | P2 `MS-DOTT`/`SC2I` cleanly deferred to rebuttal per Day-18 cut-off. |

---

## 5. Wave 1 Parallel Worker Ownership & Non-Overlap Boundaries

To maintain strict single-writer safety (`WORKFLOW_RULES.md §4`) while maximizing 6-way Wave 1 parallelism:

- **`@neon-p2-train` (`Branch A`: `node_017` + `node_018` on `A100-1`)**: Owns `u_physreuse/memory/proprio_dynamics.py`, `u_physreuse/policy/uc_wm_cfm.py`, `scripts/u_physreuse/train_phase2_ucwm_cfm.py`, `scripts/u_physreuse/eval_phase2_ood_embodiments.py`, and `scripts/u_physreuse/run_branch_a_dimless_dual_proprio.py`.
- **`@neon-mem-pol` (`Branch B`: `node_022` on `A100-2` + local CPU)**: Owns `u_physreuse/eval/baselines.py` and `scripts/u_physreuse/run_branch_b_strong_baselines.py` (does NOT edit `run_closed_loop_benchmark.py` until `node_023`).
- **`@neon-r2` (`Branch C1`: `node_026` on NAS + `A100-2`)**: Owns `/mnt/nas/zhiweiw/data/public/m2p2/`, `/mnt/nas/zhiweiw/data/public/great_outdoors/`, `u_physreuse/data/real_lwir_datasets.py`, and `scripts/u_physreuse/run_real_lwir_m2p2_go_eval.py`.
- **`@sol-scene-integ` (`Branch C2`: `node_028` on local `bld` single RTX 4090)**: Owns `u_physreuse/sim/isaac45_rtx_bridge.py`, `scripts/u_physreuse/render_isaac45_4traps.py`, and `/mnt/nas/zhiweiw/data/u_physreuse_isaac45_renders/`.
- **`@neon-align` (`Branch D`: `node_030` on local CPU)**: Owns `u_physreuse/eval/urh_pooling_theorem.py`, `scripts/u_physreuse/verify_urh_gate1_theorem.py`, and `assets/u_physreuse/reports/urh_gate1_theorem_verification.{json,md}`.
- **`@handoff-ops` (Control Plane & Tree Governance)**: Owns `docs/u_physreuse/03_next_stage_plan_node017_032.md`, `docs/u_physreuse/02_execution_plan.md`, `docs/u_physreuse/handoff/*`, `u_physreuse/ops/watchdog_cron.py`, and `u_physreuse/colab/colab_a100_daemon.py`.
- **`@astra-review` / `@astra-review-2` (Read-Only P0/P1 & Final Auditors)**: Strictly read-only adversarial audits on every Wave 1–3 deliverable prior to node graduation.
