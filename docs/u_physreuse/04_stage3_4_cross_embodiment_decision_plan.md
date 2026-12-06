# U-PhysReuse Stage 3–4 Persisted Plan: Cross-Embodiment, Cross-Modal Decision Complementarity (`node_040`–`node_043`)

> **Plan Lineage & User Intent Lock (`2026-12-06`)**:
> Synthesizes all core user directives across the project into an executable, resource-grounded roadmap anchored to verified Stage 1–3 evidence (`node_000`–`node_039`, `AHA-001`–`AHA-027`).
>
> **Core User Directives Preserved**:
> 1. **True Research North Star**: Build genuine **cross-embodiment, cross-modal decision complementarity ("跨本体模态决策互补")** and **zero/few-shot rapid adaptation ("无训练或少训练快速场景/体态适应")** — do NOT over-index on communication cost as the sole narrative when 1-MTU WebP / 32 B scalar risk already ties on 2-lane completion.
> 2. **Strict Evidence Integrity & Plain Language**: Separate simulation representation/comm, simulation closed-loop control, and real-world offline prediction; put negative results first; avoid opaque jargon; verify every visual/robotic claim on real 3D engines (quadrupeds, humanoids, heavy wheeled platforms) with browser-viewable GIFs.
> 3. **Disciplined Engineering Workflow**: Minimal-change routing (`hydrogen` R1 -> `astra` fast read-only P0/P1 -> strict-prompt `sol` surgical edit + AST signature check -> `astra` PASS); mandatory anti-silent-death `schedule` timers (quota-friendly intervals); strict `bld` guardrails (`/` >= 25 GB free, `nice -n 10`, `OMP_NUM_THREADS=1`, single-GPU cap, Colab closed unless explicitly needed for multi-backbone A100 training).

---

## 1. Where We Honestly Stand After Stage 3 (`node_034`–`node_039`)

| Scientific Question | Current Verified Evidence | Honest Gap / Open Failure Mode |
| :--- | :--- | :--- |
| **1. Does cross-embodiment memory retrieval drive closed-loop gains?** | **YES (`node_039`, `420` eps)**: `+70.84 pp` main effect; permuting stored outcomes (`Shuffled-Exp`) collapses completion **`-75.0 pp` (`91.7% -> 16.7%`)**. | On the MuJoCo 4-trap corridor, permuting ONLY `mu` (`Shuffled-Morph`) still gets **`12/12 (100%)`** because all 4 traps are universal hazards for every robot. |
| **2. Does `CFM+UCWM` beat a matched-input simple planner?** | **RETRACTED / UNPROVEN (`node_039` audit)**: Raw numbers showed `Warthog 11/12` vs `0/12` (`ANYmal-D` tied `12/12`), **but per-episode audit (`baselines.py:1662-1683`) proved `MatchedInputRiskMPCPlanner` hit `x=9.00 m` (`safeV=True, natF=False`) `6/6` times due to an unmatched high-speed (`2.2 m/s`) lane-change yaw suppression bias**, while `CFM` demos included lane-change deceleration. | Controller advantage is **NOT** established; requires dynamics-matched MPC on morphology-divergent real physics (`node_041`) + a genuine learned `Plain-BC` comparator. |
| **3. Does cross-embodiment prior save target-robot self-interactions?** | **PARTIALLY (`node_039`)**: Pure prior (`N_self=0`) gets **`6/6 (100%)`** while `Scratch` stays **`0/6 (0%)`** through `N_self=16`. | **Two live bugs exposed**: (a) hardcoded episodic blending (`0.35 / 0.72 / 0.75` magic constants across `experience_retriever.py`, `run_chrono_real_physics_experiment.py`, and `isaac_hetero_nav.py`) causes safe-lane episodic flooding (`100% -> 0%` in MuJoCo; `k3 < k0` dip in Chrono `87.5% -> 66.7%` and Isaac `72.2% -> 69.4%`); (b) `run_branch_b_e2e_and_burst_eval.py` labeled `step_cat` crashes as `0.0` (safe). **External Audit Red Card**: `node_040`'s ad-hoc ramp/`0.02` patch is retired as diagnostic-only and replaced by our **zero-magic-number Unified ARD Product-Kernel Student-$t$ GP (`student_t_ard_gp.py`)** in `node_041`! |
| **4. What is the honest role of `PQ-8` vs `1-MTU WebP` vs `32 B` scalar wire?** | **Bandwidth/Rx-compute & multi-embodiment re-evaluation (`node_033`, `node_039`)**: `PQ-8 (11/12)`, `1-MTU WebP (12/12)`, and `32 B` scalar (`11/12`) tie on 2-lane completion, while `PQ-8` cuts episode wire bytes **`21.9×` (`27.4 KB` vs `600.9 KB`)** and Rx CPU compute **`6,692×`**. | Must be framed honestly as a multi-region scaling & heterogeneous receiver-conditioning advantage, never as a 2-lane accuracy monopoly. |
| **5. Does real-world LWIR predict continuous physical slip zero-shot?** | **NO (`node_034`, `node_038`)**: Even after strictly past-only RGB (`<= lt`), action-aligned lookahead crops, `cmd_vel` action summaries, bag-grouped CV, OOF Platt ECE, and fold-recomputed LOSO (`n=209`), continuous $R^2$ stays negative (`-0.965` to `-1.903`) across 2 training sites (`n=118`), though tri-modal fusion minimizes calibration error (`ECE 0.0577`) and `GO` LWIR wet/dry AUC is `0.9811`. | Raw absolute slip regression suffers severe cross-site baseline shift; real-world decision-making needs **within-site relative terrain ranking (Patch A vs Patch B)** + `RGB mid + LWIR` fusion + few-shot site-offset-invariant adaptation. |
| **6. Do morphology-divergent real physics validate cross-embodiment reuse without hand-coded rules?** | **YES (`node_035`–`node_037`, `504` real-physics eps)**: Isaac Lab 2.1.0 PhysX 5 (`Go2`/`G1`/`ANYmal-D`) + Chrono 10.0.0 `SCMTerrain` (`22/55/95/260 kg`) falsify uniform conservative braking (`0%` Chrono / `13.9%` Isaac) and show `Ours_k0` (`72.2%` Isaac / `87.5%` Chrono) beating 1-MTU WebP (`47.2%` / `70.8%`) and blind/permuted baselines. | `Ours_k3` (`69.4%` Isaac / `66.7%` Chrono) still dips slightly below `Ours_k0` — likely the **exact same episodic-flooding mechanism** we just caught in `node_039`! |

---

## 2. Expanded Stage 3–4 Execution Roadmap (`node_040`–`node_043`)

```mermaid
flowchart TD
    N39["node_039: 2x2x2 Factorial + Episodic Flooding Catch"] --> N40["node_040 [IMMEDIATE]: Similarity-Gated Episodic Memory + Honest Crash Labeling"]
    N36["node_036/037: Isaac PhysX 5 & Chrono 10 Real-Physics Reuse"] --> N41["node_041 [NEXT]: Morphology-Divergent Factorial (Shuffled-Morph Collapse + 304-B Action Memory)"]
    N40 --> N41
    N38["node_038: Real M2P2 Causal Action Negative R^2"] --> N42["node_042 [REAL PIVOT]: Within-Site Relative Terrain Ranking (Pairwise A vs B) + RGB+LWIR Fusion"]
    N41 --> N43["node_043 [GATED]: Clean Policy Contrast (Plain-BC vs RW-CFM vs IQL) + Multi-Layout 3D Visual Proof"]
```

### Axis 1 — `node_040` (DIAGNOSTIC CLOSURE ONLY -> LEGACY CORRIDOR PERMANENTLY RETIRED)
- In-flight 6-worker `node_040` run on the legacy 4-trap MuJoCo corridor serves strictly as a diagnostic archive. Per external audit red card, its ad-hoc similarity ramp / `0.02` margin / `2.5 m` throttle is **immediately superseded** and **banned from `node_041`**, and the legacy universal-hazard MuJoCo corridor (`Shuffled-Morph = 100%`) is **permanently retired** upon completion.

### Axis 2 — `node_041` (IMMEDIATE PRIMARY MILESTONE — ZERO-MAGIC-NUMBER UNIFIED ARD PRODUCT-KERNEL STUDENT-$t$ GP ON MORPHOLOGY-DIVERGENT REAL PHYSICS: CHRONO 10 SCM + ISAAC LAB PHYSX 5)
- **Zero-Magic-Number First-Principles Replacement (`u_physreuse/memory/student_t_ard_gp.py`)**:
  - Single unified **ARD Product-Kernel Student-$t$ Gaussian Process** (`Rasmussen & Williams 2006`; `Vanhatalo et al. NeurIPS 2009`; `Jylanki et al. JMLR 2011`; `Csato & Opper 2002`; `Juarez & Steel 2010` Gamma(2, 0.1) prior on $\nu$):
    $$k(\mathbf{x}_i, \mathbf{x}_j) = \sigma_f^2 \exp\!\Big(-\frac{\|\tilde{\mathbf{z}}_i - \tilde{\mathbf{z}}_j\|^2}{2\ell_z^2} - \frac{\|\tilde{\boldsymbol{\mu}}_i - \tilde{\boldsymbol{\mu}}_j\|^2}{2\ell_\mu^2} - \frac{\|\tilde{\mathbf{a}}_i - \tilde{\mathbf{a}}_j\|^2}{2\ell_a^2}\Big)$$
  - All 6 hyperparameters $(\sigma_f, \ell_z, \ell_\mu, \ell_a, \sigma_n, \nu)$ are learned strictly by **Type-II Laplace Marginal Likelihood** (zero hand-picked thresholds `0.72/0.75/0.80/0.02`, zero hand-picked exponents `0.85/0.70`, zero hand-picked blending weights).
  - Online `k=3` target observations append directly to the **exact same GP posterior** with Csato-Opper kernel projection novelty & pruning, and exact Laplace Student-$t$ likelihood naturally resists up to `40%` adversarial/outlier memory poisoning.
- **Execution on Morphology-Divergent Real Physics (5-Dimension Gap Closure + Official SOTA)**:
  1. **Chrono 10.0.0 `SCMTerrain` (`node_041a`, pure CPU)**: Model dimensionless SI log soil compliance $y = \log((z_{\text{sink}} + 10^{-3}) / p_{\text{ground}})$ with exact `y_crit = log((clr + 1e-3) / p_ground)` over identical 4-wheel footprints `(±L/2, ±W/2)` across all 6 comparable arms; evaluate all 8 arms including `B4_Shuffled_Morphology` (pure `MU` perm), `B5_Source_Evaluated_32B_Scalar` (bit-exact 24 B float16 wire), `0%–40%` nested random corruption curve, and matched full-tick receiver latency.
  2. **Isaac Lab 2.1.0 PhysX 5 (`node_041b`, single local RTX 4090)**: Train on **`>= 2` morphologically distinct source embodiments** (e.g., `Unitree A1` / `Go2` + `ANYmal-C`) so $\ell_\mu$ is strictly identifiable ($\partial \log p / \partial \ell_\mu \ne 0$); model stance-foot slip velocity with exact Hof et al. (2005, *J. Biomechanics*) XCoM tipping speed $v_{\text{crit}} = \frac{w_{\text{sup}}}{2}\sqrt{g/h_{\text{com}}}$ (`m/s`, zero magic constants, strictly dimensionally matched) over exact robot footprints (curing `ANYmal-D` corner clipping); integrate unmodified official **ETH Zurich RSL `wild_visual_navigation` (`3d6d9d95`)** PyTorch modules (`SimpleMLP`, `TraversabilityLoss`, `ConfidenceGenerator`) trained fairly on the identical feature stream as a true official SOTA comparator.
- **Hard Pass Gate**: Zero naked magic numbers (`astra` PASS `0 P0 / 0 P1`); `Ours_k3 >= Ours_k0` on BOTH Chrono & Isaac; `Shuffled-Morph` collapses sharply; poisoning robustness retains performance under `20%–40%` label corruption; honest 5-dimension scorecard vs unmodified official `wild_visual_navigation` SOTA.

### Axis 3 — `node_042` (REAL-WORLD DECISION PIVOT, Local `bld` CPU): Within-Site Relative Terrain Ranking (`M2P2 + GO + AGT-CV + TartanDrive 2.0`)
- **Expanded Thinking**: A real robot choosing between Left Lane vs Right Lane (or Fast vs Slow) does **not** need exact absolute cross-site slip regression (`R^2`, which `node_038` proved fails under site-level baseline shift on 2-site night M2P2). It needs **within-site pairwise relative risk ordering**: *"given two lookahead patches in the same environment, which patch is riskier for my commanded action?"*
- **Execution**:
  1. Evaluate **strictly causal within-site pairwise ranking AUC / Concordance Index** + **multi-modal `RGB mid + LWIR` fusion** + **site-offset-invariant residual calibration (`k=3..5`)** across `M2P2`, `GO`, `AGT-CV`, and `TartanDrive 2.0` (all already cached on NAS!).
  2. Compare `Vision-Only`, `Proprio+Action-Only`, `RGB+LWIR`, and `Tri-Modal` with mandatory `time_only` and `within_bag_perm` anti-Simpson controls (`AHA-025`).
- **Hard Pass Gate**: `RGB+LWIR+Action` beats `time_only` and `within_bag_perm` on strictly causal within-site pairwise ranking across `>= 3/4` real outdoor datasets; honest negative reporting if night M2P2 LWIR still lags `RGB mid`.

### Axis 4 — `node_043` (GATED — ONLY AFTER `node_040`–`node_042` PASS): Clean Policy Algorithm Contrast & Multi-Layout Generalization
- **Strict Scope Discipline**: Do **not** sprawl across multiple offline RL libraries. Collect fresh **304-B pre-action `phi_hat` + `action_summary`** rollouts across **new unseen corridor layouts & unseen material parameter combinations**, and run ONE clean 3-way policy comparison under identical 304-B cross-embodiment memory:
  1. `Plain-BC` (genuine learned behavior cloning MLP on identical rollouts),
  2. `Reward-Weighted CFM` (current U-PhysReuse policy),
  3. `IQL` (clean official Implicit Q-Learning reference).
- Render new browser-playable 3D comparison GIFs covering **humanoid (`Unitree G1`) + quadruped (`Go2`/`B2`) + heavy UGV (`Warthog`)** on morphology-divergent courses.

---

## 3. Resource & Operational Guardrails (Zero Colab Needed for `node_040`–`node_042`)

| Node | Primary Compute | Disk / Cache | Guardrail Compliance |
| :--- | :--- | :--- | :--- |
| `node_040` | Local `bld` CPU (`3` workers × `OMP_NUM_THREADS=1`, `nice -n 10`) | `/mnt/nas/zhiweiw/scratch/u_physreuse_tmp/` | Zero `/` writes; mandatory `schedule` anti-silent-death timer; `astra` fast `0 P0 / 0 P1` |
| `node_041` | Local `bld` single RTX 4090 (Isaac Lab PhysX 5) + CPU (Chrono 10 SCM) | `/mnt/nas/zhiweiw/` | `max_gpus_per_job: 1`, `>= 4 GB` free VRAM, `nice -n 10`, `OMP_NUM_THREADS=1` |
| `node_042` | Local `bld` CPU (`clip_vit_b32` + cached real bundles) | `/mnt/nas/zhiweiw/data/u_physreuse_caches/` | Zero downloads to `/`; optional Colab A100 ONLY if 4-backbone sweep is explicitly requested |
| `node_043` | Gated on `node_040`–`node_042` PASS | `/mnt/nas/zhiweiw/` | Single-algorithm IQL vs Plain-BC vs RW-CFM; no sprawling multi-RL sweeps |
