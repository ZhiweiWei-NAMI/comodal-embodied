# U-PhysReuse Workflow Constitution & Guardrails (`WORKFLOW_RULES.md`)

> **Binding Operational Rules** for all coordinators, research workers, coding agents, and read-only auditors operating in `/home/zhiweiw/nas/projects/embodied_sim`.

---

## 1. Mandatory Post-`/compact` & Session-Start Re-Read Protocol

Context compaction (`/compact`), session restarts, and newly spawned swarm workers lose nuanced historical negative results and resource constraints. Therefore:

1. **Before taking ANY action after `/compact`** (before writing code, editing docs, running sims, or proposing hypotheses), the agent **MUST** read in full:
   - [HANDOFF.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/HANDOFF.md)
   - [WORKFLOW_RULES.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/WORKFLOW_RULES.md)
   - [exploration_tree.json](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/exploration_tree.json)
2. If working on representation alignment, codecs, or layer selection, the agent **MUST** also read [SHALLOW_LEGACY_ASSETS.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/SHALLOW_LEGACY_ASSETS.md) to avoid repeating falsified shallow-layer routes.
3. Every milestone completion, falsified hypothesis, or newly spawned experiment branch **MUST** update `HANDOFF.md`, `exploration_tree.json`, `exploration_tree.md`, and (when an insight emerges) `aha_moments.md` before finishing the turn.

---

## 2. Core Parallelism Philosophy ("尽可能并行")

**Maximize parallelism across ALL separable tasks AND training, ablation, multi-model, and multi-data branches**:
1. **Task & Engineering Parallelism**: Never serialize independent modules, asset downloads, dataset preprocessing, simulation building, or single-file audits. Pipeline `author File A -> immediate sol/astra audit` while continuing File B in parallel (strictly one writer per file).
2. **Experiment & Training Branch Parallelism (Colab A100+ Multi-Session Pool)**: Whenever training runs, multi-seed ablations, backbone sweeps, or multi-dataset pipelines are separable, **concurrently provision multiple independent Colab `>= A100 40GB` sessions** (e.g., `u_physreuse_a100_b1`, `u_physreuse_a100_b2`) using isolated `--config <session_json>` state files per branch via `u_physreuse/colab/colab_a100_daemon.py`.
3. **Local `bld` Single-GPU Boundary**: Parallelism on `bld` applies to CPU workers (`4–8` workers, `nice -n 10`, `OMP_NUM_THREADS=1`), I/O, and independent lightweight tasks, while **strictly preserving `max_gpus_per_job: 1` and `>= 4 GB` free VRAM** on shared RTX 4090 GPUs.

---

## 3. Accelerated 3-Week Execution Timeline & Hard Gates

We operate on a compressed **3-week sprint cadence** with strict quantitative go/no-go gates so dead ends are falsified in days rather than months:

| Stage | Target Window | Scope | Exit Gate / Required Evidence |
| :--- | :--- | :--- | :--- |
| **Phase 1 — Prelim** | **Days 1–3** | Legacy shallow asset ingestion & taste lock; real dataset slices (AGT-CV/GA3T, Fortin); MuJoCo 3.3.2 + Chrono 10.0.0 SCM + Blender universal scene contract; **Go/No-Go Gates 1 & 2**. | Gate 1: Mid-layer (`55%–75%`) FFM beats shallow (`0%–25%`) LFM & random encoder by `>= +10 pp` AUC on same-semantic/opposite-physics terrain. Gate 2: 3D-anchor mid-layer cross-view (`90°–120°`) Recall@5 `>= 2×` 2D shallow projection. |
| **Phase 1 — Complete** | **Week 1 (Days 4–7)** | Physics-Anchored FFM + PQ-8/FCF + Rectified Flow cross-umwelt codec (`1.00–6.88 KB/frame`); **Go/No-Go Gate 3** single-corridor closed loop; `astra` fast P0/P1 audit. | Gate 3: `<= 10 KB` corridor SR significantly beats Oracle geometry & equal-byte JPEG; 5-Arm causal net gain $\Delta_{\text{causal}} \ge +20\text{ pp}$; zero open P0/P1 audit blockers. |
| **Phase 2 — Sim & Policy Reuse** | **Week 2 (Days 8–14)** | All 4 physical-isomorphism traps + 8-embodiment fleet (SC2I + parametric OOD Warthog/B2); Tier 2 Isaac Sim 4.5.0 / Blender photoreal+LWIR bridge; Colab A100+ training of **UC-WM (ARN)** + **DiT $\pi_{\text{CFM}}$**; `296 B` $\mathcal{M}_{\text{phys}}$ + `2 s` online $\hat{\phi}_t$ + confidence-gated flow steering. | Closed-loop control `>= 15 Hz`; in-domain unseen embodiment (ANYmal-D class) zero-shot return recovery `>= 80%`; compositional OOD (Warthog/B2) stable survival under runtime payload/mud drift. |
| **Phase 3 — Baselines, Audit & Closure** | **Week 3 (Days 15–21)** | Full 5-family strong baseline matrix (Oracle geom, JPEG+WVN/FLINT, Splatblox, STAMP/CodeAlign, PIVOT/PME-PPO); full **5-Arm Causal Audit** + Self-Stitch & component ablations; Griffin altitude/delay/loss stress tests; `astra` fast final global review; paper-ready tables/figures. | Statistically significant multi-seed (`>= 3–5` seeds) wins on SR, MDBI, catastrophic failure rate, and bandwidth Pareto frontier; zero leakage; `astra` final review sign-off. |

---

## 4. Multi-Model Routing Policy (Updated `2026-12-04` Minimal Change — Session `14247b2d-e2f6-4caf-b587-e8e161b7ca6e`)

Strict separation of **Round-1 authoring**, **read-only adversarial auditing**, and **strictly constrained post-review surgical editing**:

| Workflow Track / Stage | Designated Model / Role | Execution Mode & Permissions | When to Use |
| :--- | :--- | :--- | :--- |
| **Round-1 Authoring (First Draft / Open Research & New Code)** | **`hydrogen` (`gemini-4-hydrogen-high`)** | Writable (first-draft code implementation, hypothesis framing, experimental scripts) | All new open-research / pipeline code writes its **first version (R1)** with `hydrogen` |
| **Clear-Target Modeling / 3D Assets** | **`sol` (`gpt-6.2-sol`) fast** | Writable with visual verification loop | Explicit-target 3D modeling / simulation asset scripts (iterated via visual inspection) |
| **Code & Architecture Audit (P0/P1 Only)** | **`astra` (`gpt-6.2-astra`) fast** | Strictly **read-only** via `codex exec -m gpt-6.2-astra -c 'model_reasoning_effort="low"' -c 'service_tier="fast"' --skip-git-repo-check --sandbox read-only` | Every code/experiment deliverable right after R1 and before final release; **ONLY fix clear P0/P1** (ignore speculative/over-defensive attacks & P2/P3 nitpicks) |
| **All Post-Review Modifications (Minimal Change Rule)** | **`sol` (`gpt-6.2-sol`) under strict prompt constraints** | Writable **ONLY** within an explicitly whitelisted target code file list | **ALL post-review edits & P0/P1 fixes** are performed by `sol` under strict prompt constraints: **(1) strictly restricted to the designated code file(s) only**; **(2) strictly FORBIDDEN from adding any new feature functions or extraneous code** (minimal targeted P0/P1 edits only; verify via before/after diff & AST function-list check) |

**Concurrency, Scope & Ownership Rules**:
- Never have two writable agents edit the same file simultaneously; hand off file ownership explicitly.
- **Strict Post-Review `sol` Guardrail**: Every post-review `sol` invocation MUST (a) list the exact allowed file path(s), (b) explicitly forbid modifying any other file, and (c) explicitly forbid adding new feature functions, classes, or unrequested code. Because the workspace is not a git repo, take a before/after snapshot and verify via `diff -u` + AST function-signature audit that zero unauthorized files or new feature functions were added.
- Pipeline `hydrogen R1 -> immediate astra fast P0/P1 audit -> strict-prompt sol targeted fix -> astra fast verification`, then run a single `astra` fast final global review at closure.

---

## 5. Tree-Structured Exploration Rules

All research exploration is tracked as a **directed tree** in [exploration_tree.json](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/exploration_tree.json) and rendered in [exploration_tree.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/exploration_tree.md):

1. **Immutable Root**: `node_000_shallow_linear_illusion` anchors the historical shallow-layer exploration (`AeroRescue-mrg`, 518 turns) and its three `2026-12-03` scientific falsifications.
2. **Explicit Parentage**: Every new idea, probe, or architecture variant MUST declare `parent_id`, `hypothesis`, `falsification_criterion`, `model_route` (e.g., `hydrogen R1 -> astra P0/P1 -> neon R2+`), and `phase`.
3. **Node Lifecycle States**:
   - `planned` -> `active` -> `validated` | `partially_validated_tradeoff` | `falsified` | `pruned` | `superseded`
4. **Negative-Results-First Rule**: Falsified and pruned branches are **NEVER deleted** from `exploration_tree.json`. They remain permanently recorded with exact failure metrics so no future agent repeats them.
5. **Aha-Moment Full-Tree Review Rule ("每次出现都回顾这个树状探索")**: Whenever a node produces a scientific *Aha Moment*, unexpected negative result, or algorithmic pivot, you **MUST FIRST review the entire `exploration_tree.json` from `node_000_shallow_linear_illusion` downward** to check consistency/divergence with prior branches, then append the structured branch node(s) into `exploration_tree.json` + `exploration_tree.md` and record exact metrics in [aha_moments.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/aha_moments.md) and [HANDOFF.md](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/HANDOFF.md).

---

## 6. Strict `bld` Resource Safety Guardrails

`bld` is a **shared multi-user host** (Ubuntu 20.04 / Linux 5.4 / EPYC 7763 128T / 251 GB RAM / 4× RTX 4090 24 GB / `/` 99% full with ~46 GB free / `/mnt/nas` 1.57 TB free). Violating these guardrails risks crashing other users' workloads or filling `/`:

1. **NEVER Write to `/`**:
   - Hard floor: `/` free space **>= 25 GB** (`configs/budgets.yaml`: `min_root_free_gb: 25`).
   - All datasets, caches, HuggingFace/PyTorch downloads, logs, scratch files, and extracted tarballs MUST go under `/mnt/nas/zhiweiw/...`.
   - Always check `TMPDIR`, `HF_HOME`, `TORCH_HOME`, and Docker volume mounts so nothing spills onto `/`.
2. **Hot Cache Cap**:
   - `/tmp/zhiweiw_ov_cache` MUST remain **<= 8 GB** (`max_hot_cache_gb: 8`). Prune immediately if watchdog warns (`> 6.8 GB`).
3. **GPU Fair-Share & VRAM Floor**:
   - `max_gpus_per_job: 1` — NEVER grab multiple GPUs on `bld`.
   - Require **>= 4 GB (`4096 MiB`) free VRAM** before launch and preserve `>= 1024 MiB` runtime reserve.
   - Run VLM baselines (e.g., PIVOT / Qwen-VL) in separate isolated processes (`separate_vlm_process: true`).
4. **RAM, Docker & CPU Caps**:
   - Docker containers MUST set `--memory=48g --memory-swap=48g --shm-size=4g` and log rotation (`max-size=20m`, `max-file=3`).
   - MuJoCo / Chrono CPU worker pools: start at `4` workers, max `8` workers, with `nice -n 10` and `OMP_NUM_THREADS=1`.
5. **Colab Offload Discipline**:
   - Heavy training (> 24 GB VRAM or multi-embodiment UC-WM/$\pi_{\text{CFM}}$ runs) MUST be offloaded to Google Colab with **strict GPU floor >= A100 40 GB** (`min_vram_mib: 38000`) + Google Drive persistence. NEVER downgrade to T4/L4/V100.
   - Use `u_physreuse/colab/colab_a100_daemon.py` (tries plain `--gpu A100` first with `240s` timeout + `--high-mem` fallback, post-timeout `colab sessions` orphan check, `30 min` cooldown on HTTP 403-rejected tiers, and isolated `--config` multi-session parallel A100+ pools for separable training branches).
6. **Automated Watchdog**:
   - Run `python u_physreuse/ops/watchdog_cron.py` via cron or before heavy launches. Any `CRITICAL` status (exit code `2`) is an automatic stop-work signal until resolved.

---

## 7. Scientific Integrity & Anti-Cheating Invariants

1. **Zero Data Leakage**: Split strictly by **(Run, Physical Site, Robot Embodiment)** — never random frame splits within a trajectory.
2. **Mandatory Controls on Every Alignment/Closed-Loop Claim**:
   - **Untrained Random Encoder Control** (catches shallow retinal linear illusions — H1 rule).
   - **Equal-Byte Compressed Image Baseline** (JPEG / AVIF at identical `1–10 KB/frame` budget).
   - **5-Arm Causal Intervention Audit** (`Arm 1` Oracle modality, `Arm 2` True aligned, `Arm 3` Same-semantic/opposite-physics mismatched, `Arm 4` Scene mean control, `Arm 5` Zeroed). Report $\Delta_{\text{causal}} = \text{Score}(\text{Arm 2}) - \text{Score}(\text{Arm 3})$.
3. **No Synthetic Shortcuts**: Never mock physics, hardcode trap labels into controllers, backpropagate through frozen VLM ViT suffixes, or cherry-pick single seeds (require `>= 3–5` seeds with mean ± std).
4. **Honest Reporting**: Always report negative results and failure modes alongside wins. Never hide rate non-monotonicity or OOD collapse behind macro averages.
