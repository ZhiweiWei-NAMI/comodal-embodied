# Shallow-Layer Legacy Exploration Assets & Scientific Taste Distillation (`SHALLOW_LEGACY_ASSETS.md`)

> **Purpose**: Persist all 5 public Google Drive links from the prior shallow-layer exploration (`AeroRescue-mrg`, `2026-11-21 ~ 2026-12-03`, 7 sessions / 518 user turns), document their verified local NAS mirror under `/mnt/nas/zhiweiw/data/legacy_shallow_assets/`, and distill **what mathematical tools to reuse** vs. **what shallow linear illusions & dead ends to NEVER repeat** in U-PhysReuse.
>
> **Machine-Readable Catalog**: [assets_catalog.json](file:///home/zhiweiw/nas/projects/embodied_sim/docs/u_physreuse/handoff/assets_catalog.json)

---

## 1. Persisted Google Drive Assets & Verified Local NAS Mirror

All 5 links were fetched via `~/.config/proxy/env.sh` + `proxy_on` and stored strictly on NAS (**0 bytes written to `/`**). Folder `1MOiHV71hC3nDjsLHhL2Ba29HuMvyyddF` was verified to contain exactly the 4 files below; the full archive extracted cleanly into 58 files.

| Asset | Google Drive Link | File ID | Size (Bytes) | Local NAS Path | SHA-256 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Root Public Folder** | https://drive.google.com/open?id=1MOiHV71hC3nDjsLHhL2Ba29HuMvyyddF | `1MOiHV71hC3nDjsLHhL2Ba29HuMvyyddF` | 4 items | `/mnt/nas/zhiweiw/data/legacy_shallow_assets/folder_listing/folder_page.html` | *(folder HTML snapshot)* |
| **Full Archive Tarball** | https://drive.google.com/open?id=14ZrRjNLMrdfsdmT2rg0HOjSQvndz4r1i | `14ZrRjNLMrdfsdmT2rg0HOjSQvndz4r1i` | `2,534,549` | `/mnt/nas/zhiweiw/data/legacy_shallow_assets/raw/AeroRescue_Theory_Assets_20261203.tar.gz` (extracted to `extracted/AeroRescue_Theory_Assets_20261203/`) | `06adc663d5e0a2676bb64d1c88e6958db1e0e6e04375253ac09e012597e04277` |
| **Master Trajectory Summary** | https://drive.google.com/open?id=1TlejuTiGsp7LU9qtF-M8bL4EnRrW_Ygu | `1TlejuTiGsp7LU9qtF-M8bL4EnRrW_Ygu` | `9,509` | `/mnt/nas/zhiweiw/data/legacy_shallow_assets/raw/05_EXPERIMENT_TRAJECTORY_MASTER_SUMMARY.md` | `9f89ee7560dd17871dd2a25f9d6e3e79c67973f90a64affe79ad79d7ec7667a3` |
| **Math Theory & Coupled Codec** | https://drive.google.com/open?id=1G6Gls4tNPyE0aBxUGUgBDfg0cOlfCi1y | `1G6Gls4tNPyE0aBxUGUgBDfg0cOlfCi1y` | `39,913` | `/mnt/nas/zhiweiw/data/legacy_shallow_assets/raw/MATHEMATICAL_THEORY_AND_COUPLED_CODEC.md` | `56c80ffcd2766e4f1e558b38e7ade282d50c93cdad69dd0aff5d80deb7d68022` |
| **Archive Index** | https://drive.google.com/open?id=1p_hN8q5k69O74EqDcGklQpMWqfKGzoMx | `1p_hN8q5k69O74EqDcGklQpMWqfKGzoMx` | `2,147` | `/mnt/nas/zhiweiw/data/legacy_shallow_assets/raw/00_INDEX_AND_THEORY_SUMMARY.md` | `d2bf39ece485cc3dc76c78f47a0b5f17dfa3a4a9d77cd65e080e2a965e341320` |

### Extracted Archive Directory Taxonomy (`58` Files)
- `root` (2 files): `00_INDEX_AND_THEORY_SUMMARY.md`, `05_EXPERIMENT_TRAJECTORY_MASTER_SUMMARY.md`.
- `01_authoritative_theory_mrg/` (7 files): `MATHEMATICAL_THEORY_AND_COUPLED_CODEC.md`, `ENGINEERING_LESSONS_AND_INVARIANTS.md`, `PRACTICE_RESEARCH_AND_DATA.md`, `PRACTICE_ENGINEERING_PLATFORM.md`, `AGENTS.md`, `README.md`, `group_meeting_2slides_pack.pdf`.
- `02_empirical_proofs_and_falsifications_20261203/` (21 files): H1/H2 full-depth falsification logs/JSON/script (`probe_h1_h2_depth_falsification.py`, `h1_h2_depth_falsification.log`, `h1_h2_depth_falsification_results.json`), GMRF residual covariance falsification (`probe_residual_gmrf_cov.py`, `probe_residual_gmrf_cov_ep30.log`), 10-Arm causal oracle (`causal_oracle_v47ff.py`, `causal_oracle_{2b,08b}.log`), Sink/Stiefel/AVIF proofs, and `V4.7-FullFrame v2` 50-epoch training & eval logs.
- `03_paper1_theory_and_logic_spine/` (11 files): Paper 1 logic spine, manuscript draft, literature surveys, V14/V15 adversarial audit designs, triadic contract.
- `04_core_theory_reference_code/` (10 `.py` files): `layer_audit.py`, `hub_procrustes.py`, `aligner_3step.py`, `sink_spectrum.py`, `rd_codec.py`, `coupled_shallow_graph.py`, `compact_graph_codec.py`, `prog_mrg_codec.py`, `shallow_families.py`, `demo_m1_prog_v47_fullframe_v2.py`.
- `06_session_interaction_trajectories/` (7 files): De-identified turn-by-turn logs across 7 research sessions (518 turns total).

---

## 2. The Three `2026-12-03` First-Principles Verdicts (Must-Know Evidence)

### Verdict A — H1/H2 Full-Depth Falsification: The "Shallow Linear Illusion"
Source: `/mnt/nas/zhiweiw/data/legacy_shallow_assets/extracted/AeroRescue_Theory_Assets_20261203/02_empirical_proofs_and_falsifications_20261203/h1_h2_depth_falsification.log` (1,350 real images across `E3VQA+RealWorldQA`, `MMStar`, `MMVP`; 5 encoders on exact `16×16` patch grid targeting `Qwen3.5-2B`).

| Relative Depth | `Qwen0.8B -> 2B` LFM-Lin $R^2$ | **`RandViT-0.8B -> 2B` LFM-Lin $R^2$** | `DINOv2 -> 2B` LFM-Lin $R^2$ | **`RandDINO -> 2B` LFM-Lin $R^2$** | `Qwen0.8B -> 2B` **FFM-Mrg MLP** | **`Rand0.8B -> 2B` FFM-Mrg MLP** | `DINOv2 -> 2B` **FFM-Mrg MLP** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.0%` | `1.0000` | **`0.9977`** | `0.9969` | **`0.9962`** | `0.1025` | `0.0336` | `0.1112` |
| `8.3%` | `0.8655` | **`0.5122`** | `0.8241` | **`0.5270`** | `0.1530` | `0.0498` | `0.1438` |
| `25.0%` | `0.7370` | **`0.3833`** | `0.6750` | **`0.3840`** | `0.1724` | `0.0564` | `0.1629` |
| `41.7%` | `0.6759` | **`0.3801`** | `0.6116` | **`0.3748`** | `0.2110` | `0.0554` | `0.1916` |
| `50.0%` | `0.1617` *(cliff)* | **`0.0555`** *(same cliff!)* | `0.1497` *(cliff)* | **`0.0557`** *(same cliff!)* | `0.2211` | `0.0549` | `0.2071` |
| `58.3%` | `0.1536` | `0.0553` | `0.1486` | `0.0534` | `0.2550` | `0.0555` | `0.2160` |
| **`75.0%`** | `0.1447` | `0.0479` | `0.1370` | `0.0458` | **`0.2816`** | `0.0555` | **`0.2290`** *(peak)* |
| **`91.7%`** | `0.1524` | `0.0414` | `0.1350` | `0.0408` | **`0.2896`** *(peak)* | `0.0564` | `0.2195` |

**Perception vs. Low-Level Texture Split (`Table A1` & `Table A2`)**:
- **Raw micro-texture (`Gabor + Roughness`)**: Peaks in shallow layers `8.3%–25.0%` (`R^2 = 0.94–0.96`) and decays to `0.71–0.80` at `58.3%–75.0%`.
- **Fine-grained perception (`MMStar` / `MMVP`)**: Peaks in mid-late layers **`58.3%–75.0%`** (`Qwen2B MMStar: 50.0% @ 75%` vs `35.6% @ 25%`; `Qwen0.8B MMStar: 45.5% @ 58.3%`; `DINOv2 MMVP sep: 0.608 @ 75%`).
- **Core Scientific Taste**: Shallow LFM is *not* cross-model semantic alignment — it is near-linear pixel transport that delegates all semantic reasoning to the receiver's frozen suffix, and it collapses under 90°–120° air-ground viewpoint shifts and non-RGB (LWIR/LiDAR) sensors. Yet raw single-patch FFM at `58%–75%` only reaches $R^2 \approx 0.23\text{–}0.29$ because of deep Sink collapse (`H11`: 5 dims hold `90.6%` variance) and global attention mixing. **Therefore U-PhysReuse MUST combine mid-late (`55%–75%`) features + 3D world-frame region anchors + Physics-Anchored FFM (supervising on physical interaction outcomes rather than pixel/patch MSE).**

### Verdict B — High-Rate Neural Residuals Are Spatially Whitened (GMRF Falsified)
Source: `probe_residual_gmrf_cov_ep30.log` (259 unseen images, strict 2-fold OOS test on real `V4.7-FullFrame v2 ep30` bitstreams):
- **Positive Control (raw uncoded $X$)**: `r(d=1) = +0.6713`, `img_DC_frac = 23.85%`; `6.25%` anchors cut conditional variance to `0.5665` (`-43.4%`).
- **`8 KB` Residual $R = X - \widehat{X}$**: `r(d=1) = +0.1852`, `img_DC_frac = 1.71%`; `6.25% / 11.7%` anchors leave conditional variance ratio at **`0.9771 / 0.9655`** (Fixed GMRF: `0.9857 / 0.9756`, eliminating only `1.4%–3.5%` variance). High-index bands `[64:256]` are even flatter (`0.975–0.980`).
- **Lesson**: Once a learned codec removes spatial correlation, residual spatial interpolation (GMRF/GP) is provably dead. Spend bits on discriminative physical descriptors (`PQ-8` / quantized region prototypes), not post-codec spatial smoothing.

### Verdict C — Asymmetric Weak-to-Strong Spectral Amplification & Over-Reconstruction Degradation
Sources: `05_EXPERIMENT_TRAJECTORY_MASTER_SUMMARY.md`, `causal_oracle_2b.log`, `eval_v47_ff_v2_*`:
- Same-model round-trip (`2B->9B->2B`: `48.0%`, `KL 0.0224`) and strong-to-weak (`2B->9B->0.8B`: `37.0%`) are nearly lossless, but **weak-to-strong (`0.8B rank 374 -> 9B -> 2B rank 512`)** drops `47.0% -> 42–43%` (`KL 3.1×` to `0.0685`) because the composite operator `M_to_08 @ M_from_2b` amplifies singular values **`2–3×`** (`sv_max = 6.60, sv[63] = 3.24, sv[255] = 2.02`).
- In `V4.7-FullFrame v2`, training from `ep 20 -> ep 49` monotonically improved feature reconstruction (`sel: 0.2941 -> 0.2867`) while **degrading** `8 KB` downstream VQA (`41.25% -> 38.75%`), and `4/8 KB` still failed to beat equal-byte AVIF (`46.0%`).
- **Lesson**: Never optimize raw intermediate feature MSE blindly; never allow unbounded operator gain (`> 2.0`) when mapping weak sensors to strong receivers; always test against equal-byte image compression (JPEG/AVIF) and save checkpoints by downstream task metric, not reconstruction loss.

---

## 3. Research Taste Matrix: What to REUSE vs. What is PERMANENTLY BANNED

| Category | Specific Artifact / Idea | Disposition in U-PhysReuse | Rationale |
| :--- | :--- | :--- | :--- |
| **REUSE (Math & Diagnostics)** | `Stay_jcap` (`eRank` + TwoNN spectral cliff) & `PR-Deletion` Sink detector (`layer_audit.py`, `sink_spectrum.py`) | **REUSE as Diagnostic** | Quantitatively locates where deep Sink channels emerge in any new frozen backbone (DINOv2, SigLIP2, ConvNeXt LWIR) so mid-layer extraction (`55%–75%`) stays clear of collapse. |
| **REUSE (Math & Safety)** | `Q1_Cap2` Bounded Linear Monge OT (`g_q <= min(lambda_T, 2.0, 2 s_q / a_q)`) & Stiefel non-amplifying canonical support ($\rho_k \ge 0.50$) | **REUSE as Regularizer / Guardrail** | Prevents variance collapse after PQ/INT8 quantization while algebraically forbidding noise amplification (`<= 2×`) on weak-to-strong cross-modal transfers. |
| **REUSE (Codec Discipline)** | Reverse Water-Filling bit allocation intuition + deterministic byte-budget framing (`FUS1`-style CRC32 header) | **REUSE for Wire Protocol** | Clean, zero-overhead deterministic packet accounting (`1.00–6.88 KB/frame`) for narrowband UWB/telemetry links. |
| **REUSE (Evaluation Rigor)** | 10-Arm Causal Oracle discipline, leak-free site/run isolation (`data_zero_leak.py`), ASTRA R1/R2 P0/P1 pre-compute audit | **REUSE (Mandatory)** | Directly generalizes into U-PhysReuse's **5-Arm Causal Audit** and `Run/Site/Embodiment` leak-free evaluation. |
| **BANNED DEAD END** | Shallow-layer (`0%–25%`) LFM pixel-grid feature transport as a "semantic alignment" claim | **PERMANENTLY BANNED** | Falsified by H1 (`RandViT` gets `0.38–0.56` LFM $R^2$); breaks under 90°–120° air-ground shift and non-RGB sensors. |
| **BANNED DEAD END** | Post-codec fixed GMRF / Gaussian conditional residual recovery | **PERMANENTLY BANNED** | Falsified by Verdict B (residuals spatially whitened; `< 3.5%` variance reduction). |
| **BANNED DEAD END** | Direct linear alignment on final `Mrg`/CLS output or backprop through frozen ViT suffixes (`MRG_CE`) | **PERMANENTLY BANNED** | `-9 pp` Sink collapse on `Mrg`; breaks frozen-backbone multi-agent modularity. |
| **BANNED DEAD END** | Hard-coupling YOLO boxes into visual bit allocation or closed-set verb heads in graph codes | **PERMANENTLY BANNED** | Detector miss/floor-box bias degrades allocation; U-PhysReuse uses open-vocabulary sub-semantic SLIC/SAM region prototypes + continuous physical labels. |
| **BANNED DEAD END** | Image-vs-feature switcher, supervised VQA layer search on tiny val sets, blind `sam_point` proposals | **PERMANENTLY BANNED** | Causes train-inference mismatch, leakage, and non-generalizable heuristics. |
