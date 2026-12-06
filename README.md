# U-PhysReuse (`comodal-embodied`): 零魔数跨本体与跨模态具身物理复用

> **先看真实 3D 效果与统一全景成绩**：本项目在 **两套原生开源物理引擎（Project Chrono 10.0.0 可变形土力学 `528` 集 + NVIDIA Isaac Lab 2.1.0 PhysX 5 刚体 `576` 集 = `1,104` 集真实闭环）** 以及 **4+1 组真实野外机器人数据集（`M2P2`、`GO`、`AGT-CV`、`TartanDrive 2.0`、`GOOSE/GOOSE-Ex`）** 上，用**同一套 100% 未修改、零魔数核心算法**（冻结中层特征 + 物理锚定 `FFM/PQ-8` + 精确变分贝叶斯 ARD Student-$t$ GP [`u_physreuse/memory/student_t_ard_gp.py`](u_physreuse/memory/student_t_ard_gp.py) + 国际单位制期望任务时间规划）正面评测 **100% 原版未改动的 ETH Zurich `wild_visual_navigation`（commit `3d6d9d95`）** 及官方 `DINOv2-ViT-S/14` / `CLIP-ViT-B/32`。

---

## 一、实景视觉证明：未见 `51.4 kg` 高重心人形机器人 Unitree H1（零人形训练数据）

策略**仅在 3 款四足机器人（`A1`、`Go2`、`ANYmal-C`）的物理触地数据上拟合一次、从未见过任何人形机器人样本**，直接零样本部署到 1.01 m 高重心、51.4 kg 的 **Unitree H1 人形双足**（PhysX 5 原生刚体物理 + 官方预训练 `rsl_rl` 底层步态，零人工外力、零硬编码跌倒规则）：
- **左图 — 原版未改官方 ETH Zurich `wild_visual_navigation` (`852 B/帧`, `2,467 ms` 接收端计算)**：缺乏速度与形态条件化，直入黑冰后自然滑倒（**`FELL (PhysX 5)`**）；
- **中图 — 错配体态对照 `B4_Mismatched_Target_Morph`（套用敏捷四足 `go2_flat` 形态）**：误判人形稳定边界，直入黑冰自然滑倒（**`FELL (PhysX 5)`**）；
- **右图 — 本文方案 `Ours PQ-8 + VB-GP`（`80 B/帧`, `4.3 ms` 接收端计算 = 快 `569×`）**：依据 Hof (2005) XCoM 物理阈值提前主动绕开黑冰至干地车道，平稳到达绿色目标点（**`GOAL REACHED!`**）。

![H1 3-Way RTX Visual Proof GIF](assets/u_physreuse/demos/node043_h1_physx5_3way_wvn_b4_ours.gif)

<details>
<summary>展开查看：Unitree H1 三路 3D RTX 同步关键帧分镜图</summary>

![H1 3-Way RTX Storyboard](assets/u_physreuse/demos/node043_h1_physx5_3way_storyboard.png)
</details>

---

## 二、Stage 4 统一核心成绩全景（双真实物理引擎 `1,104` 集 + `4+1` 真实野外数据集）

![Stage 4 Unified Verification Figure 16](assets/u_physreuse/figures/fig16_stage4_unified_real_physics_and_field.png)

| 验证维度 / 基准 | 评测规模与零泄露划分 | 本文方案 (`Ours PQ-8 + VB-GP`) | 原版未改官方 SOTA (`ETH WVN 3d6d9d95`) | 关键对照与抗投毒结果 | 24 区域线字节 / 接收端延迟 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **引擎 #1：Chrono 10.0.0 SCM 可变形泥地** (`node_041a-v3`, `PASS`) | `528` 集；源 `22+55 kg` → 未见 OOD `95 kg` 低底盘 / `260 kg` 重车 | **`lowclear_95kg`：`11/12 (91.7%)`**，失败率 `8.3%`，底盘托底力 `230.7 → 171.0 N` | `WVN_k0`: **`6/12 (50.0%, 6.0× 失败)`**<br>`WVN_k3` (在线): **`8/12 (66.7%, 4.0× 失败, 600.4 N)`** | `B4` 错配体态 `4/12`、`B5` 源标量 `3/12`、`B2 WebP` `7/12`、`B0/B3` `0/12`；**30% 拜占庭闭环 `23/24` vs 高斯 `21/24`（`3.0×` 降错）** | **`480 B` / `9.04 ms`** vs `4,472–4,804 B` / `2,467 ms`（**`9.9×` 压缩，`273×` 提速**） |
| **引擎 #2：Isaac Lab 2.1.0 PhysX 5 刚体** (`node_041b-v2b`, `PASS`) | `576` 集；**3 四足源（零人形训练）** → 未见双足 `G1-Flat/Rough`, `H1-Rough` + `Go2-Rough` | **未见人形合计 (`n=36`)：`34/36 (94.4%)`**（失败 `5.6%`；`H1`: `10/12 → 11/12`）；全 4 机 `40/48 (83.3%)` | 人形 `WVN_k0`: **`22/36 (61.1%, 7.0× 失败)`**<br>人形 `WVN_k3`: **`18/36 (50.0%, 9.0× 失败)`**<br>全 4 机 `45.8% / 37.5%` | 对称 `B4 (go2_flat)` `24/36 (66.7%, 6.0× 失败)`；公平 3 源 `B5` `30/36 (83.3%, H1 58.3%)`；**30% `+2.5 m/s` 拜占庭闭环：人形 `35/36` vs 高斯 `29/36`（`7.0×` 降错）**，全 4 机 `41/48` vs `29/48`（`2.71×`） | **`480 B` / `4.34 ms`** vs `4,932 B` / `2,467 ms`（**`10.3×` 压缩，`569×` 提速**） |
| **真实野外：`GOOSE / GOOSE-Ex` 跨平台** (`node_042`, `COND. PASS`) | 源 `MuCAR-3` → 未见 `Spot` 四足 / `ALICE` 24 吨挖掘机（3 种子均值） | **`DINOv2-S/14`**：`ALICE 0.9938`, `Spot 0.8748`<br>**`CLIP-B/32`**：`Spot 0.9068`, `ALICE 0.9278` | **`DINOv2-S/14`**：`ALICE 0.7781`, `Spot 0.8309`<br>**`CLIP-B/32`**：`Spot 0.7705`, `ALICE 0.8313` | **4/4 平台×骨干全胜**（`DINOv2 ALICE +21.6 pp`、`CLIP Spot +13.6 pp`），全面优于未训练随机对照（`0.519–0.851`） | **`480 B` / `1.24–1.30 ms`** vs `5,014 B` / `2,454–4,087 ms`（**`10.45×` 压缩，`1,974×–3,156×` 提速**） |
| **真实野外：`TartanDrive 2.0` & `GO` & `5.6×` 跨机热成像** (`node_042`) | 严格按运行/站点/48 帧间隔划分，全套反辛普森对照（`within_bag_perm`, `TimeOnly_AllPast`） | `TD2` (`DINOv2 k5`): **`0.703`**；`GO` 日间 (`DINOv2`): **`0.999`**；`GO` 夜视 (`CLIP`): **`0.890`**；**`280 kg Warthog → 50 kg Husky` 黑夜站内 AUC `0.713` (`main_campus 0.875`)** | `TD2` (`DINOv2 k5`): `0.475`；`GO` 日间: `0.907`；`GO` 夜视: `0.697`；`M2P2` LWIR (`CLIP`): `0.494` vs `Ours 0.627` | 跨模态 `LWIR↔RGB` Debiased CKA 双骨干均在中层达峰（`DINOv2 0.491`, `CLIP 0.370`）；`TD2` 与 `CLIP M2P2 LWIR` 均打败 `within_bag_perm` 与 `TimeOnly_AllPast` | 同上（`<= 1 MTU` 单包传输） |

---

## 三、诚实负结果与科学边界（永久保留、零粉饰）

为确保研究结论严格对齐实证边界，所有负结果与适用范围均单独列明：

1. **Isaac Lab `B2_MultiRegion_WebP_CLIP` 的码率-失真权衡**：`B2` 复用本文同款零魔数 GP 与规划器，仅改传 `10.3×` 更大字节的 WebP 图块且接收端慢 `569×`；在未见人形上 `B2` 为 `36/36 (100%)` vs `Ours PQ-8` `34/36 (94.4%)`（`-2` 集量化代价，全 4 机 `42/48` vs `40/48`，但 `Ours` 总平均支撑足滑移更低：`0.117` vs `0.122 m/s`）。
2. **为何 Isaac Lab 人形上 `B0_Blind (77.8%)` 高于 `Official WVN (50–61%)`**：`B0_Blind` 沿直线匀速前行保持惯性（仅在直道黑冰处跌倒），而缺乏速度条件化的 `WVN` 在湿滑区以高步速强行变道触发侧向滑移失稳；`Ours` 同时做速度与形态条件化，较 `B0_Blind` 再降 **`4.0×`** 失效率。
3. **Isaac Lab 单体态边界**：`go2_rough seed=2` 上 `Ours / B2 / WVN / B0` 均 `0/4`（保守 `B4(h1)` 为 `7/12` vs `Ours 6/12`）；`g1_rough k3` 存在 `-1` 集波动（`12/12 → 11/12`）；离线 `0.0 m/s` 掩盖投毒存在单峰相变边界（`20%/30%/40% = 1.39× / 1.04× / 0.85×`，与 Chrono `node_041a-v3` 一致）；NVIDIA 官方 `anymal_d_flat / rough` checkpoint 在干地起步/转弯即失稳，已存档排除。
4. **真实野外 `M2P2` 连续回归 $R^2$ 与模态边界**：仅用 2 个训练站点（`n=119`）时，**所有模型双骨干的零样本连续 $R^2$ 均严格为负**（`action_only -0.195`，`Ours -0.95..-3.08`，`WVN -0.80..-2.76`），表明真实数据有效任务口径为**站内相对风险排序**而非绝对连续回归；黑夜 `0–6 lx` RGB 在双骨干下均失效（`<= action_only 0.580`），`DINOv2-S/14` LWIR（`0.515`）虽优于 `WVN (0.394)` 但未超 `within_bag_perm (0.530)`（仅 `CLIP` LWIR 全过对照臂）。
5. **真实野外 `AGT-CV`（`n=23`）与高本底噪声拜占庭边界**：`AGT-CV` 仅 23 个训练对时存在强时间单调混淆（`TimeOnly_AllPast = 0.870`），且 `CLIP` 下 `20 B PQ-8 (0.623)` 弱于 `205 B WVN WebP (0.787)`；在本身高本底噪声的真实滑移遥测（`M2P2 / TD2`）上，`30% +3σ` 投毒下 Student-$t$ 与高斯 GP 接近持平（`0.86×–1.14×`），清晰界定了重尾 GP 优势生效于低本底物理噪声区间；`GO` LWIR 在 `DINOv2-S/14` 下 `Ours PQ-8 (0.936)` 较 `WVN WebP (0.965)` 存在 `-2.8 pp` 率失真代价。
6. **历史 Stage 2/3 证据区分与撤回记录**：
   - 早期 `node_022` 走廊基线为简化代理实现（`official_sota_claim_valid=False`），已被 Stage 4（`node_041a-v3`, `node_041b-v2b`, `node_042`）的 **100% 原版未改动 ETH Zurich `wild_visual_navigation 3d6d9d95` + 官方 `DINOv2-S/14 / CLIP-B/32`**（`official_sota_claim_valid=True`）全面取代；
   - Stage 3 `node_039` 中 `CFM > Risk-MPC (+45.8 pp)` 已正式撤回（因 `Risk-MPC` 高速变道追踪权重失配），且 `node_040` 启发式阈值与通用陷阱旧走廊已永久退役；本框架主线无需堆砌额外离线 RL（`IQL / DiT-CFM`）。

---

## 四、历史 3D 动图归档与完整文档索引

<details>
<summary>展开查看：历史 MuJoCo 阶段 6 机器人阵容图、4 陷阱热成像对比与动图归档</summary>

- ![6-Robot Cohort Lineup](assets/u_physreuse/renders/fig_robot_cohort_lineup.png)
- ![4-Trap RGB vs LWIR](assets/u_physreuse/renders/fig_4traps_rgb_vs_lwir_plate.png)
- [Unitree B2 60kg 四足 3D 动图](assets/u_physreuse/demos/demo3_quadruped_b2_zero_retrain.gif) | [Warthog 280kg 3D 动图](assets/u_physreuse/demos/demo1_warthog_zero_retrain.gif) | [G1 PhysX 5 双路动图](assets/u_physreuse/demos/isaac_g1_physx5_blind_vs_ours.gif)
</details>

### 核心代码、报告与研究树索引
- **核心零魔数算法（100% 未改动跨全引擎通用）**：[`u_physreuse/memory/student_t_ard_gp.py`](u_physreuse/memory/student_t_ard_gp.py)
- **Stage 4 完整代码与报告**：
  - Chrono 10 SCM (`node_041a-v3`, 528 eps): [`scripts/u_physreuse/run_node041_chrono_gp_benchmark.py`](scripts/u_physreuse/run_node041_chrono_gp_benchmark.py) | [`assets/u_physreuse/reports/node041_chrono_ard_student_t_gp_v3_report.json`](assets/u_physreuse/reports/node041_chrono_ard_student_t_gp_v3_report.json)
  - Isaac Lab PhysX 5 (`node_041b-v2b`, 576 eps): [`scripts/u_physreuse/run_node041b_isaac_gp_benchmark.py`](scripts/u_physreuse/run_node041b_isaac_gp_benchmark.py) | [`assets/u_physreuse/reports/node041b_v2b_isaac_ard_student_t_gp_report.json`](assets/u_physreuse/reports/node041b_v2b_isaac_ard_student_t_gp_report.json)
  - 真实野外 4+1 数据集 (`node_042`, DINOv2 + CLIP): [`scripts/u_physreuse/run_node042_real_world_benchmark.py`](scripts/u_physreuse/run_node042_real_world_benchmark.py) | [`assets/u_physreuse/reports/node042_real_world_4dataset_report.json`](assets/u_physreuse/reports/node042_real_world_4dataset_report.json)
  - 3D RTX H1 可视化与总图脚本 (`node_043`): [`scripts/u_physreuse/render_node043_h1_3way_visual_proof.py`](scripts/u_physreuse/render_node043_h1_3way_visual_proof.py) | [`scripts/u_physreuse/generate_stage4_summary_figure.py`](scripts/u_physreuse/generate_stage4_summary_figure.py)
- **全部 44 节点探索树、灵感记录与交接规范**：[`docs/u_physreuse/handoff/exploration_tree.md`](docs/u_physreuse/handoff/exploration_tree.md)、[`docs/u_physreuse/handoff/exploration_tree.json`](docs/u_physreuse/handoff/exploration_tree.json)、[`docs/u_physreuse/handoff/aha_moments.md`](docs/u_physreuse/handoff/aha_moments.md)、[`docs/u_physreuse/handoff/HANDOFF.md`](docs/u_physreuse/handoff/HANDOFF.md)、[`docs/u_physreuse/handoff/WORKFLOW_RULES.md`](docs/u_physreuse/handoff/WORKFLOW_RULES.md)

### 复现入口

```bash
# 1) Chrono 10.0.0 SCM 528 集基准 (CPU)
nice -n 10 /mnt/nas/zhiweiw/envs/conda/chrono10_cpu/bin/python \
  scripts/u_physreuse/run_node041_chrono_gp_benchmark.py

# 2) Isaac Lab 2.1.0 PhysX 5 576 集基准 (单卡 GPU)
/mnt/nas/zhiweiw/envs/conda/mujoco332_cpu/bin/python \
  scripts/u_physreuse/run_node041b_isaac_gp_benchmark.py \
  --embodiments g1_flat g1_rough h1_rough go2_rough --seeds 0 1 2

# 3) 真实野外 4+1 数据集双骨干基准 (DINOv2-ViT-S/14 + CLIP-ViT-B/32, CPU)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 \
  /mnt/nas/zhiweiw/envs/conda/mujoco332_cpu/bin/python \
  scripts/u_physreuse/run_node042_real_world_benchmark.py \
  --backbones dinov2_vits14 clip_vit_b32 --seeds 0 1 2

# 4) 重新生成 300-DPI Stage 4 全景总结图 fig16
/opt/anaconda3/bin/python scripts/u_physreuse/generate_stage4_summary_figure.py
```
