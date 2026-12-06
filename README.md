# U-PhysReuse (`comodal-embodied`): 零重训跨构型与跨场景具身物理复用

> **先看真实 3D 效果**：以下全部动图与对比长图均由 **200 Hz MuJoCo 3.3.2 + Chrono 10.0.0 可变形土壤物理引擎** 实时调用真实策略权重与各主流基线控制器直接渲染生成（包含 **3 款真实 12 自由度四足机器狗** + **3 款轮式越野车**，无动画摆拍、无人工轨迹）。

---

## 一、全阵容 3D 机器人平台（不止有车：3 款四足机器狗 + 3 款轮式平台）

策略仅在左侧 4 台 **蓝标** 轻中型平台（`Jackal J100 22 kg`、`Unitree Go2 15 kg 四足`、`Husky A200 55 kg`、`ANYmal-C 32 kg 四足`）上训练一次，测试时**权重完全冻结、不做任何神经网络重训**，直接零样本外推迁移到右侧 **橙标** 重型未见构型：**`Unitree B2 (60 kg 重型四足)`、`Warthog W200 (280 kg 重型轮式，质量外推 5.1×)`**（实验中同时验证了未见四足 **`ANYmal-D 50 kg`**）。

![6-Robot Cohort Lineup](assets/u_physreuse/renders/fig_robot_cohort_lineup.png)

### 场景难点：外表几乎一模一样、但物理性质截然相反的 4 类野外陷阱
地面车仅靠普通 RGB 相机几乎分不清哪边安全、哪边陷车；热红外（LWIR）能直接反映含水率/刚度/松散度物理差异：

![4-Trap RGB vs LWIR](assets/u_physreuse/renders/fig_4traps_rgb_vs_lwir_plate.png)

---

## 二、真实 3D 实景动图对比（打开本页直接播放）

### 1. 真实 12 自由度四足机器狗 `Unitree B2 (60 kg)`：零重训 + 3 轮在线触地自校准
- **任务**：从未训练过的 **60 kg 宇树 B2 重型四足机器狗**，0 步重训直接过松散碎石坡（Trap 3）。
- **直观画面**：
  - **基线 1（`Naive Joint` 常规端到端联合训练）** 与 **基线 2（`Frozen ARN` 纯冻结无适应策略）**：冲上碎石坡直接四腿发软趴地失稳（**`[FAIL]`**，`Trap 3` 分别仅 `0%` / `60%` 通关）；
  - **我们的方法（0 重训）**：`k=0`（0 试错）靠物理无量纲映射与足端刚度自适应首次即稳稳站立走过（`2.3 m`）；仅经历 **3 轮在线触地写回（`k=3`，0 步梯度更新、单步 `0.8 ms`）** 后，打滑预测误差再降 **`-76.1%`**（`0.131 -> 0.031`），推进距离提升 **`+59%`**（`2.3 m -> 3.7 m`，Traps 1–3 非漂移工况生存率 **`60/60 = 100%`**，到达终点单独统计）。

![Demo 3: Unitree B2 60kg 真实四足机器狗 3D 动图](assets/u_physreuse/demos/demo3_quadruped_b2_zero_retrain.gif)

<details>
<summary>展开查看：Unitree B2 四足机器狗关键帧静态对比长图</summary>

![Demo 3 Filmstrip](assets/u_physreuse/demos/demo3_quadruped_b2_filmstrip.png)
</details>

---

### 2. 全新 `280 kg` 重型越野车 `Warthog`（比训练车重 `5.1×`）：零重训 + 3 轮在线自校准
- **直观画面**：
  - **基线 1（`Naive Joint`）** 与 **基线 2（`Frozen ARN`）**：直接冲坡陷滑失控（**`[FAIL]`**，5 种子 `Trap 3` 均为 `0%`，总生存率仅 `17.8%` / `28.9%`）；
  - **我们的方法（0 重训）**：`k=0` 首次即稳稳通过（`4.0 m`）；仅经历 **3 轮在线触地（`k=3`，0 重训）** 后，打滑预测误差直降 **`-78.3%`**（`0.886 -> 0.192`），推进距离提升 **`+70%`**（`4.0 m -> 6.9 m`，Traps 1–3 非漂移工况生存率 **`60/60 = 100%`**，到达终点单独统计，总体领先基线 **`+50.0 pp`**）。

![Demo 1: 280kg Warthog 零重训 3D 动图](assets/u_physreuse/demos/demo1_warthog_zero_retrain.gif)

<details>
<summary>展开查看：Warthog 280 kg 关键帧静态对比长图</summary>

![Demo 1 Filmstrip](assets/u_physreuse/demos/demo1_warthog_filmstrip.png)
</details>

---

### 3. 全新未见场地 `88 m` 连续 4 陷阱闭环：4 大类主流方案同场实跑（0 重训）
- **直观画面**：在从未见过的新场地 `site_004` 上，对比 3 种走廊代理实现（`official_sota_claim_valid=False`）：
  - **基线 1：`PME-PPO + RMA`（走廊代理）**（纯地面强化学习 + 2 秒本体适应）-> 看不穿右车道绿草下的刚性树桩，**`9.0 m` 处陷死（`0%` 通关）**；
  - **基线 2：`Qwen3-VL-2B PIVOT`（走廊代理）**（2B 多模态大模型直接看双路热红外+RGB 图决策）-> 决策慢（`0.4 Hz`）且缺乏物理对齐，**`9.0 m` 处陷死（`0%` 通关）**；
  - **基线 3：`JPEG + WVN`（走廊代理）**（传统 50 KB 无人机传图 + 车端在线自监督导航）-> 同等 50% 突发丢包下滞后误判，**`9.0 m` 处陷死**（常规链路 `50%` / 丢包 `6.7–13.3%`）；
  - **我们的方法（冻结 CLIP 中层特征 + 物理对齐，0 重训）**：提前看穿伪装陷阱、主动变道绕行，连续闯过全部 4 个陷阱直达 **`88.1 m` 终点（`100%` 通关，0 陷车）**。

![Demo 2: 88m 4陷阱 4方案同场 3D 动图](assets/u_physreuse/demos/demo2_corridor_4baselines.gif)

<details>
<summary>展开查看：88 m 4 陷阱闭环关键帧静态对比长图</summary>

![Demo 2 Filmstrip](assets/u_physreuse/demos/demo2_corridor_filmstrip.png)
</details>

---

## 三、核心量化结果与发表级图表

- 全部 33 节点研究探索树与交接文档：[docs/u_physreuse/handoff/exploration_tree.md](docs/u_physreuse/handoff/exploration_tree.md)、[docs/u_physreuse/handoff/HANDOFF.md](docs/u_physreuse/handoff/HANDOFF.md)
- 全部 6 张论文主表（Markdown + LaTeX）：[assets/u_physreuse/reports/stage2_urh_tables.md](assets/u_physreuse/reports/stage2_urh_tables.md)
- 现代编解码强基线（JPEG / WebP / AVIF + 反稻草人 `Decode-Then-CLIP`）：[assets/u_physreuse/reports/node033_webp_avif_baselines.md](assets/u_physreuse/reports/node033_webp_avif_baselines.md)

---

## 四、底层仿真环境说明 (`embodied_sim`)

本仓库落盘于 `/mnt/nas/zhiweiw/projects/embodied_sim`，完整实现 1:1 对标 SC2I 实验室设备清单与拟采购四足平台的通用场景具身物理泛化仿真底座、三大物理机制、气象与散落物耦合层、六道 Go/No-Go 自动验收套件以及离线自包含 Web/HTML 验收看板。

### 目录结构
- `u_physreuse/`：U-PhysReuse 核心算法库（中层特征提取、物理锚定 FFM + PQ-8/PQ-16、无量纲 Buckingham-Π 本体编码、296 B / 304 B 动作条件化在线经验记忆、ACI 安全滤波、UC-WM + DiT-CFM、MuJoCo/Chrono/Blender 通用场景接口）
- `scripts/u_physreuse/`：Stage 1–2、`node_033` 与 `2×2×2` 八格因果消融全部实验脚本、绘图脚本与 3D 动图渲染脚本 (`render_visual_proof_gifs.py`)
- `docker/`：超薄 Ubuntu 20.04 容器定义 (`Dockerfile`) 与带 GPU/RAM/shm/缓存红线检查的统一启动器 (`run_isaac.sh`)
- `configs/`：环境变量重定向 (`env_vars.sh`)、资源红线 (`budgets.yaml`)、硬件与传感器规格 (`robots/`, `arenas/`, `weather/`, `sensors/`, `u_physreuse/`)
- `envs/`：跨引擎共享物理机制 (`physics_regimes.py`)、多模态传感 (`sensors_multimodal.py`)、MuJoCo Sim2Sim 引擎 (`mujoco_sim2sim.py`)、Isaac Sim 4.5.0 USD 场景构建器 (`isaac_scene_builder.py`)
- `assets/u_physreuse/{reports,figures,demos,renders}/`：全部 Astra-PASS 实验报告、发表级 300-DPI 图表与真实 3D 对比动图（重量级模型权重 `.pt`/`.npz` 与 3D 网格/缓存已通过 `.gitignore` 排除）

### 常用运行命令

```bash
# 1. 离线运行 Project Chrono 10.0.0 SCM 土力学标定（CPU，无 GPU 占用）
nice -n 10 /mnt/nas/zhiweiw/envs/conda/chrono10_cpu/bin/python \
  /mnt/nas/zhiweiw/projects/embodied_sim/scripts/build_chrono_soil_tables.py

# 2. 运行 Isaac Sim 4.5.0 无头 RTX 渲染与多模态采集（自动选择最空闲单卡且要求 ≥4GB 空闲显存）
/mnt/nas/zhiweiw/projects/embodied_sim/docker/run_isaac.sh \
  '/mnt/nas/zhiweiw/envs/isaac_sim_4.5.0/python.sh /mnt/nas/zhiweiw/projects/embodied_sim/scripts/verify_isaac_headless.py'

# 3. 复现本页 3 套真实 3D MuJoCo 对比动图与关键帧长图
nice -n 10 /mnt/nas/zhiweiw/envs/conda/mujoco332_cpu/bin/python -B \
  /mnt/nas/zhiweiw/projects/embodied_sim/scripts/u_physreuse/render_visual_proof_gifs.py
```

---

## 五、评测口径、证据分层与下一步因果消融入口

审阅或引用仓库结果时，请严格区分以下**三类证据边界**与**评测口径**：

1. **三类证据分层（不合并表述为“真实跨机器人闭环策略迁移”）**
   - **仿真渲染表征与通信实验**（`sensor_domain="sim_rendered_sensor"`, `is_real_world_field_data=False`）：`phase1_clip_lwir_cache.npz`（MuJoCo OSMesa RGB + 程序热辐射合成 LWIR）与 `site_000..004`（Isaac RTX / Blender 渲染图像）上的冻结中层特征、PQ-8/16 编码与等字节图像压缩对比。
   - **仿真闭环通行控制实验**（`evidence_tier="sim_closed_loop_control"`）：200 Hz MuJoCo + Chrono SCM 走廊闭环执行。评测指标显式拆分为：(a) **自然动力学失败**（翻覆、发散、持续陷车、超时）、(b) **预定义安全约束违反**（低摩擦/刚性灌木超速阈值触发）、(c) **真实本体遥测物理量**（未叠加规则惩罚的滑移、冲击与功耗）及 (d) **任务效用**（到达率、平均前进距离、Return IQM）。
   - **真实公开数据集离线预测与校准**（`evidence_tier="real_world_offline_prediction"`, `is_real_world_field_data=True`）：`GO: Great Outdoors`（语义湿/干分类 + 合成低光压力测试）与 `M2P2`（Husky 本体滑移/转向/IMU 粗糙度代理量的跨站点离线回归与序列校准）；两者均为离线预测，尚未在真实物理机器人上闭环执行 Husky → Warthog 策略迁移。

2. **关键对比、统计与实时性口径**
   - **通信对比**：避免多 MTU 分片是丢包链路上超越 50 KB 大 JPEG 的主要来源；在 1-MTU（`<= 1,500 B`）条件下，2 区域实测 `PQ-8 + AoI`（`58/60 = 96.67%`）与 `1,500 B WebP`（`56/60 = 93.33%`）仅差 2 集，50 区域字节开销系由 2 区域实测线性外推。
   - **统计与随机种子**：二项成功率统一报告 **Wilson 95% 区间** 与 **Clopper-Pearson 精确二项区间**（例如 `30/30` 对应 Wilson `[88.65%, 100%]`、精确二项 `[88.43%, 100%]`，不使用全成功样本的退化 `[100%, 100%]` Bootstrap 宽度作为充分性门槛）；显式区分 `--train-seed`（独立训练权重稳定性）与 `--seeds`（冻结模型对环境扰动的评测稳定性）。
   - **基线实现与实时性范围**：当前 `WVN`、`PME-PPO+RMA`、`Where2comm`、`PIVOT` 评测器为面向走廊实验的简化代理实现（`official_sota_claim_valid=False`）；`~6,692x` 仅指接收端 CPU `PQ` 码本查表相对 `图像解码 + CPU CLIP` 的单组件计算比；`~22.3 Hz` 为 UGV 控制子环速率，CPU 视觉编码中位耗时约 `303 ms`（100 个控制 tick 异步刷新约 17 帧视觉包）。

3. **下一步核心消融与动作条件化记忆运行入口**

```bash
# 1) 纯 Python/NumPy 快速离线核验 2x2x2 八格因果消融与统计流水线（无需 GPU / MuJoCo）
python3 scripts/u_physreuse/run_factorial_8cell_ablation.py --dry-run-synthetic

# 2) 完整 200 Hz MuJoCo 闭环八格消融（PQ-8 vs 1500B WebP x 无检索参数头 vs 动作条件化跨体态记忆 x 同输入风险 MPC vs CFM+UC-WM + 14 B/reg 标量风险与置换对照）
nice -n 10 /mnt/nas/zhiweiw/envs/conda/mujoco332_cpu/bin/python \
  scripts/u_physreuse/run_factorial_8cell_ablation.py \
  --train-seed 0 --seeds 0 1 2 3 4 --include-companion-controls

# 3) M2P2 严格因果前瞻接触对齐（tau <= t）+ 动作条件化连续物理风险回归（含 R^2/MAE、Spearman、Platt ECE 与留一站点 LOSO 泛化）
nice -n 10 /mnt/nas/zhiweiw/envs/conda/mujoco332_cpu/bin/python \
  scripts/u_physreuse/prepare_m2p2_go_lwir.py
```
