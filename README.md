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
  - **我们的方法（0 重训）**：`k=0`（0 试错）靠物理无量纲映射与足端刚度自适应首次即稳稳站立走过（`2.3 m`）；仅经历 **3 轮在线触地写回（`k=3`，0 步梯度更新、单步 `0.8 ms`）** 后，打滑预测误差再降 **`-76.1%`**（`0.131 -> 0.031`），推进距离提升 **`+59%`**（`2.3 m -> 3.7 m`，Traps 1–3 **`60/60 = 100%`** 走通）。

![Demo 3: Unitree B2 60kg 真实四足机器狗 3D 动图](assets/u_physreuse/demos/demo3_quadruped_b2_zero_retrain.gif)

<details>
<summary>展开查看：Unitree B2 四足机器狗关键帧静态对比长图</summary>

![Demo 3 Filmstrip](assets/u_physreuse/demos/demo3_quadruped_b2_filmstrip.png)
</details>

---

### 2. 全新 `280 kg` 重型越野车 `Warthog`（比训练车重 `5.1×`）：零重训 + 3 轮在线自校准
- **直观画面**：
  - **基线 1（`Naive Joint`）** 与 **基线 2（`Frozen ARN`）**：直接冲坡陷滑失控（**`[FAIL]`**，5 种子 `Trap 3` 均为 `0%`，总生存率仅 `17.8%` / `28.9%`）；
  - **我们的方法（0 重训）**：`k=0` 首次即稳稳通过（`4.0 m`）；仅经历 **3 轮在线触地（`k=3`，0 重训）** 后，打滑预测误差直降 **`-78.3%`**（`0.886 -> 0.192`），推进距离提升 **`+70%`**（`4.0 m -> 6.9 m`，Traps 1–3 **`60/60 = 100%`**，总体领先基线 **`+50.0 pp`**）。

![Demo 1: 280kg Warthog 零重训 3D 动图](assets/u_physreuse/demos/demo1_warthog_zero_retrain.gif)

<details>
<summary>展开查看：Warthog 280 kg 关键帧静态对比长图</summary>

![Demo 1 Filmstrip](assets/u_physreuse/demos/demo1_warthog_filmstrip.png)
</details>

---

### 3. 全新未见场地 `88 m` 连续 4 陷阱闭环：4 大类主流方案同场实跑（0 重训）
- **直观画面**：在从未见过的新场地 `site_004` 上，对比 3 类具体主流基线：
  - **基线 1：`PME-PPO + RMA`**（纯地面强化学习 + 2 秒本体适应）-> 看不穿右车道绿草下的刚性树桩，**`9.0 m` 处陷死（`0%` 通关）**；
  - **基线 2：`Qwen3-VL-2B PIVOT`**（2B 多模态大模型直接看双路热红外+RGB 图决策）-> 决策慢（`0.4 Hz`）且缺乏物理对齐，**`9.0 m` 处陷死（`0%` 通关）**；
  - **基线 3：`JPEG + WVN`**（传统 50 KB 无人机传图 + 车端在线自监督导航）-> 同等 50% 突发丢包下滞后误判，**`9.0 m` 处陷死**（常规链路 `50%` / 丢包 `6.7–13.3%`）；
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
- `u_physreuse/`：U-PhysReuse 核心算法库（中层特征提取、物理锚定 FFM + PQ-8/PQ-16、无量纲 Buckingham-Π 本体编码、296 B 在线 EFRLS 记忆、ACI 安全滤波、UC-WM + DiT-CFM、MuJoCo/Chrono/Blender 通用场景接口）
- `scripts/u_physreuse/`：Stage 1–2 与 `node_033` 全部实验脚本、绘图脚本与 3D 动图渲染脚本 (`render_visual_proof_gifs.py`)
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
