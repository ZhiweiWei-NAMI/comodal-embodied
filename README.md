# SC2I 通用场景具身物理泛化仿真环境 (`embodied_sim`)

本仓库落盘于 `/mnt/nas/zhiweiw/projects/embodied_sim`，完整实现 1:1 对标 SC2I 实验室设备清单与拟采购四足平台的通用场景具身物理泛化仿真底座、三大物理机制、气象与散落物耦合层、六道 Go/No-Go 自动验收套件以及离线自包含 Web/HTML 验收看板。

## 目录结构
- `docker/`：超薄 Ubuntu 20.04 容器定义 (`Dockerfile`) 与带 GPU/RAM/shm/缓存红线检查的统一启动器 (`run_isaac.sh`)
- `configs/`：环境变量重定向 (`env_vars.sh`)、资源红线 (`budgets.yaml`)、四元硬件规格 (`robots/`)、30×18 m 场地与三大机制 (`arenas/`)、气象与散落物 (`weather/`)、多模态传感标定 (`sensors/`)
- `assets/`：官方天工 URDF (`tienkung_urdf/`)、按名称索引重构版 MuJoCo XML (`mjcf/`)、Project Chrono 10.0.0 SCM 离线土力学响应表 (`chrono_tables/`)、USD/MDL 资产 (`usd/`)
- `envs/`：跨引擎共享物理机制 (`physics_regimes.py`)、多模态传感与遮挡/雾衰减模型 (`sensors_multimodal.py`)、MuJoCo 资产与无头 Sim2Sim 引擎 (`mujoco_assets.py`, `mujoco_sim2sim.py`)、Isaac Sim 4.5.0 USD 场景构建器 (`isaac_scene_builder.py`)
- `scripts/`：Chrono SCM 离线标定 (`build_chrono_soil_tables.py`)、Isaac Sim 4.5.0 无头 RTX 首帧与多模态渲染自检 (`verify_isaac_headless.py`)、六道 Go/No-Go 自动验收 (`run_acceptance_gates.py`)、交互式 HTML 看板生成器 (`generate_acceptance_report.py`) 与本地预览服务 (`serve_report.sh`)

## 常用运行命令

```bash
# 1. 离线运行 Project Chrono 10.0.0 SCM 土力学标定（CPU，无 GPU 占用）
nice -n 10 /mnt/nas/zhiweiw/envs/conda/chrono10_cpu/bin/python \
  /mnt/nas/zhiweiw/projects/embodied_sim/scripts/build_chrono_soil_tables.py

# 2. 运行 Isaac Sim 4.5.0 无头 RTX 渲染与多模态采集（自动选择最空闲单卡且要求 ≥4GB 空闲显存）
/mnt/nas/zhiweiw/projects/embodied_sim/docker/run_isaac.sh \
  '/mnt/nas/zhiweiw/envs/isaac_sim_4.5.0/python.sh /mnt/nas/zhiweiw/projects/embodied_sim/scripts/verify_isaac_headless.py'

# 3. 运行六道 Go/No-Go 自动验收套件（MuJoCo 3.3.2 + Chrono SCM + 合并 Isaac RTX 产物）
nice -n 10 /mnt/nas/zhiweiw/envs/conda/mujoco332_cpu/bin/python \
  /mnt/nas/zhiweiw/projects/embodied_sim/scripts/run_acceptance_gates.py --run-id smoke_v1

# 4. 生成离线自包含 Web/HTML 交互式验收看板
/mnt/nas/zhiweiw/envs/conda/viz_web/bin/python \
  /mnt/nas/zhiweiw/projects/embodied_sim/scripts/generate_acceptance_report.py --run-id smoke_v1

# 5. 启动本地只读 HTTP 服务查看看板（本地浏览器配合 ssh -L 18080:127.0.0.1:18080）
bash /mnt/nas/zhiweiw/projects/embodied_sim/scripts/serve_report.sh
```

## U-PhysReuse 研究模块与证据边界说明 (`u_physreuse/` & `scripts/u_physreuse/`)

本仓库同时包含 **U-PhysReuse**（跨模态物理潜变量通信 + 跨体态经验检索与通行控制）的核心代码、评测脚本与阶段报告。审阅或引用仓库结果时，请严格区分以下**三类证据边界**与**评测口径**：

1. **三类证据分层（不合并表述为“真实跨机器人闭环策略迁移”）**
   - **仿真渲染表征与通信实验**（`sensor_domain="sim_rendered_sensor"`, `is_real_world_field_data=False`）：`phase1_clip_lwir_cache.npz`（MuJoCo OSMesa RGB + 程序热辐射合成 LWIR）与 `site_000..004`（Isaac RTX / Blender 渲染图像）上的冻结中层特征、PQ-8/16 编码与等字节图像压缩对比。
   - **仿真闭环通行控制实验**（`evidence_tier="sim_closed_loop_control"`）：200 Hz MuJoCo + Chrono SCM 走廊闭环执行。评测指标显式拆分为：(a) **自然动力学失败**（翻覆、发散、持续陷车、超时）、(b) **预定义安全约束违反**（低摩擦/刚性灌木超速阈值触发）、(c) **真实本体遥测物理量**（未叠加规则惩罚的滑移、冲击与功耗）及 (d) **任务效用**（到达率、平均前进距离、Return IQM）。
   - **真实公开数据集离线预测与校准**（`evidence_tier="real_world_offline_prediction"`, `is_real_world_field_data=True`）：`GO: Great Outdoors`（语义湿/干分类 + 合成低光压力测试）与 `M2P2`（Husky 本体滑移/转向/IMU 粗糙度代理量的跨站点离线回归与序列校准）；两者均为离线预测，尚未在真实物理机器人上闭环执行 Husky → Warthog 策略迁移。

2. **关键对比、统计与实时性口径**
   - **通信对比**：避免多 MTU 分片是丢包链路上超越 50 KB 大 JPEG 的主要来源；在 1-MTU（`<= 1,500 B`）条件下，2 区域实测 `PQ-8 + AoI`（`58/60 = 96.67%`）与 `1,500 B WebP`（`56/60 = 93.33%`）仅差 2 集，50 区域字节开销系由 2 区域实测线性外推。
   - **统计与随机种子**：二项成功率统一报告 **Wilson 95% 区间** 与 **Clopper-Pearson 精确二项区间**（例如 `30/30` 对应 Wilson `[88.65%, 100%]`、精确二项 `[88.43%, 100%]`，不使用全成功样本的退化 `[100%, 100%]` Bootstrap 宽度作为充分性门槛）；显式区分 `--train-seed`（独立训练权重稳定性）与 `--seeds`（冻结模型对环境扰动的评测稳定性）。
   - **实时性范围**：`~6,692x` 仅指接收端 CPU `PQ` 码本查表相对 `图像解码 + CPU CLIP` 的单组件计算比；`~22.3 Hz` 为 UGV 控制子环速率，而 CPU 视觉编码中位耗时约 `303 ms`（100 个控制 tick 异步刷新约 17 帧视觉包）。
   - **复现说明**：仓库提交了源码与汇总 JSON/MD 报告及 SHA-256 清单，重量级 checkpoint（`.pt`/`.npz`）、传感缓存与逐集分片受 `.gitignore` 排除，完整独立复现实验需挂载对应 NAS 快照或重跑采集与训练脚本。

3. **下一步核心消融与动作条件化记忆运行入口**

```bash
# 运行 2x2x2 八格因果消融（通信表示 [PQ-8 vs 1500B WebP] x 经验条件 [无检索参数头 vs 仅跨体态动作条件化经验] x 控制器 [同输入风险 MPC vs CFM+UC-WM]）
# 1) 纯 Python/NumPy 快速离线核验（无需 GPU / MuJoCo）
python3 scripts/u_physreuse/run_factorial_8cell_ablation.py --dry-run-synthetic

# 2) 完整 200 Hz MuJoCo 闭环八格消融 + 标量风险传输 / 经验置换对照（支持独立 --train-seed）
nice -n 10 /mnt/nas/zhiweiw/envs/conda/mujoco332_cpu/bin/python \
  scripts/u_physreuse/run_factorial_8cell_ablation.py \
  --train-seed 0 --seeds 0 1 2 3 4 --include-companion-controls

# 3) M2P2 速度/转向自适应前瞻接触对齐 + 动作条件化连续物理风险回归（含 R^2/MAE、Spearman、ECE 与留一站点泛化）
nice -n 10 /mnt/nas/zhiweiw/envs/conda/mujoco332_cpu/bin/python \
  scripts/u_physreuse/prepare_m2p2_go_lwir.py
```
