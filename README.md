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
