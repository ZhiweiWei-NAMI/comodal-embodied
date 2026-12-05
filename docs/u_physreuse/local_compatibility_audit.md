# 本地环境（`bld` + SC2I）不可通用项审计与最小化修订对照表

> 审计时间：2026-12-03  
> 本地主机：`bld`（Ubuntu 20.04 / Linux 5.4.0 / AMD EPYC 7763 128T / 251 GB RAM / 4× RTX 4090 24GB 共享多用户主机）  
> 存储红线：`/` 仅余 47 GB（守卫阈值 ≥25 GB）；`/mnt/nas/zhiweiw` 所属 NAS 余 1.6 TB（98% 已用）；`/tmp/zhiweiw_ov_cache` 限 ≤8 GB。

| 序号 | 原计划中的设定 | 本地 `bld` 无法通用的原因 | 修订后的本地可执行/通用替代方案 |
| :--- | :--- | :--- | :--- |
| 1 | **NVIDIA Isaac Sim 5.1/6.0 + Newton 后端 + Pegasus + TRR 热引擎** | `bld` 宿主机内核 5.4 / Docker 19.03 仅支持 Ubuntu 20.04（GLIBC 2.31）；本地已部署并验证的是 `isaac_sim_4.5.0` + `isaac_lab_2.1.0`；Pegasus 与 TRR 未安装 | Tier 2 锚定本地已验证的 **Isaac Sim 4.5.0 + Isaac Lab 2.1.0**（经 `docker/run_isaac.sh` 显存/磁盘守卫运行），采用现有 `ThermalAOV`（`PtSelfIllumination` + 蒸发降温/高斯模糊/NETD）与 `m350_h30t_l2.yaml` 预设/回放轨迹，并新增 **Blender 通用场景与热辐射渲染桥接**（支持本地/工作站/Colab） |
| 2 | **Verti-Bench 完整 C++ 二进制 + Project Chrono::CRM (GPU SPH) + Chrono-Gymnasium (Ray)** | 本地仅编译安装了 **Project Chrono 10.0.0 CPU (`chrono10_cpu`)** 离线 SCM 标定工具与 **MuJoCo 3.3.2 (`mujoco332_cpu`)**；无 GPU CRM/Ray 集群与 Verti-Bench 二进制 | Tier 1 落地为 **MuJoCo 3.3.2 (200 Hz) + Project Chrono 10.0.0 SCM 土力学代理表（`DeformableSoilGrid` 6D 外力注入）**，1:1 复现 Verti-Bench 四类物理同构陷阱与 Griffin 空地扰动矩阵；多核 CPU（4–8 worker）并发采样，保留未来在 Colab/Ubuntu 22.04+ 挂载完整 CRM 的接口 |
| 3 | **SoftVTBench (Isaac Lab 2.1.1 + TacEx) / Bench2Dex / Genesis World** | 本地为 `isaac_lab_2.1.0`，且未安装 TacEx 与 Genesis | 列为 **可选远程（Colab A100+ / Ubuntu 22.04+）跨领域扩展轨**，不作为第一、二层主线前置阻塞项 |
| 4 | **单机 1–4 张 RTX 4090/5090 独占训练 + Jetson Orin AGX 端侧实测** | `bld` 为多用户共享 4× RTX 4090，受 `budgets.yaml` 限制（`max_gpus_per_job: 1`，单卡 24 GB 且需预留 ≥4 GB 空闲）；无本地直连 Jetson Orin AGX | 重型骨干/世界模型/流匹配训练统一对接 **Google Colab（仅申请 A100 40GB 及以上，如 H100/A100，严禁降级至 T4/L4）+ Google Drive 持久化**；本地单卡 RTX 4090 承担快速调试与 Isaac 渲染；端侧实测优先对标 SC2I 嵌入式 IPC 与单卡推理延迟 |
| 5 | **3 TB 规模 M3ED 全量接入与多套大型离线数据集同时落盘** | 本地 NAS 仅余 1.6 TB，根分区 `/` 仅余 47 GB，全量拉取将击穿磁盘红线 | 核心主力（AGT-CV / GA3T、Fortin、GOOSE-Ex 精选）按需落盘 `/mnt/nas/zhiweiw/data/public/` 或 Google Drive；跳过全量 3 TB M3ED，仅在必要时于 Colab 流式抽样 |
| 6 | **9 类异构机器人专用 USD/Chrono 资产（Spirit 40 / RHex / ANYmal / Warthog / B2 等）** | 本地仅具备 SC2I 真实建模资产（DJI M350 RTK、Unitree Go2 EDU、SC2I 4WD4WS AGV、天工 2.0 双足） | 保留 SC2I 已验证实机资产作为先遣/核心对照，其余训练与 OOD 留出体态（履带车、ANYmal-C/D 级、Warthog 级、B2 级）通过 **参数化 MuJoCo MJCF + Blender/USD 通用网格模板** 精确构建，并显式输出 16 维形态向量 $\mu_B$ |
| 7 | **MuJoCo 与 Blender 缺乏统一资产与热成像跨引擎契约** | 原方案未定义 MuJoCo 物理床与 Blender 写实/热辐射渲染之间的共享坐标与材质规范 | 新增 `u_physreuse/sim/universal_scene.py`（唯一真值场景清单 `UniversalSceneSpec`）、`.obj` 统一网格导出器与 `blender/` 通用脚本套件（Principled BSDF + LWIR 物理发射率热通道 + 对齐相机矩阵），确保 MuJoCo 3.3.2、Blender 与 Isaac Sim 4.5.0 三端几何/位姿 1:1 通用 |
