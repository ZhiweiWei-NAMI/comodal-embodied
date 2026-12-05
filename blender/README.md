# U-PhysReuse Blender ↔ MuJoCo 3.3.2 ↔ Isaac Sim 4.5.0 通用资产与多模态渲染桥接

本目录提供与本地 `MuJoCo 3.3.2`（Tier 1 物理）和 `Isaac Sim 4.5.0`（Tier 2 OpenUSD）严格 1:1 坐标对齐的 **Blender 通用场景导入/导出与多模态渲染套件**（支持 Blender 3.6 / 4.x，在本地工作站或 Google Colab A100+ 无头环境下均可直接运行）。

## 通用对齐契约（Single Source of Truth）
1. **统一坐标系**：右手系、`+Z` 朝上、单位米（`meters`），MuJoCo MJCF、Blender `.blend` 与 OpenUSD `.usda` 零误差对齐。
2. **统一场景清单**：由 `u_physreuse/sim/universal_scene.py` 生成的 `assets/u_physreuse/scenes/cross_umwelt_offroad_v1.scene.json` 作为唯一真值源，同时驱动 MuJoCo MJCF 与 Blender 构建四类物理同构陷阱（高草柔韧区/硬灌木区、干土壳/饱和软泥、压实碎石坡/松散砂砾坡、运行时漂移走廊）。
3. **统一共享几何与贴图**：
   - 共享三角化 `.obj` 网格：`assets/u_physreuse/meshes/`（斜坡、灌木簇、巨石及自定义导出资产）
   - 共享 Poly Haven 2K CC0 PBR 贴图：`assets/pbr_textures/`（Diffuse / Normal GL / Roughness）
4. **双模态渲染与跨引擎导出**：
   - `import_u_physreuse_scene.py`：一键导入场景清单、构建 Principled BSDF 写实材质与物理发射率 LWIR 16-bit 热成像通道，设置与 MuJoCo 严格一致的无人机俯视/地面车 FPV 相机，支持导出 `.blend`、`.usda`（直通 Isaac Sim 4.5.0）、`.glb` 并批量渲染 RGB + 16-bit LWIR。
   - `export_mjcf_compatible_meshes.py`：将任意 Blender 自定义地形/机器人/障碍物模型规范化为 MuJoCo 3.3.2 & Isaac Sim 4.5.0 可直接加载的三角化 `+Z` 朝上 `.obj`/`.stl` 网格。

## 常用无头命令（本地安装 Blender 或在 Colab A100+ 上执行）

```bash
# 1. 从统一清单构建 .blend / .usda / .glb 并用 Cycles GPU 渲染同步 RGB + 16-bit LWIR
blender -b -P blender/import_u_physreuse_scene.py -- \
  --manifest assets/u_physreuse/scenes/cross_umwelt_offroad_v1.scene.json \
  --export-blend assets/u_physreuse/blender/cross_umwelt_offroad_v1.blend \
  --export-usd assets/u_physreuse/blender/cross_umwelt_offroad_v1.usda \
  --export-glb assets/u_physreuse/blender/cross_umwelt_offroad_v1.glb \
  --render-dir assets/u_physreuse/renders/blender_cycles \
  --engine CYCLES --samples 64 --use-gpu

# 2. 将自定义 Blender 资产规范化导出为 MuJoCo 3.3.2 通用 .obj/.stl
blender -b my_custom_robot.blend -P blender/export_mjcf_compatible_meshes.py -- \
  --out-dir assets/u_physreuse/meshes/custom_robot --export-stl
```
