"""Simulation package for U-PhysReuse (MuJoCo 3.3.2 + Chrono SCM + Blender/USD universal bridge)."""

from u_physreuse.sim.universal_scene import (
    CameraSpec,
    PBRMaterialSpec,
    TrapZoneSpec,
    UniversalSceneSpec,
    build_default_cross_umwelt_scene,
    export_universal_meshes,
)

__all__ = [
    "CameraSpec",
    "PBRMaterialSpec",
    "TrapZoneSpec",
    "UniversalSceneSpec",
    "build_default_cross_umwelt_scene",
    "export_universal_meshes",
]
