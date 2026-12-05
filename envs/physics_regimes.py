"""Core physics regimes, Chrono SCM rut-retaining soil surrogate, WindFieldManager,
clutter aerodynamic drag, spatial causal matrix, and ballasted sliding tote dynamics.

Engine-agnostic NumPy/SciPy implementation shared identically across Isaac Lab 2.1.0
(via `set_external_force_and_torque` at 200 Hz) and MuJoCo 3.3.2 (via `qfrc_applied`
/ `xfrc_applied` at 200 Hz) so cross-engine behavior is mathematically consistent.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

PROJECT_ROOT = Path("/mnt/nas/zhiweiw/projects/embodied_sim")
CONFIG_DIR = PROJECT_ROOT / "configs"
CHRONO_TABLE_DIR = PROJECT_ROOT / "assets" / "chrono_tables"

# Precomputed 5x5 midpoint quadrature offsets in [-0.5, +0.5]^2 for exact clipped-disk cell overlap area
_SUBGRID_1D = np.linspace(-0.4, 0.4, 5, dtype=np.float64)
_SUB_DX, _SUB_DY = np.meshgrid(_SUBGRID_1D, _SUBGRID_1D, indexing="ij")
_SUB_DX_FLAT = _SUB_DX.ravel()
_SUB_DY_FLAT = _SUB_DY.ravel()
_SUB_WEIGHT = 1.0 / float(_SUB_DX_FLAT.size)


def load_yaml(rel_path: str) -> dict:
    with open(CONFIG_DIR / rel_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Regime 1: Spatial Causal Matrix & Exact Analytic Bayesian Reference
# ---------------------------------------------------------------------------

@dataclass
class SpatialCausalPrior:
    """2x2 spatial causal matrix (Shared Substrate Q=S vs Independent Q_|_S)
    crossed with visual continuity vs visible seam."""

    p_shared_continuous: float = 0.8
    p_shared_seam: float = 0.2
    p_shared_uninformative: float = 0.5
    p_shared_known_independent: float = 0.0

    def analytic_posterior_match(self, boundary_type: str, p_base: float = 0.5) -> float:
        """Exact Bayes posterior P(Q == S | boundary_type, observed S) under
        a balanced binary/uniform prior p_base (0.5 -> 0.90 / 0.60 / 0.75 / 0.50)."""
        p_shared_map = {
            "continuous": self.p_shared_continuous,
            "seam": self.p_shared_seam,
            "uninformative": self.p_shared_uninformative,
            "known_independent": self.p_shared_known_independent,
        }
        if boundary_type not in p_shared_map:
            raise ValueError(f"Unknown boundary_type={boundary_type}")
        ps = p_shared_map[boundary_type]
        return ps * 1.0 + (1.0 - ps) * p_base

    def sample_pair(
        self,
        rng: np.random.Generator,
        boundary_type: str,
        levels: Tuple[float, ...] = (0.25, 0.50, 0.80),
    ) -> Tuple[float, float, bool]:
        """Sample (mu_probe, mu_query, is_shared) following exact matrix probabilities."""
        p_shared_map = {
            "continuous": self.p_shared_continuous,
            "seam": self.p_shared_seam,
            "uninformative": self.p_shared_uninformative,
            "known_independent": self.p_shared_known_independent,
        }
        ps = p_shared_map[boundary_type]
        mu_probe = float(rng.choice(levels))
        is_shared = bool(rng.random() < ps)
        mu_query = mu_probe if is_shared else float(rng.choice(levels))
        return mu_probe, mu_query, is_shared


# ---------------------------------------------------------------------------
# Regime 2A: Chrono 10.0.0 SCM Rut-Retaining Deformable Soil Grid (4x4 m)
# ---------------------------------------------------------------------------

@dataclass
class SoilProfileParams:
    """Bekker-Wong + Janosi-Hanamoto SCM parameters fitted/calibrated by Chrono 10.0.0."""

    name: str
    k_phi: float          # Frictional modulus [N / m^(n+2)]
    k_c: float            # Cohesive modulus [N / m^(n+1)]
    n_exp: float          # Bekker exponent [-]
    cohesion_pa: float    # Cohesion c [Pa]
    phi_deg: float        # Internal friction angle [deg]
    janosi_k_m: float     # Janosi shear displacement modulus K [m]
    k_elastic: float      # Elastic unloading/reloading stiffness [Pa / m]
    damping_ns_m3: float  # Viscous damping per unit area [N*s / m^3]
    moisture_fraction: float


DEFAULT_SOIL_PROFILES: Dict[str, SoilProfileParams] = {
    "compact_dry_loam": SoilProfileParams(
        name="compact_dry_loam",
        k_phi=2.8e6,
        k_c=1.8e4,
        n_exp=0.95,
        cohesion_pa=6500.0,
        phi_deg=31.0,
        janosi_k_m=0.018,
        k_elastic=4.5e7,
        damping_ns_m3=2.8e5,
        moisture_fraction=0.10,
    ),
    "loose_dry_sand": SoilProfileParams(
        name="loose_dry_sand",
        k_phi=1.15e6,
        k_c=1.5e3,
        n_exp=1.05,
        cohesion_pa=1100.0,
        phi_deg=29.0,
        janosi_k_m=0.025,
        k_elastic=2.2e7,
        damping_ns_m3=3.8e5,
        moisture_fraction=0.05,
    ),
    "wet_soft_mud_sand": SoilProfileParams(
        name="wet_soft_mud_sand",
        k_phi=5.2e5,
        k_c=4.5e3,
        n_exp=0.90,
        cohesion_pa=3200.0,
        phi_deg=17.5,
        janosi_k_m=0.042,
        k_elastic=1.1e7,
        damping_ns_m3=5.2e5,
        moisture_fraction=0.42,
    ),
}


def _step_scm_elastoplastic_cell(
    total_sink: float,
    vz: float,
    z_rut: float,
    sigma_yield: float,
    k_eq: float,
    n_exp: float,
    k_elastic: float,
    damping_ns_m3: float,
    update_state: bool = True,
) -> Tuple[float, float, float, float]:
    """Exact Project Chrono 10.0.0 `SCMTerrain.cpp:1420-1465` elastoplastic return-mapping
    plus bilateral contact viscous damping (unilateral total normal stress >= 0).

    Returns:
        (sigma_quasistatic_pa, sigma_total_pa, new_z_rut_m, new_sigma_yield_pa)
    """
    if total_sink <= 0.0:
        return 0.0, 0.0, z_rut, sigma_yield

    # Trial elastic pressure above plastic rut floor (SCMTerrain.cpp:1420)
    sigma_trial = k_elastic * (total_sink - z_rut)
    if sigma_trial <= 0.0:
        return 0.0, 0.0, z_rut, sigma_yield

    # Plastic correction onto Bekker envelope only when exceeding stored yield stress (SCMTerrain.cpp:1450)
    if sigma_trial > sigma_yield:
        sigma_n = k_eq * (total_sink ** n_exp)
        if update_state:
            sigma_yield = sigma_n
            z_rut = max(0.0, total_sink - sigma_n / k_elastic)
    else:
        sigma_n = sigma_trial

    # Bilateral Kelvin-Voigt viscous damping during active elastic/plastic contact (exact SCMTerrain.cpp:1423,1464:
    # unilaterality is enforced on sigma_trial <= 0 above; while in contact total_sink > z_rut, -vz * damping_R is unclamped)
    sigma_total = sigma_n - vz * damping_ns_m3
    return sigma_n, sigma_total, z_rut, sigma_yield


def _mohr_coulomb_janosi_stress(
    sigma_n: Any,
    j_disp: Any,
    cohesion_pa: float,
    phi_deg: float,
    janosi_k_m: float,
) -> Any:
    """Calibrated Project Chrono 10.0.0 `SCMTerrain.cpp:1468-1489` Mohr-Coulomb + Janosi-Hanamoto
    planar contact-patch shear stress [Pa]:
    `tau = (c + max(0, sigma_n) * tan(phi)) * (1 - exp(-max(0, j) / K))`.
    Shared between `run_plate_shear_traction_protocol()` and `compute_footprint_wrench()`."""
    mohr_mu = math.tan(math.radians(float(phi_deg)))
    k_eff = max(float(janosi_k_m), 1e-5)
    sig_pos = np.maximum(0.0, sigma_n)
    j_pos = np.maximum(0.0, j_disp)
    return (float(cohesion_pa) + sig_pos * mohr_mu) * (1.0 - np.exp(-j_pos / k_eff))


class DeformableSoilGrid:
    """4x4 m plastic rut-retaining terrain patch calibrated by Project Chrono 10.0.0 SCM.

    Maintains a 2D plastic sinkage heightfield (`5 cm` standard grid, `2.5 cm` refined grid
    for Go2 small paw footprint) and yield pressure state (`max_load_pa`). Computes 6-DoF
    reaction wrench (Fx, Fy, Fz, Tx, Ty, Tz) for any contacting wheel, paw, or humanoid
    foot footprint, and permanently records plastic rut depth z_p(x, y).
    """

    def __init__(
        self,
        profile_name: str = "loose_dry_sand",
        origin_xy: Tuple[float, float] = (12.0, -2.0),
        size_xy: Tuple[float, float] = (4.0, 4.0),
        cell_size_m: float = 0.05,
        table_dir: Optional[Path] = None,
    ):
        self.profile_name = profile_name
        self.origin_x, self.origin_y = float(origin_xy[0]), float(origin_xy[1])
        self.size_x, self.size_y = float(size_xy[0]), float(size_xy[1])
        self.cell_size = float(cell_size_m)
        self.nx = int(round(self.size_x / self.cell_size))
        self.ny = int(round(self.size_y / self.cell_size))
        self.cell_area = self.cell_size * self.cell_size

        # Permanent plastic rut depth >= 0 [m] and stored Bekker yield stress [Pa]
        self.plastic_rut_m = np.zeros((self.nx, self.ny), dtype=np.float64)
        self.max_load_pa = np.zeros((self.nx, self.ny), dtype=np.float64)
        self.last_shear_disp = np.zeros((self.nx, self.ny), dtype=np.float64)

        self.params = self._load_calibrated_profile(
            profile_name, table_dir or CHRONO_TABLE_DIR, allow_uncalibrated_fallback=False
        )

    @staticmethod
    def _load_calibrated_profile(
        profile_name: str,
        table_dir: Path,
        allow_uncalibrated_fallback: bool = False,
    ) -> SoilProfileParams:
        meta_path = table_dir / f"{profile_name}_scm_fit.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            fit = data["bekker_wong_fit"]
            return SoilProfileParams(
                name=profile_name,
                k_phi=float(fit["k_phi"]),
                k_c=float(fit["k_c"]),
                n_exp=float(fit["n_exp"]),
                cohesion_pa=float(fit["cohesion_pa"]),
                phi_deg=float(fit["phi_deg"]),
                janosi_k_m=float(fit["janosi_k_m"]),
                k_elastic=float(fit["k_elastic"]),
                damping_ns_m3=float(fit["damping_ns_m3"]),
                moisture_fraction=float(fit.get("moisture_fraction", 0.1)),
            )
        if not allow_uncalibrated_fallback:
            raise FileNotFoundError(
                f"Calibrated Chrono SCM fit missing at {meta_path}. "
                "Run scripts/build_chrono_soil_tables.py before instantiating DeformableSoilGrid."
            )
        return DEFAULT_SOIL_PROFILES[profile_name]

    def reset(self) -> None:
        self.plastic_rut_m.fill(0.0)
        self.max_load_pa.fill(0.0)
        self.last_shear_disp.fill(0.0)

    def snapshot_state(self) -> Dict[str, np.ndarray]:
        """Deep-copy permanent plastic rut & yield state for fair recipient action branching."""
        return {
            "plastic_rut_m": self.plastic_rut_m.copy(),
            "max_load_pa": self.max_load_pa.copy(),
            "last_shear_disp": self.last_shear_disp.copy(),
        }

    def restore_state(self, snap: Dict[str, np.ndarray]) -> None:
        self.plastic_rut_m[:] = snap["plastic_rut_m"]
        self.max_load_pa[:] = snap["max_load_pa"]
        self.last_shear_disp[:] = snap["last_shear_disp"]

    def contains_xy(self, x: float, y: float) -> bool:
        return (
            self.origin_x <= x < self.origin_x + self.size_x
            and self.origin_y <= y < self.origin_y + self.size_y
        )

    def query_rut_depth(self, x: float, y: float) -> float:
        """Query plastic rut depth at (x, y) using exact floor indexing with half-open grid bounds."""
        ix = math.floor((float(x) - self.origin_x) / self.cell_size)
        iy = math.floor((float(y) - self.origin_y) / self.cell_size)
        if 0 <= ix < self.nx and 0 <= iy < self.ny:
            return float(self.plastic_rut_m[ix, iy])
        return 0.0

    def _overlapping_disk_cells(
        self, cx: float, cy: float, radius_m: float
    ) -> List[Tuple[int, int, float, float, float]]:
        """Return `(ix, iy, dx, dy, cell_overlap_area_m2)` for grid cells overlapping the
        circular footprint disk of `radius_m` at `(cx, cy)`.

        Uses 5x5 subcell quadrature per candidate cell for clipped boundary accuracy,
        normalized to exact `pi * radius_m^2` when the entire disk lies inside the patch.
        """
        r = max(1e-4, float(radius_m))
        if (
            cx + r <= self.origin_x
            or cx - r >= self.origin_x + self.size_x
            or cy + r <= self.origin_y
            or cy - r >= self.origin_y + self.size_y
        ):
            return []

        ix_min = max(0, math.floor((cx - r - self.origin_x) / self.cell_size))
        ix_max = min(self.nx - 1, math.floor((cx + r - self.origin_x) / self.cell_size))
        iy_min = max(0, math.floor((cy - r - self.origin_y) / self.cell_size))
        iy_max = min(self.ny - 1, math.floor((cy + r - self.origin_y) / self.cell_size))
        if ix_min > ix_max or iy_min > iy_max:
            return []

        r2 = r * r
        cs = self.cell_size
        raw_cells: List[Tuple[int, int, float, float, float]] = []
        raw_area_sum = 0.0
        for ix in range(ix_min, ix_max + 1):
            gx = self.origin_x + (ix + 0.5) * cs
            dx = gx - cx
            sub_dx = dx + _SUB_DX_FLAT * cs
            for iy in range(iy_min, iy_max + 1):
                gy = self.origin_y + (iy + 0.5) * cs
                dy = gy - cy
                sub_dy = dy + _SUB_DY_FLAT * cs
                inside = int(np.count_nonzero(sub_dx * sub_dx + sub_dy * sub_dy <= r2))
                if inside > 0:
                    a_cell = inside * _SUB_WEIGHT * self.cell_area
                    raw_cells.append((ix, iy, dx, dy, a_cell))
                    raw_area_sum += a_cell

        if not raw_cells or raw_area_sum <= 0.0:
            return []

        # If disk lies wholly within patch bounds, normalize quadrature sum to exact pi * r^2
        wholly_inside = (
            cx - r >= self.origin_x
            and cx + r <= self.origin_x + self.size_x
            and cy - r >= self.origin_y
            and cy + r <= self.origin_y + self.size_y
        )
        scale = (math.pi * r2 / raw_area_sum) if wholly_inside else 1.0
        return [(ix, iy, dx, dy, a_c * scale) for (ix, iy, dx, dy, a_c) in raw_cells]

    def compute_footprint_wrench(
        self,
        center_xyz: np.ndarray,
        vel_xyz: np.ndarray,
        footprint_radius_m: float,
        footprint_b_m: float,
        dt: float,
        surface_z: float = 0.0,
        update_rut: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Integrate Bekker-Wong normal stress + 3D rut-wall compaction & planar shear over contacting cells.

        Horizontal resistance decomposes into two physical mechanisms:
          1. Planar interfacial bottom shear `f_interfacial`, bounded strictly by the calibrated
             Mohr-Coulomb + Janosi-Hanamoto ceiling `_mohr_coulomb_janosi_stress(...) * eff_cell_area`
             (validated <15% against Chrono 10.0.0 `SCMTerrain` horizontal shear probes).
          2. Normal-to-rut-wall Bekker compaction bulldozing (`f_compaction`) + viscous fluid-mud
             displacement (`f_visc_plow`) acting on a 3D sunken rolling wheel / stepping foot.
        """
        cx, cy, cz = float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2])
        total_sink = float(surface_z) - cz
        if total_sink <= 0.0:
            return np.zeros(3), np.zeros(3), 0.0

        matched_cells = self._overlapping_disk_cells(cx, cy, footprint_radius_m)
        if not matched_cells:
            return np.zeros(3), np.zeros(3), 0.0

        p = self.params
        b_eff = max(0.02, float(footprint_b_m))
        k_eq = (p.k_c / b_eff) + p.k_phi

        vx, vy, vz = float(vel_xyz[0]), float(vel_xyz[1]), float(vel_xyz[2])
        v_tan = math.hypot(vx, vy)
        total_f = np.zeros(3, dtype=np.float64)
        total_t = np.zeros(3, dtype=np.float64)
        patch_area_full = max(1e-6, math.pi * footprint_radius_m * footprint_radius_m)

        for ix, iy, dx, dy, eff_cell_area in matched_cells:
            z_rut_old = float(self.plastic_rut_m[ix, iy])
            y_old = float(self.max_load_pa[ix, iy])
            sigma_n, sigma_tot, z_rut_new, y_new = _step_scm_elastoplastic_cell(
                total_sink=total_sink,
                vz=vz,
                z_rut=z_rut_old,
                sigma_yield=y_old,
                k_eq=k_eq,
                n_exp=p.n_exp,
                k_elastic=p.k_elastic,
                damping_ns_m3=p.damping_ns_m3,
                update_state=update_rut,
            )
            if update_rut:
                self.plastic_rut_m[ix, iy] = z_rut_new
                self.max_load_pa[ix, iy] = y_new

            fz = sigma_tot * eff_cell_area
            fx, fy = 0.0, 0.0
            if sigma_n > 0.0 and v_tan > 1e-5:
                j_disp = float(self.last_shear_disp[ix, iy]) + v_tan * dt
                if update_rut:
                    self.last_shear_disp[ix, iy] = min(j_disp, 0.25)
                sink_ratio = min(1.2, total_sink / max(footprint_radius_m, 0.02))
                area_frac = eff_cell_area / patch_area_full
                f_compaction = (
                    (k_eq * (total_sink ** (p.n_exp + 1.0)) / (p.n_exp + 1.0))
                    * (2.2 * footprint_radius_m * area_frac)
                )
                f_visc_plow = (total_sink * p.damping_ns_m3 * (0.35 + 0.65 * v_tan)) * eff_cell_area
                tau_mc_janosi = float(
                    _mohr_coulomb_janosi_stress(sigma_tot, j_disp, p.cohesion_pa, p.phi_deg, p.janosi_k_m)
                )
                f_mc_ceiling = tau_mc_janosi * eff_cell_area
                janosi_mod = 1.0 - math.exp(-j_disp / max(p.janosi_k_m, 1e-3))
                f_interfacial = min(
                    0.18 * p.cohesion_pa * sink_ratio * eff_cell_area * (0.35 + 0.65 * janosi_mod),
                    f_mc_ceiling,
                )
                f_rolling_rut = (f_compaction + f_visc_plow) * (0.35 + 0.65 * janosi_mod)
                f_tan = min(f_rolling_rut + f_interfacial, f_compaction + f_visc_plow + f_mc_ceiling, 420.0 * area_frac)
                fx = -f_tan * (vx / v_tan)
                fy = -f_tan * (vy / v_tan)

            total_f[0] += fx
            total_f[1] += fy
            total_f[2] += fz
            total_t[0] += dy * fz
            total_t[1] += -dx * fz
            total_t[2] += dx * fy - dy * fx

        return total_f, total_t, total_sink

    def static_sinkage_for_load(self, load_n: float, footprint_radius_m: float, footprint_b_m: float) -> float:
        """Analytic equilibrium sinkage z* under steady normal load F_n [N]."""
        area = math.pi * footprint_radius_m * footprint_radius_m
        sigma = load_n / max(area, 1e-6)
        k_eq = (self.params.k_c / max(0.02, footprint_b_m)) + self.params.k_phi
        return float((sigma / k_eq) ** (1.0 / self.params.n_exp))

    def run_plate_step_unloading_protocol(
        self,
        footprint_radius_m: float,
        footprint_b_m: float,
        load_n: float = 400.0,
        dt: float = 0.0002,
        unload_rail_damping_ns_m: float = 35.0,
    ) -> Dict[str, float]:
        """Run the exact 0 -> load_n -> 0 N plate loading & step-unloading protocol
        matching `chrono10_scm_probe.cpp` at `dt <= 1.0 ms` (`0.2 ms` default) on this
        `DeformableSoilGrid` instance using `_step_scm_elastoplastic_cell`."""
        dt = float(dt)
        if not (0.0 < dt <= 0.001):
            raise ValueError(f"Unloading audit protocol requires 0 < dt <= 0.001 s (got dt={dt})")

        self.reset()
        cx = self.origin_x + 0.5 * self.size_x
        cy = self.origin_y + 0.5 * self.size_y
        area_geom = math.pi * footprint_radius_m * footprint_radius_m
        plate_mass_kg = max(1.5, 500.0 * area_geom)
        c_soil = area_geom * self.params.damping_ns_m3
        c_ramp_crit = max(
            80.0,
            2.4 * math.sqrt(plate_mass_kg * area_geom * self.params.k_elastic) - 0.8 * c_soil,
        )

        ramp_s = 0.64
        hold_s = 9.36
        unload_s = 0.70
        n_ramp_steps = int(round(ramp_s / dt))
        n_load_steps = int(round((ramp_s + hold_s) / dt))
        n_unload_steps = int(round(unload_s / dt))

        z_pos = 0.0001
        vz = 0.0
        z_peak_m = 0.0
        peak_vz_mps = 0.0
        peak_fz_n = 0.0
        unload_trace: List[Tuple[float, float]] = []

        p = self.params
        b_eff = max(0.02, float(footprint_b_m))
        k_eq = (p.k_c / b_eff) + p.k_phi
        z_rut = 0.0
        sigma_yield = 0.0

        for s in range(n_load_steps + n_unload_steps):
            if s < n_load_steps:
                u = min(1.0, float(s + 1) / float(max(1, n_ramp_steps)))
                ramp = 0.5 * (1.0 - math.cos(math.pi * u))
                f_ext_z = -ramp * load_n
                c_rail = c_ramp_crit if s < n_ramp_steps else unload_rail_damping_ns_m
            else:
                u_rel = (s - n_load_steps) * dt
                f_ext_z = 35.0 if u_rel > 0.26 else 0.0
                c_rail = unload_rail_damping_ns_m

            total_sink = -z_pos
            _, sigma_tot, z_rut, sigma_yield = _step_scm_elastoplastic_cell(
                total_sink=total_sink,
                vz=vz,
                z_rut=z_rut,
                sigma_yield=sigma_yield,
                k_eq=k_eq,
                n_exp=p.n_exp,
                k_elastic=p.k_elastic,
                damping_ns_m3=p.damping_ns_m3,
                update_state=True,
            )
            fz_soil = sigma_tot * area_geom

            vz = (vz + (dt / plate_mass_kg) * (f_ext_z + fz_soil)) / (1.0 + (dt * c_rail) / plate_mass_kg)
            z_pos += vz * dt
            t_now = (s + 1) * dt
            sink_m = max(0.0, -z_pos)

            if s == n_load_steps - 1:
                z_peak_m = sink_m
                peak_vz_mps = vz
                peak_fz_n = fz_soil
                unload_trace.append((t_now, z_peak_m))
            elif s >= n_load_steps:
                unload_trace.append((t_now, sink_m))

        # Verify quasistatic convergence & force balance before reporting static sinkage
        force_rel_imb = abs(peak_fz_n - load_n) / max(load_n, 1.0)
        if abs(peak_vz_mps) > 2.0e-3 or force_rel_imb > 0.02:
            raise RuntimeError(
                f"Surrogate plate did not converge at load={load_n} N (vz={peak_vz_mps:.5f} m/s, "
                f"force_imb={force_rel_imb:.4f})."
            )

        # Persist the exact integrated plastic rut & yield state onto overlapping center cells
        for ix, iy, _, _, _ in self._overlapping_disk_cells(cx, cy, footprint_radius_m):
            self.plastic_rut_m[ix, iy] = z_rut
            self.max_load_pa[ix, iy] = sigma_yield

        t_unload = n_load_steps * dt
        z_min_after = min((kv[1] for kv in unload_trace if kv[0] <= t_unload + 0.23), default=z_peak_m)
        rebound_span = max(0.0, z_peak_m - z_min_after)
        target_z = z_peak_m - (1.0 - math.exp(-1.0)) * rebound_span
        tau_ms = 0.0
        if rebound_span > 1e-6:
            for k in range(1, len(unload_trace)):
                t0, z0 = unload_trace[k - 1]
                t1, z1 = unload_trace[k]
                if t1 >= t_unload and z1 <= target_z:
                    frac = max(0.0, min(1.0, (z0 - target_z) / (z0 - z1))) if z0 > z1 else 1.0
                    tau_ms = ((t0 + frac * (t1 - t0)) - t_unload) * 1000.0
                    break

        return {
            "surrogate_sinkage_m": float(z_peak_m),
            "surrogate_rut_retained_m": float(z_rut),
            "surrogate_recovery_tau_ms": float(tau_ms),
            "peak_vz_mps": float(peak_vz_mps),
            "unload_sampling_dt_ms": round(dt * 1000.0, 4),
        }

    def run_plate_shear_traction_protocol(
        self,
        footprint_radius_m: float,
        footprint_b_m: float,
        load_n: float = 400.0,
        shear_speed_mps: float = 0.05,
        settle_s: float = 1.60,
        shear_s: float = 1.60,
        dt: float = 0.0005,
    ) -> Dict[str, float]:
        """Run planar circular-plate normal settle (`load_n`) + constant-rate horizontal shear
        (`shear_speed_mps`) matching `chrono10_scm_probe --shear` (`SCMTerrain.cpp:1468-1489`
        Mohr-Coulomb + Janosi-Hanamoto tangential traction `tau = (c + sigma*tan(phi))*(1 - exp(-j/K))`)."""
        p = self.params
        b_eff = max(0.02, float(footprint_b_m))
        k_eq = (p.k_c / b_eff) + p.k_phi

        # Fine local SCM grid matching Chrono probe nodal resolution for exact translating-disk quadrature
        ds = max(0.008, min(0.020, 0.25 * float(footprint_radius_m)))
        span = 2.0 * float(footprint_radius_m) + float(shear_speed_mps * shear_s) + 6.0 * ds
        nx_loc = int(math.ceil(span / ds))
        ny_loc = int(math.ceil((2.0 * float(footprint_radius_m) + 6.0 * ds) / ds))
        cell_a = ds * ds
        xs = (np.arange(nx_loc, dtype=np.float64) - nx_loc * 0.35) * ds
        ys = (np.arange(ny_loc, dtype=np.float64) - (ny_loc - 1) * 0.5) * ds
        gx, gy = np.meshgrid(xs, ys, indexing="ij")

        z_rut_g = np.zeros((nx_loc, ny_loc), dtype=np.float64)
        y_yield_g = np.zeros((nx_loc, ny_loc), dtype=np.float64)
        kshear_g = np.zeros((nx_loc, ny_loc), dtype=np.float64)

        area_geom = math.pi * footprint_radius_m * footprint_radius_m
        plate_mass_kg = max(1.5, 500.0 * area_geom)
        c_soil = area_geom * p.damping_ns_m3
        c_rail = max(80.0, 2.4 * math.sqrt(plate_mass_kg * area_geom * p.k_elastic) - 0.8 * c_soil)

        n_settle = int(round(settle_s / dt))
        n_shear = int(round(shear_s / dt))
        n_ramp = int(round(0.50 / dt))
        r2 = float(footprint_radius_m * footprint_radius_m)

        z_pos = 0.0001
        vz = 0.0
        x_pos = 0.0
        plateau_fx: List[float] = []

        for s in range(n_settle + n_shear):
            if s < n_settle:
                u = min(1.0, float(s + 1) / float(max(1, n_ramp)))
                ramp = 0.5 * (1.0 - math.cos(math.pi * u))
                f_ext_z = -ramp * load_n
                vx_now = 0.0
            else:
                f_ext_z = -load_n
                u_sh = min(1.0, float(s - n_settle + 1) / float(max(1, int(round(0.10 / dt)))))
                vx_now = shear_speed_mps * u_sh
                x_pos += vx_now * dt

            mask = ((gx - x_pos) ** 2 + gy ** 2) <= r2
            total_sink = max(0.0, -z_pos)
            fz_sum = 0.0
            fx_sum = 0.0
            if total_sink > 0.0 and np.any(mask):
                n_in = int(np.count_nonzero(mask))
                w_area = area_geom / float(n_in)
                zr_sub = z_rut_g[mask]
                yy_sub = y_yield_g[mask]
                sig_trial = p.k_elastic * (total_sink - zr_sub)
                active = sig_trial > 0.0
                if np.any(active):
                    sig_n = np.where(
                        sig_trial > yy_sub,
                        k_eq * (total_sink ** p.n_exp),
                        sig_trial,
                    )
                    sig_n = np.where(active, sig_n, 0.0)
                    new_yy = np.where(sig_trial > yy_sub, sig_n, yy_sub)
                    new_zr = np.where(
                        sig_trial > yy_sub,
                        np.maximum(0.0, total_sink - sig_n / p.k_elastic),
                        zr_sub,
                    )
                    z_rut_g[mask] = np.where(active, new_zr, zr_sub)
                    y_yield_g[mask] = np.where(active, new_yy, yy_sub)

                    ks_sub = kshear_g[mask]
                    if vx_now > 1e-6:
                        ks_sub = np.where(active, ks_sub + vx_now * dt, ks_sub)
                        kshear_g[mask] = ks_sub

                    sig_tot = np.where(active, sig_n - vz * p.damping_ns_m3, 0.0)
                    fz_sum = float(np.sum(sig_tot) * w_area)
                    if vx_now > 1e-6:
                        tau = np.where(
                            active,
                            _mohr_coulomb_janosi_stress(
                                sig_tot, ks_sub, p.cohesion_pa, p.phi_deg, p.janosi_k_m
                            ),
                            0.0,
                        )
                        fx_sum = float(np.sum(tau) * w_area)

            c_eff = c_rail if s < n_ramp else 80.0
            vz = (vz + (dt / plate_mass_kg) * (f_ext_z + fz_sum)) / (1.0 + (dt * c_eff) / plate_mass_kg)
            z_pos += vz * dt
            if s >= n_settle + int(round(0.65 * shear_s / dt)):
                plateau_fx.append(fx_sum)
        _ = cell_a
        return {
            "surrogate_shear_400n_n": float(np.mean(plateau_fx)) if plateau_fx else 0.0,
            "surrogate_shear_sinkage_m": float(max(0.0, -z_pos)),
        }


# ---------------------------------------------------------------------------
# Regime 3: Tracked Ballasted Sliding Tote (3 / 8 / 15 kg, +-5 cm lateral CoM)
# ---------------------------------------------------------------------------

@dataclass
class BallastedToteSpec:
    """Visually identical sliding tote with configurable ballast mass and lateral CoM.

    Composite rigid body of:
      - Outer rectangular shell (`shell_m = 1.5 kg`, size `(lx, ly, lz)`, centered at `(0, 0, 0)`)
      - Internal steel ballast block (`ballast_m = mass_kg - 1.5 kg`, size `(0.16, 0.14, 0.08)`,
        centered at `(0, y_b, z_b = -0.08)`)
    Derives exact composite CoM `(0, y_com, z_com)` and full 6-component inertia tensor
    `(Ixx, Iyy, Izz, Ixy, Ixz, Iyz)` about that CoM, rejecting physically infeasible offsets.
    """

    mass_kg: float = 8.0
    lateral_com_offset_m: float = 0.0
    base_mu: float = 0.45
    size_xyz_m: Tuple[float, float, float] = (0.52, 0.38, 0.32)

    def _composite_geometry(self) -> Tuple[float, float, float, float, float, Tuple[float, float, float]]:
        lx, ly, lz = (float(v) for v in self.size_xyz_m)
        shell_m = 1.5
        if self.mass_kg <= shell_m + 0.1:
            raise ValueError(f"BallastedToteSpec mass_kg={self.mass_kg} must exceed shell mass {shell_m} kg.")
        ballast_m = float(self.mass_kg) - shell_m
        bx, by, bz = 0.16, 0.14, 0.08
        z_b = -0.08
        max_yb = 0.5 * (ly - by) - 0.005  # 0.115 m physical interior wall clearance
        y_com = float(self.lateral_com_offset_m)
        y_b = y_com * float(self.mass_kg) / ballast_m
        if abs(y_b) > max_yb + 1e-9:
            raise ValueError(
                f"Infeasible lateral_com_offset_m={y_com:.4f} m for mass_kg={self.mass_kg:.2f} kg: "
                f"requires internal ballast offset y_b={y_b:.4f} m exceeding interior clearance +- {max_yb:.4f} m."
            )
        z_com = (ballast_m * z_b) / float(self.mass_kg)
        return shell_m, ballast_m, y_b, z_b, z_com, (bx, by, bz)

    def com_offset_xyz(self) -> Tuple[float, float, float]:
        """Exact composite center of mass `(0.0, y_com, z_com)` in body frame."""
        _, _, _, _, z_com, _ = self._composite_geometry()
        return (0.0, float(self.lateral_com_offset_m), float(z_com))

    def fullinertia_about_com(self) -> Tuple[float, float, float, float, float, float]:
        """Exact 6-component inertia tensor `(Ixx, Iyy, Izz, Ixy, Ixz, Iyz)` about `com_offset_xyz()`."""
        lx, ly, lz = (float(v) for v in self.size_xyz_m)
        shell_m, ballast_m, y_b, z_b, z_com, (bx, by, bz) = self._composite_geometry()
        y_com = float(self.lateral_com_offset_m)

        # Shell centered at (0, 0, 0) -> offset from CoM is (0, -y_com, -z_com)
        dy_s, dz_s = -y_com, -z_com
        ixx_s = shell_m * (ly * ly + lz * lz) / 12.0 + shell_m * (dy_s * dy_s + dz_s * dz_s)
        iyy_s = shell_m * (lx * lx + lz * lz) / 12.0 + shell_m * (dz_s * dz_s)
        izz_s = shell_m * (lx * lx + ly * ly) / 12.0 + shell_m * (dy_s * dy_s)
        iyz_s = -shell_m * dy_s * dz_s

        # Ballast centered at (0, y_b, z_b) -> offset from CoM is (0, y_b - y_com, z_b - z_com)
        dy_b, dz_b = y_b - y_com, z_b - z_com
        ixx_b = ballast_m * (by * by + bz * bz) / 12.0 + ballast_m * (dy_b * dy_b + dz_b * dz_b)
        iyy_b = ballast_m * (bx * bx + bz * bz) / 12.0 + ballast_m * (dz_b * dz_b)
        izz_b = ballast_m * (bx * bx + by * by) / 12.0 + ballast_m * (dy_b * dy_b)
        iyz_b = -ballast_m * dy_b * dz_b

        return (
            float(ixx_s + ixx_b),
            float(iyy_s + iyy_b),
            float(izz_s + izz_b),
            0.0,
            0.0,
            float(iyz_s + iyz_b),
        )

    def inertia_diagonal_about_com(self) -> Tuple[float, float, float]:
        ixx, iyy, izz, _, _, _ = self.fullinertia_about_com()
        return (ixx, iyy, izz)


# ---------------------------------------------------------------------------
# Weather-Physics & 3D WindFieldManager + Clutter Density Aerodynamics
# ---------------------------------------------------------------------------

@dataclass
class StaticWindShadowBox:
    """Axis-aligned occluder/wall generating a leeward wind shadow."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    height_m: float


@dataclass
class ClutterObjectState:
    obj_id: str
    clutter_class: str
    mass_kg: float
    drag_coeff_cd: float
    frontal_area_m2: float
    mu_ground: float
    pos_xyz: np.ndarray
    vel_xyz: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    is_metameric_pair: bool = False


class WindFieldManager:
    """200 Hz 3D wind field generator with steady + sinusoidal gust + leeward walls."""

    def __init__(
        self,
        base_speed_mps: float = 0.0,
        wind_dir_xy: Tuple[float, float] = (1.0, 0.25),
        gust_amp_ratio: float = 0.30,
        gust_period_s: float = 2.5,
        air_density: float = 1.225,
        shadow_boxes: Optional[List[StaticWindShadowBox]] = None,
    ):
        self.base_speed_mps = float(base_speed_mps)
        d = np.array([wind_dir_xy[0], wind_dir_xy[1], 0.0], dtype=np.float64)
        norm = np.linalg.norm(d)
        self.wind_unit = d / norm if norm > 1e-6 else np.array([1.0, 0.0, 0.0])
        self.gust_amp_ratio = float(gust_amp_ratio)
        self.gust_period_s = float(gust_period_s)
        self.air_density = float(air_density)
        self.shadow_boxes = shadow_boxes or []

    def leeward_attenuation(self, pos_xyz: np.ndarray) -> float:
        """Compute [0.08, 1.0] wind attenuation factor via exact 2D slab segment-AABB intersection
        along the upwind ray `[pos_xy, pos_xy - wind_unit_xy * shadow_len]`."""
        x, y, z = float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2])
        dx, dy = -float(self.wind_unit[0]), -float(self.wind_unit[1])
        atten = 1.0
        for box in self.shadow_boxes:
            if z > box.height_m * 1.1:
                continue
            shadow_len = 4.0 * box.height_m
            if shadow_len <= 1e-6:
                continue
            tmin = 0.0
            tmax = shadow_len
            hit = True
            for orig, d_ax, bmin, bmax in (
                (x, dx, box.x_min, box.x_max),
                (y, dy, box.y_min, box.y_max),
            ):
                if d_ax == 0.0:
                    if orig < bmin or orig > bmax:
                        hit = False
                        break
                else:
                    inv_d = 1.0 / d_ax
                    t1 = (bmin - orig) * inv_d
                    t2 = (bmax - orig) * inv_d
                    if t1 > t2:
                        t1, t2 = t2, t1
                    tmin = max(tmin, t1)
                    tmax = min(tmax, t2)
                    if tmin > tmax:
                        hit = False
                        break
            if hit and 0.0 <= tmin <= shadow_len:
                frac = tmin / shadow_len
                atten = min(atten, 0.08 + 0.25 * frac)
        return atten

    def sample_wind_velocity(self, pos_xyz: np.ndarray, sim_time_s: float) -> np.ndarray:
        if self.base_speed_mps <= 1e-6:
            return np.zeros(3, dtype=np.float64)
        phase = 2.0 * math.pi * sim_time_s / max(self.gust_period_s, 0.1)
        gust = 1.0 + self.gust_amp_ratio * math.sin(phase) + 0.12 * math.sin(2.3 * phase + 0.7)
        speed = max(0.0, self.base_speed_mps * gust * self.leeward_attenuation(pos_xyz))
        return self.wind_unit * speed

    def compute_drag_force(
        self,
        pos_xyz: np.ndarray,
        vel_xyz: np.ndarray,
        drag_coeff_cd: float,
        frontal_area_m2: float,
        sim_time_s: float,
    ) -> np.ndarray:
        """F_drag = 0.5 * rho * C_d * A * ||v_rel|| * v_rel."""
        v_wind = self.sample_wind_velocity(pos_xyz, sim_time_s)
        v_rel = v_wind - vel_xyz
        speed_rel = float(np.linalg.norm(v_rel))
        if speed_rel <= 1e-8:
            return np.zeros(3, dtype=np.float64)
        return 0.5 * self.air_density * drag_coeff_cd * frontal_area_m2 * speed_rel * v_rel

    def step_clutter_objects(
        self,
        objects: List[ClutterObjectState],
        sim_time_s: float,
        dt: float,
        g: float = 9.81,
    ) -> None:
        """Advance rigid clutter states on flat/local ground under aerodynamic drag + Coulomb friction."""
        for obj in objects:
            f_drag = self.compute_drag_force(
                obj.pos_xyz, obj.vel_xyz, obj.drag_coeff_cd, obj.frontal_area_m2, sim_time_s
            )
            f_horiz = f_drag[:2]
            f_horiz_norm = float(np.linalg.norm(f_horiz))
            f_static_max = obj.mu_ground * obj.mass_kg * g
            v_horiz = obj.vel_xyz[:2]
            v_norm = float(np.linalg.norm(v_horiz))

            if v_norm < 1e-4:
                if f_horiz_norm > f_static_max:
                    f_net = f_horiz * (1.0 - f_static_max / f_horiz_norm)
                else:
                    f_net = np.zeros(2)
            else:
                f_fric = -f_static_max * (v_horiz / v_norm)
                f_net = f_horiz + f_fric

            acc = f_net / max(obj.mass_kg, 1e-4)
            new_v = v_horiz + acc * dt
            if v_norm > 1e-4 and np.dot(new_v, v_horiz) < 0.0 and f_horiz_norm <= f_static_max:
                new_v = np.zeros(2)

            obj.vel_xyz[:2] = new_v
            obj.pos_xyz[:2] += new_v * dt
