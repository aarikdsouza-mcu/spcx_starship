"""1:1 SI vehicle configuration for Super Heavy V3 (Block 3).

Coordinate frame convention (body frame):
    +Z points noseward along the booster axis.
    z = 0.0 m is the nozzle exit plane.
    All values are strict SI: m, kg, s, N, Pa, K, rad.

Propulsion & TVC architecture:
    - 33 = 3 center (0..2) + 10 middle (3..12) + 20 outer (13..32).
    - Staging: 33 -> 15 -> 5 -> 3.
      cluster_15 adds two opposing outer bells (13 at 9 deg, 23 at 189 deg)
      for an exact (0, 0) thrust centroid.
    - TVC: ONLY the 13 inner engines (0..12) gimbal up to 15 deg.
      The 20 outer engines (13..32) are fixed axial (no TVC).
"""

from __future__ import annotations

from dataclasses import dataclass
import math


G0: float = 9.80665
P0_PA: float = 101_325.0


def _build_engine_layout() -> tuple[tuple[float, float], ...]:
    """Generate 3-10-20 staggered concentric Raptor 3 coordinates (m) in body XY."""
    coords: list[tuple[float, float]] = []

    # Indices 0..2: center trio (3 engines, 120 deg spacing) -- TVC
    for k in range(3):
        ang = math.radians(120.0 * k)
        coords.append((1.05 * math.cos(ang), 1.05 * math.sin(ang)))

    # Indices 3..12: middle ring (10 engines, 36 deg spacing) -- TVC
    for k in range(10):
        ang = math.radians(36.0 * k)
        coords.append((2.50 * math.cos(ang), 2.50 * math.sin(ang)))

    # Indices 13..32: outer ring (20 engines, 18 deg spacing, staggered +9 deg) -- FIXED
    # 1.30 m bells on r=4.35 m clear neighbors by ~6.1 cm and overhang hull ~0.50 m.
    for k in range(20):
        ang = math.radians(9.0 + 18.0 * k)
        coords.append((4.35 * math.cos(ang), 4.35 * math.sin(ang)))

    return tuple(coords)


@dataclass(frozen=True)
class VehicleV3Booster:
    # Geometry (m)
    diameter_m: float = 9.0
    radius_m: float = 4.5
    height_m: float = 72.3
    z_nozzle_exit_m: float = 0.0
    z_gimbal_m: float = 2.0
    z_lox_bot_m: float = 2.8
    z_lox_top_m: float = 40.4
    z_ch4_bot_m: float = 40.4
    z_ch4_top_m: float = 69.0
    z_truss_top_m: float = 72.3
    z_fin_m: float = 62.5
    z_catch_point_m: float = 62.0
    catch_pin_radius_m: float = 0.45
    grid_fin_angles_deg: tuple[float, ...] = (0.0, 90.0, 270.0)
    catch_fin_angles_deg: tuple[float, ...] = (90.0, 270.0)

    # Mass & tank properties (kg, kg/m^3)
    dry_mass_kg: float = 250_000.0
    dry_com_z_m: float = 26.0
    full_prop_mass_kg: float = 3_650_000.0
    landing_reserve_prop_kg: float = 50_000.0
    upper_stage_stack_mass_kg: float = 1_800_000.0
    of_mass_ratio: float = 3.6
    lox_density_kg_m3: float = 1_210.0
    ch4_density_kg_m3: float = 450.0

    # Engine sizing (Raptor 3 sea-level nozzle, 1:1 SI)
    nozzle_exit_diam_m: float = 1.30
    engine_dry_mass_kg: float = 1_525.0
    thrust_per_eng_sl_n: float = 2_452_000.0
    isp_sl_s: float = 330.0
    # Note: at 0.40 floor, 3 engines produce 2.9424 MN (TWR 1.0001 @ 300 t, 1.20 @ 250 t dry).
    # 0.30 enables clean 3-engine hover/descent (TWR_min = 0.75 @ 300 t, 0.90 @ 250 t dry).
    min_throttle: float = 0.30
    valve_delay_s: float = 0.054
    chamber_lag_s: float = 0.079
    tvc_max_rad: float = math.radians(15.0)
    tvc_slew_rad_s: float = math.radians(30.0)

    # Structural & operational limits
    max_entry_g: float = 4.5
    max_ascent_g: float = 3.5
    max_q_pa: float = 40_000.0

    # 1:1 Pad 2 tower catch geometry (m)
    tower_rail_top_z_m: float = 110.0
    tower_rail_gap_m: float = 10.60
    catch_corridor_radius_m: float = 2.75
    divert_pad_xy_m: tuple[float, float] = (360.0, 0.0)

    # Engine coordinates, TVC masks, & 33 -> 15 -> 5 -> 3 staging
    engine_xy_m: tuple[tuple[float, float], ...] = _build_engine_layout()
    tvc_indices: tuple[int, ...] = tuple(range(13))       # 3 center + 10 middle (gimbaled)
    fixed_indices: tuple[int, ...] = tuple(range(13, 33)) # 20 outer ring (fixed axial)

    cluster_33: tuple[int, ...] = tuple(range(33))
    cluster_15: tuple[int, ...] = tuple(range(13)) + (13, 23)  # 13 TVC + 2 opposing outer
    cluster_5: tuple[int, ...] = (0, 1, 2, 3, 8)               # 3 center + 2 opposing mid
    cluster_3: tuple[int, ...] = (0, 1, 2)                     # 3 center bells

    # Engine-out fallbacks (center engine 0 unavailable)
    cluster_14_eo: tuple[int, ...] = tuple(range(1, 13)) + (13, 23)
    cluster_4_eo: tuple[int, ...] = (1, 2, 3, 8)
    cluster_2_eo: tuple[int, ...] = (1, 2)

    @property
    def ref_area_m2(self) -> float:
        return math.pi * self.radius_m * self.radius_m

    @property
    def nozzle_exit_area_m2(self) -> float:
        r = 0.5 * self.nozzle_exit_diam_m
        return math.pi * r * r

    @property
    def mdot_per_eng_max_kg_s(self) -> float:
        return self.thrust_per_eng_sl_n / (self.isp_sl_s * G0)

    @property
    def thrust_per_eng_vac_n(self) -> float:
        return self.thrust_per_eng_sl_n + self.nozzle_exit_area_m2 * P0_PA

    @property
    def isp_vac_s(self) -> float:
        return self.thrust_per_eng_vac_n / (self.mdot_per_eng_max_kg_s * G0)

    @property
    def lox_full_mass_kg(self) -> float:
        return self.full_prop_mass_kg * (self.of_mass_ratio / (1.0 + self.of_mass_ratio))

    @property
    def ch4_full_mass_kg(self) -> float:
        return self.full_prop_mass_kg / (1.0 + self.of_mass_ratio)

    @property
    def hover_catch_target_z_m(self) -> float:
        return self.tower_rail_top_z_m + self.catch_pin_radius_m

    @property
    def tvc_moment_arm_m(self) -> float:
        return self.dry_com_z_m - self.z_gimbal_m

    def cluster_centroid_xy_m(self, indices: tuple[int, ...]) -> tuple[float, float]:
        n = len(indices)
        cx = sum(self.engine_xy_m[i][0] for i in indices) / n
        cy = sum(self.engine_xy_m[i][1] for i in indices) / n
        return cx, cy

    def cluster_tvc_split(self, indices: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        tvc_set = set(self.tvc_indices)
        gimbaled = tuple(i for i in indices if i in tvc_set)
        fixed = tuple(i for i in indices if i not in tvc_set)
        return gimbaled, fixed

    def cluster_tvc_fraction(self, indices: tuple[int, ...]) -> float:
        gimbaled, _ = self.cluster_tvc_split(indices)
        return len(gimbaled) / len(indices)

    def cluster_max_net_tvc_rad(self, indices: tuple[int, ...]) -> float:
        """Maximum net thrust vector deflection assuming equal throttle across active engines."""
        gimbaled, fixed = self.cluster_tvc_split(indices)
        n_g, n_f = len(gimbaled), len(fixed)
        lat = n_g * math.sin(self.tvc_max_rad)
        axi = n_f + n_g * math.cos(self.tvc_max_rad)
        return math.atan2(lat, axi)

    def cluster_thrust_bounds_sl_n(self, count: int) -> tuple[float, float]:
        t_max = count * self.thrust_per_eng_sl_n
        return self.min_throttle * t_max, t_max


VEHICLE = VehicleV3Booster()
