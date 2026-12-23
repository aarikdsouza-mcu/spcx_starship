"""Starship V3 (Block 3) upper-stage configuration — strictly SI (m, kg, s, rad, N)."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

G0 = 9.80665

# Read-only reference telemetry (Flight 16, Dec 21-22, 2026) — NEVER fed to guidance.
FLIGHT_16_SHIP_REF = {
    "vehicle": "Ship 43 (Block 3 / V3)",
    "booster": "Booster 23 (Block 3 / V3)",
    "payload_count_starlink_v3": 24,
    "perigee_km": 264.0,
    "apogee_km": 275.0,
    "inclination_deg": 30.5,
    "orbit_duration_hours": 22.5,
    "pad_lat_deg": 25.997,
    "pad_lon_deg": -97.157,
}


@dataclass(frozen=True)
class FlapSpec:
    name: str
    axial_z_m: float          # Measured from Ship nozzle exit plane (+Z noseward)
    radial_y_m: float         # Lateral offset from centerline (+Y = left/port)
    area_m2: float
    cp_offset_m: float        # Hinge-to-aero-center lever arm
    max_hinge_torque_nm: float
    max_deflect_rad: float = math.radians(85.0)


@dataclass(frozen=True)
class VehicleV3ShipConfig:
    # Outer mold line (Block 3)
    height_m: float = 52.1
    diameter_m: float = 9.0
    radius_m: float = 4.5
    nosecone_height_m: float = 16.5        # Ogee/ellipsoid nose section estimate
    barrel_height_m: float = 35.6

    # Mass budget (kg)
    dry_mass_kg: float = 100_000.0         # ESTIMATE — SpaceX has not published V3 dry mass
    payload_mass_kg: float = 41_000.0      # ESTIMATE — 24 x Starlink V3 (~1.7 t ea.)
    prop_main_cap_kg: float = 1_565_000.0  # Main tanks (~1,600 t total V3 propellant)
    prop_header_lox_kg: float = 27_300.0   # Landing header LOX (3.6:1 O/F estimate)
    prop_header_ch4_kg: float = 7_700.0    # Landing header CH4
    of_ratio: float = 3.6                  # Subcooled LOX / LCH4 mass ratio

    # Subcooled densities (kg/m^3)
    rho_lox_kg_m3: float = 1_230.0
    rho_ch4_kg_m3: float = 450.0

    # Propulsion — 3 x SL Raptor 3 + 3 x RVac (Raptor 3)
    n_sl_engines: int = 3
    n_rvac_engines: int = 3
    thrust_sl_each_n: float = 2_452_000.0     # 250 tf sea-level
    thrust_rvac_each_n: float = 2_697_000.0   # 275 tf vacuum
    isp_sl_sea_level_s: float = 327.0
    isp_sl_vac_s: float = 350.0
    isp_rvac_vac_s: float = 380.0
    min_throttle: float = 0.25
    max_gimbal_rad: float = math.radians(15.0)
    chamber_tau_s: float = 0.04
    sl_ring_radius_m: float = 1.45
    rvac_ring_radius_m: float = 3.05

    # Internal tank geometry (measured upward from Ship base z = 0)
    lox_tank_bot_z_m: float = 4.2
    lox_tank_height_m: float = 16.0
    ch4_tank_bot_z_m: float = 20.6
    ch4_tank_height_m: float = 13.0
    lox_inlet_offset_m: float = 0.85       # Downcomer/sump radial offset from axis
    ch4_inlet_offset_m: float = 0.85

    # Attitude control & aero surfaces
    tps_belly_offset_m: float = 4.5        # Windward TPS belly radius offset (belly faces -X_b; +X_b = leeward normal)
    hot_gas_rcs_prop_kg: float = 2_500.0   # ESTIMATE — orbital/entry attitude margin
    flaps: tuple[FlapSpec, ...] = field(default_factory=lambda: (
        FlapSpec("fwd_left",  43.0, +4.9, 19.5, 1.4, 3.2e6),
        FlapSpec("fwd_right", 43.0, -4.9, 19.5, 1.4, 3.2e6),
        FlapSpec("aft_left",   8.5, +5.4, 32.0, 1.9, 6.5e6),
        FlapSpec("aft_right",  8.5, -5.4, 32.0, 1.9, 6.5e6),
    ))

    # Nominal orbital landing divert corridors (downrange deg / crossrange km)
    corridor_early_hawaii_km: float = 1_800.0
    corridor_mid_chile_km: float = 2_100.0
    corridor_final_hawaii_km: float = 1_200.0

    # Gulf of Mexico offshore divert target (Starbase Pad 2 ENU frame, m)
    divert_offshore_xy_m: tuple[float, float] = (35_000.0, 0.0)

    @property
    def prop_total_cap_kg(self) -> float:
        return self.prop_main_cap_kg + self.prop_header_lox_kg + self.prop_header_ch4_kg

    @property
    def gross_mass_kg(self) -> float:
        return self.dry_mass_kg + self.payload_mass_kg + self.prop_total_cap_kg

    @property
    def max_thrust_vac_n(self) -> float:
        return (
            self.n_sl_engines * self.thrust_sl_each_n
            + self.n_rvac_engines * self.thrust_rvac_each_n
        )

    @property
    def ref_area_m2(self) -> float:
        return math.pi * self.radius_m ** 2

    @property
    def belly_area_m2(self) -> float:
        return 0.85 * self.diameter_m * self.barrel_height_m + 0.55 * self.diameter_m * self.nosecone_height_m


SHIP_V3 = VehicleV3ShipConfig()
