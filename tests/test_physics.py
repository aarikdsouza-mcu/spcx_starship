"""Milestone 1 sanity checks for ISA 1976 and the 1:1 V3 33-15-5-3 booster config."""

from __future__ import annotations

import math
import unittest

from configs.vehicle_v3_booster import G0, P0_PA, VEHICLE
from physics.atmosphere import _LAYERS, gravity, isa_1976, isa_from_geopotential


class TestAtmosphereISA1976(unittest.TestCase):
    def test_sea_level(self) -> None:
        s = isa_1976(0.0)
        self.assertAlmostEqual(s.temperature_k, 288.15, places=6)
        self.assertAlmostEqual(s.pressure_pa, 101_325.0, places=3)
        self.assertAlmostEqual(s.density_kg_m3, 1.225, places=4)
        self.assertAlmostEqual(s.speed_of_sound_m_s, 340.294, places=2)
        self.assertAlmostEqual(s.viscosity_pa_s, 1.7894e-5, places=8)

    def test_standard_layer_checkpoints(self) -> None:
        checks = (
            (11_000.0, 216.65,  22_632.1),
            (20_000.0, 216.65,   5_474.9),
            (32_000.0, 228.65,     868.02),
            (47_000.0, 270.65,     110.91),
            (51_000.0, 270.65,      66.94),
            (71_000.0, 214.65,       3.956),
            (84_852.0, 186.946,      0.3734),
        )
        for h_m, t_exp, p_exp in checks:
            s = isa_from_geopotential(h_m)
            self.assertAlmostEqual(s.temperature_k, t_exp, places=3)
            self.assertLess(abs(s.pressure_pa - p_exp) / p_exp, 5e-4)

    def test_layer_continuity_and_monotonicity(self) -> None:
        for hb, _, _ in _LAYERS[1:]:
            below = isa_from_geopotential(hb - 1e-4)
            above = isa_from_geopotential(hb + 1e-4)
            self.assertAlmostEqual(below.temperature_k, above.temperature_k, places=4)
            self.assertAlmostEqual(below.pressure_pa, above.pressure_pa, delta=1e-2 * above.pressure_pa)

        prev = isa_1976(0.0)
        for alt_m in range(1_000, 100_001, 2_000):
            cur = isa_1976(float(alt_m))
            self.assertGreater(cur.temperature_k, 0.0)
            self.assertGreater(cur.density_kg_m3, 0.0)
            self.assertLess(cur.pressure_pa, prev.pressure_pa)
            self.assertLess(cur.density_kg_m3, prev.density_kg_m3)
            prev = cur

    def test_gravity_drop(self) -> None:
        self.assertAlmostEqual(gravity(0.0), G0, places=9)
        self.assertAlmostEqual(gravity(70_000.0), 9.5947, places=3)


class TestVehicleV3BoosterConfig(unittest.TestCase):
    def test_cluster_counts_and_symmetry(self) -> None:
        self.assertEqual(len(VEHICLE.engine_xy_m), 33)
        expected = ((VEHICLE.cluster_33, 33), (VEHICLE.cluster_15, 15), (VEHICLE.cluster_5, 5), (VEHICLE.cluster_3, 3))
        for idx_group, count in expected:
            self.assertEqual(len(idx_group), count)
            cx, cy = VEHICLE.cluster_centroid_xy_m(idx_group)
            self.assertAlmostEqual(cx, 0.0, places=10)
            self.assertAlmostEqual(cy, 0.0, places=10)

    def test_tvc_inner_only_outer_fixed(self) -> None:
        self.assertEqual(len(VEHICLE.tvc_indices), 13)
        self.assertEqual(len(VEHICLE.fixed_indices), 20)
        self.assertEqual(set(VEHICLE.tvc_indices) | set(VEHICLE.fixed_indices), set(range(33)))
        self.assertFalse(set(VEHICLE.tvc_indices) & set(VEHICLE.fixed_indices))

        self.assertEqual(len(VEHICLE.cluster_tvc_split(VEHICLE.cluster_33)[0]), 13)
        self.assertEqual(len(VEHICLE.cluster_tvc_split(VEHICLE.cluster_15)[0]), 13)
        self.assertEqual(len(VEHICLE.cluster_tvc_split(VEHICLE.cluster_15)[1]), 2)
        self.assertAlmostEqual(VEHICLE.cluster_tvc_fraction(VEHICLE.cluster_5), 1.0, places=10)
        self.assertAlmostEqual(VEHICLE.cluster_tvc_fraction(VEHICLE.cluster_3), 1.0, places=10)

        self.assertAlmostEqual(math.degrees(VEHICLE.cluster_max_net_tvc_rad(VEHICLE.cluster_33)), 5.90, delta=0.05)
        self.assertAlmostEqual(math.degrees(VEHICLE.cluster_max_net_tvc_rad(VEHICLE.cluster_15)), 13.01, delta=0.05)
        self.assertAlmostEqual(math.degrees(VEHICLE.cluster_max_net_tvc_rad(VEHICLE.cluster_3)), 15.00, places=6)

    def test_nozzle_clearances_and_outer_overhang(self) -> None:
        diam = VEHICLE.nozzle_exit_diam_m
        for i, (xi, yi) in enumerate(VEHICLE.engine_xy_m):
            self.assertLess(math.hypot(xi, yi) + 0.5 * diam, 5.15)
            for j in range(i + 1, len(VEHICLE.engine_xy_m)):
                xj, yj = VEHICLE.engine_xy_m[j]
                self.assertGreater(math.hypot(xi - xj, yi - yj), diam)

    def test_tank_volumes_with_subcooled_densities(self) -> None:
        lox_vol_req = VEHICLE.lox_full_mass_kg / VEHICLE.lox_density_kg_m3
        ch4_vol_req = VEHICLE.ch4_full_mass_kg / VEHICLE.ch4_density_kg_m3
        lox_vol_cap = (VEHICLE.z_lox_top_m - VEHICLE.z_lox_bot_m) * VEHICLE.ref_area_m2
        ch4_vol_cap = (VEHICLE.z_ch4_top_m - VEHICLE.z_ch4_bot_m) * VEHICLE.ref_area_m2
        self.assertLess(lox_vol_req, lox_vol_cap)
        self.assertLess(ch4_vol_req, ch4_vol_cap)

    def test_propulsion_and_isp_consistency(self) -> None:
        expected_vac = VEHICLE.thrust_per_eng_sl_n + VEHICLE.nozzle_exit_area_m2 * P0_PA
        self.assertAlmostEqual(VEHICLE.thrust_per_eng_vac_n, expected_vac, places=6)
        self.assertGreater(VEHICLE.isp_vac_s, 345.0)
        self.assertLess(VEHICLE.isp_vac_s, 353.0)

        m_stack = VEHICLE.dry_mass_kg + VEHICLE.full_prop_mass_kg + VEHICLE.upper_stage_stack_mass_kg
        _, t33_max = VEHICLE.cluster_thrust_bounds_sl_n(33)
        twr_liftoff = t33_max / (m_stack * G0)
        self.assertGreater(twr_liftoff, 1.35)
        self.assertLess(twr_liftoff, 1.65)

    def test_landing_staging_and_engine_out_trim(self) -> None:
        m_catch = VEHICLE.dry_mass_kg + VEHICLE.landing_reserve_prop_kg
        w_catch = m_catch * G0
        w_dry = VEHICLE.dry_mass_kg * G0

        t5_min, _ = VEHICLE.cluster_thrust_bounds_sl_n(5)
        t3_min, t3_max = VEHICLE.cluster_thrust_bounds_sl_n(3)
        self.assertGreater(t5_min, w_catch)
        self.assertLess(t3_min, w_catch)
        self.assertGreater(t3_max, w_catch)
        self.assertLess(t3_min, w_dry)
        self.assertGreater(t3_max, w_dry)

        for group in (VEHICLE.cluster_14_eo, VEHICLE.cluster_4_eo, VEHICLE.cluster_2_eo):
            cx, cy = VEHICLE.cluster_centroid_xy_m(group)
            trim_rad = math.atan2(math.hypot(cx, cy), VEHICLE.tvc_moment_arm_m)
            self.assertLess(trim_rad, VEHICLE.tvc_max_rad)

    def test_three_fin_t_layout(self) -> None:
        self.assertEqual(VEHICLE.grid_fin_angles_deg, (0.0, 90.0, 270.0))
        self.assertAlmostEqual(
            abs(VEHICLE.catch_fin_angles_deg[1] - VEHICLE.catch_fin_angles_deg[0]),
            180.0,
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
