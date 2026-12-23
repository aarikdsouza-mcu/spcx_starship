"""Unit tests for SP-106 slosh, composite Ship+Booster physics, 64-bit orbit, and Commit Matrix."""
from __future__ import annotations

import math
import unittest
import numpy as np

from configs.vehicle_v3_ship import SHIP_V3
from gnc.commit_matrix import (
    Action,
    CommitMatrix,
    Severity,
    compute_catch_prop_margin_kg,
    reallocate_booster_engines,
)
from physics.composite_stack import (
    compute_booster_props,
    compute_composite_state,
    compute_hot_stage_forces,
    compute_ship_aero,
    compute_ship_props,
    compute_stacked_aero,
    isa_simple,
)
from physics.orbital_propagator import (
    OrbitalPropagator64,
    R_EARTH,
    eci_to_enu,
    enu_to_eci,
)
from physics.slosh_sp106 import TankSloshModel, TankSpec, compute_sp106_params

G0 = 9.80665


class TestSloshSP106(unittest.TestCase):
    def test_dodge_benchmark_and_conservation(self):
        # R=4.5 m, h=4.5 m, a_eff=1.5g -> m1/m_liq ~ 0.432, f1 ~ 0.381 Hz
        rho = 1_230.0
        m_liq = rho * math.pi * (4.5 ** 2) * 4.5
        spec = TankSpec("lox", "booster", 4.5, 36.8, 3.8, rho, m_liq * 4.0)
        p = compute_sp106_params(spec, m_liq, 1.5 * G0)
        self.assertAlmostEqual(p.m1_kg / m_liq, 0.4322, places=3)
        self.assertAlmostEqual(p.freq1_hz, 0.3808, places=3)
        self.assertAlmostEqual(p.m0_kg + p.m1_kg, m_liq, places=6)
        com_check = (p.m0_kg * p.z0_m + p.m1_kg * p.z_bob_m) / m_liq
        self.assertAlmostEqual(com_check, 0.5 * p.h_m, places=6)

    def test_shallow_tank_and_ullage_bubble(self):
        spec = TankSpec("lox", "booster", 4.5, 36.8, 3.8, 1230.0, 2_800_000.0, inlet_min_depth_m=0.35)
        p = compute_sp106_params(spec, 200.0, G0)
        self.assertTrue(math.isfinite(p.L1_m) and math.isfinite(p.m1_kg))
        tank = TankSloshModel(spec, inlet_debounce_s=0.05)
        triggered = False
        for i in range(60):
            out = tank.step(0.002, i * 0.002, 50_000.0, np.array([0.0, 0.0, -0.5]), np.zeros(3), np.zeros(3), 25.0)
            if out.bubble_event is not None:
                triggered = True
                break
        self.assertTrue(triggered)


class TestCompositeStackAndShip(unittest.TestCase):
    def test_parallel_axis_inertia_and_com_shift(self):
        b = compute_booster_props(250_000.0, 2_800_000.0, 790_000.0)
        s = compute_ship_props(SHIP_V3, 1_200_000.0, 340_000.0, 27_300.0, 7_700.0)
        c_sep = compute_composite_state(b, s, attached=False)
        c_stk = compute_composite_state(b, s, attached=True, mach=1.1)
        self.assertGreater(c_stk.com_z_m, c_sep.com_z_m)
        self.assertGreater(c_stk.I_xy_kg_m2, c_sep.I_xy_kg_m2)
        d_b = b.com_z_m - c_stk.com_z_m
        d_s = (72.3 + s.com_z_m) - c_stk.com_z_m
        expected_i = (b.I_xy_kg_m2 + b.mass_kg * d_b ** 2) + (s.I_xy_kg_m2 + s.mass_kg * d_s ** 2)
        self.assertAlmostEqual(c_stk.I_xy_kg_m2, expected_i, places=3)

    def test_hot_stage_recoil_and_aero(self):
        hs = compute_hot_stage_forces(t_since_ig_s=1.5, sep_gap_m=0.5, p_amb_pa=150.0)
        self.assertGreater(hs.ship_thrust_n, 8e6)
        self.assertLess(hs.booster_impingement_force_b[2], -1e6)
        b = compute_booster_props(250_000.0, 1_400_000.0, 400_000.0)
        s = compute_ship_props(SHIP_V3, 1_200_000.0, 340_000.0, 27_300.0, 7_700.0)
        comp = compute_composite_state(b, s, attached=True, mach=1.1)
        rho, _, a_snd = isa_simple(13_000.0)
        st_aero = compute_stacked_aero(np.array([15.0, 0.0, -1.1 * a_snd]), rho, a_snd, comp)
        sh_aero = compute_ship_aero(np.array([-2000.0, 0.0, -400.0]), *isa_simple(45_000.0)[::2], ship_cg_z_m=22.0)
        self.assertGreater(st_aero.bending_moment_nm, 0.0)
        self.assertGreater(np.linalg.norm(sh_aero.force_b), 0.0)


class TestOrbitalPropagator64(unittest.TestCase):
    def test_enu_eci_roundtrip(self):
        p = np.array([42_000.0, -8_500.0, 105_000.0])
        v = np.array([7_500.0, 1_800.0, 300.0])
        r, ve = enu_to_eci(p, v, t_s=123.4)
        p2, v2 = eci_to_enu(r, ve, t_s=123.4)
        np.testing.assert_allclose(p, p2, atol=1e-6)
        np.testing.assert_allclose(v, v2, atol=1e-6)

    def test_two_body_energy_conservation(self):
        prop = OrbitalPropagator64(include_j2=False, include_drag=False)
        r0 = np.array([R_EARTH + 270_000.0, 0.0, 0.0])
        v_circ = math.sqrt(3.986004418e14 / np.linalg.norm(r0))
        st = prop.handoff_from_enu(0.0, np.array([0.0, 0.0, 270_000.0]), np.array([v_circ, 0.0, 0.0]), 120_000.0, 10_000.0)
        st.r_eci_m = r0
        st.v_eci_m_s = np.array([0.0, v_circ, 0.0])
        e0 = st.specific_energy_j_kg()
        for _ in range(200):
            st = prop.step(st, dt=5.0)
        self.assertAlmostEqual(st.specific_energy_j_kg() / e0, 1.0, places=9)


class TestCommitMatrix(unittest.TestCase):
    def test_blanking_kills_2234g_spike_and_debounce_triggers(self):
        cm = CommitMatrix()
        rep_blank = cm.evaluate(10.0, 0.02, "ASCENT", {"g_load": 2234.0})
        self.assertEqual(rep_blank.highest_severity, Severity.GO)
        # Past blank window (0.25s) but before debounce (0.15s) -> WARN, not ABORT yet
        rep_deb = cm.evaluate(10.30, 0.05, "ASCENT", {"g_load": 5.5})
        self.assertEqual(rep_deb.highest_severity, Severity.WARN)
        # Exceed debounce -> ABORT DIVERT_OFFSHORE
        rep_ab = cm.evaluate(10.50, 0.20, "ASCENT", {"g_load": 5.5})
        self.assertEqual(rep_ab.recommended_action, Action.DIVERT_OFFSHORE)

    def test_isp_active_prop_margin_and_engine_out_realloc(self):
        m_hi = compute_catch_prop_margin_kg(10_000.0, 260_000.0, 20.0, 100.0, isp_active_s=327.0)
        m_lo = compute_catch_prop_margin_kg(10_000.0, 260_000.0, 20.0, 100.0, isp_active_s=103.4)
        self.assertGreater(m_hi, m_lo)

        ang = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False)
        xy = np.column_stack((2.3 * np.cos(ang), 2.3 * np.sin(ang)))
        # 2.3 m * 2.45 MN = 5.635 MN*m <= 6.0 MN*m -> stays trimmed with 9 lit
        mask9, ok9, _ = reallocate_booster_engines(np.ones(10, bool), xy, 2.45e6, 6.0e6, min_required=5, failed_idx=0)
        self.assertTrue(ok9)
        self.assertEqual(int(np.sum(mask9)), 9)
        # Tighter 3.0 MN*m trim limit -> drops failed #0 + opposing #5 -> 8 symmetric
        mask8, ok8, _ = reallocate_booster_engines(np.ones(10, bool), xy, 2.45e6, 3.0e6, min_required=5, failed_idx=0)
        self.assertTrue(ok8)
        self.assertEqual(int(np.sum(mask8)), 8)


if __name__ == "__main__":
    unittest.main()
