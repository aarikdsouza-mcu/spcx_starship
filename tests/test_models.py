"""MuJoCo XML validation, real Pad 2 linear trench checks, and chopstick settle tests."""

from __future__ import annotations

import math
import unittest

import mujoco
import numpy as np

from configs.vehicle_v3_booster import VEHICLE
from sim.build_models import (
    TOWER_FOUND_HALF_M,
    TOWER_X_M,
    TRENCH_HALF_W_X_M,
    WEST_WALL_X_OUT_M,
    build_all,
)


class TestV3MuJoCoModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, _, cls.world_path = build_all()
        cls.model = mujoco.MjModel.from_xml_path(str(cls.world_path))

    def test_engines_tvc_collars_and_fins_exist(self) -> None:
        for i in range(33):
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"raptor_bell_{i:02d}")
            self.assertGreaterEqual(gid, 0, f"missing raptor_bell_{i:02d}")
            self.assertGreaterEqual(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"raptor_pwrhead_{i:02d}"), 0
            )
            collar = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"raptor_tvc_collar_{i:02d}")
            if i in VEHICLE.tvc_indices:
                self.assertGreaterEqual(collar, 0, f"missing TVC collar on inner engine {i}")
            else:
                self.assertEqual(collar, -1, f"outer fixed engine {i} should not have TVC collar")

        for tag in ("000", "090", "270"):
            self.assertGreaterEqual(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"grid_fin_{tag}"), 0
            )
        self.assertEqual(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "grid_fin_180"), -1
        )

    def test_pad2_linear_trench_and_compound(self) -> None:
        for geom_name in (
            "pad2_diverter_n",
            "pad2_diverter_s",
            "pad2_bastion_w",
            "pad2_bastion_e",
            "pad2_buttress_e_slope",
            "pad2_ring_stand_00",
            "pad2_rack_col_0_0",
            "pad2_htank_a_0",
            "pad2_htank_b_0",
            "tower_armor_e",
        ):
            self.assertGreaterEqual(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name),
                0,
                f"missing {geom_name}",
            )

        # Ensure old 4-way X-trench geoms are completely gone
        self.assertEqual(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pad2_diverter_ramp_0"), -1
        )
        # Verify open trench channel clears outer Raptor 3 overhang (r ~ 4.99 m)
        self.assertGreater(TRENCH_HALF_W_X_M, 5.10)
        # Verify tower foundation clears Pad 2 west concrete bastion wall
        tower_east_edge = TOWER_X_M + TOWER_FOUND_HALF_M
        self.assertLess(tower_east_edge, WEST_WALL_X_OUT_M)

    def test_catch_geometry_alignment(self) -> None:
        data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, data)

        pin_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "catch_pin_center")
        rail_l = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "arm_left_rail")
        rail_r = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "arm_right_rail")

        pin_pos = data.site_xpos[pin_site]
        self.assertAlmostEqual(float(pin_pos[0]), 0.0, places=4)
        self.assertAlmostEqual(float(pin_pos[1]), 0.0, places=4)
        self.assertAlmostEqual(float(pin_pos[2]), VEHICLE.hover_catch_target_z_m, places=4)

        top_l = float(data.geom_xpos[rail_l][2] + self.model.geom_size[rail_l][2])
        top_r = float(data.geom_xpos[rail_r][2] + self.model.geom_size[rail_r][2])
        self.assertAlmostEqual(top_l, VEHICLE.tower_rail_top_z_m, places=4)
        self.assertAlmostEqual(top_r, VEHICLE.tower_rail_top_z_m, places=4)

        inner_l = float(data.geom_xpos[rail_l][1] - self.model.geom_size[rail_l][1])
        inner_r = float(data.geom_xpos[rail_r][1] + self.model.geom_size[rail_r][1])
        self.assertAlmostEqual(inner_l - inner_r, VEHICLE.tower_rail_gap_m, places=4)

    def test_passive_hang_stability_on_chopsticks(self) -> None:
        data = mujoco.MjData(self.model)
        data.ctrl[:] = 0.0
        for _ in range(500):
            mujoco.mj_step(self.model, data)

        self.assertTrue(np.all(np.isfinite(data.qpos)))
        self.assertTrue(np.all(np.isfinite(data.qvel)))

        pin_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "catch_pin_center")
        booster_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "booster")
        pin_pos = data.site_xpos[pin_site]
        rot = data.xmat[booster_id].reshape(3, 3)
        tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(rot[2, 2])))))

        self.assertLess(abs(float(pin_pos[2]) - VEHICLE.hover_catch_target_z_m), 0.25)
        self.assertLess(abs(float(pin_pos[0])), 0.10)
        self.assertLess(abs(float(pin_pos[1])), 0.10)
        self.assertLess(tilt_deg, 1.0)


if __name__ == "__main__":
    unittest.main()
