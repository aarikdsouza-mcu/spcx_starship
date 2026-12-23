"""6-DOF hot-stage Ship V3 controller + Raptor 3 / RVac plume rendering."""
from __future__ import annotations

import math
import mujoco
import numpy as np

from configs.vehicle_v3_ship import SHIP_V3
from physics.atmosphere import R_EARTH_GRAV_M, gravity, isa_1976
from physics.composite_stack import (
    compute_hot_stage_forces,
    compute_ship_aero,
    compute_ship_props,
)


class ShipStageController:
    def __init__(self, model: mujoco.MjModel, booster_bid: int, qadr: int) -> None:
        self.bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ship")
        self.mocap_id = int(model.body_mocapid[self.bid]) if self.bid >= 0 else -1
        self.enabled = self.mocap_id >= 0
        self.attached = True
        self.t_since_ig = 0.0
        self.ship_base_offset_z = 72.3
        if self.enabled:
            self.ship_base_offset_z = float(
                model.body_pos[self.bid, 2] - model.qpos0[qadr + 2]
            )
            if not (65.0 <= self.ship_base_offset_z <= 80.0):
                self.ship_base_offset_z = 72.3
        else:
            print("[SHIP] WARNING: mocap body 'ship' not found in XML — rebuild models first.")

        f_lox = SHIP_V3.of_ratio / (1.0 + SHIP_V3.of_ratio)
        self.m_lox_main = SHIP_V3.prop_main_cap_kg * f_lox
        self.m_ch4_main = SHIP_V3.prop_main_cap_kg * (1.0 - f_lox)
        self.m_hdr_lox = SHIP_V3.prop_header_lox_kg
        self.m_hdr_ch4 = SHIP_V3.prop_header_ch4_kg

        self.pos_w = np.array([0.0, 0.0, self.ship_base_offset_z], dtype=np.float64)
        self.vel_w = np.zeros(3, dtype=np.float64)
        self.quat_w = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.omega_b = np.zeros(3, dtype=np.float64)
        self.R_w = np.eye(3, dtype=np.float64)
        self.recoil_force_w = np.zeros(3, dtype=np.float64)
        self.recoil_torque_w = np.zeros(3, dtype=np.float64)
        self.last_hs = None

    def _update_R(self) -> None:
        m9 = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(m9, self.quat_w)
        self.R_w = m9.reshape(3, 3)

    def sync_attached(
        self,
        booster_pos: np.ndarray,
        booster_R: np.ndarray,
        booster_vel: np.ndarray,
        booster_quat: np.ndarray,
        booster_omega: np.ndarray,
    ) -> None:
        offset_w = booster_R @ np.array([0.0, 0.0, self.ship_base_offset_z], dtype=np.float64)
        self.pos_w = booster_pos + offset_w
        self.quat_w = booster_quat.copy()
        self.R_w = booster_R.copy()
        self.omega_b = booster_omega.copy()
        self.vel_w = booster_vel + np.cross(booster_R @ booster_omega, offset_w)
        self.recoil_force_w[:] = 0.0
        self.recoil_torque_w[:] = 0.0

    def trigger_separation(
        self,
        booster_pos: np.ndarray | None = None,
        booster_R: np.ndarray | None = None,
        booster_vel: np.ndarray | None = None,
        booster_quat: np.ndarray | None = None,
        booster_omega: np.ndarray | None = None,
    ) -> None:
        if not self.attached:
            return
        if (
            booster_pos is not None
            and booster_R is not None
            and booster_vel is not None
            and booster_quat is not None
            and booster_omega is not None
        ):
            self.sync_attached(booster_pos, booster_R, booster_vel, booster_quat, booster_omega)
        self.attached = False
        self.t_since_ig = 0.0
        print("[SHIP] HOT-STAGE IGNITION — physical 6-DOF Ship V3 separation active")

    def step(
        self,
        dt: float,
        booster_pos: np.ndarray,
        booster_R: np.ndarray,
        booster_cg_z_m: float,
        booster_vel: np.ndarray | None = None,
    ) -> None:
        if not self.enabled or self.attached:
            return
        self.t_since_ig += dt
        alt_m = max(0.0, float(self.pos_w[2]))
        atm = isa_1976(min(alt_m, 84_000.0))
        g_loc = gravity(alt_m)
        v_h = math.hypot(float(self.vel_w[0]), float(self.vel_w[1]))
        g_eff = max(0.0, g_loc - (v_h * v_h) / (R_EARTH_GRAV_M + alt_m))

        dome_w = booster_pos + booster_R @ np.array([0.0, 0.0, self.ship_base_offset_z], dtype=np.float64)
        b_up = booster_R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        sep_gap = max(0.0, float(np.dot(self.pos_w - dome_w, b_up)))

        has_prop = (self.m_lox_main + self.m_ch4_main) > 10.0
        hs = compute_hot_stage_forces(
            t_since_ig_s=self.t_since_ig,
            sep_gap_m=sep_gap,
            p_amb_pa=atm.pressure_pa if alt_m < 84_000.0 else 0.0,
            ship_gimbal_xy_rad=(0.0, 0.0),
            booster_cg_z_m=booster_cg_z_m,
            booster_dome_z_m=self.ship_base_offset_z,
            cfg=SHIP_V3,
        )
        if not has_prop:
            hs.ship_thrust_n = 0.0
            hs.ship_mdot_kg_s = 0.0
            hs.ship_force_b = np.zeros(3, dtype=np.float64)
            hs.booster_impingement_force_b = np.zeros(3, dtype=np.float64)
            hs.booster_impingement_torque_b = np.zeros(3, dtype=np.float64)
        self.last_hs = hs

        # Deplete main tanks at 3.6:1 O/F
        f_lox = SHIP_V3.of_ratio / (1.0 + SHIP_V3.of_ratio)
        dm = min(self.m_lox_main + self.m_ch4_main, hs.ship_mdot_kg_s * dt)
        self.m_lox_main = max(0.0, self.m_lox_main - dm * f_lox)
        self.m_ch4_main = max(0.0, self.m_ch4_main - dm * (1.0 - f_lox))

        s_props = compute_ship_props(
            SHIP_V3, self.m_lox_main, self.m_ch4_main, self.m_hdr_lox, self.m_hdr_ch4
        )
        self._update_R()
        rho = atm.density_kg_m3 if alt_m < 84_000.0 else 0.0
        a_snd = atm.speed_of_sound_m_s
        v_rel_b = self.R_w.T @ self.vel_w
        aero = compute_ship_aero(v_rel_b, rho, a_snd, s_props.com_z_m, cfg=SHIP_V3)

        f_w = self.R_w @ (hs.ship_force_b + aero.force_b) + np.array([0.0, 0.0, -s_props.mass_kg * g_eff])
        self.vel_w = self.vel_w + (f_w / max(s_props.mass_kg, 1.0)) * dt
        self.pos_w = self.pos_w + self.vel_w * dt

        # Hard interstage non-penetration constraint (never sink back inside Booster dome)
        sep_post = float(np.dot(self.pos_w - dome_w, b_up))
        if sep_post < 0.0:
            self.pos_w = self.pos_w - sep_post * b_up
            if booster_vel is not None:
                v_rel_n = float(np.dot(self.vel_w - booster_vel, b_up))
                if v_rel_n < 0.0:
                    self.vel_w = self.vel_w - v_rel_n * b_up

        I_vec = np.array([s_props.I_xy_kg_m2, s_props.I_xy_kg_m2, s_props.I_z_kg_m2], dtype=np.float64)
        alpha_b = np.clip(aero.torque_b / np.maximum(I_vec, 1.0), -0.8, 0.8)
        self.omega_b = np.clip(self.omega_b + alpha_b * dt, -1.2, 1.2)
        mujoco.mju_quatIntegrate(self.quat_w, self.omega_b, dt)
        qn = float(np.linalg.norm(self.quat_w))
        if qn > 1e-12:
            self.quat_w /= qn
        self._update_R()

        self.recoil_force_w = booster_R @ hs.booster_impingement_force_b
        self.recoil_torque_w = booster_R @ hs.booster_impingement_torque_b

    def apply_recoil(self, data: mujoco.MjData, booster_bid: int) -> None:
        if not self.enabled or self.attached:
            return
        data.xfrc_applied[booster_bid, :3] += self.recoil_force_w
        data.xfrc_applied[booster_bid, 3:] += self.recoil_torque_w

    def write_mocap(self, data: mujoco.MjData) -> None:
        if not self.enabled:
            return
        data.mocap_pos[self.mocap_id] = self.pos_w
        data.mocap_quat[self.mocap_id] = self.quat_w

    def center_w(self) -> np.ndarray:
        return self.pos_w + self.R_w @ np.array([0.0, 0.0, 0.5 * SHIP_V3.height_m], dtype=np.float64)

    def render_plumes(self, viewer_ctx) -> None:
        if not self.enabled or self.attached or self.last_hs is None:
            return
        if self.last_hs.ship_thrust_n < 1e4:
            return
        scn = viewer_ctx.user_scn
        thr_frac = float(np.clip(self.last_hs.ship_thrust_n / max(SHIP_V3.max_thrust_vac_n, 1.0), 0.0, 1.15))
        t_sl = min(1.0, self.t_since_ig / 0.65)
        t_rv = 0.0 if self.t_since_ig < 0.40 else min(1.0, (self.t_since_ig - 0.40) / 0.85)
        axis_w = self.R_w @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        mat9 = self.R_w.reshape(9)

        def _push_ellipsoid(pos_w: np.ndarray, rad: float, length: float, rgba: list[float]) -> None:
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g,
                mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                np.array([rad, rad, 0.5 * length], dtype=np.float64),
                pos_w,
                mat9,
                np.array(rgba, dtype=np.float32),
            )
            scn.ngeom += 1

        for k in range(3):
            a_sl = k * (2.0 * math.pi / 3.0)
            p_sl = self.pos_w + self.R_w @ np.array([
                SHIP_V3.sl_ring_radius_m * math.cos(a_sl),
                SHIP_V3.sl_ring_radius_m * math.sin(a_sl),
                0.0,
            ])
            L_sl = (14.0 + 34.0 * thr_frac) * t_sl
            if L_sl > 0.5:
                _push_ellipsoid(p_sl + axis_w * (0.45 * L_sl), 1.05 + 0.9 * t_sl, L_sl, [0.78, 0.88, 1.0, 0.62])
                _push_ellipsoid(p_sl + axis_w * (0.65 * L_sl), 2.3 + 2.4 * t_sl, 1.5 * L_sl, [0.55, 0.62, 1.0, 0.24])

            a_rv = a_sl + (math.pi / 3.0)
            p_rv = self.pos_w + self.R_w @ np.array([
                SHIP_V3.rvac_ring_radius_m * math.cos(a_rv),
                SHIP_V3.rvac_ring_radius_m * math.sin(a_rv),
                0.0,
            ])
            L_rv = (20.0 + 48.0 * thr_frac) * t_rv
            if L_rv > 0.5:
                _push_ellipsoid(p_rv + axis_w * (0.45 * L_rv), 1.7 + 1.4 * t_rv, L_rv, [0.82, 0.86, 1.0, 0.50])
                _push_ellipsoid(p_rv + axis_w * (0.70 * L_rv), 3.6 + 3.8 * t_rv, 1.65 * L_rv, [0.50, 0.52, 0.98, 0.18])
