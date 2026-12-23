"""Cold-gas nitrogen (GN2) RCS thrusters & expanding vapor plumes for V3 Booster and Ship.

All cold-gas thrust, Isp, and tank masses are explicit ENGINEERING ESTIMATES
(SpaceX does not publish exact V3 GN2 RCS specs).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
import mujoco

G0 = 9.80665


def _approx_p_amb_pa(alt_m: float) -> float:
    """Smooth ambient pressure solely for visual GN2 plume expansion (NOT guidance)."""
    z = max(0.0, float(alt_m))
    if z >= 100_000.0:
        return 0.0
    p = 101_325.0 * math.exp(-z / 7_600.0)
    if z > 85_000.0:
        p *= max(0.0, (100_000.0 - z) / 15_000.0)
    return p


def _rot_from_z(u: np.ndarray) -> np.ndarray:
    """Right-handed rotation matrix whose +Z column aligns with unit vector u."""
    z = np.asarray(u, dtype=np.float64)
    n = float(np.linalg.norm(z))
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    z = z / n
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(z[2]) > 0.92 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x = np.cross(ref, z)
    x /= max(float(np.linalg.norm(x)), 1e-9)
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


@dataclass
class ColdGasConfig:
    # Booster V3 upper-collar pods (45/135/225/315 deg — keeps 180 deg tower & 90/270 pins clear)
    booster_pod_z_m: float = 66.5        # Just below open hot-stage truss (69.0-72.3 m)
    booster_pod_r_m: float = 4.58
    booster_prop_init_kg: float = 2_400.0  # ESTIMATE — high-pressure GN2 / cold-gas reserve
    booster_thrust_lat_n: float = 160_000.0  # ESTIMATE — total lateral couple per axis
    booster_thrust_roll_n: float = 40_000.0  # ESTIMATE — total roll jet thrust
    booster_isp_s: float = 70.0              # ESTIMATE — ambient-temp GN2 cold gas
    kp_att: float = 0.0                      # Pure rate-damping in coast unless target set
    kd_rate_xy: float = 18.0                 # Maps rad/s angular rate -> normalized jet duty
    kd_rate_z: float = 14.0
    deadband_rad_s: float = 0.008

    # Ship V3 aft/fwd visual RCS jets (damps post-sep tip-off)
    ship_aft_z_m: float = 6.2
    ship_fwd_z_m: float = 36.2
    ship_pod_r_m: float = 4.58
    ship_prop_init_kg: float = 950.0         # ESTIMATE — cold-gas ullage/fine trim
    ship_isp_s: float = 70.0


@dataclass
class _ThrusterJet:
    pos_b: np.ndarray        # Nozzle exit in stage local frame (m)
    exhaust_b: np.ndarray    # Exhaust direction unit vector (local frame)
    duty: float = 0.0        # [0..1]
    scale: float = 1.0


def _make_collar_jets(z_m: float, r_m: float) -> list[_ThrusterJet]:
    """Build 4 corner pods (45/135/225/315 deg): radial + +/-tangent nozzles = 12 jets."""
    jets: list[_ThrusterJet] = []
    for deg in (45.0, 135.0, 225.0, 315.0):
        th = math.radians(deg)
        r_hat = np.array([math.cos(th), math.sin(th), 0.0], dtype=np.float64)
        t_hat = np.array([-math.sin(th), math.cos(th), 0.0], dtype=np.float64)
        pos = r_hat * r_m + np.array([0.0, 0.0, z_m], dtype=np.float64)
        jets.append(_ThrusterJet(pos_b=pos, exhaust_b=r_hat))     # radial outward
        jets.append(_ThrusterJet(pos_b=pos, exhaust_b=t_hat))     # CCW roll exhaust
        jets.append(_ThrusterJet(pos_b=pos, exhaust_b=-t_hat))    # CW roll exhaust
    return jets


class ColdGasRCS:
    """Computes cold-gas forces/torques, tracks GN2 mass, and renders expanding plumes."""

    def __init__(self, cfg: ColdGasConfig | None = None) -> None:
        self.cfg = cfg or ColdGasConfig()
        self.b_prop_kg = float(self.cfg.booster_prop_init_kg)
        self.s_prop_kg = float(self.cfg.ship_prop_init_kg)
        self.b_jets = _make_collar_jets(self.cfg.booster_pod_z_m, self.cfg.booster_pod_r_m)
        self.s_jets = _make_collar_jets(self.cfg.ship_aft_z_m, self.cfg.ship_pod_r_m)
        self.b_jets_fwd_demo = _make_collar_jets(self.cfg.ship_fwd_z_m, self.cfg.ship_pod_r_m)

        self._b_force_w = np.zeros(3, dtype=np.float64)
        self._b_torque_w = np.zeros(3, dtype=np.float64)
        self._alt_m = 0.0
        self._last_cmd_xyz = np.zeros(3, dtype=np.float64)
        self._ship_cmd_xyz = np.zeros(3, dtype=np.float64)
        self._t_sim = 0.0
        self._ship_pulse_t = 0.0

    def _clear_jets(self, jets: list[_ThrusterJet]) -> None:
        for j in jets:
            j.duty = 0.0

    def _allocate_collar(
        self,
        jets: list[_ThrusterJet],
        cmd_tau_b: np.ndarray,
    ) -> float:
        """Allocate body torque command (pitch_y, yaw_x, roll_z) in [-1, 1]^3 to 12 jets."""
        self._clear_jets(jets)
        tx, ty, tz = float(cmd_tau_b[0]), float(cmd_tau_b[1]), float(cmd_tau_b[2])
        total_duty = 0.0
        # 4 pods * 3 jets: index 0=radial, 1=+tan, 2=-tan
        for pod_i in range(4):
            j_rad = jets[pod_i * 3 + 0]
            j_ccw = jets[pod_i * 3 + 1]
            j_cw = jets[pod_i * 3 + 2]
            r_hat = j_rad.exhaust_b
            # Force on vehicle is -exhaust_b; torque arm z_pod > com_z gives tau_xy ~ (0,0,+1) x (-r_hat)
            t_dir_xy = np.cross(np.array([0.0, 0.0, 1.0]), -r_hat)  # (+r_y, -r_x, 0)
            rad_score = tx * t_dir_xy[0] + ty * t_dir_xy[1]
            if rad_score > 0.02:
                d = min(1.0, rad_score)
                j_rad.duty = d
                total_duty += d
            # Roll: vehicle torque from -t_hat exhaust is -Z (CW), from +t_hat force (+r x +t = +Z, CCW)
            if tz > 0.02:
                d = min(1.0, tz)
                j_cw.duty = d      # exhaust -t -> push +t -> +Z CCW torque
                total_duty += d
            elif tz < -0.02:
                d = min(1.0, -tz)
                j_ccw.duty = d     # exhaust +t -> push -t -> -Z CW torque
                total_duty += d
        return total_duty

    def step_booster(
        self,
        dt: float,
        phase: str,
        pos_w: np.ndarray,
        R_w: np.ndarray,
        omega_b: np.ndarray,
        com_z_m: float,
    ) -> None:
        self._t_sim += dt
        self._alt_m = max(0.0, float(pos_w[2]))
        self._b_force_w[:] = 0.0
        self._b_torque_w[:] = 0.0
        self._clear_jets(self.b_jets)

        active_phases = ("MECO_BEAT", "HOT_STAGE", "COAST", "FLIP", "GLIDE", "BOOSTBACK")
        if phase not in active_phases or self.b_prop_kg <= 0.0:
            self._last_cmd_xyz[:] = 0.0
            return

        # Rate damping with small deadband so thruster pulses fire cleanly (not constant jitter)
        om = np.asarray(omega_b, dtype=np.float64)
        cmd = np.zeros(3, dtype=np.float64)
        for ax, gain in ((0, self.cfg.kd_rate_xy), (1, self.cfg.kd_rate_xy), (2, self.cfg.kd_rate_z)):
            if abs(om[ax]) > self.cfg.deadband_rad_s:
                cmd[ax] = float(np.clip(-gain * om[ax], -1.0, 1.0))

        # Brief ullage/sep-stabilization pulse right through HOT_STAGE even if rates are small
        if phase in ("MECO_BEAT", "HOT_STAGE"):
            wobble = 0.35 * math.sin(self._t_sim * 5.2)
            cmd[0] = float(np.clip(cmd[0] + wobble, -1.0, 1.0))
            cmd[1] = float(np.clip(cmd[1] + 0.25 * math.cos(self._t_sim * 4.1), -1.0, 1.0))

        self._last_cmd_xyz[:] = cmd
        duty_sum = self._allocate_collar(self.b_jets, cmd)
        if duty_sum <= 1e-4:
            return

        # Compute resultant force and torque about Booster CoM in body frame
        f_b = np.zeros(3, dtype=np.float64)
        tau_b = np.zeros(3, dtype=np.float64)
        com_vec = np.array([0.0, 0.0, float(com_z_m)], dtype=np.float64)
        f_rad_each = 0.5 * self.cfg.booster_thrust_lat_n
        f_tan_each = 0.25 * self.cfg.booster_thrust_roll_n
        f_tot = 0.0

        for idx, j in enumerate(self.b_jets):
            if j.duty <= 1e-4:
                continue
            f_mag = (f_rad_each if (idx % 3 == 0) else f_tan_each) * j.duty
            fj = -j.exhaust_b * f_mag
            f_b += fj
            tau_b += np.cross(j.pos_b - com_vec, fj)
            f_tot += f_mag

        # Propellant burn (GN2 mass flow)
        mdot = f_tot / max(self.cfg.booster_isp_s * G0, 1.0)
        self.b_prop_kg = max(0.0, self.b_prop_kg - mdot * dt)

        self._b_force_w[:] = R_w @ f_b
        self._b_torque_w[:] = R_w @ tau_b

    def step_ship(self, dt: float, attached: bool, ship_ctrl: object) -> None:
        self._clear_jets(self.s_jets)
        self._clear_jets(self.b_jets_fwd_demo)
        if attached or self.s_prop_kg <= 0.0:
            self._ship_cmd_xyz[:] = 0.0
            self._ship_pulse_t = 0.0
            return

        self._ship_pulse_t += dt
        # Safely read omega_b from ShipStageController regardless of private field name
        om = None
        for attr in ("omega_b", "omega", "ang_vel_b", "ship_omega_b"):
            val = getattr(ship_ctrl, attr, None)
            if val is not None:
                om = np.asarray(val, dtype=np.float64)
                break
        if om is not None and om.shape == (3,):
            cmd = np.clip(-16.0 * om, -1.0, 1.0)
        else:
            cmd = np.zeros(3, dtype=np.float64)

        # Gentle post-separation stabilization pulse window (first 8 s after sep)
        if self._ship_pulse_t < 8.0:
            cmd[0] = float(np.clip(cmd[0] + 0.45 * math.sin(self._ship_pulse_t * 3.8), -1.0, 1.0))
            cmd[2] = float(np.clip(cmd[2] + 0.30 * math.cos(self._ship_pulse_t * 2.9), -1.0, 1.0))

        self._ship_cmd_xyz[:] = cmd
        d_aft = self._allocate_collar(self.s_jets, cmd)
        d_fwd = self._allocate_collar(self.b_jets_fwd_demo, -0.7 * cmd)
        # Small realistic GN2 depletion during active visual damping
        f_est = (d_aft + d_fwd) * 12_000.0
        self.s_prop_kg = max(0.0, self.s_prop_kg - (f_est / max(self.cfg.ship_isp_s * G0, 1.0)) * dt)

    def apply_booster(self, model: mujoco.MjModel, data: mujoco.MjData, bid: int) -> None:
        """Additive force/torque at Booster CoM into qfrc_applied (safe with xfrc_applied recoil)."""
        if float(np.linalg.norm(self._b_force_w)) < 1e-6 and float(np.linalg.norm(self._b_torque_w)) < 1e-6:
            return
        mujoco.mj_applyFT(
            model,
            data,
            self._b_force_w,
            self._b_torque_w,
            data.xipos[bid],
            bid,
            data.qfrc_applied,
        )

    def _emit_jet_plumes(
        self,
        scn: mujoco.MjvScene,
        jets: list[_ThrusterJet],
        origin_w: np.ndarray,
        R_w: np.ndarray,
        alt_m: float,
    ) -> None:
        p_ratio = float(np.clip(_approx_p_amb_pa(alt_m) / 101_325.0, 0.0, 1.0))
        # High-altitude vacuum expands GN2 jets into wide translucent frost cones
        vac_scale = 1.0 + 3.2 * (1.0 - p_ratio) ** 1.4
        base_len = 5.5 * vac_scale
        base_rad = 0.28 * (1.0 + 2.4 * (1.0 - p_ratio))

        for j in jets:
            if j.duty <= 0.04 or scn.ngeom >= scn.maxgeom - 2:
                continue
            p0_w = origin_w + R_w @ j.pos_b
            u_w = R_w @ j.exhaust_b
            rot9 = _rot_from_z(u_w).reshape(9)

            # Inner bright white core
            L1 = base_len * (0.45 + 0.55 * j.duty)
            r1 = base_rad * (0.42 + 0.28 * j.duty)
            g1 = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g1,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                np.array([r1, 0.5 * L1, 0.0], dtype=np.float64),
                (p0_w + 0.5 * L1 * u_w).astype(np.float64),
                rot9,
                np.array([0.92, 0.96, 1.0, min(0.75, 0.30 + 0.45 * j.duty)], dtype=np.float32),
            )
            scn.ngeom += 1

            # Outer icy-cyan diffuse expansion shroud
            L2 = L1 * 1.45
            r2 = r1 * 2.15
            g2 = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g2,
                mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                np.array([r2, r2, 0.52 * L2], dtype=np.float64),
                (p0_w + 0.52 * L2 * u_w).astype(np.float64),
                rot9,
                np.array([0.78, 0.90, 1.0, min(0.32, 0.08 + 0.20 * j.duty)], dtype=np.float32),
            )
            scn.ngeom += 1

    def render(
        self,
        viewer_ctx: object,
        booster_pos_w: np.ndarray,
        booster_R_w: np.ndarray,
        ship_ctrl: object,
        attached: bool,
    ) -> None:
        if viewer_ctx is None:
            return
        scn = viewer_ctx.user_scn
        self._emit_jet_plumes(scn, self.b_jets, booster_pos_w, booster_R_w, self._alt_m)
        if attached:
            return

        # Read Ship base pose from ShipStageController safely
        s_pos = None
        for attr in ("pos_w", "pos", "ship_pos_w", "ship_pos"):
            val = getattr(ship_ctrl, attr, None)
            if val is not None:
                s_pos = np.asarray(val, dtype=np.float64)
                break
        s_R = None
        for attr in ("R_w", "R", "rot_w", "ship_R_w"):
            val = getattr(ship_ctrl, attr, None)
            if val is not None:
                s_R = np.asarray(val, dtype=np.float64)
                break
        if s_pos is None:
            s_pos = np.asarray(ship_ctrl.center_w(), dtype=np.float64) - (booster_R_w @ np.array([0.0, 0.0, 26.05]))
        if s_R is None:
            s_R = booster_R_w
        s_alt = max(0.0, float(s_pos[2]))
        self._emit_jet_plumes(scn, self.s_jets, s_pos, s_R, s_alt)
        self._emit_jet_plumes(scn, self.b_jets_fwd_demo, s_pos, s_R, s_alt)
