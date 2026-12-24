"""Starship V3 (1:1 SI, spcx_starship) port of the 1:20 ship_gnc.py architecture.

Body frame matches sim/models/ship_v3.xml:
  origin (0,0,0) = aft skirt bottom rim
  +Z_b = nose | -X_b = windward TPS belly | +X_b = leeward steel | +Y_b = port
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.linalg import solve_continuous_are

# ============================================================================
# 1:1 SI Block 3 / V3 Constants (matched to ship_v3.xml & tower_pad2.xml)
# ============================================================================
G0 = 9.80665
DT_SIM = 0.002                  # 500 Hz physics & inner attitude loop
OUTER_SUBSTEPS = 25             # 20 Hz outer guidance / GPS / radar update
DT_OUTER = OUTER_SUBSTEPS * DT_SIM

# Outer mold line (ship_v3.xml)
R_HULL = 4.50
HULL_DIAMETER = 2.0 * R_HULL    # 9.00 m
L_BARREL = 36.10
L_NOSE = 16.00
L_TOTAL = 52.10
S_REF_AXIAL = math.pi * R_HULL * R_HULL
S_BELLY_BODY = 2.0 * R_HULL * L_BARREL + 0.5 * math.pi * R_HULL * L_NOSE

# Pad 2 Mechazilla geometry (tower_pad2.xml)
TOWER_WORLD_X = -21.00
CARRIAGE_EAST_X = -11.88
RAIL_Z_TOP_W = 110.00
RAIL_Y_INNER = 5.30
PIN_CENTER_LOCAL_Z = 34.40
PIN_RADIUS = 0.26
PIN_BOTTOM_LOCAL_Z = PIN_CENTER_LOCAL_Z - PIN_RADIUS  # 34.14 m
Z_SHIP_CATCH_W = RAIL_Z_TOP_W - PIN_BOTTOM_LOCAL_Z    # 75.86 m
HOVER_TARGET = np.array([0.0, 0.0, RAIL_Z_TOP_W], dtype=float)
HOVER_GATE_OFFSET = 18.0        # Stage 1 hover arrest pin altitude above rail (m)
CARRIAGE_CLEAR_MARGIN = 4.0     # Keep hull west edge east of -7.88 m during burn
ARM_OPEN_ANGLE_RAD = math.radians(24.0)
ARM_CLOSE_ANGLE_RAD = 0.0
ARM_CLOSE_SEC = 2.2

# Orientation: TPS belly (-X_b) faces +X_w (east/Gulf, away from tower) at catch
CATCH_YAW_RAD = math.pi

# Propulsion: 3 x SL Raptor 3 (3 x RVac inactive during landing)
THRUST_SL_NOM_N = 2_452_000.0   # 250 tf per engine
ISP_SL_S = 327.0                # matches configs/vehicle_v3_ship.py
MIN_THROTTLE = 0.25             # needed for F16 3->2->1 burn profile
MAX_G_LOAD = 4.0
TVC_MAX_RAD = math.radians(15.0)
TVC_OPP_ROLL_MAX_RAD = math.radians(9.5)   # adjacent SL bells kiss above 10.1 deg
TVC_SLEW_RATE = math.radians(90.0)
VALVE_DELAY_S = 0.016           # 8 ticks @ 500 Hz
TAU_CHAMBER_S = 0.040           # matches configs/vehicle_v3_ship.py
SL_THROAT_Z_B = 2.28
SL_RING_R = 1.20

# Default landing header tanks (3.6:1 O/F estimate, drained to dry 120 t)
LOX_FRAC = 3.6 / 4.6
LOX_HEADER_POS_B = np.array([-0.15, 0.0, 45.5], dtype=float)
CH4_HEADER_POS_B = np.array([-0.15, 0.0, 22.5], dtype=float)

# Default flap limits (ship_v3.xml: q > 0 windward, q < 0 leeward)
FLAP_NAMES = ("flap_aft_left", "flap_aft_right", "flap_fwd_left", "flap_fwd_right")
FLAP_Q_LO = math.radians(-75.0)
FLAP_Q_HI = math.radians(30.0)
FLAP_RATE_MAX = math.radians(70.0)

# Model-keyed caches (fixes stale global cache bug across multiple models)
_RCS_CACHE: dict[int, list[tuple[str, int, np.ndarray, np.ndarray]]] = {}


# ============================================================================
# Quaternion & Attitude Helpers
# ============================================================================
def skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=float,
    )


def wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def quat_norm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=float)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )


def rotvec_to_quat(rv: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(rv))
    if ang < 1e-12:
        return quat_norm(np.array([1.0, 0.5 * rv[0], 0.5 * rv[1], 0.5 * rv[2]], dtype=float))
    axis = rv / ang
    s = math.sin(0.5 * ang)
    return quat_norm(np.array([math.cos(0.5 * ang), axis[0] * s, axis[1] * s, axis[2] * s], dtype=float))


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_norm(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        S = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / S, 0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S])
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / S, (R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S])
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / S, (R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S])
    return quat_norm(q)


def thrust_vec_to_quat(f_world: np.ndarray, yaw_rad: float = CATCH_YAW_RAD) -> np.ndarray:
    """Align +Z_b along f_world while preserving explicit catch yaw (fixes yaw=0 assumption)."""
    n = float(np.linalg.norm(f_world))
    z_b = np.array([0.0, 0.0, 1.0], dtype=float) if n < 1e-9 else f_world / n
    y_ref = np.array([-math.sin(yaw_rad), math.cos(yaw_rad), 0.0], dtype=float)
    x_b = np.cross(y_ref, z_b)
    xn = float(np.linalg.norm(x_b))
    if xn < 1e-6:
        x_b = np.cross(np.array([1.0, 0.0, 0.0], dtype=float), z_b)
        xn = float(np.linalg.norm(x_b))
    x_b /= xn
    y_b = np.cross(z_b, x_b)
    return rotmat_to_quat(np.column_stack((x_b, y_b, z_b)))


def belly_vec_to_quat(leeward_up_w: np.ndarray, yaw_rad: float = CATCH_YAW_RAD) -> np.ndarray:
    """Align leeward +X_b along leeward_up_w (so windward TPS -X_b faces down/into wind).

    Matches thrust_vec_to_quat(..., yaw_rad) via a pure-pitch flip (zero yaw twist).
    """
    n = float(np.linalg.norm(leeward_up_w))
    x_b = np.array([0.0, 0.0, 1.0], dtype=float) if n < 1e-9 else leeward_up_w / n
    # For yaw=pi: nose_ref=[+1,0,0] so flipping -90 deg about Y_b gives Rz(pi) cleanly.
    nose_ref = np.array([-math.cos(yaw_rad), -math.sin(yaw_rad), 0.0], dtype=float)
    y_b = np.cross(nose_ref, x_b)
    yn = float(np.linalg.norm(y_b))
    if yn < 1e-6:
        y_b = np.cross(np.array([0.0, 0.0, 1.0], dtype=float), x_b)
        yn = float(np.linalg.norm(y_b))
    y_b /= yn
    z_b = np.cross(x_b, y_b)
    return rotmat_to_quat(np.column_stack((x_b, y_b, z_b)))


def att_err_body(q_cur: np.ndarray, q_des: np.ndarray) -> np.ndarray:
    """Shortest-path rotation vector e_b such that R_des = R_cur @ exp([e_b]_x)."""
    q_err = quat_mul(quat_conj(q_cur), q_des)
    if q_err[0] < 0.0:
        q_err = -q_err
    v = q_err[1:4]
    sn = float(np.linalg.norm(v))
    if sn < 1e-9:
        return 2.0 * v
    return v * (2.0 * math.atan2(sn, float(q_err[0])) / sn)


# ============================================================================
# Atmosphere (ISA 1976) & Live-XML Ship Plant + Aero
# ============================================================================
def isa_1976(alt_m: float) -> tuple[float, float, float]:
    h = max(0.0, float(alt_m))
    if h <= 11_000.0:
        T = 288.15 - 0.0065 * h
        P = 101_325.0 * (T / 288.15) ** 5.255876
    else:
        T = 216.65
        P = 22_632.06 * math.exp(-0.000157688 * (h - 11_000.0))
    rho = P / (287.05287 * T)
    a_snd = math.sqrt(1.4 * 287.05287 * T)
    return rho, P, a_snd


@dataclass
class FlapGeom:
    name: str
    sign: float
    hinge_pos_b: np.ndarray
    area_m2: float
    cp_local: np.ndarray
    dihedral_rad: float


class ShipV3Plant:
    """Reads dry mass/CoM/inertia, 4 flaps, and 20 leeward RCS sites straight from ship_v3.xml."""

    def __init__(self, xml_path: str | Path = "sim/models/ship_v3.xml", cd_scale: float = 1.0):
        self.xml_path = str(xml_path)
        self.cd_scale = float(cd_scale)
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        self.ship_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ship_v3")
        if self.ship_bid < 0:
            raise ValueError(f"Body 'ship_v3' not found in {self.xml_path}")

        self.dry_mass_kg = float(self.model.body_subtreemass[self.ship_bid])
        # Compute dry CoM & inertia tensor in ship_v3 body frame
        p0 = self.data.xpos[self.ship_bid].copy()
        R0 = self.data.xmat[self.ship_bid].reshape(3, 3).copy()
        self.dry_com_b = R0.T @ (self.data.subtree_com[self.ship_bid] - p0)
        I_dry = np.zeros((3, 3), dtype=float)
        for bid in range(self.ship_bid, self.model.nbody):
            if int(self.model.body_rootid[bid]) != int(self.model.body_rootid[self.ship_bid]) and bid != self.ship_bid:
                continue
            if bid != self.ship_bid and int(self.model.body_parentid[bid]) < self.ship_bid:
                continue
            mb = float(self.model.body_mass[bid])
            if mb <= 0.0:
                continue
            Rb = R0.T @ self.data.xmat[bid].reshape(3, 3)
            ib = Rb @ np.diag(self.model.body_inertia[bid]) @ Rb.T
            rb = R0.T @ (self.data.xipos[bid] - p0) - self.dry_com_b
            I_dry += ib + mb * (float(rb @ rb) * np.eye(3) - np.outer(rb, rb))
        self.dry_I_b = 0.5 * (I_dry + I_dry.T)

        # Fallback flap definitions matching verified characterize_ship_v3 printout
        self.flaps: list[FlapGeom] = [
            FlapGeom("flap_aft_left", 1.0, np.array([0.35, 4.42, 0.50]), 47.20, np.array([0.0, 1.94, 5.64]), 0.0),
            FlapGeom("flap_aft_right", -1.0, np.array([0.35, -4.42, 0.50]), 47.20, np.array([0.0, -1.94, 5.64]), 0.0),
            FlapGeom("flap_fwd_left", 1.0, np.array([1.59, 4.37, 37.80]), 16.18, np.array([0.0, 1.14, 3.20]), math.radians(-20.0)),
            FlapGeom("flap_fwd_right", -1.0, np.array([1.59, -4.37, 37.80]), 16.18, np.array([0.0, -1.14, 3.20]), math.radians(20.0)),
        ]
        # Override hinge positions from live XML when available
        for fl in self.flaps:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, fl.name)
            if bid >= 0:
                fl.hinge_pos_b = R0.T @ (self.data.xpos[bid] - p0)

        # Strip stations along barrel + semi-ellipse nose (exact 438.0 m^2 projected belly)
        z_pts = np.linspace(0.0, L_BARREL, 6, endpoint=False) + (L_BARREL / 12.0)
        dz_b = L_BARREL / 6.0
        n_pts = np.linspace(0.0, L_NOSE, 4, endpoint=False) + (L_NOSE / 8.0)
        dz_n = L_NOSE / 4.0
        self._strip_z = []
        self._strip_area = []
        for z in z_pts:
            self._strip_z.append(float(z))
            self._strip_area.append(2.0 * R_HULL * dz_b)
        for zn in n_pts:
            w = 2.0 * R_HULL * math.sqrt(max(0.0, 1.0 - (zn / L_NOSE) ** 2))
            self._strip_z.append(float(L_BARREL + zn))
            self._strip_area.append(w * dz_n)
        # Scale nose strips slightly so sum matches exact analytical S_BELLY_BODY
        s_sum = sum(self._strip_area)
        self._strip_area = [a * (S_BELLY_BODY / s_sum) for a in self._strip_area]

    def mass_state(self, prop_kg: float) -> tuple[float, np.ndarray, np.ndarray]:
        mp = max(0.0, float(prop_kg))
        m_lox = LOX_FRAC * mp
        m_ch4 = (1.0 - LOX_FRAC) * mp
        m_tot = self.dry_mass_kg + mp
        com_b = (self.dry_mass_kg * self.dry_com_b + m_lox * LOX_HEADER_POS_B + m_ch4 * CH4_HEADER_POS_B) / m_tot
        I_b = self.dry_I_b.copy()
        for mi, ri in ((self.dry_mass_kg, self.dry_com_b), (m_lox, LOX_HEADER_POS_B), (m_ch4, CH4_HEADER_POS_B)):
            d = ri - com_b
            I_b += mi * (float(d @ d) * np.eye(3) - np.outer(d, d))
        return m_tot, com_b, 0.5 * (I_b + I_b.T)

    def compute_aero(
        self,
        v_rel_b: np.ndarray,
        w_b: np.ndarray,
        rho: float,
        a_snd: float,
        flap_q: dict[str, float],
        com_b: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        speed = float(np.linalg.norm(v_rel_b))
        if speed < 0.2 or rho < 1e-8:
            return np.zeros(3), np.zeros(3), 0.0
        mach = speed / max(a_snd, 100.0)
        q_dyn = 0.5 * rho * speed * speed
        cd_belly = self.cd_scale * (1.28 + 0.16 * math.sin(min(mach, 1.0) * math.pi * 0.5))
        cd_ax = self.cd_scale * (0.26 + 0.28 * math.exp(-((mach - 1.05) / 0.25) ** 2))

        f_tot = np.zeros(3, dtype=float)
        tau_tot = np.zeros(3, dtype=float)

        # Strip-integrated belly crossflow drag (naturally captures Cp_z ≈ 24.5 m & rotational damping!)
        for z_s, area_s in zip(self._strip_z, self._strip_area):
            r_s = np.array([0.0, 0.0, z_s], dtype=float) - com_b
            v_loc = v_rel_b + np.cross(w_b, r_s)
            v_lat = math.hypot(float(v_loc[0]), float(v_loc[1]))
            if v_lat > 1e-4:
                f_s = -0.5 * rho * area_s * cd_belly * v_lat * np.array([v_loc[0], v_loc[1], 0.0], dtype=float)
                f_tot += f_s
                tau_tot += np.cross(r_s, f_s)

        # Axial drag + subtle nose-cone lift polar
        u = v_rel_b / speed
        alpha = math.acos(float(np.clip(u[2], -1.0, 1.0)))
        f_ax = np.array([0.0, 0.0, -q_dyn * S_REF_AXIAL * cd_ax * abs(float(u[2])) * float(u[2])], dtype=float)
        f_tot += f_ax
        # Anti-bank c_l sign fix: strip crossflow + axial drag already capture belly L/D cleanly.

        # 4 hinged flaps with exact 140 deg forward-flap leeward dihedral
        cd_p = self.cd_scale * (1.28 + 0.55 / (1.0 + math.exp(-(mach - 1.4) * 1.3)))
        for fl in self.flaps:
            ang = fl.dihedral_rad + fl.sign * float(flap_q.get(fl.name, 0.0))
            c, s = math.cos(ang), math.sin(ang)
            Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            n_l = Rz @ np.array([1.0, 0.0, 0.0], dtype=float)
            r_cp = fl.hinge_pos_b + Rz @ fl.cp_local - com_b
            v_loc = v_rel_b + np.cross(w_b, r_cp)
            vl_mag = float(np.linalg.norm(v_loc))
            if vl_mag > 1e-4:
                vn = float(np.dot(v_loc, n_l))
                f_fl = -0.5 * rho * fl.area_m2 * cd_p * abs(vn) * vn * n_l
                f_tot += f_fl
                tau_tot += np.cross(r_cp, f_fl)

        return f_tot, tau_tot, q_dyn


# ============================================================================
# Regulated Raptor 3 SL Cluster (port of RegulatedN2OEthanolEngine)
# ============================================================================
class Raptor3ClusterModel:
    """1..3 SL Raptor 3 propulsion with valve delay, chamber lag, Isp droop & soft depletion."""

    def __init__(
        self,
        m_prop_init: float = 22_000.0,
        dt: float = DT_SIM,
        thrust_each_n: float = THRUST_SL_NOM_N,
        isp_nom_s: float = ISP_SL_S,
        min_throttle: float = MIN_THROTTLE,
        valve_delay_s: float = VALVE_DELAY_S,
        tau_chamber_s: float = TAU_CHAMBER_S,
        engine_out_idx: int | None = None,
    ):
        self.m_prop_init = float(m_prop_init)
        self.m_prop = float(m_prop_init)
        self.dt = float(dt)
        self.thrust_each_n = float(thrust_each_n)
        self.isp_nom_s = float(isp_nom_s)
        self.min_throttle = float(min_throttle)
        self.tau_chamber_s = float(tau_chamber_s)
        self.engine_out_idx = engine_out_idx
        self.delay_steps = max(1, round(valve_delay_s / dt))
        self.reset(m_prop_init)

    def reset(self, m_prop_init: float | None = None) -> None:
        if m_prop_init is not None:
            self.m_prop_init = float(m_prop_init)
        self.m_prop = self.m_prop_init
        self.thrust_actual = 0.0
        self.thrust_cmd = 0.0
        self.n_eng_active = 0
        self._delay_buf: deque[float] = deque([0.0] * self.delay_steps, maxlen=self.delay_steps)
        self.last_isp = self.isp_nom_s

    def n_max_available(self) -> int:
        return 2 if self.engine_out_idx is not None else 3

    def limits(self, n_eng: int) -> tuple[float, float]:
        n = int(np.clip(n_eng, 0, self.n_max_available()))
        if n == 0:
            return 0.0, 0.0
        return n * self.min_throttle * self.thrust_each_n, n * self.thrust_each_n

    def current_isp(self, thrust_n: float, n_eng: int, p_amb_pa: float = 101_325.0) -> float:
        if n_eng <= 0 or thrust_n <= 1.0:
            return self.isp_nom_s
        thr = float(np.clip(thrust_n / max(n_eng * self.thrust_each_n, 1.0), 0.0, 1.0))
        # Vacuum gain (327 s SL -> ~350 s vac) + ~5% deep-throttle Isp loss
        vac_bonus = 23.0 * (1.0 - float(np.clip(p_amb_pa / 101_325.0, 0.0, 1.0)))
        thr_loss = 0.052 * ((1.0 - thr) / max(1.0 - self.min_throttle, 0.1))
        return (self.isp_nom_s + vac_bonus) * (1.0 - thr_loss)

    def step(self, thrust_cmd_n: float, n_eng: int, p_amb_pa: float = 101_325.0) -> float:
        n_eng = int(np.clip(n_eng, 0, self.n_max_available()))
        self.n_eng_active = n_eng
        t_min, t_max = self.limits(n_eng)
        if n_eng == 0 or thrust_cmd_n <= 1.0 or self.m_prop <= 0.0:
            cmd_clamped = 0.0
        else:
            cmd_clamped = float(np.clip(thrust_cmd_n, t_min, t_max))
            # Soft depletion taper over final 80 kg instead of instant snap to zero
            if self.m_prop < 80.0:
                cmd_clamped *= self.m_prop / 80.0
        self.thrust_cmd = cmd_clamped
        self._delay_buf.append(cmd_clamped)
        t_delayed = self._delay_buf[0]
        alpha = self.dt / max(self.tau_chamber_s, self.dt)
        self.thrust_actual = max(0.0, self.thrust_actual + alpha * (t_delayed - self.thrust_actual))
        if self.thrust_actual > 1.0 and self.m_prop > 0.0:
            isp = self.current_isp(self.thrust_actual, n_eng, p_amb_pa)
            self.last_isp = isp
            dm = (self.thrust_actual / (isp * G0)) * self.dt
            self.m_prop = max(0.0, self.m_prop - dm)
        if self.m_prop <= 0.0 and self.thrust_actual < 1e3:
            self.thrust_actual = 0.0
        return self.thrust_actual


# ============================================================================
# Continuous-ARE Attitude LQR (scaled dynamically to live 1:1 SI inertia)
# ============================================================================
def build_lqr_gain(I_xy: float, I_z: float) -> np.ndarray:
    """Returns K_lqr (3x6) mapping [e_att (rad), w_err (rad/s)] -> tau_des (N*m)."""
    A = np.zeros((6, 6), dtype=float)
    A[:3, 3:] = np.eye(3)
    B = np.zeros((6, 3), dtype=float)
    B[3:, :] = np.diag([1.0 / max(I_xy, 1.0), 1.0 / max(I_xy, 1.0), 1.0 / max(I_z, 1.0)])
    # Scaled weights yield ~2.0-2.5 rad/s closed-loop bandwidth, zeta ~1.05 for V3 Ship
    w_xy = I_xy * 5.0
    w_z = I_z * 2.5
    Q = np.diag([w_xy * 2.8, w_xy * 2.8, w_z * 1.8, w_xy * 0.9, w_xy * 0.9, w_z * 0.6])
    R = np.diag([1.0 / max(I_xy, 1.0), 1.0 / max(I_xy, 1.0), 2.5 / max(I_z, 1.0)])
    P = solve_continuous_are(A, B, Q, R)
    return np.linalg.inv(R) @ B.T @ P


def build_hover_trans_lqr(
    mass_kg: float,
    I_xy: float,
    L_tvc: float,
    q_x: float = 0.025,
    q_v: float = 0.16,
    q_th: float = 1.0,
    q_om: float = 0.5,
    r_u: float = 35.0,
) -> tuple[float, float, float, float]:
    """4-state [x, vx, theta, omega] LQR including TVC non-minimum-phase lateral kick."""
    m_use = max(float(mass_kg), 1.0)
    I_use = max(float(I_xy), 1.0)
    L_use = max(float(L_tvc), 4.0)
    A = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, G0,  0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
    ], dtype=float)
    B = np.array([[0.0], [-(I_use / (m_use * L_use))], [0.0], [1.0]], dtype=float)
    Q = np.diag([q_x, q_v, q_th, q_om])
    R = np.array([[r_u]], dtype=float)
    P = solve_continuous_are(A, B, Q, R)
    K = (np.linalg.inv(R) @ B.T @ P)[0]
    k_x, k_v, k_th, k_om = float(K[0]), float(K[1]), float(K[2]), float(K[3])
    if not (np.all(np.isfinite(K)) and k_x > 0.0 and k_v > 0.0 and k_th > 0.0 and k_om > 0.0):
        return (0.0141, 0.089, 2.03, 2.84)
    return (k_x, k_v, k_th, k_om)


# ============================================================================
# Long-Range Bellyflop Glide Guidance (fixed dt_outer bug + V3 keyhole)
# ============================================================================
class LongRangeGlideGuidance:
    """Closed-loop bellyflop yaw-pitch guidance steering toward the FLIP keyhole."""

    def __init__(
        self,
        keyhole_xy: tuple[float, float] = (8.0, 0.0),
        dt_outer: float = DT_OUTER,
        max_tilt_deg: float = 12.0,
    ):
        self.target_xy = np.array(keyhole_xy, dtype=float)
        self.dt_outer = float(dt_outer)
        self.max_tilt_rad = math.radians(max_tilt_deg)
        self.reset()

    def reset(self) -> None:
        self.wind_int_xy = np.zeros(2, dtype=float)
        self._a_xy_filt = np.zeros(2, dtype=float)
        self._dyaw_rad = 0.0
        self.yaw_des_rad = CATCH_YAW_RAD

    def compute_leeward_dir(
        self,
        pos_w: np.ndarray,
        vel_w: np.ndarray,
        alt_above_rail: float,
        dt: float | None = None,
    ) -> np.ndarray:
        dt_use = self.dt_outer if dt is None else float(dt)
        err_xy = self.target_xy - pos_w[:2]
        vz_mag = max(abs(float(vel_w[2])), 15.0)
        t_rem = float(np.clip((alt_above_rail - 360.0) / vz_mag, 3.5, 60.0))

        # Match natural bellyflop glide pace (avoids early dive + late overshoot)
        v_des_xy = np.clip(err_xy / max(0.85 * t_rem, 4.0), -18.0, 18.0)
        a_raw = 0.35 * (v_des_xy - vel_w[:2])

        # Anti-windup wind integrator (only integrate small errors when unsaturated)
        a_max = G0 * math.tan(self.max_tilt_rad)
        if float(np.linalg.norm(err_xy)) < 40.0 and float(np.linalg.norm(self._a_xy_filt)) < 0.85 * a_max:
            self.wind_int_xy = np.clip(self.wind_int_xy + 0.008 * err_xy * dt_use, -0.8, 0.8)
        a_raw = a_raw + 0.10 * self.wind_int_xy

        # Slew-limit and immediately clamp internal state (prevents slew windup)
        da = a_raw - self._a_xy_filt
        dn = float(np.linalg.norm(da))
        max_step = 2.0 * dt_use
        if dn > max_step and dn > 1e-9:
            da *= max_step / dn
        a_xy = self._a_xy_filt + da
        am = float(np.linalg.norm(a_xy))
        if am > a_max and am > 1e-9:
            a_xy *= a_max / am
        self._a_xy_filt = a_xy

        # Smooth yaw-pitch crossrange steering (axisymmetric crossflow ignores pure roll!)
        ax_c, ay_c = float(a_xy[0]), float(a_xy[1])
        dyaw_raw = math.atan2(ay_c * math.tanh(ax_c / 0.5), max(abs(ax_c), 0.7))
        dyaw_raw = float(np.clip(dyaw_raw, -math.radians(30.0), math.radians(30.0)))
        dyaw_fade = float(np.clip((alt_above_rail - 430.0) / 140.0, 0.0, 1.0))
        dyaw_tgt = dyaw_raw * dyaw_fade
        max_dyaw = math.radians(15.0) * dt_use
        self._dyaw_rad += float(np.clip(dyaw_tgt - self._dyaw_rad, -max_dyaw, max_dyaw))
        self.yaw_des_rad = CATCH_YAW_RAD + self._dyaw_rad

        # Pure-pitch command along yaw_des_rad (zero parasitic roll flap saturation)
        cd, sd = math.cos(self._dyaw_rad), math.sin(self._dyaw_rad)
        a_along = float(np.clip(ax_c * cd + ay_c * sd, -a_max, a_max))
        n_up = np.array([a_along * cd, a_along * sd, G0], dtype=float)
        return n_up / float(np.linalg.norm(n_up))


# ============================================================================
# Analytic Two-Stage Hover Solver (V3 port of ship_gnc.py LCVxHoverSolver)
# ============================================================================
class LCVxHoverSolver:
    """Two-stage analytic ZEM/ZEV + hover-gate solver with tower keep-out & MAX_G_LOAD."""

    def __init__(self, dt_outer: float = DT_OUTER, max_g_load: float = MAX_G_LOAD):
        self.dt_outer = float(dt_outer)
        self.max_g_load = float(max_g_load)
        self.reset()

    def reset(self) -> None:
        self._hover_locked = False
        self._a_xy_filt = np.zeros(2, dtype=float)
        self.last_stage = "APPROACH"

    def evaluate_burn_phase(
        self,
        phase: str,
        t_in: float,
        pin_z: float,
        vz: float,
        tilt_deg: float,
        mass_kg: float,
        n_max_avail: int,
        pin_pos: np.ndarray | None = None,
        vel_w: np.ndarray | None = None,
    ) -> str:
        """Physics + lateral-gated 3 -> 2 -> 1 staging (keeps 2 SL until centered over pad)."""
        alt_above = max(0.0, pin_z - RAIL_Z_TOP_W)
        lat_err = float(np.linalg.norm(pin_pos[:2] - HOVER_TARGET[:2])) if pin_pos is not None else 0.0
        vxy = float(np.hypot(vel_w[0], vel_w[1])) if vel_w is not None else 0.0
        if phase == "BURN_3" and n_max_avail >= 3:
            a_net_2 = (2.0 * 0.90 * THRUST_SL_NOM_N / mass_kg) - G0
            if (
                t_in >= 3.5
                and tilt_deg < 24.0
                and a_net_2 > 8.0
                and (
                    (vz > -28.0 and lat_err <= 28.0 and alt_above <= 190.0)
                    or vz > -18.0
                    or (t_in >= 6.5 and vz > -26.0 and alt_above <= 220.0)
                )
            ):
                return "BURN_2"
        elif phase == "BURN_2":
            a_net_1 = (0.90 * THRUST_SL_NOM_N / mass_kg) - G0
            d_stop_1 = (min(0.0, vz) ** 2) / max(2.0 * a_net_1, 1.0)
            aligned_drop = (
                t_in >= 2.0
                and alt_above <= 20.0
                and alt_above > 1.25 * d_stop_1
                and vz > -8.5
                and tilt_deg < 8.0
                and lat_err <= 2.5
                and vxy <= 1.8
                and a_net_1 > 3.5
            )
            low_commit = (
                t_in >= 1.5
                and alt_above <= 14.0
                and alt_above > 1.15 * d_stop_1
                and vz > -6.5
                and tilt_deg < 10.0
                and lat_err <= 4.5
                and vxy <= 2.5
                and a_net_1 > 3.5
            )
            if aligned_drop or low_commit:
                return "BURN_1"
        return phase

    def solve(
        self,
        pos_ship: np.ndarray,
        vel_ship: np.ndarray,
        pin_pos: np.ndarray,
        mass_kg: float,
        t_min: float,
        t_max: float,
        n_eng: int,
        dt: float | None = None,
    ) -> np.ndarray:
        dt_use = self.dt_outer if dt is None else float(dt)
        alt_above = max(0.0, float(pin_pos[2]) - RAIL_Z_TOP_W)
        lat_err_vec = HOVER_TARGET[:2] - pin_pos[:2]
        lat_err = float(np.linalg.norm(lat_err_vec))
        v_xy_mag = float(np.linalg.norm(vel_ship[:2]))
        vz = float(vel_ship[2])

        # Fixed hover-gate latch: lock into Stage 2 once upright, slow, and centered over the slot
        hover_alt = 6.0
        if (
            not self._hover_locked
            and n_eng == 1
            and alt_above < hover_alt + 4.0
            and abs(vz) < 4.0
            and lat_err < 1.6
            and v_xy_mag < 1.8
        ):
            self._hover_locked = True

        # Max thrust respects both engine rating and structural MAX_G_LOAD
        t_cap = min(t_max, self.max_g_load * mass_kg * G0)

        dp = pin_pos - pos_ship
        dp_n = float(np.linalg.norm(dp))
        z_hat = (dp / dp_n) if dp_n > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=float)
        tilt_est_rad = math.acos(float(np.clip(z_hat[2], -1.0, 1.0)))
        tilt_est_deg = math.degrees(tilt_est_rad)

        # Cliff-free vertical law: never drop hover altitude just because pos_ship passes x=0 while tilted
        if self._hover_locked:
            self.last_stage = "SLOT_DESCEND"
            vz_des = -float(np.clip(1.80 + 3.40 * (alt_above / hover_alt), 1.80, 5.20))
            a_z = G0 + 3.2 * (vz_des - vz)
            th_cap_rad = math.radians(5.0)
            f_z_req = mass_kg * a_z
        else:
            self.last_stage = "HOVER_ARREST"
            upright_c = (
                float(np.clip((8.0 - tilt_est_deg) / 5.0, 0.0, 1.0))
                * float(np.clip((3.0 - lat_err) / 2.0, 0.0, 1.0))
            )
            base_off = (1.0 - upright_c) * hover_alt + upright_c * min(hover_alt, max(1.5, alt_above))
            far_xy = max(float(np.linalg.norm(pos_ship[:2] - HOVER_TARGET[:2])), lat_err)
            extra_off = min(5.0, 0.35 * max(0.0, far_xy - 5.0)) if alt_above < 35.0 else 0.0
            z_err = (RAIL_Z_TOP_W + base_off + extra_off) - float(pin_pos[2])

            a_avail_net = max(2.0, (0.85 * t_cap / mass_kg) - G0)
            a_brk = min(0.72 * a_avail_net, 14.0 if alt_above > 120.0 else (8.0 if alt_above > 45.0 else 4.2))
            if z_err <= 0.0:
                vz_des = -min(120.0, math.sqrt(2.0 * a_brk * (-z_err)))
            else:
                vz_des = min(2.0, 0.8 * z_err)

            kp_z = 2.2 if alt_above > 40.0 else 2.6
            a_z = G0 + kp_z * (vz_des - vz)

            tilt_deg_cap = float(np.interp(alt_above, [8.0, 22.0, 90.0, 350.0], [7.0, 24.0, 26.0, 30.0]))
            th_cap_rad = math.radians(tilt_deg_cap)
            f_z_req = mass_kg * a_z

            # Keep hover thrust floor alive while translating or tilted, cosine-compensated, and cap 1-eng surge
            if alt_above < 60.0 and (v_xy_mag > 2.0 or tilt_est_deg > 8.0 or lat_err > 2.0):
                f_z_req = max(f_z_req, 0.88 * mass_kg * G0)
            f_z_req = f_z_req / max(0.80, math.cos(min(tilt_est_rad, math.radians(32.0))))
            if n_eng == 1 and alt_above > 15.0 and vz > -4.0:
                f_z_req = min(f_z_req, 1.35 * mass_kg * G0)

        # Hoverslam floor stays uncapped if vertical stopping distance is tight
        a_net_cur = max(1.0, (0.94 * t_cap / mass_kg) - G0)
        d_stop_cur = (min(0.0, vz) ** 2) / (2.0 * a_net_cur)
        if alt_above <= 1.35 * d_stop_cur:
            f_z_req = max(f_z_req, 0.92 * t_cap * math.cos(th_cap_rad))

        thr_cmd = float(np.clip(f_z_req, t_min, t_cap))

        # 4-state NMP-aware hover-translation LQR tilt reference:
        # Capping ||e_vec|| at v_cap * (k_v / k_x) naturally caps cruise speed at <= 24 m/s with zero corner
        k_x, k_v, k_th, _ = getattr(self, "_trans_k", (0.0141, 0.089, 2.03, 2.84))
        pos_ref = pin_pos[:2] if self._hover_locked else pos_ship[:2]
        e_vec = (pos_ref - HOVER_TARGET[:2]).astype(float)
        e_norm = float(np.linalg.norm(e_vec))
        e_cap_v = 24.0 * (k_v / k_x)
        if e_norm > e_cap_v and e_norm > 1e-9:
            e_vec *= e_cap_v / e_norm

        th_d = -(k_x * e_vec + k_v * vel_ship[:2]) / k_th

        # Gentle damped carriage keep-out guard (never slingshots east once vx >= 1.2 m/s)
        x_west = min(float(pos_ship[0]), float(pin_pos[0])) - R_HULL
        clr = x_west - CARRIAGE_EAST_X
        vx = float(vel_ship[0])
        if clr < CARRIAGE_CLEAR_MARGIN and vx < 1.2:
            pen = CARRIAGE_CLEAR_MARGIN - clr
            a_push = min(0.65 * pen + max(0.0, -vx) * 1.2 - max(0.0, vx) * 1.1, 3.5)
            th_d[0] = max(float(th_d[0]), math.atan2(max(0.0, a_push), G0))

        th_mag = float(np.linalg.norm(th_d))
        if th_mag > th_cap_rad and th_mag > 1e-9:
            th_d = th_d * (th_cap_rad / th_mag)
            th_mag = th_cap_rad

        if th_mag > 1e-9:
            z_xy = (th_d / th_mag) * math.sin(th_mag)
            z_z = math.cos(th_mag)
        else:
            z_xy = np.zeros(2, dtype=float)
            z_z = 1.0

        return thr_cmd * np.array([float(z_xy[0]), float(z_xy[1]), float(z_z)], dtype=float)


# ============================================================================
# Simulated Sensor Suite + 15-State ShadowESEKF (lag & warm-up fixes)
# ============================================================================
class SimulatedSensorSuite:
    def __init__(self, rng: np.random.Generator, dt: float = DT_SIM, gps_delay_s: float = 0.040):
        self.rng = rng
        self.dt = float(dt)
        self.gps_delay_steps = max(1, round(gps_delay_s / dt))
        self.reset()

    def reset(self) -> None:
        self.gps_buffer: deque[tuple[np.ndarray, np.ndarray, float]] = deque(maxlen=self.gps_delay_steps + 1)
        self.b_gyro = np.zeros(3, dtype=float)
        self.b_accel = np.zeros(3, dtype=float)
        self._last_imu = (np.zeros(3), np.array([0.0, 0.0, G0]))

    def push_truth(self, pos_w: np.ndarray, vel_w: np.ndarray, R_wb: np.ndarray) -> None:
        yaw = math.atan2(float(R_wb[1, 1]), float(R_wb[0, 1]))
        self.gps_buffer.append((pos_w.copy(), vel_w.copy(), yaw))

    def read_imu(self, spec_force_b: np.ndarray, omega_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.b_gyro += self.rng.normal(0.0, 1.5e-5, 3) * math.sqrt(self.dt)
        self.b_accel += self.rng.normal(0.0, 1.5e-4, 3) * math.sqrt(self.dt)
        gyro_m = omega_b + self.b_gyro + self.rng.normal(0.0, 0.002, 3)
        acc_m = spec_force_b + self.b_accel + self.rng.normal(0.0, 0.03, 3)
        self._last_imu = (gyro_m, acc_m)
        return gyro_m, acc_m

    def read_rtk_gps(self, fallback_pos: np.ndarray, fallback_vel: np.ndarray, fallback_yaw: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        if not self.gps_buffer:
            return fallback_pos.copy(), fallback_vel.copy(), fallback_yaw, 0.0
        p_raw, v_raw, yaw_raw = self.gps_buffer[0]
        actual_delay = (len(self.gps_buffer) - 1) * self.dt
        p_m = p_raw + self.rng.normal(0.0, 0.03, 3)
        v_m = v_raw + self.rng.normal(0.0, 0.02, 3)
        yaw_m = wrap_pi(yaw_raw + float(self.rng.normal(0.0, math.radians(0.4))))
        return p_m, v_m, yaw_m, actual_delay

    def read_radar_altimeter(self, z_true: float, vz_true: float) -> tuple[float, float]:
        return (
            z_true + float(self.rng.normal(0.0, 0.08)),
            vz_true + float(self.rng.normal(0.0, 0.06)),
        )


class ShadowESEKF:
    """15-state error-state EKF: [dp, dv, dtheta, dba, dbg]."""

    def __init__(self):
        self.p = np.zeros(3, dtype=float)
        self.v = np.zeros(3, dtype=float)
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self.ba = np.zeros(3, dtype=float)
        self.bg = np.zeros(3, dtype=float)
        self.P = np.eye(15, dtype=float) * 1e-2
        self._last_a_w = np.zeros(3, dtype=float)
        self._last_w_b = np.zeros(3, dtype=float)

    def reset(self, p0: np.ndarray, v0: np.ndarray, q0: np.ndarray) -> None:
        self.p = p0.copy()
        self.v = v0.copy()
        self.q = quat_norm(q0.copy())
        self.ba[:] = 0.0
        self.bg[:] = 0.0
        self.P = np.diag([0.04] * 3 + [0.02] * 3 + [1e-3] * 3 + [1e-3] * 3 + [1e-4] * 3)
        self._last_a_w[:] = 0.0
        self._last_w_b[:] = 0.0

    def predict(self, gyro_m: np.ndarray, acc_m: np.ndarray, dt: float) -> None:
        w = gyro_m - self.bg
        f_b = acc_m - self.ba
        R = quat_to_rotmat(self.q)
        a_w = R @ f_b + np.array([0.0, 0.0, -G0], dtype=float)
        self._last_a_w = a_w
        self._last_w_b = w

        self.p = self.p + self.v * dt + 0.5 * a_w * (dt * dt)
        self.v = self.v + a_w * dt
        self.q = quat_mul(self.q, rotvec_to_quat(w * dt))

        F = np.eye(15, dtype=float)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -R @ skew(f_b) * dt
        F[3:6, 9:12] = -R * dt
        F[6:9, 6:9] = np.eye(3) - skew(w) * dt
        F[6:9, 12:15] = -np.eye(3) * dt

        # Q_d properly scaled by dt
        Q = np.diag(
            [1e-6 * dt] * 3
            + [2e-3 * dt] * 3
            + [5e-5 * dt] * 3
            + [5e-6 * dt] * 3
            + [5e-7 * dt] * 3
        )
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    def _apply_update(self, H: np.ndarray, y: np.ndarray, Rm: np.ndarray) -> None:
        S = H @ self.P @ H.T + Rm
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ y
        self.p += dx[0:3]
        self.v += dx[3:6]
        self.q = quat_mul(self.q, rotvec_to_quat(dx[6:9]))
        self.ba += dx[9:12]
        self.bg += dx[12:15]
        I_KH = np.eye(15, dtype=float) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ Rm @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    def update_gps_and_heading(
        self,
        p_gps: np.ndarray,
        v_gps: np.ndarray,
        yaw_gps: float,
        delay_s: float,
    ) -> None:
        # 2nd-order pos + yaw-rate delay compensation (fixes 40 ms lag bias)
        p_comp = p_gps + v_gps * delay_s + 0.5 * self._last_a_w * (delay_s * delay_s)
        v_comp = v_gps + self._last_a_w * delay_s
        R = quat_to_rotmat(self.q)
        denom = float(R[0, 1] ** 2 + R[1, 1] ** 2)
        if denom > 1e-4:
            yaw_est = math.atan2(float(R[1, 1]), float(R[0, 1]))
            dR01 = np.array([R[0, 2], 0.0, -R[0, 0]], dtype=float)
            dR11 = np.array([R[1, 2], 0.0, -R[1, 0]], dtype=float)
            H_yaw = (R[0, 1] * dR11 - R[1, 1] * dR01) / denom
            yaw_comp = wrap_pi(yaw_gps + float(self._last_w_b[2]) * delay_s)
            H = np.zeros((7, 15), dtype=float)
            H[0:3, 0:3] = np.eye(3)
            H[3:6, 3:6] = np.eye(3)
            H[6, 6:9] = H_yaw
            y = np.concatenate((p_comp - self.p, v_comp - self.v, [wrap_pi(yaw_comp - yaw_est)]))
            Rm = np.diag([0.05 ** 2] * 3 + [0.04 ** 2] * 3 + [math.radians(0.8) ** 2])
        else:
            H = np.zeros((6, 15), dtype=float)
            H[0:3, 0:3] = np.eye(3)
            H[3:6, 3:6] = np.eye(3)
            y = np.concatenate((p_comp - self.p, v_comp - self.v))
            Rm = np.diag([0.05 ** 2] * 3 + [0.04 ** 2] * 3)
        self._apply_update(H, y, Rm)

    def update_radar(self, z_m: float, vz_m: float) -> None:
        H = np.zeros((2, 15), dtype=float)
        H[0, 2] = 1.0
        H[1, 5] = 1.0
        y = np.array([z_m - self.p[2], vz_m - self.v[2]], dtype=float)
        Rm = np.diag([0.12 ** 2, 0.08 ** 2])
        self._apply_update(H, y, Rm)


# ============================================================================
# Model-Keyed 20-Nozzle Leeward RCS Controller (zeros cleanly on CAUGHT)
# ============================================================================
def _get_rcs_sites(model: mujoco.MjModel) -> list[tuple[str, int, np.ndarray, np.ndarray]]:
    key = id(model)
    if key in _RCS_CACHE:
        return _RCS_CACHE[key]
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ship_v3")
    p0 = data.xpos[bid].copy() if bid >= 0 else np.zeros(3)
    R0 = data.xmat[bid].reshape(3, 3).copy() if bid >= 0 else np.eye(3)
    sites: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    for sid in range(model.nsite):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, sid) or ""
        if nm.startswith("rcs_"):
            pos_b = R0.T @ (data.site_xpos[sid] - p0)
            exhaust_b = R0.T @ data.site_xmat[sid].reshape(3, 3)[:, 2]
            thrust_dir_b = -exhaust_b / max(float(np.linalg.norm(exhaust_b)), 1e-9)
            sites.append((nm, sid, pos_b, thrust_dir_b))
    _RCS_CACHE[key] = sites
    return sites


class LeewardRCSController:
    """Fast positive-span torque allocator across ship_v3.xml's 20 leeward nozzles."""

    def __init__(self, model: mujoco.MjModel, f_max_per_nozzle_n: float = 1_000.0):
        self.sites = _get_rcs_sites(model)
        self.f_max = float(f_max_per_nozzle_n)

    def allocate(
        self,
        phase: str,
        tau_des_b: np.ndarray,
        com_b: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        # Fixes 1:20 apply_dual_rcs bug: guarantee zero RCS force/torque once CAUGHT
        if phase == "CAUGHT" or not self.sites:
            return np.zeros(3), np.zeros(3), {}
        B = np.zeros((3, len(self.sites)), dtype=float)
        for j, (_, _, pos_b, fdir_b) in enumerate(self.sites):
            B[:, j] = np.cross(pos_b - com_b, fdir_b)
        # Positive-projection weighting (microseconds at 500 Hz)
        scores = B.T @ tau_des_b
        norm_sq = np.sum(B * B, axis=0) + 1e-6
        u = np.clip(scores / (norm_sq * max(len(self.sites) * 0.25, 1.0)), 0.0, self.f_max)
        # Rescale to avoid over-torquing
        tau_raw = B @ u
        t_des_n = float(np.linalg.norm(tau_des_b))
        t_raw_n = float(np.linalg.norm(tau_raw))
        if t_raw_n > t_des_n and t_raw_n > 1e-6:
            u *= t_des_n / t_raw_n
        f_tot = np.zeros(3, dtype=float)
        tau_tot = np.zeros(3, dtype=float)
        levels: dict[str, float] = {}
        for j, (nm, _, pos_b, fdir_b) in enumerate(self.sites):
            if u[j] > 1e-2:
                fj = u[j] * fdir_b
                f_tot += fj
                tau_tot += np.cross(pos_b - com_b, fj)
                levels[nm] = float(u[j] / self.f_max)
        return f_tot, tau_tot, levels


# ============================================================================
# Safe Plume Controller (fixes cylinder/capsule size[1] & RCS sweep bug)
# ============================================================================
class ExhaustPlumeControllerV3:
    def __init__(self, model: mujoco.MjModel):
        self.geoms: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        for gid in range(model.ngeom):
            nm = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
            if nm.startswith("plume_sl_") or nm.startswith("ship_plume_") or "diamond" in nm:
                self.geoms.append((gid, int(model.geom_type[gid]), model.geom_rgba[gid].copy(), model.geom_size[gid].copy()))

    @staticmethod
    def _scale_size(gtype: int, orig: np.ndarray, throttle: float) -> np.ndarray:
        s = orig.copy()
        if gtype in (int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)):
            s *= 0.45 + 0.55 * throttle
        elif gtype in (int(mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_CAPSULE)):
            # Fixes 1:20 ExhaustPlumeController bug: half-length is size[1], NOT size[2]
            s[0] *= 0.65 + 0.35 * throttle
            s[1] *= 0.35 + 0.65 * throttle
        return s

    def update(self, model: mujoco.MjModel, thrust_n: float, thrust_max_n: float) -> None:
        thr = float(np.clip(thrust_n / max(thrust_max_n, 1.0), 0.0, 1.0)) if thrust_n > 1.0 else 0.0
        for gid, gtype, rgba0, size0 in self.geoms:
            if thr <= 0.0:
                model.geom_rgba[gid, 3] = 0.0
                model.geom_size[gid] = size0 * 0.01
            else:
                model.geom_rgba[gid] = rgba0
                model.geom_rgba[gid, 3] = rgba0[3] * (0.45 + 0.55 * thr)
                model.geom_size[gid] = self._scale_size(gtype, size0, thr)


# ============================================================================
# Pad 2 Tower Chopstick Controller
# ============================================================================
class Pad2TowerController:
    """Opens arms >= 24 deg while aft flaps pass z=110 m, closes smoothly onto catch pins."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.closing = False
        self.close_timer = 0.0
        self.arm_open_rad = ARM_OPEN_ANGLE_RAD

    def update(self, pin_pos: np.ndarray, phase: str, dt: float) -> tuple[float, float, str]:
        if phase == "CAUGHT":
            self.arm_open_rad = ARM_CLOSE_ANGLE_RAD
            return 0.0, 0.0, "LOCKED"
        alt_above = float(pin_pos[2]) - RAIL_Z_TOP_W
        err_xy = float(np.linalg.norm(pin_pos[:2] - HOVER_TARGET[:2]))
        if not self.closing and phase in ("BURN_2", "BURN_1") and alt_above <= 10.0 and err_xy <= 0.65:
            self.closing = True
        if self.closing:
            self.close_timer = min(ARM_CLOSE_SEC, self.close_timer + dt)
            a = self.close_timer / ARM_CLOSE_SEC
            self.arm_open_rad = (1.0 - a) * ARM_OPEN_ANGLE_RAD + a * ARM_CLOSE_ANGLE_RAD
            state = "LOCKED" if a >= 1.0 else "CLOSING"
        else:
            # Slightly widen clearance if still high, hold 24 deg past aft-flap crossing
            self.arm_open_rad = ARM_OPEN_ANGLE_RAD
            state = "OPEN"
        return self.arm_open_rad, -self.arm_open_rad, state


# ============================================================================
# Trim Flap Mixer (Tikhonov-damped Jacobian with +eps flip at q_lo)
# ============================================================================
def solve_flap_trim(
    plant: ShipV3Plant,
    v_rel_b: np.ndarray,
    w_b: np.ndarray,
    rho: float,
    a_snd: float,
    com_b: np.ndarray,
    tau_des_b: np.ndarray,
    q_cur: dict[str, float],
    dt: float,
) -> dict[str, float]:
    _, tau0, _ = plant.compute_aero(v_rel_b, w_b, rho, a_snd, q_cur, com_b)
    names = [fl.name for fl in plant.flaps]
    J = np.zeros((3, 4), dtype=float)
    eps = math.radians(2.0)
    for j, nm in enumerate(names):
        qp = dict(q_cur)
        # Flip perturbation sign to +eps when at lower limit so Jacobian never collapses
        step = eps if qp[nm] <= FLAP_Q_LO + 1e-3 else -eps
        qp[nm] = float(np.clip(qp[nm] + step, FLAP_Q_LO, FLAP_Q_HI))
        _, tp, _ = plant.compute_aero(v_rel_b, w_b, rho, a_snd, qp, com_b)
        J[:, j] = (tp - tau0) / step
    lam = max(1e6, 0.05 * float(np.trace(J.T @ J)) / 4.0)
    dq = np.linalg.solve(J.T @ J + lam * np.eye(4), J.T @ (tau_des_b - tau0))
    dq_lim = FLAP_RATE_MAX * dt
    q_next: dict[str, float] = {}
    for j, nm in enumerate(names):
        step = float(np.clip(dq[j], -dq_lim, dq_lim))
        q_next[nm] = float(np.clip(q_cur[nm] + step, FLAP_Q_LO, FLAP_Q_HI))
    return q_next


# ============================================================================
# Unified Closed-Loop Guidance Executive
# ============================================================================
@dataclass
class GNCCommand:
    phase: str
    submode: str
    n_eng: int
    thrust_cmd_n: float
    tau_tvc_b: np.ndarray
    tau_rcs_b: np.ndarray
    q_des: np.ndarray
    flap_cmd: dict[str, float]
    tilt_deg: float
    arm_open_deg: float
    tower_state: str


class ShipV3GNCExecutive:
    """Runs BELLYFLOP -> FLIP -> BURN_3 -> BURN_2 -> BURN_1 -> CAUGHT using ship_gnc.py architecture."""

    def __init__(
        self,
        plant: ShipV3Plant,
        engine_out_idx: int | None = None,
        keyhole_xy: tuple[float, float] = (5.0, 0.0),
    ):
        self.plant = plant
        self.engine_out_idx = engine_out_idx
        self.glide = LongRangeGlideGuidance(keyhole_xy=keyhole_xy, dt_outer=DT_OUTER)
        self.hover = LCVxHoverSolver(dt_outer=DT_OUTER, max_g_load=MAX_G_LOAD)
        self.tower = Pad2TowerController()
        self.rcs = LeewardRCSController(plant.model)
        self.reset()

    def reset(self) -> None:
        self.phase = "BELLYFLOP"
        self.t_phase_enter = 0.0
        self.phase_times: dict[str, float] = {"BELLYFLOP": 0.0}
        self.glide.reset()
        self.hover.reset()
        self.tower.reset()
        # Start near neutral static bellyflop trim for 142 t
        self.flap_q = {
            "flap_aft_left": math.radians(-5.0),
            "flap_aft_right": math.radians(-5.0),
            "flap_fwd_left": math.radians(-55.0),
            "flap_fwd_right": math.radians(-55.0),
        }
        self._q_des = belly_vec_to_quat(np.array([0.0, 0.0, 1.0]), CATCH_YAW_RAD)
        self._thrust_cmd = 0.0
        self._n_eng = 0
        self._K_lqr = build_lqr_gain(float(self.plant.dry_I_b[1, 1]), float(self.plant.dry_I_b[2, 2]))

    def _enter(self, new_phase: str, t: float) -> None:
        self.phase = new_phase
        self.t_phase_enter = t
        self.phase_times[new_phase] = t

    def _braking_rate_torque(
        self,
        e_b: np.ndarray,
        w_b: np.ndarray,
        I_b: np.ndarray,
        alpha_avail_xy: float,
        w_max_xy: float,
        k_p_lin: float = 2.6,
        k_w: float = 4.2,
    ) -> np.ndarray:
        """Prevents flip/burn pendulum overshoot by capping angular rate to live braking accel."""
        w_des = np.zeros(3, dtype=float)
        for ax in (0, 1):
            ea = float(e_b[ax])
            mag = min(w_max_xy, k_p_lin * abs(ea), math.sqrt(2.0 * max(alpha_avail_xy, 0.25) * abs(ea)))
            w_des[ax] = math.copysign(mag, ea)
        ez = float(e_b[2])
        w_des[2] = float(np.clip(2.0 * ez, -0.45, 0.45))
        return I_b @ (k_w * (w_des - w_b))

    def step_outer(
        self,
        t: float,
        pos_nav: np.ndarray,
        vel_nav: np.ndarray,
        q_nav: np.ndarray,
        w_nav: np.ndarray,
        mass_kg: float,
        com_b: np.ndarray,
        I_b: np.ndarray,
        rho: float,
        a_snd: float,
        wind_w: np.ndarray,
        engine: Raptor3ClusterModel,
    ) -> None:
        R_nav = quat_to_rotmat(q_nav)
        pin_nav = pos_nav + R_nav[:, 2] * PIN_BOTTOM_LOCAL_Z
        alt_above = float(pin_nav[2]) - RAIL_Z_TOP_W
        tilt_deg = math.degrees(math.acos(float(np.clip(R_nav[2, 2], -1.0, 1.0))))
        t_in = t - self.t_phase_enter
        n_max_avail = engine.n_max_available()

        # Recompute LQR gain softly at 20 Hz for live inertia
        self._K_lqr = build_lqr_gain(float(I_b[1, 1]), float(I_b[2, 2]))

        # -------- Phase machine (strict elif prevents same-tick phase skips) --------
        if self.phase == "BELLYFLOP":
            n_ign = n_max_avail
            vz_abs = max(0.0, -float(vel_nav[2]))
            thr_plan = 0.56 if n_ign >= 3 else 0.68
            a_plan = max(6.0, (thr_plan * n_ign * THRUST_SL_NOM_N / mass_kg) - G0)
            h_stop = (vz_abs ** 2) / (2.0 * a_plan)
            h_flip = vz_abs * 1.6
            h_trig = max(340.0, h_stop + h_flip + 70.0)
            if alt_above <= h_trig:
                self._enter("FLIP", t)
                self._n_eng = n_ign
                self.hover.reset()
            else:
                x_lee_des = self.glide.compute_leeward_dir(pos_nav, vel_nav, alt_above, DT_OUTER)
                self._q_des = belly_vec_to_quat(x_lee_des, self.glide.yaw_des_rad)
                self._n_eng = 0
                self._thrust_cmd = 0.0
                # Braking-limited flap rate controller (stops 72/120 deg overshoot)
                e_b = att_err_body(q_nav, self._q_des)
                e_abs = np.abs(e_b)
                w_lim = np.minimum(0.14, np.minimum(1.6 * e_abs, np.sqrt(2.0 * 0.032 * e_abs)))
                w_des = np.sign(e_b) * w_lim
                tau_fl_des = I_b @ (3.5 * (w_des - w_nav))
                v_rel_b = R_nav.T @ (vel_nav - wind_w)
                self.flap_q = solve_flap_trim(self.plant, v_rel_b, w_nav, rho, a_snd, com_b, tau_fl_des, self.flap_q, DT_OUTER)

        elif self.phase == "FLIP":
            # Hold upright target with pure-pitch flip (no yaw twist)
            self._q_des = thrust_vec_to_quat(np.array([0.0, 0.0, 1.0]), CATCH_YAW_RAD)
            self._n_eng = n_max_avail
            # Low throttle while horizontal limits east drift; stronger once nose rises
            thr_frac = 0.25 if tilt_deg > 55.0 else (0.42 if n_max_avail >= 3 else 0.52)
            self._thrust_cmd = thr_frac * n_max_avail * THRUST_SL_NOM_N
            # Fold aft flaps leeward & open fwd flaps windward to assist flip rotation
            self.flap_q = {
                "flap_aft_left": math.radians(-70.0),
                "flap_aft_right": math.radians(-70.0),
                "flap_fwd_left": math.radians(15.0),
                "flap_fwd_right": math.radians(15.0),
            }
            if (tilt_deg <= 24.0 and abs(float(w_nav[1])) <= 0.55 and t_in >= 0.9) or t_in >= 3.8:
                next_burn = "BURN_2" if self.engine_out_idx is not None else "BURN_3"
                self._enter(next_burn, t)
                self.hover.reset()

        elif self.phase in ("BURN_3", "BURN_2", "BURN_1"):
            new_p = self.hover.evaluate_burn_phase(
                self.phase, t_in, float(pin_nav[2]), float(vel_nav[2]), tilt_deg, mass_kg, n_max_avail,
                pin_pos=pin_nav, vel_w=vel_nav,
            )
            if new_p != self.phase:
                self._enter(new_p, t)
            n_eng = 3 if self.phase == "BURN_3" else (2 if self.phase == "BURN_2" else 1)
            self._n_eng = min(n_eng, n_max_avail)
            t_min, t_max = engine.limits(self._n_eng)
            I_xy_live = float(I_b[1, 1])
            L_tvc_live = max(4.0, float(com_b[2]) - SL_THROAT_Z_B)
            k_trans = build_hover_trans_lqr(mass_kg, I_xy_live, L_tvc_live)
            self.hover._trans_k = k_trans
            self._K_lqr[0, 0] = self._K_lqr[1, 1] = I_xy_live * k_trans[2]
            self._K_lqr[0, 3] = self._K_lqr[1, 4] = I_xy_live * k_trans[3]
            f_des_w = self.hover.solve(
                pos_nav, vel_nav, pin_nav, mass_kg, t_min, t_max, self._n_eng, DT_OUTER
            )
            self._thrust_cmd = float(np.linalg.norm(f_des_w))
            self._q_des = thrust_vec_to_quat(f_des_w, CATCH_YAW_RAD)
            # Tuck flaps leeward during powered descent to stay clean of rails & cut drag spikes
            tuck = math.radians(-68.0 if alt_above > 35.0 else -72.0)
            self.flap_q = {nm: tuck for nm in FLAP_NAMES}

        elif self.phase == "CAUGHT":
            self._n_eng = 0
            self._thrust_cmd = 0.0
            self._q_des = thrust_vec_to_quat(np.array([0.0, 0.0, 1.0]), CATCH_YAW_RAD)

    def step_inner(
        self,
        t: float,
        q_nav: np.ndarray,
        w_nav: np.ndarray,
        pin_nav: np.ndarray,
        com_b: np.ndarray,
        I_b: np.ndarray,
        thrust_actual_n: float,
        n_eng_actual: int,
        dt: float = DT_SIM,
    ) -> GNCCommand:
        R_nav = quat_to_rotmat(q_nav)
        tilt_deg = math.degrees(math.acos(float(np.clip(R_nav[2, 2], -1.0, 1.0))))
        e_b = att_err_body(q_nav, self._q_des)
        arm_l_rad, _, tower_state = self.tower.update(pin_nav, self.phase, dt)

        tau_tvc = np.zeros(3, dtype=float)
        tau_rcs = np.zeros(3, dtype=float)

        if self.phase == "BELLYFLOP":
            _, tau_rcs, _ = self.rcs.allocate(self.phase, I_b @ (0.5 * e_b - 0.8 * w_nav), com_b)
        elif self.phase == "FLIP" or (self.phase in ("BURN_3", "BURN_2", "BURN_1") and tilt_deg > 18.0):
            # Braking-limited rate command scaled to live TVC angular accel
            L_tvc = max(1.0, float(com_b[2]) - SL_THROAT_Z_B)
            t_eff = max(thrust_actual_n, 0.25 * max(n_eng_actual, 1) * THRUST_SL_NOM_N)
            alpha_tvc = (t_eff * L_tvc * math.sin(TVC_MAX_RAD)) / max(float(I_b[1, 1]), 1.0)
            alpha_flap = 0.45 * max(0.0, math.sin(math.radians(tilt_deg))) if self.phase == "FLIP" else 0.0
            alpha_avail = 0.80 * alpha_tvc + alpha_flap
            w_max = 1.35 if self.phase == "FLIP" else 0.65
            tau_cmd = self._braking_rate_torque(e_b, w_nav, I_b, alpha_avail, w_max)
            tau_tvc = self.clamp_tvc_torque(tau_cmd, thrust_actual_n, n_eng_actual, com_b)
            # Small RCS assist for roll/fine damping during low-throttle flip
            _, tau_rcs, _ = self.rcs.allocate(self.phase, tau_cmd - tau_tvc, com_b)
        elif self.phase in ("BURN_3", "BURN_2", "BURN_1"):
            # Fine 500 Hz LQR attitude tracking (exact ship_gnc.py inner loop)
            x_err = np.concatenate((e_b, -w_nav))  # +Kp*e_b - Kd*w_nav
            tau_cmd = self._K_lqr @ x_err
            tau_tvc = self.clamp_tvc_torque(tau_cmd, thrust_actual_n, n_eng_actual, com_b)
            _, tau_rcs, _ = self.rcs.allocate(self.phase, np.array([0.0, 0.0, tau_cmd[2] - tau_tvc[2]]), com_b)
        # CAUGHT: both tau_tvc and tau_rcs remain strictly zero

        return GNCCommand(
            phase=self.phase,
            submode=self.hover.last_stage if self.phase.startswith("BURN") else self.phase,
            n_eng=self._n_eng,
            thrust_cmd_n=self._thrust_cmd,
            tau_tvc_b=tau_tvc,
            tau_rcs_b=tau_rcs,
            q_des=self._q_des.copy(),
            flap_cmd=dict(self.flap_q),
            tilt_deg=tilt_deg,
            arm_open_deg=math.degrees(arm_l_rad),
            tower_state=tower_state,
        )

    @staticmethod
    def clamp_tvc_torque(tau_cmd: np.ndarray, thrust_n: float, n_eng: int, com_b: np.ndarray) -> np.ndarray:
        if n_eng <= 0 or thrust_n <= 10.0:
            return np.zeros(3, dtype=float)
        L_tvc = max(1.0, float(com_b[2]) - SL_THROAT_Z_B)
        max_xy = thrust_n * math.sin(TVC_MAX_RAD) * L_tvc
        # Opposing roll limited to +/-9.5 deg for multi-engine bell clearance (15 deg single engine)
        roll_rad = TVC_MAX_RAD if n_eng == 1 else TVC_OPP_ROLL_MAX_RAD
        max_roll = thrust_n * math.sin(roll_rad) * SL_RING_R
        out = tau_cmd.copy()
        xy = float(np.linalg.norm(out[:2]))
        if xy > max_xy and xy > 1e-6:
            out[:2] *= max_xy / xy
        out[2] = float(np.clip(out[2], -max_roll, max_roll))
        return out
