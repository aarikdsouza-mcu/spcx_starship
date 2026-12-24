"""Starship V3 Pad 2 Catch Guidance: LCVx (HiGHS) + Receding-Horizon Linear MPC.

Body frame (+Z_b nose, -X_b windward TPS belly, +X_b leeward steel, +Y_b port).
World frame (+Z_w up, +X_w east away from Pad 2 tower at x=-21.0 m, +Y_w north).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional

import mujoco
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from physics.ship_v3_aero import (
    FLAP_NAMES,
    MIN_THROTTLE,
    R_HULL,
    THRUST_SL_NOM_N,
    ShipV3AeroModel,
)

# ==============================================================================
# Constants (Pad 2 + Ship V3 Geometry)
# ==============================================================================
G0 = 9.80665
ISP_SL_S = 327.0
ALPHA_ISP = 1.0 / (ISP_SL_S * G0)
Z_PIN_BOTTOM_B = 34.40 - 0.26                    # 34.14 m above ship_v3 origin
Z_RAIL_TOP_W = 110.00                            # Pad 2 chopstick rail top world Z
Z_SHIP_CATCH_W = Z_RAIL_TOP_W - Z_PIN_BOTTOM_B   # 75.86 m
X_TOWER_CENTER_W = -21.00
X_CARRIAGE_EAST_W = -11.88
RCS_MAX_N = 1000.0
GIMBAL_CONE_MAX_RAD = math.radians(12.0)         # Safe vs 10.1° opp-roll clearance
GIMBAL_ROLL_MAX_RAD = math.radians(9.0)


# ==============================================================================
# Quaternion / Frame Utilities (w, x, y, z)
# ==============================================================================
def q_norm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    return (q / n) if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def q_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def q_to_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q_norm(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ])


def R_to_q(R: np.ndarray) -> np.ndarray:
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
    return q_norm(q)


def frame_from_z_and_yref(z_des: np.ndarray, y_ref: np.ndarray = np.array([0.0, 1.0, 0.0])) -> np.ndarray:
    z = z_des / max(float(np.linalg.norm(z_des)), 1e-12)
    x = np.cross(y_ref, z)
    if np.linalg.norm(x) < 1e-5:
        x = np.cross(np.array([1.0, 0.0, 0.0]), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


def bellyflop_frame_from_leeward(
    x_lee_des: np.ndarray, nose_ref: np.ndarray = np.array([-1.0, 0.0, 0.0])
) -> np.ndarray:
    """Build body frame with +X_b along x_lee_des and +Z_b nose pointing toward nose_ref (-X_w)."""
    x = x_lee_des / max(float(np.linalg.norm(x_lee_des)), 1e-12)
    y = np.cross(nose_ref, x)
    if np.linalg.norm(y) < 1e-5:
        y = np.cross(np.array([0.0, 0.0, 1.0]), x)
    y = y / np.linalg.norm(y)
    z = np.cross(x, y)
    if z[0] > 0.0:
        z = -z
        y = -y
    return np.column_stack((x, y, z))


def att_err_body(q_wb: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    qe = R_to_q(q_to_R(q_wb).T @ R_des)
    if qe[0] < 0.0:
        qe = -qe
    v = qe[1:]
    sn = float(np.linalg.norm(v))
    return (2.0 * v) if sn < 1e-9 else v * (2.0 * math.atan2(sn, float(qe[0])) / sn)


def isa_atm(alt_m: float) -> tuple[float, float]:
    h = max(0.0, float(alt_m))
    if h <= 11000.0:
        T = 288.15 - 0.0065 * h
        P = 101325.0 * (T / 288.15) ** 5.255876
    else:
        T = 216.65
        P = 22632.06 * math.exp(-0.000157688 * (h - 11000.0))
    return P / (287.05287 * T), math.sqrt(1.4 * 287.05287 * T)


def _fibonacci_sphere(m: int = 28) -> np.ndarray:
    pts = []
    ga = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(m):
        y = 1.0 - (i / float(m - 1)) * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        th = ga * i
        pts.append([math.cos(th) * r, math.sin(th) * r, y])
    arr = np.asarray(pts, dtype=float)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return arr


_CONE_DIRS = _fibonacci_sphere(28)


def _solve_box_qp(
    H: np.ndarray, g: np.ndarray, lo: np.ndarray, hi: np.ndarray, iters: int = 65
) -> np.ndarray:
    """Fast Beck-Teboulle FISTA solver for min 0.5 x'Hx + g'x s.t. lo <= x <= hi."""
    n = H.shape[0]
    Hr = H + 1e-9 * np.eye(n)
    x_unc = -np.linalg.solve(Hr, g)
    if np.all(x_unc >= lo) and np.all(x_unc <= hi):
        return x_unc
    L = float(np.linalg.eigvalsh(Hr)[-1])
    if L < 1e-12:
        return np.clip(x_unc, lo, hi)
    inv_L = 1.0 / L
    x = np.clip(x_unc, lo, hi)
    y = x.copy()
    t = 1.0
    for _ in range(iters):
        xn = np.clip(y - inv_L * (Hr @ y + g), lo, hi)
        tn = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        y = xn + ((t - 1.0) / tn) * (xn - x)
        x = xn
        t = tn
    return x


def _ship_body_frame(aero: ShipV3AeroModel) -> tuple[np.ndarray, np.ndarray]:
    """Return ship_v3 world pos/rot in aero.data to safely convert world->body."""
    bid = getattr(aero, "ship_bid", -1)
    if bid is not None and bid >= 0:
        return aero.data.xpos[bid].copy(), aero.data.xmat[bid].reshape(3, 3).copy()
    return np.zeros(3), np.eye(3)


def _tvc_torque_matrix_at_com(
    aero: ShipV3AeroModel,
    active_engines: tuple[int, ...],
    thrust_n: float,
    com_b: np.ndarray,
) -> np.ndarray:
    """Exact body-frame 3 x (2*len(active_engines)) TVC torque Jacobian about com_b."""
    if not hasattr(aero, "model") or not hasattr(aero, "data") or not aero.sl_sites:
        return aero.tvc_torque_matrix(active_engines, thrust_n)
    m, d = aero.model, aero.data
    q_save = d.qpos.copy()
    d.qpos[:] = m.qpos0
    mujoco.mj_kinematics(m, d)
    p_s, R_s = _ship_body_frame(aero)
    eps = 1e-3
    cols = []
    for idx in active_engines:
        sid, jx, jy = aero.sl_sites[idx]
        for jid in (jx, jy):
            qadr = int(m.jnt_qposadr[jid])
            d.qpos[qadr] = +eps
            mujoco.mj_kinematics(m, d)
            rp = R_s.T @ (d.site_xpos[sid] - p_s)
            ap = R_s.T @ d.site_xmat[sid].reshape(3, 3)[:, 2]
            tp = np.cross(rp - com_b, thrust_n * ap)

            d.qpos[qadr] = -eps
            mujoco.mj_kinematics(m, d)
            rm = R_s.T @ (d.site_xpos[sid] - p_s)
            am = R_s.T @ d.site_xmat[sid].reshape(3, 3)[:, 2]
            tm = np.cross(rm - com_b, thrust_n * am)

            d.qpos[qadr] = 0.0
            cols.append((tp - tm) / (2.0 * eps))
    d.qpos[:] = q_save
    mujoco.mj_kinematics(m, d)
    return np.column_stack(cols)


def eval_tvc_wrench_body(
    aero: ShipV3AeroModel,
    active_engines: tuple[int, ...],
    gimbals: dict[int, tuple[float, float]],
    thrust_per_eng_n: float,
    com_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact body-frame force and torque around com_b from live ship_v3.xml sites."""
    m, d = aero.model, aero.data
    q_save = d.qpos.copy()
    d.qpos[:] = m.qpos0
    for idx in active_engines:
        _, jx, jy = aero.sl_sites[idx]
        gx, gy = gimbals.get(idx, (0.0, 0.0))
        d.qpos[int(m.jnt_qposadr[jx])] = float(gx)
        d.qpos[int(m.jnt_qposadr[jy])] = float(gy)
    mujoco.mj_kinematics(m, d)
    p_s, R_s = _ship_body_frame(aero)
    f_tot = np.zeros(3)
    t_tot = np.zeros(3)
    for idx in active_engines:
        sid, _, _ = aero.sl_sites[idx]
        r_b = R_s.T @ (d.site_xpos[sid] - p_s)
        ax_b = R_s.T @ d.site_xmat[sid].reshape(3, 3)[:, 2]
        n = float(np.linalg.norm(ax_b))
        if n > 1e-9:
            ax_b = ax_b / n
        if ax_b[2] < 0.0:
            ax_b = -ax_b
        fi = thrust_per_eng_n * ax_b
        f_tot += fi
        t_tot += np.cross(r_b - com_b, fi)
    d.qpos[:] = q_save
    mujoco.mj_kinematics(m, d)
    return f_tot, t_tot


# ==============================================================================
# Live Mass / CoM / Inertia Model (Dry + LOX/CH4 Header Propellant)
# ==============================================================================
class ShipMassModel:
    def __init__(self, aero: ShipV3AeroModel, header_prop_kg: float = 22_000.0) -> None:
        self.m_dry = float(aero.mass_kg)
        self.header_prop_kg = float(header_prop_kg)
        # Convert dry CoM to ship body frame defensively in case XML frame differs
        if abs(float(aero.com_b[2])) > 55.0 and hasattr(aero, "data"):
            p_s, R_s = _ship_body_frame(aero)
            self.com_dry = R_s.T @ (aero.com_b - p_s)
        else:
            self.com_dry = np.asarray(aero.com_b, dtype=float).copy()
        self.I_dry = np.asarray(aero.I_b, dtype=float).copy()
        self.r_lox = np.array([-0.15, 0.0, 45.50])
        self.r_ch4 = np.array([-0.15, 0.0, 22.50])
        self.lox_frac = 0.78

    def state(self, mass_kg: float) -> tuple[float, np.ndarray, np.ndarray]:
        m_tot = max(self.m_dry, float(mass_kg))
        mp = m_tot - self.m_dry
        ml = self.lox_frac * mp
        mc = (1.0 - self.lox_frac) * mp
        com = (self.m_dry * self.com_dry + ml * self.r_lox + mc * self.r_ch4) / m_tot
        I_tot = self.I_dry.copy()
        for mi, ri in ((self.m_dry, self.com_dry), (ml, self.r_lox), (mc, self.r_ch4)):
            if mi > 0.0:
                d = ri - com
                I_tot += mi * ((float(d @ d)) * np.eye(3) - np.outer(d, d))
        return m_tot, com, I_tot


# ==============================================================================
# LCVx Plan & Receding-Horizon Linear MPC
# ==============================================================================
@dataclass
class LCVxPlan:
    t_start: float
    t_go: float
    dt: float
    r_knots: np.ndarray     # (N+1, 3) relative to catch target [0, 0, Z_SHIP_CATCH_W]
    v_knots: np.ndarray     # (N+1, 3)
    u_knots: np.ndarray     # (N, 3) thrust accel in world frame [m/s^2]
    sig_knots: np.ndarray   # (N,)
    slacks: float
    solve_ms: float

    def sample(self, t_now: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        N = self.u_knots.shape[0]
        tau = float(np.clip((t_now - self.t_start) / max(self.dt, 1e-6), 0.0, float(N)))
        i = min(int(math.floor(tau)), N - 1)
        f = tau - i
        r = (1.0 - f) * self.r_knots[i] + f * self.r_knots[i + 1]
        v = (1.0 - f) * self.v_knots[i] + f * self.v_knots[i + 1]
        u = self.u_knots[i]
        return r, v, u

    def sample_horizon(self, t_now: float, H: int, dt_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rs = np.zeros((H + 1, 3))
        vs = np.zeros((H + 1, 3))
        us = np.zeros((H, 3))
        for k in range(H + 1):
            rk, vk, uk = self.sample(t_now + k * dt_m)
            rs[k] = rk
            vs[k] = vk
            if k < H:
                us[k] = uk
        return rs, vs, us


class ShipTrackingMPC:
    """Pre-factored 10-step (2.0 s) linear-quadratic tracking MPC solved via FISTA."""

    def __init__(self, H: int = 10, dt_m: float = 0.20) -> None:
        self.H = H
        self.dt_m = dt_m
        A = np.eye(6)
        A[:3, 3:] = dt_m * np.eye(3)
        B = np.zeros((6, 3))
        B[:3, :] = 0.5 * dt_m * dt_m * np.eye(3)
        B[3:, :] = dt_m * np.eye(3)

        Sx = np.zeros((6 * H, 6))
        Su = np.zeros((6 * H, 3 * H))
        Apow = A.copy()
        for k in range(H):
            Sx[6 * k : 6 * (k + 1), :] = Apow
            for j in range(k + 1):
                Aj = np.linalg.matrix_power(A, k - j)
                Su[6 * k : 6 * (k + 1), 3 * j : 3 * (j + 1)] = Aj @ B
            Apow = Apow @ A

        q_diag = []
        for k in range(H):
            w_end = 2.6 if k == H - 1 else 1.0
            # Higher weight on X (tower clearance/pin) and Z (altitude) than Y
            q_diag.extend([14.0 * w_end, 12.0 * w_end, 16.0 * w_end, 5.5 * w_end, 5.0 * w_end, 7.5 * w_end])
        Q = np.diag(q_diag)
        R = np.diag([1.2] * (3 * H))

        D = np.zeros((3 * (H - 1), 3 * H))
        for k in range(H - 1):
            D[3 * k : 3 * (k + 1), 3 * k : 3 * (k + 1)] = -np.eye(3)
            D[3 * k : 3 * (k + 1), 3 * (k + 1) : 3 * (k + 2)] = np.eye(3)
        Rd = np.diag([2.8] * (3 * (H - 1)))

        self.Sx = Sx
        self.Su = Su
        self.Q = Q
        self.H_qp = Su.T @ Q @ Su + R + D.T @ Rd @ D
        self.SuT_Q_Sx = Su.T @ Q @ Sx

    def solve(
        self,
        r_err: np.ndarray,
        v_err: np.ndarray,
        u_ref_seq: np.ndarray,
        du_lim_xy: float,
        du_lim_z: float,
        u_max_mag: float,
        u_min_mag: float,
        x_rel: float,
        vx_now: float,
        tilt_max_rad: float,
    ) -> np.ndarray:
        e0 = np.concatenate([r_err, v_err])
        g = self.SuT_Q_Sx @ e0
        lo = np.empty(3 * self.H)
        hi = np.empty(3 * self.H)
        for k in range(self.H):
            ur = u_ref_seq[k]
            lo[3 * k : 3 * k + 2] = -du_lim_xy
            hi[3 * k : 3 * k + 2] = +du_lim_xy
            lo[3 * k + 2] = max(-du_lim_z, u_min_mag * 0.70 - float(ur[2]))
            hi[3 * k + 2] = min(+du_lim_z, u_max_mag - float(ur[2]))
        du = _solve_box_qp(self.H_qp, g, lo, hi, iters=50)
        u_cmd = u_ref_seq[0] + du[:3]

        # Pad 2 tower keep-out repulsion safeguard on pin X
        x_safe = (X_CARRIAGE_EAST_W + R_HULL + 4.0)  # -3.38 m pin target floor
        if x_rel < x_safe + 4.0 and vx_now < 0.0:
            pen = max(0.0, (x_safe + 4.0 - x_rel) / 4.0)
            u_cmd[0] = max(u_cmd[0], 4.0 + 12.0 * pen)

        # Project strictly onto circular thrust annulus + tilt cone
        u_cmd[2] = max(u_cmd[2], 1.0)
        mag_xy = float(np.linalg.norm(u_cmd[:2]))
        max_xy = float(u_cmd[2]) * math.tan(tilt_max_rad)
        if mag_xy > max_xy and mag_xy > 1e-6:
            u_cmd[:2] *= max_xy / mag_xy
        mag = float(np.linalg.norm(u_cmd))
        if mag > u_max_mag and mag > 1e-6:
            u_cmd *= u_max_mag / mag
        elif mag < u_min_mag and mag > 1e-6:
            u_cmd *= u_min_mag / mag
        return u_cmd


# ==============================================================================
# Guidance Command & Main Closed-Loop Controller
# ==============================================================================
@dataclass
class GuidanceCmd:
    phase: str
    n_eng: int
    eng_active: tuple[int, ...]
    thrust_n: float
    tvc_gimbal: dict[int, tuple[float, float]] = field(default_factory=dict)
    rcs_cmd: np.ndarray = field(default_factory=lambda: np.zeros(20))
    flap_q: dict[str, float] = field(default_factory=dict)
    arm_open_deg: float = 24.0
    tilt_deg: float = 0.0
    solve_ms: float = 0.0
    lcvx_tgo: float = 0.0
    mpc_active: bool = False


class ShipCatchGuidance:
    def __init__(
        self,
        aero: ShipV3AeroModel,
        mass_model: ShipMassModel,
        profile: str = "f16",
        engine_out_idx: Optional[int] = None,
    ) -> None:
        self.aero = aero
        self.mass_model = mass_model
        self.profile = profile
        self.engine_out_idx = engine_out_idx
        self.fallbacks = 0

        # Active engine sets for nominal 3->2->1 vs engine-out 2->1
        all_eng = [0, 1, 2]
        if engine_out_idx is not None and engine_out_idx in all_eng:
            rem = [e for e in all_eng if e != engine_out_idx]
            self.eng_sets = {3: tuple(rem), 2: tuple(rem), 1: (rem[0],)}
        else:
            self.eng_sets = {3: (0, 1, 2), 2: (1, 2), 1: (0,)}

        # Read exact flap joint limits from ship_v3.xml
        self.flap_lo = np.zeros(len(FLAP_NAMES))
        self.flap_hi = np.zeros(len(FLAP_NAMES))
        for i, fn in enumerate(FLAP_NAMES):
            if fn in aero.flaps:
                jid = aero.flaps[fn].jid
                if hasattr(aero, "model") and bool(aero.model.jnt_limited[jid]):
                    lo, hi = aero.model.jnt_range[jid]
                    self.flap_lo[i] = float(lo)
                    self.flap_hi[i] = float(hi)
                else:
                    self.flap_lo[i], self.flap_hi[i] = -1.25, 0.25
            else:
                self.flap_lo[i], self.flap_hi[i] = -1.25, 0.25

        # Pre-cache dry RCS wrench matrix
        self.rcs_names, self.rcs_Bf, self.rcs_Bt_dry = aero.rcs_wrench_matrix()
        self.n_rcs = len(self.rcs_names)

        # Start flaps near verified bellyflop trim (no initial +1 MN*m kick)
        self.q_flap_prev = np.array([
            float(np.clip(0.0,   self.flap_lo[0], self.flap_hi[0])),
            float(np.clip(0.0,   self.flap_lo[1], self.flap_hi[1])),
            float(np.clip(-0.65, self.flap_lo[2], self.flap_hi[2])),
            float(np.clip(-0.65, self.flap_lo[3], self.flap_hi[3])),
        ])
        self.mpc = ShipTrackingMPC(H=10, dt_m=0.20)
        self.phase = "BELLYFLOP"
        self.t_phase_enter = 0.0
        self.plan: Optional[LCVxPlan] = None
        self.t_last_replan = -1e9
        self.t_last_mpc = -1e9
        self.u_mpc_cached = np.array([0.0, 0.0, G0])
        self.tgo_prev: Optional[float] = None
        self.tgo_cap: float = 20.0
        self.target_w = np.array([0.0, 0.0, Z_SHIP_CATCH_W])

    def _tilt_deg(self, q_wb: np.ndarray) -> float:
        R = q_to_R(q_wb)
        return math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0))))

    def _arm_angle_deg(self, alt_above_rail: float, pin_x: float) -> float:
        if self.phase == "BELLYFLOP" or alt_above_rail > 35.0 or abs(pin_x) > 8.0:
            return 24.0
        u = float(np.clip((alt_above_rail - 2.0) / 33.0, 0.0, 1.0))
        return 24.0 * u

    def _flap_dict(self, q_arr: np.ndarray) -> dict[str, float]:
        return {fn: float(q_arr[i]) for i, fn in enumerate(FLAP_NAMES)}

    def _allocate_flaps(
        self,
        v_rel_b: np.ndarray,
        rho: float,
        a_snd: float,
        com_b: np.ndarray,
        tau_des: np.ndarray,
        dt_ctrl: float,
        q_pref: np.ndarray,
        qdot_max: float = 2.4,
    ) -> np.ndarray:
        """Bounds-aware central/one-sided Jacobian + FISTA box-QP 4-flap allocator."""
        q0 = self.q_flap_prev.copy()
        ao0 = self.aero.compute_aero(v_rel_b, rho, a_snd, flap_q=self._flap_dict(q0), com_override=com_b)
        eps = 0.035
        B = np.zeros((3, 4))
        for j in range(4):
            can_p = q0[j] + eps <= self.flap_hi[j]
            can_m = q0[j] - eps >= self.flap_lo[j]
            if can_p and can_m:
                qp, qm = q0.copy(), q0.copy()
                qp[j] += eps
                qm[j] -= eps
                tp = self.aero.compute_aero(v_rel_b, rho, a_snd, flap_q=self._flap_dict(qp), com_override=com_b).torque_b
                tm = self.aero.compute_aero(v_rel_b, rho, a_snd, flap_q=self._flap_dict(qm), com_override=com_b).torque_b
                B[:, j] = (tp - tm) / (2.0 * eps)
            elif can_p:
                qp = q0.copy()
                qp[j] += eps
                tp = self.aero.compute_aero(v_rel_b, rho, a_snd, flap_q=self._flap_dict(qp), com_override=com_b).torque_b
                B[:, j] = (tp - ao0.torque_b) / eps
            elif can_m:
                qm = q0.copy()
                qm[j] -= eps
                tm = self.aero.compute_aero(v_rel_b, rho, a_snd, flap_q=self._flap_dict(qm), com_override=com_b).torque_b
                B[:, j] = (ao0.torque_b - tm) / eps

        # Scale torque residuals into MN*m so QP stays well conditioned
        W = np.diag([2.5, 4.5, 2.0])
        Bs = W @ (B / 1e6)
        ds = W @ ((tau_des - ao0.torque_b) / 1e6)
        lam = 0.35
        dq_pref = q_pref - q0
        H = Bs.T @ Bs + lam * np.eye(4)
        g = -(Bs.T @ ds + lam * dq_pref)
        max_step = qdot_max * dt_ctrl
        lo = np.maximum(self.flap_lo - q0, -max_step)
        hi = np.minimum(self.flap_hi - q0, +max_step)
        dq = _solve_box_qp(H, g, lo, hi, iters=45)
        self.q_flap_prev = np.clip(q0 + dq, self.flap_lo, self.flap_hi)
        return self.q_flap_prev.copy()

    def _allocate_rcs_lp(self, com_b: np.ndarray, tau_req: np.ndarray) -> np.ndarray:
        """20-nozzle leeward RCS LP (HiGHS): match tau_req with minimum effort + slack."""
        if float(np.linalg.norm(tau_req)) < 2500.0 or self.n_rcs == 0:
            return np.zeros(self.n_rcs)
        # Shift torque columns from dry CoM to live CoM: (com_dry - com_live) x f
        Bt = self.rcs_Bt_dry + np.cross((self.mass_model.com_dry - com_b)[:, None], self.rcs_Bf, axis=0)
        # Variables: [f_0..f_{n-1}, sp_0..2, sn_0..2]
        n = self.n_rcs
        A_eq = np.hstack([Bt, np.eye(3), -np.eye(3)])
        c = np.concatenate([np.ones(n), np.full(6, 5e3)])
        bounds = [(0.0, RCS_MAX_N)] * n + [(0.0, None)] * 6
        res = linprog(c, A_eq=A_eq, b_eq=tau_req, bounds=bounds, method="highs")
        if res.success and res.x is not None:
            return np.clip(res.x[:n], 0.0, RCS_MAX_N)
        return np.zeros(n)

    def _allocate_tvc(
        self,
        eng_active: tuple[int, ...],
        thrust_per_eng_n: float,
        com_b: np.ndarray,
        tau_des: np.ndarray,
    ) -> tuple[dict[int, tuple[float, float]], np.ndarray]:
        """Constrained TVC gimbal allocation with circular cone + roll clamp."""
        k = len(eng_active)
        if k == 0 or thrust_per_eng_n < 1e3:
            return {}, np.zeros(3)
        B = _tvc_torque_matrix_at_com(self.aero, eng_active, thrust_per_eng_n, com_b)
        W = np.diag([2.5, 2.5, 1.4])
        Bs = W @ (B / 1e6)
        ds = W @ (tau_des / 1e6)
        H = Bs.T @ Bs + 0.05 * np.eye(2 * k)
        g = -(Bs.T @ ds)
        lim = GIMBAL_CONE_MAX_RAD
        lo = np.full(2 * k, -lim)
        hi = np.full(2 * k, +lim)
        gv = _solve_box_qp(H, g, lo, hi, iters=40)
        gimbals: dict[int, tuple[float, float]] = {}
        for j, idx in enumerate(eng_active):
            gx, gy = float(gv[2 * j]), float(gv[2 * j + 1])
            gn = math.hypot(gx, gy)
            if gn > lim:
                gx *= lim / gn
                gy *= lim / gn
            gimbals[idx] = (gx, gy)
        _, tau_ach = eval_tvc_wrench_body(self.aero, eng_active, gimbals, thrust_per_eng_n, com_b)
        return gimbals, tau_ach

    def _stage_engine_counts(self, n_eng_now: int, N: int) -> list[int]:
        """Stage thrust schedule along LCVx horizon (3->2->1 nominal, 2->1 EO)."""
        counts = []
        for k in range(N):
            frac = k / float(N)
            if n_eng_now >= 3:
                if frac < 0.36:
                    counts.append(3)
                elif frac < 0.78:
                    counts.append(2)
                else:
                    counts.append(1)
            elif n_eng_now == 2:
                counts.append(2 if frac < 0.74 else 1)
            else:
                counts.append(1)
        return counts

    def _solve_lcvx_once(
        self,
        r0: np.ndarray,
        v0: np.ndarray,
        mass_kg: float,
        n_eng_now: int,
        t_go: float,
        N: int = 18,
    ) -> Optional[LCVxPlan]:
        """Solve one fixed-t_go polyhedral LCVx LP with tower keep-out via HiGHS."""
        t_cpu0 = time.perf_counter()
        dt = t_go / float(N)
        m_dry = self.mass_model.m_dry
        z0 = math.log(max(m_dry, mass_kg))
        z_dry = math.log(m_dry)
        v_td = np.array([0.0, 0.0, -1.0])
        g_w = np.array([0.0, 0.0, -G0])
        stage_n = self._stage_engine_counts(n_eng_now, N)

        # Estimate gentle aero drag feedforward along interpolated velocity
        a_drag = np.zeros((N, 3))
        for k in range(N):
            f = (k + 0.5) / float(N)
            vk = (1.0 - f) * v0 + f * v_td
            alt_k = max(0.0, float((1.0 - f) * r0[2]))
            rho_k, _ = isa_atm(alt_k)
            spd = float(np.linalg.norm(vk))
            if spd > 0.5:
                # Upright/tilted cylinder axial+crossflow blended drag estimate
                s_eff = 63.6 + 220.0 * min(1.0, (math.hypot(vk[0], vk[1]) / spd) ** 2)
                f_d = -0.5 * rho_k * spd * vk * (0.65 * s_eff)
                a_drag[k] = f_d / max(mass_kg * (1.0 - 0.04 * f), m_dry)

        # Variable layout
        idx_r = 0
        idx_v = 3 * (N + 1)
        idx_z = 6 * (N + 1)
        idx_u = 7 * (N + 1)
        idx_sig = idx_u + 3 * N
        idx_du = idx_sig + N
        idx_sr = idx_du + 3 * max(0, N - 1)
        idx_sv = idx_sr + 6
        n_vars = idx_sv + 6

        # Equalities: initial (7) + dynamics (7*N) + terminal r,v with slacks (6)
        eq_r, eq_c, eq_d, b_eq = [], [], [], []
        row = 0

        def add_eq(terms: list[tuple[int, float]], rhs: float) -> None:
            nonlocal row
            for ci, val in terms:
                eq_r.append(row)
                eq_c.append(ci)
                eq_d.append(val)
            b_eq.append(rhs)
            row += 1

        for d in range(3):
            add_eq([(idx_r + d, 1.0)], float(r0[d]))
            add_eq([(idx_v + d, 1.0)], float(v0[d]))
        add_eq([(idx_z, 1.0)], z0)

        for k in range(N):
            for d in range(3):
                rk = idx_r + 3 * k + d
                rk1 = idx_r + 3 * (k + 1) + d
                vk = idx_v + 3 * k + d
                vk1 = idx_v + 3 * (k + 1) + d
                uk = idx_u + 3 * k + d
                ag = float(g_w[d] + a_drag[k, d])
                add_eq([(vk1, 1.0), (vk, -1.0), (uk, -dt)], dt * ag)
                add_eq([(rk1, 1.0), (rk, -1.0), (vk, -dt), (uk, -0.5 * dt * dt)], 0.5 * dt * dt * ag)
            add_eq([(idx_z + k + 1, 1.0), (idx_z + k, -1.0), (idx_sig + k, dt * ALPHA_ISP)], 0.0)

        for d in range(3):
            add_eq([(idx_r + 3 * N + d, 1.0), (idx_sr + d, -1.0), (idx_sr + 3 + d, 1.0)], 0.0)
            add_eq([(idx_v + 3 * N + d, 1.0), (idx_sv + d, -1.0), (idx_sv + 3 + d, 1.0)], float(v_td[d]))

        A_eq = sp.csc_matrix((eq_d, (eq_r, eq_c)), shape=(row, n_vars))
        b_eq_arr = np.asarray(b_eq, dtype=float)

        # Inequalities: polyhedral cone + tilt + Taylor T_min/T_max + |du|
        ub_r, ub_c, ub_d, b_ub = [], [], [], []
        urow = 0

        def add_ub(terms: list[tuple[int, float]], rhs: float) -> None:
            nonlocal urow
            for ci, val in terms:
                ub_r.append(urow)
                ub_c.append(ci)
                ub_d.append(val)
            b_ub.append(rhs)
            urow += 1

        m_ref = mass_kg
        for k in range(N):
            ne = stage_n[k]
            t_min = ne * MIN_THROTTLE * THRUST_SL_NOM_N
            t_max = ne * 0.94 * THRUST_SL_NOM_N   # 6% reserve for MPC + TVC
            uk0 = idx_u + 3 * k
            sk = idx_sig + k
            zk = idx_z + k

            # Inscribed 28-facet cone: d_m . u_k - sig_k <= 0
            for dm in _CONE_DIRS:
                add_ub([(uk0, float(dm[0])), (uk0 + 1, float(dm[1])), (uk0 + 2, float(dm[2])), (sk, -1.0)], 0.0)

            # Tilt cone tightening from 42° -> 18° -> 8°
            frac = k / float(max(N - 1, 1))
            if frac < 0.45:
                tilt_lim = math.radians(42.0)
            elif frac < 0.80:
                tilt_lim = math.radians(20.0)
            else:
                tilt_lim = math.radians(8.0)
            add_ub([(uk0 + 2, -1.0), (sk, math.cos(tilt_lim))], 0.0)

            # 1st-order Taylor thrust bounds around expected mass m_ref
            z_ref = math.log(max(m_dry, m_ref))
            emz = math.exp(-z_ref)
            add_ub([(zk, -t_min * emz), (sk, -1.0)], -t_min * emz * (1.0 + z_ref))
            add_ub([(zk, +t_max * emz), (sk, +1.0)], +t_max * emz * (1.0 + z_ref))

            # Advance reference mass conservatively
            m_avg = 0.5 * (t_min + t_max) * 0.85
            m_ref = max(m_dry, m_ref - dt * ALPHA_ISP * m_avg)

        for k in range(N - 1):
            for d in range(3):
                uk = idx_u + 3 * k + d
                uk1 = idx_u + 3 * (k + 1) + d
                duk = idx_du + 3 * k + d
                add_ub([(uk1, 1.0), (uk, -1.0), (duk, -1.0)], 0.0)
                add_ub([(uk1, -1.0), (uk, 1.0), (duk, -1.0)], 0.0)

        A_ub = sp.csc_matrix((ub_d, (ub_r, ub_c)), shape=(urow, n_vars))
        b_ub_arr = np.asarray(b_ub, dtype=float)

        # Variable bounds including Pad 2 carriage keep-out east of x=-11.88 m
        lb = np.full(n_vars, -1e6)
        ub = np.full(n_vars, +1e6)
        for k in range(N + 1):
            if k == 0:
                lb[idx_r : idx_r + 3] = -1e6
                ub[idx_r : idx_r + 3] = +1e6
            else:
                # Strict keep-out: pin_x - R_hull >= X_CARRIAGE_EAST_W + 3.0 m
                x_ko = X_CARRIAGE_EAST_W + R_HULL + (4.0 if k < N - 3 else 2.5)
                lb[idx_r + 3 * k] = x_ko
                lb[idx_r + 3 * k + 1] = -300.0
                ub[idx_r + 3 * k + 1] = +300.0
                lb[idx_r + 3 * k + 2] = 0.0
            lb[idx_v + 3 * k : idx_v + 3 * k + 3] = -140.0
            ub[idx_v + 3 * k : idx_v + 3 * k + 3] = +140.0
            lb[idx_z + k] = z_dry if k > 0 else (z0 - 1e-4)
            ub[idx_z + k] = z0 + 1e-4
        lb[idx_u : idx_u + 3 * N] = -70.0
        ub[idx_u : idx_u + 3 * N] = +70.0
        lb[idx_sig : idx_sig + N] = 0.0
        ub[idx_sig : idx_sig + N] = 70.0
        lb[idx_du:] = 0.0
        ub[idx_du:] = 1e6

        c = np.zeros(n_vars)
        c[idx_sig : idx_sig + N] = dt
        c[idx_du : idx_sr] = 0.03
        c[idx_sr : idx_sv] = 1.5e4
        c[idx_sv : n_vars] = 3.0e3

        res = linprog(
            c,
            A_ub=A_ub,
            b_ub=b_ub_arr,
            A_eq=A_eq,
            b_eq=b_eq_arr,
            bounds=list(zip(lb, ub)),
            method="highs",
            options={"presolve": True, "time_limit": 0.12},
        )
        if not res.success or res.x is None:
            return None
        x = res.x
        r_k = x[idx_r : idx_v].reshape(N + 1, 3)
        v_k = x[idx_v : idx_z].reshape(N + 1, 3)
        u_k = x[idx_u : idx_sig].reshape(N, 3)
        s_k = x[idx_sig : idx_du]
        slacks = float(np.sum(x[idx_sr:n_vars]))
        ms = (time.perf_counter() - t_cpu0) * 1e3
        return LCVxPlan(0.0, t_go, dt, r_k, v_k, u_k, s_k, slacks, ms)

    def _replan_lcvx(
        self, t: float, r0: np.ndarray, v0: np.ndarray, mass_kg: float, n_eng_now: int
    ) -> Optional[LCVxPlan]:
        t0 = time.perf_counter()
        # Monotonically shrinking t_go ceiling so burns never drift outward
        if self.tgo_prev is None:
            vz_mag = max(1.0, -float(v0[2]))
            t_est = max(4.0, float(r0[2]) / max(0.55 * vz_mag, 8.0))
            if self.phase == "BURN_1":
                cands = [max(2.0, t_est * f) for f in (0.75, 0.90, 1.05, 1.25, 1.50)]
            else:
                cands = [float(np.clip(t_est * f, 4.5, 18.0)) for f in (0.70, 0.85, 1.00, 1.18, 1.38)]
            self.tgo_cap = max(cands) + 0.5
        else:
            dt_el = max(0.0, t - self.t_last_replan)
            t_nom = max(1.2, self.tgo_prev - dt_el)
            self.tgo_cap = max(1.2, self.tgo_cap - dt_el)
            raw = [t_nom * f for f in (0.86, 0.94, 1.00, 1.06)]
            cands = sorted(set(round(float(np.clip(c, 1.0, self.tgo_cap + 0.15)), 2) for c in raw))

        best: Optional[LCVxPlan] = None
        best_cost = float("inf")
        for tg in cands:
            pl = self._solve_lcvx_once(r0, v0, mass_kg, n_eng_now, tg, N=18)
            if pl is None:
                continue
            fuel = float(np.sum(pl.dt * pl.sig_knots))
            cost = fuel + 0.65 * tg + 8000.0 * pl.slacks
            if cost < best_cost:
                best_cost = cost
                best = pl
        if best is not None:
            best.t_start = t
            best.solve_ms = (time.perf_counter() - t0) * 1e3
            self.tgo_prev = best.t_go
            self.plan = best
            self.t_last_replan = t
        return best

    def _zem_zev_fallback(
        self, r0: np.ndarray, v0: np.ndarray, n_eng_now: int, mass_kg: float
    ) -> np.ndarray:
        t_go = max(1.2, float(r0[2]) / max(0.5 * max(2.0, -float(v0[2])), 4.0))
        v_td = np.array([0.0, 0.0, -1.0])
        a_cmd = 6.0 * (-r0) / (t_go * t_go) - 4.0 * (v0 - v_td) / t_go + np.array([0.0, 0.0, G0])
        u_min = n_eng_now * MIN_THROTTLE * THRUST_SL_NOM_N / max(mass_kg, 1.0)
        u_max = n_eng_now * THRUST_SL_NOM_N / max(mass_kg, 1.0)
        a_cmd[2] = max(a_cmd[2], 1.0)
        if r0[0] < X_CARRIAGE_EAST_W + R_HULL + 4.5:
            a_cmd[0] = max(a_cmd[0], 6.0)
        m = float(np.linalg.norm(a_cmd))
        if m > u_max:
            a_cmd *= u_max / m
        elif m < u_min:
            a_cmd *= u_min / m
        return a_cmd

    def _transition_phase(self, new_phase: str, t: float) -> None:
        self.phase = new_phase
        self.t_phase_enter = t
        self.t_last_replan = -1e9
        self.tgo_prev = None if new_phase in ("BURN_3", "BURN_2", "BURN_1") and new_phase == "BURN_1" else self.tgo_prev

    def step(
        self,
        t: float,
        dt_ctrl: float,
        p_w: np.ndarray,
        v_w: np.ndarray,
        q_wb: np.ndarray,
        w_b: np.ndarray,
        mass_kg: float,
    ) -> GuidanceCmd:
        m_tot, com_b, I_b = self.mass_model.state(mass_kg)
        R_wb = q_to_R(q_wb)
        pin_w = p_w + R_wb[:, 2] * Z_PIN_BOTTOM_B
        alt = float(pin_w[2] - Z_RAIL_TOP_W)
        tilt_deg = self._tilt_deg(q_wb)
        r_rel = pin_w - self.target_w
        rho, a_snd = isa_atm(alt)
        v_rel_b = R_wb.T @ v_w
        t_in = t - self.t_phase_enter

        # ------------------------------------------------------------------
        # 1. BELLYFLOP: Stable anti-tumble glide toward FLIP entry box
        # ------------------------------------------------------------------
        if self.phase == "BELLYFLOP":
            eo = self.engine_out_idx is not None
            vz_excess = max(0.0, (-float(v_w[2]) - 54.0) ** 2) / 36.0
            flip_alt = (495.0 if eo else 425.0) + vz_excess
            if alt <= flip_alt:
                self._transition_phase("FLIP", t)
                self.tgo_prev = None
            else:
                x_flip_tgt = 96.0 if eo else 108.0
                # Gentle horizontal position/velocity steering -> clamped leeward lean
                ex = float(p_w[0]) - x_flip_tgt
                ey = float(p_w[1]) - 0.0
                vx_tgt = float(np.clip(-0.10 * ex, -6.5, 2.5))
                vy_tgt = float(np.clip(-0.12 * ey, -4.5, 4.5))
                # With nose pointing WEST (-X_w), tilting leeward slightly WEST
                # (b_x < 0, tilt > 90°) adds westward skydiver glide force.
                b_x = float(np.clip(0.025 * (vx_tgt - float(v_w[0])), -0.24, 0.14))
                b_y = float(np.clip(0.032 * (vy_tgt - float(v_w[1])), -0.22, 0.22))
                x_lee_des = np.array([b_x, b_y, 1.0])
                R_des = bellyflop_frame_from_leeward(x_lee_des)
                e_b = att_err_body(q_wb, R_des)
                tau_des = I_b @ (3.6 * e_b - 3.0 * w_b)
                q_pref = np.array([0.0, 0.0, -0.60, -0.60])
                fq = self._allocate_flaps(v_rel_b, rho, a_snd, com_b, tau_des, dt_ctrl, q_pref, qdot_max=2.2)
                return GuidanceCmd(
                    phase="BELLYFLOP",
                    n_eng=0,
                    eng_active=(),
                    thrust_n=0.0,
                    flap_q=self._flap_dict(fq),
                    arm_open_deg=24.0,
                    tilt_deg=tilt_deg,
                )

        # ------------------------------------------------------------------
        # 2. FLIP: High-authority TVC pitch-over (3-eng nominal / 2-eng EO)
        # ------------------------------------------------------------------
        if self.phase == "FLIP":
            n_flip = 2 if self.engine_out_idx is not None else 3
            eng_act = self.eng_sets[n_flip]
            if (tilt_deg <= 42.0 and t_in >= 0.8) or t_in >= 3.2:
                self._transition_phase("BURN_2" if n_flip == 2 else "BURN_3", t)
                self.tgo_prev = None
            else:
                thr_frac = 0.56 if n_flip == 2 else 0.44
                T_tot = n_flip * thr_frac * THRUST_SL_NOM_N
                T_eng = T_tot / n_flip
                # Aim slightly east of vertical (+12°) at flip end to brake westward kick
                z_flip_tgt = np.array([0.20, 0.0, 0.98])
                R_des = frame_from_z_and_yref(z_flip_tgt)
                e_b = att_err_body(q_wb, R_des)
                ao_f = self.aero.compute_aero(v_rel_b, rho, a_snd, flap_q=self._flap_dict(self.q_flap_prev), com_override=com_b)
                tau_des = I_b @ (7.0 * e_b - 4.2 * w_b) - 0.55 * ao_f.torque_b
                gimbals, tau_tvc = self._allocate_tvc(eng_act, T_eng, com_b, tau_des)
                rcs_u = self._allocate_rcs_lp(com_b, tau_des - tau_tvc)
                # Tuck flaps rapidly leeward to reduce nose-up aero drag during flip
                q_tuck = np.array([self.flap_lo[0], self.flap_lo[1], self.flap_lo[2], self.flap_lo[3]])
                fq = np.clip(
                    self.q_flap_prev + np.clip(q_tuck - self.q_flap_prev, -2.5 * dt_ctrl, 2.5 * dt_ctrl),
                    self.flap_lo,
                    self.flap_hi,
                )
                self.q_flap_prev = fq
                return GuidanceCmd(
                    phase="FLIP",
                    n_eng=n_flip,
                    eng_active=eng_act,
                    thrust_n=T_tot,
                    tvc_gimbal=gimbals,
                    rcs_cmd=rcs_u,
                    flap_q=self._flap_dict(fq),
                    arm_open_deg=24.0,
                    tilt_deg=tilt_deg,
                )

        # ------------------------------------------------------------------
        # 3. POWERED LANDING BURNS: BURN_3 -> BURN_2 -> BURN_1 (LCVx + MPC)
        # ------------------------------------------------------------------
        t_in = t - self.t_phase_enter
        if self.phase == "BURN_3":
            tw2_ok = (2.0 * THRUST_SL_NOM_N / m_tot) > 1.85 * G0
            if t_in >= 1.6 and (float(v_w[2]) > -33.0 or alt <= 215.0) and tw2_ok:
                self._transition_phase("BURN_2", t)
                t_in = 0.0
        if self.phase == "BURN_2":
            tw1_ok = (1.0 * THRUST_SL_NOM_N / m_tot) > 1.35 * G0
            if t_in >= 1.6 and (float(v_w[2]) > -12.5 or alt <= 52.0) and tw1_ok:
                self._transition_phase("BURN_1", t)
                t_in = 0.0

        n_eng = 3 if self.phase == "BURN_3" else (2 if self.phase == "BURN_2" else 1)
        eng_act = self.eng_sets[n_eng]
        u_min = n_eng * MIN_THROTTLE * THRUST_SL_NOM_N / m_tot
        u_max = n_eng * THRUST_SL_NOM_N / m_tot

        # Replan LCVx periodically (every 0.60 s, faster near touchdown)
        replan_period = 0.45 if self.phase == "BURN_1" else 0.60
        solve_ms = 0.0
        if self.plan is None or (t - self.t_last_replan) >= replan_period:
            pl = self._replan_lcvx(t, r_rel, v_w, m_tot, n_eng)
            if pl is not None:
                solve_ms = pl.solve_ms

        tilt_lim_rad = math.radians(38.0 if self.phase == "BURN_3" else (22.0 if self.phase == "BURN_2" else 10.0))
        mpc_active = False

        if self.phase == "BURN_1" and alt <= 14.0:
            # Soft terminal pin-tap MPC/flare right into Pad 2 chopsticks (0, 0, 110.0)
            vz_tgt = float(np.clip(-0.75 - 0.14 * max(alt, 0.0), -2.8, -0.75))
            vx_tgt = float(np.clip(-0.45 * float(r_rel[0]), -2.5, 2.5))
            vy_tgt = float(np.clip(-0.45 * float(r_rel[1]), -2.5, 2.5))
            u_cmd = np.array([
                1.6 * (vx_tgt - float(v_w[0])),
                1.6 * (vy_tgt - float(v_w[1])),
                G0 + 2.4 * (vz_tgt - float(v_w[2])),
            ])
            # Clamp terminal tilt tightly to <= 4.5 deg
            tl = math.radians(4.5)
            u_cmd[2] = max(u_cmd[2], 1.0)
            xy_n = float(np.linalg.norm(u_cmd[:2]))
            if xy_n > u_cmd[2] * math.tan(tl):
                u_cmd[:2] *= (u_cmd[2] * math.tan(tl)) / xy_n
            m_u = float(np.linalg.norm(u_cmd))
            u_cmd *= float(np.clip(m_u, u_min, u_max)) / max(m_u, 1e-6)
        elif self.plan is not None:
            if (t - self.t_last_mpc) >= 0.048:
                r_ref, v_ref, _ = self.plan.sample(t)
                _, _, u_ref_seq = self.plan.sample_horizon(t, self.mpc.H, self.mpc.dt_m)
                self.u_mpc_cached = self.mpc.solve(
                    r_err=r_rel - r_ref,
                    v_err=v_w - v_ref,
                    u_ref_seq=u_ref_seq,
                    du_lim_xy=10.0 if self.phase != "BURN_1" else 4.0,
                    du_lim_z=12.0 if self.phase != "BURN_1" else 6.0,
                    u_max_mag=u_max,
                    u_min_mag=u_min,
                    x_rel=float(r_rel[0]),
                    vx_now=float(v_w[0]),
                    tilt_max_rad=tilt_lim_rad,
                )
                self.t_last_mpc = t
            u_cmd = self.u_mpc_cached.copy()
            mpc_active = True
        else:
            self.fallbacks += 1
            u_cmd = self._zem_zev_fallback(r_rel, v_w, n_eng, m_tot)

        T_tot = float(np.clip(float(np.linalg.norm(u_cmd)) * m_tot, n_eng * MIN_THROTTLE * THRUST_SL_NOM_N, n_eng * THRUST_SL_NOM_N))
        T_eng = T_tot / n_eng
        z_des = u_cmd / max(float(np.linalg.norm(u_cmd)), 1e-9)
        R_des = frame_from_z_and_yref(z_des)
        e_b = att_err_body(q_wb, R_des)

        ao = self.aero.compute_aero(v_rel_b, rho, a_snd, flap_q=self._flap_dict(self.q_flap_prev), com_override=com_b)
        kp_att = 8.5 if self.phase == "BURN_1" else 7.2
        kd_att = 5.4 if self.phase == "BURN_1" else 4.6
        tau_des = I_b @ (kp_att * e_b - kd_att * w_b) - 0.50 * ao.torque_b
        gimbals, tau_tvc = self._allocate_tvc(eng_act, T_eng, com_b, tau_des)
        rcs_u = self._allocate_rcs_lp(com_b, tau_des - tau_tvc)

        # Hold flaps tucked upright during burn
        q_tuck = self.flap_lo.copy()
        fq = np.clip(
            self.q_flap_prev + np.clip(q_tuck - self.q_flap_prev, -2.0 * dt_ctrl, 2.0 * dt_ctrl),
            self.flap_lo,
            self.flap_hi,
        )
        self.q_flap_prev = fq

        return GuidanceCmd(
            phase=self.phase,
            n_eng=n_eng,
            eng_active=eng_act,
            thrust_n=T_tot,
            tvc_gimbal=gimbals,
            rcs_cmd=rcs_u,
            flap_q=self._flap_dict(fq),
            arm_open_deg=self._arm_angle_deg(alt, float(pin_w[0])),
            tilt_deg=tilt_deg,
            solve_ms=solve_ms,
            lcvx_tgo=self.plan.t_go if self.plan is not None else 0.0,
            mpc_active=mpc_active,
        )
