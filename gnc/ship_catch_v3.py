"""Closed-loop Starship V3 bellyflop -> flip -> 3->2->1 LCVx -> Pad 2 catch guidance.

Conventions match sim/models/ship_v3.xml & physics/ship_v3_aero.py:
  +Z_b = nose, -X_b = windward TPS belly, +X_b = leeward steel, +Y_b = port.
  q_flap < 0 folds leeward (+X_b); q_flap > 0 tilts windward (-X_b).
  Pitch nose-up (+My) rotates belly-down (-86 deg) upright toward +Z_w.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
import mujoco
import numpy as np
from scipy.optimize import linprog

from physics.ship_v3_aero import (
    ShipV3AeroModel,
    THRUST_SL_NOM_N,
    MIN_THROTTLE,
    FLAP_NAMES,
)

G0 = 9.80665
ISP_SL_S = 327.0

# Pad 2 catch geometry (tower_pad2.xml + ship_v3.xml)
Z_PIN_BOTTOM_B = 34.40 - 0.26            # 34.14 m in ship_v3 body frame
Z_RAIL_TOP_W = 110.00                    # m world
Z_SHIP_CATCH_W = Z_RAIL_TOP_W - Z_PIN_BOTTOM_B  # 75.86 m body origin at rail rest
X_TOWER_CENTER_W = -21.00
X_CARRIAGE_EAST_W = -11.88
RAIL_X_MIN_W = -10.60
RAIL_X_MAX_W = 18.40
RAIL_Y_INNER_W = 5.30
AFT_FLAP_TOP_B = 16.10
ARM_CLEAR_AFT_DEG = 24.0                 # > 17.2 deg min floor for aft-flap passage
X_TOWER_KO_MIN_W = -2.50                 # hull west face >= -7.0 m (> 4.8 m east of carriage)

# Precomputed unit facets for inscribed 3D sphere (26-dir polyhedron) & 12-gon tilt cone
_SPHERE_DIRS: list[list[float]] = []
for _s in (-1.0, 1.0):
    _SPHERE_DIRS.extend([[_s, 0.0, 0.0], [0.0, _s, 0.0], [0.0, 0.0, _s]])
for _a in (-1.0, 1.0):
    for _b in (-1.0, 1.0):
        _SPHERE_DIRS.append([_a / math.sqrt(2.0), _b / math.sqrt(2.0), 0.0])
        for _cz in (-1.0, 1.0):
            _SPHERE_DIRS.append([_a / math.sqrt(3.0), _b / math.sqrt(3.0), _cz / math.sqrt(3.0)])
_SPHERE_MAT = np.asarray(_SPHERE_DIRS, dtype=float)
_TILT_DIRS = np.asarray(
    [(math.cos(2.0 * math.pi * i / 12.0), math.sin(2.0 * math.pi * i / 12.0)) for i in range(12)],
    dtype=float,
)
_COS_12 = math.cos(math.pi / 12.0)


# ---------- Quaternion & Frame Utilities (w, x, y, z) ----------

def q_norm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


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
        return q_norm(np.array([0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S]))
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return q_norm(np.array([(R[2, 1] - R[1, 2]) / S, 0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S]))
    if R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return q_norm(np.array([(R[0, 2] - R[2, 0]) / S, (R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S]))
    S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
    return q_norm(np.array([(R[1, 0] - R[0, 1]) / S, (R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S]))


def q_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    a = a / n
    s = math.sin(0.5 * angle)
    return q_norm(np.array([math.cos(0.5 * angle), a[0] * s, a[1] * s, a[2] * s]))


def frame_from_z_and_yref(z_des: np.ndarray, y_ref: np.ndarray | None = None) -> np.ndarray:
    if y_ref is None:
        y_ref = np.array([0.0, 1.0, 0.0])
    z = np.asarray(z_des, dtype=float)
    z = z / max(float(np.linalg.norm(z)), 1e-9)
    x = np.cross(y_ref, z)
    if float(np.linalg.norm(x)) < 1e-5:
        x = np.cross(np.array([1.0, 0.0, 0.0]), z)
    x = x / float(np.linalg.norm(x))
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


def bellyflop_frame_from_leeward(x_lee_des: np.ndarray, nose_ref: np.ndarray | None = None) -> np.ndarray:
    if nose_ref is None:
        nose_ref = np.array([-1.0, 0.0, 0.0])
    x = np.asarray(x_lee_des, dtype=float)
    x = x / max(float(np.linalg.norm(x)), 1e-9)
    y = np.cross(nose_ref, x)
    if float(np.linalg.norm(y)) < 1e-5:
        y = np.cross(np.array([0.0, 0.0, 1.0]), x)
    y = y / float(np.linalg.norm(y))
    z = np.cross(x, y)
    if z[0] > 0.0:
        z = -z
        y = -y
    return np.column_stack((x, y, z))


def att_err_body(q_wb: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    R_err = q_to_R(q_wb).T @ R_des
    qe = R_to_q(R_err)
    if qe[0] < 0.0:
        qe = -qe
    v = qe[1:]
    sn = float(np.linalg.norm(v))
    if sn < 1e-9:
        return 2.0 * v
    return v * (2.0 * math.atan2(sn, float(qe[0])) / sn)


def isa_1976(alt_m: float) -> tuple[float, float]:
    h = max(0.0, float(alt_m))
    if h <= 11_000.0:
        T = 288.15 - 0.0065 * h
        P = 101_325.0 * (T / 288.15) ** 5.255876
    else:
        T = 216.65
        P = 22_632.06 * math.exp(-0.000157688 * (h - 11_000.0))
    rho = P / (287.05287 * T)
    a = math.sqrt(1.4 * 287.05287 * T)
    return rho, a


# ---------- Composite Mass / Header-Tank Depletion ----------

class ShipMassModel:
    """Combines exact dry ship_v3.xml mass/CoM/I with draining nose LOX + fwd CH4 headers."""

    def __init__(self, aero: ShipV3AeroModel, header_prop_kg: float = 22_000.0) -> None:
        self.m_dry = aero.mass_kg
        self.com_dry = aero.com_b.copy()
        self.I_dry = aero.I_b.copy()
        self.m_header_0 = max(0.0, float(header_prop_kg))
        # 85% nose LOX header (z=45.5 m) + 15% forward CH4 header (z=22.5 m):
        # gives CoM_z ~ 22.99 m at 22 t header for symmetric bellyflop trim authority.
        self.lox_frac = 0.85
        self.r_lox = np.array([-0.15, 0.0, 45.5])
        self.r_ch4 = np.array([-0.15, 0.0, 22.5])

    def state(self, m_total_kg: float) -> tuple[float, np.ndarray, np.ndarray]:
        m_prop = max(0.0, float(m_total_kg) - self.m_dry)
        m = self.m_dry + m_prop
        m_lox = self.lox_frac * m_prop
        m_ch4 = (1.0 - self.lox_frac) * m_prop
        com = (self.m_dry * self.com_dry + m_lox * self.r_lox + m_ch4 * self.r_ch4) / m

        I = self.I_dry.copy()
        for mi, ri in ((self.m_dry, self.com_dry), (m_lox, self.r_lox), (m_ch4, self.r_ch4)):
            if mi > 0.0:
                d = ri - com
                I += mi * (float(d @ d) * np.eye(3) - np.outer(d, d))
        return m, com, I


# ---------- Polyhedral Lossless Convexification (HiGHS LP) ----------

@dataclass
class LCVxPlan:
    u: np.ndarray
    sigma: np.ndarray
    dt: float
    t_go: float
    t_created: float
    err_r: float
    err_v: float
    ko_viol: float
    fuel_dv: float
    solve_ms: float

    def sample_u(self, t_now: float) -> np.ndarray:
        age = max(0.0, t_now - self.t_created)
        f = age / max(self.dt, 1e-4)
        i0 = min(int(f), len(self.u) - 1)
        i1 = min(i0 + 1, len(self.u) - 1)
        w = min(1.0, max(0.0, f - i0))
        return (1.0 - w) * self.u[i0] + w * self.u[i1]


def solve_lcvx_highs(
    r0: np.ndarray,
    v0: np.ndarray,
    m0: float,
    m_dry: float,
    r_tgt: np.ndarray,
    v_tgt: np.ndarray,
    t_go: float,
    eng_schedule,
    n_nodes: int = 12,
    max_tilt_deg: float = 34.0,
    min_thr: float = MIN_THROTTLE,
    smooth_w: float = 0.08,
    r_pen: float = 1500.0,
    v_pen: float = 1800.0,
    ko_pen: float = 2500.0,
    x_floor_low: float = X_TOWER_KO_MIN_W,
    t_created: float = 0.0,
) -> LCVxPlan | None:
    """Fuel-optimal powered-descent SOCP inner-approximated as a compact HiGHS LP."""
    N = max(4, int(n_nodes))
    dt = max(0.15, float(t_go) / N)
    t_go = dt * N
    g = np.array([0.0, 0.0, -G0])

    n_u = 3 * N
    n_s = N
    n_du = 3 * (N - 1)
    idx_s = n_u
    idx_du = idx_s + n_s
    idx_er = idx_du + n_du
    idx_ev = idx_er + 3
    idx_ko = idx_ev + 3
    n_var = idx_ko + 1

    c = np.zeros(n_var)
    c[idx_s:idx_s + n_s] = dt
    c[idx_du:idx_du + n_du] = smooth_w * dt
    c[idx_er:idx_er + 3] = r_pen
    c[idx_ev:idx_ev + 3] = v_pen
    c[idx_ko] = ko_pen

    A_rows: list[np.ndarray] = []
    b_rows: list[float] = []

    Mr_N = np.zeros((3, n_u))
    Mv_N = np.zeros((3, n_u))
    for j in range(N):
        Mr_N[:, 3 * j:3 * j + 3] = (N - j - 0.5) * dt * dt * np.eye(3)
        Mv_N[:, 3 * j:3 * j + 3] = dt * np.eye(3)
    dr_rhs = r_tgt - (r0 + t_go * v0 + 0.5 * t_go * t_go * g)
    dv_rhs = v_tgt - (v0 + t_go * g)

    for ax in range(3):
        row = np.zeros(n_var); row[:n_u] = Mr_N[ax]; row[idx_er + ax] = -1.0
        A_rows.append(row); b_rows.append(float(dr_rhs[ax]))
        row = np.zeros(n_var); row[:n_u] = -Mr_N[ax]; row[idx_er + ax] = -1.0
        A_rows.append(row); b_rows.append(float(-dr_rhs[ax]))

        row = np.zeros(n_var); row[:n_u] = Mv_N[ax]; row[idx_ev + ax] = -1.0
        A_rows.append(row); b_rows.append(float(dv_rhs[ax]))
        row = np.zeros(n_var); row[:n_u] = -Mv_N[ax]; row[idx_ev + ax] = -1.0
        A_rows.append(row); b_rows.append(float(-dv_rhs[ax]))

    for k in range(N - 1):
        for ax in range(3):
            row = np.zeros(n_var)
            row[3 * (k + 1) + ax] = 1.0; row[3 * k + ax] = -1.0; row[idx_du + 3 * k + ax] = -1.0
            A_rows.append(row); b_rows.append(0.0)
            row = np.zeros(n_var)
            row[3 * (k + 1) + ax] = -1.0; row[3 * k + ax] = 1.0; row[idx_du + 3 * k + ax] = -1.0
            A_rows.append(row); b_rows.append(0.0)

    bounds: list[tuple[float | None, float | None]] = [(None, None)] * n_var
    m_est = m0
    for k in range(N):
        t_k = (k + 0.5) * dt
        n_eng = int(eng_schedule(t_k, t_go))
        u_min = (n_eng * min_thr * THRUST_SL_NOM_N) / m_est
        u_max = (n_eng * THRUST_SL_NOM_N) / m_est

        frac = (k + 0.5) / N
        if frac > 0.85:
            tilt_k = min(max_tilt_deg, 3.5)
        elif frac > 0.65:
            tilt_k = min(max_tilt_deg, 13.0)
        else:
            tilt_k = max_tilt_deg

        bounds[3 * k + 2] = (u_min * math.cos(math.radians(tilt_k)), u_max)
        bounds[idx_s + k] = (u_min, u_max)
        m_est = max(m_dry, m_est - (0.34 * n_eng * THRUST_SL_NOM_N / (ISP_SL_S * G0)) * dt)

        for d in _SPHERE_MAT:
            row = np.zeros(n_var)
            row[3 * k:3 * k + 3] = d
            row[idx_s + k] = -1.0
            A_rows.append(row); b_rows.append(0.0)

        tt = math.tan(math.radians(tilt_k)) * _COS_12
        for cx, cy in _TILT_DIRS:
            row = np.zeros(n_var)
            row[3 * k] = float(cx)
            row[3 * k + 1] = float(cy)
            row[3 * k + 2] = -tt
            A_rows.append(row); b_rows.append(0.0)

        # Altitude floor z_{k+1} >= r_tgt[2]
        row = np.zeros(n_var)
        for j in range(k + 1):
            row[3 * j + 2] = -(k + 1 - j - 0.5) * dt * dt
        z_free = float(r0[2] + (k + 1) * dt * v0[2] + 0.5 * ((k + 1) * dt) ** 2 * g[2])
        A_rows.append(row); b_rows.append(z_free - float(r_tgt[2]))

        # Tower east-side keep-out corridor: x_{k+1} + s_ko >= x_floor_low
        if k >= 1:
            row = np.zeros(n_var)
            for j in range(k + 1):
                row[3 * j] = -(k + 1 - j - 0.5) * dt * dt
            row[idx_ko] = -1.0
            x_free = float(r0[0] + (k + 1) * dt * v0[0])
            A_rows.append(row); b_rows.append(x_free - x_floor_low)

    for i in range(n_du + 7):
        bounds[idx_du + i] = (0.0, None)

    t0 = time.perf_counter()
    res = linprog(c, A_ub=np.asarray(A_rows), b_ub=np.asarray(b_rows), bounds=bounds, method="highs")
    ms = (time.perf_counter() - t0) * 1000.0
    if not res.success:
        return None

    return LCVxPlan(
        u=res.x[:n_u].reshape(N, 3),
        sigma=res.x[idx_s:idx_s + n_s],
        dt=dt,
        t_go=t_go,
        t_created=t_created,
        err_r=float(np.linalg.norm(res.x[idx_er:idx_er + 3])),
        err_v=float(np.linalg.norm(res.x[idx_ev:idx_ev + 3])),
        ko_viol=float(res.x[idx_ko]),
        fuel_dv=float(np.sum(res.x[idx_s:idx_s + n_s]) * dt),
        solve_ms=ms,
    )


def pick_best_tgo(
    r0: np.ndarray,
    v0: np.ndarray,
    m0: float,
    m_dry: float,
    r_tgt: np.ndarray,
    v_tgt: np.ndarray,
    eng_schedule,
    tgo_grid: np.ndarray,
    t_created: float,
    max_tilt_deg: float = 34.0,
) -> LCVxPlan | None:
    best: tuple[float, LCVxPlan] | None = None
    for tg in tgo_grid:
        plan = solve_lcvx_highs(
            r0, v0, m0, m_dry, r_tgt, v_tgt, float(tg), eng_schedule,
            n_nodes=12, max_tilt_deg=max_tilt_deg, t_created=t_created,
        )
        if plan is not None:
            score = plan.fuel_dv + 300.0 * plan.err_r + 400.0 * plan.err_v + 250.0 * plan.ko_viol
            if best is None or score < best[0]:
                best = (score, plan)
    return None if best is None else best[1]


@dataclass
class GuidanceCmd:
    phase: str
    active_engines: tuple[int, ...]
    thrust_n: float
    tau_tvc_b: np.ndarray
    tau_rcs_b: np.ndarray
    rcs_u: np.ndarray
    flap_q: dict[str, float]
    arm_open_deg: float
    t_go: float
    a_cmd_w: np.ndarray
    tilt_deg: float
    solve_ms: float = 0.0
    used_fallback: bool = False
    diagnostics: dict[str, float] = field(default_factory=dict)


class ShipCatchGuidance:
    """BELLYFLOP -> FLIP -> BURN_3 -> BURN_2 -> BURN_1 -> CATCH guidance & allocation."""

    def __init__(
        self,
        aero: ShipV3AeroModel,
        mass_model: ShipMassModel,
        profile: str = "f16",
        engine_out_idx: int | None = None,
        min_throttle: float = MIN_THROTTLE,
    ) -> None:
        self.aero = aero
        self.mass_model = mass_model
        self.profile = profile.lower()
        self.engine_out_idx = engine_out_idx
        self.min_throttle = float(min_throttle)

        self.flap_torque_lim: dict[str, float] = {}
        for fn, fl in aero.flaps.items():
            for aid in range(aero.model.nu):
                if (
                    aero.model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_JOINT
                    and int(aero.model.actuator_trnid[aid, 0]) == fl.jid
                ):
                    fr = aero.model.actuator_forcerange[aid]
                    self.flap_torque_lim[fn] = max(abs(float(fr[0])), abs(float(fr[1])))
                    break

        self.rcs_names, self.rcs_Bf, self.rcs_Bt = aero.rcs_wrench_matrix()

        self.phase = "BELLYFLOP"
        self.t_flip_start: float | None = None
        self.t_burn_start: float | None = None
        self.t_go = 17.0
        self.t_go_max = 99.0
        self.plan: LCVxPlan | None = None
        self.last_plan_t = -99.0
        self.fallbacks = 0
        # Start near static trim at CoM_z ~ 22.99 m instead of -0.35 (which gave +1.04 MN*m nose-up!)
        self.flap_q_prev: dict[str, float] = {
            "flap_aft_left": -0.05,
            "flap_aft_right": -0.05,
            "flap_fwd_left": -0.95,
            "flap_fwd_right": -0.95,
        }

        if self.profile == "f15":
            self.t_1eng_tail = 1.0
            self.t_2eng_tail = 7.0
            self.nom_burn_s = 11.5
        else:
            self.t_1eng_tail = 1.0
            self.t_2eng_tail = 8.0
            self.nom_burn_s = 16.5

    def _active_engines(self, n_eng: int) -> tuple[int, ...]:
        pool = [i for i in (0, 1, 2) if i != self.engine_out_idx]
        if n_eng >= len(pool):
            return tuple(pool)
        return tuple(pool[:n_eng])

    def eng_schedule(self, t_k: float, t_go: float) -> int:
        t_rem = t_go - t_k
        if self.engine_out_idx is not None:
            return 1 if t_rem <= self.t_1eng_tail else 2
        if t_rem <= self.t_1eng_tail:
            return 1
        if t_rem <= self.t_2eng_tail:
            return 2
        return 3

    def _flip_trigger_alt(self, vz: float, mass_kg: float) -> float:
        sink = max(10.0, -vz)
        n_max = 2 if self.engine_out_idx is not None else 3
        if self.profile == "f15":
            avg_thr = 0.56 if self.engine_out_idx is not None else 0.38
        else:
            avg_thr = 0.44 if self.engine_out_idx is not None else 0.295
        a_net = max(3.2, (avg_thr * n_max * THRUST_SL_NOM_N * 0.89) / mass_kg - G0)
        h_stop = (sink * sink) / (2.0 * a_net)
        return max(380.0, 1.15 * (h_stop + 1.4 * sink))

    def _arm_open_deg(self, z_ship_w: float) -> float:
        aft_top_w = z_ship_w + AFT_FLAP_TOP_B
        if aft_top_w >= Z_RAIL_TOP_W - 0.7 and z_ship_w >= Z_SHIP_CATCH_W + 4.0:
            return ARM_CLEAR_AFT_DEG
        if z_ship_w > Z_SHIP_CATCH_W + 1.5:
            return ARM_CLEAR_AFT_DEG * min(1.0, max(0.0, (z_ship_w - (Z_SHIP_CATCH_W + 1.5)) / 4.0))
        return 0.0

    def _allocate_rcs(self, tau_des: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.rcs_names)
        if float(np.linalg.norm(tau_des)) < 250.0:
            return np.zeros(n), np.zeros(3)
        c = np.zeros(n + 6)
        c[:n] = 1.0
        c[n:] = 1000.0
        A_eq = np.hstack([self.rcs_Bt / 1e4, np.eye(3), -np.eye(3)])
        b_eq = tau_des / 1e4
        bounds = [(0.0, 1000.0)] * n + [(0.0, None)] * 6
        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not res.success:
            return np.zeros(n), np.zeros(3)
        u = res.x[:n]
        return u, self.rcs_Bt @ u

    def _clamp_tvc_torque(self, tau_des: np.ndarray, active_engs: tuple[int, ...], thrust_n: float) -> np.ndarray:
        n = len(active_engs)
        scale = thrust_n / max(n * THRUST_SL_NOM_N, 1.0)
        tau_yaw_lim = n * 10.69e6 * scale
        tau_pitch_lim = n * 10.69e6 * scale
        tau_roll_lim = (0.91e6 if n == 1 else (1.03e6 if n == 2 else 1.47e6)) * scale
        return np.clip(tau_des, -np.array([tau_yaw_lim, tau_pitch_lim, tau_roll_lim]), np.array([tau_yaw_lim, tau_pitch_lim, tau_roll_lim]))

    def _allocate_flaps(
        self,
        tau_des: np.ndarray,
        v_rel_b: np.ndarray,
        rho: float,
        a_snd: float,
        com_b: np.ndarray,
        dt_ctrl: float,
    ) -> dict[str, float]:
        q_lo, q_hi = -1.25, 0.15
        rate_max = 1.8
        base_q = {fn: float(np.clip(self.flap_q_prev[fn], q_lo, q_hi)) for fn in FLAP_NAMES}

        eps = 0.04
        ao0 = self.aero.compute_aero(v_rel_b, rho, a_snd, flap_q=base_q, com_override=com_b)
        J = np.zeros((3, 4))
        for j, fn in enumerate(FLAP_NAMES):
            # Flip perturbation direction at q_lo so saturated flaps keep a live Jacobian
            q_pert = base_q[fn] - eps if (base_q[fn] - eps >= q_lo) else base_q[fn] + eps
            dq = q_pert - base_q[fn]
            if abs(dq) > 1e-4:
                qp = dict(base_q)
                qp[fn] = q_pert
                aop = self.aero.compute_aero(v_rel_b, rho, a_snd, flap_q=qp, com_override=com_b)
                J[:, j] = (aop.torque_b - ao0.torque_b) / dq

        rhs = tau_des - ao0.torque_b
        lam = 0.02 * max(float(np.trace(J.T @ J)), 1e8)
        dq_cmd = np.linalg.solve(J.T @ J + lam * np.eye(4), J.T @ rhs)
        out: dict[str, float] = {}
        for j, fn in enumerate(FLAP_NAMES):
            step = float(np.clip(dq_cmd[j], -rate_max * dt_ctrl, rate_max * dt_ctrl))
            qn = float(np.clip(base_q[fn] + step, q_lo, q_hi))
            lim = self.flap_torque_lim.get(fn, 0.0)
            if lim > 0.0 and abs(ao0.hinge_torque_nm.get(fn, 0.0)) > 0.95 * lim and qn > base_q[fn]:
                qn = base_q[fn] - 0.5 * rate_max * dt_ctrl
            out[fn] = float(np.clip(qn, q_lo, q_hi))
        self.flap_q_prev = dict(out)
        return out

    def _zem_zev_accel(
        self, r_com: np.ndarray, v: np.ndarray, r_tgt: np.ndarray, v_tgt: np.ndarray, t_go: float
    ) -> np.ndarray:
        tg = max(0.35, float(t_go))
        return (
            np.array([0.0, 0.0, G0])
            + (6.0 / (tg * tg)) * (r_tgt - r_com - v * tg)
            + (2.0 / tg) * (v_tgt - v)
        )

    def step(
        self,
        t: float,
        r_ship_w: np.ndarray,
        v_w: np.ndarray,
        q_wb: np.ndarray,
        w_b: np.ndarray,
        mass_kg: float,
        dt_ctrl: float = 0.02,
        replan_dt: float = 0.20,
    ) -> GuidanceCmd:
        m, com_b, I_b = self.mass_model.state(mass_kg)
        R_wb = q_to_R(q_wb)
        r_com = r_ship_w + R_wb @ com_b
        r_com_tgt = np.array([0.0, 0.0, Z_SHIP_CATCH_W]) + self.mass_model.com_dry
        v_tgt = np.array([0.0, 0.0, -0.8])
        dz_rail = float(r_ship_w[2] - Z_SHIP_CATCH_W)
        arm_deg = self._arm_open_deg(float(r_ship_w[2]))
        rho, a_snd = isa_1976(float(r_ship_w[2]))
        v_rel_b = R_wb.T @ v_w
        tilt_deg = math.degrees(math.acos(float(np.clip(R_wb[2, 2], -1.0, 1.0))))
        h_trig = self._flip_trigger_alt(float(v_w[2]), m)

        # ---- Phase 1: BELLYFLOP ----
        if self.phase == "BELLYFLOP":
            if dz_rail <= h_trig:
                self.phase = "FLIP"
                self.t_flip_start = t
            else:
                # Hold near-flat bellyflop (|pitch| <= 4.6 deg, |roll| <= 6.9 deg) to avoid tumbling
                x_aim = 80.0
                err_xy = np.array([x_aim - r_ship_w[0], -r_ship_w[1]])
                v_xy_des = np.clip(0.04 * err_xy, -12.0, 12.0)
                bx = float(np.clip(0.015 * (v_xy_des[0] - v_w[0]), -0.08, 0.08))
                by = float(np.clip(0.020 * (v_xy_des[1] - v_w[1]), -0.12, 0.12))
                R_des = bellyflop_frame_from_leeward(np.array([bx, by, 1.0]))
                e_b = att_err_body(q_wb, R_des)
                tau_des = I_b @ (4.5 * e_b - 3.6 * w_b)
                flap_q = self._allocate_flaps(tau_des, v_rel_b, rho, a_snd, com_b, dt_ctrl)
                rcs_u, tau_rcs = (
                    self._allocate_rcs(tau_des * 0.25)
                    if float(np.linalg.norm(e_b)) > 0.12
                    else (np.zeros(len(self.rcs_names)), np.zeros(3))
                )
                return GuidanceCmd(
                    phase="BELLYFLOP",
                    active_engines=(),
                    thrust_n=0.0,
                    tau_tvc_b=np.zeros(3),
                    tau_rcs_b=tau_rcs,
                    rcs_u=rcs_u,
                    flap_q=flap_q,
                    arm_open_deg=arm_deg,
                    t_go=max(0.0, (dz_rail - h_trig) / max(5.0, -float(v_w[2]))) + self.nom_burn_s,
                    a_cmd_w=np.zeros(3),
                    tilt_deg=tilt_deg,
                    diagnostics={"h_trig": h_trig, "dz_rail": dz_rail},
                )

        # ---- Phase 2: FLIP (38% 3-eng / 48% 2-eng for crisp 1.0-1.8 s pitch-over) ----
        if self.phase == "FLIP":
            n_eng = 2 if self.engine_out_idx is not None else 3
            engs = self._active_engines(n_eng)
            thr_flip = 0.48 if self.engine_out_idx is not None else 0.38
            thrust_n = n_eng * thr_flip * THRUST_SL_NOM_N
            lat_lean = np.clip(-0.003 * (r_ship_w[:2] - np.array([25.0, 0.0])) - 0.014 * v_w[:2], -0.22, 0.22)
            R_des = frame_from_z_and_yref(np.array([lat_lean[0], lat_lean[1], 1.0]))
            e_b = att_err_body(q_wb, R_des)
            tau_des = I_b @ (9.5 * e_b - 4.4 * w_b)
            tau_tvc = self._clamp_tvc_torque(tau_des, engs, thrust_n)
            rcs_u, tau_rcs = self._allocate_rcs(tau_des - tau_tvc)
            flap_q = {
                "flap_aft_left": -1.22,
                "flap_aft_right": -1.22,
                "flap_fwd_left": 0.0,
                "flap_fwd_right": 0.0,
            }
            self.flap_q_prev = dict(flap_q)

            t_flip = t - (self.t_flip_start or t)
            if tilt_deg <= 42.0 and t_flip >= 0.8:
                self.phase = "BURN_2" if self.engine_out_idx is not None else "BURN_3"
                self.t_burn_start = t
                lo = max(6.0, self.nom_burn_s - 5.5)
                hi = self.nom_burn_s + 4.5
                self.plan = pick_best_tgo(
                    r_com, v_w, m, self.mass_model.m_dry, r_com_tgt, v_tgt,
                    self.eng_schedule, np.linspace(lo, hi, 9), t_created=t, max_tilt_deg=32.0,
                )
                self.t_go = self.plan.t_go if self.plan is not None else self.nom_burn_s
                self.t_go_max = self.t_go + 0.3
                self.last_plan_t = t

            return GuidanceCmd(
                phase="FLIP",
                active_engines=engs,
                thrust_n=thrust_n,
                tau_tvc_b=tau_tvc,
                tau_rcs_b=tau_rcs,
                rcs_u=rcs_u,
                flap_q=flap_q,
                arm_open_deg=arm_deg,
                t_go=self.nom_burn_s,
                a_cmd_w=R_wb[:, 2] * (thrust_n / m),
                tilt_deg=tilt_deg,
                solve_ms=0.0 if self.plan is None else self.plan.solve_ms,
                diagnostics={"h_trig": h_trig, "dz_rail": dz_rail},
            )

        # ---- Phase 3: BURN_3 -> BURN_2 -> BURN_1 (monotonic t_go + tower keep-out) ----
        if dz_rail <= 0.05 and abs(v_w[2]) < 5.0:
            self.phase = "CATCH"
            return GuidanceCmd(
                phase="CATCH", active_engines=(), thrust_n=0.0,
                tau_tvc_b=np.zeros(3), tau_rcs_b=np.zeros(3),
                rcs_u=np.zeros(len(self.rcs_names)),
                flap_q={fn: -0.60 for fn in FLAP_NAMES},
                arm_open_deg=0.0, t_go=0.0, a_cmd_w=np.zeros(3), tilt_deg=tilt_deg,
            )

        self.t_go_max = max(0.3, self.t_go_max - dt_ctrl)
        solve_ms = 0.0
        used_fb = False
        if (t - self.last_plan_t >= replan_dt and self.t_go > 2.2 and self.t_go_max >= 2.2) or self.plan is None:
            cand_t = np.unique(
                np.clip([self.t_go - 0.6, self.t_go - 0.2, self.t_go + 0.15], 2.2, max(2.2, self.t_go_max))
            )
            new_plan = pick_best_tgo(
                r_com, v_w, m, self.mass_model.m_dry, r_com_tgt, v_tgt,
                self.eng_schedule, cand_t, t_created=t, max_tilt_deg=32.0,
            )
            if new_plan is not None and new_plan.err_r < 25.0:
                self.plan = new_plan
                self.t_go = min(self.t_go_max, new_plan.t_go)
                solve_ms = new_plan.solve_ms
            else:
                self.fallbacks += 1
                used_fb = True
            self.last_plan_t = t

        n_eng = self.eng_schedule(0.0, self.t_go)
        engs = self._active_engines(n_eng)
        self.phase = f"BURN_{n_eng}"

        if self.t_go <= 1.6 or dz_rail < 20.0 or self.plan is None:
            used_fb = used_fb or (self.plan is None)
            tg_zem = max(0.45, min(2.2, dz_rail / max(1.0, -float(v_w[2])) * 1.15)) if dz_rail > 2.0 else 0.7
            a_cmd = self._zem_zev_accel(r_com, v_w, r_com_tgt, v_tgt, tg_zem)
            tilt_cap = 3.5 if dz_rail < 14.0 else 10.0
            horiz = float(np.linalg.norm(a_cmd[:2]))
            uz_pos = max(float(a_cmd[2]), 2.0)
            max_h = math.tan(math.radians(tilt_cap)) * uz_pos
            if horiz > max_h and horiz > 1e-6:
                a_cmd[:2] *= max_h / horiz
            a_cmd[2] = uz_pos
        else:
            a_cmd = self.plan.sample_u(t)

        if dz_rail < 8.0 and v_w[2] < -4.0:
            a_cmd[2] = max(a_cmd[2], G0 + 1.8 * (-v_w[2] - 0.8))

        a_mag = max(float(np.linalg.norm(a_cmd)), 1e-3)
        t_min = n_eng * self.min_throttle * THRUST_SL_NOM_N
        t_max = n_eng * THRUST_SL_NOM_N
        thrust_n = float(np.clip(a_mag * m, t_min, t_max))
        R_des = frame_from_z_and_yref(a_cmd / a_mag)
        e_b = att_err_body(q_wb, R_des)
        tau_des = I_b @ (11.0 * e_b - 5.8 * w_b)
        tau_tvc = self._clamp_tvc_torque(tau_des, engs, thrust_n)
        rcs_u, tau_rcs = (
            self._allocate_rcs(tau_des - tau_tvc)
            if (n_eng == 1 or abs(e_b[2]) > 0.08)
            else (np.zeros(len(self.rcs_names)), np.zeros(3))
        )

        flap_q = {fn: -0.95 for fn in FLAP_NAMES}
        self.flap_q_prev = dict(flap_q)
        self.t_go = max(0.0, self.t_go - dt_ctrl)

        return GuidanceCmd(
            phase=self.phase,
            active_engines=engs,
            thrust_n=thrust_n,
            tau_tvc_b=tau_tvc,
            tau_rcs_b=tau_rcs,
            rcs_u=rcs_u,
            flap_q=flap_q,
            arm_open_deg=arm_deg,
            t_go=self.t_go,
            a_cmd_w=a_cmd,
            tilt_deg=tilt_deg,
            solve_ms=solve_ms,
            used_fallback=used_fb,
            diagnostics={
                "dz_rail": dz_rail,
                "err_r_plan": 0.0 if self.plan is None else self.plan.err_r,
                "ko_viol": 0.0 if self.plan is None else self.plan.ko_viol,
            },
        )