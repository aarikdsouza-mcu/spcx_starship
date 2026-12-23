"""1:1 SI RTLS guidance, LCVx-MPC landing solver, and Pad 2 tower controller.

Reads vehicle geometry and cluster staging directly from configs.vehicle_v3_booster
(33 -> 15 -> 5 -> 3, with automatic 14 / 4 / 2 engine-out fallbacks).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any

import numpy as np

try:
    import cvxpy as cp
except Exception:  # pragma: no cover - optional fallback
    cp = None

try:
    import mujoco
except Exception:  # pragma: no cover - allows headless math self-test
    mujoco = None

G0: float = 9.80665
P0_PA: float = 101_325.0


class _VehicleProxy:
    """Delegates missing ResolvedVehicle fields to configs.vehicle_v3_booster.VEHICLE."""

    def __init__(self, base: Any) -> None:
        self._base = base
        try:
            from configs.vehicle_v3_booster import VEHICLE as fb
        except Exception:
            fb = None
        self._fallback = fb

    def __getattr__(self, name: str) -> Any:
        base = object.__getattribute__(self, "_base")
        if hasattr(base, name):
            return getattr(base, name)
        if name == "hover_catch_target_z_m":
            return float(self.tower_rail_top_z_m) + float(self.catch_pin_radius_m)
        fb = object.__getattribute__(self, "_fallback")
        if fb is not None and hasattr(fb, name):
            return getattr(fb, name)
        raise AttributeError(f"{type(base).__name__!r} object has no attribute {name!r}")


def wrap_vehicle(v: Any) -> Any:
    if isinstance(v, _VehicleProxy):
        return v
    req = (
        "hover_catch_target_z_m",
        "tower_rail_top_z_m",
        "catch_pin_radius_m",
        "z_catch_point_m",
        "cluster_15",
        "cluster_5",
        "cluster_3",
        "max_entry_g",
        "landing_reserve_prop_kg",
        "tvc_indices",
        "tvc_max_rad",
    )
    if all(hasattr(v, k) for k in req):
        return v
    return _VehicleProxy(v)


def _unit(vec: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    if n > 1e-8:
        return vec / n
    if fallback is not None:
        return fallback.copy()
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _approx_rho(alt_m: float) -> float:
    if alt_m >= 84_000.0:
        return 0.0
    h = max(0.0, alt_m)
    return 1.225 * math.exp(-h / 7_600.0)


def compute_cluster_tilt_limit_rad(v: Any, active_indices: tuple[int, ...]) -> float:
    """Exact max net thrust-vector deflection assuming equal throttle on active engines."""
    v = wrap_vehicle(v)
    tvc_set = set(v.tvc_indices)
    n_g = sum(1 for i in active_indices if i in tvc_set)
    n_f = len(active_indices) - n_g
    if n_g == 0:
        return 0.0
    th = float(v.tvc_max_rad)
    return math.atan2(n_g * math.sin(th), n_g * math.cos(th) + n_f)


def resolve_symmetric_cluster(
    desired: tuple[int, ...],
    healthy_mask: np.ndarray,
    v: Any,
) -> tuple[int, ...]:
    """Filter desired engines by health; keep opposing outer pair (13, 23) symmetric."""
    act = [i for i in desired if 0 <= i < len(healthy_mask) and bool(healthy_mask[i])]
    # If one outer bell in cluster_15 failed, drop its opposite to keep zero static offset.
    if (13 in desired and 23 in desired) and ((13 in act) != (23 in act)):
        act = [i for i in act if i not in (13, 23)]
    return tuple(act)


def predict_impact_xy(
    pos_w: np.ndarray,
    vel_w: np.ndarray,
    mass_kg: float,
    wind_w: np.ndarray,
    v: Any,
    z_target: float,
    dt_p: float = 1.5,
    max_steps: int = 260,
    cd_axial: float = 1.35,
    cd_side: float = 1.15,
) -> tuple[np.ndarray, float]:
    """Fast RK2 ballistic + drag + wind impact propagator to z = z_target."""
    v = wrap_vehicle(v)
    p = np.asarray(pos_w, dtype=np.float64).copy()
    vel = np.asarray(vel_w, dtype=np.float64).copy()
    if p[2] <= z_target:
        return p[:2].copy(), 0.0

    area_ax = float(v.ref_area_m2)
    area_side = float(v.diameter_m * v.height_m) * 0.65
    m_inv = 1.0 / max(float(mass_kg), 1.0)
    wx, wy = float(wind_w[0]), float(wind_w[1])
    t_acc = 0.0

    def deriv(px: np.ndarray, vx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        alt = float(px[2])
        rho = _approx_rho(alt)
        r_earth = 6_371_000.0
        g_loc = G0 * (r_earth / (r_earth + max(0.0, alt))) ** 2
        v_rel = np.array([vx[0] - wx, vx[1] - wy, vx[2]], dtype=np.float64)
        spd = float(np.linalg.norm(v_rel))
        if rho > 0.0 and spd > 1e-3:
            # Blend axial bluff drag (vertical) and cylinder crossflow drag (lateral).
            c_xy = cd_side * area_side
            c_z = cd_axial * area_ax
            # Use effective area along each axis scaled by |v_rel|.
            f_x = -0.5 * rho * c_xy * 0.18 * spd * v_rel[0]
            f_y = -0.5 * rho * c_xy * 0.18 * spd * v_rel[1]
            f_z = -0.5 * rho * c_z * spd * v_rel[2]
            acc = np.array([f_x * m_inv, f_y * m_inv, f_z * m_inv - g_loc], dtype=np.float64)
        else:
            acc = np.array([0.0, 0.0, -g_loc], dtype=np.float64)
        return vx, acc

    for _ in range(max_steps):
        p_prev = p.copy()
        k1p, k1v = deriv(p, vel)
        p_mid = p + 0.5 * dt_p * k1p
        v_mid = vel + 0.5 * dt_p * k1v
        k2p, k2v = deriv(p_mid, v_mid)
        p = p + dt_p * k2p
        vel = vel + dt_p * k2v
        t_acc += dt_p
        if p[2] <= z_target:
            dz = float(p_prev[2] - p[2])
            frac = float(np.clip((p_prev[2] - z_target) / max(dz, 1e-6), 0.0, 1.0))
            xy = p_prev[:2] + frac * (p[:2] - p_prev[:2])
            return xy, t_acc - (1.0 - frac) * dt_p

    return p[:2].copy(), t_acc


def analytic_zem_zev_force(
    p_err: np.ndarray,
    vel: np.ndarray,
    v_tgt: np.ndarray,
    m0: float,
    g_loc: float,
    f_min: float,
    f_max: float,
    tilt_max_rad: float,
    t_go: float,
) -> np.ndarray:
    """Closed-form ZEM/ZEV force command clamped to thrust band and tilt cone."""
    tg = max(t_go, 0.9)
    # p_err = p_tgt - p
    a_xy = (6.0 * p_err[:2] / (tg * tg)) - (4.0 * vel[:2] + 2.0 * v_tgt[:2]) / tg
    a_z = g_loc + (6.0 * p_err[2] / (tg * tg)) - (4.0 * vel[2] + 2.0 * v_tgt[2]) / tg
    # Keep upward acceleration positive before clamping tilt.
    a_z = max(a_z, 0.35 * g_loc)
    max_lat = a_z * math.tan(tilt_max_rad)
    lat_n = float(np.linalg.norm(a_xy))
    if lat_n > max_lat and lat_n > 1e-8:
        a_xy = a_xy * (max_lat / lat_n)
    f_vec = m0 * np.array([a_xy[0], a_xy[1], a_z], dtype=np.float64)
    f_mag = float(np.linalg.norm(f_vec))
    f_clamped = float(np.clip(f_mag, f_min, f_max))
    if f_mag < 1e-6:
        return np.array([0.0, 0.0, f_clamped], dtype=np.float64)
    return f_vec * (f_clamped / f_mag)


@dataclass
class LCVxStats:
    backend: str = "cvxpy/CLARABEL"
    solves: int = 0
    fallbacks: int = 0
    total_ms: float = 0.0
    max_loss_gap: float = 0.0
    last_t_go: float = 0.0

    def summary(self) -> dict[str, Any]:
        avg_ms = self.total_ms / max(self.solves, 1)
        return {
            "backend": self.backend,
            "solves": self.solves,
            "fallbacks": self.fallbacks,
            "avg_ms": round(avg_ms, 2),
            "max_loss_gap": round(self.max_loss_gap, 4),
            "last_t_go": round(self.last_t_go, 2),
        }


class LCVxBoosterSolver:
    """Acikmese-Ploen lossless convexification SOCP solver (receding-horizon MPC)."""

    def __init__(self, use_cvxpy: bool = True, horizon_n: int = 14) -> None:
        self.use_cvxpy = bool(use_cvxpy and cp is not None)
        self.horizon_n = int(horizon_n)
        self.stats = LCVxStats(backend="cvxpy/CLARABEL" if self.use_cvxpy else "analytic")
        self._last_f_seq: np.ndarray | None = None
        self._seq_dt: float = 0.1
        self._seq_age: float = 99.0

    def estimate_t_go(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        p_tgt: np.ndarray,
        m0: float,
        f_max: float,
        g_loc: float,
    ) -> float:
        z_rem = max(0.0, float(p0[2] - p_tgt[2]))
        v_down = max(0.0, float(-v0[2]))
        a_nom = max(0.68 * (f_max / max(m0, 1.0)) - g_loc, 2.5)
        tg_v = (v_down + math.sqrt(v_down * v_down + 2.0 * a_nom * z_rem)) / a_nom
        d_xy = float(np.linalg.norm(p_tgt[:2] - p0[:2]))
        a_lat = max(0.22 * (f_max / max(m0, 1.0)), 2.0)
        tg_lat = math.sqrt(4.0 * d_xy / a_lat)
        return float(np.clip(max(tg_v, tg_lat, 1.0), 1.0, 22.0))

    def cached_force(self, dt_step: float) -> np.ndarray | None:
        if self._last_f_seq is None:
            return None
        self._seq_age += dt_step
        idx = int(self._seq_age / max(self._seq_dt, 1e-4))
        idx = min(idx, len(self._last_f_seq) - 1)
        return self._last_f_seq[idx].copy()

    def solve(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        p_tgt: np.ndarray,
        v_tgt: np.ndarray,
        m0: float,
        m_prop: float,
        f_min: float,
        f_max: float,
        mdot_max: float,
        isp_eff: float,
        g_loc: float,
        tilt_max_rad: float,
        x_floor: float | None = None,
        horizon_n: int | None = None,
        t_go_override: float | None = None,
    ) -> tuple[np.ndarray, float, bool]:
        """Solve one MPC step. Returns (force_world_n, t_go_s, used_cvxpy)."""
        t_go = (
            float(t_go_override)
            if t_go_override is not None
            else self.estimate_t_go(p0, v0, p_tgt, m0, f_max, g_loc)
        )
        self.stats.last_t_go = t_go

        if not self.use_cvxpy or t_go < 1.1:
            f_fb = analytic_zem_zev_force(p_tgt - p0, v0, v_tgt, m0, g_loc, f_min, f_max, tilt_max_rad, t_go)
            self._last_f_seq = np.repeat(f_fb[None, :], 2, axis=0)
            self._seq_dt = 0.2
            self._seq_age = 0.0
            return f_fb, t_go, False

        n = int(horizon_n or self.horizon_n)
        dt_s = t_go / float(n)
        alpha = 1.0 / max(isp_eff * G0, 1.0)
        g_vec = np.array([0.0, 0.0, -g_loc], dtype=np.float64)
        cos_tilt = math.cos(float(np.clip(tilt_max_rad, 0.02, 0.45)))
        m_floor = max(0.50 * m0, m0 - max(0.0, m_prop))
        z_min = math.log(m_floor / max(m0, 1.0))
        x_min_lim = min(float(x_floor), float(p0[0]) - 0.5) if x_floor is not None else None

        # Shift origin to target so solver sees well-conditioned O(1..100) variables.
        p_init = np.asarray(p0 - p_tgt, dtype=np.float64)
        p_end = np.zeros(3, dtype=np.float64)

        p = cp.Variable((n + 1, 3))
        vel = cp.Variable((n + 1, 3))
        z = cp.Variable(n + 1)
        u = cp.Variable((n, 3))
        sigma = cp.Variable(n)

        cons: list[Any] = [
            p[0] == p_init,
            vel[0] == v0,
            z[0] == 0.0,
        ]
        # Reference log-mass curve (normalized: z = ln(m / m0)).
        for k in range(n):
            m_ref_k = max(m_floor, m0 - mdot_max * k * dt_s)
            z0_k = math.log(m_ref_k / max(m0, 1.0))
            inv_m_ref = math.exp(-z0_k) / max(m0, 1.0)
            mu_lo = f_min * inv_m_ref
            mu_hi = f_max * inv_m_ref

            cons.append(p[k + 1] == p[k] + vel[k] * dt_s + 0.5 * (u[k] + g_vec) * (dt_s * dt_s))
            cons.append(vel[k + 1] == vel[k] + (u[k] + g_vec) * dt_s)
            cons.append(z[k + 1] == z[k] - alpha * sigma[k] * dt_s)
            cons.append(cp.norm(u[k], 2) <= sigma[k])
            cons.append(u[k, 2] >= sigma[k] * cos_tilt)
            cons.append(sigma[k] >= mu_lo * (1.0 - (z[k] - z0_k)))
            cons.append(sigma[k] <= mu_hi * (1.0 - (z[k] - z0_k)))
            cons.append(z[k + 1] >= z_min)
            cons.append(z[k + 1] <= 0.0)
            if x_min_lim is not None:
                cons.append(p[k + 1, 0] + float(p_tgt[0]) >= x_min_lim)

        # Exact L2 terminal penalties avoid infeasibility on tight handovers.
        obj = (
            cp.sum(sigma) * dt_s
            + 260.0 * cp.norm(p[n] - p_end, 2)
            + 90.0 * cp.norm(vel[n] - v_tgt, 2)
            + 0.04 * cp.sum_squares(u[1:] - u[:-1])
        )
        prob = cp.Problem(cp.Minimize(obj), cons)

        t0 = time.perf_counter()
        self.stats.solves += 1
        try:
            prob.solve(
                solver=cp.CLARABEL,
                max_iter=100,
                tol_gap_abs=1e-4,
                tol_gap_rel=1e-4,
                tol_feas=1e-4,
                verbose=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            self.stats.total_ms += elapsed_ms
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and u.value is not None and sigma.value is not None:
                u_val = np.asarray(u.value, dtype=np.float64)
                s_val = np.asarray(sigma.value, dtype=np.float64)
                z_val = np.asarray(z.value, dtype=np.float64)
                if np.all(np.isfinite(u_val)) and np.all(np.isfinite(s_val)):
                    gap = float(np.max(np.abs(s_val - np.linalg.norm(u_val, axis=1))))
                    self.stats.max_loss_gap = max(self.stats.max_loss_gap, gap)
                    m_seq = m0 * np.exp(z_val[:n])
                    f_seq = u_val * m_seq[:, None]
                    self._last_f_seq = f_seq
                    self._seq_dt = dt_s
                    self._seq_age = 0.0
                    return f_seq[0].copy(), t_go, True
        except Exception:
            self.stats.total_ms += (time.perf_counter() - t0) * 1e3

        self.stats.fallbacks += 1
        f_fb = analytic_zem_zev_force(p_tgt - p0, v0, v_tgt, m0, g_loc, f_min, f_max, tilt_max_rad, t_go)
        self._last_f_seq = np.repeat(f_fb[None, :], 2, axis=0)
        self._seq_dt = 0.2
        self._seq_age = 0.0
        return f_fb, t_go, False


class Pad2TowerController:
    """Drives carriage_act, arm_left_act, arm_right_act and detects pin-rail contacts."""

    def __init__(self, model: Any, v: Any) -> None:
        self.v = wrap_vehicle(v)
        self.aid_carriage = -1
        self.aid_left = -1
        self.aid_right = -1
        self.gid_pin_l = -1
        self.gid_pin_r = -1
        self.gid_rail_l = -1
        self.gid_rail_r = -1
        self.enabled = False
        if mujoco is None or model is None:
            return
        self.aid_carriage = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "carriage_act")
        self.aid_left = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "arm_left_act")
        self.aid_right = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "arm_right_act")
        self.gid_pin_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "catch_pin_left")
        self.gid_pin_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "catch_pin_right")
        self.gid_rail_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arm_left_rail")
        self.gid_rail_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arm_right_rail")
        self.enabled = self.aid_left >= 0 and self.aid_right >= 0
        self.arm_cmd_rad = 0.0
        self.carriage_cmd_m = 0.0

    def update(self, data: Any, pin_w: np.ndarray, phase: str, dt: float) -> tuple[bool, bool]:
        """Command chopsticks and return (left_pin_rail_hit, right_pin_rail_hit)."""
        if self.enabled:
            if phase in ("HOT_STAGE", "FLIP", "BOOSTBACK", "COAST", "GLIDE", "ENTRY_BURN"):
                tgt_open = 0.42  # ~10.8 m half-gap at x=0, clears ±7.2 m pin tips cleanly
            elif phase in ("LANDING_5", "LANDING_3"):
                # Close as soon as booster is laterally aligned above the rails.
                if (
                    float(pin_w[2]) > float(self.v.tower_rail_top_z_m) + 1.5
                    and abs(float(pin_w[1])) < 0.72
                    and -7.0 < float(pin_w[0]) < 13.0
                ):
                    tgt_open = 0.0
                elif float(pin_w[2]) <= float(self.v.tower_rail_top_z_m) + 1.5:
                    tgt_open = 0.0
                else:
                    tgt_open = 0.42
            elif phase == "CAUGHT":
                tgt_open = 0.0
            else:
                tgt_open = 0.42

            rate = 0.35 * dt  # ~1.2 s full swing
            self.arm_cmd_rad = float(np.clip(tgt_open, self.arm_cmd_rad - rate, self.arm_cmd_rad + rate))
            self.carriage_cmd_m = 0.0

            if self.aid_carriage >= 0:
                data.ctrl[self.aid_carriage] = self.carriage_cmd_m
            data.ctrl[self.aid_left] = self.arm_cmd_rad
            data.ctrl[self.aid_right] = -self.arm_cmd_rad

        l_hit, r_hit = False, False
        if self.gid_pin_l >= 0 and self.gid_rail_l >= 0:
            for ci in range(int(data.ncon)):
                c = data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 == self.gid_pin_l and g2 == self.gid_rail_l) or (g2 == self.gid_pin_l and g1 == self.gid_rail_l):
                    l_hit = True
                if (g1 == self.gid_pin_r and g2 == self.gid_rail_r) or (g2 == self.gid_pin_r and g1 == self.gid_rail_r):
                    r_hit = True
        return l_hit, r_hit


@dataclass
class RTLSCommand:
    phase: str
    eta_tgt: np.ndarray
    z_d: np.ndarray
    tau_rcs_w: np.ndarray
    wn_att: float
    zeta_att: float
    active_cluster: tuple[int, ...]
    done: bool = False
    outcome: str = ""


class RTLSGuidanceV3:
    """Closed-loop HOT_STAGE -> FLIP -> BOOSTBACK -> COAST -> GLIDE -> ENTRY -> 5 -> 3 -> CATCH."""

    def __init__(
        self,
        v: Any,
        healthy_mask: np.ndarray,
        wind_w: np.ndarray,
        use_cvxpy: bool = True,
        bb_offset_m: float = 250.0,
        catch_hold_s: float = 3.0,
        landing_eo: tuple[int, ...] = (),
        replan_dt: float = 0.10,
    ) -> None:
        v = wrap_vehicle(v)
        self.v = v
        self.n_eng = len(v.engine_xy_m)
        self.healthy = healthy_mask.astype(bool).copy()
        self.wind_w = np.asarray(wind_w, dtype=np.float64).copy()
        self.bb_offset_m = float(bb_offset_m)
        self.catch_hold_s = float(catch_hold_s)
        self.landing_eo = tuple(int(i) for i in landing_eo if 0 <= int(i) < self.n_eng)
        self.landing_eo_applied = False
        self.replan_dt = float(replan_dt)
        self._replan_timer = 0.0
        self._last_pred_xy = np.zeros(2, dtype=np.float64)
        self._pred_timer = 0.0
        self.post_catch_t = 0.0
        self.done = False
        self.outcome = ""
        self.max_entry_g = 0.0
        self.max_drag_g = 0.0
        self.events: dict[str, dict[str, Any]] = {}
        self.solver = LCVxBoosterSolver(use_cvxpy=use_cvxpy, horizon_n=14)
        self.target_pin_w = np.array([0.0, 0.0, float(v.hover_catch_target_z_m)], dtype=np.float64)
        self._prev_phase = ""

    def _log_event(self, phase: str, t_mission: float, pin_w: np.ndarray, vel: np.ndarray, m_prop: float, extra: str = "") -> None:
        if phase not in self.events:
            rec = {
                "t_s": round(t_mission, 2),
                "x": round(float(pin_w[0]), 1),
                "y": round(float(pin_w[1]), 1),
                "z_pin": round(float(pin_w[2]), 1),
                "vx": round(float(vel[0]), 1),
                "vz": round(float(vel[2]), 1),
                "prop_t": round(m_prop / 1e3, 1),
            }
            self.events[phase] = rec
            suf = f" | {extra}" if extra else ""
            print(
                f"[RTLS T+{t_mission:6.1f}s] {phase:<11} | pin=({pin_w[0]:+7.1f},{pin_w[1]:+6.1f},{pin_w[2]:7.1f}) m | "
                f"v=({vel[0]:+6.1f},{vel[2]:+6.1f}) m/s | prop={m_prop/1e3:6.1f} t{suf}"
            )

    def _rcs_attitude_torque(
        self,
        R_w: np.ndarray,
        z_b_w: np.ndarray,
        z_d: np.ndarray,
        omega_b: np.ndarray,
        i_perp: float,
        max_torque_nm: float,
        wn: float = 0.75,
        zeta: float = 0.95,
    ) -> np.ndarray:
        dot_zd = float(np.clip(np.dot(z_b_w, z_d), -1.0, 1.0))
        ang_err = math.acos(dot_zd)
        e_w = np.cross(z_b_w, z_d)
        en = float(np.linalg.norm(e_w))
        if en > 1e-4:
            axis_w = e_w / en
        else:
            axis_w = np.cross(z_b_w, np.array([1.0, 0.0, 0.0], dtype=np.float64))
            axis_w = _unit(axis_w, np.array([0.0, -1.0, 0.0], dtype=np.float64))
        e_b = R_w.T @ (ang_err * axis_w)
        tau_b = (i_perp * wn * wn) * e_b - (2.0 * zeta * i_perp * wn) * omega_b
        # Pure pitch/yaw RCS (roll handled separately)
        tau_b[2] = 0.0
        mag = float(np.linalg.norm(tau_b[:2]))
        if mag > max_torque_nm:
            tau_b[:2] *= max_torque_nm / mag
        # Limit angular rate cleanly so flips never spin away.
        if abs(float(omega_b[0])) > 0.55 and np.sign(omega_b[0]) == np.sign(tau_b[0]):
            tau_b[0] = 0.0
        if abs(float(omega_b[1])) > 0.55 and np.sign(omega_b[1]) == np.sign(tau_b[1]):
            tau_b[1] = 0.0
        return R_w @ tau_b

    def _force_to_throttle(
        self,
        f_world_cmd: np.ndarray,
        active: tuple[int, ...],
        p_amb_pa: float,
        m_prop: float,
        tilt_max_rad: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        eta_tgt = np.zeros(self.n_eng, dtype=np.float64)
        n_act = len(active)
        if n_act == 0 or m_prop <= 10.0:
            return eta_tgt, np.array([0.0, 0.0, 1.0], dtype=np.float64)

        f_mag = float(np.linalg.norm(f_world_cmd))
        z_d = _unit(f_world_cmd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        tilt = math.acos(float(np.clip(z_d[2], -1.0, 1.0)))
        if tilt > tilt_max_rad:
            xy = _unit(z_d[:2], np.array([1.0, 0.0], dtype=np.float64))
            z_d = np.array([xy[0] * math.sin(tilt_max_rad), xy[1] * math.sin(tilt_max_rad), math.cos(tilt_max_rad)])

        f_vac = float(self.v.thrust_per_eng_vac_n)
        p_loss = float(self.v.nozzle_exit_area_m2) * float(p_amb_pa)
        thr = ((f_mag / n_act) + p_loss) / max(f_vac, 1.0)
        thr = float(np.clip(thr, float(self.v.min_throttle), 1.0))
        for i in active:
            eta_tgt[i] = thr
        return eta_tgt, z_d

    def _thrust_bounds_amb(self, active: tuple[int, ...], p_amb_pa: float) -> tuple[float, float, float]:
        n_act = len(active)
        f_vac = float(self.v.thrust_per_eng_vac_n)
        p_loss = float(self.v.nozzle_exit_area_m2) * float(p_amb_pa)
        f_max = n_act * max(0.0, f_vac - p_loss)
        f_min = n_act * max(0.0, float(self.v.min_throttle) * f_vac - p_loss)
        mdot_max = n_act * float(self.v.mdot_per_eng_max_kg_s)
        return f_min, f_max, mdot_max

    def update(
        self,
        dt: float,
        t_mission: float,
        t_phase: float,
        phase: str,
        pos_w: np.ndarray,
        vel_w: np.ndarray,
        R_w: np.ndarray,
        omega_b: np.ndarray,
        com_z_m: float,
        z_exit_local: float,
        inertia: np.ndarray,
        m_tot: float,
        m_prop: float,
        p_amb_pa: float,
        g_loc: float,
        f_aero_w: np.ndarray,
        f_axial_tot: float,
        l_hit: bool,
        r_hit: bool,
    ) -> RTLSCommand:
        v = self.v
        z_b_w = R_w @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        pin_w = pos_w + R_w @ np.array([0.0, 0.0, z_exit_local + float(v.z_catch_point_m)], dtype=np.float64)
        z_rem = float(pin_w[2] - self.target_pin_w[2])
        v_down = max(0.0, float(-vel_w[2]))
        d_xy = float(np.linalg.norm(pin_w[:2] - self.target_pin_w[:2]))
        i_perp = float(inertia[0])
        isp_eff = float(v.isp_sl_s) * (1.0 + 0.04 * (1.0 - float(p_amb_pa) / P0_PA))

        drag_g = float(np.linalg.norm(f_aero_w)) / max(m_tot * G0, 1.0)
        if phase in ("GLIDE", "ENTRY_BURN", "LANDING_5", "LANDING_3"):
            self.max_drag_g = max(self.max_drag_g, drag_g)
        if phase in ("ENTRY_BURN", "LANDING_5", "LANDING_3"):
            ng_g = (f_axial_tot + float(np.linalg.norm(f_aero_w))) / max(m_tot * G0, 1.0)
            self.max_entry_g = max(self.max_entry_g, ng_g)

        # Refresh ballistic impact prediction at 10 Hz during return phases.
        self._pred_timer -= dt
        if self._pred_timer <= 0.0 and phase in ("FLIP", "BOOSTBACK", "COAST", "GLIDE"):
            self._pred_timer = 0.10
            self._last_pred_xy, _ = predict_impact_xy(
                pin_w, vel_w, m_tot, self.wind_w, v, float(self.target_pin_w[2])
            )

        if phase != self._prev_phase:
            self._replan_timer = 0.0
            self._prev_phase = phase

        eta_tgt = np.zeros(self.n_eng, dtype=np.float64)
        z_d = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        tau_rcs_w = np.zeros(3, dtype=np.float64)
        wn_att, zeta_att = 1.65, 0.92
        active: tuple[int, ...] = ()
        new_phase = phase

        # Horizontal vector pointing from booster toward Pad 2.
        r_xy = pin_w[:2] - self.target_pin_w[:2]
        dist_xy = float(np.linalg.norm(r_xy))
        u_back = -r_xy / dist_xy if dist_xy > 10.0 else np.array([-1.0, 0.0], dtype=np.float64)
        u_cross = np.array([-u_back[1], u_back[0]], dtype=np.float64)

        if phase == "HOT_STAGE":
            self._log_event("HOT_STAGE", t_mission, pin_w, vel_w, m_prop)
            z_d = z_b_w.copy()
            if t_phase >= 2.0:
                new_phase = "FLIP"

        elif phase == "FLIP":
            self._log_event("FLIP", t_mission, pin_w, vel_w, m_prop)
            pitch_bb = math.radians(float(np.clip(18.0 - 0.015 * float(vel_w[2]), -6.0, 22.0)))
            z_d = np.array(
                [u_back[0] * math.cos(pitch_bb), u_back[1] * math.cos(pitch_bb), math.sin(pitch_bb)],
                dtype=np.float64,
            )
            tau_rcs_w = self._rcs_attitude_torque(R_w, z_b_w, z_d, omega_b, i_perp, max_torque_nm=4.8e7, wn=0.80)
            active = resolve_symmetric_cluster(v.cluster_5, self.healthy, v)
            align = float(np.dot(z_b_w, z_d))
            if align > 0.55 and m_prop > 160_000.0:
                for i in active:
                    eta_tgt[i] = float(v.min_throttle)
            if align > 0.88 or t_phase >= 11.0:
                new_phase = "BOOSTBACK"

        elif phase == "BOOSTBACK":
            self._log_event(
                "BOOSTBACK", t_mission, pin_w, vel_w, m_prop,
                f"pred=({self._last_pred_xy[0]:+.0f},{self._last_pred_xy[1]:+.0f}) m",
            )
            active = resolve_symmetric_cluster(v.cluster_15, self.healthy, v)
            pitch_bb = math.radians(float(np.clip(16.0 - 0.015 * float(vel_w[2]), -6.0, 20.0)))
            # Lateral bias drives crossrange impact prediction straight to y=0.
            e_cross = float(np.dot(self._last_pred_xy - self.target_pin_w[:2], u_cross))
            lat_bias = float(np.clip(-0.00045 * e_cross, -0.35, 0.35))
            h_dir = _unit(u_back + lat_bias * u_cross, u_back)
            z_d = np.array(
                [h_dir[0] * math.cos(pitch_bb), h_dir[1] * math.cos(pitch_bb), math.sin(pitch_bb)],
                dtype=np.float64,
            )
            wn_att, zeta_att = 1.90, 0.92
            f_min, f_max, _ = self._thrust_bounds_amb(active, p_amb_pa)
            # Cap axial acceleration to 4.0 g during boostback.
            f_cap = min(f_max, 4.0 * G0 * m_tot)
            f_vac = float(v.thrust_per_eng_vac_n)
            p_loss = float(v.nozzle_exit_area_m2) * float(p_amb_pa)
            thr = float(np.clip(((f_cap / max(len(active), 1)) + p_loss) / max(f_vac, 1.0), v.min_throttle, 1.0))
            if m_prop > 10.0:
                for i in active:
                    eta_tgt[i] = thr

            # Range remaining along the original downrange axis (positive = still east of target).
            r_pred_along = float(np.dot(self._last_pred_xy - self.target_pin_w[:2], -u_back))
            if t_phase >= 2.0 and (r_pred_along <= self.bb_offset_m or m_prop <= 170_000.0):
                self._log_event(
                    "COAST", t_mission, pin_w, vel_w, m_prop,
                    f"cut_pred=({self._last_pred_xy[0]:+.0f},{self._last_pred_xy[1]:+.0f}) m",
                )
                new_phase = "COAST"

        elif phase == "COAST":
            v_rel = vel_w - self.wind_w
            v_spd = float(np.linalg.norm(v_rel))
            # Reorient tail-first; blend upright near apogee where speed is low.
            tail_up = -v_rel / v_spd if v_spd > 40.0 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            blend = float(np.clip((float(vel_w[2]) + 80.0) / 300.0, 0.0, 0.65))
            z_d = _unit((1.0 - blend) * tail_up + blend * np.array([0.0, 0.0, 1.0], dtype=np.float64))
            tau_rcs_w = self._rcs_attitude_torque(R_w, z_b_w, z_d, omega_b, i_perp, max_torque_nm=3.2e7, wn=0.65)
            if float(vel_w[2]) < -15.0 and float(pos_w[2]) < 45_000.0:
                new_phase = "GLIDE"

        elif phase == "GLIDE":
            self._log_event(
                "GLIDE", t_mission, pin_w, vel_w, m_prop,
                f"pred=({self._last_pred_xy[0]:+.0f},{self._last_pred_xy[1]:+.0f}) m",
            )
            v_rel = vel_w - self.wind_w
            tail_up = _unit(-v_rel, np.array([0.0, 0.0, 1.0], dtype=np.float64))
            # Aim slightly east of tower at high altitude, shifting onto Pad 2 center on descent.
            aim_x = 120.0 * float(np.clip((z_rem - 2_500.0) / 10_000.0, 0.0, 1.0))
            aim_xy = np.array([aim_x, 0.0], dtype=np.float64)
            err_xy = aim_xy - self._last_pred_xy
            # Tail-first falling aerodynamics: tilting nose (+xy) pushes trajectory (-xy).
            aoa_xy = np.clip(-0.00055 * err_xy, -0.38, 0.38)
            aoa_n = float(np.linalg.norm(aoa_xy))
            max_aoa = math.radians(22.0)
            if aoa_n > max_aoa:
                aoa_xy *= max_aoa / aoa_n
            z_d = _unit(np.array([tail_up[0] + aoa_xy[0], tail_up[1] + aoa_xy[1], max(tail_up[2], 0.55)]))
            tau_rcs_w = self._rcs_attitude_torque(R_w, z_b_w, z_d, omega_b, i_perp, max_torque_nm=2.8e7, wn=0.72)

            # Cap-aware ignition gate for cluster_15 entry burn.
            e_cand = resolve_symmetric_cluster(v.cluster_15, self.healthy, v)
            _, f_15_max, _ = self._thrust_bounds_amb(e_cand, p_amb_pa)
            a_cap = min(float(v.max_entry_g) * G0, f_15_max / max(m_tot, 1.0))
            a_net = max(0.82 * a_cap - g_loc, 2.5)
            s_stop = (v_down * v_down) / (2.0 * a_net)
            if v_down > 45.0 and (z_rem <= 1.28 * s_stop + 200.0 or z_rem <= 1_150.0):
                if self.landing_eo and not self.landing_eo_applied:
                    self.landing_eo_applied = True
                    for idx in self.landing_eo:
                        self.healthy[idx] = False
                    print(f"[RTLS] LANDING ENGINE-OUT injected: {self.landing_eo}")
                new_phase = "ENTRY_BURN"

        elif phase == "ENTRY_BURN":
            active = resolve_symmetric_cluster(v.cluster_15, self.healthy, v)
            self._log_event(
                "ENTRY_BURN", t_mission, pin_w, vel_w, m_prop,
                f"active={len(active)}",
            )
            f_min, f_max, _ = self._thrust_bounds_amb(active, p_amb_pa)
            f_drag = float(np.linalg.norm(f_aero_w))
            f_cap = min(f_max, max(f_min, float(v.max_entry_g) * G0 * m_tot - f_drag))
            tilt_max = compute_cluster_tilt_limit_rad(v, active)
            # Aim slightly east of tower until slowing into terminal corridor.
            x_off = 18.0 * float(np.clip((z_rem - 350.0) / 1_200.0, 0.0, 1.0))
            p_tgt = self.target_pin_w + np.array([x_off, 0.0, 320.0], dtype=np.float64)
            v_tgt = np.array([0.0, 0.0, -58.0], dtype=np.float64)
            t_go_e = self.solver.estimate_t_go(pin_w, vel_w, p_tgt, m_tot, f_cap, g_loc)
            f_cmd = analytic_zem_zev_force(p_tgt - pin_w, vel_w, v_tgt, m_tot, g_loc, f_min, f_cap, tilt_max, t_go_e)
            eta_tgt, z_d = self._force_to_throttle(f_cmd, active, p_amb_pa, m_prop, tilt_max)
            wn_att, zeta_att = 1.85, 0.92

            if (z_rem <= 440.0 and v_down <= 95.0) or (z_rem <= 320.0 and v_down <= 118.0):
                new_phase = "LANDING_5"

        elif phase in ("LANDING_5", "LANDING_3"):
            if phase == "LANDING_5":
                active = resolve_symmetric_cluster(v.cluster_5, self.healthy, v)
                self._log_event("LANDING_5", t_mission, pin_w, vel_w, m_prop, f"active={len(active)}")
                p_tgt = self.target_pin_w + np.array([0.0, 0.0, 0.0], dtype=np.float64)
                v_tgt = np.array([0.0, 0.0, -1.6], dtype=np.float64)
                wn_att, zeta_att = 1.55, 0.95
                horizon_n = 14
                x_floor = -3.8
            else:
                active = resolve_symmetric_cluster(v.cluster_3, self.healthy, v)
                self._log_event("LANDING_3", t_mission, pin_w, vel_w, m_prop, f"active={len(active)}")
                # Aim slightly through rail plane so receding-horizon MPC never stalls above 110.45 m.
                p_tgt = self.target_pin_w + np.array([0.0, 0.0, -0.35], dtype=np.float64)
                v_tgt = np.array([0.0, 0.0, -1.6], dtype=np.float64)
                wn_att, zeta_att = 1.15, 0.95
                horizon_n = 8
                x_floor = -2.5

            f_min, f_max, mdot_max = self._thrust_bounds_amb(active, p_amb_pa)
            tilt_max = min(compute_cluster_tilt_limit_rad(v, active), math.radians(14.0 if phase == "LANDING_5" else 12.0))
            self._replan_timer -= dt
            if self._replan_timer <= 0.0:
                self._replan_timer = self.replan_dt
                f_cmd, _, _ = self.solver.solve(
                    p0=pin_w,
                    v0=vel_w,
                    p_tgt=p_tgt,
                    v_tgt=v_tgt,
                    m0=m_tot,
                    m_prop=m_prop,
                    f_min=f_min,
                    f_max=f_max,
                    mdot_max=mdot_max,
                    isp_eff=isp_eff,
                    g_loc=g_loc,
                    tilt_max_rad=tilt_max,
                    x_floor=x_floor,
                    horizon_n=horizon_n,
                )
            else:
                f_cmd = self.solver.cached_force(dt)
                if f_cmd is None:
                    f_cmd = analytic_zem_zev_force(p_tgt - pin_w, vel_w, v_tgt, m_tot, g_loc, f_min, f_max, tilt_max, 2.5)
            eta_tgt, z_d = self._force_to_throttle(f_cmd, active, p_amb_pa, m_prop, tilt_max)

            if phase == "LANDING_5":
                c3 = resolve_symmetric_cluster(v.cluster_3, self.healthy, v)
                _, f_3_max, _ = self._thrust_bounds_amb(c3, p_amb_pa)
                a_net_3 = max(0.85 * (f_3_max / max(m_tot, 1.0)) - g_loc, 1.5)
                s_stop_3 = (v_down * v_down) / (2.0 * a_net_3)
                if (v_down <= 28.0 and z_rem <= max(2.2 * s_stop_3, 55.0) and z_rem <= 145.0 and d_xy <= 25.0) or (
                    z_rem <= 48.0 and v_down <= 40.0
                ):
                    new_phase = "LANDING_3"
            else:
                in_corridor = abs(float(pin_w[0])) < 6.0 and abs(float(pin_w[1])) < 1.1
                if (l_hit and r_hit) or (in_corridor and z_rem <= 0.14 and v_down <= 5.0):
                    self.outcome = "CAUGHT" if (l_hit or r_hit or (abs(float(pin_w[1])) < 0.80 and v_down <= 4.0)) else "SOFT_MISS"
                    self._log_event(
                        "CAUGHT", t_mission, pin_w, vel_w, m_prop,
                        f"err={d_xy:.3f} m | pins={'L' if l_hit else '-'}{'+' if (l_hit and r_hit) else ''}{'R' if r_hit else '-'} | vz={vel_w[2]:+.2f}",
                    )
                    new_phase = "CAUGHT"
                    self.post_catch_t = 0.0
                elif float(pos_w[2]) < 5.0 or (z_rem < -25.0 and d_xy > 8.0) or m_prop <= 5.0:
                    self.outcome = "MISS"
                    self._log_event("MISS", t_mission, pin_w, vel_w, m_prop, f"err={d_xy:.2f} m")
                    new_phase = "MISS"
                    self.done = True

        elif phase == "CAUGHT":
            self.post_catch_t += dt
            z_d = z_b_w.copy()
            if self.post_catch_t >= self.catch_hold_s:
                self.done = True

        elif phase == "MISS":
            self.done = True

        return RTLSCommand(
            phase=new_phase,
            eta_tgt=eta_tgt,
            z_d=z_d,
            tau_rcs_w=tau_rcs_w,
            wn_att=wn_att,
            zeta_att=zeta_att,
            active_cluster=active,
            done=self.done,
            outcome=self.outcome,
        )


if __name__ == "__main__":
    from configs.vehicle_v3_booster import VehicleV3Booster

    v_cfg = VehicleV3Booster()
    print(f"cluster_15 tilt limit: {math.degrees(compute_cluster_tilt_limit_rad(v_cfg, v_cfg.cluster_15)):.2f} deg")
    print(f"cluster_14_eo tilt limit: {math.degrees(compute_cluster_tilt_limit_rad(v_cfg, v_cfg.cluster_14_eo)):.2f} deg")
    print(f"cluster_5 tilt limit: {math.degrees(compute_cluster_tilt_limit_rad(v_cfg, v_cfg.cluster_5)):.2f} deg")
    print(f"cluster_3 tilt limit: {math.degrees(compute_cluster_tilt_limit_rad(v_cfg, v_cfg.cluster_3)):.2f} deg")

    sol = LCVxBoosterSolver(use_cvxpy=True, horizon_n=14)
    p0 = np.array([12.0, 2.5, 420.0])
    v0 = np.array([-4.0, -0.5, -55.0])
    p_tgt = np.array([0.0, 0.0, v_cfg.hover_catch_target_z_m])
    v_tgt = np.array([0.0, 0.0, -1.6])
    f_min, f_max = v_cfg.cluster_thrust_bounds_sl_n(5)
    f_cmd, tg, ok = sol.solve(
        p0, v0, p_tgt, v_tgt, m0=310_000.0, m_prop=60_000.0,
        f_min=f_min, f_max=f_max, mdot_max=5 * v_cfg.mdot_per_eng_max_kg_s,
        isp_eff=v_cfg.isp_sl_s, g_loc=G0, tilt_max_rad=math.radians(14.0), x_floor=-3.8,
    )
    print(f"LCVx self-test: ok={ok} t_go={tg:.2f} s f_cmd={f_cmd/1e6} MN stats={sol.stats.summary()}")
