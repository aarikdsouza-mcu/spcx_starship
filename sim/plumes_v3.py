"""1:1 SI volumetric Raptor 3 plume & Pad 2 linear N-S trench FX for MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional, Sequence

import mujoco
import numpy as np


P0_PA = 101_325.0


@dataclass
class PlumeConfig:
    hull_radius_m: float = 4.5
    booster_height_m: float = 72.3
    diverter_z_m: float = 8.4
    mount_aperture_r_m: float = 16.0
    trench_exit_y_m: float = 29.0
    trench_exit_pitch_deg: float = 9.0
    max_particles: int = 135
    outer_exit_dz_m: float = 0.35
    hot_stage_vent_dz_m: float = -2.0


def _mix(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
    u = float(np.clip(t, 0.0, 1.0))
    return (
        a[0] + (b[0] - a[0]) * u,
        a[1] + (b[1] - a[1]) * u,
        a[2] + (b[2] - a[2]) * u,
    )


def _basis_from_z(z_dir: np.ndarray) -> np.ndarray:
    z = np.asarray(z_dir, dtype=np.float64)
    n = float(np.linalg.norm(z))
    if n < 1e-8:
        z = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        z = z / n
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(z[0]) < 0.85 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(ref, z)
    x /= max(float(np.linalg.norm(x)), 1e-8)
    y = np.cross(z, x)
    return np.column_stack((x, y, z))


def _add_geom(
    scn: mujoco.MjvScene,
    idx: int,
    gtype: int,
    size: tuple[float, float, float],
    pos: np.ndarray,
    mat: np.ndarray,
    rgba: tuple[float, float, float, float],
    emission: float = 0.0,
) -> int:
    if idx >= scn.maxgeom or rgba[3] <= 0.008:
        return idx
    g = scn.geoms[idx]
    sz = np.array([max(1e-3, float(s)) for s in size], dtype=np.float64)
    ps = np.asarray(pos, dtype=np.float64).reshape(3)
    mt = np.asarray(mat, dtype=np.float64).reshape(9)
    cl = np.clip(np.asarray(rgba, dtype=np.float64).reshape(4), 0.0, 1.0)
    mujoco.mjv_initGeom(g, gtype, sz, ps, mt, cl)
    g.emission = float(emission)
    g.specular = 0.0
    g.shininess = 0.0
    return idx + 1


class BoosterV3PlumeFX:
    """Physics-state-driven plumes: per-engine cones, Mach diamonds, trench wash, vapor cone."""

    def __init__(
        self,
        engine_xy_m: Sequence[tuple[float, float]],
        engine_exit_z_local: Sequence[float],
        tvc_mask: Sequence[bool],
        pressure_fn: Callable[[float], float],
        cfg: Optional[PlumeConfig] = None,
        seed: int = 7,
    ) -> None:
        self.engine_xy = np.asarray(engine_xy_m, dtype=np.float64)
        self.engine_exit_z = np.asarray(engine_exit_z_local, dtype=np.float64)
        self.tvc_mask = np.asarray(tvc_mask, dtype=bool)
        self.pressure_fn = pressure_fn
        self.cfg = cfg or PlumeConfig()
        self._rng = np.random.default_rng(seed)
        self._particles: list[dict] = []
        self._spawn_acc = 0.0
        self._steam_acc = 0.0
        self._hs_acc = 0.0
        self._state: dict = {
            "t": 0.0,
            "pos": np.zeros(3),
            "R": np.eye(3),
            "vel": np.zeros(3),
            "wind": np.zeros(3),
            "eta": np.zeros(len(self.engine_xy)),
            "t_hat_b": np.tile([0.0, 0.0, 1.0], (len(self.engine_xy), 1)),
            "phase": "IGNITION",
            "mach": 0.0,
            "alt_m": 0.0,
            "hs_alpha": 0.0,
            "z_exit_local": 0.0,
        }

    def update(
        self,
        dt: float,
        t: float,
        pos_w: np.ndarray,
        R_w: np.ndarray,
        vel_w: np.ndarray,
        wind_w: np.ndarray,
        eta: np.ndarray,
        t_hat_b: np.ndarray,
        phase: str,
        mach: float,
        alt_m: float,
        z_exit_local: float,
        hs_alpha: float = 0.0,
    ) -> None:
        dt_c = float(np.clip(dt, 0.0, 0.05))
        pos_w = np.asarray(pos_w, dtype=np.float64).reshape(3)
        R_w = np.asarray(R_w, dtype=np.float64).reshape(3, 3)
        vel_w = np.asarray(vel_w, dtype=np.float64).reshape(3)
        wind_w = np.asarray(wind_w, dtype=np.float64).reshape(3)
        eta = np.asarray(eta, dtype=np.float64)
        t_hat_b = np.asarray(t_hat_b, dtype=np.float64)

        self._state = {
            "t": float(t),
            "pos": pos_w.copy(),
            "R": R_w.copy(),
            "vel": vel_w.copy(),
            "wind": wind_w.copy(),
            "eta": eta.copy(),
            "t_hat_b": t_hat_b.copy(),
            "phase": phase,
            "mach": float(mach),
            "alt_m": float(max(0.0, alt_m)),
            "hs_alpha": float(np.clip(hs_alpha, 0.0, 1.0)),
            "z_exit_local": float(z_exit_local),
        }

        # Advance existing smoke / steam / contrail puffs.
        alive: list[dict] = []
        for p in self._particles:
            p["age"] += dt_c
            if p["age"] >= p["life"]:
                continue
            p["vel"] *= math.exp(-p["drag"] * dt_c)
            p["vel"][2] += p["buoy"] * dt_c
            p["pos"] += (p["vel"] + wind_w * 0.55) * dt_c
            alive.append(p)
        self._particles = alive

        mean_eta = float(np.sum(eta)) / max(1, len(eta))
        p_amb = max(float(self.pressure_fn(alt_m)), 0.05)
        nozzle_w = pos_w + R_w @ np.array([0.0, 0.0, z_exit_local], dtype=np.float64)
        d_axis_w = R_w @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        # 1) Pad 2 linear N-S (+/-Y) deluge steam billowing out both trench ends.
        if mean_eta > 0.04 and nozzle_w[2] < 185.0:
            prox = float(np.clip(1.0 - (nozzle_w[2] - 12.0) / 173.0, 0.0, 1.0))
            rate = (22.0 + 36.0 * mean_eta) * (0.25 + 0.75 * prox)
            self._steam_acc += rate * dt_c
            while self._steam_acc >= 1.0:
                self._steam_acc -= 1.0
                side = 1.0 if self._rng.random() < 0.5 else -1.0
                if nozzle_w[2] < 85.0:
                    y_sp = side * self._rng.uniform(22.0, 36.0)
                    x_sp = self._rng.normal(0.0, 4.8)
                    z_sp = self._rng.uniform(1.8, 6.2)
                    spd = self._rng.uniform(42.0, 88.0) * (0.55 + 0.55 * mean_eta)
                    vel_p = np.array([
                        self._rng.normal(0.0, 14.0),
                        side * spd,
                        self._rng.uniform(8.0, 26.0),
                    ])
                    warm = self._rng.uniform(0.0, 0.45) if nozzle_w[2] < 48.0 else 0.0
                else:
                    ang = self._rng.uniform(0.0, 2.0 * math.pi)
                    rad = self._rng.uniform(2.0, 16.0)
                    x_sp, y_sp, z_sp = rad * math.cos(ang), rad * math.sin(ang), self._rng.uniform(1.5, 5.0)
                    spd = self._rng.uniform(25.0, 62.0) * mean_eta
                    vel_p = np.array([math.cos(ang) * spd, math.sin(ang) * spd, self._rng.uniform(4.0, 14.0)])
                    warm = 0.0
                rgb = _mix((0.92, 0.94, 0.96), (1.00, 0.74, 0.42), warm)
                self._spawn({
                    "pos": np.array([x_sp, y_sp, z_sp], dtype=np.float64),
                    "vel": vel_p,
                    "age": 0.0,
                    "life": float(self._rng.uniform(2.6, 5.2)),
                    "r0": float(self._rng.uniform(3.2, 6.4)),
                    "r_grow": float(self._rng.uniform(12.0, 26.0)),
                    "alpha0": float(0.28 + 0.14 * prox),
                    "rgb": rgb,
                    "emission": float(0.32 * warm),
                    "drag": 0.55,
                    "buoy": float(self._rng.uniform(3.0, 7.0)),
                })

        # 2) Tropospheric exhaust condensation trail (fades cleanly into stratosphere).
        if mean_eta > 0.06 and alt_m < 28_000.0 and nozzle_w[2] >= 65.0:
            atm_k = float(np.clip(p_amb / P0_PA, 0.0, 1.0)) ** 0.42
            rate = (16.0 + 18.0 * mean_eta) * (0.28 + 0.72 * atm_k)
            self._spawn_acc += rate * dt_c
            while self._spawn_acc >= 1.0:
                self._spawn_acc -= 1.0
                trail_off = d_axis_w * self._rng.uniform(22.0, 48.0)
                jit = self._rng.normal(0.0, 2.2, size=3)
                is_lower = alt_m < 11_000.0
                base_rgb = (0.94, 0.93, 0.91) if is_lower else (0.86, 0.88, 0.95)
                warm = float(self._rng.uniform(0.05, 0.25)) if is_lower else 0.0
                self._spawn({
                    "pos": nozzle_w + trail_off + jit,
                    "vel": d_axis_w * self._rng.uniform(18.0, 45.0) + self._rng.normal(0.0, 5.0, size=3),
                    "age": 0.0,
                    "life": float(self._rng.uniform(1.8, 3.8)),
                    "r0": float(self._rng.uniform(3.8, 6.2) * (1.0 + 0.65 * (1.0 - atm_k))),
                    "r_grow": float(self._rng.uniform(10.0, 20.0) * (1.0 + 0.5 * (1.0 - atm_k))),
                    "alpha0": float((0.20 + 0.14 * mean_eta) * (0.35 + 0.65 * atm_k)),
                    "rgb": _mix(base_rgb, (1.00, 0.78, 0.50), warm),
                    "emission": float(0.18 * warm),
                    "drag": 0.42,
                    "buoy": 1.2 if is_lower else 0.0,
                })

        # 3) Hot-stage radial vent puffs.
        if hs_alpha > 0.05:
            self._hs_acc += 36.0 * hs_alpha * dt_c
            ring_local = np.array([0.0, 0.0, z_exit_local + self.cfg.booster_height_m + self.cfg.hot_stage_vent_dz_m])
            ring_w = pos_w + R_w @ ring_local
            while self._hs_acc >= 1.0:
                self._hs_acc -= 1.0
                ang = float(self._rng.uniform(0.0, 2.0 * math.pi))
                rad_dir_w = R_w @ np.array([math.cos(ang), math.sin(ang), -0.18], dtype=np.float64)
                rad_dir_w /= max(float(np.linalg.norm(rad_dir_w)), 1e-8)
                self._spawn({
                    "pos": ring_w + rad_dir_w * self.cfg.hull_radius_m,
                    "vel": vel_w + rad_dir_w * float(self._rng.uniform(38.0, 74.0)),
                    "age": 0.0,
                    "life": float(self._rng.uniform(0.75, 1.35)),
                    "r0": 1.8,
                    "r_grow": 7.8,
                    "alpha0": 0.34 * hs_alpha,
                    "rgb": _mix((1.00, 0.68, 0.28), (0.85, 0.87, 0.90), 0.35),
                    "emission": 0.65 * hs_alpha,
                    "drag": 0.9,
                    "buoy": 0.0,
                })

    def _spawn(self, p: dict) -> None:
        if len(self._particles) >= self.cfg.max_particles:
            self._particles.pop(0)
        self._particles.append(p)

    def render(self, viewer) -> None:
        if viewer is None:
            return
        scn = getattr(viewer, "user_scn", None)
        if scn is None:
            inner = getattr(viewer, "_v", None)
            scn = getattr(inner, "user_scn", None) if inner is not None else None
        if scn is None:
            return

        scn.ngeom = 0
        idx = 0
        st = self._state
        t = st["t"]
        pos_w = st["pos"]
        R_w = st["R"]
        eta = st["eta"]
        t_hat_b = st["t_hat_b"]
        alt_m = st["alt_m"]
        mach = st["mach"]
        hs_alpha = st["hs_alpha"]
        z_exit_local = st["z_exit_local"]

        # Volumetric smoke / steam / contrail puffs first (softest layers).
        for p in self._particles:
            u = p["age"] / max(p["life"], 1e-6)
            if u >= 1.0:
                continue
            r = p["r0"] + p["r_grow"] * (u ** 0.72)
            a = p["alpha0"] * ((1.0 - u) ** 1.55) * min(1.0, u / 0.12 + 0.32)
            rgb = _mix(p["rgb"], (0.84, 0.87, 0.92), min(1.0, u * 1.1))
            idx = _add_geom(
                scn, idx, mujoco.mjtGeom.mjGEOM_SPHERE, (r, r, r),
                p["pos"], np.eye(3), (rgb[0], rgb[1], rgb[2], a),
                emission=p["emission"] * (1.0 - u),
            )

        # Hot-stage interstage radial vent jets (2 s cue post-MECO).
        if hs_alpha > 0.04:
            ring_w = pos_w + R_w @ np.array([0.0, 0.0, z_exit_local + self.cfg.booster_height_m + self.cfg.hot_stage_vent_dz_m])
            flick_h = 0.92 + 0.08 * math.sin(97.0 * t)
            for k in range(12):
                ang = (2.0 * math.pi * k) / 12.0
                dir_w = R_w @ np.array([math.cos(ang), math.sin(ang), -0.22], dtype=np.float64)
                dir_w /= max(float(np.linalg.norm(dir_w)), 1e-8)
                jlen = 12.0 * hs_alpha * flick_h
                jp = ring_w + dir_w * (self.cfg.hull_radius_m + 0.48 * jlen)
                idx = _add_geom(
                    scn, idx, mujoco.mjtGeom.mjGEOM_ELLIPSOID, (1.45, 1.45, 0.55 * jlen),
                    jp, _basis_from_z(dir_w), (1.00, 0.66, 0.24, 0.44 * hs_alpha),
                    emission=0.95,
                )
            idx = _add_geom(
                scn, idx, mujoco.mjtGeom.mjGEOM_ELLIPSOID, (4.8, 4.8, 1.9),
                ring_w, _basis_from_z(R_w @ np.array([0.0, 0.0, 1.0])),
                (1.00, 0.84, 0.50, 0.55 * hs_alpha * flick_h), emission=1.0,
            )

        # Transonic Prandtl-Glauert vapor collar (Mach 0.90 - 1.14 below 17 km).
        mean_eta = float(np.sum(eta)) / max(1, len(eta))
        if 0.90 <= mach <= 1.14 and alt_m < 17_000.0 and mean_eta > 0.05:
            mk = math.exp(-((mach - 1.01) / 0.065) ** 2) * float(np.clip(1.0 - alt_m / 17_000.0, 0.15, 1.0))
            b_up = R_w @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            m_up = _basis_from_z(b_up)
            for frac, rad_m, h_m, alp in ((0.76, 9.8, 2.2, 0.24), (0.98, 12.2, 3.0, 0.20)):
                cw = pos_w + R_w @ np.array([0.0, 0.0, z_exit_local + frac * self.cfg.booster_height_m])
                idx = _add_geom(
                    scn, idx, mujoco.mjtGeom.mjGEOM_ELLIPSOID, (rad_m, rad_m, h_m),
                    cw, m_up, (0.94, 0.96, 1.00, alp * mk), emission=0.22,
                )

        n_active = int(np.sum(eta > 0.02))
        if n_active == 0:
            scn.ngeom = idx
            return

        # Underexpansion ratio from real ISA 1976 ambient pressure.
        p_amb = max(float(self.pressure_fn(alt_m)), 0.05)
        log_pr = math.log10(max(P0_PA / p_amb, 1.0))
        alt_exp = 1.0 + 0.52 * (log_pr ** 1.45)
        high_u = float(np.clip(log_pr / 3.8, 0.0, 1.0))

        flick = (
            1.0
            + 0.045 * math.sin(67.0 * t)
            + 0.028 * math.sin(113.0 * t + 1.3)
            + 0.016 * math.sin(179.0 * t + 0.4)
        )
        rad_flick = 1.0 + 0.025 * math.sin(83.0 * t + 0.7)

        # Effective collective exhaust direction in world frame.
        w_sum = np.sum(t_hat_b * eta[:, None], axis=0)
        wn = float(np.linalg.norm(w_sum))
        t_eff_b = w_sum / wn if wn > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        d_w = R_w @ (-t_eff_b)
        d_w /= max(float(np.linalg.norm(d_w)), 1e-8)
        m_plume = _basis_from_z(d_w)

        p_ctr_exit = pos_w + R_w @ np.array([0.0, 0.0, z_exit_local], dtype=np.float64)

        # 1) Individual nozzle root flames (33 distinct lips, 13 inner TVC tilt live!).
        root_col_in = _mix((0.68, 0.88, 1.00), (0.76, 0.68, 1.00), high_u * 0.65)
        for i in range(len(self.engine_xy)):
            ei = float(eta[i])
            if ei <= 0.02:
                continue
            r_nozz_b = np.array([self.engine_xy[i, 0], self.engine_xy[i, 1], z_exit_local + self.engine_exit_z[i]])
            p_nozz_w = pos_w + R_w @ r_nozz_b
            d_i_w = R_w @ (-t_hat_b[i])
            d_i_w /= max(float(np.linalg.norm(d_i_w)), 1e-8)
            r_len = (3.4 + 4.4 * ei) * (0.94 + 0.08 * math.sin(91.0 * t + i * 1.7))
            r_rad = 0.56 + 0.16 * ei
            idx = _add_geom(
                scn, idx, mujoco.mjtGeom.mjGEOM_ELLIPSOID, (r_rad, r_rad, 0.55 * r_len),
                p_nozz_w + d_i_w * (0.48 * r_len), _basis_from_z(d_i_w),
                (root_col_in[0], root_col_in[1], root_col_in[2], 0.48 * min(1.0, 0.4 + 0.6 * ei)),
                emission=0.98,
            )

        # Merged full-cluster plume sizing & spectral shift.
        area_scale = math.sqrt(max(n_active, 1) / 33.0)
        full_len = (34.0 + 46.0 * mean_eta) * (0.45 + 0.55 * area_scale) * (0.96 + 0.55 * high_u) * flick
        r_start = (4.15 * area_scale + 0.55) * rad_flick
        r_grow = (3.6 + 2.8 * mean_eta) * alt_exp * rad_flick

        c_outer = _mix((1.00, 0.64, 0.24), (0.82, 0.52, 1.00), high_u * 0.85)
        c_inner = _mix((0.64, 0.86, 1.00), (0.72, 0.68, 1.00), high_u * 0.70)
        env_alpha = (0.20 + 0.14 * mean_eta) * (1.0 - 0.35 * high_u)

        # Ray-intersect Pad 2 diverter / ground plane.
        hit_mode = "NONE"
        eff_len = full_len
        hit_pos = p_ctr_exit
        if d_w[2] < -1e-3 and p_ctr_exit[2] > 0.2:
            t_div = (self.cfg.diverter_z_m - p_ctr_exit[2]) / d_w[2]
            t_gnd = (0.35 - p_ctr_exit[2]) / d_w[2]
            if 0.0 < t_div < full_len:
                p_div = p_ctr_exit + d_w * t_div
                if math.hypot(p_div[0], p_div[1]) < self.cfg.mount_aperture_r_m:
                    hit_mode = "TRENCH"
                    eff_len = max(2.2, t_div)
                    hit_pos = p_div
            if hit_mode == "NONE" and 0.0 < t_gnd < full_len:
                hit_mode = "GROUND"
                eff_len = max(2.2, t_gnd)
                hit_pos = p_ctr_exit + d_w * t_gnd
                hit_pos[2] = 0.45

        # 2) Outer luminous plume sheath (11 overlapping soft ellipsoids).
        n_outer = 11
        n_waves = 4.6
        for i in range(n_outer):
            u = (i + 0.5) / n_outer
            rz = max(1.2, 0.76 * (eff_len / n_outer))
            s_c = max(rz * 0.85, u * eff_len)
            if s_c > eff_len:
                break
            mach_w = 1.0 + (0.095 if high_u < 0.55 else 0.03) * math.cos(2.0 * math.pi * n_waves * u)
            taper = max(0.24, 1.0 - 0.58 * (u ** 2.15)) if high_u < 0.55 else (1.0 - 0.25 * (u ** 2.2))
            r_xy = (r_start + r_grow * (u ** 0.60)) * mach_w * taper
            col_l = _mix(c_outer, (1.00, 0.42, 0.14), u * 0.52 * (1.0 - 0.75 * high_u))
            a_l = env_alpha * ((1.0 - u) ** 0.85) * (0.85 + 0.15 * min(1.0, u / 0.15))
            idx = _add_geom(
                scn, idx, mujoco.mjtGeom.mjGEOM_ELLIPSOID, (r_xy, r_xy, rz),
                p_ctr_exit + d_w * s_c, m_plume, (col_l[0], col_l[1], col_l[2], a_l),
                emission=0.88 - 0.25 * u,
            )

        # 3) Bright methalox inner core column.
        core_len = eff_len * (0.76 if high_u < 0.6 else 0.58)
        n_core = 6
        for i in range(n_core):
            u = (i + 0.5) / n_core
            rz = max(1.0, 0.74 * (core_len / n_core))
            s_c = max(rz * 0.82, u * core_len)
            r_c = r_start * (0.68 + 0.18 * alt_exp * u) * max(0.26, 1.0 - 0.55 * (u ** 1.8))
            col_c = _mix((0.92, 0.97, 1.00), c_inner, min(1.0, u * 1.15))
            idx = _add_geom(
                scn, idx, mujoco.mjtGeom.mjGEOM_ELLIPSOID, (r_c, r_c, rz),
                p_ctr_exit + d_w * s_c, m_plume,
                (col_c[0], col_c[1], col_c[2], (0.36 + 0.16 * mean_eta) * ((1.0 - u) ** 0.9)),
                emission=1.0,
            )

        # 4) Sharp Mach shock diamonds (visible at low/mid altitude, vanish in near-vacuum).
        diam_vis = float(np.clip(1.0 - high_u / 0.68, 0.0, 1.0))
        if diam_vis > 0.05 and eff_len > 14.0:
            n_diam = 5
            for k in range(n_diam):
                u = (k + 0.72) / (n_diam + 0.6)
                s_d = u * eff_len * 0.88
                if s_d >= eff_len * 0.92:
                    break
                r_d = r_start * (0.34 - 0.14 * u) * (1.0 + 0.14 * alt_exp * u)
                l_d = max(1.4, (eff_len / (n_diam + 1.5)) * 0.34)
                col_d = _mix((1.00, 0.98, 0.92), (0.86, 0.92, 1.00), u * 0.65)
                idx = _add_geom(
                    scn, idx, mujoco.mjtGeom.mjGEOM_ELLIPSOID, (r_d, r_d, l_d),
                    p_ctr_exit + d_w * s_d, m_plume,
                    (col_d[0], col_d[1], col_d[2], 0.56 * diam_vis * ((1.0 - 0.55 * u))),
                    emission=1.0,
                )

        # 5) Pad 2 linear N-S (+/-Y) trench split jets & diverter splash glow.
        if hit_mode == "TRENCH":
            imp_w = np.array([hit_pos[0], hit_pos[1], self.cfg.diverter_z_m + 0.8], dtype=np.float64)
            idx = _add_geom(
                scn, idx, mujoco.mjtGeom.mjGEOM_ELLIPSOID, (7.6, 8.8, 3.2),
                imp_w, np.eye(3), (1.00, 0.82, 0.44, 0.55 * min(1.0, mean_eta * 1.2)),
                emission=1.0,
            )
            pitch_rad = math.radians(self.cfg.trench_exit_pitch_deg)
            for side in (-1.0, 1.0):
                j_dir = np.array([0.0, side * math.cos(pitch_rad), math.sin(pitch_rad)], dtype=np.float64)
                j_mat = _basis_from_z(j_dir)
                jet_len = (24.0 + 36.0 * mean_eta) * flick
                for j in range(5):
                    u = (j + 0.5) / 5.0
                    s_j = 10.0 + u * jet_len
                    pj = np.array([hit_pos[0], side * s_j, 3.8 + u * 6.5], dtype=np.float64)
                    rj = 4.2 + 5.8 * (u ** 0.72)
                    lz = max(3.0, 0.65 * (jet_len / 5.0))
                    c_j = _mix((1.00, 0.84, 0.46), (1.00, 0.48, 0.16), u * 0.85)
                    idx = _add_geom(
                        scn, idx, mujoco.mjtGeom.mjGEOM_ELLIPSOID, (rj, rj * 0.72, lz),
                        pj, j_mat, (c_j[0], c_j[1], c_j[2], (0.38 + 0.16 * mean_eta) * (1.0 - 0.72 * u)),
                        emission=0.92 - 0.25 * u,
                    )
        elif hit_mode == "GROUND":
            g_prox = float(np.clip(1.0 - (eff_len / full_len), 0.0, 1.0))
            r_w = 10.0 + 26.0 * g_prox * mean_eta
            idx = _add_geom(
                scn, idx, mujoco.mjtGeom.mjGEOM_ELLIPSOID, (r_w, r_w, 3.5 + 4.5 * g_prox),
                hit_pos, np.eye(3), (1.00, 0.72, 0.34, 0.36 * g_prox * mean_eta),
                emission=0.92,
            )

        scn.ngeom = idx
