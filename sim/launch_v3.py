"""Physics-driven 1:1 SI Super Heavy V3 Pad 2 launch simulation (no hardcoded curve).

Runs 6-DOF MuJoCo dynamics on sim/models/world_v3.xml using:
  - configs/vehicle_v3_booster.py (introspected dynamically)
  - physics/atmosphere.py (ISA 1976 + inverse-square gravity)
  - sim/plumes_v3.py (Raptor 3 root cones, Mach diamonds, Pad 2 trench split, vapor cone)

Flight 16 (Booster 23) milestones appear ONLY in the read-only end-of-run scorecard.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import importlib
import math
from pathlib import Path
import time
from typing import Any, Optional

import mujoco
import mujoco.viewer
import numpy as np

from physics.atmosphere import G0, P0_PA, R_EARTH_GRAV_M, gravity, isa_1976
from sim.plumes_v3 import BoosterV3PlumeFX, PlumeConfig
from sim.camera_director import CAM_MODES, CameraDirector
from sim.ship_stage import ShipStageController


# Read-only reference from Starship Flight 16 (B23, Dec 21-22 2026) — scoring ONLY.
FLIGHT_16_REF = {
    "max_q_t_pub_s": 58.0,
    "max_q_t_der_s": 67.0,
    "max_q_kpa_der": 40.0,
    "meco_t_s": 138.0,
    "sep_speed_min_m_s": 1601.1,  # 5,764 km/h
}


@dataclass(frozen=True)
class ResolvedVehicle:
    diameter_m: float
    radius_m: float
    height_m: float
    z_gimbal_m: float
    dry_mass_kg: float
    dry_com_z_m: float
    full_prop_mass_kg: float
    upper_stage_stack_mass_kg: float
    of_mass_ratio: float
    lox_density_kg_m3: float
    ch4_density_kg_m3: float
    z_lox_bot_m: float
    z_lox_top_m: float
    z_ch4_bot_m: float
    z_ch4_top_m: float
    thrust_per_eng_sl_n: float
    isp_sl_s: float
    nozzle_exit_diam_m: float
    min_throttle: float
    chamber_lag_s: float
    tvc_max_rad: float
    tvc_slew_rad_s: float
    max_ascent_g: float
    max_q_pa: float
    tower_rail_top_z_m: float
    engine_xy_m: tuple[tuple[float, float], ...]
    engine_exit_z_m: tuple[float, ...]
    tvc_indices: tuple[int, ...]
    source_name: str

    @property
    def ref_area_m2(self) -> float:
        return math.pi * self.radius_m * self.radius_m

    @property
    def nozzle_exit_area_m2(self) -> float:
        r = 0.5 * self.nozzle_exit_diam_m
        return math.pi * r * r

    @property
    def mdot_per_eng_max_kg_s(self) -> float:
        return self.thrust_per_eng_sl_n / (self.isp_sl_s * G0)

    @property
    def thrust_per_eng_vac_n(self) -> float:
        return self.thrust_per_eng_sl_n + self.nozzle_exit_area_m2 * P0_PA


def _default_engine_layout() -> tuple[tuple[float, float], ...]:
    coords: list[tuple[float, float]] = []
    for k in range(3):
        a = math.radians(120.0 * k)
        coords.append((0.72 * math.cos(a), 0.72 * math.sin(a)))
    for k in range(10):
        a = math.radians(36.0 * k)
        coords.append((2.20 * math.cos(a), 2.20 * math.sin(a)))
    for k in range(20):
        a = math.radians(18.0 * k)
        coords.append((3.82 * math.cos(a), 3.82 * math.sin(a)))
    return tuple(coords)


def load_vehicle_config() -> ResolvedVehicle:
    """Introspect configs.vehicle_v3_booster dynamically without assuming exact class/field names."""
    mod = importlib.import_module("configs.vehicle_v3_booster")
    src: Any = None
    src_name = "defaults"
    for cand in ("VEHICLE", "BOOSTER", "BOOSTER_V3", "VEHICLE_V3"):
        if hasattr(mod, cand):
            src = getattr(mod, cand)
            src_name = f"configs.vehicle_v3_booster.{cand}"
            break
    if src is None:
        for k, v in vars(mod).items():
            if hasattr(v, "engine_xy_m"):
                src = v
                src_name = f"configs.vehicle_v3_booster.{k}"
                break

    def get(name: str, default: Any) -> Any:
        return getattr(src, name, default) if src is not None else default

    eng_xy = tuple((float(x), float(y)) for x, y in get("engine_xy_m", _default_engine_layout()))
    n_eng = len(eng_xy)
    tvc_raw = get("tvc_indices", get("gimbal_indices", tuple(range(min(13, n_eng)))))
    tvc_idx = tuple(int(i) for i in tvc_raw if 0 <= int(i) < n_eng)

    # Staggered outer ring bells (0.35 m higher than 13 inner bells on V3 Raptor 3).
    outer_dz = float(get("outer_nozzle_exit_z_m", get("outer_bell_z_offset_m", 0.35)))
    exit_z = tuple(0.0 if i < 13 else outer_dz for i in range(n_eng))

    diam = float(get("diameter_m", 9.0))
    rad = float(get("radius_m", 0.5 * diam))
    height = float(get("height_m", 72.3))

    return ResolvedVehicle(
        diameter_m=diam,
        radius_m=rad,
        height_m=height,
        z_gimbal_m=float(get("z_gimbal_m", 2.0)),
        dry_mass_kg=float(get("dry_mass_kg", 265_000.0)),
        dry_com_z_m=float(get("dry_com_z_m", 27.0)),
        full_prop_mass_kg=float(get("full_prop_mass_kg", 3_650_000.0)),
        upper_stage_stack_mass_kg=float(get("upper_stage_stack_mass_kg", 1_300_000.0)),
        of_mass_ratio=float(get("of_mass_ratio", 3.6)),
        lox_density_kg_m3=float(get("lox_density_kg_m3", 1_141.0)),
        ch4_density_kg_m3=float(get("ch4_density_kg_m3", 422.6)),
        z_lox_bot_m=float(get("z_lox_bot_m", 4.5)),
        z_lox_top_m=float(get("z_lox_top_m", 42.5)),
        z_ch4_bot_m=float(get("z_ch4_bot_m", 43.5)),
        z_ch4_top_m=float(get("z_ch4_top_m", 71.0)),
        thrust_per_eng_sl_n=float(get("thrust_per_eng_sl_n", 2_452_000.0)),
        isp_sl_s=float(get("isp_sl_s", 350.0)),
        nozzle_exit_diam_m=float(get("nozzle_exit_diam_m", 1.15)),
        min_throttle=float(get("min_throttle", 0.30)),
        chamber_lag_s=float(get("chamber_lag_s", 0.08)),
        tvc_max_rad=float(get("tvc_max_rad", math.radians(15.0))),
        tvc_slew_rad_s=float(get("tvc_slew_rad_s", math.radians(30.0))),
        max_ascent_g=float(get("max_ascent_g", 3.5)),
        max_q_pa=float(get("max_q_pa", 40_000.0)),
        tower_rail_top_z_m=float(get("tower_rail_top_z_m", 110.0)),
        engine_xy_m=eng_xy,
        engine_exit_z_m=exit_z,
        tvc_indices=tvc_idx,
        source_name=src_name,
    )


def find_booster_body(model: mujoco.MjModel) -> tuple[int, int, int, int, str]:
    """Return (body_id, jnt_id, qpos_adr, dof_adr, body_name)."""
    for pref in ("booster_v3", "booster", "superheavy"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, pref)
        if bid >= 0:
            jnum = int(model.body_jntnum[bid])
            jadr = int(model.body_jntadr[bid])
            for k in range(jnum):
                jid = jadr + k
                if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                    return bid, jid, int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid]), pref
    for jid in range(model.njnt):
        if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
            bid = int(model.jnt_bodyid[jid])
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or f"body_{bid}"
            return bid, jid, int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid]), name
    raise RuntimeError("No freejoint booster body found in world_v3.xml")


def _geom_local_min_z(model: mujoco.MjModel, gid: int) -> float:
    mat9 = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat9, model.geom_quat[gid])
    R_g = mat9.reshape(3, 3)
    gt = int(model.geom_type[gid])
    sz = model.geom_size[gid]
    pz = float(model.geom_pos[gid, 2])
    if gt == mujoco.mjtGeom.mjGEOM_SPHERE:
        return pz - float(sz[0])
    if gt in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
        extra = float(sz[0]) if gt == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
        return pz - abs(float(R_g[2, 2])) * float(sz[1]) - extra - float(sz[0]) * math.sqrt(max(0.0, 1.0 - float(R_g[2, 2]) ** 2))
    if gt == mujoco.mjtGeom.mjGEOM_BOX:
        return pz - (abs(float(R_g[2, 0])) * float(sz[0]) + abs(float(R_g[2, 1])) * float(sz[1]) + abs(float(R_g[2, 2])) * float(sz[2]))
    return pz - float(np.max(sz))


def find_nozzle_exit_local_z(model: mujoco.MjModel, bid: int) -> float:
    nozz_z: list[float] = []
    all_z: list[float] = []
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) != bid:
            continue
        zmin = _geom_local_min_z(model, gid)
        all_z.append(zmin)
        name = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
        if any(tok in name for tok in ("raptor", "nozzle", "bell", "eng_")):
            nozz_z.append(zmin)
    if nozz_z:
        return min(nozz_z)
    if all_z:
        return min(all_z)
    return 0.0


def expand_scene_for_ascent(model: mujoco.MjModel) -> None:
    ext = max(float(model.stat.extent), 1.0)
    model.vis.map.znear = max(float(model.vis.map.znear), 0.25 / ext)
    model.vis.map.zfar = max(float(model.vis.map.zfar), 380_000.0 / ext)
    model.vis.map.fogstart = max(float(model.vis.map.fogstart), 140_000.0 / ext)
    model.vis.map.fogend = max(float(model.vis.map.fogend), 420_000.0 / ext)
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    if gid >= 0 and int(model.geom_type[gid]) == mujoco.mjtGeom.mjGEOM_PLANE:
        if model.geom_size[gid, 0] > 0.0:
            model.geom_size[gid, 0] = max(float(model.geom_size[gid, 0]), 260_000.0)
        if model.geom_size[gid, 1] > 0.0:
            model.geom_size[gid, 1] = max(float(model.geom_size[gid, 1]), 260_000.0)


def update_sky_haze(model: mujoco.MjModel, alt_m: float, base_fog: np.ndarray, base_haze: np.ndarray) -> None:
    u = float(np.clip((alt_m - 12_000.0) / 42_000.0, 0.0, 1.0))
    space = np.array([0.02, 0.03, 0.08, 1.0], dtype=np.float32)
    model.vis.rgba.fog[:] = (1.0 - u) * base_fog + u * space
    model.vis.rgba.haze[:] = (1.0 - u) * base_haze + u * space


def compute_mass_props(
    v: ResolvedVehicle,
    m_prop: float,
    upper_attached: bool,
) -> tuple[float, float, np.ndarray]:
    """Two-tank LOX/CH4 drain + optional upper-stage stack mass properties from nozzle exit."""
    f_lox = v.of_mass_ratio / (1.0 + v.of_mass_ratio)
    m_lox = max(0.0, m_prop * f_lox)
    m_ch4 = max(0.0, m_prop * (1.0 - f_lox))
    m_dry = v.dry_mass_kg
    m_up = v.upper_stage_stack_mass_kg if upper_attached else 0.0
    m_tot = max(m_dry, m_dry + m_lox + m_ch4 + m_up)

    h_lox = min(v.z_lox_top_m - v.z_lox_bot_m, max(0.2, m_lox / (v.lox_density_kg_m3 * v.ref_area_m2)))
    h_ch4 = min(v.z_ch4_top_m - v.z_ch4_bot_m, max(0.2, m_ch4 / (v.ch4_density_kg_m3 * v.ref_area_m2)))
    z_lox = v.z_lox_bot_m + 0.5 * h_lox
    z_ch4 = v.z_ch4_bot_m + 0.5 * h_ch4
    z_up = v.height_m + 20.0  # approx wet upper-stage CoM above interstage

    com_z = (m_dry * v.dry_com_z_m + m_lox * z_lox + m_ch4 * z_ch4 + m_up * z_up) / m_tot
    r2 = v.radius_m * v.radius_m

    # Dry hollow-cylinder baseline + parallel-axis propellant & upper stage terms.
    i_xy_dry = m_dry * (0.25 * r2 + (v.height_m ** 2) / 12.0)
    i_z_dry = 0.80 * m_dry * r2

    i_xy = i_xy_dry + m_dry * (v.dry_com_z_m - com_z) ** 2
    i_z = i_z_dry
    for mk, hk, zk in (
        (m_lox, h_lox, z_lox),
        (m_ch4, h_ch4, z_ch4),
        (m_up, 48.0, z_up),
    ):
        if mk <= 0.0:
            continue
        i_xy += mk * (0.25 * r2 + (hk * hk) / 12.0 + (zk - com_z) ** 2)
        i_z += 0.5 * mk * r2

    return m_tot, com_z, np.array([max(1e5, i_xy), max(1e5, i_xy), max(1e4, i_z)], dtype=np.float64)


def cd_axial_mach(mach: float) -> float:
    """Continuous transonic wave-drag model (subsonic ~0.38, peak ~0.92 near M=1.05)."""
    m = max(0.0, float(mach))
    if m < 0.78:
        return 0.38
    if m < 1.05:
        u = (m - 0.78) / 0.27
        return 0.38 + 0.54 * (3.0 * u * u - 2.0 * u * u * u)
    if m < 1.30:
        u = (m - 1.05) / 0.25
        return 0.92 - 0.26 * (3.0 * u * u - 2.0 * u * u * u)
    return max(0.42, 0.66 * (1.30 / m) ** 0.35)


def compute_aero(
    v: ResolvedVehicle,
    vel_w: np.ndarray,
    wind_w: np.ndarray,
    R_w: np.ndarray,
    rho: float,
    a_sound: float,
    com_z_from_exit: float,
    upper_attached: bool,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Return (force_w, torque_body_extra, q_pa, mach, alpha_rad, cp_z_from_exit)."""
    v_rel_w = vel_w - wind_w
    spd = float(np.linalg.norm(v_rel_w))
    if spd < 1e-3:
        return np.zeros(3), np.zeros(3), 0.0, 0.0, 0.0, com_z_from_exit

    q_pa = 0.5 * rho * spd * spd
    mach = spd / max(a_sound, 1.0)
    v_hat_w = v_rel_w / spd
    v_hat_b = R_w.T @ v_hat_w
    ca = float(np.clip(v_hat_b[2], -1.0, 1.0))
    alpha = math.acos(ca)

    cd_ax = cd_axial_mach(mach)
    # 3 fixed asymmetric T-layout grid fins add slight base drag & normal force asymmetry.
    cd_fin = 0.09 if mach < 1.0 else 0.14
    f_ax = -q_pa * v.ref_area_m2 * (cd_ax + cd_fin) * ca * abs(ca)

    # Crossflow normal force perpendicular to body Z (slightly stronger in Y from 2 catch fins).
    v_lat = np.array([v_hat_b[0], v_hat_b[1], 0.0], dtype=np.float64)
    vn = float(np.linalg.norm(v_lat))
    if vn > 1e-5:
        v_lat_hat = v_lat / vn
        cn_mag = (2.2 * abs(ca) * vn + 1.25 * vn * vn)
        fx_n = -q_pa * v.ref_area_m2 * cn_mag * v_lat_hat[0] * 1.00
        fy_n = -q_pa * v.ref_area_m2 * cn_mag * v_lat_hat[1] * 1.12
    else:
        fx_n, fy_n = 0.0, 0.0

    f_b = np.array([fx_n, fy_n, f_ax], dtype=np.float64)
    # Aerodynamic CoP sits slightly forward on full stack, shifting aft with 3 big fixed fins.
    cp_z = (0.72 * v.height_m) if upper_attached else (0.58 * v.height_m)
    tau_extra_b = np.zeros(3, dtype=np.float64)
    return R_w @ f_b, tau_extra_b, q_pa, mach, alpha, cp_z


def _fmt_time(sec: float) -> str:
    sign = "-" if sec < 0 else "+"
    s = abs(sec)
    m = int(s // 60)
    r = s - 60 * m
    return f"T{sign}{m:02d}:{r:04.1f}"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="1:1 SI Super Heavy V3 Pad 2 launch sim")
    ap.add_argument("--xml", default="sim/models/world_v3.xml", help="Path to MuJoCo world XML")
    ap.add_argument("--headless", action="store_true", help="Run without interactive viewer")
    ap.add_argument("--speed", type=float, default=1.0, help="Viewer wall-clock speed multiplier")
    ap.add_argument("--kick-deg", type=float, default=10.5, help="Initial gravity-turn pitchover kick (deg)")
    ap.add_argument("--azimuth-deg", type=float, default=0.0, help="Launch azimuth (+X = 0 deg)")
    ap.add_argument("--wind", type=str, default="4.0,-1.5", help="Surface wind vx,vy (m/s)")
    ap.add_argument("--engine-out", type=str, default="", help="Comma-separated failed engine indices (e.g. 13,20)")
    ap.add_argument("--coast-s", type=float, default=25.0, help="Seconds to coast after MECO hot-stage cue")
    ap.add_argument("--cam", choices=CAM_MODES, default="auto", help="Camera mode (6/7 cycle, 8=auto, 9=focus)")
    ap.add_argument("--reserve-mult", type=float, default=1.05, help="Multiplier on Tsiolkovsky RTLS prop reserve")
    ap.add_argument("--max-time", type=float, default=240.0, help="Hard simulation time cap (s)")
    ap.add_argument("--dt", type=float, default=0.005, help="Physics timestep (s)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    xml_path = Path(args.xml)
    if not xml_path.exists():
        raise SystemExit(f"[ERR] XML not found: {xml_path}. Run `python -m sim.build_models` first.")

    v = load_vehicle_config()
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    dt = float(min(args.dt, 0.01))
    model.opt.timestep = dt
    expand_scene_for_ascent(model)
    mujoco.mj_forward(model, data)

    bid, _, qadr, dadr, bname = find_booster_body(model)
    z_exit_local = find_nozzle_exit_local_z(model, bid)
    qpos_pad0 = data.qpos[qadr : qadr + 7].copy()
    z_pad0 = float(qpos_pad0[2])
    g0_mj = -float(model.opt.gravity[2]) if abs(model.opt.gravity[2]) > 1.0 else G0

    # Parse wind & engine-out flags.
    wx, wy = (float(s) for s in args.wind.split(","))
    wind_surf = np.array([wx, wy, 0.0], dtype=np.float64)
    n_eng = len(v.engine_xy_m)
    healthy = np.ones(n_eng, dtype=bool)
    if args.engine_out.strip():
        for tok in args.engine_out.split(","):
            tok = tok.strip()
            if tok:
                ei = int(tok)
                if 0 <= ei < n_eng:
                    healthy[ei] = False

    tvc_mask = np.zeros(n_eng, dtype=bool)
    for ti in v.tvc_indices:
        tvc_mask[ti] = True

    # Realistic wave ignition delays: outer 20 -> middle 10 -> inner 3.
    rng = np.random.default_rng(16)
    t_ign = np.zeros(n_eng, dtype=np.float64)
    for i in range(n_eng):
        if i >= 13:
            t_ign[i] = float(rng.uniform(0.00, 0.50))
        elif i >= 3:
            t_ign[i] = float(rng.uniform(0.32, 0.72))
        else:
            t_ign[i] = float(rng.uniform(0.54, 0.88))

    m_prop = v.full_prop_mass_kg
    upper_attached = True
    m_tot, com_z, inertia = compute_mass_props(v, m_prop, upper_attached)
    model.body_mass[bid] = m_tot
    model.body_ipos[bid] = np.array([0.0, 0.0, z_exit_local + com_z], dtype=np.float64)
    model.body_inertia[bid] = inertia
    mujoco.mj_forward(model, data)

    base_fog = model.vis.rgba.fog.copy()
    base_haze = model.vis.rgba.haze.copy()

    plumes = BoosterV3PlumeFX(
        engine_xy_m=v.engine_xy_m,
        engine_exit_z_local=v.engine_exit_z_m,
        tvc_mask=tvc_mask,
        pressure_fn=lambda alt: isa_1976(alt).pressure_pa,
        cfg=PlumeConfig(hull_radius_m=v.radius_m, booster_height_m=v.height_m),
    )

    az_rad = math.radians(args.azimuth_deg)
    az_hat = np.array([math.cos(az_rad), math.sin(az_rad), 0.0], dtype=np.float64)
    kick_rad = math.radians(args.kick_deg)
    tower_clear_m = max(145.0, v.tower_rail_top_z_m + 35.0)

    twr0 = (int(np.sum(healthy)) * v.thrust_per_eng_sl_n) / (m_tot * G0)
    print(f"[CFG]  {v.source_name} | {n_eng} eng ({int(np.sum(healthy))} healthy, {int(np.sum(tvc_mask))} inner TVC)")
    print(f"[PAD]  xml={xml_path} | body={bname} | qpos0_z={z_pad0:.2f} m | z_exit_local={z_exit_local:.2f} m")
    print(f"[MASS] dry={v.dry_mass_kg/1e3:.0f} t | prop={m_prop/1e3:.0f} t | stack={v.upper_stage_stack_mass_kg/1e3:.0f} t | m0={m_tot/1e3:.0f} t | TWR_SL={twr0:.2f}")
    print(f"[GNC]  kick={args.kick_deg:.1f} deg | az={args.azimuth_deg:.1f} deg | maxQ_bucket_ref={v.max_q_pa/1e3:.1f} kPa | max_g={v.max_ascent_g:.2f}")

    # Dynamic states.
    phase = "IGNITION"
    t_sim = 0.0
    t_mission = 0.0  # resets to 0.0 at hold-down release (liftoff!)
    t_phase = 0.0
    eta = np.zeros(n_eng, dtype=np.float64)
    dp, dy = 0.0, 0.0
    thr_cmd = 1.0
    q_prev = 0.0
    dq_filt = 0.0
    past_max_q = False

    # Telemetry peaks.
    max_q = 0.0
    t_max_q = 0.0
    z_max_q = 0.0
    v_max_q = 0.0
    m_max_q = 0.0
    max_g = 0.0
    meco_rec: Optional[dict] = None
    max_alt = 0.0
    next_log_t = 0.0
    mass_tick = 0
    sync_every = max(1, round(1.0 / (60.0 * dt)))

    ship_ctrl = ShipStageController(model, bid, qadr)
    cam_dir = CameraDirector(mode=args.cam, booster_h=v.height_m)
    viewer_ctx = None
    viewer_cm = None
    if not args.headless:
        viewer_cm = mujoco.viewer.launch_passive(model, data, key_callback=cam_dir.on_key)
        viewer_ctx = viewer_cm.__enter__()
        viewer_ctx.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        print("[CAM] Active mode:", args.cam, "| Keys: 6=next 7=prev 8=auto 9=focus | [ / ]=XML cams")

    prev_pos = data.qpos[qadr : qadr + 3].copy()
    t_wall0 = time.perf_counter()
    prev_cam_wall = t_wall0
    step = 0
    done = False

    try:
        while not done and t_sim < args.max_time:
            if viewer_ctx is not None and not viewer_ctx.is_running():
                break

            pos = data.qpos[qadr : qadr + 3].copy()
            quat = data.qpos[qadr + 3 : qadr + 7].copy()
            vel = data.qvel[dadr : dadr + 3].copy()
            omega_b = data.qvel[dadr + 3 : dadr + 6].copy()
            mat9 = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(mat9, quat)
            R_w = mat9.reshape(3, 3)

            z_agl = max(0.0, float(pos[2]) - z_pad0)
            alt_m = max(0.0, float(pos[2]))
            atm = isa_1976(alt_m)
            g_loc = gravity(alt_m)
            v_h = math.hypot(float(vel[0]), float(vel[1]))
            g_eff = max(0.0, g_loc - (v_h * v_h) / (R_EARTH_GRAV_M + alt_m))

            # Mild altitude wind shear (gentle jetstream peak around 11 km).
            shear = 1.0 + 1.8 * math.exp(-((alt_m - 11_000.0) / 4_500.0) ** 2)
            wind_w = wind_surf * shear

            f_aero_w, tau_aero_b, q_pa, mach, alpha_rad, cp_z = compute_aero(
                v, vel, wind_w, R_w, atm.density_kg_m3, atm.speed_of_sound_m_s, com_z, upper_attached
            )
            dq_inst = (q_pa - q_prev) / max(dt, 1e-5)
            dq_filt += (dq_inst - dq_filt) * min(1.0, dt / 0.6)
            q_prev = q_pa

            # Closed-loop guidance & throttle laws (NO hardcoded timestamps or curves!).
            v_rel_w = vel - wind_w
            v_rel_spd = float(np.linalg.norm(v_rel_w))
            v_hat = v_rel_w / v_rel_spd if v_rel_spd > 5.0 else np.array([0.0, 0.0, 1.0])
            z_b_w = R_w @ np.array([0.0, 0.0, 1.0], dtype=np.float64)

            if phase == "IGNITION":
                eta_tgt = np.where(healthy & (t_sim >= t_ign), 1.0, 0.0)
                z_d = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            elif phase in ("TOWER_CLEAR", "PITCHOVER", "GRAVITY_TURN"):
                # Closed-loop Max-Q throttle bucket driven strictly by live q_pa & dq/dt.
                q_lo = 0.68 * v.max_q_pa
                q_hi = 0.96 * v.max_q_pa
                if dq_filt < -250.0 and q_pa < 0.92 * v.max_q_pa and alt_m > 8_000.0:
                    past_max_q = True
                if not past_max_q and q_pa > q_lo:
                    u_q = float(np.clip((q_pa - q_lo) / max(q_hi - q_lo, 1.0), 0.0, 1.0))
                    thr_q = 1.0 - 0.28 * u_q
                else:
                    thr_q = 1.0

                # Closed-loop axial G limiter.
                f_avail = float(np.sum(healthy)) * (v.thrust_per_eng_vac_n - v.nozzle_exit_area_m2 * atm.pressure_pa)
                f_drag_ax = abs(float(f_aero_w @ z_b_w))
                thr_g = (v.max_ascent_g * G0 * m_tot - f_drag_ax) / max(f_avail, 1.0)

                thr_tgt = float(np.clip(min(thr_q, thr_g), v.min_throttle, 1.0))
                max_rate = 0.45 * dt
                thr_cmd = float(np.clip(thr_tgt, thr_cmd - max_rate, thr_cmd + max_rate))
                eta_tgt = np.where(healthy, thr_cmd, 0.0)

                if phase == "TOWER_CLEAR":
                    z_d = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    if z_agl >= tower_clear_m:
                        phase = "PITCHOVER"
                        t_phase = 0.0
                elif phase == "PITCHOVER":
                    u_k = float(np.clip((v_rel_spd - 42.0) / 88.0, 0.0, 1.0))
                    s_k = 3.0 * u_k * u_k - 2.0 * u_k * u_k * u_k
                    ang = s_k * kick_rad
                    z_d = math.cos(ang) * np.array([0.0, 0.0, 1.0]) + math.sin(ang) * az_hat
                    z_d /= max(float(np.linalg.norm(z_d)), 1e-8)
                    v_tilt = math.acos(float(np.clip(v_hat[2], -1.0, 1.0)))
                    if u_k >= 1.0 and v_tilt >= 0.72 * kick_rad:
                        phase = "GRAVITY_TURN"
                        t_phase = 0.0
                else:
                    # Pure zero-AoA natural gravity turn.
                    z_d = v_hat.copy()

                    # Live Tsiolkovsky RTLS-reserve MECO gate (no hardcoded MECO time!).
                    if m_prop < 0.70 * v.full_prop_mass_kg:
                        v_drop = math.sqrt(max(0.0, 2.0 * g_loc * alt_m + float(vel[2]) ** 2))
                        dv_rtls = 1.50 * v_h + 0.55 * v_drop + 420.0
                        isp_eff = v.isp_sl_s * (1.0 + 0.04 * (1.0 - atm.pressure_pa / P0_PA))
                        m_res_req = args.reserve_mult * v.dry_mass_kg * (math.exp(dv_rtls / (isp_eff * G0)) - 1.0)
                        if m_prop <= m_res_req or m_prop <= 0.05 * v.full_prop_mass_kg:
                            meco_rec = {
                                "t_s": t_mission,
                                "alt_m": alt_m,
                                "spd_m_s": float(np.linalg.norm(vel)),
                                "v_h": v_h,
                                "v_z": float(vel[2]),
                                "prop_rem_t": m_prop / 1e3,
                                "m_res_req_t": m_res_req / 1e3,
                                "gamma_deg": math.degrees(math.acos(float(np.clip(v_hat[2], -1.0, 1.0)))),
                            }
                            print(
                                f"[{_fmt_time(t_mission)}] MECO | alt={alt_m/1e3:.2f} km | "
                                f"|v|={meco_rec['spd_m_s']:.1f} m/s ({meco_rec['spd_m_s']*3.6:.0f} km/h) | "
                                f"prop_rem={m_prop/1e3:.1f} t (req {m_res_req/1e3:.1f} t)"
                            )
                            phase = "MECO_BEAT"
                            t_phase = 0.0
            else:
                eta_tgt = np.zeros(n_eng, dtype=np.float64)
                z_d = v_hat.copy()

            # First-order chamber dynamics on every individual Raptor 3.
            alpha_lag = dt / max(v.chamber_lag_s, dt)
            eta += (eta_tgt - eta) * min(1.0, alpha_lag)
            eta[eta < 0.002] = 0.0

            # Per-engine thrust magnitude from pressure-dependent nozzle equation.
            f_eng_mag = np.where(
                eta > 0.0,
                np.maximum(0.0, eta * v.thrust_per_eng_vac_n - v.nozzle_exit_area_m2 * atm.pressure_pa),
                0.0,
            )
            f_tvc_sum = float(np.sum(f_eng_mag[tvc_mask]))

            # Attitude PD -> inner-ring TVC deflections (slew + cone clamped).
            e_w = np.cross(z_b_w, z_d)
            e_b = R_w.T @ e_w
            i_perp = float(inertia[0])
            wn_att = 1.65
            kp_att = i_perp * wn_att * wn_att
            kd_att = 2.0 * 0.92 * i_perp * wn_att
            tau_des_b = kp_att * e_b - kd_att * omega_b
            l_tvc = max(com_z - v.z_gimbal_m, 2.5)

            if phase != "IGNITION" and f_tvc_sum > 1e4:
                # Positive tau_y needs negative Fx (+dp); positive tau_x needs positive Fy (+dy).
                dp_cmd = math.atan2(float(tau_des_b[1]) / l_tvc, f_tvc_sum)
                dy_cmd = math.atan2(float(tau_des_b[0]) / l_tvc, f_tvc_sum)
                mag = math.hypot(dp_cmd, dy_cmd)
                if mag > v.tvc_max_rad:
                    sc = v.tvc_max_rad / mag
                    dp_cmd *= sc
                    dy_cmd *= sc
            else:
                dp_cmd, dy_cmd = 0.0, 0.0

            slew = v.tvc_slew_rad_s * dt
            dp = float(np.clip(dp_cmd, dp - slew, dp + slew))
            dy = float(np.clip(dy_cmd, dy - slew, dy + slew))

            # Build per-engine thrust unit vectors (13 inner gimbal, 20 outer fixed axial!).
            t_hat_tvc = np.array([-math.tan(dp), math.tan(dy), 1.0], dtype=np.float64)
            t_hat_tvc /= float(np.linalg.norm(t_hat_tvc))
            t_hat_fix = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            t_hat_b = np.where(tvc_mask[:, None], t_hat_tvc[None, :], t_hat_fix[None, :])

            # Hold-down clamps vs free 6-DOF integration.
            hs_alpha = 0.0
            f_axial_tot = float(np.sum(f_eng_mag * t_hat_b[:, 2]))
            if phase == "IGNITION":
                with viewer_ctx.lock() if viewer_ctx is not None else _NullLock():
                    data.qpos[qadr : qadr + 7] = qpos_pad0
                    data.qvel[dadr : dadr + 6] = 0.0
                    data.qfrc_applied[:] = 0.0
                    mujoco.mj_forward(model, data)
                if f_axial_tot >= 1.02 * m_tot * g_loc:
                    phase = "TOWER_CLEAR"
                    t_mission = 0.0
                    t_phase = 0.0
                    print(f"[T+00:00.0] LIFTOFF | thrust={f_axial_tot/1e6:.2f} MN | active={int(np.sum(eta > 0.05))}/{n_eng}")
            else:
                with viewer_ctx.lock() if viewer_ctx is not None else _NullLock():
                    data.qfrc_applied[:] = 0.0

                    # Exact per-engine force & asymmetric torque via mj_applyFT!
                    for i in range(n_eng):
                        fi = float(f_eng_mag[i])
                        if fi <= 0.0:
                            continue
                        r_g = np.array([v.engine_xy_m[i][0], v.engine_xy_m[i][1], z_exit_local + v.z_gimbal_m])
                        pt_w = data.xpos[bid] + R_w @ r_g
                        fw_i = R_w @ (fi * t_hat_b[i])
                        mujoco.mj_applyFT(model, data, fw_i, np.zeros(3), pt_w, bid, data.qfrc_applied)

                    # Aerodynamics at instantaneous CoP.
                    pt_cp_w = data.xpos[bid] + R_w @ np.array([0.0, 0.0, z_exit_local + cp_z])
                    mujoco.mj_applyFT(model, data, f_aero_w, R_w @ tau_aero_b, pt_cp_w, bid, data.qfrc_applied)

                    # Altitude inverse-square gravity + spherical centrifugal relief adjustment.
                    f_g_corr = np.array([0.0, 0.0, (g0_mj - g_eff) * m_tot], dtype=np.float64)
                    mujoco.mj_applyFT(model, data, f_g_corr, np.zeros(3), data.xipos[bid], bid, data.qfrc_applied)

                    # Mild ullage/RCS roll damper so numerical roll never spins up.
                    tau_roll_w = R_w @ np.array([0.0, 0.0, float(np.clip(-4.0 * inertia[2] * omega_b[2], -1.2e6, 1.2e6))])
                    mujoco.mj_applyFT(model, data, np.zeros(3), tau_roll_w, data.xipos[bid], bid, data.qfrc_applied)

                    ship_ctrl.apply_recoil(data, bid)
                    mujoco.mj_step(model, data)
                # Propellant burn strictly from active engine throttle integral.
                mdot = float(np.sum(eta)) * v.mdot_per_eng_max_kg_s
                m_prop = max(0.0, m_prop - mdot * dt)

                mass_tick += 1
                if mass_tick >= 10:
                    mass_tick = 0
                    m_tot, com_z, inertia = compute_mass_props(v, m_prop, upper_attached)
                    model.body_mass[bid] = m_tot
                    model.body_ipos[bid] = np.array([0.0, 0.0, z_exit_local + com_z], dtype=np.float64)
                    model.body_inertia[bid] = inertia

                t_mission += dt
                t_phase += dt

                # Track peak metrics.
                if q_pa > max_q:
                    max_q = q_pa
                    t_max_q = t_mission
                    z_max_q = alt_m
                    v_max_q = float(np.linalg.norm(vel))
                    m_max_q = mach
                f_non_grav = f_axial_tot + float(np.linalg.norm(f_aero_w))
                max_g = max(max_g, f_non_grav / max(m_tot * G0, 1.0))
                max_alt = max(max_alt, alt_m)

                if phase == "MECO_BEAT" and t_phase >= 0.8:
                    phase = "HOT_STAGE"
                    t_phase = 0.0
                elif phase == "HOT_STAGE":
                    hs_alpha = math.sin(math.pi * min(1.0, t_phase / 2.0))
                    if t_phase >= 2.0:
                        upper_attached = False
                        m_tot, com_z, inertia = compute_mass_props(v, m_prop, upper_attached)
                        model.body_mass[bid] = m_tot
                        model.body_ipos[bid] = np.array([0.0, 0.0, z_exit_local + com_z], dtype=np.float64)
                        model.body_inertia[bid] = inertia
                        phase = "COAST"
                        t_phase = 0.0
                elif phase == "COAST" and t_phase >= args.coast_s:
                    done = True

            # Update volumetric plumes every step.
            plumes.update(
                dt=dt,
                t=t_sim,
                pos_w=data.qpos[qadr : qadr + 3],
                R_w=R_w,
                vel_w=data.qvel[dadr : dadr + 3],
                wind_w=wind_w,
                eta=eta,
                t_hat_b=t_hat_b,
                phase=phase,
                mach=mach,
                alt_m=alt_m,
                z_exit_local=z_exit_local,
                hs_alpha=hs_alpha,
            )
            pos_post = data.qpos[qadr : qadr + 3].copy()
            quat_post = data.qpos[qadr + 3 : qadr + 7].copy()
            vel_post = data.qvel[dadr : dadr + 3].copy()
            omega_post = data.qvel[dadr + 3 : dadr + 6].copy()
            m9_post = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(m9_post, quat_post)
            R_post = m9_post.reshape(3, 3)
            if ship_ctrl.attached and (phase in ("HOT_STAGE", "COAST") or hs_alpha > 0.0):
                ship_ctrl.trigger_separation(pos_post, R_post, vel_post, quat_post, omega_post)
            if ship_ctrl.attached:
                ship_ctrl.sync_attached(pos_post, R_post, vel_post, quat_post, omega_post)
            else:
                ship_ctrl.step(dt, pos_post, R_post, com_z + z_exit_local, booster_vel=vel_post)
            ship_ctrl.write_mocap(data)

            # Console telemetry every 5 s (or 1 s early).
            log_dt = 1.0 if (phase == "IGNITION" or t_mission < 6.0) else 5.0
            if t_sim >= next_log_t:
                next_log_t = t_sim + log_dt
                t_lbl = _fmt_time(-max(0.0, 1.0 - t_sim)) if phase == "IGNITION" else _fmt_time(t_mission)
                spd_now = float(np.linalg.norm(data.qvel[dadr : dadr + 3]))
                f_mn = float(np.sum(f_eng_mag)) / 1e6
                pitch_d = math.degrees(math.acos(float(np.clip(z_b_w[2], -1.0, 1.0))))
                print(
                    f"[{t_lbl}] {phase:<12} | z={alt_m/1e3:6.2f} km | |v|={spd_now:6.1f} m/s (M{mach:4.2f}) | "
                    f"q={q_pa/1e3:4.1f} kPa | thr={float(np.mean(eta[healthy])*100) if np.any(healthy) else 0:5.1f}% "
                    f"({f_mn:5.2f} MN) | pitch={pitch_d:4.1f} deg | prop={m_prop/1e3:6.1f} t"
                )

            # Render & pace interactive viewer.
            if viewer_ctx is not None and (step % sync_every == 0):
                pos_now = data.qpos[qadr : qadr + 3].copy()
                with viewer_ctx.lock():
                    quat_now = data.qpos[qadr + 3 : qadr + 7].copy()
                    m9_now = np.zeros(9, dtype=np.float64)
                    mujoco.mju_quat2Mat(m9_now, quat_now)
                    R_now = m9_now.reshape(3, 3)
                    now_wall = time.perf_counter()
                    dt_cam = max(1e-3, min(0.1, now_wall - prev_cam_wall))
                    prev_cam_wall = now_wall
                    update_sky_haze(model, float(pos_now[2]), base_fog, base_haze)
                    ship_ctrl.write_mocap(data)
                    mujoco.mj_kinematics(model, data)
                    plumes.render(viewer_ctx)
                    ship_ctrl.render_plumes(viewer_ctx)
                    cam_dir.update(viewer_ctx, model, pos_now, R_now, ship_ctrl.center_w(), phase, ship_ctrl.attached, dt_wall=dt_cam)
                prev_pos = pos_now
                viewer_ctx.sync()
                dt_wall = ((step + 1) * dt) / max(args.speed, 0.05) - (time.perf_counter() - t_wall0)
                if dt_wall > 0.0:
                    time.sleep(min(dt_wall, 0.02))

            t_sim += dt
            step += 1

        # Read-only scorecard vs Flight 16 (Booster 23).
        print("\n=== ASCENT SUMMARY vs FLIGHT 16 (B23) READ-ONLY REF ===")
        print(
            f"  Max-Q  : {_fmt_time(t_max_q)} | {max_q/1e3:5.1f} kPa @ {z_max_q/1e3:.2f} km, "
            f"{v_max_q:.1f} m/s (M{m_max_q:.2f}) | "
            f"F16 ref: T+0:58 (pub) / ~T+1:07 (der), ~40 kPa (der)"
        )
        if meco_rec is not None:
            dt_m = meco_rec["t_s"] - FLIGHT_16_REF["meco_t_s"]
            dv_m = meco_rec["spd_m_s"] - FLIGHT_16_REF["sep_speed_min_m_s"]
            print(
                f"  MECO   : {_fmt_time(meco_rec['t_s'])} ({dt_m:+.1f} s vs 138 s) | "
                f"{meco_rec['alt_m']/1e3:.2f} km | {meco_rec['spd_m_s']:.1f} m/s "
                f"({meco_rec['spd_m_s']*3.6:.0f} km/h, {dv_m:+.1f} m/s vs >=1601) | "
                f"gamma={meco_rec['gamma_deg']:.1f} deg | prop_rem={meco_rec['prop_rem_t']:.1f} t"
            )
        print(f"  Peak G : {max_g:.2f} g | Max Alt reached: {max_alt/1e3:.2f} km")

        # Keep viewer open so user can inspect post-MECO coast until window closes.
        if viewer_ctx is not None:
            print("[Viewer] Run complete — close window when finished.")
            while viewer_ctx.is_running():
                time.sleep(0.05)
    finally:
        if viewer_cm is not None:
            viewer_cm.__exit__(None, None, None)


class _NullLock:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: object) -> None:
        return None


if __name__ == "__main__":
    main()
