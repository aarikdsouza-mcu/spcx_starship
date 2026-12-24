"""Interactive MuJoCo 3D viewer for Starship V3 Pad 2 catch (CSV replay & contact-physics settle)."""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import mujoco
import mujoco.viewer

DEFAULT_WORLD = Path("sim/models/world_ship_catch_v3.xml")
DEFAULT_CSV = Path("runs/ship_catch_v3/f16_nom_321.csv")

# Verified Pad 2 geometry (tower_pad2.xml + ship_v3.xml)
RAIL_TOP_Z = 110.00
CARRIAGE_EAST_X = -11.88
HULL_R = 4.50
PIN_LOCAL_Z = 34.40
PIN_RADIUS = 0.26
PIN_BOTTOM_LOCAL_Z = PIN_LOCAL_Z - PIN_RADIUS  # 34.14 m (tangent to rail top at ship z = 75.86 m)
COM_LOCAL_Z = 19.50
AFT_FLAP_TOP_LOCAL_Z = 16.10
AFT_FLAP_BOT_LOCAL_Z = 0.50
AFT_FLAP_OPEN_MIN_RAD = 0.49  # ~28.1 deg (well above 17.2 deg flap-tip clearance floor)
SL_CLUSTER_LOCAL = np.array([
    [+1.2000, +0.0000, 0.3000],
    [-0.6000, +1.0392, 0.3000],
    [-0.6000, -1.0392, 0.3000],
], dtype=float)
FLAP_JOINT_MAP = {
    "flap_aft_left": "flap_al_joint",
    "flap_aft_right": "flap_ar_joint",
    "flap_fwd_left": "flap_fl_joint",
    "flap_fwd_right": "flap_fr_joint",
}
PHASE_COLORS = {
    "BELLYFLOP": (0.25, 0.82, 1.00, 0.85),
    "GLIDE":     (0.25, 0.82, 1.00, 0.85),
    "FLIP":      (1.00, 0.72, 0.16, 0.92),
    "BURN_3":    (1.00, 0.42, 0.12, 0.92),
    "BURN_2":    (1.00, 0.28, 0.42, 0.92),
    "BURN_1":    (1.00, 0.95, 0.52, 0.95),
    "CATCH":     (0.20, 0.95, 0.48, 0.95),
}
PHASE_ORDER = ["BELLYFLOP", "FLIP", "BURN_3", "BURN_2", "BURN_1", "CATCH"]

# GLFW key codes used by MuJoCo viewer key_callback
K_SPACE = 32
K_COMMA = 44
K_MINUS = 45
K_PERIOD = 46
K_EQUAL = 61
K_D = 68
K_G = 71
K_L = 76
K_P = 80
K_R = 82
K_T = 84
K_V = 86
K_RIGHT = 262
K_LEFT = 263


def norm_phase(val: str) -> str:
    s = (val or "").strip().upper()
    if "FLIP" in s:
        return "FLIP"
    if "BURN_3" in s or s == "3":
        return "BURN_3"
    if "BURN_2" in s or s == "2":
        return "BURN_2"
    if "BURN_1" in s or s == "1":
        return "BURN_1"
    if "CATCH" in s or "LAND" in s or "HOLD" in s:
        return "CATCH"
    if "BELLY" in s or "GLIDE" in s or "DESCENT" in s:
        return "BELLYFLOP"
    return s or "UNKNOWN"


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / max(float(np.linalg.norm(q)), 1e-12)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ], dtype=float)


def slerp_quat(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    q0 = q0 / max(float(np.linalg.norm(q0)), 1e-12)
    q1 = q1 / max(float(np.linalg.norm(q1)), 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / max(float(np.linalg.norm(q)), 1e-12)
    th = math.acos(min(1.0, dot))
    sn = math.sin(th)
    return (math.sin((1.0 - u) * th) * q0 + math.sin(u * th) * q1) / sn


def basis_from_z(z_dir: np.ndarray) -> np.ndarray:
    z = np.asarray(z_dir, dtype=float)
    n = float(np.linalg.norm(z))
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    z = z / n
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, z)
    x /= max(float(np.linalg.norm(x)), 1e-9)
    y = np.cross(z, x)
    return np.column_stack([x, y, z]).astype(np.float64)


def add_geom(
    scn,
    idx: int,
    gtype: int,
    size,
    pos,
    mat: np.ndarray,
    rgba,
    emission: float = 0.0,
    label: str = "",
) -> int:
    if idx >= scn.maxgeom:
        return idx
    g = scn.geoms[idx]
    sz = np.asarray(size, dtype=np.float64).reshape(3)
    ps = np.asarray(pos, dtype=np.float64).reshape(3)
    mt = np.asarray(mat, dtype=np.float64).reshape(9)
    cl = np.asarray(rgba, dtype=np.float32).reshape(4)
    mujoco.mjv_initGeom(g, gtype, sz, ps, mt, cl)
    g.emission = float(emission)
    g.specular = 0.0
    g.shininess = 0.0
    if label:
        try:
            g.label = label[:99]
        except Exception:
            pass
    return idx + 1


def add_capsule(scn, idx: int, p0: np.ndarray, p1: np.ndarray, radius: float, rgba, emission: float = 0.0) -> int:
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L < 1e-5:
        return idx
    mid = 0.5 * (p0 + p1)
    return add_geom(scn, idx, mujoco.mjtGeom.mjGEOM_CAPSULE, (radius, 0.5 * L, 0.0), mid, basis_from_z(v / L), rgba, emission)


def _find_col(cols: dict[str, str], candidates: list[str]) -> Optional[str]:
    for c in candidates:
        if c in cols:
            return cols[c]
    return None


def _col_arr(rows: list[dict[str, str]], key: str, scale: float = 1.0, default: float = 0.0) -> np.ndarray:
    out = np.empty(len(rows), dtype=float)
    for i, r in enumerate(rows):
        raw = r.get(key, "")
        try:
            out[i] = float(raw) * scale
        except (TypeError, ValueError):
            out[i] = default
    return out


def _deg_scale(col_name: str) -> float:
    return math.pi / 180.0 if ("deg" in col_name.lower()) else 1.0


@dataclass
class Trajectory:
    csv_path: Path
    t: np.ndarray
    phase: list[str]
    pos: np.ndarray          # (N, 3) ship_v3 origin in world frame
    vel: np.ndarray          # (N, 3)
    quat: np.ndarray         # (N, 4) w,x,y,z
    flaps: dict[str, np.ndarray]
    eng_thr: np.ndarray      # (N, 3) normalized 0..1 per SL engine
    tvc: np.ndarray          # (N, 3, 2) rad (x, y) per SL engine
    rcs: dict[str, np.ndarray]
    arm_left: Optional[np.ndarray]
    arm_right: Optional[np.ndarray]
    carriage_z: Optional[np.ndarray]
    prop_t: Optional[np.ndarray]
    accel_g: Optional[np.ndarray]
    meta: list[str]
    phase_starts: dict[str, float]


def load_trajectory(csv_path: Path, z_frame: str = "auto") -> Trajectory:
    if not csv_path.exists():
        sys.exit(f"[ABORT] CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            sys.exit(f"[ABORT] Empty CSV header in {csv_path}")
        cols = {c.strip().lower(): c for c in reader.fieldnames if c}
        rows = list(reader)

    if len(rows) < 2:
        sys.exit(f"[ABORT] Need >= 2 rows in {csv_path}, got {len(rows)}")

    n = len(rows)
    meta: list[str] = [f"rows={n}", f"cols={len(cols)}"]

    kt = _find_col(cols, ["t", "time", "t_s", "time_s", "sim_time", "met"])
    t = _col_arr(rows, kt) if kt else np.arange(n, dtype=float) * 0.02
    if kt is None:
        meta.append("t=synthetic(50Hz)")

    kp = _find_col(cols, ["phase", "mode", "stage", "flight_phase"])
    phase = [norm_phase(r.get(kp, "")) for r in rows] if kp else ["BELLYFLOP"] * n

    kx = _find_col(cols, ["px", "pos_x", "x", "x_m", "rx", "ship_x"])
    ky = _find_col(cols, ["py", "pos_y", "y", "y_m", "ry", "ship_y"])
    kz = _find_col(cols, ["pz", "pos_z", "z", "z_m", "rz", "ship_z", "alt_m", "alt_above_rail_m"])
    if not (kx and ky and kz):
        sys.exit(
            f"[ABORT] Could not find position columns in {csv_path}.\n"
            f"  Available columns: {sorted(cols.values())}"
        )
    pos = np.column_stack([_col_arr(rows, kx), _col_arr(rows, ky), _col_arr(rows, kz)])
    meta.append(f"pos=({kx},{ky},{kz})")

    kvx = _find_col(cols, ["vx", "vel_x", "vx_ms", "vx_m_s"])
    kvy = _find_col(cols, ["vy", "vel_y", "vy_ms", "vy_m_s"])
    kvz = _find_col(cols, ["vz", "vel_z", "vz_ms", "vz_m_s"])
    if kvx and kvy and kvz:
        vel = np.column_stack([_col_arr(rows, kvx), _col_arr(rows, kvy), _col_arr(rows, kvz)])
    else:
        vel = np.gradient(pos, np.maximum(t, 0.0), axis=0, edge_order=1) if n >= 3 else np.zeros_like(pos)
        meta.append("vel=finite-diff")

    kq = (
        (_find_col(cols, ["qw", "q0", "quat_w", "q_w", "quat0"]),
         _find_col(cols, ["qx", "q1", "quat_x", "q_x", "quat1"]),
         _find_col(cols, ["qy", "q2", "quat_y", "q_y", "quat2"]),
         _find_col(cols, ["qz", "q3", "quat_z", "q_z", "quat3"]))
    )
    if all(kq):
        quat = np.column_stack([_col_arr(rows, k) for k in kq])  # type: ignore[arg-type]
        qn = np.linalg.norm(quat, axis=1, keepdims=True)
        bad = (qn[:, 0] < 1e-6) | (~np.isfinite(qn[:, 0]))
        quat[bad] = np.array([1.0, 0.0, 0.0, 0.0])
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        meta.append(f"quat=({','.join(kq)})")  # type: ignore[arg-type]
    else:
        quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1))
        meta.append("quat=MISSING(upright)")

    # Auto-detect whether pz tracks skirt origin, CoM, or catch pin bottom
    z_end = float(pos[-1, 2])
    shift_local_z = 0.0
    if kz and "alt_above_rail" in kz.lower():
        pos[:, 2] += (RAIL_TOP_Z - PIN_BOTTOM_LOCAL_Z)
        z_end = float(pos[-1, 2])
    if z_frame == "pin":
        shift_local_z = PIN_BOTTOM_LOCAL_Z
    elif z_frame == "com":
        shift_local_z = COM_LOCAL_Z
    elif z_frame == "origin":
        shift_local_z = 0.0
    else:
        has_separate_pin = _find_col(cols, ["pin_z", "pin_z_m"]) is not None
        if not has_separate_pin and "pin" in kz.lower():
            shift_local_z = PIN_BOTTOM_LOCAL_Z
            meta.append("z_frame=pin(colname)")
        elif not has_separate_pin and "com" in kz.lower():
            shift_local_z = COM_LOCAL_Z
            meta.append("z_frame=com(colname)")
        elif not has_separate_pin and 104.5 <= z_end <= 116.5:
            shift_local_z = PIN_BOTTOM_LOCAL_Z
            meta.append(f"z_frame=pin(auto,z_end={z_end:.2f})")
        elif not has_separate_pin and 88.5 <= z_end <= 102.0:
            shift_local_z = COM_LOCAL_Z
            meta.append(f"z_frame=com(auto,z_end={z_end:.2f})")
        else:
            meta.append(f"z_frame=origin(z_end={z_end:.2f})")

    if shift_local_z > 0.0:
        for i in range(n):
            R = quat_to_mat(quat[i])
            pos[i] -= R[:, 2] * shift_local_z

    # Flaps
    flap_aliases = {
        "flap_aft_left":  ["flap_aft_left", "flap_al", "q_al", "q_flap_al", "fq_al", "flap_al_rad", "flap_al_deg"],
        "flap_aft_right": ["flap_aft_right", "flap_ar", "q_ar", "q_flap_ar", "fq_ar", "flap_ar_rad", "flap_ar_deg"],
        "flap_fwd_left":  ["flap_fwd_left", "flap_fl", "q_fl", "q_flap_fl", "fq_fl", "flap_fl_rad", "flap_fl_deg"],
        "flap_fwd_right": ["flap_fwd_right", "flap_fr", "q_fr", "q_flap_fr", "fq_fr", "flap_fr_rad", "flap_fr_deg"],
    }
    flaps: dict[str, np.ndarray] = {}
    found_flaps = []
    for fname, al in flap_aliases.items():
        kf = _find_col(cols, al)
        if kf:
            flaps[fname] = _col_arr(rows, kf, scale=_deg_scale(kf))
            found_flaps.append(kf)
        else:
            # Neutral streamlined bellyflop default when CSV omits flap angles
            flaps[fname] = np.full(n, -0.30 if "BELLY" in phase[0] else 0.0)
    meta.append(f"flaps={found_flaps if found_flaps else 'none'}")

    # Engines (3x Raptor 3 SL)
    eng_thr = np.zeros((n, 3), dtype=float)
    eo_match = re.search(r"eo_(\d)", csv_path.stem.lower())
    file_eo = None
    if eo_match:
        d = int(eo_match.group(1))
        file_eo = 2 if d in (2, 21) else (d if d in (0, 1) else None)

    per_eng_found = False
    for i in range(3):
        ke = _find_col(cols, [f"thrust_sl_{i}", f"thr_sl_{i}", f"sl_{i}_thr", f"throttle_{i}", f"eng_{i}", f"t_sl_{i}", f"sl_{i}_n"])
        if ke:
            arr = _col_arr(rows, ke)
            mx = float(np.nanmax(np.abs(arr))) if arr.size else 0.0
            if mx > 1.5:
                # Force in N or MN -> normalize by 2.452 MN Raptor 3 SL nominal
                arr = arr / (2_452_000.0 if mx > 100.0 else 2.452)
            eng_thr[:, i] = np.clip(arr, 0.0, 1.15)
            per_eng_found = True

    if per_eng_found:
        meta.append("engines=per-engine-csv")
    else:
        kn = _find_col(cols, ["n_eng", "active_eng", "eng_count", "n_engines", "engines_on"])
        kth = _find_col(cols, ["throttle", "thr", "thr_cmd", "t_cmd", "thrust_frac", "thrust_n", "thrust_mn", "thrust_kn"])
        thr_total = _col_arr(rows, kth) if kth else None
        n_eng_arr = _col_arr(rows, kn) if kn else None
        for i in range(n):
            ph = phase[i]
            if n_eng_arr is not None:
                ne = int(round(n_eng_arr[i]))
            elif ph == "BURN_3":
                ne = 2 if file_eo is not None else 3
            elif ph == "FLIP":
                ne = 2 if file_eo is not None else 3
            elif ph == "BURN_2":
                ne = 2
            elif ph == "BURN_1":
                ne = 1
            else:
                ne = 0
            ne = max(0, min(3, ne))
            if ne == 0:
                continue
            active = [e for e in (0, 1, 2) if e != file_eo][:ne] if file_eo is not None else list(range(ne))
            if thr_total is not None and kth is not None:
                val = float(thr_total[i])
                kl = kth.lower()
                if kl.endswith("_n") or (abs(val) > 50_000.0):
                    t_each = val / max(ne * 2_452_000.0, 1.0)
                elif kl.endswith("_kn") or (abs(val) > 100.0):
                    t_each = val / max(ne * 2_452.0, 1.0)
                elif kl.endswith("_mn"):
                    t_each = val / max(ne * 2.452, 1e-6)
                else:
                    t_each = val
            else:
                t_each = {"FLIP": 0.35, "BURN_3": 0.85, "BURN_2": 0.72, "BURN_1": 0.45}.get(ph, 0.0)
            t_each = float(np.clip(t_each, 0.0, 1.15))
            for e in active:
                eng_thr[i, e] = t_each
        meta.append(f"engines=inferred(eo={file_eo},thr_col={kth},n_col={kn})")

    # TVC gimbals
    tvc = np.zeros((n, 3, 2), dtype=float)
    for i in range(3):
        kx_t = _find_col(cols, [f"tvc_sl_{i}_x", f"gimbal_{i}_x", f"tvc_{i}_x"])
        ky_t = _find_col(cols, [f"tvc_sl_{i}_y", f"gimbal_{i}_y", f"tvc_{i}_y"])
        if kx_t:
            tvc[:, i, 0] = _col_arr(rows, kx_t, scale=_deg_scale(kx_t))
        if ky_t:
            tvc[:, i, 1] = _col_arr(rows, ky_t, scale=_deg_scale(ky_t))

    # RCS sites
    rcs: dict[str, np.ndarray] = {}
    for lc, orig in cols.items():
        if lc.startswith("rcs_"):
            arr = _col_arr(rows, orig)
            mx = float(np.nanmax(np.abs(arr))) if arr.size else 0.0
            if mx > 1.5:
                arr = arr / max(mx, 1.0)
            rcs[orig] = np.clip(arr, 0.0, 1.0)

    kal = _find_col(cols, ["arm_left", "arm_left_rad", "arm_left_deg"])
    kar = _find_col(cols, ["arm_right", "arm_right_rad", "arm_right_deg"])
    kao = _find_col(cols, ["arm_open", "arm_open_rad", "arm_open_deg", "arm_deg"])
    kcz = _find_col(cols, ["carriage_z", "carriage_slide", "rail_z"])
    arm_left = _col_arr(rows, kal, scale=_deg_scale(kal)) if kal else (_col_arr(rows, kao, scale=_deg_scale(kao)) if kao else None)
    arm_right = _col_arr(rows, kar, scale=_deg_scale(kar)) if kar else (-_col_arr(rows, kao, scale=_deg_scale(kao)) if kao else None)
    carriage_z = _col_arr(rows, kcz) if kcz else None

    kpr = _find_col(cols, ["prop_t", "header_t", "m_prop_t", "prop_kg", "m_prop", "header_kg", "prop_rem_t"])
    prop_t = _col_arr(rows, kpr) if kpr else None
    if prop_t is not None and kpr and ("kg" in kpr.lower() or float(np.nanmax(prop_t)) > 500.0):
        prop_t = prop_t / 1000.0

    kag = _find_col(cols, ["accel_g", "g_load", "g", "peak_g"])
    accel_g = _col_arr(rows, kag) if kag else None

    phase_starts: dict[str, float] = {}
    for i, ph in enumerate(phase):
        phase_starts.setdefault(ph, float(t[i]))

    return Trajectory(
        csv_path=csv_path, t=t, phase=phase, pos=pos, vel=vel, quat=quat,
        flaps=flaps, eng_thr=eng_thr, tvc=tvc, rcs=rcs,
        arm_left=arm_left, arm_right=arm_right, carriage_z=carriage_z,
        prop_t=prop_t, accel_g=accel_g, meta=meta, phase_starts=phase_starts,
    )


def sample_traj(tr: Trajectory, t_now: float) -> dict:
    t_now = float(np.clip(t_now, tr.t[0], tr.t[-1]))
    hi = int(np.searchsorted(tr.t, t_now, side="right"))
    lo = max(0, min(hi - 1, len(tr.t) - 2))
    hi = lo + 1
    dt = max(float(tr.t[hi] - tr.t[lo]), 1e-9)
    u = float(np.clip((t_now - tr.t[lo]) / dt, 0.0, 1.0))

    pos = (1.0 - u) * tr.pos[lo] + u * tr.pos[hi]
    vel = (1.0 - u) * tr.vel[lo] + u * tr.vel[hi]
    quat = slerp_quat(tr.quat[lo], tr.quat[hi], u)
    flaps = {k: float((1.0 - u) * v[lo] + u * v[hi]) for k, v in tr.flaps.items()}
    eng_thr = (1.0 - u) * tr.eng_thr[lo] + u * tr.eng_thr[hi]
    tvc = (1.0 - u) * tr.tvc[lo] + u * tr.tvc[hi]
    rcs = {k: float((1.0 - u) * v[lo] + u * v[hi]) for k, v in tr.rcs.items()}
    ph = tr.phase[lo] if u < 0.5 else tr.phase[hi]
    return {
        "t": t_now, "phase": ph, "pos": pos, "vel": vel, "quat": quat,
        "flaps": flaps, "eng_thr": eng_thr, "tvc": tvc, "rcs": rcs,
        "arm_l": float((1.0 - u) * tr.arm_left[lo] + u * tr.arm_left[hi]) if tr.arm_left is not None else None,
        "arm_r": float((1.0 - u) * tr.arm_right[lo] + u * tr.arm_right[hi]) if tr.arm_right is not None else None,
        "carr_z": float((1.0 - u) * tr.carriage_z[lo] + u * tr.carriage_z[hi]) if tr.carriage_z is not None else None,
        "prop_t": float((1.0 - u) * tr.prop_t[lo] + u * tr.prop_t[hi]) if tr.prop_t is not None else None,
        "accel_g": float((1.0 - u) * tr.accel_g[lo] + u * tr.accel_g[hi]) if tr.accel_g is not None else None,
        "idx": lo,
    }


def compute_arm_angles(st: dict, pin_w: np.ndarray, ship_R: np.ndarray) -> tuple[float, float, float]:
    """Return (arm_left_rad, arm_right_rad, carriage_slide_m)."""
    if st["arm_l"] is not None and st["arm_r"] is not None:
        al, ar = float(st["arm_l"]), float(st["arm_r"])
    else:
        aft_top_z = float((st["pos"] + ship_R[:, 2] * AFT_FLAP_TOP_LOCAL_Z)[2])
        aft_bot_z = float((st["pos"] + ship_R[:, 2] * AFT_FLAP_BOT_LOCAL_Z)[2])
        pz = float(pin_w[2])
        # Open wide while aft flap sweeps near rail z=110 m, close smoothly as pins settle
        flap_near = (aft_bot_z < RAIL_TOP_Z + 18.0) and (aft_top_z > RAIL_TOP_Z - 2.0)
        if st["phase"] == "CATCH":
            open_rad = 0.0
        elif flap_near or pz > RAIL_TOP_Z + 14.0:
            open_rad = AFT_FLAP_OPEN_MIN_RAD
        elif pz > RAIL_TOP_Z + 2.5 and abs(float(pin_w[0])) > 1.8:
            open_rad = 0.30
        else:
            u = float(np.clip((pz - (RAIL_TOP_Z + 0.5)) / 13.5, 0.0, 1.0))
            open_rad = u * AFT_FLAP_OPEN_MIN_RAD
        al, ar = open_rad, -open_rad

    if st["carr_z"] is not None:
        cz = float(st["carr_z"])
        carr_slide = cz - RAIL_TOP_Z if cz > 40.0 else cz
    else:
        carr_slide = 0.0
    return al, ar, float(np.clip(carr_slide, -90.0, 25.0))


def build_model_handles(m: mujoco.MjModel) -> dict:
    ship_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ship_v3")
    if ship_bid < 0:
        sys.exit("[ABORT] Model missing body 'ship_v3'")

    free_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ship_freejoint")
    if free_jid < 0:
        for j in range(m.njnt):
            if m.jnt_bodyid[j] == ship_bid and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                free_jid = j
                break
    if free_jid < 0:
        sys.exit("[ABORT] ship_v3 missing freejoint")

    # Hide static XML plume geoms in memory (never mutates ship_v3.xml)
    hidden = 0
    for gid in range(m.ngeom):
        nm = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
        if "plume" in nm:
            m.geom_rgba[gid, 3] = 0.0
            hidden += 1

    # SL engine thrust sites & TVC joints
    sl_sites: list[Optional[int]] = []
    sl_tvc: list[tuple[Optional[int], Optional[int]]] = []
    for i in range(3):
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"sl_{i}_thrust_site")
        if sid < 0:
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"thrust_sl_{i}")
        sl_sites.append(sid if sid >= 0 else None)
        jx = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"tvc_sl_{i}_x")
        jy = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"tvc_sl_{i}_y")
        sl_tvc.append((jx if jx >= 0 else None, jy if jy >= 0 else None))

    # Flaps
    flap_qadr: dict[str, int] = {}
    for fname, jname in FLAP_JOINT_MAP.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            flap_qadr[fname] = int(m.jnt_qposadr[jid])

    # Tower joints/actuators
    def _j_qadr(nm: str) -> Optional[int]:
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm)
        return int(m.jnt_qposadr[j]) if j >= 0 else None

    def _act_id(nm: str) -> Optional[int]:
        a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, nm)
        return a if a >= 0 else None

    # RCS sites
    rcs_sites: dict[str, int] = {}
    for s in range(m.nsite):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s) or ""
        if nm.lower().startswith("rcs_"):
            rcs_sites[nm.lower()] = s

    return {
        "ship_bid": ship_bid,
        "free_qadr": int(m.jnt_qposadr[free_jid]),
        "hidden_plumes": hidden,
        "sl_sites": sl_sites,
        "sl_tvc": sl_tvc,
        "flap_qadr": flap_qadr,
        "carr_qadr": _j_qadr("carriage_slide"),
        "arm_l_qadr": _j_qadr("arm_left_hinge"),
        "arm_r_qadr": _j_qadr("arm_right_hinge"),
        "carr_aid": _act_id("carriage_act"),
        "arm_l_aid": _act_id("arm_left_act"),
        "arm_r_aid": _act_id("arm_right_act"),
        "rcs_sites": rcs_sites,
    }


def apply_state(m: mujoco.MjModel, d: mujoco.MjData, h: dict, st: dict) -> tuple[np.ndarray, np.ndarray, float]:
    fq = h["free_qadr"]
    d.qpos[fq:fq+3] = st["pos"]
    d.qpos[fq+3:fq+7] = st["quat"]

    for fname, qadr in h["flap_qadr"].items():
        if fname in st["flaps"]:
            d.qpos[qadr] = st["flaps"][fname]

    for i, (jx, jy) in enumerate(h["sl_tvc"]):
        if jx is not None:
            d.qpos[m.jnt_qposadr[jx]] = st["tvc"][i, 0]
        if jy is not None:
            d.qpos[m.jnt_qposadr[jy]] = st["tvc"][i, 1]

    ship_R = quat_to_mat(st["quat"])
    pin_w = st["pos"] + ship_R[:, 2] * PIN_BOTTOM_LOCAL_Z
    al, ar, carr_slide = compute_arm_angles(st, pin_w, ship_R)

    if h["carr_qadr"] is not None:
        d.qpos[h["carr_qadr"]] = carr_slide
    if h["arm_l_qadr"] is not None:
        d.qpos[h["arm_l_qadr"]] = al
    if h["arm_r_qadr"] is not None:
        d.qpos[h["arm_r_qadr"]] = ar

    mujoco.mj_forward(m, d)
    return ship_R, pin_w, carr_slide


def render_user_scene(
    scn,
    m: mujoco.MjModel,
    d: mujoco.MjData,
    h: dict,
    tr: Trajectory,
    st: dict,
    ship_R: np.ndarray,
    pin_w: np.ndarray,
    carr_slide: float,
    opts: dict,
) -> int:
    scn.ngeom = 0
    idx = 0
    t_now = float(st["t"])
    ship_up = ship_R[:, 2]
    carr_clr = (float(pin_w[0]) - HULL_R) - CARRIAGE_EAST_X

    # 1. Trajectory ribbon colored by phase
    if opts["trail"]:
        n = len(tr.t)
        stride = max(1, n // 220)
        idxs = list(range(0, n, stride))
        if idxs[-1] != n - 1:
            idxs.append(n - 1)
        for k in range(len(idxs) - 1):
            a, b = idxs[k], idxs[k + 1]
            c = PHASE_COLORS.get(tr.phase[a], (0.85, 0.85, 0.85, 0.7))
            dim = 1.0 if tr.t[a] <= t_now else 0.25
            rgba = (c[0], c[1], c[2], c[3] * dim)
            idx = add_capsule(scn, idx, tr.pos[a], tr.pos[b], 0.42 if dim > 0.5 else 0.28, rgba, emission=0.35 if dim > 0.5 else 0.0)

    # 2. Pad 2 carriage keep-out wall + rail target crosshair
    if opts["guides"]:
        rail_z = RAIL_TOP_Z + carr_slide
        intrude = carr_clr < 0.0
        wall_rgba = (1.0, 0.14, 0.14, 0.42 + 0.18 * abs(math.sin(9.0 * t_now))) if intrude else (0.15, 0.85, 0.65, 0.16)
        idx = add_geom(
            scn, idx, mujoco.mjtGeom.mjGEOM_BOX,
            (0.18, 6.80, 7.00),
            (CARRIAGE_EAST_X, 0.0, rail_z - 1.2),
            np.eye(3), wall_rgba, emission=0.8 if intrude else 0.25,
            label="CARRIAGE STRIKE!" if intrude else "",
        )
        # Catch target crosshair at (0, 0, rail_z)
        tx = np.array([2.2, 0.0, 0.0])
        ty = np.array([0.0, 2.2, 0.0])
        ctr = np.array([0.0, 0.0, rail_z + 0.08])
        idx = add_capsule(scn, idx, ctr - tx, ctr + tx, 0.14, (1.0, 0.86, 0.18, 0.85), emission=0.6)
        idx = add_capsule(scn, idx, ctr - ty, ctr + ty, 0.14, (1.0, 0.86, 0.18, 0.85), emission=0.6)

    # 3. Raptor 3 SL dynamic methalox plumes
    for i in range(3):
        thr = float(st["eng_thr"][i])
        if thr <= 0.02:
            continue
        sid = h["sl_sites"][i]
        if sid is not None:
            nozzle_pos = d.site_xpos[sid].copy()
            s_z = d.site_xmat[sid].reshape(3, 3)[:, 2]
            ex_dir = -s_z if float(np.dot(s_z, ship_up)) > 0.0 else s_z
        else:
            nozzle_pos = st["pos"] + ship_R @ SL_CLUSTER_LOCAL[i]
            ex_dir = -ship_up
        ex_dir = ex_dir / max(float(np.linalg.norm(ex_dir)), 1e-9)
        plume_R = basis_from_z(ex_dir)

        flick = 0.94 + 0.06 * math.sin(47.0 * t_now + 2.1 * i) + 0.03 * math.sin(89.0 * t_now + i)
        L_outer = (10.5 + 25.0 * thr) * flick
        L_mid = L_outer * 0.68
        L_core = L_outer * 0.34
        r_bell = 0.65

        # Clip visual plume at ground deck + add impingement glow/steam puff
        hit_z = nozzle_pos[2]
        if ex_dir[2] < -0.15 and hit_z > 0.1:
            t_gnd = hit_z / (-ex_dir[2])
            if t_gnd < L_outer:
                gnd_pt = nozzle_pos + ex_dir * t_gnd
                gnd_pt[2] = 0.65
                splash = float(np.clip(1.0 - t_gnd / L_outer, 0.0, 1.0)) * thr
                idx = add_geom(
                    scn, idx, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                    (7.0 + 18.0 * splash, 7.0 + 18.0 * splash, 2.2 + 4.0 * splash),
                    gnd_pt, np.eye(3),
                    (1.0, 0.72, 0.38, 0.28 * splash), emission=0.75,
                )
                idx = add_geom(
                    scn, idx, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                    (16.0 + 30.0 * splash, 16.0 + 30.0 * splash, 4.5 + 6.5 * splash),
                    gnd_pt + np.array([0.0, 0.0, 2.0]), np.eye(3),
                    (0.86, 0.88, 0.92, 0.18 * splash), emission=0.10,
                )
                L_outer = max(t_gnd, 1.5)
                L_mid = min(L_mid, L_outer * 0.85)
                L_core = min(L_core, L_outer * 0.55)

        # Warm amber outer envelope
        idx = add_geom(
            scn, idx, mujoco.mjtGeom.mjGEOM_CAPSULE,
            (r_bell * (1.28 + 0.55 * thr), 0.5 * L_outer, 0.0),
            nozzle_pos + ex_dir * (0.5 * L_outer), plume_R,
            (1.00, 0.58, 0.18, 0.22 * min(1.0, thr + 0.2)), emission=0.85,
        )
        # Electric blue-violet methalox mid plume
        idx = add_geom(
            scn, idx, mujoco.mjtGeom.mjGEOM_CAPSULE,
            (r_bell * (0.86 + 0.24 * thr), 0.5 * L_mid, 0.0),
            nozzle_pos + ex_dir * (0.5 * L_mid), plume_R,
            (0.46, 0.66, 1.00, 0.44 * min(1.0, thr + 0.2)), emission=0.95,
        )
        # Crisp white-cyan core
        idx = add_geom(
            scn, idx, mujoco.mjtGeom.mjGEOM_CAPSULE,
            (r_bell * 0.54, 0.5 * L_core, 0.0),
            nozzle_pos + ex_dir * (0.5 * L_core), plume_R,
            (0.94, 0.97, 1.00, 0.90), emission=1.0,
        )
        # 3 Mach shock diamonds
        for k_d in range(3):
            dist = (2.1 + 3.2 * k_d) * (0.75 + 0.35 * thr)
            if dist < L_mid * 0.95:
                s_r = r_bell * (0.48 - 0.08 * k_d)
                idx = add_geom(
                    scn, idx, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                    (s_r, s_r, 1.15 - 0.18 * k_d),
                    nozzle_pos + ex_dir * dist, plume_R,
                    (0.98, 0.99, 1.00, 0.82 - 0.18 * k_d), emission=1.0,
                )

    # 4. Leeward RCS thruster puffs (when present in CSV)
    for col_name, val in st["rcs"].items():
        if val <= 0.03:
            continue
        sid = h["rcs_sites"].get(col_name.lower())
        if sid is None:
            continue
        p0 = d.site_xpos[sid].copy()
        ex = d.site_xmat[sid].reshape(3, 3)[:, 2]
        ex = ex / max(float(np.linalg.norm(ex)), 1e-9)
        L_rcs = 1.6 + 3.2 * val
        idx = add_geom(
            scn, idx, mujoco.mjtGeom.mjGEOM_CAPSULE,
            (0.16 + 0.14 * val, 0.5 * L_rcs, 0.0),
            p0 + ex * (0.5 * L_rcs), basis_from_z(ex),
            (0.96, 0.92, 0.84, 0.55 * val), emission=0.80,
        )

    # 5. Optional velocity vector arrow
    if opts["vel_vec"]:
        spd = float(np.linalg.norm(st["vel"]))
        if spd > 1.0:
            p0 = st["pos"] + ship_up * 22.0
            p1 = p0 + st["vel"] * min(0.45, 45.0 / spd)
            idx = add_capsule(scn, idx, p0, p1, 0.35, (0.20, 1.00, 0.38, 0.85), emission=0.7)

    scn.ngeom = idx
    return idx


def director_target(
    st: dict,
    pin_w: np.ndarray,
    ship_R: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, float]:
    """Return (lookat, distance, azimuth_deg, elevation_deg) tuned per catch phase."""
    ph = st["phase"]
    if ship_R is not None:
        ship_mid = st["pos"] + ship_R @ np.array([0.0, 0.0, 22.0])
    else:
        ship_mid = st["pos"] + np.array([0.0, 0.0, 22.0])
    rail_anchor = np.array([0.0, 0.0, RAIL_TOP_Z])
    if ph in ("BELLYFLOP", "GLIDE"):
        return ship_mid, 165.0, 142.0, -10.0
    if ph == "FLIP":
        look = 0.85 * ship_mid + 0.15 * rail_anchor
        return look, 145.0, 126.0, -8.0
    if ph == "BURN_3":
        look = 0.72 * ship_mid + 0.28 * rail_anchor
        return look, 168.0, 122.0, -10.0
    if ph == "BURN_2":
        look = 0.55 * np.array([pin_w[0], pin_w[1], pin_w[2]]) + 0.45 * np.array([0.0, 0.0, RAIL_TOP_Z - 6.0])
        return look, 142.0, 108.0, -8.0
    # BURN_1 / CATCH: elevated 3/4 south view fitting full 52.1 m Ship, plumes, tower crown, and apron
    return np.array([float(pin_w[0]) * 0.35, 0.0, RAIL_TOP_Z - 10.0]), 118.0, 102.0, -7.0


def run_settle_mode(m: mujoco.MjModel, d: mujoco.MjData, h: dict) -> None:
    print("[MODE] Live 500 Hz MuJoCo contact-physics settle (ship_v3 seated on closed Pad 2 rails)")
    fq = h["free_qadr"]
    d.qpos[fq:fq+3] = np.array([0.0, 0.0, RAIL_TOP_Z - PIN_BOTTOM_LOCAL_Z + 0.02])  # 2 cm gentle drop
    d.qpos[fq+3:fq+7] = np.array([1.0, 0.0, 0.0, 0.0])
    for name in ("carr_qadr", "arm_l_qadr", "arm_r_qadr"):
        if h[name] is not None:
            d.qpos[h[name]] = 0.0
    for name in ("carr_aid", "arm_l_aid", "arm_r_aid"):
        if h[name] is not None:
            d.ctrl[h[name]] = 0.0
    mujoco.mj_forward(m, d)

    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        viewer.cam.lookat[:] = [0.0, 0.0, RAIL_TOP_Z - 1.0]
        viewer.cam.distance = 42.0
        viewer.cam.azimuth = 96.0
        viewer.cam.elevation = -6.0

        cf = np.zeros(6)
        last_print = 0.0
        t0_wall = time.perf_counter()
        while viewer.is_running():
            wall = time.perf_counter()
            target_sim = wall - t0_wall
            with viewer.lock():
                steps = 0
                while d.time < target_sim and steps < 12:
                    mujoco.mj_step(m, d)
                    steps += 1
            viewer.sync()
            if wall - last_print > 0.25:
                fn = 0.0
                ncon = 0
                for i in range(d.ncon):
                    con = d.contact[i]
                    g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
                    g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
                    if ("pin" in g1 and "rail" in g2) or ("rail" in g1 and "pin" in g2):
                        mujoco.mj_contactForce(m, d, i, cf)
                        fn += abs(cf[0])
                        ncon += 1
                sp = d.xpos[h["ship_bid"]]
                print(
                    f"\r[SETTLE] t={d.time:6.2f}s | pos=({sp[0]:+.3f},{sp[1]:+.3f},{sp[2]:6.3f})m "
                    f"| pin_rail_con={ncon} Fn={fn/1e6:.3f} MN",
                    end="", flush=True,
                )
                last_print = wall
            time.sleep(0.004)
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="Starship V3 + Pad 2 MuJoCo Viewer")
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--world", type=Path, default=DEFAULT_WORLD)
    ap.add_argument("--mode", choices=["replay", "settle"], default="replay")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--cam", default="director", help="director | free | any XML camera name")
    ap.add_argument("--z-frame", choices=["auto", "origin", "pin", "com"], default="auto")
    ap.add_argument("--no-loop", action="store_true")
    ap.add_argument("--no-trail", action="store_true")
    ap.add_argument("--check", action="store_true", help="Headless verification without opening GUI")
    args = ap.parse_args()

    if not args.world.exists():
        print(f"[INFO] {args.world} not found — running sim.build_ship_catch_world first...")
        import sim.build_ship_catch_world as bsc
        bsc.build()

    m = mujoco.MjModel.from_xml_path(str(args.world))
    d = mujoco.MjData(m)
    h = build_model_handles(m)
    print(
        f"[MODEL] {args.world} | hidden_static_plumes={h['hidden_plumes']} "
        f"| sl_sites={sum(s is not None for s in h['sl_sites'])}/3 "
        f"| flaps={len(h['flap_qadr'])}/4 | rcs_sites={len(h['rcs_sites'])}"
    )

    if args.mode == "settle" and not args.check:
        run_settle_mode(m, d, h)
        return

    tr = load_trajectory(args.csv, z_frame=args.z_frame)
    print(f"[CSV  ] {tr.csv_path} | duration={tr.t[-1]-tr.t[0]:.2f}s | {' | '.join(tr.meta)}")
    print(f"[PHASE] { {k: round(v, 2) for k, v in tr.phase_starts.items()} }")

    # Quick clearance summary
    pin_x_min_clr = float("inf")
    for i in range(len(tr.t)):
        R = quat_to_mat(tr.quat[i])
        pw = tr.pos[i] + R[:, 2] * PIN_BOTTOM_LOCAL_Z
        pin_x_min_clr = min(pin_x_min_clr, (float(pw[0]) - HULL_R) - CARRIAGE_EAST_X)
    last_R = quat_to_mat(tr.quat[-1])
    last_pin = tr.pos[-1] + last_R[:, 2] * PIN_BOTTOM_LOCAL_Z
    print(
        f"[FIT  ] final_pin=({last_pin[0]:+.2f}, {last_pin[1]:+.2f}, {last_pin[2]:.2f})m "
        f"| min_carriage_clr={pin_x_min_clr:+.2f}m"
    )

    if args.check:
        class _DummyGeom:
            def __init__(self):
                self.emission = 0.0
                self.specular = 0.0
                self.shininess = 0.0
                self.label = ""
        class _DummyScn:
            maxgeom = 4096
            def __init__(self):
                self.ngeom = 0
                self.geoms = [_DummyGeom() for _ in range(self.maxgeom)]
        # Verify sampling & scene geometry count without GUI
        scn = _DummyScn()
        orig_init = mujoco.mjv_initGeom
        mujoco.mjv_initGeom = lambda *a, **kw: None
        try:
            opts = {"trail": not args.no_trail, "guides": True, "vel_vec": True}
            for frac in (0.0, 0.5, 1.0):
                tt = float(tr.t[0] + frac * (tr.t[-1] - tr.t[0]))
                st = sample_traj(tr, tt)
                R, pw, cs = apply_state(m, d, h, st)
                ng = render_user_scene(scn, m, d, h, tr, st, R, pw, cs, opts)
                print(f"[CHECK] t={tt:5.2f}s phase={st['phase']:9s} pin_z={pw[2]:6.2f}m user_geoms={ng}")
        finally:
            mujoco.mjv_initGeom = orig_init
        print("[OK] Headless viewer check passed.")
        return

    state = {
        "t": float(tr.t[0]),
        "paused": False,
        "speed": float(args.speed),
        "loop": not args.no_loop,
        "trail": not args.no_trail,
        "guides": True,
        "vel_vec": False,
        "director": args.cam.lower() == "director",
    }

    def on_key(key: int) -> None:
        if key in (K_SPACE, K_P):
            state["paused"] = not state["paused"]
        elif key == K_R:
            state["t"] = float(tr.t[0])
        elif key == K_L:
            state["loop"] = not state["loop"]
        elif key == K_T:
            state["trail"] = not state["trail"]
        elif key == K_G:
            state["guides"] = not state["guides"]
        elif key == K_V:
            state["vel_vec"] = not state["vel_vec"]
        elif key == K_D:
            state["director"] = not state["director"]
        elif key == K_MINUS:
            state["speed"] = max(0.0625, state["speed"] * 0.5)
        elif key == K_EQUAL:
            state["speed"] = min(8.0, state["speed"] * 2.0)
        elif key in (K_LEFT, K_COMMA):
            state["t"] = max(float(tr.t[0]), state["t"] - 0.5)
        elif key in (K_RIGHT, K_PERIOD):
            state["t"] = min(float(tr.t[-1]), state["t"] + 0.5)
        elif 49 <= key <= 54:  # Keys 1..6 jump to phase starts
            ph_name = PHASE_ORDER[key - 49]
            if ph_name in tr.phase_starts:
                state["t"] = tr.phase_starts[ph_name]

    print(
        "[KEYS ] Space/P=pause | Left/Right(,/.)=scrub 0.5s | -/==speed | R=restart | "
        "L=loop | D=director | T=trail | G=keepout | V=vel | 1-6=phases | [/]=XML cams"
    )

    with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as viewer:
        if args.cam.lower() not in ("director", "free"):
            cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, args.cam)
            if cid >= 0:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = cid
            else:
                print(f"[WARN] Camera '{args.cam}' not found; using free camera.")

        cam_init = False
        last_wall = time.perf_counter()
        last_hud = 0.0

        while viewer.is_running():
            now = time.perf_counter()
            dt_wall = min(now - last_wall, 0.1)
            last_wall = now

            if not state["paused"]:
                state["t"] += dt_wall * state["speed"]
                if state["t"] > float(tr.t[-1]):
                    state["t"] = float(tr.t[0]) if state["loop"] else float(tr.t[-1])
                    if not state["loop"]:
                        state["paused"] = True

            st = sample_traj(tr, state["t"])
            with viewer.lock():
                ship_R, pin_w, carr_slide = apply_state(m, d, h, st)
                render_user_scene(viewer.user_scn, m, d, h, tr, st, ship_R, pin_w, carr_slide, state)

                if state["director"]:
                    if viewer.cam.type != mujoco.mjtCamera.mjCAMERA_FREE:
                        # User switched to a fixed XML camera with [ / ]
                        state["director"] = False
                    else:
                        tgt, dist, az, el = director_target(st, pin_w, ship_R)
                        if not cam_init:
                            viewer.cam.lookat[:] = tgt
                            viewer.cam.distance = dist
                            viewer.cam.azimuth = az
                            viewer.cam.elevation = el
                            cam_init = True
                        else:
                            alpha = 1.0 - math.exp(-dt_wall / 0.65)
                            viewer.cam.lookat[:] = (1.0 - alpha) * viewer.cam.lookat + alpha * tgt
                            viewer.cam.distance = (1.0 - alpha) * viewer.cam.distance + alpha * dist
                            d_az = ((az - viewer.cam.azimuth + 180.0) % 360.0) - 180.0
                            viewer.cam.azimuth = viewer.cam.azimuth + alpha * d_az
                            viewer.cam.elevation = (1.0 - alpha) * viewer.cam.elevation + alpha * el
                elif not cam_init and args.cam.lower() == "free":
                    viewer.cam.lookat[:] = [0.0, 0.0, RAIL_TOP_Z]
                    viewer.cam.distance = 140.0
                    viewer.cam.azimuth = 132.0
                    viewer.cam.elevation = -8.0
                    cam_init = True

            viewer.sync()

            if now - last_hud >= 0.10:
                tilt_deg = math.degrees(math.acos(float(np.clip(ship_R[2, 2], -1.0, 1.0))))
                n_lit = int(np.sum(st["eng_thr"] > 0.02))
                thr_avg = float(np.mean(st["eng_thr"][st["eng_thr"] > 0.02])) * 100.0 if n_lit else 0.0
                carr_clr = (float(pin_w[0]) - HULL_R) - CARRIAGE_EAST_X
                prop_s = f"{st['prop_t']:4.1f}t" if st["prop_t"] is not None else " -- "
                flag = "PAUSE" if state["paused"] else "PLAY "
                cam_s = "DIR" if state["director"] else "MAN"
                print(
                    f"\r[{flag}|{state['speed']:.2g}x|{cam_s}] T+{st['t']:5.2f}s {st['phase']:9s} "
                    f"| pin=({pin_w[0]:+5.2f},{pin_w[1]:+5.2f},{pin_w[2]:6.2f})m clr={carr_clr:+5.2f}m "
                    f"| vz={st['vel'][2]:+6.1f} tilt={tilt_deg:5.1f}deg | {n_lit}eng@{thr_avg:3.0f}% prop={prop_s}",
                    end="", flush=True,
                )
                last_hud = now

            time.sleep(0.008)
    print()


if __name__ == "__main__":
    main()