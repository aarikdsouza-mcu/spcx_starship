"""Deterministic MuJoCo XML generator for 1:1 Super Heavy V3 + real Starbase Pad 2.

Generates three inspectable XML files under sim/models/ directly from
configs/vehicle_v3_booster.py:
    - booster_v3.xml   (72.3 m, 33 contoured Raptor 3s w/ inner-13 TVC, 3-fin T)
    - tower_pad2.xml   (148 m tower, lower 44 m armored cladding, exact 110 m rails)
    - world_v3.xml     (real linear Pad 2 flame trench, buttress mount, tank yard)
"""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

from configs.vehicle_v3_booster import G0, VEHICLE


OUT_DIR = Path(__file__).resolve().parent / "models"

# Real Starbase Pad 2 linear trench constants (shared with tests/test_models.py)
TOWER_X_M = -21.0
TOWER_COL_XY_M = 6.2
TOWER_FOUND_HALF_M = 8.0

TRENCH_HALF_W_X_M = 6.20       # 12.4 m wide open trench channel (clears 10 m outer bells)
MOUNT_DECK_TOP_Z_M = 16.50     # Real ~16.5 m elevated deck bridging the linear trench
MOUNT_HOLE_HALF_M = 5.40       # 10.8 x 10.8 m open exhaust slot
MOUNT_CORE_HALF_Y_M = 11.50    # Core bastion y in [-11.5, +11.5]
WEST_WALL_X_OUT_M = -10.20     # Facing tower (-13.0 tower foundation -> 2.8 m gap)
EAST_WALL_X_OUT_M = 10.20      # Away from tower (plus sloped outer concrete buttress)
WING_END_Y_M = 30.00           # Tapered retaining walls run to y = +/-30 m
DIVERTER_APEX_Z_M = 8.40
DIVERTER_TOE_Y_M = 24.50
DIVERTER_TOE_Z_M = 0.45


def _fmt_vals(*vals: float) -> str:
    return " ".join(f"{v:.4f}" for v in vals)


def _normalize(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-12:
        raise ValueError("Zero-length vector")
    return (v[0] / n, v[1] / n, v[2] / n)


def _cross(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def look_at_xyaxes(
    cam_pos: tuple[float, float, float],
    target: tuple[float, float, float],
    world_up: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> str:
    """Compute exact orthonormal MuJoCo camera xyaxes (camera looks along -Z)."""
    fwd = _normalize((target[0] - cam_pos[0], target[1] - cam_pos[1], target[2] - cam_pos[2]))
    if abs(fwd[0] * world_up[0] + fwd[1] * world_up[1] + fwd[2] * world_up[2]) > 0.99:
        world_up = (1.0, 0.0, 0.0)
    right = _normalize(_cross(fwd, world_up))
    up = _normalize(_cross(right, fwd))
    return _fmt_vals(*right, *up)


def yaw_xyaxes(yaw_rad: float) -> str:
    """Orthonormal xyaxes rotated by yaw_rad about world +Z."""
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return _fmt_vals(c, s, 0.0, -s, c, 0.0)


def slope_xyaxes(yaw_rad: float, down_pitch_rad: float) -> str:
    """Orthonormal xyaxes with local +X pointing downhill along yaw and +Z outward-up."""
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    cp, sp = math.cos(down_pitch_rad), math.sin(down_pitch_rad)
    ex = (cy * cp, sy * cp, -sp)
    ey = (-sy, cy, 0.0)
    return _fmt_vals(*ex, *ey)


def _write_xml(root: ET.Element, path: Path) -> None:
    ET.indent(root, space="  ")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")


def _add_visual_geom(parent: ET.Element, **kw: object) -> ET.Element:
    attrs = {k: str(v) for k, v in kw.items()}
    attrs.setdefault("contype", "0")
    attrs.setdefault("conaffinity", "0")
    return ET.SubElement(parent, "geom", attrs)


def build_booster_xml() -> Path:
    v = VEHICLE
    spawn_z = v.hover_catch_target_z_m - v.z_catch_point_m  # 48.45 m (pins on 110 m rails)

    root = ET.Element("mujoco", model="superheavy_v3_booster")
    wb = ET.SubElement(root, "worldbody")
    body = ET.SubElement(wb, "body", name="booster", pos=_fmt_vals(0.0, 0.0, spawn_z))
    ET.SubElement(body, "freejoint", name="booster_free")

    ET.SubElement(
        body,
        "inertial",
        pos=_fmt_vals(0.0, 0.0, v.dry_com_z_m),
        mass=f"{v.dry_mass_kg:.1f}",
        diaginertia="1.25e8 1.25e8 3.80e6",
    )

    ET.SubElement(
        body,
        "geom",
        name="booster_hull",
        type="cylinder",
        fromto=_fmt_vals(0.0, 0.0, 4.60, 0.0, 0.0, v.z_ch4_top_m),
        size=f"{v.radius_m:.4f}",
        material="steel_mat",
        condim="3",
        friction="0.6 0.02 0.02",
        contype="1",
        conaffinity="1",
    )
    ET.SubElement(
        body,
        "geom",
        name="aft_contact_env",
        type="cylinder",
        fromto=_fmt_vals(0.0, 0.0, v.z_nozzle_exit_m, 0.0, 0.0, 4.60),
        size=f"{v.radius_m:.4f}",
        rgba="0 0 0 0",
        condim="3",
        friction="0.8 0.02 0.02",
        contype="1",
        conaffinity="1",
    )

    # Dark recessed base dome above the exposed Raptor 3 powerheads
    _add_visual_geom(
        body, name="aft_bulkhead", type="cylinder",
        fromto="0.0 0.0 2.55 0.0 0.0 2.95", size="4.4600",
        rgba="0.08 0.09 0.10 1",
    )
    # Dark corrugated/ribbed aft manifold collar ring matching image_189bbe.png
    _add_visual_geom(
        body, name="aft_manifold_collar", type="cylinder",
        fromto="0.0 0.0 2.65 0.0 0.0 4.65", size="4.5600",
        material="aft_ring_mat",
    )
    for k, rz in enumerate((2.78, 3.38, 3.92, 4.54)):
        _add_visual_geom(
            body, name=f"aft_collar_flange_{k}", type="cylinder",
            fromto=_fmt_vals(0.0, 0.0, rz, 0.0, 0.0, rz + 0.11),
            size="4.6800", rgba="0.13 0.14 0.16 1",
        )
    # Vertical rib brackets around the lower rim of the aft collar (20 bays)
    for k in range(20):
        ang = math.radians(18.0 * k)
        rx, ry = 4.58 * math.cos(ang), 4.58 * math.sin(ang)
        _add_visual_geom(
            body, name=f"aft_collar_rib_{k:02d}", type="box",
            pos=_fmt_vals(rx, ry, 3.02), xyaxes=yaw_xyaxes(ang),
            size="0.12 0.06 0.34", rgba="0.22 0.24 0.27 1",
        )
    # Lower aerodynamic raceway blisters & tank bands
    for name, z0, z1, rad, rgba in (
        ("lox_common_dome_band", 40.0, 40.8, 4.52, "0.24 0.26 0.28 1"),
        ("lox_frost_band", 8.0, 34.0, 4.51, "0.88 0.90 0.92 0.18"),
        ("ch4_frost_band", 43.0, 58.0, 4.51, "0.88 0.90 0.92 0.14"),
    ):
        _add_visual_geom(
            body, name=name, type="cylinder",
            fromto=_fmt_vals(0.0, 0.0, z0, 0.0, 0.0, z1),
            size=f"{rad:.4f}", rgba=rgba,
        )
    for tag, sx in (("pos_x", 4.54), ("neg_x", -4.54)):
        _add_visual_geom(
            body, name=f"raceway_{tag}", type="box",
            pos=_fmt_vals(sx, 0.0, 32.0), size="0.16 0.42 27.35",
            rgba="0.18 0.19 0.21 1",
        )
        # Flared dark lower blister terminating right onto the aft collar
        _add_visual_geom(
            body, name=f"chine_blister_{tag}", type="box",
            pos=_fmt_vals(sx + (0.14 if sx > 0 else -0.14), 0.0, 10.6),
            size="0.30 0.62 6.0", rgba="0.21 0.22 0.24 1",
        )

    # Permanent open hot-stage truss interstage (69.0 -> 72.3 m)
    z_t0, z_t1 = v.z_ch4_top_m, v.z_truss_top_m
    r_truss = v.radius_m - 0.04
    _add_visual_geom(
        body, name="truss_base_ring", type="cylinder",
        fromto=_fmt_vals(0.0, 0.0, z_t0, 0.0, 0.0, z_t0 + 0.35),
        size=f"{v.radius_m + 0.05:.4f}", material="interstage_mat",
    )
    _add_visual_geom(
        body, name="truss_top_ring", type="cylinder",
        fromto=_fmt_vals(0.0, 0.0, z_t1 - 0.35, 0.0, 0.0, z_t1),
        size=f"{v.radius_m + 0.05:.4f}", material="interstage_mat",
    )
    n_bays = 16
    for k in range(n_bays):
        a0 = 2.0 * math.pi * k / n_bays
        a1 = 2.0 * math.pi * (k + 1) / n_bays
        x0, y0 = r_truss * math.cos(a0), r_truss * math.sin(a0)
        x1, y1 = r_truss * math.cos(a1), r_truss * math.sin(a1)
        _add_visual_geom(
            body, name=f"truss_diag_a_{k:02d}", type="capsule",
            fromto=_fmt_vals(x0, y0, z_t0 + 0.30, x1, y1, z_t1 - 0.30),
            size="0.1100", material="interstage_mat",
        )
        _add_visual_geom(
            body, name=f"truss_diag_b_{k:02d}", type="capsule",
            fromto=_fmt_vals(x1, y1, z_t0 + 0.30, x0, y0, z_t1 - 0.30),
            size="0.1100", material="interstage_mat",
        )

    # 3 fixed grid fins in V3 T-layout (0 deg rudder, 90/270 deg catch fins)
    fin_span, fin_chord, fin_thick = 4.80, 3.40, 0.65
    z_fin_vis = v.z_fin_m + 0.45
    for ang_deg in v.grid_fin_angles_deg:
        ang_rad = math.radians(ang_deg)
        ux, uy = math.cos(ang_rad), math.sin(ang_rad)
        r_mid = v.radius_m + 0.5 * fin_span
        px, py = r_mid * ux, r_mid * uy
        if abs(ux) > 0.5:
            sz = (0.5 * fin_span, 0.5 * fin_chord, 0.5 * fin_thick)
            rib_a = (0.5 * fin_span, 0.14, 0.5 * fin_thick + 0.04)
            rib_b = (0.14, 0.5 * fin_chord, 0.5 * fin_thick + 0.04)
        else:
            sz = (0.5 * fin_chord, 0.5 * fin_span, 0.5 * fin_thick)
            rib_a = (0.14, 0.5 * fin_span, 0.5 * fin_thick + 0.04)
            rib_b = (0.5 * fin_chord, 0.14, 0.5 * fin_thick + 0.04)
        tag = f"{int(round(ang_deg)):03d}"
        _add_visual_geom(
            body, name=f"grid_fin_{tag}", type="box", pos=_fmt_vals(px, py, z_fin_vis),
            size=_fmt_vals(*sz), material="fin_mat",
        )
        _add_visual_geom(
            body, name=f"grid_fin_rib_a_{tag}", type="box", pos=_fmt_vals(px, py, z_fin_vis),
            size=_fmt_vals(*rib_a), rgba="0.06 0.07 0.08 1",
        )
        _add_visual_geom(
            body, name=f"grid_fin_rib_b_{tag}", type="box", pos=_fmt_vals(px, py, z_fin_vis),
            size=_fmt_vals(*rib_b), rgba="0.06 0.07 0.08 1",
        )
        _add_visual_geom(
            body, name=f"grid_fin_root_{tag}", type="cylinder",
            fromto=_fmt_vals(
                (v.radius_m - 0.15) * ux, (v.radius_m - 0.15) * uy, z_fin_vis,
                (v.radius_m + 0.70) * ux, (v.radius_m + 0.70) * uy, z_fin_vis,
            ),
            size="0.6200", material="dark_steel_mat",
        )

    # Integrated catch hardpoints under 90/270 deg fin roots
    for side, y_sign in (("left", 1.0), ("right", -1.0)):
        ET.SubElement(
            body, "geom", name=f"catch_pin_{side}", type="capsule",
            fromto=_fmt_vals(0.0, y_sign * 4.30, v.z_catch_point_m, 0.0, y_sign * 6.75, v.z_catch_point_m),
            size=f"{v.catch_pin_radius_m:.4f}", material="dark_steel_mat",
            condim="6", friction="1.15 0.04 0.04", priority="1",
            solref="0.02 1.2", solimp="0.95 0.995 0.001",
            contype="1", conaffinity="1",
        )
        _add_visual_geom(
            body, name=f"catch_saddle_{side}", type="box",
            pos=_fmt_vals(0.0, y_sign * 4.78, 0.5 * (v.z_catch_point_m + z_fin_vis)),
            size="0.6200 0.5500 0.5000", material="dark_steel_mat",
        )

    ET.SubElement(
        body, "site", name="catch_pin_center",
        pos=_fmt_vals(0.0, 0.0, v.z_catch_point_m),
        size="0.5000", rgba="1 0.85 0.1 0.0",
    )

    # 33 contoured Raptor 3 bells (outer 20 fixed at z_exit=0.35 m; inner 13 TVC at z_exit=0.00 m)
    tvc_set = set(v.tvc_indices)
    c15_outer = set(v.cluster_15) - tvc_set
    for idx, (ex, ey) in enumerate(v.engine_xy_m):
        ang = math.atan2(ey, ex)
        tx, ty = -math.sin(ang), math.cos(ang)   # tangential unit vector for twin pipes
        rx, ry = math.cos(ang), math.sin(ang)    # radial outward unit vector
        z0 = 0.00 if idx in tvc_set else 0.35

        # Contoured matte gunmetal parabolic bell (4 stacked segments + throat + powerhead)
        bell_rgba = "0.21 0.22 0.24 1" if idx in tvc_set else "0.18 0.19 0.21 1"
        _add_visual_geom(
            body, name=f"raptor_bell_{idx:02d}", type="cylinder",
            fromto=_fmt_vals(ex, ey, z0, ex, ey, z0 + 0.42),
            size="0.6400", material="raptor_mat", rgba=bell_rgba,
        )
        _add_visual_geom(
            body, name=f"raptor_bell_mid_{idx:02d}", type="cylinder",
            fromto=_fmt_vals(ex, ey, z0 + 0.42, ex, ey, z0 + 0.86),
            size="0.5550", material="raptor_mat", rgba=bell_rgba,
        )
        _add_visual_geom(
            body, name=f"raptor_bell_hi_{idx:02d}", type="cylinder",
            fromto=_fmt_vals(ex, ey, z0 + 0.86, ex, ey, z0 + 1.24),
            size="0.4150", material="raptor_mat", rgba="0.16 0.17 0.19 1",
        )
        _add_visual_geom(
            body, name=f"raptor_throat_{idx:02d}", type="cylinder",
            fromto=_fmt_vals(ex, ey, z0 + 1.24, ex, ey, z0 + 1.62),
            size="0.2450", rgba="0.13 0.14 0.16 1",
        )
        _add_visual_geom(
            body, name=f"raptor_pwrhead_{idx:02d}", type="cylinder",
            fromto=_fmt_vals(ex, ey, z0 + 1.62, ex, ey, 2.75),
            size="0.3050", rgba="0.23 0.24 0.27 1",
        )
        _add_visual_geom(
            body, name=f"raptor_lip_ring_{idx:02d}", type="cylinder",
            fromto=_fmt_vals(ex, ey, z0, ex, ey, z0 + 0.055),
            size="0.6480", rgba="0.30 0.31 0.33 1",
        )
        # Signature Raptor 3 twin curved transfer/downcomer ear pipes
        for p_tag, p_sign in (("a", 1.0), ("b", -1.0)):
            px = ex + p_sign * 0.355 * tx + 0.08 * rx
            py = ey + p_sign * 0.355 * ty + 0.08 * ry
            _add_visual_geom(
                body, name=f"raptor_pipe_{idx:02d}_{p_tag}", type="capsule",
                fromto=_fmt_vals(
                    ex + p_sign * 0.38 * tx + 0.10 * rx, ey + p_sign * 0.38 * ty + 0.10 * ry, z0 + 1.18,
                    px, py, z0 + 1.98,
                ),
                size="0.0360", rgba="0.29 0.31 0.34 1",
            )
        # Subtle white serial stencil patch on outer ring bells (echoes 190/57/200 in photo)
        if idx >= 13:
            _add_visual_geom(
                body, name=f"raptor_stencil_{idx:02d}", type="box",
                pos=_fmt_vals(ex + 0.562 * rx, ey + 0.562 * ry, z0 + 0.66),
                xyaxes=yaw_xyaxes(ang), size="0.015 0.12 0.055",
                rgba="0.80 0.82 0.84 0.85",
            )
        # Gimbal collars strictly on inner 13 TVC engines (indices 0..12)
        if idx in tvc_set:
            _add_visual_geom(
                body, name=f"raptor_tvc_collar_{idx:02d}", type="cylinder",
                fromto=_fmt_vals(ex, ey, z0 + 1.72, ex, ey, z0 + 1.88),
                size="0.3550", rgba="0.58 0.44 0.28 1",
            )
        elif idx in c15_outer:
            # Subtle warm band at upper throat marking the 2 opposing outer cluster_15 bells
            _add_visual_geom(
                body, name=f"raptor_c15_ring_{idx:02d}", type="cylinder",
                fromto=_fmt_vals(ex, ey, z0 + 1.66, ex, ey, z0 + 1.76),
                size="0.3350", rgba="0.72 0.48 0.22 1",
            )

    for cname, cpos, ctgt, fovy, mode in (
        ("cam_chase", (64.0, 92.0, 38.0), (0.0, 0.0, 34.0), "48", "track"),
        ("cam_aft_engines", (12.8, -3.2, 0.8), (0.0, 0.0, 2.2), "34", None),
        ("cam_catch_fin_l", (-3.5, 10.2, 65.5), (0.0, 5.8, 61.5), "62", None),
        ("cam_rudder_fin", (10.8, 2.5, 65.0), (4.0, 0.0, 48.0), "64", None),
    ):
        attrs = dict(name=cname, pos=_fmt_vals(*cpos), xyaxes=look_at_xyaxes(cpos, ctgt), fovy=fovy)
        if mode:
            attrs["mode"] = mode
        ET.SubElement(body, "camera", attrs)

    out_path = OUT_DIR / "booster_v3.xml"
    _write_xml(root, out_path)
    return out_path


def build_tower_xml() -> Path:
    v = VEHICLE
    col_xy = TOWER_COL_XY_M
    col_r = 0.80
    base_top_z = 5.0
    tower_top_z = 148.0
    rail_top_z = v.tower_rail_top_z_m  # 110.0 m

    carriage_local_x = 8.40  # world x = -12.60 m (clears east columns at -14.0 m)
    arm_pivot_y = 0.5 * v.tower_rail_gap_m + 0.55  # 5.85 m
    rail_half_x = 14.5
    rail_center_x = 16.5  # world x in [-10.6, +18.4]
    rail_half_y = 0.55
    rail_half_z = 0.35

    root = ET.Element("mujoco", model="mechazilla_pad2")
    wb = ET.SubElement(root, "worldbody")
    tower = ET.SubElement(wb, "body", name="mechazilla_tower", pos=_fmt_vals(TOWER_X_M, 0.0, 0.0))

    # Concrete plinth foundation (16 m x 16 m x 5 m)
    ET.SubElement(
        tower, "geom", name="tower_foundation", type="box",
        pos=_fmt_vals(0.0, 0.0, 0.5 * base_top_z),
        size=_fmt_vals(TOWER_FOUND_HALF_M, TOWER_FOUND_HALF_M, 0.5 * base_top_z),
        material="concrete_mat", contype="1", conaffinity="1",
    )

    # Lower steel blast-shield cladding wrapping 0 -> 44 m (seen in image_189c05.png)
    for tag, px, py, hx, hy in (
        ("e", 6.10, 0.0, 0.25, 6.20),
        ("w", -6.10, 0.0, 0.25, 6.20),
        ("n", 0.0, 6.10, 6.20, 0.25),
        ("s", 0.0, -6.10, 6.20, 0.25),
    ):
        _add_visual_geom(
            tower, name=f"tower_armor_{tag}", type="box",
            pos=_fmt_vals(px, py, 24.5), size=_fmt_vals(hx, hy, 19.5),
            material="tower_armor_mat",
        )
    # Horizontal panel seams on lower armored base
    for k, sz in enumerate((14.0, 24.0, 34.0, 44.0)):
        _add_visual_geom(
            tower, name=f"tower_armor_band_{k}", type="box",
            pos=_fmt_vals(0.0, 0.0, sz), size="6.42 6.42 0.22",
            material="dark_steel_mat",
        )

    for tag, cx, cy in (
        ("fl", col_xy, col_xy),
        ("fr", col_xy, -col_xy),
        ("bl", -col_xy, col_xy),
        ("br", -col_xy, -col_xy),
    ):
        ET.SubElement(
            tower, "geom", name=f"tower_col_{tag}", type="cylinder",
            fromto=_fmt_vals(cx, cy, base_top_z, cx, cy, tower_top_z),
            size=f"{col_r:.4f}", material="tower_mat", contype="1", conaffinity="1",
        )

    # Open steel truss bays from 5.0 -> 145.0 m (visible above armored 44 m base)
    bay_edges = [base_top_z + 14.0 * i for i in range(11)]
    for i in range(10):
        z0, z1 = bay_edges[i], bay_edges[i + 1]
        faces = (
            ("e", (col_xy, -col_xy), (col_xy, col_xy)),
            ("w", (-col_xy, -col_xy), (-col_xy, col_xy)),
            ("n", (-col_xy, col_xy), (col_xy, col_xy)),
            ("s", (-col_xy, -col_xy), (col_xy, -col_xy)),
        )
        for fname, a, b in faces:
            _add_visual_geom(
                tower, name=f"tower_ring_{i:02d}_{fname}", type="capsule",
                fromto=_fmt_vals(a[0], a[1], z1, b[0], b[1], z1),
                size="0.3600", material="tower_mat",
            )
            _add_visual_geom(
                tower, name=f"tower_xb1_{i:02d}_{fname}", type="capsule",
                fromto=_fmt_vals(a[0], a[1], z0, b[0], b[1], z1),
                size="0.2500", material="tower_mat",
            )
            _add_visual_geom(
                tower, name=f"tower_xb2_{i:02d}_{fname}", type="capsule",
                fromto=_fmt_vals(b[0], b[1], z0, a[0], a[1], z1),
                size="0.2500", material="tower_mat",
            )

    # Rear elevator core & propellant riser pipes
    _add_visual_geom(
        tower, name="tower_elevator_shaft", type="box",
        pos=_fmt_vals(-col_xy - 1.35, 0.0, 74.0),
        size="1.15 2.40 69.0", material="dark_steel_mat",
    )
    for ry in (-3.6, -2.6, 2.6, 3.6):
        _add_visual_geom(
            tower, name=f"tower_riser_{'p' if ry > 0 else 'n'}_{abs(int(ry*10))}",
            type="cylinder", fromto=_fmt_vals(-col_xy + 1.0, ry, 5.0, -col_xy + 1.0, ry, 144.0),
            size="0.26", rgba="0.72 0.75 0.78 1",
        )

    # Crown pulley overhang housing, aviation beacons & lightning mast
    _add_visual_geom(
        tower, name="tower_crown_deck", type="box",
        pos="0.5 0.0 146.5", size="8.40 7.60 2.00", material="tower_mat",
    )
    _add_visual_geom(
        tower, name="tower_pulley_housing", type="box",
        pos="1.6 0.0 149.8", size="6.20 6.80 3.20", rgba="0.44 0.47 0.50 1",
    )
    for tag, bx, by in (("ne", 7.8, 7.2), ("se", 7.8, -7.2), ("nw", -6.8, 7.2), ("sw", -6.8, -7.2)):
        _add_visual_geom(
            tower, name=f"tower_beacon_{tag}", type="sphere",
            pos=_fmt_vals(bx, by, 153.2), size="0.40", rgba="1.0 0.16 0.12 1",
        )
    _add_visual_geom(
        tower, name="tower_lightning_mast", type="cylinder",
        fromto="0.0 0.0 153.0 0.0 0.0 160.0", size="0.16", material="steel_mat",
    )

    # East-face carriage rail guides + hoist cables (clear of armored base at +6.35)
    for tag, ry in (("l", col_xy), ("r", -col_xy)):
        _add_visual_geom(
            tower, name=f"carriage_guide_{tag}", type="box",
            pos=_fmt_vals(col_xy + 0.90, ry, 76.0),
            size="0.20 0.28 70.0", material="rail_mat",
        )
    for tag, cy in (("l", 5.8), ("r", -5.8)):
        _add_visual_geom(
            tower, name=f"hoist_cable_{tag}", type="cylinder",
            fromto=_fmt_vals(col_xy + 1.4, cy, rail_top_z + 1.0, col_xy + 1.4, cy, 148.2),
            size="0.08", rgba="0.15 0.16 0.18 1",
        )

    # Vertical translating carriage (qpos = 0 -> rail tops at exactly z = 110.0 m)
    carriage = ET.SubElement(
        tower, "body", name="carriage", pos=_fmt_vals(carriage_local_x, 0.0, rail_top_z)
    )
    ET.SubElement(
        carriage, "joint", name="carriage_slide", type="slide", axis="0 0 1",
        range="-90.0 25.0", damping="5.0e6", armature="5.0e4",
    )
    ET.SubElement(
        carriage, "inertial", pos="0.0 0.0 -2.5",
        mass="180000.0", diaginertia="2.4e6 1.8e6 3.2e6",
    )
    _add_visual_geom(
        carriage, name="carriage_frame", type="box",
        pos="0.0 0.0 -3.6", size="0.72 6.90 4.60", material="arm_mat",
    )

    # Dual hinged chopstick arms (EXACT physics geometry preserved)
    for side, y_sign, j_range in (("left", 1.0, "0.0 0.85"), ("right", -1.0, "-0.85 0.0")):
        arm = ET.SubElement(
            carriage, "body", name=f"arm_{side}", pos=_fmt_vals(0.0, y_sign * arm_pivot_y, 0.0)
        )
        ET.SubElement(
            arm, "joint", name=f"arm_{side}_hinge", type="hinge", axis="0 0 1",
            range=j_range, damping="1.5e7", armature="5.0e5",
        )
        ET.SubElement(
            arm, "inertial", pos=_fmt_vals(12.0, y_sign * 1.2, -2.5),
            mass="200000.0", diaginertia="1.5e6 2.5e7 2.6e7",
        )
        ET.SubElement(
            arm, "geom", name=f"arm_{side}_rail", type="box",
            pos=_fmt_vals(rail_center_x, 0.0, -rail_half_z),
            size=_fmt_vals(rail_half_x, rail_half_y, rail_half_z),
            material="rail_mat", condim="6", friction="1.15 0.04 0.04",
            priority="1", solref="0.02 1.2", solimp="0.95 0.995 0.001",
            contype="1", conaffinity="1",
        )
        y_out_in = y_sign * 1.05
        y_out_far = y_sign * 3.55
        _add_visual_geom(
            arm, name=f"arm_{side}_top_chord", type="capsule",
            fromto=_fmt_vals(1.2, y_out_in, -0.45, 30.8, y_out_in, -0.45),
            size="0.35", material="arm_mat",
        )
        _add_visual_geom(
            arm, name=f"arm_{side}_bot_chord", type="capsule",
            fromto=_fmt_vals(1.2, y_out_far, -6.30, 30.8, y_out_far, -3.50),
            size="0.35", material="arm_mat",
        )
        _add_visual_geom(
            arm, name=f"arm_{side}_back_chord", type="capsule",
            fromto=_fmt_vals(1.2, y_out_far, -0.45, 30.8, y_out_far, -0.45),
            size="0.31", material="arm_mat",
        )
        for seg in range(5):
            x0 = 1.2 + seg * 5.92
            x1 = x0 + 5.92
            zb0 = -6.30 + seg * 0.56
            _add_visual_geom(
                arm, name=f"arm_{side}_post_{seg}", type="capsule",
                fromto=_fmt_vals(x0, y_out_far, zb0, x0, y_out_in, -0.45),
                size="0.21", material="arm_mat",
            )
            _add_visual_geom(
                arm, name=f"arm_{side}_diag_{seg}", type="capsule",
                fromto=_fmt_vals(x0, y_out_far, zb0, x1, y_out_in, -0.45),
                size="0.19", material="arm_mat",
            )
        _add_visual_geom(
            arm, name=f"arm_{side}_tip_cap", type="capsule",
            fromto=_fmt_vals(30.8, y_out_far, -3.50, 30.8, y_out_in, -0.45),
            size="0.23", material="arm_mat",
        )
        _add_visual_geom(
            arm, name=f"arm_{side}_skid_vis", type="box",
            pos=_fmt_vals(rail_center_x, -y_sign * 0.56, -0.25),
            size=_fmt_vals(rail_half_x - 0.1, 0.04, 0.12),
            rgba="0.96 0.72 0.12 1",
        )

    act = ET.SubElement(root, "actuator")
    ET.SubElement(
        act, "position", name="carriage_act", joint="carriage_slide",
        kp="2.0e8", kv="3.0e7", ctrlrange="-90.0 25.0", forcerange="-3.0e7 3.0e7",
    )
    ET.SubElement(
        act, "position", name="arm_left_act", joint="arm_left_hinge",
        kp="1.0e8", kv="1.6e8", ctrlrange="0.0 0.85", forcerange="-1.5e8 1.5e8",
    )
    ET.SubElement(
        act, "position", name="arm_right_act", joint="arm_right_hinge",
        kp="1.0e8", kv="1.6e8", ctrlrange="-0.85 0.0", forcerange="-1.5e8 1.5e8",
    )

    out_path = OUT_DIR / "tower_pad2.xml"
    _write_xml(root, out_path)
    return out_path


def _build_pad2_compound(wb: ET.Element) -> None:
    """Build real linear Starbase Pad 2 flame trench, buttress mount, yard, road & marsh."""
    # Main pale concrete apron (x in [-158, +62], y in [-58, +58], top z = 0.25 m)
    _add_visual_geom(
        wb, name="pad2_apron_main", type="box", pos="-48.0 0.0 0.125",
        size="110.0 58.0 0.125", material="concrete_mat",
    )
    # Concrete expansion-joint lines subtly etched across apron around the mount
    for x_seam in (-34.0, -14.0, 18.0, 38.0):
        _add_visual_geom(
            wb, name=f"pad2_seam_x_{int(x_seam + 200)}", type="box",
            pos=_fmt_vals(x_seam, 0.0, 0.258), size="0.07 56.0 0.008",
            rgba="0.50 0.49 0.46 0.65",
        )
    for y_seam in (-36.0, -16.0, 16.0, 36.0):
        _add_visual_geom(
            wb, name=f"pad2_seam_y_{int(y_seam + 200)}", type="box",
            pos=_fmt_vals(-48.0, y_seam, 0.258), size="108.0 0.07 0.008",
            rgba="0.50 0.49 0.46 0.65",
        )

    # --- Linear 2-way N-S (+/-Y) Flame Trench & Concrete Bastion Mount ---
    # Dark refractory floor inside the linear trench channel (y in [-34, +34])
    _add_visual_geom(
        wb, name="pad2_trench_floor", type="box", pos="0.0 0.0 0.30",
        size=_fmt_vals(TRENCH_HALF_W_X_M, 34.0, 0.06), material="refract_mat",
    )

    # Dual-slope dark water-cooled steel flame diverter (apex y=0, z=8.4 -> toe y=+/-24.5, z=0.45)
    dz = DIVERTER_APEX_Z_M - DIVERTER_TOE_Z_M
    ramp_len = math.hypot(DIVERTER_TOE_Y_M, dz)
    pitch = math.atan2(dz, DIVERTER_TOE_Y_M)
    hz_plate = 0.40
    for tag, y_sign, yaw in (("n", 1.0, 0.5 * math.pi), ("s", -1.0, -0.5 * math.pi)):
        ez_y = y_sign * math.sin(pitch)
        ez_z = math.cos(pitch)
        cy = y_sign * 0.5 * DIVERTER_TOE_Y_M - hz_plate * ez_y
        cz = 0.5 * (DIVERTER_APEX_Z_M + DIVERTER_TOE_Z_M) - hz_plate * ez_z
        _add_visual_geom(
            wb, name=f"pad2_diverter_{tag}", type="box",
            pos=_fmt_vals(0.0, cy, cz), xyaxes=slope_xyaxes(yaw, pitch),
            size=_fmt_vals(0.5 * ramp_len, TRENCH_HALF_W_X_M - 0.12, hz_plate),
            material="diverter_steel_mat",
        )
        # Subtle water-cooled longitudinal steel ribs on ramp surface
        for r_idx, rx in enumerate((-4.0, -1.4, 1.4, 4.0)):
            _add_visual_geom(
                wb, name=f"pad2_diverter_rib_{tag}_{r_idx}", type="box",
                pos=_fmt_vals(rx, cy + (hz_plate + 0.06) * ez_y, cz + (hz_plate + 0.06) * ez_z),
                xyaxes=slope_xyaxes(yaw, pitch),
                size=_fmt_vals(0.5 * ramp_len - 0.6, 0.18, 0.07),
                rgba="0.16 0.17 0.19 1",
            )
    # Central steel apex crest bar sealing the N/S diverter junction
    _add_visual_geom(
        wb, name="pad2_diverter_apex", type="box",
        pos=_fmt_vals(0.0, 0.0, DIVERTER_APEX_Z_M - 0.45),
        size=_fmt_vals(TRENCH_HALF_W_X_M - 0.10, 0.85, 0.52),
        material="diverter_steel_mat",
    )

    # Dark charcoal blast-shield steel liners inside the +/-X canyon walls
    for tag, sx in (("w", -TRENCH_HALF_W_X_M + 0.12), ("e", TRENCH_HALF_W_X_M - 0.12)):
        _add_visual_geom(
            wb, name=f"pad2_trench_liner_{tag}", type="box",
            pos=_fmt_vals(sx, 0.0, 7.6), size="0.16 14.5 7.35",
            material="dark_steel_mat",
        )

    # Massive pale blue-grey concrete bastion core walls (west facing tower, east away from tower)
    core_w_x0, core_w_x1 = WEST_WALL_X_OUT_M, -TRENCH_HALF_W_X_M
    core_e_x0, core_e_x1 = TRENCH_HALF_W_X_M, EAST_WALL_X_OUT_M
    ET.SubElement(
        wb, "geom", name="pad2_bastion_w", type="box",
        pos=_fmt_vals(0.5 * (core_w_x0 + core_w_x1), 0.0, 0.5 * MOUNT_DECK_TOP_Z_M),
        size=_fmt_vals(0.5 * (core_w_x1 - core_w_x0), MOUNT_CORE_HALF_Y_M, 0.5 * MOUNT_DECK_TOP_Z_M),
        material="mount_concrete_mat", contype="1", conaffinity="1",
    )
    ET.SubElement(
        wb, "geom", name="pad2_bastion_e", type="box",
        pos=_fmt_vals(0.5 * (core_e_x0 + core_e_x1), 0.0, 0.5 * MOUNT_DECK_TOP_Z_M),
        size=_fmt_vals(0.5 * (core_e_x1 - core_e_x0), MOUNT_CORE_HALF_Y_M, 0.5 * MOUNT_DECK_TOP_Z_M),
        material="mount_concrete_mat", contype="1", conaffinity="1",
    )
    # Sloped outer concrete buttress on the east face (iconic trapezoid profile in image_189bbe.png)
    b_dx, b_dz = 5.80, MOUNT_DECK_TOP_Z_M - 0.25
    b_len = math.hypot(b_dx, b_dz)
    b_pitch = math.atan2(b_dz, b_dx)
    b_hz = 1.60
    _add_visual_geom(
        wb, name="pad2_buttress_e_slope", type="box",
        pos=_fmt_vals(
            EAST_WALL_X_OUT_M + 0.5 * b_dx - b_hz * math.sin(b_pitch),
            0.0,
            0.25 + 0.5 * b_dz - b_hz * math.cos(b_pitch),
        ),
        xyaxes=slope_xyaxes(0.0, b_pitch),
        size=_fmt_vals(0.5 * b_len, 9.20, b_hz),
        material="mount_concrete_mat",
    )
    # Tapered precast parapet turrets crowning both bastion sides (matches photo skyline)
    for tag, px in (("w", -8.2), ("e", 8.2)):
        _add_visual_geom(
            wb, name=f"pad2_parapet_{tag}", type="box",
            pos=_fmt_vals(px, 0.0, MOUNT_DECK_TOP_Z_M + 1.55),
            size="2.00 8.60 1.55", material="mount_concrete_mat",
        )
    # Tower-side concrete utility lip & service recess right along west bastion face
    _add_visual_geom(
        wb, name="pad2_west_service_skirt", type="box",
        pos="-10.90 0.0 2.15", size="0.85 9.80 1.90",
        material="blast_concrete_mat",
    )

    # Tapered linear concrete trench wing walls running y = +/-11.5 -> +/-30.0 m (solid stepped + cap)
    wing_len = WING_END_Y_M - MOUNT_CORE_HALF_Y_M
    n_slices = 4
    w_pitch = math.atan2(MOUNT_DECK_TOP_Z_M - 1.80, wing_len)
    w_cap_len = math.hypot(wing_len, MOUNT_DECK_TOP_Z_M - 1.80)
    for side_tag, x_mid, half_x in (("w", -8.20, 2.00), ("e", 8.20, 2.00)):
        for end_tag, y_sign, yaw in (("n", 1.0, 0.5 * math.pi), ("s", -1.0, -0.5 * math.pi)):
            for s_idx in range(n_slices):
                f0 = s_idx / n_slices
                f1 = (s_idx + 1) / n_slices
                fm = 0.5 * (f0 + f1)
                sy = y_sign * (MOUNT_CORE_HALF_Y_M + fm * wing_len)
                top_z = MOUNT_DECK_TOP_Z_M - f1 * (MOUNT_DECK_TOP_Z_M - 1.80)
                top_z = max(top_z, 1.80)
                _add_visual_geom(
                    wb, name=f"pad2_wing_fill_{side_tag}_{end_tag}_{s_idx}", type="box",
                    pos=_fmt_vals(x_mid, sy, 0.25 + 0.5 * (top_z - 0.25)),
                    size=_fmt_vals(half_x, 0.52 * (wing_len / n_slices), 0.5 * (top_z - 0.25)),
                    material="mount_concrete_mat",
                )
            # Clean sloped coping slab along diagonal crest of each wing wall
            ez_y = y_sign * math.sin(w_pitch)
            ez_z = math.cos(w_pitch)
            cy = y_sign * (MOUNT_CORE_HALF_Y_M + 0.5 * wing_len) - 0.55 * ez_y
            cz = 0.5 * (MOUNT_DECK_TOP_Z_M + 1.80) - 0.55 * ez_z
            _add_visual_geom(
                wb, name=f"pad2_wing_cap_{side_tag}_{end_tag}", type="box",
                pos=_fmt_vals(x_mid, cy, cz), xyaxes=slope_xyaxes(yaw, w_pitch),
                size=_fmt_vals(0.5 * w_cap_len, half_x + 0.08, 0.55),
                material="mount_concrete_mat",
            )

    # Low concrete safety curb/wall at bottom ends of trench exit ramp
    for end_tag, ey in (("n", 33.8), ("s", -33.8)):
        _add_visual_geom(
            wb, name=f"pad2_trench_lip_{end_tag}", type="box",
            pos=_fmt_vals(0.0, ey, 0.45), size=_fmt_vals(TRENCH_HALF_W_X_M + 3.8, 0.45, 0.20),
            material="blast_concrete_mat",
        )

    # Elevated launch mount deck bridging the trench with open 10.8 x 10.8 m central aperture
    deck_hz = 1.00  # slab spans z = [14.5, 16.5]
    deck_zc = MOUNT_DECK_TOP_Z_M - deck_hz
    for name, dx, dy, hx, hy in (
        ("pad2_deck_n", 0.0, 8.45, 6.20, 3.05),
        ("pad2_deck_s", 0.0, -8.45, 6.20, 3.05),
        ("pad2_deck_e", 5.80, 0.0, 0.40, 5.40),
        ("pad2_deck_w", -5.80, 0.0, 0.40, 5.40),
    ):
        ET.SubElement(
            wb, "geom", name=name, type="box", pos=_fmt_vals(dx, dy, deck_zc),
            size=_fmt_vals(hx, hy, deck_hz), material="mount_concrete_mat",
            contype="1", conaffinity="1",
        )

    # Circular dark steel launch stool ring + 20 hold-down clamp pedestals around exhaust slot
    r_stool = 5.42
    for k in range(20):
        ang = 2.0 * math.pi * k / 20.0
        cx, cy = r_stool * math.cos(ang), r_stool * math.sin(ang)
        _add_visual_geom(
            wb, name=f"pad2_stool_seg_{k:02d}", type="box",
            pos=_fmt_vals(cx, cy, MOUNT_DECK_TOP_Z_M + 0.72),
            xyaxes=yaw_xyaxes(ang), size="0.46 0.92 0.72",
            material="dark_steel_mat",
        )
        _add_visual_geom(
            wb, name=f"pad2_clamp_{k:02d}", type="box",
            pos=_fmt_vals((r_stool - 0.35) * math.cos(ang), (r_stool - 0.35) * math.sin(ang), MOUNT_DECK_TOP_Z_M + 1.55),
            xyaxes=yaw_xyaxes(ang), size="0.42 0.28 0.32",
            rgba="0.34 0.36 0.40 1",
        )

    # Dark circular booster transport ring stand sitting beside tower & mount (in photo!)
    r_stand = 4.95
    for k in range(16):
        ang = 2.0 * math.pi * k / 16.0
        _add_visual_geom(
            wb, name=f"pad2_ring_stand_{k:02d}", type="box",
            pos=_fmt_vals(-19.5 + r_stand * math.cos(ang), 18.8 + r_stand * math.sin(ang), 1.45),
            xyaxes=yaw_xyaxes(ang), size="0.46 1.02 0.65",
            material="dark_steel_mat",
        )
    for k in range(6):
        ang = 2.0 * math.pi * k / 6.0
        _add_visual_geom(
            wb, name=f"pad2_ring_leg_{k}", type="cylinder",
            fromto=_fmt_vals(
                -19.5 + r_stand * math.cos(ang), 18.8 + r_stand * math.sin(ang), 0.25,
                -19.5 + r_stand * math.cos(ang), 18.8 + r_stand * math.sin(ang), 1.05,
            ),
            size="0.32", material="dark_steel_mat",
        )

    # Small orange-red circular test stand ring on the left open apron (visible in image_189c05.png)
    for k in range(12):
        a0 = 2.0 * math.pi * k / 12.0
        a1 = 2.0 * math.pi * (k + 1) / 12.0
        _add_visual_geom(
            wb, name=f"pad2_red_ring_{k:02d}", type="capsule",
            fromto=_fmt_vals(
                28.0 + 3.2 * math.cos(a0), 6.0 + 3.2 * math.sin(a0), 0.95,
                28.0 + 3.2 * math.cos(a1), 6.0 + 3.2 * math.sin(a1), 0.95,
            ),
            size="0.22", rgba="0.72 0.23 0.16 1",
        )

    # Perimeter dark concrete blast wall along the road edge + tower yard divider wall
    _add_visual_geom(
        wb, name="pad2_road_blast_wall", type="box", pos="-86.0 -56.5 2.75",
        size="66.0 0.70 2.50", material="dark_concrete_mat",
    )
    _add_visual_geom(
        wb, name="pad2_road_wall_wing", type="box", pos="-14.5 -52.5 2.75",
        xyaxes=yaw_xyaxes(math.radians(-28.0)), size="7.2 0.70 2.50",
        material="dark_concrete_mat",
    )
    _add_visual_geom(
        wb, name="pad2_yard_divider_wall", type="box", pos="-46.0 12.0 3.40",
        size="0.70 40.0 3.15", material="blast_concrete_mat",
    )

    # --- Tank farm & open-frame steel vaporizer/pipe racks (-X past tower) ---
    # 2 tall white vertical subcooler tanks right beside dividing wall (seen in image_189c05.png)
    for idx, ty in enumerate((20.0, 31.0)):
        _add_visual_geom(
            wb, name=f"pad2_subcooler_{idx}", type="cylinder",
            fromto=_fmt_vals(-54.0, ty, 0.25, -54.0, ty, 16.5),
            size="2.75", material="tank_white_mat",
        )

    # Open-frame dark steel pipe/vaporizer rack lattice (columns + tiers + header beams)
    xs_rack = (-84.0, -76.0, -68.0, -60.0)
    ys_rack = (-14.0, -6.0, 2.0, 10.0)
    for ix, rx in enumerate(xs_rack):
        for iy, ry in enumerate(ys_rack):
            _add_visual_geom(
                wb, name=f"pad2_rack_col_{ix}_{iy}", type="cylinder",
                fromto=_fmt_vals(rx, ry, 0.25, rx, ry, 10.5),
                size="0.22", material="dark_steel_mat",
            )
    for tz in (3.6, 7.0, 10.4):
        for iy, ry in enumerate(ys_rack):
            _add_visual_geom(
                wb, name=f"pad2_rack_bx_{iy}_{int(tz)}", type="box",
                pos=_fmt_vals(-72.0, ry, tz), size="12.2 0.18 0.20",
                material="dark_steel_mat",
            )
        for ix, rx in enumerate(xs_rack):
            _add_visual_geom(
                wb, name=f"pad2_rack_by_{ix}_{int(tz)}", type="box",
                pos=_fmt_vals(rx, -2.0, tz), size="0.18 12.2 0.20",
                material="dark_steel_mat",
            )
    # Process header pipes running along top tier of steel rack
    for p_idx, py in enumerate((-10.5, -6.0, -1.5, 4.5)):
        _add_visual_geom(
            wb, name=f"pad2_rack_pipe_{p_idx}", type="cylinder",
            fromto=_fmt_vals(-84.0, py, 7.45, -60.0, py, 7.45),
            size="0.32", rgba="0.62 0.65 0.68 1",
        )

    # White horizontal cryo tank rows (local cylinder Z -> world +X)
    htank_x_xy = "0.0000 0.0000 -1.0000 0.0000 1.0000 0.0000"
    _add_visual_geom(
        wb, name="pad2_htank_a_pad", type="box", pos="-88.0 32.0 0.35",
        size="19.0 16.5 0.12", rgba="0.52 0.51 0.49 1",
    )
    for i in range(6):
        ty = 20.0 + i * 4.8
        _add_visual_geom(
            wb, name=f"pad2_htank_a_{i}", type="cylinder",
            pos=_fmt_vals(-88.0, ty, 2.65), xyaxes=htank_x_xy,
            size="1.95 16.0", material="tank_white_mat",
        )

    _add_visual_geom(
        wb, name="pad2_htank_b_pad", type="box", pos="-132.0 31.0 0.35",
        size="19.0 21.0 0.12", rgba="0.52 0.51 0.49 1",
    )
    for i in range(8):
        ty = 14.0 + i * 4.8
        _add_visual_geom(
            wb, name=f"pad2_htank_b_{i}", type="cylinder",
            pos=_fmt_vals(-132.0, ty, 2.65), xyaxes=htank_x_xy,
            size="1.95 16.0", material="tank_white_mat",
        )

    # Dark GSE equipment sheds & cream control building on far west edge
    _add_visual_geom(
        wb, name="pad2_shed_dark", type="box", pos="-132.0 -26.0 3.75",
        size="11.0 12.0 3.50", rgba="0.21 0.22 0.24 1",
    )
    _add_visual_geom(
        wb, name="pad2_bldg_main", type="box", pos="-104.0 -28.0 4.50",
        size="10.0 11.0 4.25", rgba="0.72 0.68 0.60 1",
    )

    # Small apron props for 1:1 scale (dark containers & service trailers)
    for idx, (px, py, sx, sy, sz, rgba) in enumerate((
        (-36.0, -45.0, 2.2, 5.8, 1.5, "0.86 0.87 0.89 1"),
        (-42.0, -42.0, 1.8, 4.2, 1.5, "0.20 0.21 0.23 1"),
        (-38.0, 44.0, 1.8, 4.8, 1.5, "0.86 0.87 0.89 1"),
        (-102.0, -48.0, 2.4, 5.0, 1.6, "0.19 0.20 0.22 1"),
    )):
        _add_visual_geom(
            wb, name=f"pad2_prop_{idx}", type="box",
            pos=_fmt_vals(px, py, 0.25 + sz), size=_fmt_vals(sx, sy, sz), rgba=rgba,
        )

    # Straight coastal highway behind the pad (y = -72 m, runs +/-X cleanly past divert pad)
    _add_visual_geom(
        wb, name="pad2_road_main", type="box", pos="0.0 -72.0 0.14",
        size="1200.0 8.5 0.14", material="asphalt_mat",
    )
    _add_visual_geom(
        wb, name="pad2_road_shoulder_n", type="box", pos="0.0 -62.5 0.08",
        size="1200.0 1.6 0.08", rgba="0.62 0.59 0.50 1",
    )
    # Row of parked vehicles along shoulder for scale (seen in image_189c05.png)
    for i in range(14):
        cx = -150.0 + i * 24.0
        _add_visual_geom(
            wb, name=f"pad2_car_{i:02d}", type="box",
            pos=_fmt_vals(cx, -62.2, 1.05), size="2.4 1.1 0.82",
            rgba="0.86 0.87 0.88 1" if i % 2 == 0 else "0.24 0.26 0.29 1",
        )

    # Coastal salt flats & shallow lagoon bands behind the highway (matches photo landscape!)
    for idx, (lx, ly, sx, sy) in enumerate((
        (60.0, -142.0, 680.0, 24.0),
        (-120.0, -238.0, 740.0, 34.0),
        (140.0, -390.0, 920.0, 58.0),
        (-240.0, -680.0, 1150.0, 120.0),
        (260.0, 88.0, 95.0, 64.0),
    )):
        _add_visual_geom(
            wb, name=f"pad2_lagoon_band_{idx}", type="box",
            pos=_fmt_vals(lx, ly, 0.05), size=_fmt_vals(sx, sy, 0.04),
            material="salt_water_mat",
        )
    # Low pale sand ridges between marsh channels
    for idx, (rx, ry, sx, sy) in enumerate((
        (20.0, -108.0, 750.0, 14.0),
        (-40.0, -190.0, 780.0, 18.0),
        (80.0, -305.0, 860.0, 28.0),
    )):
        _add_visual_geom(
            wb, name=f"pad2_sand_flat_{idx}", type="box",
            pos=_fmt_vals(rx, ry, 0.03), size=_fmt_vals(sx, sy, 0.025),
            rgba="0.60 0.58 0.50 1",
        )


def build_world_xml() -> Path:
    v = VEHICLE
    root = ET.Element("mujoco", model="spcx_starship_v3_world")

    ET.SubElement(root, "compiler", angle="radian", coordinate="local", inertiafromgeom="auto")
    ET.SubElement(root, "option", timestep="0.002", integrator="implicitfast", gravity=f"0 0 -{G0:.5f}")
    ET.SubElement(root, "statistic", extent="185.0", center="-22.0 0.0 64.0")

    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", offwidth="1920", offheight="1080")
    ET.SubElement(vis, "quality", shadowsize="4096", offsamples="4")
    ET.SubElement(vis, "map", znear="0.005", zfar="3200.0", shadowclip="2.5")
    ET.SubElement(
        vis, "headlight",
        ambient="0.32 0.34 0.37", diffuse="0.28 0.28 0.28", specular="0.10 0.10 0.10",
    )

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset, "texture", name="starbase_sky", type="skybox", builtin="gradient",
        rgb1="0.54 0.58 0.63", rgb2="0.82 0.84 0.86", width="512", height="512",
    )
    ET.SubElement(
        asset, "texture", name="coastal_ground", type="2d", builtin="checker",
        rgb1="0.52 0.51 0.44", rgb2="0.49 0.48 0.41", width="512", height="512",
    )
    ET.SubElement(
        asset, "material", name="ground_mat", texture="coastal_ground",
        texuniform="true", texrepeat="0.006 0.006",
        specular="0.02", shininess="0.06", reflectance="0.00",
    )
    for name, attrs in (
        ("steel_mat", dict(rgba="0.72 0.72 0.69 1", specular="0.78", shininess="0.82", reflectance="0.22")),
        ("dark_steel_mat", dict(rgba="0.18 0.19 0.21 1", specular="0.45", shininess="0.50")),
        ("aft_ring_mat", dict(rgba="0.15 0.16 0.18 1", specular="0.42", shininess="0.48")),
        ("raptor_mat", dict(rgba="0.19 0.20 0.22 1", specular="0.50", shininess="0.58")),
        ("diverter_steel_mat", dict(rgba="0.24 0.25 0.27 1", specular="0.52", shininess="0.58")),
        ("interstage_mat", dict(rgba="0.28 0.30 0.32 1", specular="0.45", shininess="0.45")),
        ("fin_mat", dict(rgba="0.13 0.14 0.16 1", specular="0.38", shininess="0.44")),
        ("tower_mat", dict(rgba="0.34 0.36 0.39 1", specular="0.42", shininess="0.42")),
        ("tower_armor_mat", dict(rgba="0.26 0.28 0.31 1", specular="0.32", shininess="0.35")),
        ("arm_mat", dict(rgba="0.20 0.22 0.25 1", specular="0.52", shininess="0.55")),
        ("rail_mat", dict(rgba="0.84 0.49 0.14 1", specular="0.38", shininess="0.35")),
        ("concrete_mat", dict(rgba="0.69 0.68 0.65 1", specular="0.06", shininess="0.12")),
        ("mount_concrete_mat", dict(rgba="0.59 0.63 0.67 1", specular="0.08", shininess="0.14")),
        ("blast_concrete_mat", dict(rgba="0.53 0.54 0.52 1", specular="0.06", shininess="0.12")),
        ("dark_concrete_mat", dict(rgba="0.28 0.29 0.30 1", specular="0.06", shininess="0.10")),
        ("refract_mat", dict(rgba="0.22 0.21 0.20 1", specular="0.08", shininess="0.10")),
        ("asphalt_mat", dict(rgba="0.25 0.25 0.26 1", specular="0.06", shininess="0.10")),
        ("water_mat", dict(rgba="0.19 0.37 0.48 1", specular="0.55", shininess="0.68", reflectance="0.18")),
        ("salt_water_mat", dict(rgba="0.58 0.62 0.64 1", specular="0.42", shininess="0.58", reflectance="0.14")),
        ("tank_white_mat", dict(rgba="0.90 0.90 0.89 1", specular="0.24", shininess="0.30")),
    ):
        ET.SubElement(asset, "material", name=name, **attrs)

    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(
        wb, "light", name="sun", directional="true",
        pos="220 260 360", dir="-0.45 -0.52 -0.73",
        diffuse="0.92 0.89 0.85", specular="0.40 0.40 0.39", castshadow="true",
    )
    ET.SubElement(
        wb, "light", name="fill", directional="true",
        pos="-200 -220 180", dir="0.55 0.48 -0.68",
        diffuse="0.30 0.33 0.36", specular="0.0 0.0 0.0", castshadow="false",
    )

    ET.SubElement(
        wb, "geom", name="ground", type="plane", size="120000 120000 1.0",
        material="ground_mat", condim="3", friction="0.9 0.01 0.005",
        contype="1", conaffinity="1",
    )
    # Coastal beach & Gulf positioned clear of divert pad (x=360, r=45 -> east edge 405 m)
    _add_visual_geom(
        wb, name="coastal_beach", type="box", pos="540.0 0.0 0.05",
        size="80.0 40000.0 0.05", rgba="0.68 0.63 0.52 1",
    )
    _add_visual_geom(
        wb, name="gulf_water", type="box", pos="40620.0 0.0 0.02",
        size="40000.0 100000.0 0.02", material="water_mat",
    )

    _build_pad2_compound(wb)

    # Divert contingency pad marker (unchanged)
    dx, dy = v.divert_pad_xy_m
    _add_visual_geom(
        wb, name="divert_pad_outer", type="cylinder", pos=_fmt_vals(dx, dy, 0.08),
        size="45.0 0.08", rgba="0.34 0.36 0.38 1",
    )
    _add_visual_geom(
        wb, name="divert_pad_ring", type="cylinder", pos=_fmt_vals(dx, dy, 0.18),
        size="28.0 0.02", rgba="0.88 0.35 0.12 1",
    )
    _add_visual_geom(
        wb, name="divert_pad_bullseye", type="cylinder", pos=_fmt_vals(dx, dy, 0.21),
        size="8.0 0.02", rgba="0.95 0.78 0.12 1",
    )

    # Cameras matched to image_189c05.png (wide aerial) & trench inspection
    for name, cpos, ctgt, fovy in (
        ("cam_pad_wide", (62.0, 188.0, 96.0), (-24.0, 0.0, 68.0), "48"),
        ("cam_pad2_trench", (32.0, 56.0, 24.0), (-2.0, 0.0, 10.0), "48"),
        ("cam_pad2_overhead", (-28.0, 45.0, 240.0), (-28.0, 0.0, 0.0), "54"),
        ("cam_catch_zone", (36.0, 48.0, 108.0), (-2.0, 0.0, 110.0), "44"),
        ("cam_pad_tele", (320.0, 480.0, 18.0), (0.0, 0.0, 75.0), "22"),
    ):
        ET.SubElement(
            wb, "camera", name=name, pos=_fmt_vals(*cpos),
            xyaxes=look_at_xyaxes(cpos, ctgt), fovy=fovy,
        )

    ET.SubElement(root, "include", file="tower_pad2.xml")
    ET.SubElement(root, "include", file="booster_v3.xml")

    out_path = OUT_DIR / "world_v3.xml"
    _write_xml(root, out_path)
    return out_path


def build_all() -> tuple[Path, Path, Path]:
    return (build_booster_xml(), build_tower_xml(), build_world_xml())



# === OFF-COMPOUND STRIP & SATELLITE GROUND OVERLAY ===
import math as _oc_math
import re as _oc_re
import struct as _sat_struct
import xml.etree.ElementTree as _sat_ET
from pathlib import Path as _sat_Path

SAT_SPAN_X_M = 40000.0    # 10x scale-up from 1:10 world_catch.xml (4,000 m -> 40,000 m)
SAT_OFFSET_X_M = 0.0
SAT_OFFSET_Y_M = 0.0
SAT_YAW_DEG = 0.0
SAT_TEXREPEAT = "1 1"

_KEEP_COMPOUND_TOKENS = {
    "wall", "blast", "wing", "bastion", "mount", "trench", "diverter", "pier", "deck",
}
_OFF_COMPOUND_TOKENS = {
    "road", "highway", "hwy", "shoulder", "street", "avenue", "lane",
    "car", "cars", "truck", "trucks", "vehicle", "vehicles", "traffic",
    "parking", "lot", "guardrail", "curb",
    "water", "gulf", "ocean", "sea", "beach", "coast", "coastal",
    "lagoon", "sand", "saltflat", "saltflats", "dune", "dunes",
    "marsh", "mudflat", "horizon", "river", "canal", "channel",
    "pond", "bay", "surf", "foam", "wave", "waves", "shore", "shoreline",
}
_FORCE_DROP_WORLD_GEOMS = {"coastal_beach", "gulf_water"}
_FAR_DIST_M = 250.0
_FAR_SIZE_M = 250.0


def _is_visual_only_elem(elem) -> bool:
    return elem.attrib.get("contype") == "0" and elem.attrib.get("conaffinity") == "0"


def _is_off_compound_geom(elem) -> bool:
    name = elem.attrib.get("name", "")
    n = name.lower()
    if (
        n in ("ground", "sat_overlay")
        or n.startswith(("tower_", "booster_", "chopstick", "arm_"))
    ):
        return False
    if n.startswith("sat_skirt_"):
        return True
    if not _is_visual_only_elem(elem):
        return False
    if n in _FORCE_DROP_WORLD_GEOMS:
        return True
    toks = set(_oc_re.findall(r"[a-z]+", n))
    if toks & _KEEP_COMPOUND_TOKENS:
        return False
    if toks & _OFF_COMPOUND_TOKENS:
        return True
    pos_vals = [float(v) for v in elem.attrib.get("pos", "0 0 0").split()]
    if len(pos_vals) >= 2 and _oc_math.hypot(pos_vals[0], pos_vals[1]) > _FAR_DIST_M:
        return True
    sz_vals = [float(v) for v in elem.attrib.get("size", "0").split()]
    if sz_vals and max(sz_vals[:2]) > _FAR_SIZE_M:
        return True
    return False


def _sat_read_png_size(path: _sat_Path):
    raw = path.read_bytes()
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = _sat_struct.unpack(">II", raw[16:24])
        if w > 0 and h > 0:
            return w, h
    from PIL import Image
    with Image.open(path) as img:
        return img.size


def _sat_yaw_xyaxes(rad: float) -> str:
    c, s = _oc_math.cos(rad), _oc_math.sin(rad)
    return f"{c:.6f} {s:.6f} 0 {-s:.6f} {c:.6f} 0"


def _sat_patch_world_root(root):
    wb = root.find("worldbody")
    if wb is None:
        return root

    # 1. Strip leftover off-compound / water / skirt geoms anywhere under worldbody
    removed_world = []
    for parent in list(wb.iter()):
        for child in list(parent):
            if child.tag == "geom" and _is_off_compound_geom(child):
                removed_world.append(child.attrib.get("name", "geom"))
                parent.remove(child)

    # 2. Wire starbase_ground.png onto sat_overlay (NO water/ocean/edge skirts)
    sat_path = _sat_Path(__file__).resolve().parent / "models" / "starbase_ground.png"
    if not sat_path.exists():
        print(f"[SAT] WARNING: {sat_path} not found — keeping default ground.")
        return root

    sat_w, sat_h = _sat_read_png_size(sat_path)
    half_x = 0.5 * SAT_SPAN_X_M
    half_y = half_x * (sat_h / sat_w)

    asset = root.find("asset")
    if asset is None:
        asset = _sat_ET.Element("asset")
        root.insert(0, asset)

    for el in list(asset):
        if el.attrib.get("name") in (
            "starbase_sat_tex", "starbase_sat_mat",
            "sat_land_skirt_mat", "sat_ocean_skirt_mat",
        ):
            asset.remove(el)

    for el in list(wb):
        nm = el.attrib.get("name", "")
        if nm in ("sat_overlay", "cam_sat_align") or nm.startswith("sat_skirt_"):
            wb.remove(el)

    _sat_ET.SubElement(
        asset, "texture",
        name="starbase_sat_tex", type="2d",
        file=sat_path.resolve().as_posix(),
    )
    _sat_ET.SubElement(
        asset, "material",
        name="starbase_sat_mat", texture="starbase_sat_tex",
        texuniform="false", texrepeat=SAT_TEXREPEAT,
        rgba="1 1 1 1", specular="0.02", shininess="0.05", reflectance="0.0",
    )

    # Invisible physics-only ground plane (zero z-fighting, zero added ocean/skirts)
    ground = wb.find("./geom[@name='ground']")
    if ground is not None:
        ground.attrib.pop("material", None)
        ground.attrib["rgba"] = "0 0 0 0"

    sat_el = _sat_ET.Element(
        "geom",
        name="sat_overlay", type="plane",
        pos=f"{SAT_OFFSET_X_M:.3f} {SAT_OFFSET_Y_M:.3f} 0.000",
        xyaxes=_sat_yaw_xyaxes(_oc_math.radians(SAT_YAW_DEG)),
        size=f"{half_x:.3f} {half_y:.3f} 0.1",
        material="starbase_sat_mat",
        contype="0", conaffinity="0",
    )
    wb.insert(1 if ground is not None else 0, sat_el)

    # Adjust clip planes safely (MuJoCo visual/map znear/zfar scale by statistic/extent)
    stat = root.find("statistic")
    vis = root.find("visual")
    if vis is None:
        vis = _sat_ET.SubElement(root, "visual")
    vmap = vis.find("map")
    if vmap is None:
        vmap = _sat_ET.SubElement(vis, "map")
    if stat is not None and "extent" in stat.attrib:
        ext = max(float(stat.attrib["extent"]), 1.0)
        cur_zfar = float(vmap.attrib.get("zfar", "50.0"))
        vmap.attrib["zfar"] = f"{max(cur_zfar, (2.2 * SAT_SPAN_X_M) / ext):.2f}"
        cur_znear = float(vmap.attrib.get("znear", "0.01"))
        if cur_znear * ext < 0.05:
            vmap.attrib["znear"] = f"{0.05 / ext:.5f}"
        elif cur_znear * ext > 1.0:
            vmap.attrib["znear"] = f"{0.25 / ext:.5f}"
    else:
        cur_zfar = float(vmap.attrib.get("zfar", "50.0"))
        vmap.attrib["zfar"] = f"{max(cur_zfar, 1000.0):.2f}"

    # Overhead camera sized to show the full 40 km sheet
    cam_z = max(1200.0, 0.75 * SAT_SPAN_X_M)
    _sat_ET.SubElement(
        wb, "camera",
        name="cam_sat_align", pos=f"0 0 {cam_z:.0f}",
        xyaxes="1 0 0 0 1 0", fovy="60",
    )

    # Prune unused ground/water materials and checker texture
    used_mats = {el.attrib.get("material") for el in root.iter() if "material" in el.attrib}
    for el in list(asset):
        if el.tag == "material" and el.attrib.get("name") in (
            "water_mat", "water_gulf_mat", "ground_mat",
            "sat_land_skirt_mat", "sat_ocean_skirt_mat",
        ) and el.attrib["name"] not in used_mats:
            asset.remove(el)
    used_tex = {el.attrib.get("texture") for el in asset if el.tag == "material" and "texture" in el.attrib}
    for el in list(asset):
        if el.tag == "texture" and el.attrib.get("name") == "coastal_ground" and "coastal_ground" not in used_tex:
            asset.remove(el)

    print(
        f"[SAT] starbase_ground.png ({sat_w}x{sat_h}px) -> "
        f"{2*half_x:.0f}x{2*half_y:.0f} m ({SAT_SPAN_X_M/sat_w:.2f} m/px) | "
        f"skirts=0 | removed_world={removed_world}"
    )
    return root


_orig_build_pad2_compound = _build_pad2_compound


def _build_pad2_compound(*args, **kwargs):
    wb = args[0] if args else kwargs.get("wb")
    if wb is None or not hasattr(wb, "remove"):
        return _orig_build_pad2_compound(*args, **kwargs)
    before = set(wb)
    res = _orig_build_pad2_compound(*args, **kwargs)
    removed, kept = [], []
    for child in list(wb):
        if child in before:
            continue
        if child.tag == "geom":
            if _is_off_compound_geom(child):
                removed.append(child.attrib.get("name", "geom"))
                wb.remove(child)
            else:
                kept.append(child.attrib.get("name", "geom"))
        elif child.tag == "body":
            sub_geoms = list(child.findall("geom"))
            if sub_geoms and all(_is_off_compound_geom(g) for g in sub_geoms):
                removed.append(child.attrib.get("name", "body"))
                wb.remove(child)
            else:
                for g in sub_geoms:
                    if _is_off_compound_geom(g):
                        removed.append(g.attrib.get("name", "geom"))
                        child.remove(g)
                    else:
                        kept.append(g.attrib.get("name", "geom"))
    print(f"[off-compound strip] kept={len(kept)} removed={len(removed)}")
    if removed:
        print(f"  removed: {removed}")
    return res


_orig_world_fn = build_world_xml


def build_world_xml(*args, **kwargs):
    res = _orig_world_fn(*args, **kwargs)
    if isinstance(res, str) and "<mujoco" in res:
        has_decl = res.lstrip().startswith("<?xml")
        root = _sat_ET.fromstring(res)
        _sat_patch_world_root(root)
        _sat_ET.indent(root, space="  ")
        out = _sat_ET.tostring(root, encoding="unicode")
        return ('<?xml version="1.0" encoding="utf-8"?>' + chr(10) + out) if has_decl else out
    if isinstance(res, _sat_ET.Element):
        return _sat_patch_world_root(res)
    if isinstance(res, _sat_ET.ElementTree):
        _sat_patch_world_root(res.getroot())
        return res
    cand = res if isinstance(res, _sat_Path) else (_sat_Path(__file__).resolve().parent / "models" / "world_v3.xml")
    if cand.exists():
        tree = _sat_ET.parse(cand)
        _sat_patch_world_root(tree.getroot())
        _sat_ET.indent(tree, space="  ")
        tree.write(cand, encoding="utf-8", xml_declaration=True)
    return res



# === V3 SHIP + HORIZON + CAMERAS ===
import math as _v3_math
import xml.etree.ElementTree as _v3_ET
from pathlib import Path as _v3_Path

HORIZON_HALF_M = 1_000_000.0   # 2,000 km x 2,000 km ground plane (no ocean skirts)


def _v3_lookat_xyaxes(pos, target) -> str:
    fx, fy, fz = target[0] - pos[0], target[1] - pos[1], target[2] - pos[2]
    fl = max(1e-9, _v3_math.sqrt(fx * fx + fy * fy + fz * fz))
    fx, fy, fz = fx / fl, fy / fl, fz / fl
    # right = fwd x world_up (0, 0, 1)
    rx, ry, rz = fy, -fx, 0.0
    rl = _v3_math.sqrt(rx * rx + ry * ry)
    if rl < 1e-6:
        return "1 0 0 0 1 0"
    rx, ry = rx / rl, ry / rl
    # up = right x fwd
    ux = ry * fz - rz * fy
    uy = rz * fx - rx * fz
    uz = rx * fy - ry * fx
    return f"{rx:.6f} {ry:.6f} {rz:.6f} {ux:.6f} {uy:.6f} {uz:.6f}"


def _v3_sample_land_rgb(sat_path: _v3_Path) -> tuple[float, float, float]:
    try:
        import numpy as np
        from PIL import Image
        with Image.open(sat_path) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        qh, qw = max(1, arr.shape[0] // 4), max(1, arr.shape[1] // 4)
        med = np.median(arr[:qh, :qw], axis=(0, 1))
        return (float(med[0]), float(med[1]), float(med[2]))
    except Exception:
        return (0.49, 0.47, 0.39)


def _v3_booster_mount_z(wb) -> tuple[float, float, float, float]:
    b_el = wb.find("./body[@name='booster']")
    if b_el is None:
        return (0.0, 0.0, 48.45, 72.3)
    bp = [float(x) for x in b_el.attrib.get("pos", "0 0 48.45").split()]
    top_z = -1e9
    for g in b_el.iter("geom"):
        nm = g.attrib.get("name", "").lower()
        if any(k in nm for k in ("plume", "flare", "exhaust")):
            continue
        sz = [float(x) for x in g.attrib.get("size", "0").split()]
        if "fromto" in g.attrib:
            ft = [float(x) for x in g.attrib["fromto"].split()]
            if len(ft) == 6:
                r = sz[0] if sz else 0.0
                top_z = max(top_z, max(ft[2], ft[5]) + r)
        elif "pos" in g.attrib:
            gp = [float(x) for x in g.attrib["pos"].split()]
            gt = g.attrib.get("type", "sphere")
            if len(gp) == 3:
                if gt == "cylinder" and len(sz) >= 2:
                    top_z = max(top_z, gp[2] + sz[1])
                elif gt == "box" and len(sz) >= 3:
                    top_z = max(top_z, gp[2] + sz[2])
                elif sz:
                    top_z = max(top_z, gp[2] + sz[0])
    if not (65.0 <= top_z <= 80.0):
        top_z = 72.3
    return (bp[0], bp[1], bp[2], top_z)


def _v3_add_ship_v3(root, wb, bx: float, by: float, ship_z0: float) -> None:
    asset = root.find("asset")
    if asset is None:
        asset = _v3_ET.Element("asset")
        root.insert(0, asset)

    for el in list(asset):
        if el.attrib.get("name", "").startswith("ship_"):
            asset.remove(el)
    for el in list(wb):
        if el.tag == "body" and el.attrib.get("name") == "ship":
            wb.remove(el)

    _v3_ET.SubElement(asset, "material", name="ship_steel_mat", rgba="0.79 0.81 0.84 1", specular="0.72", shininess="0.65", reflectance="0.08")
    _v3_ET.SubElement(asset, "material", name="ship_tps_mat", rgba="0.08 0.085 0.095 1", specular="0.09", shininess="0.12", reflectance="0.0")
    _v3_ET.SubElement(asset, "material", name="ship_nozzle_mat", rgba="0.21 0.22 0.25 1", specular="0.45", shininess="0.45")
    _v3_ET.SubElement(asset, "material", name="ship_ring_mat", rgba="0.18 0.19 0.21 1", specular="0.30", shininess="0.35")

    ship = _v3_ET.SubElement(wb, "body", name="ship", mocap="true", pos=f"{bx:.4f} {by:.4f} {ship_z0:.4f}")

    # Aft skirt & thrust bay rim
    _v3_ET.SubElement(ship, "geom", name="ship_aft_rim", type="cylinder", pos="0 0 2.15", size="4.54 0.35", material="ship_ring_mat", contype="0", conaffinity="0")
    _v3_ET.SubElement(ship, "geom", name="ship_aft_skirt", type="cylinder", fromto="0 0 2.10 0 0 5.20", size="4.50", material="ship_steel_mat", contype="0", conaffinity="0")

    # 3 SL Raptor 3 + 3 RVac bells (recessed cleanly above interstage seam)
    for k in range(3):
        a_sl = k * (2.0 * _v3_math.pi / 3.0)
        sx, sy = 1.45 * _v3_math.cos(a_sl), 1.45 * _v3_math.sin(a_sl)
        _v3_ET.SubElement(ship, "geom", name=f"ship_rsl_bell_{k}", type="cylinder", fromto=f"{sx:.3f} {sy:.3f} 0.20 {sx:.3f} {sy:.3f} 2.05", size="0.64", material="ship_nozzle_mat", contype="0", conaffinity="0")
        a_rv = a_sl + _v3_math.pi / 3.0
        rx, ry = 3.05 * _v3_math.cos(a_rv), 3.05 * _v3_math.sin(a_rv)
        _v3_ET.SubElement(ship, "geom", name=f"ship_rvac_bell_{k}", type="cylinder", fromto=f"{rx:.3f} {ry:.3f} 0.15 {rx:.3f} {ry:.3f} 2.35", size="1.12", material="ship_nozzle_mat", contype="0", conaffinity="0")
        _v3_ET.SubElement(ship, "geom", name=f"ship_rvac_hoop_{k}", type="cylinder", pos=f"{rx:.3f} {ry:.3f} 0.72", size="1.16 0.08", material="ship_ring_mat", contype="0", conaffinity="0")

    # Brushed stainless barrel (z=2.1 -> 35.6 m) + bulkhead rings
    _v3_ET.SubElement(ship, "geom", name="ship_barrel", type="cylinder", fromto="0 0 2.10 0 0 35.60", size="4.50", material="ship_steel_mat", contype="0", conaffinity="0")
    for z_ring, nm in ((4.2, "lox_bot"), (20.6, "dome_mid"), (33.6, "ch4_top"), (35.6, "nose_seam")):
        _v3_ET.SubElement(ship, "geom", name=f"ship_seam_{nm}", type="cylinder", pos=f"0 0 {z_ring:.2f}", size="4.53 0.09", material="ship_ring_mat", contype="0", conaffinity="0")

    # 14-ring ogive/ellipsoid nosecone (z=35.6 -> 52.1 m)
    n_seg = 14
    z_ns0, z_ns1 = 35.60, 51.60
    dz = (z_ns1 - z_ns0) / n_seg
    for i in range(n_seg):
        u_mid = (i + 0.5) / n_seg
        r_mid = 4.50 * _v3_math.sqrt(max(0.02, 1.0 - (u_mid ** 1.92)))
        za, zb = z_ns0 + i * dz, z_ns0 + (i + 1) * dz
        _v3_ET.SubElement(ship, "geom", name=f"ship_nose_{i:02d}", type="cylinder", fromto=f"0 0 {za:.3f} 0 0 {zb:.3f}", size=f"{r_mid:.3f}", material="ship_steel_mat", contype="0", conaffinity="0")
    _v3_ET.SubElement(ship, "geom", name="ship_nose_cap", type="ellipsoid", pos="0 0 51.35", size="1.15 1.15 0.78", material="ship_tps_mat", contype="0", conaffinity="0")

    # Windward black TPS heatshield tiles on -X side (barrel + tapering nosecone)
    n_ang = 11
    for j in range(n_ang):
        ang = _v3_math.radians(-82.0 + j * (164.0 / (n_ang - 1)))
        ca, sa = _v3_math.cos(ang), _v3_math.sin(ang)
        px, py = -4.51 * ca, 4.51 * sa
        _v3_ET.SubElement(
            ship, "geom", name=f"ship_tps_bar_{j:02d}", type="box",
            pos=f"{px:.3f} {py:.3f} 18.85",
            xyaxes=f"{ca:.4f} {-sa:.4f} 0 {sa:.4f} {ca:.4f} 0",
            size="0.06 0.68 16.70",
            material="ship_tps_mat", contype="0", conaffinity="0",
        )
    for i in range(n_seg):
        u_mid = (i + 0.5) / n_seg
        r_mid = 4.52 * _v3_math.sqrt(max(0.02, 1.0 - (u_mid ** 1.92)))
        zm = z_ns0 + (i + 0.5) * dz
        for j in range(7):
            ang = _v3_math.radians(-76.0 + j * (152.0 / 6.0))
            ca, sa = _v3_math.cos(ang), _v3_math.sin(ang)
            px, py = -r_mid * ca, r_mid * sa
            w_half = max(0.18, r_mid * 0.24)
            _v3_ET.SubElement(
                ship, "geom", name=f"ship_tps_n_{i:02d}_{j}", type="box",
                pos=f"{px:.3f} {py:.3f} {zm:.3f}",
                xyaxes=f"{ca:.4f} {-sa:.4f} 0 {sa:.4f} {ca:.4f} 0",
                size=f"0.06 {w_half:.3f} {0.56 * dz:.3f}",
                material="ship_tps_mat", contype="0", conaffinity="0",
            )

    # 4 Hinged Flaps at +/-Y (aft: z=2.4..15.2, fwd: z=38.8..47.2)
    for side, sgn in (("left", 1.0), ("right", -1.0)):
        # Hinge fairings
        _v3_ET.SubElement(ship, "geom", name=f"ship_flap_aft_hinge_{side}", type="capsule", fromto=f"-0.20 {sgn*4.48:.3f} 2.30 -0.20 {sgn*4.48:.3f} 15.10", size="0.34", material="ship_tps_mat", contype="0", conaffinity="0")
        _v3_ET.SubElement(ship, "geom", name=f"ship_flap_fwd_hinge_{side}", type="capsule", fromto=f"-0.20 {sgn*3.85:.3f} 39.00 -0.20 {sgn*2.25:.3f} 47.00", size="0.28", material="ship_tps_mat", contype="0", conaffinity="0")
        # Aft trapezoidal flap slices (tapered bottom->top)
        for s in range(5):
            frac = (s + 0.5) / 5.0
            span = 4.60 * (1.0 - 0.35 * frac)
            z_lo, z_hi = 2.4 + s * 2.52, 2.4 + (s + 1) * 2.52
            yc = sgn * (4.45 + 0.5 * span)
            _v3_ET.SubElement(ship, "geom", name=f"ship_flap_aft_{side}_{s}", type="box", pos=f"-0.15 {yc:.3f} {0.5*(z_lo+z_hi):.3f}", size=f"0.22 {0.5*span:.3f} 1.32", material="ship_tps_mat", contype="0", conaffinity="0")
            _v3_ET.SubElement(ship, "geom", name=f"ship_flap_aft_bk_{side}_{s}", type="box", pos=f"0.12 {yc:.3f} {0.5*(z_lo+z_hi):.3f}", size=f"0.10 {0.49*span:.3f} 1.30", material="ship_steel_mat", contype="0", conaffinity="0")
        # Forward delta flap slices following nosecone contour
        for s in range(4):
            frac = (s + 0.5) / 4.0
            zm = 39.0 + frac * 7.8
            u_m = (zm - z_ns0) / (z_ns1 - z_ns0)
            r_hull = 4.45 * _v3_math.sqrt(max(0.05, 1.0 - (u_m ** 1.92)))
            span = 2.95 * (1.0 - 0.52 * frac)
            yc = sgn * (r_hull + 0.48 * span)
            _v3_ET.SubElement(ship, "geom", name=f"ship_flap_fwd_{side}_{s}", type="box", pos=f"-0.15 {yc:.3f} {zm:.3f}", size=f"0.18 {0.5*span:.3f} 1.05", material="ship_tps_mat", contype="0", conaffinity="0")
            _v3_ET.SubElement(ship, "geom", name=f"ship_flap_fwd_bk_{side}_{s}", type="box", pos=f"0.08 {yc:.3f} {zm:.3f}", size=f"0.08 {0.48*span:.3f} 1.02", material="ship_steel_mat", contype="0", conaffinity="0")


_prev_sat_patch_world_root = _sat_patch_world_root


def _sat_patch_world_root(root):
    root = _prev_sat_patch_world_root(root)
    wb = root.find("worldbody")
    if wb is None:
        return root

    # 1. Expand collision ground + matte 2,000 km horizon plane (no ocean/water skirts)
    ground = wb.find("./geom[@name='ground']")
    if ground is not None:
        ground.attrib["size"] = f"{HORIZON_HALF_M:.0f} {HORIZON_HALF_M:.0f} 1.0"
        ground.attrib["rgba"] = "0 0 0 0"
        ground.attrib.pop("material", None)

    asset = root.find("asset")
    if asset is None:
        asset = _v3_ET.Element("asset")
        root.insert(0, asset)
    for el in list(asset):
        if el.attrib.get("name") == "ground_horizon_mat":
            asset.remove(el)
    for el in list(wb):
        if el.attrib.get("name") == "ground_horizon":
            wb.remove(el)

    sat_path = _v3_Path(__file__).resolve().parent / "models" / "starbase_ground.png"
    lr, lg, lb = _v3_sample_land_rgb(sat_path)
    _v3_ET.SubElement(
        asset, "material", name="ground_horizon_mat",
        rgba=f"{lr:.3f} {lg:.3f} {lb:.3f} 1",
        specular="0.01", shininess="0.02", reflectance="0.0",
    )
    for _hn in ("hz_west", "hz_east", "hz_south", "hz_north"):
        for _el in list(wb):
            if _el.attrib.get("name") == _hn:
                wb.remove(_el)
    _sat_el = wb.find("./geom[@name='sat_overlay']")
    if _sat_el is not None:
        _sp = [float(_v) for _v in _sat_el.attrib.get("pos", "0 0 0").split()]
        _ss = [float(_v) for _v in _sat_el.attrib.get("size", "20000 20000 0.1").split()]
        _cx, _cy, _hx, _hy = _sp[0], _sp[1], _ss[0], _ss[1]
        _H = float(HORIZON_HALF_M)
        _x0, _x1 = _cx - _hx, _cx + _hx
        _y0, _y1 = _cy - _hy, _cy + _hy
        _slabs = [
            ("hz_west",  0.5 * (-_H + _x0), 0.0,              0.5 * (_x0 + _H), _H),
            ("hz_east",  0.5 * (_x1 + _H),  0.0,              0.5 * (_H - _x1), _H),
            ("hz_south", _cx,               0.5 * (-_H + _y0), _hx,              0.5 * (_y0 + _H)),
            ("hz_north", _cx,               0.5 * (_y1 + _H),  _hx,              0.5 * (_H - _y1)),
        ]
        for _sn, _px, _py, _shx, _shy in _slabs:
            if _shx > 0.0 and _shy > 0.0:
                wb.insert(0, _v3_ET.Element(
                    "geom", name=_sn, type="box",
                    pos=f"{_px:.3f} {_py:.3f} -2.000",
                    size=f"{_shx:.3f} {_shy:.3f} 2.000",
                    material="ground_horizon_mat",
                    contype="0", conaffinity="0",
                ))
    else:
        wb.insert(0, _v3_ET.Element(
            "geom", name="ground_horizon", type="plane",
            pos="0 0 0.000",
            size=f"{HORIZON_HALF_M:.0f} {HORIZON_HALF_M:.0f} 1.0",
            material="ground_horizon_mat",
            contype="0", conaffinity="0",
        ))

    # 2. Add visible Block 3 Ship stacked flush on Booster
    bx, by, bz, top_z = _v3_booster_mount_z(wb)
    ship_z0 = bz + top_z
    _v3_add_ship_v3(root, wb, bx, by, ship_z0)

    # 3. Clean znear / zfar / fog distances for 2,000 km terrain
    stat = root.find("statistic")
    ext = max(float(stat.attrib.get("extent", "150.0")) if stat is not None else 150.0, 1.0)
    vis = root.find("visual")
    if vis is None:
        vis = _v3_ET.SubElement(root, "visual")
    vmap = vis.find("map")
    if vmap is None:
        vmap = _v3_ET.SubElement(vis, "map")
    vmap.attrib["znear"] = f"{0.25 / ext:.6f}"
    vmap.attrib["zfar"] = f"{2_200_000.0 / ext:.2f}"
    vmap.attrib["fogstart"] = f"{350_000.0 / ext:.2f}"
    vmap.attrib["fogend"] = f"{1_500_000.0 / ext:.2f}"

    # 4. Replace matching cameras recursively across worldbody (handles nested <body> cams)
    cam_names = {
        "cam_hero_stack", "cam_pad_low", "cam_hotstage_seam",
        "cam_ship_tps", "cam_aft_engines", "cam_overview_pad2", "cam_sat_align",
        "cam_pad_wide", "cam_pad2_overhead",
    }
    for parent in list(wb.iter()):
        for child in list(parent):
            if child.tag == "camera" and child.attrib.get("name", "") in cam_names:
                parent.remove(child)

    cams = [
        ("cam_hero_stack",    (bx + 195.0, by - 220.0, 82.0),           (bx, by, bz + 60.0),       "45"),
        ("cam_pad_low",       (bx + 98.0,  by - 140.0, 14.0),           (bx, by, bz + 62.0),       "52"),
        ("cam_hotstage_seam", (bx + 36.0,  by - 40.0,  ship_z0 - 2.0),  (bx, by, ship_z0 + 2.0),   "44"),
        ("cam_ship_tps",      (bx - 68.0,  by - 54.0,  ship_z0 + 28.0), (bx, by, ship_z0 + 27.0),  "46"),
        ("cam_aft_engines_pad",   (bx + 24.0,  by - 22.0,  bz - 6.0),       (bx, by, bz + 4.0),        "45"),
        ("cam_overview_pad2", (bx + 340.0, by - 420.0, 260.0),          (bx, by, 48.0),            "46"),
        ("cam_sat_align",     (0.0,        0.0,        18000.0),        (0.0, 0.0, 0.0),           "60"),
    ]
    for name, cpos, ctgt, fovy in cams:
        _v3_ET.SubElement(
            wb, "camera", name=name,
            pos=f"{cpos[0]:.2f} {cpos[1]:.2f} {cpos[2]:.2f}",
            xyaxes=_v3_lookat_xyaxes(cpos, ctgt),
            fovy=fovy,
        )

    print(
        f"[V3-SHIP] ship mocap z0={ship_z0:.2f} m (booster_z={bz:.2f} + top={top_z:.2f}) | "
        f"ground_horizon={2*HORIZON_HALF_M/1e3:.0f}x{2*HORIZON_HALF_M/1e3:.0f} km | "
        f"zfar={float(vmap.attrib['zfar'])*ext/1e3:.0f} km | 7 cameras ready"
    )
    return root


if __name__ == "__main__":
    for p in build_all():
        print(f"Wrote {p}")
