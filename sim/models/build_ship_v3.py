"""Parametric builder for Starship V3 (ship_v3.xml).
Edit AFT_CFG / FWD_CFG below and rerun to tune sweep angles, chords, or spans.
"""
import math
from pathlib import Path
import numpy as np

# ── Editable Flap Sweep Config (all angles in WORLD frame, degrees) ────────────
# bot_deg: bottom/trailing edge upward cant from horizontal
# le_deg:  top/leading edge slope from horizontal (90 - le_deg = from vertical)
# tip_inward_deg: outer tip lean inward toward centerline from vertical
AFT_CFG = dict(
    hinge_x=0.35, hinge_y=4.42, root_z0=0.50, root_z1=15.10,
    span=4.50, bot_deg=2.0, le_deg=60.0, tip_inward_deg=1.5,
    root_half_t=0.36, tip_half_t=0.13, edge_r=0.14, mass=4500.0,
)

FWD_CFG = dict(
    hinge_x=0.80, root_z0=37.80, root_z1=46.20,
    span=2.45, bot_deg=2.5, le_deg=54.0, tip_inward_deg=2.5,
    root_half_t=0.26, tip_half_t=0.11, edge_r=0.11, mass=2200.0,
)

# ── Hull & Hollow Skirt Constants ──────────────────────────────────────────────
R_OUT, R_IN = 4.50, 4.38
Z_BAY, Z_BARREL_TOP, Z_NOSE_RZ = 3.60, 36.10, 16.00
TPS_SHIFT, TPS_R = 0.090, 4.499
SKIRT_N, SKIRT_TPS_N = 36, 19


def y_ellipsoid(z: float, x: float) -> float:
    val = 1.0 - (x / R_OUT) ** 2 - ((z - Z_BARREL_TOP) / Z_NOSE_RZ) ** 2
    return R_OUT * math.sqrt(max(0.0, val))


def fwd_hinge_tangent(cfg: dict):
    z0, z1, hx = cfg["root_z0"], cfg["root_z1"], cfg["hinge_x"]
    zm = 0.5 * (z0 + z1)
    eps = 1e-4
    slope = (y_ellipsoid(zm + eps, hx) - y_ellipsoid(zm - eps, hx)) / (2.0 * eps)
    ym = y_ellipsoid(zm, hx)
    y0 = ym + slope * (z0 - zm)
    tilt_deg = math.degrees(math.atan(-slope))
    return y0, tilt_deg


def solve_flap(cfg: dict, hinge_y0: float, hinge_tilt_deg: float = 0.0):
    th = math.radians(hinge_tilt_deg)
    dz = cfg["root_z1"] - cfg["root_z0"]
    p0 = (0.0, 0.0)
    p3 = (-dz * math.tan(th), dz)
    y1 = cfg["span"]
    z1 = y1 * math.tan(math.radians(cfg["bot_deg"]))
    tb = math.tan(math.radians(cfg["le_deg"]))
    tt = math.tan(math.radians(cfg["tip_inward_deg"]))
    z2 = (p3[1] - (y1 - p3[0]) * tb - z1 * tt * tb) / (1.0 - tt * tb)
    y2 = y1 - (z2 - z1) * tt
    pts_w = [p0, (y1, z1), (y2, z2), p3]
    # Rotate world -> hinge frame (left hinge rotated +th about +X)
    pts_l = [(y * math.cos(th) + z * math.sin(th), -y * math.sin(th) + z * math.cos(th)) for y, z in pts_w]

    # Polygon area, centroid, and diagonal inertia about CoM (left hinge frame)
    n = 4
    A = cy = cz = Iyy0 = Izz0 = 0.0
    for i in range(n):
        ya, za = pts_l[i]
        yb, zb = pts_l[(i + 1) % n]
        c = ya * zb - yb * za
        A += c
        cy += (ya + yb) * c
        cz += (za + zb) * c
        Izz0 += c * (ya * ya + ya * yb + yb * yb)
        Iyy0 += c * (za * za + za * zb + zb * zb)
    A *= 0.5
    cy /= (6.0 * A)
    cz /= (6.0 * A)
    m = cfg["mass"]
    rho = m / A
    t_avg = 0.5 * (cfg["root_half_t"] + cfg["tip_half_t"])
    Iyy = rho * (Iyy0 / 12.0 - A * cz * cz) + m * (t_avg ** 2) / 3.0
    Izz = rho * (Izz0 / 12.0 - A * cy * cy) + m * (t_avg ** 2) / 3.0
    Ixx = rho * ((Iyy0 + Izz0) / 12.0 - A * (cy * cy + cz * cz))

    # Print sweep summary
    root_h = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
    tip_h = math.hypot(y2 - y1, z2 - z1)
    return dict(
        pts_l=pts_l, pts_w=pts_w, area=abs(A), com=(cy, cz),
        idiag=(abs(Ixx), abs(Iyy), abs(Izz)),
        root_h=root_h, tip_h=tip_h,
        abs_y_tip=hinge_y0 + max(y1, y2),
        y3_world=hinge_y0 + p3[0],
    )


def flap_mesh_verts(pts_l, cfg, sign_y: float) -> str:
    y_max = max(abs(y) for y, _ in pts_l)
    cy = sum(y for y, _ in pts_l) / len(pts_l)
    cz = sum(z for _, z in pts_l) / len(pts_l)
    all_pts = list(pts_l) + [(cy, cz)]
    rows = []
    for idx, (y, z) in enumerate(all_pts):
        frac = min(1.0, abs(y) / y_max)
        ht = cfg["root_half_t"] + (cfg["tip_half_t"] - cfg["root_half_t"]) * frac
        if idx == 4:
            ht *= 0.92
        yy = sign_y * y
        rows.append(f"{ht:.4f} {yy:.4f} {z:.4f} {-ht:.4f} {yy:.4f} {z:.4f}")
    return "\n                  ".join(rows)


def bell_mesh_verts(N: int, r_top: float, z_top: float, r_bot: float, z_bot: float, thick: float) -> str:
    L = math.hypot(r_bot - r_top, z_top - z_bot)
    wb = r_bot * math.tan(math.pi / N) * 1.01
    wt = r_top * math.tan(math.pi / N) * 1.01
    ht = 0.5 * thick
    verts = [
        (-wb, 0.0, -ht), (wb, 0.0, -ht), (-wt, L, -ht), (wt, L, -ht),
        (-wb, 0.0,  ht), (wb, 0.0,  ht), (-wt, L,  ht), (wt, L,  ht),
    ]
    return " ".join(f"{x:.4f} {y:.4f} {z:.4f}" for x, y, z in verts)


def hollow_bell_geoms(prefix: str, cx: float, cy: float, N: int,
                      r_top: float, z_top: float, r_bot: float, z_bot: float,
                      mesh_name: str, mat: str) -> str:
    lines = []
    L = math.hypot(r_bot - r_top, z_top - z_bot)
    for k in range(N):
        phi = 2.0 * math.pi * (k + 0.5) / N
        px = cx + r_bot * math.cos(phi)
        py = cy + r_bot * math.sin(phi)
        xx = (-math.sin(phi), math.cos(phi), 0.0)
        yy = (
            (r_top - r_bot) * math.cos(phi) / L,
            (r_top - r_bot) * math.sin(phi) / L,
            (z_top - z_bot) / L,
        )
        lines.append(
            f'      <geom name="{prefix}_seg_{k:02d}" type="mesh" mesh="{mesh_name}" '
            f'pos="{px:.4f} {py:.4f} {z_bot:.4f}" '
            f'xyaxes="{xx[0]:.5f} {xx[1]:.5f} {xx[2]:.5f} {yy[0]:.5f} {yy[1]:.5f} {yy[2]:.5f}" '
            f'material="{mat}" contype="0" conaffinity="0"/>'
        )
    return "\n".join(lines)


def flap_body_xml(name: str, joint_name: str, site_name: str, mesh_name: str,
                  pos, quat_str: str, axis_str: str, damp: str, arm: str,
                  data: dict, cfg: dict, sign_y: float) -> str:
    cy, cz = data["com"]
    Ixx, Iyy, Izz = data["idiag"]
    pts = [(sign_y * y, z) for y, z in data["pts_l"]]
    r = cfg["edge_r"]
    edges = []
    for i in range(4):
        ya, za = pts[i]
        yb, zb = pts[(i + 1) % 4]
        edges.append(
            f'        <geom name="{name}_edge_{i}" type="capsule" '
            f'fromto="0 {ya:.4f} {za:.4f} 0 {yb:.4f} {zb:.4f}" size="{r:.3f}" '
            f'material="tps_edge_mat" contype="1" conaffinity="1" condim="4" friction="0.7 0.02 0.02"/>'
        )
    corners = [
        f'        <geom name="{name}_corner_{i}" type="sphere" pos="0 {y:.4f} {z:.4f}" '
        f'size="{r:.3f}" material="tps_edge_mat" contype="0" conaffinity="0"/>'
        for i, (y, z) in enumerate(pts)
    ]
    qattr = f' quat="{quat_str}"' if quat_str else ""
    return (
        f'      <body name="{name}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}"{qattr}>\n'
        f'        <inertial pos="0.000 {sign_y*cy:.3f} {cz:.3f}" mass="{cfg["mass"]:.1f}" '
        f'diaginertia="{Ixx:.1f} {Iyy:.1f} {Izz:.1f}"/>\n'
        f'        <joint name="{joint_name}" type="hinge" axis="{axis_str}" range="-1.40 0.35" '
        f'damping="{damp}" armature="{arm}"/>\n'
        f'        <geom name="{name}_core" type="mesh" mesh="{mesh_name}" material="flap_steel_mat" contype="0" conaffinity="0"/>\n'
        + "\n".join(edges) + "\n"
        + "\n".join(corners) + "\n"
        + f'        <site name="{site_name}" pos="0.000 {sign_y*cy:.3f} {cz:.3f}" size="0.20" rgba="0.9 0.9 0.2 0.8" group="3"/>\n'
        + f'      </body>'
    )


def build():
    fwd_y0, fwd_tilt = fwd_hinge_tangent(FWD_CFG)
    aft = solve_flap(AFT_CFG, AFT_CFG["hinge_y"], 0.0)
    fwd = solve_flap(FWD_CFG, fwd_y0, fwd_tilt)

    print("=== SHIP V3 PARAMETRIC SUMMARY ===")
    print(f"AFT: root={aft['root_h']:.2f}m tip={aft['tip_h']:.2f}m ({aft['tip_h']/aft['root_h']*100:.0f}%) "
          f"span={AFT_CFG['span']:.2f}m area={aft['area']:.1f}m² | bot={AFT_CFG['bot_deg']:+.1f}° "
          f"LE={AFT_CFG['le_deg']:.1f}°h/{90-AFT_CFG['le_deg']:.1f}°v tip={AFT_CFG['tip_inward_deg']:+.1f}° "
          f"| tip_y=±{aft['abs_y_tip']:.2f}m")
    print(f"FWD: root={fwd['root_h']:.2f}m tip={fwd['tip_h']:.2f}m ({fwd['tip_h']/fwd['root_h']*100:.0f}%) "
          f"span={FWD_CFG['span']:.2f}m area={fwd['area']:.1f}m² | bot={FWD_CFG['bot_deg']:+.1f}° "
          f"LE={FWD_CFG['le_deg']:.1f}°h/{90-FWD_CFG['le_deg']:.1f}°v tip={FWD_CFG['tip_inward_deg']:+.1f}° "
          f"| hinge y={fwd_y0:.3f}->{fwd['y3_world']:.3f} tilt={fwd_tilt:.2f}°")
    min_arm_deg = math.degrees(math.asin((aft["abs_y_tip"] + 0.55 - 5.85) / 12.60))
    print(f"Tower arm min open angle for aft tip ±{aft['abs_y_tip']:.2f}m = {min_arm_deg:.1f}° (max 48.7°)")

    # Hollow stainless skirt ring (z = 0.00..3.60 m, R_in=4.38, R_out=4.50)
    r_mid = 0.5 * (R_OUT + R_IN)
    ht_sk = 0.5 * (R_OUT - R_IN)
    hw_sk = R_OUT * math.tan(math.pi / SKIRT_N) * 1.01
    skirt_lines = []
    for k in range(SKIRT_N):
        th = 2.0 * math.pi * (k + 0.5) / SKIRT_N
        px, py = r_mid * math.cos(th), r_mid * math.sin(th)
        qw, qz = math.cos(0.5 * th), math.sin(0.5 * th)
        skirt_lines.append(
            f'      <geom name="aft_skirt_seg_{k:02d}" type="box" '
            f'pos="{px:.4f} {py:.4f} {0.5*Z_BAY:.4f}" quat="{qw:.6f} 0 0 {qz:.6f}" '
            f'size="{ht_sk:.4f} {hw_sk:.4f} {0.5*Z_BAY:.4f}" '
            f'material="stainless_steel_mat" contype="1" conaffinity="1" condim="4" friction="0.75 0.02 0.02"/>'
        )

    # Windward TPS outer skirt arc (theta in [92°, 268°], seamless with shifted hull_tps)
    th0, th1 = math.radians(92.0), math.radians(268.0)
    dth = (th1 - th0) / SKIRT_TPS_N
    ht_tps = 0.0225
    hw_tps = TPS_R * math.tan(0.5 * dth) * 1.02
    skirt_tps_lines = []
    for k in range(SKIRT_TPS_N):
        th = th0 + (k + 0.5) * dth
        px = -TPS_SHIFT + (TPS_R - ht_tps) * math.cos(th)
        py = (TPS_R - ht_tps) * math.sin(th)
        qw, qz = math.cos(0.5 * th), math.sin(0.5 * th)
        skirt_tps_lines.append(
            f'      <geom name="aft_skirt_tps_{k:02d}" type="box" '
            f'pos="{px:.4f} {py:.4f} {0.5*Z_BAY:.4f}" quat="{qw:.6f} 0 0 {qz:.6f}" '
            f'size="{ht_tps:.4f} {hw_tps:.4f} {0.5*Z_BAY:.4f}" '
            f'material="tps_tile_mat" contype="0" conaffinity="0"/>'
        )

    # 3x SL Raptor 3 (hollow 16-sided flared bells) + 3x RVac (hollow 20-sided flared bells)
    eng_lines = []
    for i, deg in enumerate([0, 120, 240]):
        a = math.radians(deg)
        cx, cy = 1.20 * math.cos(a), 1.20 * math.sin(a)
        eng_lines.append(f'      <!-- SL Raptor 3 #{i} ({deg} deg) -->')
        eng_lines.append(f'      <geom name="raptor_sl_{i}_powerhead" type="cylinder" pos="{cx:.4f} {cy:.4f} 2.95" size="0.38 0.58" material="raptor_metal_mat" contype="0" conaffinity="0"/>')
        eng_lines.append(f'      <geom name="raptor_sl_{i}_neck"      type="cylinder" pos="{cx:.4f} {cy:.4f} 2.35" size="0.33 0.22" material="raptor_bell_mat"  contype="0" conaffinity="0"/>')
        eng_lines.append(f'      <geom name="raptor_sl_{i}_throat"    type="cylinder" pos="{cx:.4f} {cy:.4f} 2.20" size="0.285 0.04" material="raptor_inner_mat" contype="0" conaffinity="0"/>')
        eng_lines.append(hollow_bell_geoms(f"raptor_sl_{i}_bell", cx, cy, 16, 0.30, 2.25, 0.65, 0.30, "sl_bell_seg", "raptor_bell_mat"))
        eng_lines.append(f'      <site name="thrust_sl_{i}" pos="{cx:.4f} {cy:.4f} 0.30" size="0.18" rgba="1 0.55 0.1 0.9" group="3"/>')
        eng_lines.append(f'      <geom name="plume_sl_{i}_outer"   type="capsule"   fromto="{cx:.4f} {cy:.4f} 0.20 {cx:.4f} {cy:.4f} -18.0" size="0.88" material="ship_plume_outer_mat" contype="0" conaffinity="0"/>')
        eng_lines.append(f'      <geom name="plume_sl_{i}_core"    type="capsule"   fromto="{cx:.4f} {cy:.4f} 0.20 {cx:.4f} {cy:.4f} -10.5" size="0.48" material="ship_plume_core_mat"  contype="0" conaffinity="0"/>')
        eng_lines.append(f'      <geom name="plume_sl_{i}_diamond" type="ellipsoid" pos="{cx:.4f} {cy:.4f} -2.40" size="0.30 0.30 1.45" material="ship_diamond_mat" contype="0" conaffinity="0"/>')

    for i, deg in enumerate([60, 180, 300]):
        a = math.radians(deg)
        cx, cy = 3.08 * math.cos(a), 3.08 * math.sin(a)
        eng_lines.append(f'      <!-- RVac Raptor 3 #{i} ({deg} deg) -->')
        eng_lines.append(f'      <geom name="raptor_rvac_{i}_upper"  type="cylinder" pos="{cx:.4f} {cy:.4f} 3.05" size="0.58 0.52" material="raptor_metal_mat" contype="0" conaffinity="0"/>')
        eng_lines.append(f'      <geom name="raptor_rvac_{i}_neck"   type="cylinder" pos="{cx:.4f} {cy:.4f} 2.65" size="0.46 0.20" material="raptor_bell_mat"  contype="0" conaffinity="0"/>')
        eng_lines.append(f'      <geom name="raptor_rvac_{i}_throat" type="cylinder" pos="{cx:.4f} {cy:.4f} 2.58" size="0.40 0.05" material="raptor_inner_mat" contype="0" conaffinity="0"/>')
        eng_lines.append(hollow_bell_geoms(f"raptor_rvac_{i}_bell", cx, cy, 20, 0.42, 2.65, 1.15, 0.20, "rvac_bell_seg", "raptor_bell_mat"))
        eng_lines.append(f'      <site name="thrust_rvac_{i}" pos="{cx:.4f} {cy:.4f} 0.20" size="0.22" rgba="0.35 0.75 1.0 0.85" group="3"/>')

    t_rad = math.radians(fwd_tilt)
    ql = f"{math.cos(0.5*t_rad):.6f} {math.sin(0.5*t_rad):.6f} 0.000000 0.000000"
    qr = f"{math.cos(0.5*t_rad):.6f} {-math.sin(0.5*t_rad):.6f} 0.000000 0.000000"

    barrel_hh = 0.5 * (Z_BARREL_TOP - Z_BAY)
    barrel_zc = Z_BAY + barrel_hh
    tps_hh = 0.5 * (Z_BARREL_TOP - 0.01 - Z_BAY)
    tps_zc = Z_BAY + tps_hh

    xml = f"""<mujoco model="starship_v3">
  <!-- Generated by sim/models/build_ship_v3.py — edit AFT_CFG/FWD_CFG there to tune sweep angles. -->
  <compiler angle="radian" autolimits="true" eulerseq="xyz"/>
  <option timestep="0.002" gravity="0 0 -9.80665" integrator="implicitfast" iterations="60" tolerance="1e-9"/>

  <asset>
    <material name="stainless_steel_mat"  rgba="0.62 0.65 0.69 1" specular="0.85" shininess="0.80" reflectance="0.22"/>
    <material name="ship_dark_steel_mat"  rgba="0.24 0.26 0.29 1" specular="0.60" shininess="0.55" reflectance="0.10"/>
    <material name="tps_tile_mat"         rgba="0.065 0.068 0.075 1" specular="0.25" shininess="0.22" reflectance="0.02"/>
    <material name="tps_edge_mat"         rgba="0.12 0.13 0.15 1" specular="0.30" shininess="0.28" reflectance="0.03"/>
    <material name="flap_steel_mat"       rgba="0.72 0.75 0.79 1" specular="0.75" shininess="0.70" reflectance="0.18"/>
    <material name="raceway_mat"          rgba="0.48 0.51 0.55 1" specular="0.60" shininess="0.55" reflectance="0.12"/>
    <material name="qd_panel_mat"         rgba="0.18 0.20 0.23 1" specular="0.40" shininess="0.40" reflectance="0.06"/>
    <material name="catch_pin_mat"        rgba="0.32 0.34 0.38 1" specular="0.70" shininess="0.62" reflectance="0.14"/>
    <material name="engine_bay_mat"       rgba="0.05 0.05 0.06 1" specular="0.18" shininess="0.18"/>
    <material name="raptor_metal_mat"     rgba="0.58 0.60 0.64 1" specular="0.85" shininess="0.75" reflectance="0.18"/>
    <material name="raptor_bell_mat"      rgba="0.36 0.38 0.42 1" specular="0.80" shininess="0.68" reflectance="0.15"/>
    <material name="raptor_inner_mat"     rgba="0.03 0.03 0.04 1" specular="0.10" shininess="0.10"/>
    <material name="rcs_nozzle_mat"       rgba="0.35 0.38 0.42 1" specular="0.55" shininess="0.45"/>

    <material name="ship_plume_outer_mat" rgba="0.95 0.52 0.16 0.0" emission="0.90" specular="0.0"/>
    <material name="ship_plume_core_mat"  rgba="0.66 0.85 1.00 0.0" emission="1.00" specular="0.0"/>
    <material name="ship_diamond_mat"     rgba="1.00 0.96 0.86 0.0" emission="1.00" specular="0.0"/>

    <mesh name="sl_bell_seg"   vertex="{bell_mesh_verts(16, 0.30, 2.25, 0.65, 0.30, 0.030)}"/>
    <mesh name="rvac_bell_seg" vertex="{bell_mesh_verts(20, 0.42, 2.65, 1.15, 0.20, 0.036)}"/>

    <mesh name="flap_aft_left_mesh"
          vertex="{flap_mesh_verts(aft['pts_l'], AFT_CFG, +1.0)}"/>
    <mesh name="flap_aft_right_mesh"
          vertex="{flap_mesh_verts(aft['pts_l'], AFT_CFG, -1.0)}"/>
    <mesh name="flap_fwd_left_mesh"
          vertex="{flap_mesh_verts(fwd['pts_l'], FWD_CFG, +1.0)}"/>
    <mesh name="flap_fwd_right_mesh"
          vertex="{flap_mesh_verts(fwd['pts_l'], FWD_CFG, -1.0)}"/>
  </asset>

  <worldbody>
    <body name="ship_v3" pos="0 0 75.86">
      <freejoint name="ship_freejoint"/>
      <inertial pos="-0.374 0.000 19.735" mass="106600.0" diaginertia="2.244e+07 2.252e+07 1.589e+06"/>

      <!-- Upper Hull Barrel (starts at engine-bay bulkhead z=3.60 m so aft skirt stays open) -->
      <geom name="hull_steel" type="cylinder" pos="0 0 {barrel_zc:.4f}" size="{R_OUT:.2f} {barrel_hh:.4f}"
            material="stainless_steel_mat" contype="1" conaffinity="1" condim="4" friction="0.75 0.02 0.02"/>
      <geom name="nose_cone_steel" type="ellipsoid" pos="0 0 {Z_BARREL_TOP:.2f}" size="{R_OUT:.2f} {R_OUT:.2f} {Z_NOSE_RZ:.2f}"
            material="stainless_steel_mat" contype="1" conaffinity="1" condim="4" friction="0.75 0.02 0.02"/>

      <!-- Windward TPS Ceramic Heatshield (starts at z=3.60 m; skirt TPS panels wrap z=0..3.60 m) -->
      <geom name="hull_tps" type="cylinder" pos="-{TPS_SHIFT:.3f} 0 {tps_zc:.4f}" size="{TPS_R:.3f} {tps_hh:.4f}"
            material="tps_tile_mat" contype="0" conaffinity="0"/>
      <geom name="nose_cone_tps" type="ellipsoid" pos="-{TPS_SHIFT:.3f} 0 {Z_BARREL_TOP:.2f}" size="{TPS_R:.3f} {TPS_R:.3f} 15.975"
            material="tps_tile_mat" contype="0" conaffinity="0"/>

      <!-- Recessed Engine Bay Bulkhead (bottom face z=3.54 m inside open skirt) -->
      <geom name="aft_engine_bay" type="cylinder" pos="0 0 3.70" size="4.36 0.16" material="engine_bay_mat" contype="0" conaffinity="0"/>

      <!-- Hollow Open Aft Skirt (36 stainless wall segments, z=0.00..3.60 m, open bottom!) -->
{chr(10).join(skirt_lines)}

      <!-- Windward Outer TPS Skirt Arc (19 segments, seamless down to z=0.00 m) -->
{chr(10).join(skirt_tps_lines)}

      <!-- Leeward Raceways & QD Panel -->
      <geom name="raceway_port" type="box" pos="4.42  1.15 18.20" size="0.16 0.22 17.40" material="raceway_mat" contype="0" conaffinity="0"/>
      <geom name="raceway_stbd" type="box" pos="4.42 -1.15 18.20" size="0.16 0.22 17.40" material="raceway_mat" contype="0" conaffinity="0"/>
      <geom name="qd_panel"     type="box" pos="4.46  0.00  5.20" size="0.18 0.95  1.35" material="qd_panel_mat" contype="0" conaffinity="0"/>
      <geom name="qd_recess"    type="box" pos="4.61  0.00  5.20" size="0.06 0.55  0.80" material="raptor_inner_mat" contype="0" conaffinity="0"/>

      <!-- Hinge Fairing Blisters (matched to updated aft/fwd hinge lines) -->
      <geom name="aft_hinge_fairing_l" type="capsule" fromto="{AFT_CFG['hinge_x']:.2f}  {AFT_CFG['hinge_y']:.2f} {AFT_CFG['root_z0']:.2f} {AFT_CFG['hinge_x']:.2f}  {AFT_CFG['hinge_y']:.2f} {AFT_CFG['root_z1']:.2f}" size="0.36" material="ship_dark_steel_mat" contype="0" conaffinity="0"/>
      <geom name="aft_hinge_fairing_r" type="capsule" fromto="{AFT_CFG['hinge_x']:.2f} -{AFT_CFG['hinge_y']:.2f} {AFT_CFG['root_z0']:.2f} {AFT_CFG['hinge_x']:.2f} -{AFT_CFG['hinge_y']:.2f} {AFT_CFG['root_z1']:.2f}" size="0.36" material="ship_dark_steel_mat" contype="0" conaffinity="0"/>
      <geom name="fwd_hinge_fairing_l" type="capsule" fromto="{FWD_CFG['hinge_x']:.2f}  {fwd_y0:.4f} {FWD_CFG['root_z0']:.2f} {FWD_CFG['hinge_x']:.2f}  {fwd['y3_world']:.4f} {FWD_CFG['root_z1']:.2f}" size="0.34" material="ship_dark_steel_mat" contype="0" conaffinity="0"/>
      <geom name="fwd_hinge_fairing_r" type="capsule" fromto="{FWD_CFG['hinge_x']:.2f} -{fwd_y0:.4f} {FWD_CFG['root_z0']:.2f} {FWD_CFG['hinge_x']:.2f} -{fwd['y3_world']:.4f} {FWD_CFG['root_z1']:.2f}" size="0.34" material="ship_dark_steel_mat" contype="0" conaffinity="0"/>

      <!-- Structural Catch Pins (z_b=34.40 m, r=0.26 m -> flush on z=110.00 m rails) -->
      <geom name="catch_pin_collar_l" type="cylinder" fromto="0  4.40 34.40 0  4.85 34.40" size="0.44" material="ship_dark_steel_mat" contype="0" conaffinity="0"/>
      <geom name="catch_pin_left"     type="capsule"  fromto="0  4.50 34.40 0  5.85 34.40" size="0.26" material="catch_pin_mat"
            contype="1" conaffinity="1" condim="6" friction="1.15 0.05 0.01" solref="0.02 1.2"/>
      <geom name="catch_pin_collar_r" type="cylinder" fromto="0 -4.40 34.40 0 -4.85 34.40" size="0.44" material="ship_dark_steel_mat" contype="0" conaffinity="0"/>
      <geom name="catch_pin_right"    type="capsule"  fromto="0 -4.50 34.40 0 -5.85 34.40" size="0.26" material="catch_pin_mat"
            contype="1" conaffinity="1" condim="6" friction="1.15 0.05 0.01" solref="0.02 1.2"/>

      <!-- RCS Pods -->
      <geom name="rcs_pod_fwd_l" type="box" pos="1.80  3.60 40.80" size="0.24 0.18 0.36" material="rcs_nozzle_mat" contype="0" conaffinity="0"/>
      <geom name="rcs_pod_fwd_r" type="box" pos="1.80 -3.60 40.80" size="0.24 0.18 0.36" material="rcs_nozzle_mat" contype="0" conaffinity="0"/>
      <geom name="rcs_pod_aft_l" type="box" pos="2.80  3.48  8.20" size="0.26 0.20 0.42" material="rcs_nozzle_mat" contype="0" conaffinity="0"/>
      <geom name="rcs_pod_aft_r" type="box" pos="2.80 -3.48  8.20" size="0.26 0.20 0.42" material="rcs_nozzle_mat" contype="0" conaffinity="0"/>

      <!-- Visible Hollow Flared Raptor 3 SL (x3) & RVac (x3) Cluster -->
{chr(10).join(eng_lines)}

      <!-- Reference / GNC / Aero Sites -->
      <site name="pin_center_site" pos="0.00  0.00 34.40" size="0.22" rgba="1.0 0.3 0.1 0.85" group="3"/>
      <site name="pin_left_site"   pos="0.00  5.30 34.40" size="0.16" rgba="1.0 0.6 0.1 0.85" group="3"/>
      <site name="pin_right_site"  pos="0.00 -5.30 34.40" size="0.16" rgba="1.0 0.6 0.1 0.85" group="3"/>
      <site name="imu_site"        pos="0.00  0.00 38.00" size="0.20" rgba="0.1 1.0 0.3 0.90" group="3"/>
      <site name="com_ref_site"    pos="-0.37 0.00 19.74" size="0.25" rgba="0.2 0.7 1.0 0.90" group="3"/>
      <site name="aero_belly_cp"   pos="-4.59 0.00 22.80" size="0.25" rgba="1.0 0.2 0.8 0.85" group="3"/>
      <site name="hdr_lox_site"    pos="0.00  0.00 47.00" size="0.30" rgba="0.2 0.6 1.0 0.55" group="3"/>
      <site name="hdr_ch4_site"    pos="0.00  0.00 41.50" size="0.28" rgba="0.9 0.7 0.2 0.55" group="3"/>
      <site name="rcs_fwd_l_site"  pos="1.95  3.75 40.80" size="0.14" rgba="0.8 0.9 1.0 0.80" group="3"/>
      <site name="rcs_fwd_r_site"  pos="1.95 -3.75 40.80" size="0.14" rgba="0.8 0.9 1.0 0.80" group="3"/>
      <site name="rcs_aft_l_site"  pos="2.95  3.65  8.20" size="0.14" rgba="0.8 0.9 1.0 0.80" group="3"/>
      <site name="rcs_aft_r_site"  pos="2.95 -3.65  8.20" size="0.14" rgba="0.8 0.9 1.0 0.80" group="3"/>

      <!-- Prefixed Ship Cameras -->
      <camera name="cam_ship_chase"      pos="58 -46 30"    xyaxes="0.62 0.78 0 -0.05 0.04 1"            fovy="44"/>
      <camera name="cam_ship_belly"      pos="-42 0 26"     xyaxes="0 -1 0 0 0 1"                        fovy="48"/>
      <camera name="cam_ship_tps"        pos="-28 -18 28"   xyaxes="0.54 -0.84 0 0.08 0.05 1"            fovy="45"/>
      <camera name="cam_ship_engines"    pos="4.5 -7.2 -9.2" xyaxes="0.8480 0.5300 0 0.4224 -0.6758 0.6041" fovy="52"/>
      <camera name="cam_ship_engines_up" pos="0.0 -2.5 -11.5" xyaxes="0.0 0.9833 -0.1821 1.0 0.0 0.0"     fovy="50"/>
      <camera name="cam_ship_flap_fwd"   pos="12 18 44"     xyaxes="-0.83 0.55 0 -0.08 -0.12 0.99"       fovy="42"/>
      <camera name="cam_ship_pins"       pos="18 0 36"      xyaxes="0 1 0 -0.10 0 0.995"                 fovy="38"/>

      <!-- Aft & Forward Flaps (world-frame defined, mirror symmetric) -->
{flap_body_xml("flap_aft_left",  "flap_al_joint", "flap_al_aero_site", "flap_aft_left_mesh",
               (AFT_CFG["hinge_x"], +AFT_CFG["hinge_y"], AFT_CFG["root_z0"]), "", "0 0 1", "85000", "20000", aft, AFT_CFG, +1.0)}
{flap_body_xml("flap_aft_right", "flap_ar_joint", "flap_ar_aero_site", "flap_aft_right_mesh",
               (AFT_CFG["hinge_x"], -AFT_CFG["hinge_y"], AFT_CFG["root_z0"]), "", "0 0 -1", "85000", "20000", aft, AFT_CFG, -1.0)}
{flap_body_xml("flap_fwd_left",  "flap_fl_joint", "flap_fl_aero_site", "flap_fwd_left_mesh",
               (FWD_CFG["hinge_x"], +fwd_y0, FWD_CFG["root_z0"]), ql, "0 0 1", "22000", "4000", fwd, FWD_CFG, +1.0)}
{flap_body_xml("flap_fwd_right", "flap_fr_joint", "flap_fr_aero_site", "flap_fwd_right_mesh",
               (FWD_CFG["hinge_x"], -fwd_y0, FWD_CFG["root_z0"]), qr, "0 0 -1", "22000", "4000", fwd, FWD_CFG, -1.0)}
    </body>
  </worldbody>

  <contact>
    <exclude body1="ship_v3"       body2="flap_aft_left"/>
    <exclude body1="ship_v3"       body2="flap_aft_right"/>
    <exclude body1="ship_v3"       body2="flap_fwd_left"/>
    <exclude body1="ship_v3"       body2="flap_fwd_right"/>
    <exclude body1="flap_aft_left" body2="flap_aft_right"/>
    <exclude body1="flap_fwd_left" body2="flap_fwd_right"/>
  </contact>

  <actuator>
    <position name="act_flap_al" joint="flap_al_joint" kp="2.0e7" kv="1.3e6" ctrlrange="-1.40 0.35" forcerange="-2.0e6 2.0e6"/>
    <position name="act_flap_ar" joint="flap_ar_joint" kp="2.0e7" kv="1.3e6" ctrlrange="-1.40 0.35" forcerange="-2.0e6 2.0e6"/>
    <position name="act_flap_fl" joint="flap_fl_joint" kp="4.5e6" kv="2.8e5" ctrlrange="-1.40 0.35" forcerange="-5.5e5 5.5e5"/>
    <position name="act_flap_fr" joint="flap_fr_joint" kp="4.5e6" kv="2.8e5" ctrlrange="-1.40 0.35" forcerange="-5.5e5 5.5e5"/>
  </actuator>

  <sensor>
    <accelerometer name="imu_accel"   site="imu_site"/>
    <gyro          name="imu_gyro"    site="imu_site"/>
    <framepos      name="ship_pos"    objtype="site" objname="pin_center_site"/>
    <framequat     name="ship_quat"   objtype="body" objname="ship_v3"/>
    <framelinvel   name="ship_vel"    objtype="site" objname="pin_center_site"/>
    <jointpos      name="flap_al_pos" joint="flap_al_joint"/>
    <jointpos      name="flap_ar_pos" joint="flap_ar_joint"/>
    <jointpos      name="flap_fl_pos" joint="flap_fl_joint"/>
    <jointpos      name="flap_fr_pos" joint="flap_fr_joint"/>
    <jointvel      name="flap_al_vel" joint="flap_al_joint"/>
    <jointvel      name="flap_ar_vel" joint="flap_ar_joint"/>
    <jointvel      name="flap_fl_vel" joint="flap_fl_joint"/>
    <jointvel      name="flap_fr_vel" joint="flap_fr_joint"/>
  </sensor>
</mujoco>
"""
    out = Path(__file__).parent / "ship_v3.xml"
    out.write_text(xml, encoding="utf-8")
    print(f"Wrote {out} ({len(xml)} bytes)")


if __name__ == "__main__":
    build()