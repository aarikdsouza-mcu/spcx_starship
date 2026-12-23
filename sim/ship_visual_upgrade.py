"""Idempotent visual & camera upgrader for Block 3 Ship V3 and Booster hot-stage ring."""
from __future__ import annotations

import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np


def _xyaxes(pos: tuple[float, float, float], target: tuple[float, float, float]) -> str:
    """Exact orthonormal MuJoCo camera xyaxes (camera looks along local -Z)."""
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - p
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_hint))) > 0.96:
        up_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_hint)
    right /= max(float(np.linalg.norm(right)), 1e-9)
    up = np.cross(right, fwd)
    return " ".join(f"{v:.6f}" for v in (*right, *up))


def _add_geom(parent: ET.Element, **attrs: object) -> ET.Element:
    base = {"contype": "0", "conaffinity": "0", "group": "1"}
    for k, v in attrs.items():
        base[k] = str(v)
    return ET.SubElement(parent, "geom", base)


def _add_cam(
    parent: ET.Element,
    name: str,
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
    fovy: float,
) -> ET.Element:
    return ET.SubElement(
        parent,
        "camera",
        {
            "name": name,
            "pos": f"{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}",
            "xyaxes": _xyaxes(pos, target),
            "fovy": f"{fovy:.1f}",
        },
    )


def _nose_radius(u: float, R: float = 4.5) -> float:
    """Smooth Block 3 ogive profile from u=0 (barrel join) to u=1 (tip)."""
    u = float(np.clip(u, 0.0, 1.0))
    return R * max(0.0, 1.0 - u ** 1.85) ** 0.57


def _populate_ship_v3(ship_body: ET.Element) -> None:
    # Remove previous Ship geoms/cameras so rebuilds are clean and idempotent
    for child in list(ship_body):
        if child.tag in ("geom", "camera"):
            ship_body.remove(child)

    R = 4.5
    barrel_h = 35.6
    nose_h = 16.5
    # Colors
    ss_bright = "0.78 0.80 0.84 1"
    ss_mid = "0.68 0.70 0.74 1"
    ss_weld = "0.52 0.54 0.58 1"
    ss_frost = "0.86 0.90 0.94 1"
    tps_a = "0.068 0.070 0.076 1"
    tps_b = "0.092 0.096 0.104 1"
    dark_metal = "0.17 0.18 0.21 1"
    gunmetal = "0.34 0.36 0.40 1"
    rvac_metal = "0.44 0.46 0.52 1"
    nozzle_in = "0.06 0.06 0.08 1"
    rcs_metal = "0.58 0.60 0.66 1"

    # --- 1. Aft thrust puck & recessed 3 SL + 3 RVac Raptor 3 cluster ---
    _add_geom(ship_body, name="ship_aft_skirt_ring", type="cylinder",
              pos="0 0 2.70", size="4.48 1.45", rgba=dark_metal)
    _add_geom(ship_body, name="ship_aft_heat_puck", type="cylinder",
              pos="0 0 1.45", size="4.32 0.28", rgba=tps_a)

    # 3 x SL Raptor 3 (r = 1.45 m)
    for i, deg in enumerate((0.0, 120.0, 240.0)):
        th = math.radians(deg)
        cx, cy = 1.45 * math.cos(th), 1.45 * math.sin(th)
        _add_geom(ship_body, name=f"ship_sl_{i}_power", type="cylinder",
                  pos=f"{cx:.3f} {cy:.3f} 1.25", size="0.38 0.35", rgba=dark_metal)
        _add_geom(ship_body, name=f"ship_sl_{i}_bell", type="cylinder",
                  pos=f"{cx:.3f} {cy:.3f} 0.58", size="0.66 0.58", rgba=gunmetal)
        _add_geom(ship_body, name=f"ship_sl_{i}_lip", type="cylinder",
                  pos=f"{cx:.3f} {cy:.3f} 0.04", size="0.69 0.05", rgba=nozzle_in)

    # 3 x RVac Raptor 3 (r = 3.05 m)
    for i, deg in enumerate((60.0, 180.0, 300.0)):
        th = math.radians(deg)
        cx, cy = 3.05 * math.cos(th), 3.05 * math.sin(th)
        _add_geom(ship_body, name=f"ship_rvac_{i}_neck", type="cylinder",
                  pos=f"{cx:.3f} {cy:.3f} 1.38", size="0.62 0.28", rgba=dark_metal)
        _add_geom(ship_body, name=f"ship_rvac_{i}_upper", type="cylinder",
                  pos=f"{cx:.3f} {cy:.3f} 0.90", size="0.98 0.32", rgba=rvac_metal)
        _add_geom(ship_body, name=f"ship_rvac_{i}_bell", type="cylinder",
                  pos=f"{cx:.3f} {cy:.3f} 0.38", size="1.18 0.34", rgba=gunmetal)
        _add_geom(ship_body, name=f"ship_rvac_{i}_lip", type="cylinder",
                  pos=f"{cx:.3f} {cy:.3f} 0.06", size="1.20 0.06", rgba=nozzle_in)

    # --- 2. Stainless barrel + cryo frost bands + weld rings ---
    _add_geom(ship_body, name="ship_barrel_lower", type="cylinder",
              pos="0 0 2.15", size="4.50 2.15", rgba=ss_mid)
    _add_geom(ship_body, name="ship_barrel_lox", type="cylinder",
              pos="0 0 12.20", size="4.50 8.00", rgba=ss_frost)       # LOX 4.2-20.2 m
    _add_geom(ship_body, name="ship_barrel_common", type="cylinder",
              pos="0 0 20.40", size="4.52 0.22", rgba=ss_weld)
    _add_geom(ship_body, name="ship_barrel_ch4", type="cylinder",
              pos="0 0 27.10", size="4.50 6.50", rgba=ss_frost)       # CH4 20.6-33.6 m
    _add_geom(ship_body, name="ship_barrel_payload", type="cylinder",
              pos="0 0 34.60", size="4.50 1.00", rgba=ss_bright)

    for z_ring in (4.2, 8.2, 12.2, 16.2, 24.0, 28.0, 32.0, 35.6):
        _add_geom(ship_body, name=f"ship_weld_{z_ring:.1f}", type="cylinder",
                  pos=f"0 0 {z_ring:.2f}", size="4.515 0.045", rgba=ss_weld)

    # --- 3. Smooth 28-ring ogive nosecone + curved nose cap ---
    n_rings = 28
    dz = nose_h / n_rings
    for k in range(n_rings):
        u0 = k / n_rings
        u1 = (k + 1) / n_rings
        r_mid = max(0.18, 0.5 * (_nose_radius(u0, R) + _nose_radius(u1, R)))
        zc = barrel_h + (k + 0.5) * dz
        col = ss_bright if (k % 2 == 0) else ss_mid
        _add_geom(ship_body, name=f"ship_nose_r{k:02d}", type="cylinder",
                  pos=f"0 0 {zc:.3f}", size=f"{r_mid:.3f} {0.53 * dz:.3f}", rgba=col)
    _add_geom(ship_body, name="ship_nose_cap", type="ellipsoid",
              pos="0 0 51.85", size="0.52 0.52 0.35", rgba=ss_bright)

    # --- 4. Curved hexagonal-band -X TPS windward heatshield (barrel + nosecone) ---
    n_strips = 9
    for si in range(n_strips):
        ang_deg = 180.0 + (-88.0 + si * (176.0 / (n_strips - 1)))
        ang = math.radians(ang_deg)
        col = tps_a if (si % 2 == 0) else tps_b
        # Barrel tile strips
        bx = (R + 0.045) * math.cos(ang)
        by = (R + 0.045) * math.sin(ang)
        _add_geom(
            ship_body,
            name=f"ship_tps_barrel_{si}",
            type="box",
            pos=f"{bx:.3f} {by:.3f} 18.90",
            euler=f"0 0 {ang:.4f}",
            size="0.065 0.80 16.70",
            rgba=col,
        )
        # Segmented nosecone TPS tile strips following the ogive curve
        for ni in range(7):
            u_mid = (ni + 0.5) / 7.0
            r_n = _nose_radius(u_mid, R) + 0.04
            nx = r_n * math.cos(ang)
            ny = r_n * math.sin(ang)
            nz = barrel_h + u_mid * nose_h
            # Slope angle tilting strip inward toward +Z nose axis
            r_a = _nose_radius(max(0.0, u_mid - 0.05), R)
            r_b = _nose_radius(min(1.0, u_mid + 0.05), R)
            slope = math.atan2(r_a - r_b, 0.10 * nose_h)
            w_tile = max(0.18, 0.80 * (r_n / R))
            _add_geom(
                ship_body,
                name=f"ship_tps_nose_{si}_{ni}",
                type="box",
                pos=f"{nx:.3f} {ny:.3f} {nz:.3f}",
                euler=f"0 {-slope:.4f} {ang:.4f}",
                size=f"0.065 {w_tile:.3f} {0.56 * (nose_h / 7.0):.3f}",
                rgba=(tps_b if (si + ni) % 2 == 0 else tps_a),
            )
    _add_geom(ship_body, name="ship_tps_nosecap", type="ellipsoid",
              pos="-0.12 0 51.80", size="0.54 0.54 0.42", rgba=tps_a)

    # --- 5. Leeward +X Block 3 details (raceways, Pez dispenser, QD, catch pins) ---
    for sgn, lbl in ((1.0, "port"), (-1.0, "stbd")):
        _add_geom(ship_body, name=f"ship_raceway_{lbl}", type="box",
                  pos=f"4.48 {sgn * 1.15:.2f} 19.50", size="0.16 0.24 14.50", rgba=ss_weld)
        # Forward catch pins on Block 3 Ship
        _add_geom(ship_body, name=f"ship_catch_pin_{lbl}", type="cylinder",
                  pos=f"0.35 {sgn * 4.78:.2f} 31.20", euler="1.5708 0 0",
                  size="0.22 0.34", rgba=dark_metal)

    # Starlink V3 ("Pez") slot perimeter frame on upper leeward barrel
    _add_geom(ship_body, name="ship_pez_door", type="box",
              pos="4.47 0.0 34.90", size="0.10 1.45 0.90", rgba=dark_metal)
    _add_geom(ship_body, name="ship_pez_inner", type="box",
              pos="4.52 0.0 34.90", size="0.06 1.28 0.72", rgba=nozzle_in)
    # Aft QD umbilical panel
    _add_geom(ship_body, name="ship_qd_panel", type="box",
              pos="4.46 0.0 5.80", size="0.18 0.85 1.10", rgba=dark_metal)

    # --- 6. Swept +/-Y hinged flaps (stainless leeward + black TPS windward + fairings) ---
    for sgn, side in ((1.0, "L"), (-1.0, "R")):
        # Forward flap (axial_z_m = 43.0, radial_y = +/-4.9)
        _add_geom(ship_body, name=f"ship_fwd_hinge_{side}", type="capsule",
                  pos=f"-0.35 {sgn * 3.15:.2f} 42.80", euler="0 0.29 0",
                  size="0.28 3.60", rgba=dark_metal)
        _add_geom(ship_body, name=f"ship_fwd_flap_ss_{side}", type="box",
                  pos=f"-0.20 {sgn * 4.75:.2f} 42.80", euler=f"0.0 0.0 {sgn * -0.10:.3f}",
                  size="0.14 2.05 3.30", rgba=ss_mid)
        _add_geom(ship_body, name=f"ship_fwd_flap_tps_{side}", type="box",
                  pos=f"-0.36 {sgn * 4.75:.2f} 42.80", euler=f"0.0 0.0 {sgn * -0.10:.3f}",
                  size="0.09 2.05 3.30", rgba=tps_a)
        _add_geom(ship_body, name=f"ship_fwd_flap_tip_{side}", type="box",
                  pos=f"-0.28 {sgn * 6.50:.2f} 41.60", euler=f"{sgn * 0.42:.3f} 0 0",
                  size="0.18 0.55 2.40", rgba=tps_b)

        # Aft flap (axial_z_m = 8.5, radial_y = +/-5.4)
        _add_geom(ship_body, name=f"ship_aft_hinge_{side}", type="capsule",
                  pos=f"-0.35 {sgn * 4.55:.2f} 8.20", size="0.34 5.20", rgba=dark_metal)
        _add_geom(ship_body, name=f"ship_aft_flap_ss_{side}", type="box",
                  pos=f"-0.20 {sgn * 6.10:.2f} 8.20", size="0.18 2.45 4.85", rgba=ss_mid)
        _add_geom(ship_body, name=f"ship_aft_flap_tps_{side}", type="box",
                  pos=f"-0.39 {sgn * 6.10:.2f} 8.20", size="0.10 2.45 4.85", rgba=tps_a)
        _add_geom(ship_body, name=f"ship_aft_flap_sweep_{side}", type="box",
                  pos=f"-0.29 {sgn * 7.50:.2f} 6.60", euler=f"{sgn * 0.35:.3f} 0 0",
                  size="0.18 1.15 3.60", rgba=tps_b)

    # --- 7. Cold-gas GN2 RCS thruster blister pods (aft z=6.2 m, fwd z=36.2 m) ---
    for grp, zp in (("aft", 6.2), ("fwd", 36.2)):
        for idx, deg in enumerate((45.0, 135.0, 225.0, 315.0)):
            th = math.radians(deg)
            px, py = 4.56 * math.cos(th), 4.56 * math.sin(th)
            _add_geom(ship_body, name=f"rcs_cg_ship_{grp}_{idx}", type="box",
                      pos=f"{px:.3f} {py:.3f} {zp:.2f}", euler=f"0 0 {th:.4f}",
                      size="0.16 0.24 0.38", rgba=rcs_metal)

    # --- 8. Live Ship-attached cameras (ride with Ship during launch & separation!) ---
    # Local z = 0 is Ship nozzle exit plane; z = -1.65 is center of open hot-stage truss ring
    _add_cam(ship_body, "cam_ship_skirt_hs_ring", (5.2, -3.0, 2.2), (0.0, 0.0, -1.65), 64.0)
    _add_cam(ship_body, "cam_ship_flap_to_ring", (6.8, -5.8, 12.5), (0.0, 0.0, -1.65), 60.0)
    _add_cam(ship_body, "cam_ship_rvac_bay", (3.6, -2.1, -0.9), (0.0, 0.0, 0.9), 72.0)
    _add_cam(ship_body, "cam_ship_tps_belly", (-16.0, -12.0, 24.0), (0.0, 0.0, 24.0), 58.0)
    _add_cam(ship_body, "cam_ship_pez_horizon", (6.2, -1.2, 36.2), (18.0, 4.0, 28.0), 66.0)
    _add_cam(ship_body, "cam_ship_nose_nadir", (5.8, -3.6, 48.0), (0.0, 0.0, 0.0), 64.0)


def _populate_booster_hs_and_rcs(booster_body: ET.Element) -> None:
    # Remove only our previous rcs_cg_ / cam_hs_ additions (never touch physics/test geoms)
    for child in list(booster_body):
        nm = child.attrib.get("name", "")
        if nm.startswith(("rcs_cg_booster_", "cam_hs_")):
            booster_body.remove(child)

    # 4 upper-collar cold-gas GN2 thruster blisters (45/135/225/315 deg, below 69 m truss)
    for idx, deg in enumerate((45.0, 135.0, 225.0, 315.0)):
        th = math.radians(deg)
        px, py = 4.58 * math.cos(th), 4.58 * math.sin(th)
        _add_geom(booster_body, name=f"rcs_cg_booster_pod_{idx}", type="box",
                  pos=f"{px:.3f} {py:.3f} 66.50", euler=f"0 0 {th:.4f}",
                  size="0.18 0.28 0.48", rgba="0.56 0.58 0.64 1")
        _add_geom(booster_body, name=f"rcs_cg_booster_noz_{idx}", type="cylinder",
                  pos=f"{(4.76 * math.cos(th)):.3f} {(4.76 * math.sin(th)):.3f} 66.50",
                  euler=f"0 1.5708 {th:.4f}",
                  size="0.11 0.09", rgba="0.14 0.15 0.18 1")

    # Live Booster-attached hot-stage ring cameras (unique names — never clash with cam_aft_engines!)
    _add_cam(booster_body, "cam_hs_booster_up", (3.7, -2.1, 68.3), (0.0, 0.0, 72.6), 74.0)
    _add_cam(booster_body, "cam_hs_ring_edge", (8.8, -5.0, 70.65), (0.0, 0.0, 70.65), 62.0)


def upgrade_models(
    world_path: Path = Path("sim/models/world_v3.xml"),
    booster_path: Path = Path("sim/models/booster_v3.xml"),
) -> None:
    if not world_path.exists():
        raise SystemExit(f"[ABORT] Missing {world_path}")

    wbak = world_path.with_suffix(".xml.bak_hs_rcs")
    if not wbak.exists():
        shutil.copyfile(world_path, wbak)

    wtree = ET.parse(world_path)
    wroot = wtree.getroot()
    worldbody = wroot.find("worldbody")
    if worldbody is None:
        raise SystemExit("[ABORT] No <worldbody> in world_v3.xml")

    ship_body = next((b for b in worldbody.findall("body") if b.attrib.get("name") == "ship"), None)
    if ship_body is None:
        raise SystemExit("[ABORT] Could not find <body name='ship'> in world_v3.xml")
    _populate_ship_v3(ship_body)

    # Static world camera dead-centered on the pad hot-stage ring (48.45 + 70.65 = 119.10 m)
    for child in list(worldbody):
        if child.tag == "camera" and child.attrib.get("name") == "cam_hs_ring_pad":
            worldbody.remove(child)
    _add_cam(worldbody, "cam_hs_ring_pad", (34.0, -38.0, 118.2), (0.0, 0.0, 119.10), 48.0)

    booster_in_world = next((b for b in worldbody.iter("body") if b.attrib.get("name") == "booster"), None)
    booster_updated = "none"
    if booster_in_world is not None:
        _populate_booster_hs_and_rcs(booster_in_world)
        booster_updated = str(world_path)
    elif booster_path.exists():
        bbak = booster_path.with_suffix(".xml.bak_hs_rcs")
        if not bbak.exists():
            shutil.copyfile(booster_path, bbak)
        btree = ET.parse(booster_path)
        broot = btree.getroot()
        b_body = next((b for b in broot.iter("body") if b.attrib.get("name") == "booster"), None)
        if b_body is not None:
            _populate_booster_hs_and_rcs(b_body)
            ET.indent(btree, space="  ")
            btree.write(booster_path, encoding="utf-8", xml_declaration=True)
            booster_updated = str(booster_path)

    ET.indent(wtree, space="  ")
    wtree.write(world_path, encoding="utf-8", xml_declaration=True)
    print(f"[OK] Upgraded Ship V3 (28-ring ogive + curved TPS + flaps + 6 cams) in {world_path}")
    print(f"[OK] Added Booster cold-gas pods + 2 hot-stage ring cams in {booster_updated}")


if __name__ == "__main__":
    upgrade_models()
