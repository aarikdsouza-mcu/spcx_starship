import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco

ROOT = Path.cwd()
SHIP_XML = ROOT / "sim" / "models" / "ship_v3.xml"
WORLD_XML = ROOT / "sim" / "models" / "world_v3.xml"

FWD_DIHEDRAL_DEG = 140.0  # Included leeward angle between left & right fwd flaps (±70° from +X_b)
R_HULL = 4.50
Z_BARREL = 36.10
L_NOSE = 16.00

for p in (SHIP_XML, WORLD_XML):
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}")
    bak = p.with_suffix(p.suffix + ".bak_pre_parabolic_rcs")
    if not bak.exists():
        shutil.copy2(p, bak)
        print(f"[BAK] {bak}")


def indent_xml(elem, level=0):
    i = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        for child in elem:
            indent_xml(child, level + 1)
        if not child.tail or not child.tail.strip():
            child.tail = i
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = i


def fmt(vals, prec=4):
    return " ".join(f"{v:.{prec}f}" for v in vals)


def vec_norm(v):
    a = np.asarray(v, dtype=float)
    return a / np.linalg.norm(a)


def nose_radius(z):
    u = (z - Z_BARREL) / L_NOSE
    return R_HULL * math.sqrt(max(0.0, 1.0 - u * u))


def nose_dr_dz(z):
    r = max(1e-6, nose_radius(z))
    return -(R_HULL ** 2 / L_NOSE ** 2) * (z - Z_BARREL) / r


def parse_vec(s, default=(0.0, 0.0, 0.0)):
    if not s:
        return np.array(default, dtype=float)
    return np.array([float(x) for x in s.split()], dtype=float)


def euler_quat_z_deg(deg):
    rad = math.radians(deg)
    return f"{math.cos(rad / 2):.6f} 0 0 {math.sin(rad / 2):.6f}"


def rao_bezier_stations(r_throat, z_throat, r_exit, z_exit, theta_n_deg, theta_e_deg, m_bands):
    tn = math.tan(math.radians(theta_n_deg))
    te = math.tan(math.radians(theta_e_deg))
    z_c = (r_exit - r_throat - z_throat * tn + z_exit * te) / (te - tn)
    r_c = r_throat + (z_throat - z_c) * tn
    assert z_exit < z_c < z_throat and r_throat < r_c < r_exit
    pts = []
    for i in range(m_bands + 1):
        t = i / m_bands
        r = (1 - t) ** 2 * r_throat + 2 * (1 - t) * t * r_c + t ** 2 * r_exit
        z = (1 - t) ** 2 * z_throat + 2 * (1 - t) * t * z_c + t ** 2 * z_exit
        pts.append((r, z))
    return pts


def make_band_vertices(r0, z0, r1, z1, n_seg, wall_t):
    c = math.cos(math.pi / n_seg)
    s = math.sin(math.pi / n_seg)
    ht = 0.5 * wall_t
    verts = []
    for r, z in ((r0 - ht, z0), (r0 + ht, z0), (r1 - ht, z1), (r1 + ht, z1)):
        verts.extend([r * c, -r * s, z, r * c, r * s, z])
    return " ".join(f"{v:.5f}" for v in verts)


def ensure_material(asset, name, rgba, specular="0.6", shininess="0.5", reflectance="0.1", emission="0"):
    for m in asset.findall("material"):
        if m.get("name") == name:
            return
    ET.SubElement(
        asset,
        "material",
        {
            "name": name,
            "rgba": rgba,
            "specular": specular,
            "shininess": shininess,
            "reflectance": reflectance,
            "emission": emission,
        },
    )


def find_ship_root_body(worldbody):
    bodies = worldbody.findall("body")
    if not bodies:
        raise RuntimeError("No top-level <body> in ship_v3.xml")
    return bodies[0]


def collect_body_z_and_engine_hosts(root_body):
    hosts = []

    def walk(body, parent_offset, is_root=False):
        bpos = np.zeros(3) if is_root else parse_vec(body.get("pos"))
        world_off = parent_offset + bpos
        sl_geoms = [
            g for g in body.findall("geom")
            if "sl_bell" in (g.get("mesh") or "") or "sl_bell" in (g.get("name") or "")
        ]
        rv_geoms = [
            g for g in body.findall("geom")
            if "rvac_bell" in (g.get("mesh") or "") or "rvac_bell" in (g.get("name") or "")
        ]
        for g in list(body.findall("geom")):
            if (g.get("name") or "").startswith(("sl_para_", "rvac_para_", "sl_lip_", "rvac_lip_", "rvac_hoop_", "sl_neck_", "rvac_neck_")):
                body.remove(g)
        if sl_geoms:
            hosts.append(("sl", body, world_off, sl_geoms))
        if rv_geoms:
            hosts.append(("rvac", body, world_off, rv_geoms))
        for child in body.findall("body"):
            walk(child, world_off, is_root=False)

    walk(root_body, np.zeros(3), is_root=True)
    return hosts


def apply_fwd_flap_dihedral(ship_body, dihedral_deg=140.0):
    az_rad = math.radians(0.5 * dihedral_deg)
    ca, sa = math.cos(az_rad), math.sin(az_rad)
    updated_bodies = []

    for body in ship_body.findall("body"):
        nm = (body.get("name") or "").lower()
        if "fwd" not in nm or "flap" not in nm:
            continue
        p_old = parse_vec(body.get("pos"))
        if "left" in nm or "_l" in nm or p_old[1] > 0:
            s = +1.0
        elif "right" in nm or "_r" in nm or p_old[1] < 0:
            s = -1.0
        else:
            continue

        z_pos = float(p_old[2])
        # Handle either bottom-anchored (z~37.8 m) or mid-anchored (z~42.0 m) flap bodies
        z_mid = z_pos + 4.20 if z_pos < 40.0 else z_pos
        r_m = nose_radius(z_mid)
        slope = nose_dr_dz(z_mid)
        r_pos = r_m + slope * (z_pos - z_mid)

        body.set("pos", fmt([r_pos * ca, s * r_pos * sa, z_pos], 4))

        e_z = vec_norm([slope * ca, s * slope * sa, 1.0])
        e_x = np.array([sa, -s * ca, 0.0])  # points leeward (+X_b side)
        e_y = vec_norm(np.cross(e_z, e_x))  # right-handed: left +Y outward, right -Y outward

        # Safety check if a right flap was authored with positive local +Y outward (axis +Z)
        j = body.find("joint")
        j_ax = parse_vec(j.get("axis"), (0.0, 0.0, 1.0)) if j is not None else np.array([0.0, 0.0, 1.0])
        if s < 0 and j_ax[2] > 0:
            e_x = -e_x
            e_y = -e_y

        for attr in ("quat", "euler", "axisangle"):
            body.attrib.pop(attr, None)
        body.set("xyaxes", fmt(list(e_x) + list(e_y), 6))
        updated_bodies.append((body.get("name"), s, z_pos, r_pos))

    # Relocate any forward-flap hinge fairing geoms mounted directly on ship_body
    moved_fairings = []
    for g in ship_body.findall("geom"):
        gn = (g.get("name") or "").lower()
        if ("fwd" in gn and ("fairing" in gn or "hinge" in gn)) and not gn.startswith("rcs_"):
            if "fromto" in g.attrib:
                vals = [float(x) for x in g.get("fromto").split()]
                r0 = math.hypot(vals[0], vals[1])
                r1 = math.hypot(vals[3], vals[4])
                s = 1.0 if (vals[1] + vals[4]) >= 0 else -1.0
                new_ft = [r0 * ca, s * r0 * sa, vals[2], r1 * ca, s * r1 * sa, vals[5]]
                g.set("fromto", fmt(new_ft, 4))
                moved_fairings.append(g.get("name"))
            elif "pos" in g.attrib:
                vals = parse_vec(g.get("pos"))
                r = math.hypot(vals[0], vals[1])
                if r > 1.0:
                    s = 1.0 if vals[1] >= 0 else -1.0
                    g.set("pos", fmt([r * ca, s * r * sa, vals[2]], 4))
                    moved_fairings.append(g.get("name"))

    print(f"[FLAPS] Set {len(updated_bodies)} fwd flaps to {dihedral_deg:.1f}° leeward dihedral (±{0.5 * dihedral_deg:.1f}° from +X_b):")
    for bname, s, zp, rp in updated_bodies:
        print(f"        {bname}: pos=({rp * ca:.3f}, {s * rp * sa:+.3f}, {zp:.2f})")
    if moved_fairings:
        print(f"[FLAPS] Relocated fwd fairing/hinge geoms: {moved_fairings}")
    else:
        print("[FLAPS] No separate fwd fairing geoms found on ship root body (child fairings moved with flap body).")


# 1) Parse ship_v3.xml
ship_tree = ET.parse(SHIP_XML)
ship_root = ship_tree.getroot()
asset = ship_root.find("asset")
if asset is None:
    asset = ET.Element("asset")
    ship_root.insert(0, asset)
worldbody = ship_root.find("worldbody")
ship_body = find_ship_root_body(worldbody)

ensure_material(asset, "mat_raptor_parabolic", "0.24 0.25 0.27 1", specular="0.72", shininess="0.62", reflectance="0.16")
ensure_material(asset, "mat_raptor_throat", "0.33 0.34 0.36 1", specular="0.65", shininess="0.55", reflectance="0.12")
ensure_material(asset, "mat_raptor_lip", "0.42 0.43 0.46 1", specular="0.80", shininess="0.70", reflectance="0.20")
ensure_material(asset, "mat_rcs_pod", "0.56 0.58 0.61 1", specular="0.75", shininess="0.68", reflectance="0.22")
ensure_material(asset, "mat_rcs_nozzle", "0.17 0.18 0.20 1", specular="0.58", shininess="0.52", reflectance="0.10")
ensure_material(asset, "mat_rcs_bore", "0.03 0.03 0.04 1", specular="0.05", shininess="0.10", reflectance="0.00")

# 2) Build Rao parabolic bell meshes (SL: 16x6, RVac: 20x7)
SL_N, SL_M, SL_T = 16, 6, 0.022
RV_N, RV_M, RV_T = 20, 7, 0.026
sl_stations = rao_bezier_stations(0.185, 2.28, 0.650, 0.30, 36.0, 5.0, SL_M)
rv_stations = rao_bezier_stations(0.220, 2.72, 1.150, 0.20, 44.0, 5.0, RV_M)

for m in list(asset.findall("mesh")):
    mn = m.get("name") or ""
    if mn.startswith(("sl_bell_seg", "rvac_bell_seg", "sl_bell_b", "rvac_bell_b")):
        asset.remove(m)

for i in range(SL_M):
    r0, z0 = sl_stations[i]
    r1, z1 = sl_stations[i + 1]
    ET.SubElement(asset, "mesh", {
        "name": f"sl_bell_b{i}",
        "vertex": make_band_vertices(r0, z0, r1, z1, SL_N, SL_T),
    })

for i in range(RV_M):
    r0, z0 = rv_stations[i]
    r1, z1 = rv_stations[i + 1]
    ET.SubElement(asset, "mesh", {
        "name": f"rvac_bell_b{i}",
        "vertex": make_band_vertices(r0, z0, r1, z1, RV_N, RV_T),
    })

# 3) Replace straight engine bells inside existing body hierarchy
hosts = collect_body_z_and_engine_hosts(ship_body)
sl_centers_seen = []
rv_centers_seen = []

if not hosts:
    print("[WARN] No existing sl_bell/rvac_bell geoms found; placing default 3 SL + 3 RVac on root ship body.")
    for k, ang in enumerate((0, 120, 240)):
        cx, cy = 1.20 * math.cos(math.radians(ang)), 1.20 * math.sin(math.radians(ang))
        sl_centers_seen.append((k, ship_body, cx, cy, 0.0))
    for k, ang in enumerate((60, 180, 300)):
        cx, cy = 3.08 * math.cos(math.radians(ang)), 3.08 * math.sin(math.radians(ang))
        rv_centers_seen.append((k, ship_body, cx, cy, 0.0))
else:
    for kind, body, world_off, old_geoms in hosts:
        groups = {}
        for g in old_geoms:
            p = parse_vec(g.get("pos"))
            key = (round(float(p[0]), 2), round(float(p[1]), 2))
            groups.setdefault(key, []).append(g)
            body.remove(g)
        for (cx, cy), _ in sorted(groups.items()):
            if kind == "sl":
                sl_centers_seen.append((len(sl_centers_seen), body, cx, cy, float(world_off[2])))
            else:
                rv_centers_seen.append((len(rv_centers_seen), body, cx, cy, float(world_off[2])))


def attach_parabolic_bell(kind, idx, body, cx, cy, body_z_off):
    if kind == "sl":
        n_seg, m_bands, stations, r_exit, z_exit, lip_r, neck_r0, neck_z1 = (
            SL_N, SL_M, sl_stations, 0.650, 0.30, 0.018, 0.33, 2.48
        )
        prefix, lip_prefix, neck_name = f"sl_para_{idx}", f"sl_lip_{idx}", f"sl_neck_{idx}"
    else:
        n_seg, m_bands, stations, r_exit, z_exit, lip_r, neck_r0, neck_z1 = (
            RV_N, RV_M, rv_stations, 1.150, 0.20, 0.022, 0.42, 2.90
        )
        prefix, lip_prefix, neck_name = f"rvac_para_{idx}", f"rvac_lip_{idx}", f"rvac_neck_{idx}"

    z_shift = -body_z_off
    for b in range(m_bands):
        mesh_name = f"{kind}_bell_b{b}"
        for k in range(n_seg):
            ang_deg = k * (360.0 / n_seg)
            ET.SubElement(body, "geom", {
                "name": f"{prefix}_b{b}_s{k}",
                "type": "mesh",
                "mesh": mesh_name,
                "pos": f"{cx:.4f} {cy:.4f} {z_shift:.4f}",
                "quat": euler_quat_z_deg(ang_deg),
                "material": "mat_raptor_parabolic",
                "contype": "0",
                "conaffinity": "0",
            })

    ze = z_exit - body_z_off
    for k in range(n_seg):
        a0 = 2.0 * math.pi * k / n_seg
        a1 = 2.0 * math.pi * (k + 1) / n_seg
        x0, y0 = cx + r_exit * math.cos(a0), cy + r_exit * math.sin(a0)
        x1, y1 = cx + r_exit * math.cos(a1), cy + r_exit * math.sin(a1)
        ET.SubElement(body, "geom", {
            "name": f"{lip_prefix}_{k}",
            "type": "capsule",
            "fromto": f"{x0:.4f} {y0:.4f} {ze:.4f} {x1:.4f} {y1:.4f} {ze:.4f}",
            "size": f"{lip_r:.4f}",
            "material": "mat_raptor_lip",
            "contype": "0",
            "conaffinity": "0",
        })

    zt0 = stations[0][1] - body_z_off
    zt1 = neck_z1 - body_z_off
    ET.SubElement(body, "geom", {
        "name": neck_name,
        "type": "cylinder",
        "fromto": f"{cx:.4f} {cy:.4f} {zt0:.4f} {cx:.4f} {cy:.4f} {zt1:.4f}",
        "size": f"{stations[0][0] + 0.045:.4f}",
        "material": "mat_raptor_throat",
        "contype": "0",
        "conaffinity": "0",
    })
    ET.SubElement(body, "geom", {
        "name": f"{neck_name}_spool",
        "type": "cylinder",
        "fromto": f"{cx:.4f} {cy:.4f} {zt1 - 0.06:.4f} {cx:.4f} {cy:.4f} {zt1 + 0.20:.4f}",
        "size": f"{neck_r0:.4f}",
        "material": "mat_raptor_throat",
        "contype": "0",
        "conaffinity": "0",
    })

    if kind == "rvac":
        for h_idx, s_idx in enumerate((2, 4, 5)):
            rh, zh = stations[s_idx][0] + 0.018, stations[s_idx][1] - body_z_off
            for k in range(n_seg):
                a0 = 2.0 * math.pi * k / n_seg
                a1 = 2.0 * math.pi * (k + 1) / n_seg
                x0, y0 = cx + rh * math.cos(a0), cy + rh * math.sin(a0)
                x1, y1 = cx + rh * math.cos(a1), cy + rh * math.sin(a1)
                ET.SubElement(body, "geom", {
                    "name": f"rvac_hoop_{idx}_{h_idx}_{k}",
                    "type": "capsule",
                    "fromto": f"{x0:.4f} {y0:.4f} {zh:.4f} {x1:.4f} {y1:.4f} {zh:.4f}",
                    "size": "0.010",
                    "material": "mat_raptor_lip",
                    "contype": "0",
                    "conaffinity": "0",
                })


for item in sl_centers_seen:
    attach_parabolic_bell("sl", *item)
for item in rv_centers_seen:
    attach_parabolic_bell("rvac", *item)

print(f"[BELLS] Replaced {len(sl_centers_seen)} SL ({SL_N}x{SL_M}) + {len(rv_centers_seen)} RVac ({RV_N}x{RV_M}) with Rao parabolic contours")

# 4) Set forward flaps to exact 140° leeward dihedral
apply_fwd_flap_dihedral(ship_body, dihedral_deg=FWD_DIHEDRAL_DEG)

# 5) Remove any prior RCS elements and add leeward Starship RCS pods + nozzles + sites
for el in list(ship_body):
    nm = el.get("name") or ""
    if nm.startswith(("rcs_", "cam_ship_rcs_")):
        ship_body.remove(el)


def surf_frame(x, y, z):
    if z > Z_BARREL:
        n = vec_norm([x / (R_HULL ** 2), y / (R_HULL ** 2), (z - Z_BARREL) / (L_NOSE ** 2)])
    else:
        n = vec_norm([x, y, 0.0])
    t_y = vec_norm(np.cross([0.0, 0.0, 1.0], n))
    t_z = vec_norm(np.cross(n, t_y))
    return n, t_y, t_z


def add_rcs_pod(pod_name, pos_surf, fairing_size, nozzles):
    px, py, pz = pos_surf
    n, t_y, t_z = surf_frame(px, py, pz)
    p = np.array([px, py, pz], dtype=float)
    p_pod = p - 0.10 * n
    xyaxes = fmt(list(n) + list(t_y), 5)

    ET.SubElement(ship_body, "geom", {
        "name": f"rcs_pod_{pod_name}",
        "type": "ellipsoid",
        "pos": fmt(p_pod, 4),
        "xyaxes": xyaxes,
        "size": fmt(fairing_size, 3),
        "material": "mat_rcs_pod",
        "contype": "0",
        "conaffinity": "0",
    })

    for noz_name, local_off, e_dir in nozzles:
        e = vec_norm(e_dir)
        dot_n = float(np.dot(e, n))
        assert dot_n > 0.15, f"Plume impingement risk on rcs_{pod_name}_{noz_name}: dot={dot_n:.3f}"
        base = p + 0.11 * n + local_off[0] * t_y + local_off[1] * t_z
        mid = base + 0.09 * e
        tip = base + 0.17 * e
        ET.SubElement(ship_body, "geom", {
            "name": f"rcs_noz_{pod_name}_{noz_name}_a",
            "type": "cylinder",
            "fromto": f"{fmt(base, 4)} {fmt(mid, 4)}",
            "size": "0.068",
            "material": "mat_rcs_nozzle",
            "contype": "0",
            "conaffinity": "0",
        })
        ET.SubElement(ship_body, "geom", {
            "name": f"rcs_noz_{pod_name}_{noz_name}_b",
            "type": "cylinder",
            "fromto": f"{fmt(mid, 4)} {fmt(tip, 4)}",
            "size": "0.088",
            "material": "mat_rcs_nozzle",
            "contype": "0",
            "conaffinity": "0",
        })
        ET.SubElement(ship_body, "geom", {
            "name": f"rcs_bore_{pod_name}_{noz_name}",
            "type": "cylinder",
            "fromto": f"{fmt(tip - 0.015 * e, 4)} {fmt(tip + 0.004 * e, 4)}",
            "size": "0.064",
            "material": "mat_rcs_bore",
            "contype": "0",
            "conaffinity": "0",
        })
        ET.SubElement(ship_body, "site", {
            "name": f"rcs_{pod_name}_{noz_name}",
            "pos": fmt(tip, 4),
            "zaxis": fmt(e, 5),
            "size": "0.045",
            "rgba": "0.95 0.60 0.18 0.45",
        })


rcs_count = 0
for side, s in (("l", +1.0), ("r", -1.0)):
    # A) Forward nosecone leeward flank quads shifted to ±34° (clears 140° dihedral fwd flaps even at q=-75°)
    zf = 42.20
    rf = nose_radius(zf)
    af = math.radians(34.0)
    add_rcs_pod(
        f"fwd_{side}",
        (rf * math.cos(af), s * rf * math.sin(af), zf),
        (0.26, 0.34, 0.80),
        [
            ("lee", (0.00, 0.00), (1.00, 0.00, 0.00)),
            ("lat", (0.18 * s, 0.00), (0.00, s, 0.00)),
            ("up",  (0.00, 0.42), (0.22, 0.14 * s, 0.965)),
            ("dn",  (0.00, -0.42), (0.26, 0.18 * s, -0.949)),
        ],
    )
    rcs_count += 4

    # B) Mid-upper leeward shoulder roll/ullage pods (z=34.8 m, ±48° from +X leeward)
    zm = 34.80
    am = math.radians(48.0)
    add_rcs_pod(
        f"mid_{side}",
        (R_HULL * math.cos(am), s * R_HULL * math.sin(am), zm),
        (0.24, 0.30, 0.56),
        [
            ("roll", (-0.08 * s, 0.18), (0.866, -0.500 * s, 0.00)),
            ("ull",  (0.04 * s, -0.22), (0.30, 0.00, -0.954)),
        ],
    )
    rcs_count += 2

    # C) Aft leeward flank quads (z=6.2 m, ±52° from +X leeward)
    za = 6.20
    aa = math.radians(52.0)
    add_rcs_pod(
        f"aft_{side}",
        (R_HULL * math.cos(aa), s * R_HULL * math.sin(aa), za),
        (0.26, 0.34, 0.80),
        [
            ("lee", (0.00, 0.00), (1.00, 0.00, 0.00)),
            ("lat", (0.18 * s, 0.00), (0.00, s, 0.00)),
            ("up",  (0.00, 0.42), (0.25, 0.15 * s, 0.956)),
            ("dn",  (0.00, -0.42), (0.25, 0.15 * s, -0.956)),
        ],
    )
    rcs_count += 4


def add_cam_looking(parent, name, pos, target, fovy="52"):
    p = np.asarray(pos, dtype=float)
    t = np.asarray(target, dtype=float)
    fwd = vec_norm(t - p)
    right = vec_norm(np.cross(fwd, np.array([0.0, 0.0, 1.0])))
    up = vec_norm(np.cross(right, fwd))
    ET.SubElement(parent, "camera", {
        "name": name,
        "pos": fmt(p, 2),
        "xyaxes": fmt(list(right) + list(up), 6),
        "fovy": str(fovy),
    })


add_cam_looking(ship_body, "cam_ship_rcs_fwd", (16.5, 8.0, 44.0), (2.2, 0.0, 41.0), "52")
add_cam_looking(ship_body, "cam_ship_rcs_aft", (12.5, 10.5, 9.0), (2.8, 2.4, 6.2), "50")
add_cam_looking(ship_body, "cam_ship_dihedral", (0.0, 0.0, 62.5), (1.0, 0.0, 41.5), "56")

indent_xml(ship_root)
ship_tree.write(SHIP_XML, encoding="utf-8", xml_declaration=True)
print(f"[RCS] Added 6 leeward pods + {rcs_count} directional nozzles/sites + 3 cams to {SHIP_XML.name}")

# 6) Fix camera collisions in world_v3.xml
ship_cams = {c.get("name") for c in ship_root.iter("camera") if c.get("name")}
world_tree = ET.parse(WORLD_XML)
world_root = world_tree.getroot()
removed_cams = []

for parent in world_root.iter():
    for child in list(parent):
        if child.tag == "camera" and child.get("name") in ship_cams:
            removed_cams.append(child.get("name"))
            parent.remove(child)

print(f"[WORLD] Removed duplicate cameras from {WORLD_XML.name}: {removed_cams}")
indent_xml(world_root)
world_tree.write(WORLD_XML, encoding="utf-8", xml_declaration=True)

# 7) Compile BOTH XMLs and verify the live MuJoCo dihedral angle
for xml_path in (SHIP_XML, WORLD_XML):
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rcs_sites = [m.site(i).name for i in range(m.nsite) if m.site(i).name.startswith("rcs_")]
    print(f"[OK] {xml_path.name}: nbody={m.nbody} ngeom={m.ngeom} nsite={m.nsite} (rcs={len(rcs_sites)}) ncam={m.ncam} nu={m.nu}")

    if xml_path == SHIP_XML:
        lid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "flap_fwd_left")
        rid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "flap_fwd_right")
        if lid >= 0 and rid >= 0:
            vl = d.xmat[lid].reshape(3, 3)[:, 1]    # local +Y outward
            vr = -d.xmat[rid].reshape(3, 3)[:, 1]   # local -Y outward
            ang = math.degrees(math.acos(np.clip(np.dot(vl[:2] / np.linalg.norm(vl[:2]), vr[:2] / np.linalg.norm(vr[:2])), -1.0, 1.0)))
            print(f"[VERIFY] Compiled forward-flap leeward dihedral angle = {ang:.2f}° (target: {FWD_DIHEDRAL_DEG:.1f}°)")
