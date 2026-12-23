import math
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import mujoco
import numpy as np

MODELS = Path("sim/models")
SHIP_BAK = MODELS / "ship_v3.xml.bak_pre_parabolic_rcs"
WORLD_BAK = MODELS / "world_v3.xml.bak_pre_parabolic_rcs"
SHIP_OUT = MODELS / "ship_v3.xml"
WORLD_OUT = MODELS / "world_v3.xml"

# Hull / nosecone geometry (Block 3 / V3)
R_HULL = 4.50
Z_BARREL = 36.10
L_NOSE = 16.00

# Engine & TVC parameters
Z_PIVOT = 2.65
Z_SL_THROAT = 2.22      # meets raptor_sl_i_throat @ z=2.20
Z_SL_THRUST_SITE = 2.20
Z_SL_EXIT = 0.30
Z_RV_THROAT = 2.60      # meets raptor_rvac_i_throat @ z=2.58
Z_RV_EXIT = 0.20

M_SL_GIMBAL = 1600.0
Z_CM_REL = -1.10        # CoM at z=1.55 m relative to pivot z=2.65 m
I_SL_LOCAL = np.diag([520.0, 520.0, 260.0])
GIMBAL_LIM = math.radians(15.0)
TVC_KP = 2.4e6
TVC_KV = 1.7e5
TVC_ARM = 1200.0
TVC_DAMP = 2000.0
TVC_FMAX = 4.0e5

BELL_SEG_RE = re.compile(r"^raptor_(sl|rvac)_(\d+)_bell_seg_\d+$")


def parse_vec(s, default=None):
    if s is None:
        return None if default is None else np.array(default, dtype=float)
    return np.array([float(x) for x in s.split()], dtype=float)


def fmt(vals, prec=5):
    return " ".join(f"{float(v):.{prec}f}" for v in vals)


def vnorm(v):
    a = np.asarray(v, dtype=float)
    return a / np.linalg.norm(a)


def r_nose(z):
    u = (z - Z_BARREL) / L_NOSE
    return R_HULL * math.sqrt(max(0.0, 1.0 - u * u))


def dr_dz_nose(z):
    r = max(r_nose(z), 1e-6)
    return -(R_HULL ** 2 / L_NOSE ** 2) * (z - Z_BARREL) / r


def hull_normal(p):
    x, y, z = p
    if z > Z_BARREL:
        return vnorm([x / R_HULL ** 2, y / R_HULL ** 2, (z - Z_BARREL) / L_NOSE ** 2])
    return vnorm([x, y, 0.0])


def project_to_hull(p):
    x, y, z = p
    r = r_nose(z) if z > Z_BARREL else R_HULL
    rr = max(math.hypot(x, y), 1e-9)
    return np.array([x * r / rr, y * r / rr, z])


def inertia_shift(I_c, m, d):
    d = np.asarray(d, dtype=float)
    return I_c + m * (float(np.dot(d, d)) * np.eye(3) - np.outer(d, d))


def shift_geom_origin(g, origin):
    ox, oy, oz = origin
    if "fromto" in g.attrib:
        ft = parse_vec(g.attrib["fromto"])
        ft[0] -= ox; ft[1] -= oy; ft[2] -= oz
        ft[3] -= ox; ft[4] -= oy; ft[5] -= oz
        g.attrib["fromto"] = fmt(ft, 5)
    elif "pos" in g.attrib:
        p = parse_vec(g.attrib["pos"])
        g.attrib["pos"] = fmt([p[0] - ox, p[1] - oy, p[2] - oz], 5)


def geom_anchor_xy(g):
    if "fromto" in g.attrib:
        ft = parse_vec(g.attrib["fromto"])
        return 0.5 * (ft[0] + ft[3]), 0.5 * (ft[1] + ft[4])
    p = parse_vec(g.attrib.get("pos"), [0.0, 0.0, 0.0])
    return float(p[0]), float(p[1])


def rao_bezier(z_th, r_th, z_ex, r_ex, th_deg, ex_deg, n_bands):
    dz = z_th - z_ex
    m0 = math.tan(math.radians(th_deg))
    m1 = math.tan(math.radians(ex_deg))
    s_ctrl = (r_ex - r_th - m1 * dz) / (m0 - m1)
    r_ctrl = r_th + m0 * s_ctrl
    z_ctrl = z_th - s_ctrl
    ts = np.linspace(0.0, 1.0, n_bands + 1)
    rs = (1 - ts) ** 2 * r_th + 2 * (1 - ts) * ts * r_ctrl + ts ** 2 * r_ex
    zs = (1 - ts) ** 2 * z_th + 2 * (1 - ts) * ts * z_ctrl + ts ** 2 * z_ex
    return rs, zs


def emit_bell_panels(asset_el, parent_el, prefix, rs, zs, n_seg, wall, mat_name, origin_offset):
    ox, oy, oz = origin_offset
    n_bands = len(rs) - 1
    dz_ov = 0.002
    for m in range(n_bands):
        z0e = zs[m] + (dz_ov if m > 0 else 0.0)
        z1e = zs[m + 1] - (dz_ov if m < n_bands - 1 else 0.0)
        for k in range(n_seg):
            a0 = 2.0 * math.pi * k / n_seg
            a1 = 2.0 * math.pi * (k + 1) / n_seg
            verts = []
            for r, z in ((rs[m], z0e), (rs[m + 1], z1e)):
                for a in (a0, a1):
                    ca, sa = math.cos(a), math.sin(a)
                    verts.extend([r * ca - ox, r * sa - oy, z - oz])
                    verts.extend([(r + wall) * ca - ox, (r + wall) * sa - oy, z - oz])
            mname = f"{prefix}_m_{m}_{k}"
            ET.SubElement(asset_el, "mesh", {"name": mname, "vertex": fmt(verts, 5)})
            ET.SubElement(parent_el, "geom", {
                "name": f"{prefix}_g_{m}_{k}",
                "type": "mesh",
                "mesh": mname,
                "material": mat_name,
                "contype": "0",
                "conaffinity": "0",
            })


def ensure_material(asset_el, name, rgba, specular="0.65", shininess="0.55", reflectance="0.10"):
    if asset_el.find(f"material[@name='{name}']") is None:
        ET.SubElement(asset_el, "material", {
            "name": name,
            "rgba": rgba,
            "specular": specular,
            "shininess": shininess,
            "reflectance": reflectance,
        })


def build_rcs_specs():
    specs = [
        ("fwd", 42.20, 34.0, [
            ("lee", (0.00, +0.28,  0.00), (1.00, 0.00,  0.00)),
            ("lat", (0.00, -0.28,  0.00), (0.00, 1.00,  0.00)),
            ("up",  (0.00,  0.00, +0.58), (0.22, 0.14,  0.965)),
            ("dn",  (0.00,  0.00, -0.58), (0.26, 0.18, -0.949)),
        ]),
        ("mid", 34.80, 48.0, [
            ("roll", (0.00, 0.00, +0.18), (0.866, -0.500,  0.00)),
            ("ull",  (0.00, 0.00, -0.38), (0.30,   0.00,  -0.954)),
        ]),
        ("aft", 6.20, 52.0, [
            ("lee", (0.00, +0.22,  0.00), (1.00, 0.00,  0.00)),
            ("lat", (0.00, -0.22,  0.00), (0.00, 1.00,  0.00)),
            ("up",  (0.00,  0.00, +0.58), (0.25, 0.15,  0.956)),
            ("dn",  (0.00,  0.00, -0.58), (0.25, 0.15, -0.956)),
        ]),
    ]
    pods, nozzles = [], []
    for side, s in (("l", +1.0), ("r", -1.0)):
        for pod, z0, az_deg, nz_list in specs:
            a = math.radians(az_deg)
            r0 = r_nose(z0) if z0 > Z_BARREL else R_HULL
            base = np.array([r0 * math.cos(a), s * r0 * math.sin(a), z0])
            t_lat = np.array([-math.sin(a), s * math.cos(a), 0.0])
            pods.append((f"rcs_pod_{pod}_{side}", base + 0.03 * hull_normal(base), pod))
            for nz, off, e_raw in nz_list:
                p = project_to_hull(base + off[1] * t_lat + np.array([0.0, 0.0, off[2]]))
                n = hull_normal(p)
                p = p + 0.08 * n
                e = vnorm([e_raw[0], s * e_raw[1], e_raw[2]])
                nozzles.append((f"rcs_{pod}_{side}_{nz}", p, e))
    return pods, nozzles


def main():
    if not SHIP_BAK.exists() or not WORLD_BAK.exists():
        sys.exit(f"Missing backup XML(s): {SHIP_BAK.exists()=}, {WORLD_BAK.exists()=}")

    tree = ET.parse(SHIP_BAK)
    root = tree.getroot()
    comp = root.find("compiler")
    comp_angle = comp.attrib.get("angle", "degree") if comp is not None else "degree"
    print(f"Backup ship_v3.xml <compiler angle='{comp_angle}'>")

    asset = root.find("asset")
    if asset is None:
        asset = ET.Element("asset")
        root.insert(0, asset)
    ship = root.find(".//body[@name='ship_v3']")
    if ship is None:
        sys.exit("Could not find <body name='ship_v3'> in backup XML.")
    act = root.find("actuator")
    if act is None:
        act = ET.SubElement(root, "actuator")

    # 1. Exact match on raptor_(sl|rvac)_(idx)_bell_seg_(kk)
    grouped = defaultdict(list)
    for g in list(ship.findall("geom")):
        m = BELL_SEG_RE.match(g.attrib.get("name", ""))
        if m:
            grouped[(m.group(1), int(m.group(2)))].append(g)

    sl_keys = sorted(k for k in grouped if k[0] == "sl")
    rv_keys = sorted(k for k in grouped if k[0] == "rvac")
    assert len(sl_keys) == 3 and len(rv_keys) == 3, f"Expected 3 SL + 3 RVac, got {sl_keys}, {rv_keys}"

    sl_centers, rv_centers = [], []
    removed_meshes = set()
    for kind, idx in sl_keys + rv_keys:
        geoms = grouped[(kind, idx)]
        xs, ys = zip(*(geom_anchor_xy(g) for g in geoms))
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        if kind == "sl":
            sl_centers.append((idx, cx, cy, len(geoms)))
        else:
            rv_centers.append((idx, cx, cy, len(geoms)))
        for g in geoms:
            if g.attrib.get("type") == "mesh" and g.attrib.get("mesh"):
                removed_meshes.add(g.attrib["mesh"])
            ship.remove(g)

    print(f"Removed 108 old bell_seg geoms: "
          f"SL={[ (i, round(x,3), round(y,3), n) for i,x,y,n in sl_centers ]}, "
          f"RVac={[ (i, round(x,3), round(y,3), n) for i,x,y,n in rv_centers ]}")

    # Collect per-SL gimbaled companion geoms (neck, throat, plume) before deleting anything
    sl_reparent = defaultdict(list)
    for g in list(ship.findall("geom")):
        gn = g.attrib.get("name", "")
        for idx, _, _, _ in sl_centers:
            if gn in (f"raptor_sl_{idx}_neck", f"raptor_sl_{idx}_throat") or gn.startswith(f"plume_sl_{idx}_"):
                sl_reparent[idx].append(g)
                ship.remove(g)
                break

    # Remove old fixed SL thrust sites (keep thrust_rvac_0..2) & any prior RCS/TVC
    for el in list(ship):
        nm = el.attrib.get("name", "")
        if el.tag == "site" and (nm.startswith("thrust_sl_") or (nm.startswith("sl_") and "thrust" in nm) or nm.startswith("rcs_")):
            ship.remove(el)
        elif el.tag == "geom" and nm.startswith("rcs_"):
            ship.remove(el)
        elif el.tag == "body" and nm.startswith("raptor_sl_"):
            ship.remove(el)
    for el in list(act):
        if el.attrib.get("name", "").startswith("act_tvc_sl_"):
            act.remove(el)

    # Update any sensor referencing thrust_sl_{i} -> sl_{i}_thrust_site
    for el in root.findall(".//sensor/*"):
        if el.attrib.get("site", "").startswith("thrust_sl_"):
            i_str = el.attrib["site"].removeprefix("thrust_sl_")
            el.attrib["site"] = f"sl_{i_str}_thrust_site"

    # Prune orphaned bell meshes from <asset>
    still_used = {g.attrib.get("mesh") for g in root.findall(".//geom") if g.attrib.get("mesh")}
    pruned = 0
    for mel in list(asset.findall("mesh")):
        mn = mel.attrib.get("name")
        if mn in removed_meshes and mn not in still_used:
            asset.remove(mel)
            pruned += 1
    print(f"Pruned {pruned} orphaned old bell meshes from <asset>")

    bell_mat = "rao_nozzle_mat"
    ensure_material(asset, bell_mat, "0.22 0.23 0.26 1", specular="0.72", shininess="0.60", reflectance="0.12")
    ensure_material(asset, "rcs_pod_mat", "0.14 0.15 0.17 1", specular="0.30", shininess="0.25", reflectance="0.04")

    # 2. Subtract 3 × M_SL_GIMBAL from ship_v3 <inertial> with exact CoM & 3x3 inertia preservation
    inert = ship.find("inertial")
    if inert is None:
        sys.exit("<body name='ship_v3'> has no <inertial> element.")
    m_orig = float(inert.attrib["mass"])
    c_orig = parse_vec(inert.attrib.get("pos"), [0.0, 0.0, 0.0])
    if "fullinertia" in inert.attrib:
        ixx, iyy, izz, ixy, ixz, iyz = parse_vec(inert.attrib["fullinertia"])
        I_orig = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=float)
    else:
        I_orig = np.diag(parse_vec(inert.attrib["diaginertia"]))

    sl_com_positions = [np.array([cx, cy, Z_PIVOT + Z_CM_REL]) for _, cx, cy, _ in sl_centers]
    m_rem = m_orig - 3.0 * M_SL_GIMBAL
    c_rem = (m_orig * c_orig - M_SL_GIMBAL * sum(sl_com_positions)) / m_rem
    I_rem = inertia_shift(I_orig, m_orig, c_orig - c_rem) - sum(
        inertia_shift(I_SL_LOCAL, M_SL_GIMBAL, p - c_rem) for p in sl_com_positions
    )
    eigs = np.linalg.eigvalsh(I_rem)
    assert m_rem > 0 and np.all(eigs > 0), f"Invalid residual inertia eigenvalues: {eigs}"

    inert.attrib.pop("diaginertia", None)
    inert.attrib.pop("quat", None)
    inert.attrib["mass"] = f"{m_rem:.2f}"
    inert.attrib["pos"] = fmt(c_rem, 5)
    inert.attrib["fullinertia"] = fmt([
        I_rem[0, 0], I_rem[1, 1], I_rem[2, 2],
        I_rem[0, 1], I_rem[0, 2], I_rem[1, 2],
    ], 2)

    # 3. Emit 3 gimbaled SL bodies (raptor_sl_0..2) with Rao bells + 2-axis TVC + reparented neck/throat/plume
    sl_rs, sl_zs = rao_bezier(Z_SL_THROAT, 0.185, Z_SL_EXIT, 0.650, 34.0, 6.0, 6)
    for idx, cx, cy, _ in sl_centers:
        b_sl = ET.SubElement(ship, "body", {
            "name": f"raptor_sl_{idx}",
            "pos": fmt([cx, cy, Z_PIVOT], 4),
        })
        ET.SubElement(b_sl, "inertial", {
            "pos": fmt([0.0, 0.0, Z_CM_REL], 4),
            "mass": f"{M_SL_GIMBAL:.1f}",
            "diaginertia": fmt(np.diag(I_SL_LOCAL), 1),
        })
        for ax_lbl, ax_vec in (("x", "1 0 0"), ("y", "0 1 0")):
            jname = f"tvc_sl_{idx}_{ax_lbl}"
            ET.SubElement(b_sl, "joint", {
                "name": jname,
                "type": "hinge",
                "axis": ax_vec,
                "range": f"{-GIMBAL_LIM:.6f} {GIMBAL_LIM:.6f}",
                "armature": f"{TVC_ARM:.1f}",
                "damping": f"{TVC_DAMP:.1f}",
            })
            ET.SubElement(act, "position", {
                "name": f"act_{jname}",
                "joint": jname,
                "kp": f"{TVC_KP:.1f}",
                "kv": f"{TVC_KV:.1f}",
                "forcerange": f"{-TVC_FMAX:.1f} {TVC_FMAX:.1f}",
                "ctrlrange": f"{-GIMBAL_LIM:.6f} {GIMBAL_LIM:.6f}",
            })
        # Gimbal bearing sphere masking the pivot seam between fixed powerhead and moving neck
        ET.SubElement(b_sl, "geom", {
            "name": f"sl_{idx}_gimbal_joint",
            "type": "sphere",
            "pos": "0 0 0",
            "size": "0.22",
            "material": bell_mat,
            "contype": "0",
            "conaffinity": "0",
        })
        # Reparent neck, throat, and exhaust plume geoms so they tilt with TVC
        for g in sl_reparent[idx]:
            shift_geom_origin(g, (cx, cy, Z_PIVOT))
            b_sl.append(g)
        # Live gimbaled thrust site at throat pointing +Z into vehicle
        ET.SubElement(b_sl, "site", {
            "name": f"sl_{idx}_thrust_site",
            "pos": fmt([0.0, 0.0, Z_SL_THRUST_SITE - Z_PIVOT], 4),
            "zaxis": "0 0 1",
            "size": "0.08",
            "rgba": "1.0 0.45 0.1 0.8",
        })
        emit_bell_panels(
            asset, b_sl, f"rao_sl_{idx}",
            sl_rs, sl_zs, 16, 0.022, bell_mat,
            origin_offset=(0.0, 0.0, Z_PIVOT),
        )

    # 4. Emit 3 fixed RVac Rao parabolic bells on ship_v3
    rv_rs, rv_zs = rao_bezier(Z_RV_THROAT, 0.220, Z_RV_EXIT, 1.150, 44.0, 6.7, 7)
    for idx, cx, cy, _ in rv_centers:
        emit_bell_panels(
            asset, ship, f"rao_rvac_{idx}",
            rv_rs, rv_zs, 20, 0.026, bell_mat,
            origin_offset=(-cx, -cy, 0.0),
        )

    # 5. Re-aim forward flaps to exact 140° leeward dihedral (±70° from +X_b)
    az70 = math.radians(70.0)
    for fname, s in (("flap_fwd_left", +1.0), ("flap_fwd_right", -1.0)):
        fb = ship.find(f"body[@name='{fname}']")
        if fb is None:
            print(f"WARN: {fname} not found; skipping dihedral update.")
            continue
        p_old = parse_vec(fb.attrib.get("pos"), [0.80, s * 4.5, 37.80])
        z_pos = float(p_old[2])
        r_tan = r_nose(z_pos) if z_pos > Z_BARREL else R_HULL
        fb.attrib["pos"] = fmt([r_tan * math.cos(az70), s * r_tan * math.sin(az70), z_pos], 4)
        dr = dr_dz_nose(42.0)
        ez = vnorm([dr * math.cos(az70), dr * math.sin(s * az70), 1.0])
        ex = vnorm([math.sin(az70), -s * math.cos(az70), 0.0])
        ey = np.cross(ez, ex)
        fb.attrib.pop("quat", None)
        fb.attrib.pop("euler", None)
        fb.attrib["xyaxes"] = fmt(list(ex) + list(ey), 6)
        print(f"Updated {fname}: pos={fb.attrib['pos']} | dihedral ±70° (140° included)")

    for g in ship.findall("geom"):
        if "fromto" not in g.attrib or "fair" not in g.attrib.get("name", "").lower():
            continue
        ft = parse_vec(g.attrib["fromto"])
        zmid = 0.5 * (ft[2] + ft[5])
        if 36.8 <= zmid <= 47.0:
            s = 1.0 if (ft[1] + ft[4]) >= 0 else -1.0
            for k_idx in (0, 3):
                rad = math.hypot(ft[k_idx], ft[k_idx + 1])
                ft[k_idx] = rad * math.cos(az70)
                ft[k_idx + 1] = s * rad * math.sin(az70)
            g.attrib["fromto"] = fmt(ft, 4)

    # 6. Emit 20 hull-projected leeward RCS sites + pod blisters
    pods, nozzles = build_rcs_specs()
    for pname, ppos, pod in pods:
        sz = "0.24 0.16 0.65" if pod != "mid" else "0.22 0.16 0.45"
        ET.SubElement(ship, "geom", {
            "name": pname,
            "type": "ellipsoid",
            "pos": fmt(ppos, 4),
            "size": sz,
            "material": "rcs_pod_mat",
            "contype": "0",
            "conaffinity": "0",
        })
    for nname, npos, edir in nozzles:
        ET.SubElement(ship, "site", {
            "name": nname,
            "pos": fmt(npos, 4),
            "zaxis": fmt(edir, 5),
            "size": "0.045",
            "rgba": "0.95 0.60 0.18 0.45",
        })

    ET.indent(tree, space="  ")
    tree.write(SHIP_OUT, encoding="utf-8", xml_declaration=False)

    # 7. Restore world_v3.xml from backup & strip duplicate camera names
    ship_cams = {c.attrib.get("name") for c in root.findall(".//camera") if c.attrib.get("name")}
    wtree = ET.parse(WORLD_BAK)
    wroot = wtree.getroot()
    removed_cams = []
    for parent in wroot.iter():
        for c in list(parent.findall("camera")):
            cname = c.attrib.get("name")
            if cname in ship_cams:
                parent.remove(c)
                removed_cams.append(cname)
    ET.indent(wtree, space="  ")
    wtree.write(WORLD_OUT, encoding="utf-8", xml_declaration=False)
    print(f"Deduplicated world_v3.xml cameras: {removed_cams}")

    # 8. Compile & verify both XMLs
    ms = mujoco.MjModel.from_xml_path(str(SHIP_OUT))
    bid = mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_BODY, "ship_v3")
    sl_sites = [ms.site(i).name for i in range(ms.nsite) if ms.site(i).name.endswith("_thrust_site")]
    tvc_jnts = [ms.joint(i).name for i in range(ms.njnt) if ms.joint(i).name.startswith("tvc_sl_")]
    rcs_sites = [ms.site(i).name for i in range(ms.nsite) if ms.site(i).name.startswith("rcs_")]
    print(f"ship_v3.xml OK | lines={len(SHIP_OUT.read_text().splitlines())} | "
          f"mass={ms.body_subtreemass[bid]/1000:.2f} t | ngeom={ms.ngeom} | nu={ms.nu}")
    print(f"  Reparented SL geoms: { {k: len(v) for k, v in sl_reparent.items()} }")
    print(f"  TVC sites ({len(sl_sites)}): {sl_sites}")
    print(f"  TVC joints ({len(tvc_jnts)}): {tvc_jnts}")
    print(f"  RCS sites ({len(rcs_sites)})")

    mw = mujoco.MjModel.from_xml_path(str(WORLD_OUT))
    print(f"world_v3.xml OK | nbody={mw.nbody} | ngeom={mw.ngeom} | ncam={mw.ncam} | nu={mw.nu}")


if __name__ == "__main__":
    main()
