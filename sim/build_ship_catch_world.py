"""Assemble sim/models/world_ship_catch_v3.xml cleanly from ship_v3.xml + tower_pad2.xml + world_v3.xml."""
from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco

MODELS = Path("sim/models")
SHIP_XML = MODELS / "ship_v3.xml"
TOWER_XML = MODELS / "tower_pad2.xml"
WORLD_IN = MODELS / "world_v3.xml"
WORLD_OUT = MODELS / "world_ship_catch_v3.xml"
SAT_PNG = MODELS / "starbase_ground.png"


def look_at_xyaxes(eye, target) -> str:
    e = np.asarray(eye, dtype=float)
    t = np.asarray(target, dtype=float)
    fwd = t - e
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(fwd, up))) > 0.98:
        up = np.array([0.0, 1.0, 0.0])
    x_ax = np.cross(fwd, up)
    x_ax /= max(float(np.linalg.norm(x_ax)), 1e-9)
    y_ax = np.cross(x_ax, fwd)
    y_ax /= max(float(np.linalg.norm(y_ax)), 1e-9)
    return " ".join(f"{v:.6f}" for v in np.concatenate([x_ax, y_ax]))


def collect_declared_names(xml_path: Path) -> dict[str, set[str]]:
    out = {"camera": set(), "material": set(), "texture": set(), "mesh": set(), "body": set(), "joint": set()}
    if not xml_path.exists():
        return out
    root = ET.parse(xml_path).getroot()
    for tag in out:
        for el in root.findall(f".//{tag}"):
            nm = el.attrib.get("name")
            if nm:
                out[tag].add(nm)
    return out


def make_standalone_root() -> ET.Element:
    root = ET.Element("mujoco", {"model": "starship_v3_pad2_catch"})
    ET.SubElement(root, "compiler", {"angle": "radian", "autolimits": "true", "eulerseq": "xyz"})
    opt = ET.SubElement(root, "option", {
        "timestep": "0.002",
        "gravity": "0 0 -9.80665",
        "integrator": "implicitfast",
        "iterations": "60",
        "tolerance": "1e-9",
    })
    ET.SubElement(opt, "flag", {"multiccd": "enable"})
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "quality", {"shadowsize": "8192", "offsamples": "8"})
    ET.SubElement(vis, "global", {"offwidth": "1920", "offheight": "1080", "fovy": "45"})
    ET.SubElement(vis, "headlight", {"ambient": "0.28 0.30 0.34", "diffuse": "0.35 0.35 0.36", "specular": "0.18 0.18 0.20"})
    ET.SubElement(vis, "rgba", {"fog": "0.58 0.78 0.96 1", "haze": "0.62 0.81 0.96 1"})
    ET.SubElement(vis, "map", {"znear": "0.0015", "zfar": "428.6", "shadowscale": "0.6", "fogstart": "200.0", "fogend": "400.0"})
    ET.SubElement(root, "statistic", {"center": "0 0 95", "extent": "140"})

    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", {
        "name": "starbase_sky", "type": "skybox", "builtin": "gradient",
        "rgb1": "0.08 0.28 0.72", "rgb2": "0.58 0.78 0.96", "width": "1024", "height": "1024",
    })
    if SAT_PNG.exists():
        ET.SubElement(asset, "texture", {"name": "starbase_sat_tex", "type": "2d", "file": SAT_PNG.name})
        ET.SubElement(asset, "material", {
            "name": "starbase_sat_mat", "texture": "starbase_sat_tex",
            "texuniform": "false", "texrepeat": "1 1", "specular": "0.04", "shininess": "0.10", "rgba": "1 1 1 1",
        })
    else:
        ET.SubElement(asset, "texture", {
            "name": "fallback_grid", "type": "2d", "builtin": "checker",
            "rgb1": "0.08 0.28 0.72", "rgb2": "0.58 0.78 0.96", "width": "512", "height": "512",
        })
        ET.SubElement(asset, "material", {
            "name": "fallback_ground_mat", "texture": "fallback_grid", "texrepeat": "400 400",
            "specular": "0.05", "shininess": "0.1",
        })

    wb = ET.SubElement(root, "worldbody")
    ET.SubElement(wb, "light", {
        "name": "sun_key", "directional": "true", "castshadow": "true",
        "pos": "400 -500 900", "dir": "-0.45 0.48 -0.75",
        "diffuse": "0.95 0.92 0.86", "specular": "0.55 0.54 0.52",
    })
    ET.SubElement(wb, "light", {
        "name": "sky_fill", "directional": "true", "castshadow": "false",
        "pos": "-400 300 600", "dir": "0.45 -0.35 -0.82",
        "diffuse": "0.26 0.32 0.42", "specular": "0.08 0.10 0.14",
    })
    ET.SubElement(wb, "light", {
        "name": "ground_bounce", "directional": "true", "castshadow": "false",
        "pos": "0 0 -100", "dir": "0 0 1",
        "diffuse": "0.16 0.14 0.12", "specular": "0 0 0",
    })

    if SAT_PNG.exists():
        ET.SubElement(wb, "geom", {
            "name": "ground", "type": "plane", "size": "120000 120000 0.5",
            "rgba": "0 0 0 0", "condim": "3", "friction": "0.9 0.01 0.005",
            "contype": "1", "conaffinity": "1",
        })
        ET.SubElement(wb, "geom", {
            "name": "sat_overlay", "type": "plane", "pos": "0 0 0.04",
            "size": "20000 20000 0.1", "material": "starbase_sat_mat",
            "contype": "0", "conaffinity": "0",
        })
    else:
        ET.SubElement(wb, "geom", {
            "name": "ground", "type": "plane", "size": "120000 120000 0.5",
            "material": "fallback_ground_mat", "condim": "3", "friction": "0.9 0.01 0.005",
            "contype": "1", "conaffinity": "1",
        })
    return root


def is_legacy_ref(el: ET.Element) -> bool:
    vals = " ".join(
        v for k, v in el.attrib.items()
        if k in {"name", "body", "body1", "body2", "joint", "site", "objname", "target"}
    ).lower()
    if "booster" in vals:
        return True
    name = el.attrib.get("name", "").lower()
    return el.tag == "body" and name in {"ship", "starship", "ship_mocap", "legacy_ship"}


def build() -> None:
    if not SHIP_XML.exists():
        sys.exit(f"[ABORT] Missing {SHIP_XML}")
    if not TOWER_XML.exists():
        sys.exit(f"[ABORT] Missing {TOWER_XML}")

    ship_names = collect_declared_names(SHIP_XML)
    tower_names = collect_declared_names(TOWER_XML)

    for cat in ("material", "texture", "mesh", "camera", "body", "joint"):
        overlap = ship_names[cat] & tower_names[cat]
        if overlap:
            sys.exit(f"[ABORT] Name collision between ship_v3.xml & tower_pad2.xml ({cat}): {sorted(overlap)}")

    if WORLD_IN.exists():
        tree = ET.parse(WORLD_IN)
        root = tree.getroot()
        src_desc = str(WORLD_IN)
    else:
        root = make_standalone_root()
        tree = ET.ElementTree(root)
        src_desc = "standalone fallback (world_v3.xml not found)"

    root.attrib["model"] = "starship_v3_pad2_catch"

    # Compiler & solver settings
    comp = root.find("compiler")
    if comp is None:
        comp = ET.Element("compiler", {"angle": "radian", "autolimits": "true", "eulerseq": "xyz"})
        root.insert(0, comp)
    else:
        comp.attrib["angle"] = "radian"
        comp.attrib.setdefault("autolimits", "true")
        comp.attrib.setdefault("eulerseq", "xyz")

    opt = root.find("option")
    if opt is None:
        opt = ET.Element("option")
        root.insert(1, opt)
    opt.attrib.update({
        "timestep": "0.002",
        "gravity": "0 0 -9.80665",
        "integrator": "implicitfast",
        "iterations": "60",
        "tolerance": "1e-9",
    })

    # Ensure exactly one include for tower_pad2.xml and one for ship_v3.xml
    has_tower = False
    has_ship = False
    for child in list(root):
        if child.tag == "include":
            fn = child.attrib.get("file", "")
            fl = fn.lower()
            if "booster" in fl:
                root.remove(child)
            elif fl == "tower_pad2.xml":
                if has_tower:
                    root.remove(child)
                has_tower = True
            elif fl == "ship_v3.xml":
                if has_ship:
                    root.remove(child)
                has_ship = True

    insert_at = 2
    if not has_tower:
        root.insert(insert_at, ET.Element("include", {"file": "tower_pad2.xml"}))
        insert_at += 1
    if not has_ship:
        root.insert(insert_at, ET.Element("include", {"file": "ship_v3.xml"}))

    # Strip colliding assets from world-level <asset>
    inc_assets = {
        k: (ship_names[k] | tower_names[k]) for k in ("material", "texture", "mesh")
    }
    asset = root.find("asset")
    stripped_assets = []
    if asset is not None:
        for el in list(asset):
            nm = el.attrib.get("name", "")
            if el.tag in inc_assets and nm in inc_assets[el.tag]:
                stripped_assets.append(f"{el.tag}:{nm}")
                asset.remove(el)

    # Strip legacy booster/mocap references & colliding cameras
    inc_cams = ship_names["camera"] | tower_names["camera"]
    stripped_refs = []
    for sec_tag in ("worldbody", "contact", "equality", "tendon", "actuator", "sensor", "keyframe"):
        sec = root.find(sec_tag)
        if sec is None:
            continue
        for el in list(sec):
            nm = el.attrib.get("name", "")
            if is_legacy_ref(el) or (sec_tag == "worldbody" and el.tag == "camera" and nm in inc_cams):
                stripped_refs.append(f"{sec_tag}:{el.tag}:{nm}")
                sec.remove(el)

    wb = root.find("worldbody")
    if wb is None:
        wb = ET.SubElement(root, "worldbody")

    # Compute largest ground extent so zfar never clips the horizon
    max_ground = 120000.0
    for g in wb.findall("geom"):
        if g.attrib.get("type") == "plane":
            sz = [float(v) for v in g.attrib.get("size", "1000 1000 0.1").split()]
            max_ground = max(max_ground, sz[0], sz[1])

    stat = root.find("statistic")
    if stat is None:
        stat = ET.SubElement(root, "statistic", {"center": "0 0 95", "extent": "140"})
    extent = max(float(stat.attrib.get("extent", "140")), 120.0)
    stat.attrib["extent"] = f"{extent:.1f}"
    stat.attrib.setdefault("center", "0 0 95")

    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    vmap = vis.find("map")
    if vmap is None:
        vmap = ET.SubElement(vis, "map")
    znear_frac = float(np.clip(0.20 / extent, 1.0e-4, 0.01))
    zfar_frac = 60000.0 / extent  # capped to prevent MuJoCo 4.1 skybox clipping
    vmap.attrib["znear"] = f"{znear_frac:.6f}"
    vmap.attrib["zfar"] = f"{zfar_frac:.1f}"
    vmap.attrib["fogstart"] = f"{28000.0 / extent:.3f}"
    vmap.attrib["fogend"] = f"{56000.0 / extent:.3f}"

    # [UPGRADE: blue sky + SE sun + side cams]
    _asset_u = root.find("asset")
    if _asset_u is not None:
        _sky_u = _asset_u.find("./texture[@name='starbase_sky']")
        if _sky_u is not None:
            _sky_u.attrib.update({"builtin": "gradient", "rgb1": "0.08 0.28 0.72", "rgb2": "0.58 0.78 0.96", "width": "1024", "height": "1024"})
    _rgba_u = vis.find("rgba")
    if _rgba_u is None:
        _rgba_u = ET.SubElement(vis, "rgba")
    _rgba_u.attrib["fog"] = "0.58 0.78 0.96 1"
    _rgba_u.attrib["haze"] = "0.62 0.81 0.96 1"
    _sun_u = wb.find("./light[@name='sun']")
    if _sun_u is not None:
        _sun_u.attrib.update({"pos": "240 -260 360", "dir": "-0.4755 0.5151 -0.7132", "diffuse": "0.96 0.92 0.86"})
    _fill_u = wb.find("./light[@name='fill']")
    if _fill_u is not None:
        _fill_u.attrib.update({"pos": "-220 240 210", "dir": "0.5678 -0.6195 -0.5420", "diffuse": "0.34 0.39 0.46"})
    _side_cams = [
        ("cam_tower_side_far",   {"pos": "-4.00 -290.00 86.00", "xyaxes": "1.000000 0.000000 0.000000 0.000000 0.000000 1.000000", "fovy": "42"}),
        ("cam_tower_side_track", {"pos": "-4.00 -310.00 45.00", "mode": "targetbody", "target": "ship_v3", "fovy": "38"}),
        ("cam_tower_side_hero",  {"pos": "-4.00 -210.00 38.00", "xyaxes": "1.000000 0.000000 0.000000 0.000000 -0.213974 0.976839", "fovy": "46"}),
    ]
    _sc_names = {n for n, _ in _side_cams}
    for _c in list(wb.findall("camera")):
        if _c.attrib.get("name") in _sc_names:
            wb.remove(_c)
    for _idx, (_nm, _attrs) in enumerate(_side_cams):
        wb.insert(_idx, ET.Element("camera", {"name": _nm, **_attrs}))

    # Add dedicated Ship catch cameras (skip if name already present)
    existing_cams = inc_cams | {c.attrib.get("name", "") for c in wb.findall("camera")}
    catch_cams = [
        ("cam_catch_wide", {"pos": "155 -210 92", "mode": "targetbody", "target": "ship_v3", "fovy": "42"}),
        ("cam_catch_tele", {"pos": "260 -195 28", "mode": "targetbody", "target": "ship_v3", "fovy": "18"}),
        ("cam_catch_rail", {"pos": "2 -42 108", "xyaxes": look_at_xyaxes([2, -42, 108], [-1, 0, 110]), "fovy": "38"}),
        ("cam_catch_arm",  {"pos": "-11.5 -10.5 113.5", "xyaxes": look_at_xyaxes([-11.5, -10.5, 113.5], [1.5, 0.0, 108.5]), "fovy": "56"}),
        ("cam_catch_top",  {"pos": "4 -8 230", "xyaxes": look_at_xyaxes([4, -8, 230], [0, 0, 108]), "fovy": "46"}),
    ]
    added_cams = []
    for cname, attrs in catch_cams:
        if cname not in existing_cams:
            attrs = {"name": cname, **attrs}
            ET.SubElement(wb, "camera", attrs)
            added_cams.append(cname)

    ET.indent(tree, space="  ")
    tree.write(WORLD_OUT, encoding="utf-8", xml_declaration=False)

    # Compile & verify merged scene
    m = mujoco.MjModel.from_xml_path(str(WORLD_OUT))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    sid_ship = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ship_v3")
    if sid_ship < 0:
        sys.exit("[ABORT] Body 'ship_v3' missing after merge!")

    print(f"[BUILD] Source: {src_desc}")
    print(f"[BUILD] Wrote {WORLD_OUT}")
    print(f"[CHECK] nbody={m.nbody} ngeom={m.ngeom} njnt={m.njnt} nu={m.nu} ncam={m.ncam} ntex={m.ntex} nsite={m.nsite}")
    print(f"[CHECK] ship_v3 subtree mass = {m.body_subtreemass[sid_ship]/1000:.2f} t | znear={m.vis.map.znear*m.stat.extent:.3f} m | zfar={m.vis.map.zfar*m.stat.extent/1000:.1f} km")
    if stripped_assets:
        print(f"[STRIP] Duplicate assets removed from world: {stripped_assets}")
    if stripped_refs:
        print(f"[STRIP] Legacy refs/cams removed from world: {stripped_refs[:12]}")
    print(f"[CAMS ] Added catch cams: {added_cams}")


if __name__ == "__main__":
    build()