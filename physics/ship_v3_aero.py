"""Live-XML aerodynamic & control plant model for Starship V3 (ship_v3.xml)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial import ConvexHull

R_HULL = 4.50
L_BARREL = 36.10
L_NOSE = 16.00
L_TOTAL = 52.10
S_REF_AXIAL = math.pi * R_HULL * R_HULL  # 63.62 m^2
# Projected belly area: barrel 9.0*36.1 + semi-ellipse nose pi*4.5*16/2 = 438.0 m^2
S_BELLY_BODY = 2.0 * R_HULL * L_BARREL + 0.5 * math.pi * R_HULL * L_NOSE

THRUST_SL_NOM_N = 2_452_000.0  # Raptor 3 SL nominal (250 tf)
MIN_THROTTLE = 0.25
FLAP_NAMES = ("flap_aft_left", "flap_aft_right", "flap_fwd_left", "flap_fwd_right")


@dataclass
class FlapInfo:
    name: str
    bid: int
    jid: int
    qadr: int
    area_m2: float
    cp_local: np.ndarray     # Aero center in flap body frame
    n_lee_local: np.ndarray  # Outward leeward normal in flap body frame (+X_b side at q=0)
    h_axis_local: np.ndarray


@dataclass
class AeroOutput:
    force_b: np.ndarray
    torque_b: np.ndarray
    hinge_torque_nm: dict[str, float]
    q_pa: float
    mach: float
    alpha_nose_rad: float
    beta_rad: float
    cd_total: float
    cl_total: float


class ShipV3AeroModel:
    def __init__(self, xml_path: str | Path = "sim/models/ship_v3.xml") -> None:
        self.xml_path = str(xml_path)
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

        self.ship_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ship_v3")
        if self.ship_bid < 0:
            self.ship_bid = 1
        self.mass_kg = float(self.model.body_subtreemass[self.ship_bid])
        self.com_b = self.data.subtree_com[self.ship_bid].copy()
        self.I_b = self._compute_subtree_inertia()

        # Discover flaps directly from XML bodies & meshes
        self.flaps: dict[str, FlapInfo] = {}
        for fn in FLAP_NAMES:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, fn)
            if bid < 0:
                continue
            jadr = int(self.model.body_jntadr[bid])
            qadr = int(self.model.jnt_qposadr[jadr])
            h_ax = self.model.jnt_axis[jadr].copy()
            h_ax /= np.linalg.norm(h_ax)
            area, cp_loc = self._flap_mesh_area_and_cp(bid, fn)
            R_bf = self.data.xmat[bid].reshape(3, 3)
            # Pick local ±X normal pointing leeward (+X_b) at q=0
            n_loc = np.array([1.0, 0.0, 0.0])
            if np.dot(R_bf @ n_loc, np.array([1.0, 0.0, 0.0])) < 0:
                n_loc = -n_loc
            self.flaps[fn] = FlapInfo(fn, bid, jadr, qadr, area, cp_loc, n_loc, h_ax)

        # Discover 3 SL TVC thrust sites & joint indices
        self.sl_sites: list[tuple[int, int, int]] = []
        for i in range(3):
            sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"sl_{i}_thrust_site")
            jx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"tvc_sl_{i}_x")
            jy = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"tvc_sl_{i}_y")
            if sid >= 0 and jx >= 0 and jy >= 0:
                self.sl_sites.append((sid, jx, jy))

        # Discover 20 leeward RCS thruster sites
        self.rcs_sites: list[tuple[str, int]] = [
            (self.model.site(i).name, i)
            for i in range(self.model.nsite)
            if self.model.site(i).name.startswith("rcs_")
        ]

    def _compute_subtree_inertia(self) -> np.ndarray:
        I_tot = np.zeros((3, 3))
        for bid in range(self.ship_bid, self.model.nbody):
            m = float(self.model.body_mass[bid])
            if m <= 0.0:
                continue
            R = self.data.ximat[bid].reshape(3, 3)
            I_loc = np.diag(self.model.body_inertia[bid])
            d = self.data.xipos[bid] - self.com_b
            I_tot += R @ I_loc @ R.T + m * ((d @ d) * np.eye(3) - np.outer(d, d))
        return I_tot

    def _flap_mesh_area_and_cp(self, bid: int, name: str) -> tuple[float, np.ndarray]:
        for gid in range(self.model.ngeom):
            if self.model.geom_bodyid[gid] == bid and self.model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = int(self.model.geom_dataid[gid])
                v0 = int(self.model.mesh_vertadr[mid])
                nv = int(self.model.mesh_vertnum[mid])
                verts = self.model.mesh_vert[v0:v0 + nv]
                pts_yz = verts[:, 1:3]
                if len(pts_yz) >= 3:
                    hull = ConvexHull(pts_yz)
                    area = float(hull.volume)  # 2D ConvexHull.volume == polygon area
                    hv = pts_yz[hull.vertices]
                    cx = float(np.mean(hv[:, 0]))
                    cz = float(np.mean(hv[:, 1]))
                    return area, np.array([0.0, cx, cz])
        return (47.0, np.array([0.0, 1.84, 5.83])) if "aft" in name else (16.4, np.array([0.0, 1.14, 3.39]))

    def _set_flaps(self, flap_q: dict[str, float] | None) -> None:
        self.data.qpos[:] = self.model.qpos0
        if flap_q:
            for fn, qval in flap_q.items():
                if fn in self.flaps:
                    self.data.qpos[self.flaps[fn].qadr] = float(qval)
        mujoco.mj_kinematics(self.model, self.data)

    def _cd_panel(self, mach: float) -> float:
        # Smooth blend: subsonic flat-plate (1.28) -> hypersonic Modified Newtonian (~1.83)
        return 1.28 + 0.55 / (1.0 + math.exp(-(mach - 1.4) * 1.3))

    def compute_aero(
        self,
        v_rel_b: np.ndarray,
        rho: float,
        a_sound: float,
        flap_q: dict[str, float] | None = None,
        com_override: np.ndarray | None = None,
        flat_dihedral_override: bool = False,
    ) -> AeroOutput:
        """
        v_rel_b: vehicle velocity relative to air in ship body frame (+Z nose, -X windward TPS belly, +Y port).
        Example steady belly-flop gliding nose-up: v_rel_b = [-V*sin(a), 0, +V*cos(a)] (a ~ 70-85 deg).
        """
        self._set_flaps(flap_q)
        com = self.com_b if com_override is None else np.asarray(com_override, float)
        speed = float(np.linalg.norm(v_rel_b))
        if speed < 0.2 or rho < 1e-9:
            return AeroOutput(np.zeros(3), np.zeros(3), {k: 0.0 for k in self.flaps}, 0.0, 0.0, math.pi / 2, 0.0, 0.0, 0.0)

        mach = speed / max(a_sound, 100.0)
        q = 0.5 * rho * speed * speed
        u = v_rel_b / speed
        alpha = math.acos(float(np.clip(u[2], -1.0, 1.0)))
        beta = math.asin(float(np.clip(u[1], -1.0, 1.0)))

        # Body aero (TPS belly + axial nose/tail)
        cd_belly = 1.48 + 0.35 / (1.0 + math.exp(-(mach - 1.5) * 1.4)) if mach > 1.0 else 1.28 + 0.16 * math.sin(min(mach, 1.0) * math.pi * 0.5)
        cd_ax = 0.26 + 0.28 * math.exp(-((mach - 1.05) / 0.25) ** 2)
        s_lat_norm = math.sqrt(u[0] ** 2 + u[1] ** 2)
        s_eff = S_REF_AXIAL * abs(u[2]) + S_BELLY_BODY * (s_lat_norm ** 2)
        cd_eff = (cd_ax * S_REF_AXIAL * abs(u[2]) + cd_belly * S_BELLY_BODY * (s_lat_norm ** 2)) / max(s_eff, 1e-4)
        f_body_drag = -q * s_eff * cd_eff * u

        # Windward belly lift (+X skyward for alpha < 90 deg, u_x < 0)
        c_l_body = 0.85 * math.sin(alpha) * math.cos(alpha) * (1.0 if mach > 1.5 else 0.7)
        n_belly_lee = np.array([1.0, 0.0, 0.0])
        l_dir = n_belly_lee - np.dot(n_belly_lee, u) * u
        ln = float(np.linalg.norm(l_dir))
        f_body_lift = (q * S_BELLY_BODY * c_l_body * (l_dir / ln)) if ln > 1e-4 else np.zeros(3)

        # Body center of pressure (hypersonic aft shift vs subsonic/supersonic nose shift)
        cp_z = (0.480 if mach > 5.0 else (0.505 if mach > 1.2 else 0.495)) * L_TOTAL
        f_tot = f_body_drag + f_body_lift
        tau_tot = np.cross(np.array([0.0, 0.0, cp_z]) - com, f_tot)

        # Individual 4-flap panel forces via live MuJoCo 3D body rotations (captures 140° dihedral!)
        cd_p = self._cd_panel(mach)
        hinge_tau: dict[str, float] = {}
        for fn, fl in self.flaps.items():
            R_bf = self.data.xmat[fl.bid].reshape(3, 3)
            r_hinge = self.data.xpos[fl.bid]
            if flat_dihedral_override and "fwd" in fn:
                # Synthetic 180° flat baseline rotated only by q about local Z
                qv = float(self.data.qpos[fl.qadr]) * (1.0 if "left" in fn else -1.0)
                n_lee = np.array([math.cos(qv), math.sin(qv), 0.0])
                r_cp = r_hinge + np.array([0.0, (1.0 if "left" in fn else -1.0) * fl.cp_local[1], fl.cp_local[2]])
                h_ax = np.array([0.0, 0.0, 1.0 if "left" in fn else -1.0])
            else:
                n_lee = R_bf @ fl.n_lee_local
                r_cp = r_hinge + R_bf @ fl.cp_local
                h_ax = R_bf @ fl.h_axis_local
            vn = float(np.dot(u, n_lee))
            f_fl = -q * fl.area_m2 * cd_p * abs(vn) * vn * n_lee
            f_tot += f_fl
            tau_tot += np.cross(r_cp - com, f_fl)
            hinge_tau[fn] = float(np.dot(np.cross(r_cp - r_hinge, f_fl), h_ax))

        # Normalize using S_BELLY_BODY + total flap area (565 m^2 ref)
        s_ref = S_BELLY_BODY + sum(f.area_m2 for f in self.flaps.values())
        cd_tot = float(np.dot(f_tot, -u)) / max(q * s_ref, 1e-6)
        f_perp = f_tot - np.dot(f_tot, u) * u
        cl_tot = float(np.dot(f_perp, l_dir / max(ln, 1e-6))) / max(q * s_ref, 1e-6)
        return AeroOutput(f_tot, tau_tot, hinge_tau, q, mach, alpha, beta, cd_tot, cl_tot)

    def tvc_torque_matrix(self, active_engines: tuple[int, ...] = (0, 1, 2), thrust_n: float = THRUST_SL_NOM_N) -> np.ndarray:
        """Returns 3x(2*len(active_engines)) torque Jacobian [N*m/rad] around CoM for (gx, gy) gimbals."""
        self.data.qpos[:] = self.model.qpos0
        mujoco.mj_kinematics(self.model, self.data)
        eps = 1e-3
        cols = []
        for idx in active_engines:
            sid, jx, jy = self.sl_sites[idx]
            for jid in (jx, jy):
                qadr = int(self.model.jnt_qposadr[jid])
                self.data.qpos[qadr] = +eps
                mujoco.mj_kinematics(self.model, self.data)
                tp = np.cross(self.data.site_xpos[sid] - self.com_b, thrust_n * self.data.site_xmat[sid].reshape(3, 3)[:, 2])
                self.data.qpos[qadr] = -eps
                mujoco.mj_kinematics(self.model, self.data)
                tm = np.cross(self.data.site_xpos[sid] - self.com_b, thrust_n * self.data.site_xmat[sid].reshape(3, 3)[:, 2])
                self.data.qpos[qadr] = 0.0
                cols.append((tp - tm) / (2.0 * eps))
        mujoco.mj_kinematics(self.model, self.data)
        return np.column_stack(cols)

    def rcs_wrench_matrix(self) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Returns (names, B_force[3xN], B_torque[3xN]) per 1 N nozzle thrust."""
        self.data.qpos[:] = self.model.qpos0
        mujoco.mj_kinematics(self.model, self.data)
        names, bf, bt = [], [], []
        for nm, sid in self.rcs_sites:
            p = self.data.site_xpos[sid]
            e = self.data.site_xmat[sid].reshape(3, 3)[:, 2]
            f = -e / np.linalg.norm(e)  # reaction force opposes exhaust +Z site axis
            names.append(nm)
            bf.append(f)
            bt.append(np.cross(p - self.com_b, f))
        return names, np.column_stack(bf), np.column_stack(bt)
