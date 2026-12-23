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
    cp_local: np.ndarray     # Area-weighted aero center in flap body frame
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
        self.data.qpos[:] = self.model.qpos0
        mujoco.mj_forward(self.model, self.data)

        self.ship_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ship_v3")
        if self.ship_bid < 0:
            self.ship_bid = 1

        self._subtree_ids = self._collect_subtree_ids()
        p_ship, R_ws = self._ship_pose()
        com_w = self.data.subtree_com[self.ship_bid].copy()

        # Store mass, CoM, and inertia strictly in ship_v3 body frame
        self.mass_kg = float(self.model.body_subtreemass[self.ship_bid])
        self.com_b = R_ws.T @ (com_w - p_ship)
        self.I_b = self._compute_subtree_inertia(R_ws, com_w)

        # Discover flaps directly from XML bodies & compiled meshes
        self.flaps: dict[str, FlapInfo] = {}
        for fn in FLAP_NAMES:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, fn)
            if bid < 0:
                continue
            jadr = int(self.model.body_jntadr[bid])
            qadr = int(self.model.jnt_qposadr[jadr])
            h_ax = self.model.jnt_axis[jadr].copy()
            h_ax /= np.linalg.norm(h_ax)
            area, cp_loc, n_loc = self._flap_mesh_area_and_cp(bid, fn, R_ws)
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

    def _ship_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.data.xpos[self.ship_bid].copy(),
            self.data.xmat[self.ship_bid].reshape(3, 3).copy(),
        )

    def _collect_subtree_ids(self) -> list[int]:
        ids: list[int] = []
        for bid in range(self.model.nbody):
            cur = bid
            while cur != self.ship_bid and cur > 0:
                cur = int(self.model.body_parentid[cur])
            if cur == self.ship_bid:
                ids.append(bid)
        return ids

    def _compute_subtree_inertia(self, R_ws: np.ndarray, com_w: np.ndarray) -> np.ndarray:
        I_w = np.zeros((3, 3))
        for bid in self._subtree_ids:
            m = float(self.model.body_mass[bid])
            if m <= 0.0:
                continue
            R = self.data.ximat[bid].reshape(3, 3)
            I_loc = np.diag(self.model.body_inertia[bid])
            d = self.data.xipos[bid] - com_w
            I_w += R @ I_loc @ R.T + m * ((d @ d) * np.eye(3) - np.outer(d, d))
        return R_ws.T @ I_w @ R_ws

    def _flap_mesh_area_and_cp(
        self, bid: int, name: str, R_ws: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray]:
        p_wf = self.data.xpos[bid]
        R_wf = self.data.xmat[bid].reshape(3, 3)
        R_bf = R_ws.T @ R_wf

        best_area = 0.0
        best_res: tuple[float, np.ndarray, np.ndarray] | None = None
        for gid in range(self.model.ngeom):
            if (
                self.model.geom_bodyid[gid] == bid
                and self.model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH
            ):
                mid = int(self.model.geom_dataid[gid])
                v0 = int(self.model.mesh_vertadr[mid])
                nv = int(self.model.mesh_vertnum[mid])
                if nv < 3:
                    continue
                # Compiled mesh_vert -> world -> exact flap body frame
                verts_m = self.model.mesh_vert[v0:v0 + nv]
                p_wg = self.data.geom_xpos[gid]
                R_wg = self.data.geom_xmat[gid].reshape(3, 3)
                verts_w = verts_m @ R_wg.T + p_wg
                verts_f = (verts_w - p_wf) @ R_wf

                # SVD isolates the broadside plane (u1, u2) and thin normal (n_loc)
                center = np.mean(verts_f, axis=0)
                _, _, vt = np.linalg.svd(verts_f - center, full_matrices=False)
                u1, u2, n_loc = vt[0], vt[1], vt[2]
                n_loc = n_loc / np.linalg.norm(n_loc)
                if np.dot(R_bf @ n_loc, np.array([1.0, 0.0, 0.0])) < 0.0:
                    n_loc = -n_loc

                pts_2d = np.column_stack(((verts_f - center) @ u1, (verts_f - center) @ u2))
                hull = ConvexHull(pts_2d)
                hv = pts_2d[hull.vertices]
                x, y = hv[:, 0], hv[:, 1]
                x2, y2 = np.roll(x, -1), np.roll(y, -1)
                cross = x * y2 - x2 * y
                signed_area = 0.5 * float(np.sum(cross))
                area = abs(signed_area)
                if area > best_area and area > 1e-6:
                    c1 = float(np.sum((x + x2) * cross)) / (6.0 * signed_area)
                    c2 = float(np.sum((y + y2) * cross)) / (6.0 * signed_area)
                    cp_loc = center + c1 * u1 + c2 * u2
                    best_area = area
                    best_res = (area, cp_loc, n_loc)

        if best_res is not None:
            return best_res

        sgn = 1.0 if "left" in name else -1.0
        n_fb = np.array([1.0, 0.0, 0.0])
        if np.dot(R_bf @ n_fb, np.array([1.0, 0.0, 0.0])) < 0.0:
            n_fb = -n_fb
        if "aft" in name:
            return 47.0, np.array([0.0, sgn * 1.84, 5.83]), n_fb
        return 16.4, np.array([0.0, sgn * 1.14, 3.39]), n_fb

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
        p_ship, R_ws = self._ship_pose()
        com = self.com_b if com_override is None else np.asarray(com_override, float)
        speed = float(np.linalg.norm(v_rel_b))
        if speed < 0.2 or rho < 1e-9:
            return AeroOutput(
                np.zeros(3), np.zeros(3), {k: 0.0 for k in self.flaps},
                0.0, 0.0, math.pi / 2, 0.0, 0.0, 0.0,
            )

        mach = speed / max(a_sound, 100.0)
        q = 0.5 * rho * speed * speed
        u = v_rel_b / speed
        alpha = math.acos(float(np.clip(u[2], -1.0, 1.0)))
        beta = math.asin(float(np.clip(u[1], -1.0, 1.0)))

        # Body aero (TPS belly + axial nose/tail)
        cd_belly = (
            1.48 + 0.35 / (1.0 + math.exp(-(mach - 1.5) * 1.4))
            if mach > 1.0
            else 1.28 + 0.16 * math.sin(min(mach, 1.0) * math.pi * 0.5)
        )
        cd_ax = 0.26 + 0.28 * math.exp(-((mach - 1.05) / 0.25) ** 2)
        s_lat_norm = math.sqrt(u[0] ** 2 + u[1] ** 2)
        s_eff = S_REF_AXIAL * abs(u[2]) + S_BELLY_BODY * (s_lat_norm ** 2)
        cd_eff = (
            cd_ax * S_REF_AXIAL * abs(u[2]) + cd_belly * S_BELLY_BODY * (s_lat_norm ** 2)
        ) / max(s_eff, 1e-4)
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

        # Individual 4-flap panel forces in ship_v3 body frame (captures 140° dihedral)
        cd_p = self._cd_panel(mach)
        hinge_tau: dict[str, float] = {}
        for fn, fl in self.flaps.items():
            R_bf = R_ws.T @ self.data.xmat[fl.bid].reshape(3, 3)
            r_hinge = R_ws.T @ (self.data.xpos[fl.bid] - p_ship)
            if flat_dihedral_override and "fwd" in fn:
                # True 180° flat baseline rotated by q about hinge axis (q < 0 folds leeward +X_b)
                sgn = 1.0 if "left" in fn else -1.0
                qv = float(self.data.qpos[fl.qadr]) * sgn
                c, s = math.cos(qv), math.sin(qv)
                R_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
                n_lee = R_z @ np.array([1.0, 0.0, 0.0])
                r_cp = r_hinge + R_z @ np.array([0.0, fl.cp_local[1], fl.cp_local[2]])
                h_ax = np.array([0.0, 0.0, sgn])
            else:
                n_lee = R_bf @ fl.n_lee_local
                r_cp = r_hinge + R_bf @ fl.cp_local
                h_ax = R_bf @ fl.h_axis_local
            vn = float(np.dot(u, n_lee))
            f_fl = -q * fl.area_m2 * cd_p * abs(vn) * vn * n_lee
            f_tot += f_fl
            tau_tot += np.cross(r_cp - com, f_fl)
            hinge_tau[fn] = float(np.dot(np.cross(r_cp - r_hinge, f_fl), h_ax))

        s_ref = S_BELLY_BODY + sum(f.area_m2 for f in self.flaps.values())
        cd_tot = float(np.dot(f_tot, -u)) / max(q * s_ref, 1e-6)
        f_perp = f_tot - np.dot(f_tot, u) * u
        cl_tot = float(np.dot(f_perp, l_dir / max(ln, 1e-6))) / max(q * s_ref, 1e-6)
        return AeroOutput(f_tot, tau_tot, hinge_tau, q, mach, alpha, beta, cd_tot, cl_tot)

    def tvc_torque_matrix(
        self, active_engines: tuple[int, ...] = (0, 1, 2), thrust_n: float = THRUST_SL_NOM_N
    ) -> np.ndarray:
        """Returns 3x(2*len(active_engines)) body-frame torque Jacobian [N*m/rad] around CoM."""
        self.data.qpos[:] = self.model.qpos0
        mujoco.mj_kinematics(self.model, self.data)
        p_ship, R_ws = self._ship_pose()
        eps = 1e-3
        cols = []
        for idx in active_engines:
            sid, jx, jy = self.sl_sites[idx]
            for jid in (jx, jy):
                qadr = int(self.model.jnt_qposadr[jid])
                q0 = float(self.model.qpos0[qadr])

                self.data.qpos[qadr] = q0 + eps
                mujoco.mj_kinematics(self.model, self.data)
                p_p = R_ws.T @ (self.data.site_xpos[sid] - p_ship)
                d_p = R_ws.T @ self.data.site_xmat[sid].reshape(3, 3)[:, 2]
                tp = np.cross(p_p - self.com_b, thrust_n * d_p)

                self.data.qpos[qadr] = q0 - eps
                mujoco.mj_kinematics(self.model, self.data)
                p_m = R_ws.T @ (self.data.site_xpos[sid] - p_ship)
                d_m = R_ws.T @ self.data.site_xmat[sid].reshape(3, 3)[:, 2]
                tm = np.cross(p_m - self.com_b, thrust_n * d_m)

                self.data.qpos[qadr] = q0
                cols.append((tp - tm) / (2.0 * eps))
        mujoco.mj_kinematics(self.model, self.data)
        return np.column_stack(cols)

    def rcs_wrench_matrix(self) -> tuple[list[str], np.ndarray, np.ndarray]:
        """Returns (names, B_force[3xN], B_torque[3xN]) in ship_v3 body frame per 1 N nozzle thrust."""
        self.data.qpos[:] = self.model.qpos0
        mujoco.mj_kinematics(self.model, self.data)
        p_ship, R_ws = self._ship_pose()
        names, bf, bt = [], [], []
        for nm, sid in self.rcs_sites:
            p_b = R_ws.T @ (self.data.site_xpos[sid] - p_ship)
            e_b = R_ws.T @ self.data.site_xmat[sid].reshape(3, 3)[:, 2]
            f_b = -e_b / np.linalg.norm(e_b)  # reaction force opposes exhaust +Z site axis
            names.append(nm)
            bf.append(f_b)
            bt.append(np.cross(p_b - self.com_b, f_b))
        return names, np.column_stack(bf), np.column_stack(bt)