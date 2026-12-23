"""64-bit RK4 3D orbital propagator (rotating Earth + J2) for Ship > 100 km hand-off."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

MU_EARTH = 3.986004418e14     # m^3/s^2
R_EARTH = 6_378_137.0         # WGS-84 equatorial radius (m)
J2 = 1.08262668e-3            # Earth zonal harmonic
OMEGA_EARTH = 7.2921159e-5    # rad/s
G0 = 9.80665


def _enu_basis(lat_rad: float, lon_rad: float) -> np.ndarray:
    """Columns are [East, North, Up] unit vectors in ECEF frame."""
    sl, cl = math.sin(lat_rad), math.cos(lat_rad)
    sg, cg = math.sin(lon_rad), math.cos(lon_rad)
    e = np.array([-sg, cg, 0.0])
    n = np.array([-sl * cg, -sl * sg, cl])
    u = np.array([cl * cg, cl * sg, sl])
    return np.column_stack((e, n, u))


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def enu_to_eci(
    pos_enu_m: np.ndarray,
    vel_enu_m_s: np.ndarray,
    t_s: float,
    pad_lat_deg: float = 25.997,
    pad_lon_deg: float = -97.157,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert local Pad 2 ENU state (m, m/s) to 64-bit ECI state (m, m/s)."""
    lat = math.radians(pad_lat_deg)
    lon = math.radians(pad_lon_deg)
    basis = _enu_basis(lat, lon)
    r_pad_ecef = R_EARTH * basis[:, 2]
    r_ecef = r_pad_ecef + basis @ np.asarray(pos_enu_m, dtype=np.float64)
    v_ecef = basis @ np.asarray(vel_enu_m_s, dtype=np.float64)

    R_e2i = _rot_z(OMEGA_EARTH * t_s)
    r_eci = R_e2i @ r_ecef
    w_vec = np.array([0.0, 0.0, OMEGA_EARTH])
    v_eci = R_e2i @ (v_ecef + np.cross(w_vec, r_ecef))
    return r_eci, v_eci


def eci_to_enu(
    r_eci_m: np.ndarray,
    v_eci_m_s: np.ndarray,
    t_s: float,
    pad_lat_deg: float = 25.997,
    pad_lon_deg: float = -97.157,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert 64-bit ECI state back to local Pad 2 ENU frame (m, m/s)."""
    lat = math.radians(pad_lat_deg)
    lon = math.radians(pad_lon_deg)
    basis = _enu_basis(lat, lon)
    r_pad_ecef = R_EARTH * basis[:, 2]

    R_i2e = _rot_z(-OMEGA_EARTH * t_s)
    r_ecef = R_i2e @ np.asarray(r_eci_m, dtype=np.float64)
    v_i_in_e = R_i2e @ np.asarray(v_eci_m_s, dtype=np.float64)
    w_vec = np.array([0.0, 0.0, OMEGA_EARTH])
    v_ecef = v_i_in_e - np.cross(w_vec, r_ecef)

    pos_enu = basis.T @ (r_ecef - r_pad_ecef)
    vel_enu = basis.T @ v_ecef
    return pos_enu, vel_enu


@dataclass
class OrbitalState:
    t_s: float
    r_eci_m: np.ndarray
    v_eci_m_s: np.ndarray
    mass_kg: float
    prop_kg: float
    payload_deployed: bool = False

    @property
    def alt_m(self) -> float:
        return float(np.linalg.norm(self.r_eci_m)) - R_EARTH

    @property
    def speed_m_s(self) -> float:
        return float(np.linalg.norm(self.v_eci_m_s))

    def specific_energy_j_kg(self) -> float:
        r = float(np.linalg.norm(self.r_eci_m))
        v2 = float(np.dot(self.v_eci_m_s, self.v_eci_m_s))
        return 0.5 * v2 - MU_EARTH / r

    def angular_momentum(self) -> np.ndarray:
        return np.cross(self.r_eci_m, self.v_eci_m_s)

    def orbital_elements_summary(self) -> dict[str, float]:
        r = float(np.linalg.norm(self.r_eci_m))
        v2 = float(np.dot(self.v_eci_m_s, self.v_eci_m_s))
        eps = 0.5 * v2 - MU_EARTH / r
        a = -MU_EARTH / (2.0 * eps) if abs(eps) > 1e-6 else math.inf
        h_vec = np.cross(self.r_eci_m, self.v_eci_m_s)
        h_mag = float(np.linalg.norm(h_vec))
        e_vec = (np.cross(self.v_eci_m_s, h_vec) / MU_EARTH) - (self.r_eci_m / r)
        e = float(np.linalg.norm(e_vec))
        inc_deg = math.degrees(math.acos(float(np.clip(h_vec[2] / max(h_mag, 1e-9), -1.0, 1.0))))
        r_p = a * (1.0 - e) if math.isfinite(a) else r
        r_a = a * (1.0 + e) if math.isfinite(a) and e < 1.0 else math.inf
        return {
            "alt_km": (r - R_EARTH) * 1e-3,
            "perigee_km": (r_p - R_EARTH) * 1e-3,
            "apogee_km": (r_a - R_EARTH) * 1e-3 if math.isfinite(r_a) else math.inf,
            "ecc": e,
            "inc_deg": inc_deg,
        }


def _accel_j2(r_eci: np.ndarray, include_j2: bool = True) -> np.ndarray:
    r2 = float(np.dot(r_eci, r_eci))
    r = math.sqrt(r2)
    r3 = r2 * r
    a = -MU_EARTH * r_eci / r3
    if not include_j2:
        return a
    z2_r2 = (r_eci[2] * r_eci[2]) / r2
    k = 1.5 * J2 * MU_EARTH * (R_EARTH ** 2) / (r2 * r3)
    a = a + np.array([
        k * r_eci[0] * (5.0 * z2_r2 - 1.0),
        k * r_eci[1] * (5.0 * z2_r2 - 1.0),
        k * r_eci[2] * (5.0 * z2_r2 - 3.0),
    ], dtype=np.float64)
    return a


def _upper_atmo_rho(alt_m: float) -> float:
    """Simple exponential thermosphere density for > 90 km orbital drag."""
    h_km = alt_m * 1e-3
    if h_km > 600.0:
        return 0.0
    if h_km < 100.0:
        return 5.6e-7 * math.exp(-(h_km - 100.0) / 6.0)
    if h_km < 200.0:
        return 5.6e-7 * math.exp(-(h_km - 100.0) / 27.0)
    return 2.5e-10 * math.exp(-(h_km - 200.0) / 53.0)


class OrbitalPropagator64:
    """RK4 orbital propagator supporting finite burns, J2, drag, and MuJoCo hand-off."""

    def __init__(
        self,
        include_j2: bool = True,
        include_drag: bool = True,
        cd_area_m2: float = 120.0,
        pad_lat_deg: float = 25.997,
        pad_lon_deg: float = -97.157,
    ):
        self.include_j2 = include_j2
        self.include_drag = include_drag
        self.cd_area_m2 = cd_area_m2
        self.pad_lat_deg = pad_lat_deg
        self.pad_lon_deg = pad_lon_deg

    def handoff_from_enu(
        self,
        t_s: float,
        pos_enu_m: np.ndarray,
        vel_enu_m_s: np.ndarray,
        mass_kg: float,
        prop_kg: float,
    ) -> OrbitalState:
        r_eci, v_eci = enu_to_eci(pos_enu_m, vel_enu_m_s, t_s, self.pad_lat_deg, self.pad_lon_deg)
        return OrbitalState(float(t_s), r_eci, v_eci, float(mass_kg), float(prop_kg))

    def handoff_to_enu(self, st: OrbitalState) -> tuple[np.ndarray, np.ndarray]:
        return eci_to_enu(st.r_eci_m, st.v_eci_m_s, st.t_s, self.pad_lat_deg, self.pad_lon_deg)

    def step(
        self,
        st: OrbitalState,
        dt: float,
        thrust_eci_n: np.ndarray | None = None,
        isp_s: float = 380.0,
    ) -> OrbitalState:
        f_thr = np.zeros(3, dtype=np.float64) if thrust_eci_n is None else np.asarray(thrust_eci_n, dtype=np.float64)
        f_mag = float(np.linalg.norm(f_thr))
        if st.prop_kg <= 0.0:
            f_thr = np.zeros(3, dtype=np.float64)
            f_mag = 0.0
        mdot = f_mag / max(isp_s * G0, 1.0)
        m_now = max(st.mass_kg, 1.0)

        def deriv(r: np.ndarray, v: np.ndarray, m: float) -> tuple[np.ndarray, np.ndarray]:
            a = _accel_j2(r, self.include_j2)
            if self.include_drag:
                alt = float(np.linalg.norm(r)) - R_EARTH
                rho = _upper_atmo_rho(alt)
                if rho > 0.0:
                    v_rel = v - np.cross(np.array([0.0, 0.0, OMEGA_EARTH]), r)
                    vm = float(np.linalg.norm(v_rel))
                    a = a - (0.5 * rho * self.cd_area_m2 * vm / max(m, 1.0)) * v_rel
            if f_mag > 0.0:
                a = a + f_thr / max(m, 1.0)
            return v, a

        r0, v0 = st.r_eci_m, st.v_eci_m_s
        k1r, k1v = deriv(r0, v0, m_now)
        k2r, k2v = deriv(r0 + 0.5 * dt * k1r, v0 + 0.5 * dt * k1v, max(m_now - 0.5 * mdot * dt, 1.0))
        k3r, k3v = deriv(r0 + 0.5 * dt * k2r, v0 + 0.5 * dt * k2v, max(m_now - 0.5 * mdot * dt, 1.0))
        k4r, k4v = deriv(r0 + dt * k3r, v0 + dt * k3v, max(m_now - mdot * dt, 1.0))

        r1 = r0 + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        v1 = v0 + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        dprop = min(st.prop_kg, mdot * dt)
        return OrbitalState(
            t_s=st.t_s + dt,
            r_eci_m=r1,
            v_eci_m_s=v1,
            mass_kg=st.mass_kg - dprop,
            prop_kg=st.prop_kg - dprop,
            payload_deployed=st.payload_deployed,
        )

    def deploy_payload(self, st: OrbitalState, payload_mass_kg: float) -> OrbitalState:
        if st.payload_deployed:
            return st
        return OrbitalState(
            t_s=st.t_s, r_eci_m=st.r_eci_m.copy(), v_eci_m_s=st.v_eci_m_s.copy(),
            mass_kg=max(1.0, st.mass_kg - payload_mass_kg), prop_kg=st.prop_kg,
            payload_deployed=True,
        )
