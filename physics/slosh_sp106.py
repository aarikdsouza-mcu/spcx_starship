"""NASA SP-106 / Dodge (2000) 2-DOF damped spherical pendulum propellant slosh.

Uses the perturbation reaction-force formulation so MuJoCo rigid-body mass
properties do not need per-step mutation and sloshing mass m1 is never
double-counted. Works identically at 1:1 (R = 4.5 m) and 1:10 (R = 0.45 m).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

XI_1 = 1.8411837813406593  # First root of J_1'(xi) = 0
G0 = 9.80665


def _tanh_over_x(x: float) -> float:
    """Smooth tanh(x)/x as x -> 0."""
    if abs(x) < 1e-6:
        return 1.0 - (x * x) / 3.0
    return math.tanh(x) / x


@dataclass(frozen=True)
class TankSpec:
    name: str
    vehicle: str                 # "booster" or "ship"
    radius_m: float
    height_max_m: float
    z_bottom_m: float            # Tank bottom in vehicle frame (+Z noseward, 0 = aft exit)
    density_kg_m3: float
    mass_cap_kg: float
    zeta_bare: float = 0.008     # Bare stainless cylinder (0.005 - 0.01)
    zeta_baffle: float = 0.045   # Effective damping w/ ring baffles + downcomer (0.03 - 0.08)
    has_baffles: bool = True
    inlet_radial_m: float = 0.85 # Radial distance of downcomer/feed port from axis
    inlet_min_depth_m: float = 0.25
    is_header: bool = False


@dataclass(frozen=True)
class SloshModeParams:
    h_m: float                   # Undisturbed liquid depth
    m_liq_kg: float
    m1_kg: float                 # Sloshing mass (first mode)
    m0_kg: float                 # Rigidly attached mass (m_liq - m1)
    omega1_rad_s: float
    freq1_hz: float
    L1_m: float                  # Equivalent pendulum length
    z_bob_m: float               # Bob height above tank bottom (from SP-106 moment match)
    z_hinge_m: float             # Hinge height above tank bottom (z_bob + L1)
    z0_m: float                  # Fixed mass m0 height above tank bottom (preserves CoM)
    z_com_m: float               # Undisturbed liquid CoM in vehicle frame
    zeta_eff: float              # Effective damping ratio including wave-breaking boost
    s_linear_max: float          # Linear breaking limit (eta_wall ~ 0.54 R -> s_lin)


@dataclass
class SloshState:
    # Horizontal unit-vector projection of hinge->bob vector in body frame (+X, +Y).
    # Equilibrium under positive axial acceleration (+Z) is (0, 0) (hanging aft).
    sx: float = 0.0
    sy: float = 0.0
    dsx: float = 0.0
    dsy: float = 0.0
    uncovered_timer_s: float = 0.0
    bubble_latched: bool = False
    wave_angle_rad: float = 0.0
    wall_amp_m: float = 0.0
    h_at_inlet_m: float = 0.0
    low_g_active: bool = False


@dataclass
class UllageBubbleEvent:
    tank_name: str
    vehicle: str
    t_s: float
    h_at_inlet_m: float
    wave_angle_deg: float
    a_axial_m_s2: float
    reason: str


@dataclass
class TankSloshOutput:
    name: str
    params: SloshModeParams
    state: SloshState
    # Perturbation force/torque in body frame about ref_cg_z_m (for data.xfrc_applied)
    delta_force_b: np.ndarray
    delta_torque_b: np.ndarray
    # Effective rotational inertia adjustment (parallel-axis term about ref_cg_z_m)
    slosh_inertia_delta_kg_m2: float
    wave_breaking: bool
    bubble_event: UllageBubbleEvent | None


def compute_sp106_params(
    spec: TankSpec,
    m_liq_kg: float,
    a_eff_m_s2: float,
    s_mag: float = 0.0,
    a_min_m_s2: float = 0.05,
    use_bottom_pressure: bool = False,
) -> SloshModeParams:
    """Exact NASA SP-106 / Dodge (2000) cylindrical tank first-mode pendulum parameters."""
    R = max(spec.radius_m, 1e-4)
    m_liq = float(np.clip(m_liq_kg, 0.0, spec.mass_cap_kg))
    area = math.pi * R * R
    h = float(np.clip(m_liq / max(spec.density_kg_m3 * area, 1e-6), 0.0, spec.height_max_m))
    a_safe = max(float(a_eff_m_s2), a_min_m_s2)

    if h < 1e-4 or m_liq < 1e-3:
        z_com = spec.z_bottom_m + 0.5 * h
        return SloshModeParams(
            h_m=h, m_liq_kg=m_liq, m1_kg=0.0, m0_kg=m_liq,
            omega1_rad_s=0.0, freq1_hz=0.0, L1_m=R / XI_1,
            z_bob_m=0.5 * h, z_hinge_m=0.5 * h + R / XI_1,
            z0_m=0.5 * h, z_com_m=z_com,
            zeta_eff=spec.zeta_baffle if spec.has_baffles else spec.zeta_bare,
            s_linear_max=0.85,
        )

    x = XI_1 * h / R
    tanh_x = math.tanh(x)
    # m1 / m_liq = [2 / (xi1^2 - 1)] * [tanh(xi1*h/R) / (xi1*h/R)]
    frac_m1 = (2.0 / (XI_1 * XI_1 - 1.0)) * _tanh_over_x(x)
    frac_m1 = float(np.clip(frac_m1, 0.0, 0.90))
    m1 = m_liq * frac_m1
    m0 = m_liq - m1

    omega1_sq = (a_safe * XI_1 / R) * tanh_x
    omega1 = math.sqrt(max(omega1_sq, 1e-9))
    L1 = R / (XI_1 * max(tanh_x, 1e-4))
    L1 = float(np.clip(L1, 0.05 * R, 25.0 * R))

    # Vertical positions above tank bottom (0 = bottom, h = undisturbed free surface)
    if use_bottom_pressure and x > 0.25:
        d_below_surf = (R / XI_1) / tanh_x
        z_bob = max(0.0, h - d_below_surf)
    else:
        # Dodge (2000) / SP-106 sidewall-moment equivalent bob height
        z_bob = h - (R / XI_1) * math.tanh(0.5 * x)
    z_hinge = z_bob + L1
    z_com_local = 0.5 * h
    z0 = (m_liq * z_com_local - m1 * z_bob) / max(m0, 1e-9)

    # Dodge linear breaking-wave amplitude limit: eta_wall <= R / xi1 ~ 0.54 R
    # Surface slope ~ s * L1 / R  => linear limit s_lin ~ 0.54 * R / L1
    s_lin = float(np.clip(0.543 * R / max(L1, 1e-4), 0.12, 0.65))
    base_zeta = spec.zeta_baffle if spec.has_baffles else spec.zeta_bare
    # Smoothly escalate damping when wave exceeds linear regime (splashing/breaking dissipation)
    excess = max(0.0, s_mag - s_lin) / max(1.0 - s_lin, 0.1)
    zeta_eff = float(np.clip(base_zeta + 0.24 * excess * excess, base_zeta, 0.35))

    return SloshModeParams(
        h_m=h,
        m_liq_kg=m_liq,
        m1_kg=m1,
        m0_kg=m0,
        omega1_rad_s=omega1,
        freq1_hz=omega1 / (2.0 * math.pi),
        L1_m=L1,
        z_bob_m=z_bob,
        z_hinge_m=z_hinge,
        z0_m=z0,
        z_com_m=spec.z_bottom_m + z_com_local,
        zeta_eff=zeta_eff,
        s_linear_max=s_lin,
    )


class TankSloshModel:
    """RK4 integrator for a single tank's 2-DOF damped spherical pendulum."""

    def __init__(self, spec: TankSpec, s_cap: float = 0.85, inlet_debounce_s: float = 0.10):
        self.spec = spec
        self.s_cap = float(s_cap)
        self.inlet_debounce_s = float(inlet_debounce_s)
        self.state = SloshState()
        self.last_params = compute_sp106_params(spec, spec.mass_cap_kg, G0)

    def reset(self, sx: float = 0.0, sy: float = 0.0) -> None:
        self.state = SloshState(sx=sx, sy=sy)

    def step(
        self,
        dt: float,
        t_s: float,
        m_liq_kg: float,
        a_sensed_b: np.ndarray,
        omega_b: np.ndarray,
        alpha_b: np.ndarray,
        ref_cg_z_m: float,
        check_inlet: bool = True,
    ) -> TankSloshOutput:
        """Advance tank slosh by dt (s) using vehicle proper acceleration and rates.

        Args:
            a_sensed_b: Proper (non-gravitational) acceleration at ref_cg in body frame (m/s^2).
                        Standing on the pad gives [0, 0, +9.81].
            omega_b:    Body angular velocity [wx, wy, wz] in body frame (rad/s).
            alpha_b:    Body angular acceleration [ax, ay, az] in body frame (rad/s^2).
            ref_cg_z_m: Axial coordinate of vehicle CoM in same frame as spec.z_bottom_m.
        """
        st = self.state
        s_mag_prev = math.hypot(st.sx, st.sy)
        # Estimate hinge acceleration in body frame before parameter refresh
        r_h_approx = np.array([0.0, 0.0, self.spec.z_bottom_m + self.last_params.z_hinge_m - ref_cg_z_m])
        a_h = (
            np.asarray(a_sensed_b, dtype=float)
            + np.cross(alpha_b, r_h_approx)
            + np.cross(omega_b, np.cross(omega_b, r_h_approx))
        )
        a_axial = float(a_h[2])
        p = compute_sp106_params(self.spec, m_liq_kg, a_axial, s_mag=s_mag_prev)
        self.last_params = p

        # Update hinge offset with exact live z_hinge_m
        r_h = np.array([0.0, 0.0, self.spec.z_bottom_m + p.z_hinge_m - ref_cg_z_m])
        r_bob_eq = np.array([0.0, 0.0, self.spec.z_bottom_m + p.z_bob_m - ref_cg_z_m])
        a_h = (
            np.asarray(a_sensed_b, dtype=float)
            + np.cross(alpha_b, r_h)
            + np.cross(omega_b, np.cross(omega_b, r_h))
        )
        a_eff_spring = max(float(a_h[2]), 0.05)
        st.low_g_active = float(a_h[2]) < 0.5

        if p.m1_kg < 1e-3 or dt <= 0.0:
            zero = np.zeros(3, dtype=float)
            return TankSloshOutput(
                name=self.spec.name, params=p, state=st,
                delta_force_b=zero, delta_torque_b=zero,
                slosh_inertia_delta_kg_m2=0.0, wave_breaking=False, bubble_event=None,
            )

        wz = float(omega_b[2])
        inv_L = 1.0 / max(p.L1_m, 1e-4)
        k_spring = a_eff_spring * inv_L
        c_damp = 2.0 * p.zeta_eff * p.omega1_rad_s
        ax_drive = -float(a_h[0]) * inv_L
        ay_drive = -float(a_h[1]) * inv_L

        def rhs(y: np.ndarray) -> np.ndarray:
            sx, sy, dsx, dsy = y
            # 2-DOF spherical pendulum + roll-rate Coriolis + viscous/baffle damping
            ddsx = ax_drive - c_damp * dsx - k_spring * sx + 2.0 * wz * dsy
            ddsy = ay_drive - c_damp * dsy - k_spring * sy - 2.0 * wz * dsx
            return np.array([dsx, dsy, ddsx, ddsy], dtype=float)

        y0 = np.array([st.sx, st.sy, st.dsx, st.dsy], dtype=float)
        k1 = rhs(y0)
        k2 = rhs(y0 + 0.5 * dt * k1)
        k3 = rhs(y0 + 0.5 * dt * k2)
        k4 = rhs(y0 + dt * k3)
        y1 = y0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        # Nonlinear wall-impact / wave-breaking cap
        s_mag = math.hypot(y1[0], y1[1])
        if s_mag > self.s_cap:
            scale = self.s_cap / s_mag
            nx, ny = y1[0] / s_mag, y1[1] / s_mag
            y1[0] *= scale
            y1[1] *= scale
            v_rad = y1[2] * nx + y1[3] * ny
            if v_rad > 0.0:
                y1[2] -= 1.35 * v_rad * nx
                y1[3] -= 1.35 * v_rad * ny
            s_mag = self.s_cap

        st.sx, st.sy, st.dsx, st.dsy = float(y1[0]), float(y1[1]), float(y1[2]), float(y1[3])
        deriv = rhs(y1)
        ddsx, ddsy = float(deriv[2]), float(deriv[3])

        # Exact perturbation force/torque so rigid body mass m_liq isn't double-counted:
        # F_rod_on_tank = -m1 * (a_h_perp + L1 * dds_perp)
        # F_rigid_m1    = -m1 * a_h_perp
        # delta_F       = -m1 * L1 * dds_perp
        f_bob_perp = np.array([
            -p.m1_kg * (float(a_h[0]) + p.L1_m * ddsx),
            -p.m1_kg * (float(a_h[1]) + p.L1_m * ddsy),
            0.0,
        ], dtype=float)
        f_rigid_perp = np.array([
            -p.m1_kg * float(a_h[0]),
            -p.m1_kg * float(a_h[1]),
            0.0,
        ], dtype=float)
        delta_force_b = f_bob_perp - f_rigid_perp
        delta_torque_b = np.cross(r_h, f_bob_perp) - np.cross(r_bob_eq, f_rigid_perp)

        # Effective pendulum contribution to transverse rotational inertia (for GNC / I_stack)
        inertia_delta = p.m1_kg * (r_bob_eq[2] ** 2 - r_h[2] ** 2)

        # Free-surface angle & wave height at tank wall
        st.wave_angle_rad = math.asin(float(np.clip(s_mag, 0.0, 0.999)))
        st.wall_amp_m = self.spec.radius_m * math.tan(min(st.wave_angle_rad, math.radians(70.0)))
        wave_breaking = s_mag > p.s_linear_max

        # Inlet coverage / ullage bubble ingestion check
        bubble_event: UllageBubbleEvent | None = None
        h_inlet = p.h_m - self.spec.inlet_radial_m * math.tan(min(st.wave_angle_rad, math.radians(75.0)))
        if float(a_h[2]) <= -0.15:
            # Negative proper axial acceleration lifts liquid away from aft sump
            h_inlet = 0.0
        st.h_at_inlet_m = max(0.0, h_inlet)

        if check_inlet and p.h_m > 0.05:
            exposed = (st.h_at_inlet_m < self.spec.inlet_min_depth_m) or (float(a_h[2]) <= -0.15)
            if exposed:
                st.uncovered_timer_s += dt
                if st.uncovered_timer_s >= self.inlet_debounce_s and not st.bubble_latched:
                    st.bubble_latched = True
                    reason = (
                        "NEG-G ULLAGE FLOAT" if float(a_h[2]) <= -0.15
                        else f"WAVE EXPOSED INLET ({st.h_at_inlet_m:.2f} m < {self.spec.inlet_min_depth_m:.2f} m)"
                    )
                    bubble_event = UllageBubbleEvent(
                        tank_name=self.spec.name,
                        vehicle=self.spec.vehicle,
                        t_s=t_s,
                        h_at_inlet_m=st.h_at_inlet_m,
                        wave_angle_deg=math.degrees(st.wave_angle_rad),
                        a_axial_m_s2=float(a_h[2]),
                        reason=reason,
                    )
            else:
                st.uncovered_timer_s = max(0.0, st.uncovered_timer_s - 2.0 * dt)
                if st.uncovered_timer_s == 0.0:
                    st.bubble_latched = False

        return TankSloshOutput(
            name=self.spec.name,
            params=p,
            state=st,
            delta_force_b=delta_force_b,
            delta_torque_b=delta_torque_b,
            slosh_inertia_delta_kg_m2=inertia_delta,
            wave_breaking=wave_breaking,
            bubble_event=bubble_event,
        )


def make_v3_tank_specs(
    booster_prop_cap_kg: float = 3_650_000.0,
    booster_of_ratio: float = 3.6,
    booster_radius_m: float = 4.5,
    ship_prop_main_kg: float = 1_565_000.0,
    ship_of_ratio: float = 3.6,
    ship_radius_m: float = 4.5,
    include_headers: bool = True,
    has_baffles: bool = True,
) -> list[TankSpec]:
    """Create 1:1 Starship V3 LOX + CH4 tank specs for Booster and Ship."""
    b_lox = booster_prop_cap_kg * (booster_of_ratio / (1.0 + booster_of_ratio))
    b_ch4 = booster_prop_cap_kg - b_lox
    s_lox = ship_prop_main_kg * (ship_of_ratio / (1.0 + ship_of_ratio))
    s_ch4 = ship_prop_main_kg - s_lox

    specs = [
        TankSpec("booster_lox", "booster", booster_radius_m, 36.8, 3.8, 1230.0, b_lox,
                 has_baffles=has_baffles, inlet_radial_m=0.80, inlet_min_depth_m=0.30),
        TankSpec("booster_ch4", "booster", booster_radius_m, 27.6, 41.0, 450.0, b_ch4,
                 has_baffles=has_baffles, inlet_radial_m=0.90, inlet_min_depth_m=0.30),
        TankSpec("ship_lox", "ship", ship_radius_m, 16.0, 4.2, 1230.0, s_lox,
                 has_baffles=has_baffles, inlet_radial_m=0.85, inlet_min_depth_m=0.25),
        TankSpec("ship_ch4", "ship", ship_radius_m, 13.0, 20.6, 450.0, s_ch4,
                 has_baffles=has_baffles, inlet_radial_m=0.85, inlet_min_depth_m=0.25),
    ]
    if include_headers:
        specs.extend([
            TankSpec("ship_hdr_lox", "ship", 1.35, 3.8, 46.2, 1230.0, 27_300.0,
                     has_baffles=has_baffles, inlet_radial_m=0.25, inlet_min_depth_m=0.15, is_header=True),
            TankSpec("ship_hdr_ch4", "ship", 1.35, 2.9, 43.0, 450.0, 7_700.0,
                     has_baffles=has_baffles, inlet_radial_m=0.25, inlet_min_depth_m=0.15, is_header=True),
        ])
    return specs


class VehicleSloshSystem:
    """Manages all active propellant tanks for Booster + Ship and aggregates wrenches."""

    def __init__(self, specs: list[TankSpec]):
        self.tanks = {s.name: TankSloshModel(s) for s in specs}

    def step_all(
        self,
        dt: float,
        t_s: float,
        tank_masses_kg: dict[str, float],
        a_sensed_b: np.ndarray,
        omega_b: np.ndarray,
        alpha_b: np.ndarray,
        ref_cg_z_m: float,
        vehicle_filter: str | None = None,
        z_offsets_m: dict[str, float] | None = None,
        check_inlet: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, float, list[UllageBubbleEvent], dict[str, TankSloshOutput]]:
        f_tot = np.zeros(3, dtype=float)
        tau_tot = np.zeros(3, dtype=float)
        di_tot = 0.0
        events: list[UllageBubbleEvent] = []
        outputs: dict[str, TankSloshOutput] = {}

        for name, tank in self.tanks.items():
            if vehicle_filter is not None and tank.spec.vehicle != vehicle_filter:
                continue
            m = tank_masses_kg.get(name, 0.0)
            z_off = (z_offsets_m or {}).get(name, 0.0)
            out = tank.step(
                dt=dt,
                t_s=t_s,
                m_liq_kg=m,
                a_sensed_b=a_sensed_b,
                omega_b=omega_b,
                alpha_b=alpha_b,
                ref_cg_z_m=ref_cg_z_m - z_off,
                check_inlet=check_inlet,
            )
            f_tot += out.delta_force_b
            tau_tot += out.delta_torque_b
            di_tot += out.slosh_inertia_delta_kg_m2
            if out.bubble_event is not None:
                events.append(out.bubble_event)
            outputs[name] = out
        return f_tot, tau_tot, di_tot, events, outputs

    def max_wave_angle_deg(self, vehicle: str | None = None) -> float:
        vals = [
            math.degrees(t.state.wave_angle_rad)
            for t in self.tanks.values()
            if vehicle is None or t.spec.vehicle == vehicle
        ]
        return max(vals) if vals else 0.0
