"""Composite V3 Booster+Ship mass/inertia, stacked & separated aero, and hot-stage physics."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from configs.vehicle_v3_ship import SHIP_V3, VehicleV3ShipConfig

G0 = 9.80665


def isa_simple(alt_m: float) -> tuple[float, float, float]:
    """Fallback ISA-style (rho, p_pa, a_sound) if physics.atmosphere isn't imported."""
    h = max(0.0, float(alt_m))
    if h <= 11_000.0:
        T = 288.15 - 0.0065 * h
        p = 101_325.0 * (T / 288.15) ** 5.255877
    elif h <= 20_000.0:
        T = 216.65
        p = 22_632.1 * math.exp(-G0 * (h - 11_000.0) / (287.05287 * T))
    elif h <= 32_000.0:
        T = 216.65 + 0.001 * (h - 20_000.0)
        p = 5_474.89 * (T / 216.65) ** (-34.16319)
    elif h <= 85_000.0:
        T = max(186.87, 228.65 + 0.0028 * (h - 32_000.0) if h < 47_000.0 else 270.65 - 0.0028 * max(0.0, h - 51_000.0))
        p = 868.02 * math.exp(-(h - 32_000.0) / 6_900.0)
    else:
        T = 186.87
        p = max(1e-6, 0.40 * math.exp(-(h - 85_000.0) / 5_800.0))
    rho = p / (287.05287 * max(T, 100.0))
    a_snd = math.sqrt(1.4 * 287.05287 * max(T, 100.0))
    return rho, p, a_snd


@dataclass
class RigidBodyProps:
    mass_kg: float
    com_z_m: float           # Local axial CoM (+Z noseward, 0 = stage aft exit plane)
    I_xy_kg_m2: float
    I_z_kg_m2: float


@dataclass
class CompositeState:
    attached: bool
    total_mass_kg: float
    com_z_m: float           # From Booster nozzle exit plane
    I_xy_kg_m2: float
    I_z_kg_m2: float
    booster: RigidBodyProps
    ship: RigidBodyProps
    ship_base_z_m: float     # Offset of Ship z=0 above Booster z=0
    tvc_arm_m: float         # Distance from composite CoM to Booster nozzle gimbal plane
    cp_z_m: float            # Estimated center of pressure (Mach dependent)
    static_margin_m: float   # com_z - cp_z (positive = aerodynamically stable nose-forward)


@dataclass
class AeroResult:
    force_b: np.ndarray      # Aerodynamic force in body frame (N)
    torque_b: np.ndarray     # Aerodynamic torque about CoM in body frame (N*m)
    q_pa: float
    mach: float
    alpha_rad: float
    q_alpha_pa_rad: float
    cp_z_m: float
    bending_moment_nm: float
    hinge_torque_max_nm: float
    flap_saturated: bool


@dataclass
class HotStageResult:
    ship_thrust_n: float
    ship_mdot_kg_s: float
    ship_force_b: np.ndarray
    booster_impingement_force_b: np.ndarray
    booster_impingement_torque_b: np.ndarray
    interstage_vent_pressure_pa: float
    sep_clearance_m: float


def compute_booster_props(
    m_dry_kg: float,
    m_lox_kg: float,
    m_ch4_kg: float,
    booster_height_m: float = 72.3,
    radius_m: float = 4.5,
    lox_bot_z: float = 3.8,
    lox_h_max: float = 36.8,
    ch4_bot_z: float = 41.0,
    ch4_h_max: float = 27.6,
    slosh_inertia_delta: float = 0.0,
) -> RigidBodyProps:
    """Compute live Booster mass, CoM, and cylindrical inertia tensor."""
    m_dry = float(m_dry_kg)
    m_lox = max(0.0, float(m_lox_kg))
    m_ch4 = max(0.0, float(m_ch4_kg))
    m_tot = m_dry + m_lox + m_ch4

    z_dry = 0.42 * booster_height_m  # Heavy aft thrust puck + 33 Raptor 3s
    h_lox = lox_h_max * min(1.0, m_lox / max(2_856_522.0, 1.0))
    h_ch4 = ch4_h_max * min(1.0, m_ch4 / max(793_478.0, 1.0))
    z_lox = lox_bot_z + 0.5 * h_lox
    z_ch4 = ch4_bot_z + 0.5 * h_ch4
    z_cg = (m_dry * z_dry + m_lox * z_lox + m_ch4 * z_ch4) / max(m_tot, 1.0)

    def cyl_ixy(m: float, h: float, zc: float) -> float:
        i_loc = m * (3.0 * radius_m ** 2 + h ** 2) / 12.0
        return i_loc + m * (zc - z_cg) ** 2

    i_xy = (
        cyl_ixy(m_dry, booster_height_m, z_dry)
        + cyl_ixy(m_lox, max(h_lox, 0.2), z_lox)
        + cyl_ixy(m_ch4, max(h_ch4, 0.2), z_ch4)
        + float(slosh_inertia_delta)
    )
    i_z = 0.5 * m_tot * radius_m ** 2 + 0.45 * m_dry * radius_m ** 2
    return RigidBodyProps(m_tot, z_cg, max(i_xy, 1e3), max(i_z, 1e3))


def compute_ship_props(
    cfg: VehicleV3ShipConfig,
    m_lox_main_kg: float,
    m_ch4_main_kg: float,
    m_hdr_lox_kg: float,
    m_hdr_ch4_kg: float,
    payload_attached: bool = True,
    slosh_inertia_delta: float = 0.0,
) -> RigidBodyProps:
    """Compute live Ship mass, CoM, and inertia (real depletion through SECO)."""
    m_dry = cfg.dry_mass_kg
    m_pl = cfg.payload_mass_kg if payload_attached else 0.0
    m_lox = max(0.0, m_lox_main_kg)
    m_ch4 = max(0.0, m_ch4_main_kg)
    m_hlox = max(0.0, m_hdr_lox_kg)
    m_hch4 = max(0.0, m_hdr_ch4_kg)
    m_tot = m_dry + m_pl + m_lox + m_ch4 + m_hlox + m_hch4

    lox_cap = cfg.prop_main_cap_kg * (cfg.of_ratio / (1.0 + cfg.of_ratio))
    ch4_cap = cfg.prop_main_cap_kg - lox_cap
    h_lox = cfg.lox_tank_height_m * min(1.0, m_lox / max(lox_cap, 1.0))
    h_ch4 = cfg.ch4_tank_height_m * min(1.0, m_ch4 / max(ch4_cap, 1.0))

    z_dry = 0.41 * cfg.height_m
    z_pl = 39.5
    z_lox = cfg.lox_tank_bot_z_m + 0.5 * h_lox
    z_ch4 = cfg.ch4_tank_bot_z_m + 0.5 * h_ch4
    z_hlox = 47.6
    z_hch4 = 44.4
    z_cg = (
        m_dry * z_dry + m_pl * z_pl + m_lox * z_lox
        + m_ch4 * z_ch4 + m_hlox * z_hlox + m_hch4 * z_hch4
    ) / max(m_tot, 1.0)

    def cyl_ixy(m: float, h: float, zc: float) -> float:
        return m * (3.0 * cfg.radius_m ** 2 + h ** 2) / 12.0 + m * (zc - z_cg) ** 2

    i_xy = (
        cyl_ixy(m_dry, cfg.height_m, z_dry)
        + cyl_ixy(m_pl, 8.0, z_pl)
        + cyl_ixy(m_lox, max(h_lox, 0.2), z_lox)
        + cyl_ixy(m_ch4, max(h_ch4, 0.2), z_ch4)
        + cyl_ixy(m_hlox, 2.5, z_hlox)
        + cyl_ixy(m_hch4, 2.0, z_hch4)
        + float(slosh_inertia_delta)
    )
    i_z = 0.5 * m_tot * cfg.radius_m ** 2 + 0.40 * m_dry * cfg.radius_m ** 2
    return RigidBodyProps(m_tot, z_cg, max(i_xy, 1e3), max(i_z, 1e3))


def estimate_stacked_cp_z(mach: float, booster_height_m: float = 72.3, ship_height_m: float = 52.1) -> float:
    """Transonic Cp migration for V3 stack (nosecone + 4 flaps + 3 T-layout grid fins)."""
    L = booster_height_m + ship_height_m  # 124.4 m
    m = max(0.0, float(mach))
    # Subsonic: forward nose/flaps lift pulls Cp higher (~0.62 L);
    # Transonic peak (M ~ 0.95-1.2): sharp shift rearward (~0.51 L);
    # Supersonic: stabilizes near ~0.55 L with grid fin authority aft.
    if m < 0.75:
        frac = 0.62 - 0.03 * m
    elif m < 1.35:
        bump = math.sin(math.pi * (m - 0.75) / 0.60)
        frac = 0.597 - 0.095 * bump
    else:
        frac = 0.55 + 0.04 * math.exp(-(m - 1.35) / 1.8)
    return frac * L


def compute_composite_state(
    booster: RigidBodyProps,
    ship: RigidBodyProps,
    attached: bool,
    mach: float = 0.0,
    booster_height_m: float = 72.3,
    ship_cfg: VehicleV3ShipConfig = SHIP_V3,
) -> CompositeState:
    """Parallel-axis composite mass, CoM, inertia, TVC arm, and stability margin."""
    ship_base_z = booster_height_m
    if not attached:
        cp_z = 0.56 * booster_height_m
        return CompositeState(
            attached=False, total_mass_kg=booster.mass_kg,
            com_z_m=booster.com_z_m, I_xy_kg_m2=booster.I_xy_kg_m2, I_z_kg_m2=booster.I_z_kg_m2,
            booster=booster, ship=ship, ship_base_z_m=ship_base_z,
            tvc_arm_m=booster.com_z_m, cp_z_m=cp_z, static_margin_m=booster.com_z_m - cp_z,
        )

    m_tot = booster.mass_kg + ship.mass_kg
    z_ship_world = ship_base_z + ship.com_z_m
    z_cg = (booster.mass_kg * booster.com_z_m + ship.mass_kg * z_ship_world) / max(m_tot, 1.0)
    d_b = booster.com_z_m - z_cg
    d_s = z_ship_world - z_cg
    I_xy = (booster.I_xy_kg_m2 + booster.mass_kg * d_b ** 2) + (ship.I_xy_kg_m2 + ship.mass_kg * d_s ** 2)
    I_z = booster.I_z_kg_m2 + ship.I_z_kg_m2
    cp_z = estimate_stacked_cp_z(mach, booster_height_m, ship_cfg.height_m)
    return CompositeState(
        attached=True, total_mass_kg=m_tot, com_z_m=z_cg,
        I_xy_kg_m2=I_xy, I_z_kg_m2=I_z,
        booster=booster, ship=ship, ship_base_z_m=ship_base_z,
        tvc_arm_m=z_cg, cp_z_m=cp_z, static_margin_m=z_cg - cp_z,
    )


def compute_stacked_aero(
    v_rel_b: np.ndarray,
    rho: float,
    a_sound: float,
    comp: CompositeState,
    ship_cfg: VehicleV3ShipConfig = SHIP_V3,
    booster_height_m: float = 72.3,
    grid_fin_angles_deg: tuple[float, ...] = (0.0, 90.0, 270.0),  # V3 T-layout (no fin at 180 deg tower side)
    grid_fin_area_m2: float = 11.5,
) -> AeroResult:
    """Stacked ascent aero: Ship nosecone wave drag + 4 flaps + 3 fixed T-layout grid fins."""
    speed = float(np.linalg.norm(v_rel_b))
    if speed < 0.2 or rho < 1e-8:
        z = np.zeros(3, dtype=float)
        return AeroResult(z, z, 0.0, 0.0, 0.0, 0.0, comp.cp_z_m, 0.0, 0.0, False)

    mach = speed / max(a_sound, 100.0)
    q = 0.5 * rho * speed * speed
    u = v_rel_b / speed
    # Angle of attack relative to +Z nose axis
    alpha = math.acos(float(np.clip(u[2], -1.0, 1.0)))

    # Axial Cd(M) with smooth transonic wave-drag bump (ogive nosecone + base drag)
    transonic = 0.26 * math.exp(-((mach - 1.05) / 0.24) ** 2)
    cd_axial = (0.24 + transonic + 0.08 / max(mach, 0.8)) if mach > 0.7 else 0.28
    c_n_alpha = 2.8 + 1.1 * math.exp(-((mach - 1.0) / 0.35) ** 2)  # Body + flaps normal slope
    s_ref = ship_cfg.ref_area_m2

    # Body axial & normal forces
    f_axial = -q * s_ref * cd_axial * u[2]
    v_perp = np.array([v_rel_b[0], v_rel_b[1], 0.0], dtype=float)
    vp_mag = float(np.linalg.norm(v_perp))
    if vp_mag > 1e-4:
        f_perp = -q * s_ref * c_n_alpha * math.sin(alpha) * (v_perp / vp_mag)
    else:
        f_perp = np.zeros(3, dtype=float)

    force_b = np.array([f_perp[0], f_perp[1], f_axial], dtype=float)
    r_cp = np.array([0.0, 0.0, comp.cp_z_m - comp.com_z_m])
    torque_b = np.cross(r_cp, force_b)

    # Asymmetric 3-fin V3 "T" layout (0 deg east, 90 deg north, 270 deg south; open 180 deg west)
    z_fin_arm = 63.0 - comp.com_z_m
    cd_fin = 0.45 + 0.30 * math.exp(-((mach - 1.02) / 0.25) ** 2)
    for ang_deg in grid_fin_angles_deg:
        ang = math.radians(ang_deg)
        r_fin = np.array([4.9 * math.cos(ang), 4.9 * math.sin(ang), z_fin_arm])
        f_fin = -q * grid_fin_area_m2 * cd_fin * 0.08 * np.array([u[0], u[1], u[2]])
        force_b += f_fin
        torque_b += np.cross(r_fin, f_fin)

    # Structural bending torque estimate from forward Ship flaps + nose crosswind torque
    flap_ht_max = 0.0
    flap_sat = False
    for flap in ship_cfg.flaps:
        z_fl = comp.ship_base_z_m + flap.axial_z_m - comp.com_z_m
        f_fl = -q * flap.area_m2 * 0.35 * math.sin(alpha) * (v_perp / max(vp_mag, 1e-4))
        torque_b += np.cross(np.array([0.0, flap.radial_y_m, z_fl]), f_fl)
        ht = float(np.linalg.norm(f_fl)) * flap.cp_offset_m
        flap_ht_max = max(flap_ht_max, ht)
        if ht > flap.max_hinge_torque_nm:
            flap_sat = True

    bending_nm = float(np.linalg.norm(f_perp)) * abs(comp.cp_z_m - comp.com_z_m)
    return AeroResult(
        force_b=force_b,
        torque_b=torque_b,
        q_pa=q,
        mach=mach,
        alpha_rad=alpha,
        q_alpha_pa_rad=q * alpha,
        cp_z_m=comp.cp_z_m,
        bending_moment_nm=bending_nm,
        hinge_torque_max_nm=flap_ht_max,
        flap_saturated=flap_sat,
    )


def compute_ship_aero(
    v_rel_b: np.ndarray,
    rho: float,
    a_sound: float,
    ship_cg_z_m: float,
    flap_deflect_rad: dict[str, float] | None = None,
    cfg: VehicleV3ShipConfig = SHIP_V3,
) -> AeroResult:
    """Separated Ship Mach-dependent aero for ascent, belly-flop reentry, and catch."""
    speed = float(np.linalg.norm(v_rel_b))
    if speed < 0.2 or rho < 1e-8:
        z = np.zeros(3, dtype=float)
        return AeroResult(z, z, 0.0, 0.0, 0.0, 0.0, 0.50 * cfg.height_m, 0.0, 0.0, False)

    mach = speed / max(a_sound, 100.0)
    q = 0.5 * rho * speed * speed
    u = v_rel_b / speed
    # Belly-flop AoA: u_z = 0 -> alpha = 90 deg
    alpha = math.acos(float(np.clip(u[2], -1.0, 1.0)))

    # Hypersonic Newtonian-like belly drag -> subsonic flat-plate drag
    cd_belly = 1.48 + 0.35 / (1.0 + math.exp(-(mach - 1.5) * 1.4)) if mach > 1.0 else 1.28 + 0.16 * math.sin(min(mach, 1.0) * math.pi * 0.5)
    cd_axial = 0.26 + 0.28 * math.exp(-((mach - 1.05) / 0.25) ** 2)

    s_belly = cfg.belly_area_m2
    s_ax = cfg.ref_area_m2
    s_eff_drag = s_ax * abs(math.cos(alpha)) + s_belly * (math.sin(alpha) ** 2)
    cd_eff = (cd_axial * s_ax * abs(math.cos(alpha)) + cd_belly * s_belly * (math.sin(alpha) ** 2)) / max(s_eff_drag, 1e-4)
    f_drag = -q * s_eff_drag * cd_eff * u

    # Windward TPS belly lift (L/D ~ 0.25-0.38 around trim AoA 55-75 deg)
    c_l = 0.85 * math.sin(alpha) * math.cos(alpha) * (1.0 if mach > 1.5 else 0.7)
    # Outward leeward normal (+X); windward TPS belly faces -X, nose is +Z (alpha < 90 deg -> lift along +X)
    n_belly = np.array([1.0, 0.0, 0.0])
    l_dir = n_belly - np.dot(n_belly, u) * u
    l_norm = float(np.linalg.norm(l_dir))
    f_lift = (q * s_belly * c_l * (l_dir / l_norm)) if l_norm > 1e-4 else np.zeros(3)

    # Windward TPS center of pressure shifts aft slightly at hypersonic speeds
    cp_z = (0.49 if mach > 5.0 else 0.52) * cfg.height_m
    force_b = f_drag + f_lift
    torque_b = np.cross(np.array([0.0, 0.0, cp_z - ship_cg_z_m]), force_b)

    # 4-flap aerodynamic control + hinge-torque saturation check
    ht_max = 0.0
    sat = False
    defs = flap_deflect_rad or {}
    for fl in cfg.flaps:
        delta = float(np.clip(defs.get(fl.name, math.radians(40.0)), 0.0, fl.max_deflect_rad))
        # Projected area normal to windward flow
        f_mag = q * fl.area_m2 * (1.35 if mach > 1.2 else 1.15) * (math.sin(alpha) ** 2) * math.sin(delta)
        f_fl = -f_mag * u
        torque_b += np.cross(np.array([0.0, fl.radial_y_m, fl.axial_z_m - ship_cg_z_m]), f_fl)
        ht = f_mag * fl.cp_offset_m
        ht_max = max(ht_max, ht)
        if ht > fl.max_hinge_torque_nm:
            sat = True

    bending_nm = float(np.linalg.norm(force_b[:2])) * abs(cp_z - ship_cg_z_m)
    return AeroResult(
        force_b=force_b, torque_b=torque_b, q_pa=q, mach=mach,
        alpha_rad=alpha, q_alpha_pa_rad=q * alpha, cp_z_m=cp_z,
        bending_moment_nm=bending_nm, hinge_torque_max_nm=ht_max, flap_saturated=sat,
    )


def compute_hot_stage_forces(
    t_since_ig_s: float,
    sep_gap_m: float,
    p_amb_pa: float,
    ship_gimbal_xy_rad: tuple[float, float] = (0.0, 0.0),
    booster_cg_z_m: float = 32.0,
    booster_dome_z_m: float = 69.0,
    cfg: VehicleV3ShipConfig = SHIP_V3,
    ramp_tau_s: float = 0.65,
) -> HotStageResult:
    """Physical hot-stage Ship ignition ramp + vented interstage impingement recoil on Booster."""
    t_ig = max(0.0, float(t_since_ig_s))
    gap = max(0.0, float(sep_gap_m))
    # First-order thrust ramp: 3 SL start first, 3 RVac stagger +0.4 s
    frac_sl = 1.0 - math.exp(-t_ig / ramp_tau_s)
    frac_rvac = 0.0 if t_ig < 0.40 else (1.0 - math.exp(-(t_ig - 0.40) / (ramp_tau_s * 1.15)))

    p_ratio = float(np.clip(p_amb_pa / 101_325.0, 0.0, 1.0))
    isp_sl = cfg.isp_sl_vac_s - (cfg.isp_sl_vac_s - cfg.isp_sl_sea_level_s) * p_ratio
    f_sl = cfg.n_sl_engines * cfg.thrust_sl_each_n * frac_sl * (1.0 + 0.06 * (1.0 - p_ratio))
    f_rvac = cfg.n_rvac_engines * cfg.thrust_rvac_each_n * frac_rvac
    f_ship_tot = f_sl + f_rvac

    mdot = f_sl / max(isp_sl * G0, 1.0) + f_rvac / max(cfg.isp_rvac_vac_s * G0, 1.0)

    gx, gy = float(ship_gimbal_xy_rad[0]), float(ship_gimbal_xy_rad[1])
    gx = float(np.clip(gx, -cfg.max_gimbal_rad, cfg.max_gimbal_rad))
    gy = float(np.clip(gy, -cfg.max_gimbal_rad, cfg.max_gimbal_rad))
    u_thr = np.array([math.sin(gy), -math.sin(gx), math.cos(gx) * math.cos(gy)], dtype=float)
    u_thr /= float(np.linalg.norm(u_thr))
    f_ship_b = f_ship_tot * u_thr

    # Exhaust-impingement recoil onto Booster's vented open hot-stage dome.
    # Open truss vents radially (~68% efficiency), remaining fraction pushes downward and decays with gap.
    impingement_coeff = 0.34 * math.exp(-gap / 9.5)
    f_imp_b = -impingement_coeff * np.array([0.4 * f_ship_b[0], 0.4 * f_ship_b[1], f_ship_b[2]])
    # Slight off-axis shear torque from plume asymmetry / gimbal against interstage truss
    r_dome = np.array([0.0, 0.0, booster_dome_z_m - booster_cg_z_m])
    tau_imp_b = np.cross(r_dome, np.array([f_imp_b[0], f_imp_b[1], 0.0]))
    vent_p_pa = p_amb_pa + float(abs(f_imp_b[2])) / max(cfg.ref_area_m2, 1.0)

    return HotStageResult(
        ship_thrust_n=f_ship_tot,
        ship_mdot_kg_s=mdot,
        ship_force_b=f_ship_b,
        booster_impingement_force_b=f_imp_b,
        booster_impingement_torque_b=tau_imp_b,
        interstage_vent_pressure_pa=vent_p_pa,
        sep_clearance_m=gap,
    )
