r"""Integrated V3 stack harness: Composite Ship+Booster + SP-106 Slosh + Commit Matrix + 64-bit Orbit.

Run standalone:
    C:\Users\HP\GNC-Main\.venv\Scripts\python.exe -m sim.integrated_v3 --headless
"""
from __future__ import annotations

import argparse
import math
import numpy as np

from configs.vehicle_v3_ship import FLIGHT_16_SHIP_REF, SHIP_V3
from gnc.commit_matrix import (
    Action,
    CommitMatrix,
    compute_catch_prop_margin_kg,
    reallocate_booster_engines,
)
from physics.composite_stack import (
    compute_booster_props,
    compute_composite_state,
    compute_hot_stage_forces,
    compute_ship_aero,
    compute_ship_props,
    compute_stacked_aero,
    isa_simple,
)
from physics.orbital_propagator import OrbitalPropagator64
from physics.slosh_sp106 import VehicleSloshSystem, make_v3_tank_specs

G0 = 9.80665


def _load_booster_defaults() -> tuple[float, float, float, float]:
    """Auto-discover V3 booster constants from configs.vehicle_v3_booster if available."""
    try:
        from configs import vehicle_v3_booster as vb  # type: ignore
        v = getattr(vb, "VEHICLE", vb)
        dry = float(getattr(v, "dry_mass_kg", getattr(v, "m_dry_kg", 250_000.0)))
        prop = float(getattr(v, "prop_mass_kg", getattr(v, "prop_cap_kg", 3_650_000.0)))
        height = float(getattr(v, "height_m", 72.3))
        diam = float(getattr(v, "diameter_m", 9.0))
        return dry, prop, height, diam
    except Exception:
        return 250_000.0, 3_650_000.0, 72.3, 9.0


def apply_wrenches_to_mujoco(
    data,
    body_id: int,
    R_body_to_world: np.ndarray,
    force_b: np.ndarray,
    torque_b: np.ndarray,
) -> None:
    """Add combined aero + slosh + impingement body wrench into MuJoCo data.xfrc_applied."""
    if body_id < 0:
        return
    data.xfrc_applied[body_id, :3] += R_body_to_world @ np.asarray(force_b, dtype=float)
    data.xfrc_applied[body_id, 3:] += R_body_to_world @ np.asarray(torque_b, dtype=float)


def run_demo(headless: bool = True, inject_eng_out: bool = True) -> dict:
    b_dry, b_prop_cap, b_h, b_diam = _load_booster_defaults()
    b_lox = b_prop_cap * (3.6 / 4.6)
    b_ch4 = b_prop_cap - b_lox
    s_lox = SHIP_V3.prop_main_cap_kg * (SHIP_V3.of_ratio / (1.0 + SHIP_V3.of_ratio))
    s_ch4 = SHIP_V3.prop_main_cap_kg - s_lox

    slosh = VehicleSloshSystem(make_v3_tank_specs(
        booster_prop_cap_kg=b_prop_cap,
        booster_radius_m=0.5 * b_diam,
        ship_prop_main_kg=SHIP_V3.prop_main_cap_kg,
        ship_radius_m=SHIP_V3.radius_m,
        include_headers=True,
        has_baffles=True,
    ))
    cm = CommitMatrix()
    orb = OrbitalPropagator64(
        pad_lat_deg=FLIGHT_16_SHIP_REF["pad_lat_deg"],
        pad_lon_deg=FLIGHT_16_SHIP_REF["pad_lon_deg"],
    )

    # 13 inner TVC engines ring layout for dynamic 13->12->5->2 allocation test
    angles_10 = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False)
    angles_3 = np.linspace(0.0, 2.0 * math.pi, 3, endpoint=False)
    eng_xy = np.vstack([
        np.column_stack((0.95 * np.cos(angles_3), 0.95 * np.sin(angles_3))),
        np.column_stack((2.30 * np.cos(angles_10), 2.30 * np.sin(angles_10))),
    ])
    active_13 = np.ones(13, dtype=bool)

    dt = 0.002
    print(
        f"[Integrated V3] Booster dry={b_dry*1e-3:.0f}t prop={b_prop_cap*1e-3:.0f}t h={b_h:.1f}m | "
        f"Ship dry(est)={SHIP_V3.dry_mass_kg*1e-3:.0f}t prop={SHIP_V3.prop_total_cap_kg*1e-3:.0f}t | "
        f"Gross={(b_dry + b_prop_cap + SHIP_V3.gross_mass_kg)*1e-3:.0f}t"
    )

    # --- Phase 1: PRELAUNCH scorecard ---
    cm.evaluate(0.0, dt, "PRELAUNCH", {
        "leak_ok": 1.0, "fill_frac": 1.0, "ullage_err_bar": 0.05, "chill_dt_k": 3.0,
        "deluge_bar": 5.2, "wind_shear_m_s_km": 11.0, "fts_armed": 1.0, "fd_go_launch": 1.0,
    }, print_events=True)

    # --- Phase 2: Stacked Max-Q check with live slosh + aero + composite CoM ---
    rho, p_amb, a_snd = isa_simple(13_500.0)
    b_props = compute_booster_props(b_dry, 0.52 * b_lox, 0.52 * b_ch4, b_h, 0.5 * b_diam)
    s_props = compute_ship_props(SHIP_V3, s_lox, s_ch4, SHIP_V3.prop_header_lox_kg, SHIP_V3.prop_header_ch4_kg)
    comp = compute_composite_state(b_props, s_props, attached=True, mach=1.18, booster_height_m=b_h)
    aero = compute_stacked_aero(np.array([14.0, 2.0, 1.18 * a_snd]), rho, a_snd, comp, booster_height_m=b_h)
    f_sl, tau_sl, _, bub_ev, _ = slosh.step_all(
        dt=dt, t_s=58.0,
        tank_masses_kg={
            "booster_lox": 0.52 * b_lox, "booster_ch4": 0.52 * b_ch4,
            "ship_lox": s_lox, "ship_ch4": s_ch4,
            "ship_hdr_lox": SHIP_V3.prop_header_lox_kg, "ship_hdr_ch4": SHIP_V3.prop_header_ch4_kg,
        },
        a_sensed_b=np.array([0.6, 0.1, 1.9 * G0]),
        omega_b=np.array([0.0, 0.02, 0.0]),
        alpha_b=np.zeros(3),
        ref_cg_z_m=comp.com_z_m,
        z_offsets_m={"ship_lox": b_h, "ship_ch4": b_h, "ship_hdr_lox": b_h, "ship_hdr_ch4": b_h},
    )
    print(
        f"[Max-Q Stack] m={comp.total_mass_kg*1e-3:.0f}t | CoM={comp.com_z_m:.1f}m | "
        f"Cp={comp.cp_z_m:.1f}m | Margin={comp.static_margin_m:+.1f}m | "
        f"q={aero.q_pa*1e-3:.1f}kPa | q*alpha={aero.q_alpha_pa_rad:.0f} Pa*rad | "
        f"M_bend={aero.bending_moment_nm*1e-6:.1f} MN*m | |F_slosh|={np.linalg.norm(f_sl):.0f}N"
    )
    cm.evaluate(58.0, dt, "ASCENT", {
        "liftoff_twr": 1.48, "chamber_press_frac": 0.99, "tvc_asym_frac": 0.12,
        "q_alpha_pa_rad": aero.q_alpha_pa_rad, "rtls_prop_margin_kg": 42_000.0,
        "g_load": 2234.0,  # Simulated spawn spike — MUST be muted by blank_s=0.25s!
    }, print_events=True)

    # --- Phase 3: Physical Hot-Stage Separation ---
    hs = compute_hot_stage_forces(t_since_ig_s=1.2, sep_gap_m=0.8, p_amb_pa=180.0, booster_cg_z_m=32.0)
    print(
        f"[Hot-Stage] Ship F={hs.ship_thrust_n*1e-6:.2f} MN (mdot={hs.ship_mdot_kg_s:.0f} kg/s) | "
        f"Booster dome recoil={hs.booster_impingement_force_b[2]*1e-6:.2f} MN | "
        f"Vent P={hs.interstage_vent_pressure_pa*1e-3:.1f} kPa"
    )

    # --- Phase 4: Boostback engine-out reallocation (mirrors B23 13->12 lit!) ---
    if inject_eng_out:
        active_13, ok_realloc, msg = reallocate_booster_engines(
            active_13, eng_xy, thrust_each_n=2_452_000.0,
            max_tvc_torque_nm=6.5e6, min_required=5, failed_idx=7,
        )
        print(f"[Engine-Out] {msg} | active={int(np.sum(active_13))}/13 | ok={ok_realloc}")
    cm.evaluate(180.0, dt, "BOOSTBACK", {
        "lit_engine_margin": float(np.sum(active_13) - 11),
        "return_dv_margin_m_s": 140.0, "ip_offshore_clear_m": 600.0,
        "a_axial_m_s2": 8.5, "slosh_wave_deg": slosh.max_wave_angle_deg("booster"),
        "g_load": 1.6,
    }, print_events=True)

    # --- Phase 5: Catch Commit using live isp_active ---
    prop_margin = compute_catch_prop_margin_kg(
        prop_rem_kg=18_500.0, mass_now_kg=268_500.0,
        v_down_m_s=18.0, z_rem_m=150.0, isp_active_s=327.0,
    )
    catch_rep = cm.evaluate(390.0, dt, "LANDING_BURN", {
        "arm_track_err_rad": 0.03, "carriage_ok": 1.0, "hydraulic_bar": 210.0,
        "pad_cleared": 1.0, "nav_pos_std_m": 0.04, "ekf_nis": 2.4, "radar_lock": 1.0,
        "catch_prop_margin_kg": prop_margin, "header_press_bar": 4.2,
        "slosh_wave_deg": slosh.max_wave_angle_deg("booster"),
        "hinge_torque_frac": 0.42, "actuator_sat_frac": 0.55,
        "fd_go_catch": 1.0, "a_axial_m_s2": 14.0, "g_load": 2.1,
    }, print_events=True)

    # --- Phase 6: 64-bit Orbital Hand-off (>100 km) & payload deploy ---
    orb_st = orb.handoff_from_enu(
        t_s=140.0,
        pos_enu_m=np.array([45_000.0, 12_000.0, 105_000.0]),
        vel_enu_m_s=np.array([7_460.0, 0.0, 0.0]),
        mass_kg=s_props.mass_kg - 1_450_000.0,
        prop_kg=115_000.0,
    )
    for _ in range(180):
        orb_st = orb.step(orb_st, dt=5.0)
    orb_st = orb.deploy_payload(orb_st, SHIP_V3.payload_mass_kg)
    elems = orb_st.orbital_elements_summary()
    print(
        f"[Orbit 64-bit] T+{orb_st.t_s:.0f}s | alt={elems['alt_km']:.1f} km | "
        f"perigee={elems['perigee_km']:.1f} km | apogee={elems['apogee_km']:.1f} km | "
        f"inc={elems['inc_deg']:.1f} deg | payload_deployed={orb_st.payload_deployed}"
    )

    # --- Phase 7: Ship belly-flop aero check + Return Gates ---
    s_rho, _, s_a = isa_simple(45_000.0)
    s_aero = compute_ship_aero(np.array([-2_400.0, 15.0, 450.0]), s_rho, s_a, ship_cg_z_m=22.0)
    print(f"[Ship Entry Aero] M={s_aero.mach:.1f} | q={s_aero.q_pa*1e-3:.2f} kPa | max_flap_T={s_aero.hinge_torque_max_nm*1e-6:.2f} MN*m | sat={s_aero.flap_saturated}")
    cm.evaluate(81_000.0, dt, "ORBIT", {
        "tps_ok": 1.0, "rcs_prop_frac": 0.62, "deorbit_dv_margin_m_s": 85.0,
        "corridor_early_hi_km": 900.0, "corridor_mid_chile_km": 1_100.0, "corridor_final_hi_km": 420.0,
    }, print_events=True)

    return {
        "catch_go": catch_rep.all_go,
        "catch_prop_margin_kg": prop_margin,
        "bubbles": len(bub_ev),
        "orbit": elems,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--no-eng-out", action="store_true")
    args = ap.parse_args()
    out = run_demo(headless=args.headless, inject_eng_out=not args.no_eng_out)
    print(f"[DONE] catch_go={out['catch_go']} | margin={out['catch_prop_margin_kg']:.0f} kg | bubbles={out['bubbles']}")


if __name__ == "__main__":
    main()
