"""Standalone 500 Hz Ship V3 catch runner using the ported ship_gnc.py architecture.

Outputs viewer-ready CSVs (with z_m, qw..qz, flap_*, arm_deg, prop_rem_t) to
runs/ship_catch_gnc_v3/ without modifying existing gnc/ship_catch_v3.py files.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time

import numpy as np

from gnc.ship_gnc_v3 import (
    CARRIAGE_EAST_X,
    CATCH_YAW_RAD,
    DT_SIM,
    G0,
    OUTER_SUBSTEPS,
    PIN_BOTTOM_LOCAL_Z,
    RAIL_Z_TOP_W,
    R_HULL,
    SL_THROAT_Z_B,
    Z_SHIP_CATCH_W,
    Raptor3ClusterModel,
    ShadowESEKF,
    ShipV3GNCExecutive,
    ShipV3Plant,
    SimulatedSensorSuite,
    belly_vec_to_quat,
    isa_1976,
    quat_mul,
    quat_norm,
    quat_to_rotmat,
    rotvec_to_quat,
)

OUT_DIR = Path("runs/ship_catch_gnc_v3")


def run_case(
    from_alt_m: float = 1600.0,
    header_t: float = 22.0,
    engine_out: int | None = None,
    cd_scale: float = 1.0,
    wind: tuple[float, float] = (0.0, 0.0),
    truth_nav: bool = False,
    seed: int = 0,
    max_time_s: float = 60.0,
    tag: str = "f16_nom_321",
) -> dict:
    plant = ShipV3Plant("sim/models/ship_v3.xml", cd_scale=cd_scale)
    engine = Raptor3ClusterModel(m_prop_init=header_t * 1000.0, dt=DT_SIM, engine_out_idx=engine_out)
    gnc = ShipV3GNCExecutive(plant, engine_out_idx=engine_out, keyhole_xy=(35.0, 0.0))
    rng = np.random.default_rng(seed)
    sensors = SimulatedSensorSuite(rng, dt=DT_SIM, gps_delay_s=0.040)
    ekf = ShadowESEKF()

    # Initial bellyflop state matching f16_nom_321 start envelope
    r_w = np.array([150.0, 22.0, Z_SHIP_CATCH_W + from_alt_m], dtype=float)
    v_w = np.array([-8.0, -1.5, -54.0], dtype=float)
    q_wb = belly_vec_to_quat(np.array([0.0, 0.0, 1.0]), CATCH_YAW_RAD)
    w_b = np.zeros(3, dtype=float)
    wind_w = np.array([wind[0], wind[1], 0.0], dtype=float)

    sensors.push_truth(r_w, v_w, quat_to_rotmat(q_wb))
    ekf.reset(r_w, v_w, q_wb)

    rows: list[list] = []
    peak_g = 0.0
    min_clr = float("inf")
    bf_tilt_min, bf_tilt_max = 180.0, 0.0
    spec_force_b = np.array([0.0, 0.0, G0], dtype=float)
    t_wall0 = time.perf_counter()

    n_steps = int(max_time_s / DT_SIM)
    for step in range(n_steps):
        t = step * DT_SIM
        R_true = quat_to_rotmat(q_wb)
        pin_true = r_w + R_true[:, 2] * PIN_BOTTOM_LOCAL_Z
        rho, p_amb, a_snd = isa_1976(float(r_w[2]))
        mass_kg, com_b, I_b = plant.mass_state(engine.m_prop)

        # Sensor updates + ES-EKF propagate
        sensors.push_truth(r_w, v_w, R_true)
        gyro_m, acc_m = sensors.read_imu(spec_force_b, w_b)
        ekf.predict(gyro_m, acc_m, DT_SIM)

        if step % OUTER_SUBSTEPS == 0:
            yaw_true = math.atan2(float(R_true[1, 1]), float(R_true[0, 1]))
            p_g, v_g, yaw_g, dly = sensors.read_rtk_gps(r_w, v_w, yaw_true)
            ekf.update_gps_and_heading(p_g, v_g, yaw_g, dly)
            ekf.update_radar(*sensors.read_radar_altimeter(float(r_w[2]), float(v_w[2])))

            pos_nav = r_w if truth_nav else ekf.p
            vel_nav = v_w if truth_nav else ekf.v
            q_nav = q_wb if truth_nav else ekf.q
            w_nav = w_b if truth_nav else (gyro_m - ekf.bg)
            gnc.step_outer(t, pos_nav, vel_nav, q_nav, w_nav, mass_kg, com_b, I_b, rho, a_snd, wind_w, engine)

        pos_nav = r_w if truth_nav else ekf.p
        q_nav = q_wb if truth_nav else ekf.q
        w_nav = w_b if truth_nav else (gyro_m - ekf.bg)
        pin_nav = pos_nav + quat_to_rotmat(q_nav)[:, 2] * PIN_BOTTOM_LOCAL_Z

        cmd = gnc.step_inner(t, q_nav, w_nav, pin_nav, com_b, I_b, engine.thrust_actual, engine.n_eng_active, DT_SIM)

        # Propulsion + TVC thrust vector (including tail-wag-dog side force)
        thrust_n = engine.step(cmd.thrust_cmd_n, cmd.n_eng, p_amb)
        L_tvc = max(1.0, float(com_b[2]) - SL_THROAT_Z_B)
        if thrust_n > 1.0:
            f_tx = -float(cmd.tau_tvc_b[1]) / L_tvc
            f_ty = float(cmd.tau_tvc_b[0]) / L_tvc
            f_xy_m = math.hypot(f_tx, f_ty)
            f_xy_cap = thrust_n * math.sin(math.radians(15.0))
            if f_xy_m > f_xy_cap and f_xy_m > 1e-6:
                sc = f_xy_cap / f_xy_m
                f_tx *= sc
                f_ty *= sc
            f_tz = math.sqrt(max(0.0, thrust_n * thrust_n - f_tx * f_tx - f_ty * f_ty))
            f_tvc_b = np.array([f_tx, f_ty, f_tz], dtype=float)
            tau_tvc_b = np.array([L_tvc * f_ty, -L_tvc * f_tx, float(cmd.tau_tvc_b[2])], dtype=float)
        else:
            f_tvc_b = np.zeros(3, dtype=float)
            tau_tvc_b = np.zeros(3, dtype=float)

        # Aerodynamics + 20-nozzle leeward RCS (zeroed strictly on CAUGHT)
        v_rel_b = R_true.T @ (v_w - wind_w)
        f_aero_b, tau_aero_b, _ = plant.compute_aero(v_rel_b, w_b, rho, a_snd, cmd.flap_cmd, com_b)
        f_rcs_b, tau_rcs_b, _ = gnc.rcs.allocate(gnc.phase, cmd.tau_rcs_b, com_b)

        f_non_grav_b = f_tvc_b + f_aero_b + f_rcs_b
        spec_force_b = f_non_grav_b / mass_kg
        tau_tot_b = tau_tvc_b + tau_aero_b + tau_rcs_b
        peak_g = max(peak_g, float(np.linalg.norm(spec_force_b)) / G0)

        # Carriage east-face clearance checking BOTH aft skirt & catch pin
        x_west = min(float(r_w[0]), float(pin_true[0])) - R_HULL
        min_clr = min(min_clr, x_west - CARRIAGE_EAST_X)
        if gnc.phase == "BELLYFLOP":
            bf_tilt_min = min(bf_tilt_min, cmd.tilt_deg)
            bf_tilt_max = max(bf_tilt_max, cmd.tilt_deg)

        # Log every 25 steps (20 Hz -> compact viewer-ready CSV)
        if step % OUTER_SUBSTEPS == 0:
            fq = cmd.flap_cmd
            rows.append([
                round(t, 3), cmd.phase, engine.n_eng_active,
                round(float(r_w[0]), 3), round(float(r_w[1]), 3),
                round(float(r_w[2]) - Z_SHIP_CATCH_W, 3), round(float(r_w[2]), 3),
                round(float(v_w[0]), 3), round(float(v_w[1]), 3), round(float(v_w[2]), 3),
                round(float(q_wb[0]), 6), round(float(q_wb[1]), 6),
                round(float(q_wb[2]), 6), round(float(q_wb[3]), 6),
                round(cmd.tilt_deg, 2), round(thrust_n / 1e3, 1),
                round(engine.m_prop / 1e3, 3), round(cmd.arm_open_deg, 2),
                round(fq["flap_aft_left"], 4), round(fq["flap_aft_right"], 4),
                round(fq["flap_fwd_left"], 4), round(fq["flap_fwd_right"], 4),
            ])

        # Stop right as catch pins reach rail top (post-FLIP)
        if gnc.phase != "BELLYFLOP" and float(pin_true[2]) <= RAIL_Z_TOP_W:
            gnc._enter("CAUGHT", t)
            cmd.phase = "CAUGHT"
            # Verify final zero-RCS sample
            fq = cmd.flap_cmd
            rows.append([
                round(t, 3), "CAUGHT", 0,
                round(float(r_w[0]), 3), round(float(r_w[1]), 3),
                round(float(r_w[2]) - Z_SHIP_CATCH_W, 3), round(float(r_w[2]), 3),
                round(float(v_w[0]), 3), round(float(v_w[1]), 3), round(float(v_w[2]), 3),
                round(float(q_wb[0]), 6), round(float(q_wb[1]), 6),
                round(float(q_wb[2]), 6), round(float(q_wb[3]), 6),
                round(cmd.tilt_deg, 2), 0.0,
                round(engine.m_prop / 1e3, 3), 0.0,
                round(fq["flap_aft_left"], 4), round(fq["flap_aft_right"], 4),
                round(fq["flap_fwd_left"], 4), round(fq["flap_fwd_right"], 4),
            ])
            break

        # 6-DOF rigid-body integration
        a_w = R_true @ spec_force_b + np.array([0.0, 0.0, -G0], dtype=float)
        v_w = v_w + a_w * DT_SIM
        r_w = r_w + v_w * DT_SIM
        w_dot = np.linalg.solve(I_b, tau_tot_b - np.cross(w_b, I_b @ w_b))
        w_b = w_b + w_dot * DT_SIM
        q_wb = quat_norm(quat_mul(q_wb, rotvec_to_quat(w_b * DT_SIM)))

    wall_s = time.perf_counter() - t_wall0
    R_end = quat_to_rotmat(q_wb)
    pin_end = r_w + R_end[:, 2] * PIN_BOTTOM_LOCAL_Z
    tilt_end = math.degrees(math.acos(float(np.clip(R_end[2, 2], -1.0, 1.0))))
    vxy_end = float(np.linalg.norm(v_w[:2]))
    prop_used_t = header_t - engine.m_prop / 1000.0
    t_flip = gnc.phase_times.get("FLIP", 0.0)
    burn_s = t - t_flip if t_flip > 0.0 else 0.0
    pass_ok = (
        abs(float(pin_end[0])) <= 1.50
        and abs(float(pin_end[1])) <= 0.65
        and min_clr >= 1.50
        and abs(float(v_w[2])) <= 2.5
        and vxy_end <= 1.0
        and tilt_end <= 4.0
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / f"{tag}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow([
            "t_s", "phase", "n_eng", "x_m", "y_m", "alt_above_rail_m", "z_m",
            "vx", "vy", "vz", "qw", "qx", "qy", "qz", "tilt_deg", "thrust_kn",
            "prop_rem_t", "arm_deg",
            "flap_aft_left", "flap_aft_right", "flap_fwd_left", "flap_fwd_right",
        ])
        w.writerows(rows)

    print("=" * 76)
    print(f"[{tag}] {'PASS' if pass_ok else 'FAIL'} | nav={'TRUTH' if truth_nav else 'ES-EKF'} | engine_out={engine_out} | header={header_t:.1f} t | wall={wall_s:.2f}s")
    print(f"  Phase timestamps: { {k: round(v, 2) for k, v in gnc.phase_times.items()} }")
    print(f"  Bellyflop tilt  : [{bf_tilt_min:.1f}°, {bf_tilt_max:.1f}°]")
    print(f"  Pin err @ rail  : x={pin_end[0]:+.2f} m, y={pin_end[1]:+.2f} m (z={pin_end[2]:.2f} m) | min carriage clr={min_clr:+.2f} m")
    print(f"  Touchdown       : vz={v_w[2]:+.2f} m/s | |vxy|={vxy_end:.2f} m/s | tilt={tilt_end:.2f}°")
    print(f"  Burn / Prop     : burn={burn_s:.2f} s | used={prop_used_t:.2f} t (rem={engine.m_prop/1e3:.2f} t) | peak_g={peak_g:.2f}")
    print(f"  [CSV] {csv_path} ({len(rows)} rows)")
    return {"pass": pass_ok, "csv": str(csv_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", action="store_true")
    ap.add_argument("--from-alt", type=float, default=1600.0)
    ap.add_argument("--header-t", type=float, default=22.0)
    ap.add_argument("--cd-scale", type=float, default=1.0)
    ap.add_argument("--wind", nargs=2, type=float, default=[0.0, 0.0], metavar=("WX", "WY"))
    ap.add_argument("--engine-out", type=int, default=None)
    ap.add_argument("--truth", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.suite:
        run_case(args.from_alt, args.header_t, None, args.cd_scale, tuple(args.wind), args.truth, args.seed, tag="f16_nom_321")
        run_case(args.from_alt, args.header_t, 2, args.cd_scale, tuple(args.wind), args.truth, args.seed, tag="f16_eo_21")
    else:
        tag = f"f16_{'eo' + str(args.engine_out) if args.engine_out is not None else 'nom'}"
        run_case(args.from_alt, args.header_t, args.engine_out, args.cd_scale, tuple(args.wind), args.truth, args.seed, tag=tag)


if __name__ == "__main__":
    main()
