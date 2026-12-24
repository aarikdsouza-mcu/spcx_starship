"""6-DOF closed-loop Starship V3 Pad 2 Catch Simulator (LCVx + MPC)."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import numpy as np

from gnc.ship_catch_v3 import (
    G0,
    ISP_SL_S,
    R_HULL,
    X_CARRIAGE_EAST_W,
    Z_PIN_BOTTOM_B,
    Z_RAIL_TOP_W,
    Z_SHIP_CATCH_W,
    ShipCatchGuidance,
    ShipMassModel,
    bellyflop_frame_from_leeward,
    eval_tvc_wrench_body,
    isa_atm,
    q_mul,
    q_norm,
    q_to_R,
    R_to_q,
)
from physics.ship_v3_aero import FLAP_NAMES, ShipV3AeroModel


def run_sim(
    from_alt_m: float = 1600.0,
    header_t: float = 22.0,
    profile: str = "f16",
    engine_out: Optional[int] = None,
    tag: str = "f16_nom_321",
    out_dir: Path = Path("runs/ship_catch_v3"),
    write_csv: bool = True,
) -> dict:
    aero = ShipV3AeroModel("sim/models/ship_v3.xml")
    mass_model = ShipMassModel(aero, header_prop_kg=header_t * 1000.0)
    gnc = ShipCatchGuidance(aero, mass_model, profile=profile, engine_out_idx=engine_out)

    # Initial bellyflop state (matches prior suite runs: alt=1600m, tilt=86°)
    p_w = np.array([150.0, 22.0, Z_SHIP_CATCH_W + from_alt_m])
    v_w = np.array([-8.0, -1.5, -54.0])
    q_wb = R_to_q(bellyflop_frame_from_leeward(np.array([0.06976, 0.0, 0.99756])))
    w_b = np.zeros(3)
    mass_kg = aero.mass_kg + header_t * 1000.0

    dt = 0.008
    t = 0.0
    t_max = 85.0
    log_every = 6  # 0.048 s CSV cadence
    step_i = 0

    phase_times: dict[str, float] = {}
    rows = []
    solve_times_ms = []
    bf_tilt_min, bf_tilt_max = 180.0, 0.0
    min_carr_clr = float("inf")
    cmd = gnc.step(t, dt, p_w, v_w, q_wb, w_b, mass_kg)

    while t <= t_max:
        if step_i % 2 == 0:
            cmd = gnc.step(t, dt * 2.0, p_w, v_w, q_wb, w_b, mass_kg)
            if cmd.phase not in phase_times:
                phase_times[cmd.phase] = t
            if cmd.phase == "BELLYFLOP":
                bf_tilt_min = min(bf_tilt_min, cmd.tilt_deg)
                bf_tilt_max = max(bf_tilt_max, cmd.tilt_deg)
            if cmd.solve_ms > 0.0:
                solve_times_ms.append(cmd.solve_ms)

        R_wb = q_to_R(q_wb)
        pin_w = p_w + R_wb[:, 2] * Z_PIN_BOTTOM_B
        alt_above_rail = float(pin_w[2] - Z_RAIL_TOP_W)
        # Worst-case eastern carriage clearance across pin and aft skirt
        clr_pin = (float(pin_w[0]) - R_HULL) - X_CARRIAGE_EAST_W
        clr_aft = (float(p_w[0]) - R_HULL) - X_CARRIAGE_EAST_W
        carr_clr = min(clr_pin, clr_aft)
        min_carr_clr = min(min_carr_clr, carr_clr)

        if step_i % log_every == 0:
            fq = cmd.flap_q
            rows.append([
                round(t, 4),
                cmd.phase,
                cmd.n_eng,
                ",".join(str(e) for e in cmd.eng_active),
                round(float(p_w[0]), 4),
                round(float(p_w[1]), 4),
                round(float(p_w[2]), 4),
                round(float(pin_w[2]), 4),
                round(alt_above_rail, 4),
                round(float(v_w[0]), 4),
                round(float(v_w[1]), 4),
                round(float(v_w[2]), 4),
                round(float(q_wb[0]), 6),
                round(float(q_wb[1]), 6),
                round(float(q_wb[2]), 6),
                round(float(q_wb[3]), 6),
                round(float(w_b[0]), 5),
                round(float(w_b[1]), 5),
                round(float(w_b[2]), 5),
                round(cmd.tilt_deg, 2),
                round(cmd.thrust_n, 1),
                round(cmd.thrust_n / 1e3, 2),
                round((mass_kg - aero.mass_kg) / 1e3, 3),
                round(mass_kg - aero.mass_kg, 1),
                round(cmd.arm_open_deg, 2),
                round(cmd.arm_open_deg, 2),
                round(fq.get("flap_aft_left", 0.0), 5),
                round(fq.get("flap_aft_right", 0.0), 5),
                round(fq.get("flap_fwd_left", 0.0), 5),
                round(fq.get("flap_fwd_right", 0.0), 5),
                round(carr_clr, 3),
            ])

        if alt_above_rail <= 0.0 and cmd.phase not in ("BELLYFLOP", "FLIP"):
            break
        if float(p_w[2]) < 15.0:
            break

        # Forces & torques in body frame around live CoM
        m_tot, com_b, I_b = mass_model.state(mass_kg)
        rho, a_snd = isa_atm(alt_above_rail)
        v_rel_b = R_wb.T @ v_w
        ao = aero.compute_aero(v_rel_b, rho, a_snd, flap_q=cmd.flap_q, com_override=com_b)
        f_b = ao.force_b.copy()
        tau_b = ao.torque_b.copy()

        # Live TVC force & torque from ship_v3.xml engine sites
        if cmd.n_eng > 0 and cmd.thrust_n > 0.0 and mass_kg > aero.mass_kg:
            T_eng = cmd.thrust_n / cmd.n_eng
            f_tvc, tau_tvc = eval_tvc_wrench_body(aero, cmd.eng_active, cmd.tvc_gimbal, T_eng, com_b)
            f_b += f_tvc
            tau_b += tau_tvc
            mdot_eng = cmd.thrust_n / (ISP_SL_S * G0)
        else:
            mdot_eng = 0.0

        # 20-nozzle leeward RCS reaction force & torque
        if np.any(cmd.rcs_cmd > 0.0) and mass_kg > aero.mass_kg:
            u_rcs = cmd.rcs_cmd
            f_rcs = gnc.rcs_Bf @ u_rcs
            Bt_live = gnc.rcs_Bt_dry + np.cross((mass_model.com_dry - com_b)[:, None], gnc.rcs_Bf, axis=0)
            tau_rcs = Bt_live @ u_rcs
            f_b += f_rcs
            tau_b += tau_rcs
            mdot_rcs = float(np.sum(u_rcs)) / (320.0 * G0)
        else:
            mdot_rcs = 0.0

        # Semi-implicit symplectic integration
        a_w = (R_wb @ f_b) / m_tot + np.array([0.0, 0.0, -G0])
        v_w = v_w + a_w * dt
        p_w = p_w + v_w * dt

        w_dot = np.linalg.solve(I_b, tau_b - np.cross(w_b, I_b @ w_b))
        w_b = w_b + w_dot * dt
        q_dot = 0.5 * q_mul(q_wb, np.array([0.0, w_b[0], w_b[1], w_b[2]]))
        q_wb = q_norm(q_wb + q_dot * dt)

        mass_kg = max(aero.mass_kg, mass_kg - (mdot_eng + mdot_rcs) * dt)
        t += dt
        step_i += 1

    R_end = q_to_R(q_wb)
    pin_end = p_w + R_end[:, 2] * Z_PIN_BOTTOM_B
    pin_err_xy = float(np.linalg.norm(pin_end[:2]))
    vxy_end = float(np.linalg.norm(v_w[:2]))
    vz_end = float(v_w[2])
    tilt_end = cmd.tilt_deg
    prop_used_t = (aero.mass_kg + header_t * 1000.0 - mass_kg) / 1e3
    prop_rem_t = (mass_kg - aero.mass_kg) / 1e3
    avg_ms = float(np.mean(solve_times_ms)) if solve_times_ms else 0.0
    stages_ok = ("BURN_1" in phase_times) and (engine_out is not None or ("BURN_3" in phase_times and "BURN_2" in phase_times))
    bf_ok = (bf_tilt_min >= 65.0) and (bf_tilt_max <= 118.0)

    pass_ok = (
        pin_err_xy <= 1.50
        and abs(vz_end) <= 2.20
        and vxy_end <= 1.00
        and tilt_end <= 5.0
        and min_carr_clr > 0.50
        and bf_ok
        and prop_rem_t >= 0.0
        and gnc.fallbacks == 0
        and stages_ok
    )

    print("=" * 78)
    print(f"[{tag}] {'PASS' if pass_ok else 'FAIL'} | profile={profile} | engine_out={engine_out} | header={header_t:.1f} t")
    print(f"  Phase timestamps : { {k: round(v, 2) for k, v in phase_times.items()} }")
    print(f"  Final pin (x,y,z): ({pin_end[0]:+.2f}, {pin_end[1]:+.2f}, {pin_end[2]:.2f}) m | xy_err={pin_err_xy:.2f} m")
    print(f"  Final vel (xy,z) : vxy={vxy_end:.2f} m/s | vz={vz_end:.2f} m/s | tilt={tilt_end:.2f} deg")
    print(f"  Bellyflop tilt   : [{bf_tilt_min:.1f}, {bf_tilt_max:.1f}] deg (ok={bf_ok})")
    print(f"  Min carriage clr : {min_carr_clr:+.2f} m | prop_used={prop_used_t:.2f} t | prop_rem={prop_rem_t:.2f} t")
    print(f"  LCVx solve avg   : {avg_ms:.1f} ms ({len(solve_times_ms)} replans) | fallbacks={gnc.fallbacks}")

    if write_csv:
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / f"{tag}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp)
            w.writerow([
                "t_s", "phase", "n_eng", "eng_active",
                "x_m", "y_m", "z_m", "pin_z_m", "alt_above_rail_m",
                "vx", "vy", "vz",
                "qw", "qx", "qy", "qz",
                "wx", "wy", "wz",
                "tilt_deg", "thrust_n", "thrust_kn", "prop_rem_t", "prop_kg",
                "arm_open_deg", "arm_deg",
                "flap_aft_left", "flap_aft_right", "flap_fwd_left", "flap_fwd_right",
                "carriage_clr_m",
            ])
            w.writerows(rows)
        print(f"  [CSV] {csv_path} ({len(rows)} rows)")

    return {
        "tag": tag,
        "pass": pass_ok,
        "pin_err_xy": pin_err_xy,
        "vz_end": vz_end,
        "vxy_end": vxy_end,
        "tilt_end": tilt_end,
        "min_carr_clr": min_carr_clr,
        "prop_used_t": prop_used_t,
        "fallbacks": gnc.fallbacks,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Starship V3 6-DOF LCVx + MPC Catch Simulator")
    ap.add_argument("--suite", action="store_true", help="Run f16_nom_321 and f16_eo_21")
    ap.add_argument("--from-alt", type=float, default=1600.0)
    ap.add_argument("--header-t", type=float, default=22.0)
    ap.add_argument("--profile", choices=("f16", "f15"), default="f16")
    ap.add_argument("--engine-out", type=int, default=None)
    ap.add_argument("--no-csv", action="store_true")
    args = ap.parse_args()

    if args.suite:
        run_sim(args.from_alt, args.header_t, "f16", None, "f16_nom_321", write_csv=not args.no_csv)
        run_sim(args.from_alt, args.header_t, "f16", 2,    "f16_eo_21",   write_csv=not args.no_csv)
    else:
        tag = f"{args.profile}_{'eo' + str(args.engine_out) if args.engine_out is not None else 'nom'}"
        run_sim(args.from_alt, args.header_t, args.profile, args.engine_out, tag, write_csv=not args.no_csv)


if __name__ == "__main__":
    main()
