"""Standalone closed-loop 6-DOF Starship V3 Pad 2 catch simulator."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import numpy as np

from physics.ship_v3_aero import ShipV3AeroModel
from gnc.ship_catch_v3 import (
    ShipMassModel,
    ShipCatchGuidance,
    G0,
    ISP_SL_S,
    Z_PIN_BOTTOM_B,
    Z_RAIL_TOP_W,
    Z_SHIP_CATCH_W,
    X_CARRIAGE_EAST_W,
    isa_1976,
    q_mul,
    q_norm,
    q_to_R,
    q_from_axis_angle,
)

OUT_DIR = Path("runs/ship_catch_v3")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_sim(
    from_alt_m: float = 1600.0,
    header_t: float = 22.0,
    profile: str = "f16",
    engine_out: int | None = None,
    dt: float = 0.004,
    guidance_dt: float = 0.02,
    tag: str = "nominal",
    write_artifacts: bool = True,
) -> dict[str, float | str]:
    aero = ShipV3AeroModel("sim/models/ship_v3.xml")
    mass_model = ShipMassModel(aero, header_prop_kg=header_t * 1000.0)
    gnc = ShipCatchGuidance(aero, mass_model, profile=profile, engine_out_idx=engine_out)

    r_ship = np.array([150.0, 22.0, Z_SHIP_CATCH_W + from_alt_m])
    v_w = np.array([-8.0, -1.5, -54.0])
    q_wb = q_from_axis_angle(np.array([0.0, 1.0, 0.0]), math.radians(-86.0))
    w_b = np.zeros(3)
    mass_kg = aero.mass_kg + header_t * 1000.0

    cmd = gnc.step(0.0, r_ship, v_w, q_wb, w_b, mass_kg, dt_ctrl=guidance_dt)
    t = 0.0
    step_idx = 0
    g_steps = max(1, int(round(guidance_dt / dt)))

    peak_g = 0.0
    max_solve_ms = 0.0
    solve_samples: list[float] = []
    phase_times: dict[str, float] = {cmd.phase: 0.0}
    last_phase = cmd.phase
    min_tower_clr = 1e9
    bf_tilt_min, bf_tilt_max = 999.0, 0.0
    rows: list[list[float | str]] = []

    while t < 90.0:
        if step_idx % g_steps == 0:
            cmd = gnc.step(t, r_ship, v_w, q_wb, w_b, mass_kg, dt_ctrl=guidance_dt)
            if cmd.phase == "BELLYFLOP":
                bf_tilt_min = min(bf_tilt_min, cmd.tilt_deg)
                bf_tilt_max = max(bf_tilt_max, cmd.tilt_deg)
            if cmd.solve_ms > 0.0:
                solve_samples.append(cmd.solve_ms)
                max_solve_ms = max(max_solve_ms, cmd.solve_ms)
            if cmd.phase != last_phase:
                phase_times.setdefault(cmd.phase, t)
                last_phase = cmd.phase

        m, com_b, I_b = mass_model.state(mass_kg)
        R_wb = q_to_R(q_wb)
        r_com = r_ship + R_wb @ com_b
        rho, a_snd = isa_1976(float(r_ship[2]))

        ao = aero.compute_aero(R_wb.T @ v_w, rho, a_snd, flap_q=cmd.flap_q, com_override=com_b)
        f_thrust_b = np.array([0.0, 0.0, cmd.thrust_n])
        f_rcs_b = gnc.rcs_Bf @ cmd.rcs_u if cmd.rcs_u.size else np.zeros(3)

        f_w = R_wb @ (ao.force_b + f_thrust_b + f_rcs_b)
        a_w = f_w / m + np.array([0.0, 0.0, -G0])
        peak_g = max(peak_g, float(np.linalg.norm(R_wb @ (ao.force_b + f_thrust_b) / m)) / G0)

        tau_b = ao.torque_b + cmd.tau_tvc_b + cmd.tau_rcs_b
        w_dot = np.linalg.solve(I_b, tau_b - np.cross(w_b, I_b @ w_b))

        v_w = v_w + a_w * dt
        r_com = r_com + v_w * dt
        w_b = w_b + w_dot * dt
        q_wb = q_norm(q_mul(q_wb, q_from_axis_angle(w_b, float(np.linalg.norm(w_b)) * dt)))
        R_wb = q_to_R(q_wb)
        r_ship = r_com - R_wb @ com_b

        if cmd.thrust_n > 0.0:
            mass_kg = max(aero.mass_kg, mass_kg - (cmd.thrust_n / (ISP_SL_S * G0)) * dt)

        if r_ship[2] < 148.0:
            hull_west_x = float(r_ship[0]) - 4.5
            min_tower_clr = min(min_tower_clr, hull_west_x - X_CARRIAGE_EAST_W)

        pin_l = r_ship + R_wb @ np.array([0.0, 5.0, Z_PIN_BOTTOM_B])
        pin_r = r_ship + R_wb @ np.array([0.0, -5.0, Z_PIN_BOTTOM_B])
        pin_z = 0.5 * float(pin_l[2] + pin_r[2])

        if step_idx % max(1, int(round(0.05 / dt))) == 0:
            rows.append([
                round(t, 3), cmd.phase, len(cmd.active_engines),
                round(float(r_ship[0]), 3), round(float(r_ship[1]), 3), round(float(r_ship[2] - Z_SHIP_CATCH_W), 3),
                round(float(v_w[0]), 3), round(float(v_w[1]), 3), round(float(v_w[2]), 3),
                round(cmd.tilt_deg, 2), round(cmd.thrust_n / 1e3, 1),
                round((mass_kg - aero.mass_kg) / 1e3, 2), round(cmd.arm_open_deg, 1),
            ])

        if pin_z <= Z_RAIL_TOP_W and cmd.phase != "BELLYFLOP":
            break
        t += dt
        step_idx += 1

    pin_mid = 0.5 * (
        (r_ship + q_to_R(q_wb) @ np.array([0.0, 5.0, Z_PIN_BOTTOM_B]))
        + (r_ship + q_to_R(q_wb) @ np.array([0.0, -5.0, Z_PIN_BOTTOM_B]))
    )
    tilt_end = math.degrees(math.acos(float(np.clip(q_to_R(q_wb)[2, 2], -1.0, 1.0))))
    vxy_end = float(np.linalg.norm(v_w[:2]))
    prop_used_t = (aero.mass_kg + header_t * 1000.0 - mass_kg) / 1000.0
    t_flip = phase_times.get("FLIP", 0.0)
    burn_dur = t - t_flip if t_flip > 0.0 else t

    pass_ok = (
        abs(pin_mid[0]) <= 1.50
        and abs(pin_mid[1]) <= 0.65
        and min_tower_clr >= 1.50
        and abs(v_w[2]) <= 2.50
        and vxy_end <= 1.00
        and tilt_end <= 4.0
    )

    summary = {
        "tag": tag,
        "t_total": round(t, 2),
        "burn_dur": round(burn_dur, 2),
        "pin_x_err": round(float(pin_mid[0]), 2),
        "pin_y_err": round(float(pin_mid[1]), 2),
        "vz_catch": round(float(v_w[2]), 2),
        "vxy_catch": round(vxy_end, 2),
        "tilt_catch_deg": round(tilt_end, 2),
        "prop_used_t": round(prop_used_t, 2),
        "prop_rem_t": round((mass_kg - aero.mass_kg) / 1000.0, 2),
        "peak_g": round(peak_g, 2),
        "min_carriage_clr_m": round(min_tower_clr, 2),
        "avg_lcvx_ms": round(float(np.mean(solve_samples)) if solve_samples else 0.0, 1),
        "max_lcvx_ms": round(max_solve_ms, 1),
        "fallbacks": gnc.fallbacks,
        "caught_ok": "PASS" if pass_ok else "FAIL",
    }

    print("=" * 76)
    print(f"[{tag}] {summary['caught_ok']} | profile={profile} | engine_out={engine_out} | header={header_t:.1f} t")
    print(f"  Phase timestamps: { {k: round(v, 2) for k, v in phase_times.items()} }")
    print(f"  Bellyflop tilt band: [{bf_tilt_min:.1f}°, {bf_tilt_max:.1f}°]")
    print(f"  Pin error @ rail (z=110 m): x={summary['pin_x_err']:+.2f} m, y={summary['pin_y_err']:+.2f} m | min carriage clr={summary['min_carriage_clr_m']:.2f} m")
    print(f"  Touchdown: vz={summary['vz_catch']:+.2f} m/s | |vxy|={summary['vxy_catch']:.2f} m/s | tilt={summary['tilt_catch_deg']:.2f}°")
    print(f"  Burn={summary['burn_dur']:.2f} s | prop used={summary['prop_used_t']:.2f} t (rem={summary['prop_rem_t']:.2f} t) | peak_g={summary['peak_g']:.2f}")
    print(f"  LCVx HiGHS: avg={summary['avg_lcvx_ms']:.1f} ms | max={summary['max_lcvx_ms']:.1f} ms | fallbacks={summary['fallbacks']}")

    if write_artifacts:
        csv_path = OUT_DIR / f"{tag}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp)
            w.writerow(["t_s", "phase", "n_eng", "x_m", "y_m", "alt_above_rail_m", "vx", "vy", "vz", "tilt_deg", "thrust_kn", "prop_rem_t", "arm_deg"])
            w.writerows(rows)
        print(f"  [CSV] {csv_path}")
        try:
            import matplotlib.pyplot as plt
            ts = [r[0] for r in rows]
            xs = [r[3] for r in rows]
            alts = [r[5] for r in rows]
            vzs = [r[8] for r in rows]
            tilts = [r[9] for r in rows]
            thrs = [r[10] / 1000.0 for r in rows]

            fig, axs = plt.subplots(2, 2, figsize=(12, 8))
            axs[0, 0].plot(xs, alts); axs[0, 0].axvline(0, color="k", ls="--", lw=0.8)
            axs[0, 0].axvline(X_CARRIAGE_EAST_W, color="tab:red", ls=":", lw=1.0, label="Carriage east face")
            axs[0, 0].set_title(f"{tag}: Altitude vs X (Pad 2 = 0)"); axs[0, 0].set_xlabel("x (m)"); axs[0, 0].set_ylabel("Alt above rail (m)"); axs[0, 0].legend(); axs[0, 0].grid(alpha=0.3)
            axs[0, 1].plot(ts, vzs); axs[0, 1].axhline(0, color="k", ls="--", lw=0.8)
            axs[0, 1].set_title("Vertical Velocity vs Time"); axs[0, 1].set_xlabel("t (s)"); axs[0, 1].set_ylabel("vz (m/s)"); axs[0, 1].grid(alpha=0.3)
            axs[1, 0].plot(ts, thrs); axs[1, 0].set_title("SL Raptor 3 Total Thrust (MN)"); axs[1, 0].set_xlabel("t (s)"); axs[1, 0].set_ylabel("Thrust (MN)"); axs[1, 0].grid(alpha=0.3)
            axs[1, 1].plot(ts, tilts); axs[1, 1].set_title("Body Tilt from Vertical (deg)"); axs[1, 1].set_xlabel("t (s)"); axs[1, 1].set_ylabel("Tilt (deg)"); axs[1, 1].grid(alpha=0.3)
            fig.tight_layout()
            png_path = OUT_DIR / f"{tag}.png"
            fig.savefig(png_path, dpi=140)
            plt.close(fig)
            print(f"  [PLOT] {png_path}")
        except ImportError:
            pass
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-alt", type=float, default=1600.0, help="Initial altitude above catch rail (m)")
    ap.add_argument("--header-t", type=float, default=22.0, help="Landing header propellant mass (t)")
    ap.add_argument("--profile", choices=("f16", "f15"), default="f16")
    ap.add_argument("--engine-out", type=int, default=None, help="Fail SL engine index 0, 1, or 2")
    ap.add_argument("--suite", action="store_true", help="Run nominal F16 + 1-SL-engine-out suite")
    args = ap.parse_args()

    if args.suite:
        run_sim(from_alt_m=args.from_alt, header_t=args.header_t, profile="f16", engine_out=None, tag="f16_nom_321")
        run_sim(from_alt_m=args.from_alt, header_t=args.header_t, profile="f16", engine_out=2, tag="f16_eo_21")
    else:
        tag = f"{args.profile}_{'eo' + str(args.engine_out) if args.engine_out is not None else 'nom'}"
        run_sim(from_alt_m=args.from_alt, header_t=args.header_t, profile=args.profile, engine_out=args.engine_out, tag=tag)


if __name__ == "__main__":
    main()