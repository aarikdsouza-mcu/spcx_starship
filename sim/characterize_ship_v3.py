"""Run 6-part aerodynamic & control characterisation on live sim/models/ship_v3.xml."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from physics.ship_v3_aero import ShipV3AeroModel, FLAP_NAMES, THRUST_SL_NOM_N, MIN_THROTTLE

OUT_DIR = Path("runs/aero_ctrl_ship_v3")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run():
    m = ShipV3AeroModel("sim/models/ship_v3.xml")
    print("=" * 72)
    print(f"SHIP V3 LIVE MODEL: mass={m.mass_kg/1000:.2f} t | CoM={np.round(m.com_b, 3)} m")
    print(f"  diag(I) = {np.round(np.diag(m.I_b), 0)} kg*m^2 | TVC SL={len(m.sl_sites)} | RCS={len(m.rcs_sites)}")
    for fn, fl in m.flaps.items():
        print(f"  {fn:16s}: area={fl.area_m2:5.2f} m^2 | cp_loc={np.round(fl.cp_local, 2)} | n_lee0={np.round(fl.n_lee_local, 3)}")

    # 1. Static pitch trim & terminal belly-flop speed (subsonic SL & hypersonic M=7.5)
    print("\n--- 1. STATIC PITCH TRIM & TERMINAL BELLY-FLOP ---")
    s_ref = 438.0 + sum(f.area_m2 for f in m.flaps.values())
    alphas_deg = np.linspace(55.0, 115.0, 121)
    for label, rho, a_snd, speed, mass_kg in [
        ("Subsonic Terminal (SL, 120 t)", 1.225, 340.3, 68.0, m.mass_kg),
        ("Subsonic Terminal (SL, 155 t)", 1.225, 340.3, 77.0, 155_000.0),
        ("Peak Entry (M=7.5, q=9.4 kPa)", 0.0029, 310.0, 2546.0, 145_000.0),
    ]:
        cms = []
        for ad in alphas_deg:
            ar = math.radians(ad)
            v = np.array([-speed * math.sin(ar), 0.0, speed * math.cos(ar)])
            ao = m.compute_aero(v, rho, a_snd)
            cms.append(ao.torque_b[1])
        cms = np.array(cms)
        idx0 = int(np.argmin(np.abs(cms)))
        ar0 = math.radians(alphas_deg[idx0])
        ao0 = m.compute_aero(np.array([-speed * math.sin(ar0), 0.0, speed * math.cos(ar0)]), rho, a_snd)
        dmy_da = (cms[min(idx0 + 1, len(cms) - 1)] - cms[max(idx0 - 1, 0)]) / math.radians(2.0 * 0.5)
        beta_bc = mass_kg / (ao0.cd_total * s_ref)
        v_term = math.sqrt(2.0 * mass_kg * 9.80665 / (1.225 * ao0.cd_total * s_ref))
        # Note sign: nose-up pitch is -alpha_nose; stable if dMy/d(alpha_nose) > 0
        stab = "STABLE" if dmy_da > 0 else "UNSTABLE (needs active flap trim)"
        print(f"  {label:32s}: trim α={alphas_deg[idx0]:5.1f}° | CD={ao0.cd_total:.3f} | β={beta_bc:5.0f} kg/m^2 | "
              f"V_term(SL)={v_term:4.1f} m/s | dMy/dα={dmy_da/1e6:+6.2f} MN·m/rad ({stab})")

    # 2. 140° Dihedral Effect (Cl_beta & Cn_beta vs 180° flat baseline)
    print("\n--- 2. 140° FWD-FLAP LEEWARD DIHEDRAL vs 180° FLAT ---")
    betas_deg = np.linspace(-15.0, 15.0, 31)
    for mach_lbl, rho, a_snd, spd in [("Subsonic q=3.5 kPa", 1.225, 340.3, 75.6), ("Hypersonic M=7.5 q=9.4 kPa", 0.0029, 310.0, 2546.0)]:
        d_roll_140, d_yaw_140, d_roll_180, d_yaw_180 = [], [], [], []
        for bd in betas_deg:
            br = math.radians(bd)
            v = np.array([-spd * math.cos(br), spd * math.sin(br), 0.0])
            a140 = m.compute_aero(v, rho, a_snd, flat_dihedral_override=False)
            a180 = m.compute_aero(v, rho, a_snd, flat_dihedral_override=True)
            d_roll_140.append(a140.torque_b[2]); d_yaw_140.append(a140.torque_b[0])
            d_roll_180.append(a180.torque_b[2]); d_yaw_180.append(a180.torque_b[0])
        clb_140 = float(np.polyfit(np.radians(betas_deg), d_roll_140, 1)[0])
        clb_180 = float(np.polyfit(np.radians(betas_deg), d_roll_180, 1)[0])
        cnb_140 = float(np.polyfit(np.radians(betas_deg), d_yaw_140, 1)[0])
        cnb_180 = float(np.polyfit(np.radians(betas_deg), d_yaw_180, 1)[0])
        print(f"  {mach_lbl}:")
        print(f"    dTau_roll/dβ : 140°={clb_140/1e6:+.3f} MN·m/rad | 180°={clb_180/1e6:+.3f} MN·m/rad (Δ={(clb_140-clb_180)/1e6:+.3f})")
        print(f"    dTau_yaw/dβ  : 140°={cnb_140/1e6:+.3f} MN·m/rad | 180°={cnb_180/1e6:+.3f} MN·m/rad")

    # 3. 4-Flap Control Authority & Hinge Torques
    print("\n--- 3. 4-FLAP CONTROL AUTHORITY & HINGE TORQUES (q = 9.4 kPa peak entry) ---")
    v_peak = np.array([-2546.0, 0.0, 0.0])
    ao_base = m.compute_aero(v_peak, 0.0029, 310.0)
    print(f"  Neutral hinge moments @ q={ao_base.q_pa/1000:.2f} kPa: " +
          ", ".join(f"{k}={abs(v)/1e3:.0f} kN·m" for k, v in ao_base.hinge_torque_nm.items()))
    # Differential pitch (aft -30° leeward, fwd +15° windward) and differential roll
    for mode, qcmd in [
        ("Pitch nose-up  (aft -60°, fwd   0°)", {"flap_aft_left": -1.047, "flap_aft_right": -1.047}),
        ("Pitch nose-dn  (aft   0°, fwd -60°)", {"flap_fwd_left": -1.047, "flap_fwd_right": -1.047}),
        ("Roll right     (L   0°, R -60°)",     {"flap_aft_right": -1.047, "flap_fwd_right": -1.047}),
        ("Yaw right      (aftR -60°, fwdL -60°)", {"flap_aft_right": -1.047, "flap_fwd_left": -1.047}),
    ]:
        ao = m.compute_aero(v_peak, 0.0029, 310.0, flap_q=qcmd)
        dt = ao.torque_b - ao_base.torque_b
        alpha_acc = np.linalg.solve(m.I_b, dt)
        print(f"  {mode}: Δτ=({dt[0]/1e6:+.2f}, {dt[1]/1e6:+.2f}, {dt[2]/1e6:+.2f}) MN·m | "
              f"α=({math.degrees(alpha_acc[0]):+.1f}, {math.degrees(alpha_acc[1]):+.1f}, {math.degrees(alpha_acc[2]):+.1f}) °/s²")

    # 4. 3-SL TVC Authority & Flip-Burn Envelope
    print("\n--- 4. 3-SL TVC AUTHORITY & ENGINE-OUT ENVELOPE (±15° pitch/yaw, ±9.5° opp roll) ---")
    for label, engs in [("3 SL nominal", (0, 1, 2)), ("2 SL out-1", (0, 1)), ("1 SL single", (0,))]:
        B = m.tvc_torque_matrix(engs, THRUST_SL_NOM_N)
        T_tot = len(engs) * THRUST_SL_NOM_N
        gmax = math.radians(15.0)
        tau_max_xy = float(np.sum(np.abs(B[0, :])) * gmax)
        tau_max_pitch = float(np.sum(np.abs(B[1, :])) * gmax)
        # Opposing roll clamp at 9.5° to protect SL-SL exit rims
        tau_max_roll = float(np.sum(np.abs(B[2, :])) * math.radians(9.5))
        print(f"  {label:14s}: T_max={T_tot/1e6:.2f} MN (TWR_dry={T_tot/(m.mass_kg*9.80665):.2f}, min_thr={MIN_THROTTLE*T_tot/(m.mass_kg*9.80665):.2f}) | "
              f"Pitch={tau_max_pitch/1e6:.2f} MN·m ({math.degrees(tau_max_pitch/m.I_b[1,1]):.1f} °/s²) | "
              f"Roll@9.5°={tau_max_roll/1e6:.2f} MN·m ({math.degrees(tau_max_roll/m.I_b[2,2]):.1f} °/s²)")

    # 5. 20-nozzle Leeward RCS LP Authority (per 1 kN nozzle thrust)
    print("\n--- 5. 20-NOZZLE LEEWARD RCS NON-NEGATIVE AUTHORITY (1 kN nozzle rating) ---")
    rnames, Bf, Bt = m.rcs_wrench_matrix()
    for lbl, target, is_ullage in [
        ("+Roll", [0, 0, 1], False), ("-Roll", [0, 0, -1], False),
        ("+Pitch", [0, 1, 0], False), ("-Pitch", [0, -1, 0], False),
        ("+Yaw", [1, 0, 0], False), ("-Yaw", [-1, 0, 0], False),
        ("+Z Ullage", [0, 0, 0, 1], True), ("-Z Retro", [0, 0, 0, -1], True),
    ]:
        A_eq = np.vstack([Bt, Bf[2:3, :]]) if is_ullage else Bt
        res = linprog(np.ones(len(rnames)), A_eq=A_eq, b_eq=target, bounds=(0, None), method="highs")
        # Torque capability if peak active nozzle hits 1,000 N:
        if res.success:
            scale = 1000.0 / float(np.max(res.x))
            print(f"  {lbl:10s}: OK | cap={scale/1e3:6.2f} {'kN' if is_ullage else 'kN·m'} | effort={res.fun:.4f}")
        else:
            print(f"  {lbl:10s}: FAIL")

    # 6. Optional Plots (saved to runs/aero_ctrl_ship_v3/)
    try:
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
        # Plot A: Pitch trim curve
        for lbl, rho, a_snd, spd in [("SL 70 m/s", 1.225, 340.3, 70.0), ("M=7.5 q=9.4kPa", 0.0029, 310.0, 2546.0)]:
            my = [m.compute_aero(np.array([-spd * math.sin(math.radians(a)), 0.0, spd * math.cos(math.radians(a))]), rho, a_snd).torque_b[1] / 1e6 for a in alphas_deg]
            axs[0].plot(alphas_deg, my, label=lbl)
        axs[0].axhline(0, color="k", lw=0.8, ls="--"); axs[0].set_title("Neutral Pitch Moment vs α_nose")
        axs[0].set_xlabel("α_nose (deg, 90°=flat belly)"); axs[0].set_ylabel("My (MN·m)"); axs[0].legend(); axs[0].grid(alpha=0.3)

        # Plot B: 140° vs 180° Dihedral roll torque
        spd = 75.6
        r140 = [m.compute_aero(np.array([-spd * math.cos(math.radians(b)), spd * math.sin(math.radians(b)), 0.0]), 1.225, 340.3, flat_dihedral_override=False).torque_b[2] / 1e3 for b in betas_deg]
        r180 = [m.compute_aero(np.array([-spd * math.cos(math.radians(b)), spd * math.sin(math.radians(b)), 0.0]), 1.225, 340.3, flat_dihedral_override=True).torque_b[2] / 1e3 for b in betas_deg]
        axs[1].plot(betas_deg, r140, label="140° leeward dihedral"); axs[1].plot(betas_deg, r180, ls="--", label="180° flat baseline")
        axs[1].axhline(0, color="k", lw=0.8, ls="--"); axs[1].set_title("Dihedral Roll Moment (Subsonic q=3.5 kPa)")
        axs[1].set_xlabel("Sideslip β (deg)"); axs[1].set_ylabel("Roll Torque Mz (kN·m)"); axs[1].legend(); axs[1].grid(alpha=0.3)

        # Plot C: Flap vs 3-SL TVC pitch authority across dynamic pressure q
        qs = np.linspace(100.0, 10_000.0, 40)
        flap_tau = []
        for q_val in qs:
            spd_q = math.sqrt(2.0 * q_val / 1.225)
            d_tau = m.compute_aero(np.array([-spd_q, 0.0, 0.0]), 1.225, 340.3, flap_q={"flap_aft_left": -1.047, "flap_aft_right": -1.047}).torque_b[1]
            flap_tau.append(abs(d_tau) / 1e6)
        B3 = m.tvc_torque_matrix((0, 1, 2), THRUST_SL_NOM_N)
        tvc_pitch = float(np.sum(np.abs(B3[1, :])) * math.radians(15.0)) / 1e6
        axs[2].plot(qs / 1000.0, flap_tau, label="Aft Flaps (-60° pitch)")
        axs[2].axhline(tvc_pitch, color="tab:red", ls="--", label="3-SL TVC (±15°)")
        axs[2].set_title("Pitch Authority: Flaps vs 3-SL TVC")
        axs[2].set_xlabel("Dynamic Pressure q (kPa)"); axs[2].set_ylabel("|Pitch Torque| (MN·m)"); axs[2].legend(); axs[2].grid(alpha=0.3)

        fig.tight_layout()
        png = OUT_DIR / "ship_v3_aero_ctrl_summary.png"
        fig.savefig(png, dpi=150)
        print(f"\n[PLOT] Saved {png}")
    except ImportError:
        print("\n[INFO] matplotlib not installed; skipped PNG plot generation.")


if __name__ == "__main__":
    run()
