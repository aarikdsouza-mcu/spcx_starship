"""Phase-gated SpaceX-style Commit Matrix and dynamic 33->13->12->5->2 engine allocator."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
import numpy as np

G0 = 9.80665


class Severity(str, Enum):
    GO = "GO"
    WARN = "WARN"
    INHIBIT = "INHIBIT"
    ABORT = "ABORT"


class Action(str, Enum):
    NONE = "NONE"
    HOLD = "HOLD"
    CUT_EARLY = "CUT_EARLY"
    REALLOCATE_ENGINE = "REALLOCATE_ENGINE"
    DIVERT_OFFSHORE = "DIVERT_OFFSHORE"
    FTS = "FTS"


@dataclass(frozen=True)
class GateSpec:
    id: str
    subsystem: str
    metric: str
    active_phases: frozenset[str]
    op: str                       # ">=" (higher is safer), "<=" (lower is safer), "bool"
    warn_lim: float
    abort_lim: float
    debounce_s: float = 0.15
    latch: bool = False
    action: Action = Action.DIVERT_OFFSHORE
    blank_s: float = 0.0          # Mute gate right after entering phase (e.g. 0.25 s)
    unit: str = ""
    note: str = ""


@dataclass
class GateRuntime:
    severity: Severity = Severity.GO
    timer_warn_s: float = 0.0
    timer_abort_s: float = 0.0
    latched_abort: bool = False
    last_val: float = math.nan


@dataclass
class GateEvaluation:
    gate_id: str
    subsystem: str
    severity: Severity
    action: Action
    value: float
    limit: float
    unit: str
    detail: str


@dataclass
class CommitReport:
    t_s: float
    phase: str
    t_phase_s: float
    all_go: bool
    highest_severity: Severity
    recommended_action: Action
    trigger_gate_id: str
    trigger_detail: str
    rows: list[GateEvaluation] = field(default_factory=list)

    def format_scorecard(self) -> str:
        header = (
            f"=== COMMIT SCORECARD | T+{self.t_s:7.2f}s | {self.phase:<13s} "
            f"(+{self.t_phase_s:5.2f}s) | {self.highest_severity.value} "
            f"-> {self.recommended_action.value} ==="
        )
        lines = [header]
        for r in self.rows:
            val_str = "OK" if math.isnan(r.value) else f"{r.value:9.3f}{r.unit}"
            lines.append(
                f"  [{r.severity.value:<7s}] {r.gate_id:<22s} ({r.subsystem:<8s}) "
                f"{val_str:<15s} | {r.detail}"
            )
        if not self.rows:
            lines.append("  (No active gates in this phase)")
        return "\n".join(lines)


def _sev_rank(s: Severity) -> int:
    return {Severity.GO: 0, Severity.WARN: 1, Severity.INHIBIT: 2, Severity.ABORT: 3}[s]


def _act_rank(a: Action) -> int:
    return {
        Action.NONE: 0, Action.HOLD: 1, Action.REALLOCATE_ENGINE: 2,
        Action.CUT_EARLY: 3, Action.DIVERT_OFFSHORE: 4, Action.FTS: 5,
    }[a]


def build_default_starship_commit_matrix() -> list[GateSpec]:
    """Full 5-phase SpaceX Starship V3 Commit Matrix."""
    P = frozenset({"PRELAUNCH"})
    ASC = frozenset({"ASCENT"})
    MECO_HS = frozenset({"MECO", "HOT_STAGE"})
    RET = frozenset({"BOOSTBACK", "COAST"})
    TERM = frozenset({"ENTRY_BURN", "GLIDE", "LANDING_BURN"})
    S_ORB = frozenset({"ORBIT", "DEORBIT"})
    S_ENT = frozenset({"SHIP_ENTRY", "SHIP_LANDING"})

    return [
        # --- 1. Pre-Launch / Countdown (T-50:00 -> T-0) ---
        GateSpec("P01_LEAK_CHECK", "GROUND", "leak_ok", P, "bool", 1.0, 1.0, 0.0, True, Action.HOLD),
        GateSpec("P02_PROP_FILL", "PROP", "fill_frac", P, ">=", 0.99, 0.97, 0.2, False, Action.HOLD),
        GateSpec("P03_ULLAGE_BAND", "PROP", "ullage_err_bar", P, "<=", 0.25, 0.50, 0.2, False, Action.HOLD, unit="bar"),
        GateSpec("P04_RAPTOR_CHILL", "PROP", "chill_dt_k", P, "<=", 6.0, 12.0, 0.2, False, Action.HOLD, unit="K"),
        GateSpec("P05_DELUGE_PRESS", "PAD", "deluge_bar", P, ">=", 4.5, 3.8, 0.1, False, Action.HOLD, unit="bar"),
        GateSpec("P06_WIND_SHEAR", "ENV", "wind_shear_m_s_km", P, "<=", 18.0, 26.0, 0.3, False, Action.HOLD, unit="m/s"),
        GateSpec("P07_FTS_ARMED", "RANGE", "fts_armed", P, "bool", 1.0, 1.0, 0.0, True, Action.HOLD),
        GateSpec("P08_FD_GO_LATCH", "FD", "fd_go_launch", P, "bool", 1.0, 1.0, 0.0, True, Action.HOLD),

        # --- 2. Ascent & Stage-Sep ---
        GateSpec("A01_LIFTOFF_TWR", "PROP", "liftoff_twr", ASC, ">=", 1.04, 1.02, 0.0, False, Action.HOLD),
        GateSpec("A02_CHAMBER_PRESS", "PROP", "chamber_press_frac", ASC | MECO_HS, ">=", 0.92, 0.85, 0.15, False, Action.REALLOCATE_ENGINE),
        GateSpec("A03_TVC_ASYM_TRIM", "GNC", "tvc_asym_frac", ASC | MECO_HS, "<=", 0.70, 0.92, 0.15, False, Action.REALLOCATE_ENGINE),
        GateSpec("A04_STRUCT_Q_ALPHA", "STRUCT", "q_alpha_pa_rad", ASC, "<=", 2_400.0, 3_600.0, 0.15, False, Action.FTS, unit="Pa*r"),
        GateSpec("A05_RTLS_PROP_MARGIN", "PROP", "rtls_prop_margin_kg", ASC, ">=", 12_000.0, 0.0, 0.15, False, Action.CUT_EARLY, unit="kg",
                 note="Triggers MECO before burning into return reserve"),
        GateSpec("A06_INTERSTAGE_VENT", "STAGE", "vent_press_kpa", MECO_HS, "<=", 180.0, 260.0, 0.10, False, Action.CUT_EARLY, unit="kPa"),
        GateSpec("A07_SEP_CLEARANCE", "STAGE", "sep_clearance_m", MECO_HS, ">=", 0.0, -0.1, 0.10, False, Action.FTS, unit="m"),
        GateSpec("A08_ULLAGE_POS_G", "SLOSH", "a_axial_m_s2", MECO_HS | frozenset({"BOOSTBACK", "ENTRY_BURN", "LANDING_BURN"}),
                 ">=", 0.40, -0.15, 0.12, False, Action.REALLOCATE_ENGINE, blank_s=0.15, unit="m/s2"),
        GateSpec("A09_STRUCT_G", "STRUCT", "g_load", ASC | MECO_HS | RET | TERM, "<=", 4.2, 4.8, 0.15, False, Action.DIVERT_OFFSHORE,
                 blank_s=0.25, unit="g", note="Muted first 0.25 s of phase to kill spawn/init spikes"),

        # --- 3. Boostback / Return Commit ---
        GateSpec("B01_LIT_ENG_COUNT", "PROP", "lit_engine_margin", RET, ">=", 1.0, 0.0, 0.10, False, Action.REALLOCATE_ENGINE,
                 note="13->12 auto-downselect if margin >= 0; divert if < 0"),
        GateSpec("B02_RETURN_DV_MARGIN", "GNC", "return_dv_margin_m_s", RET, ">=", 85.0, 0.0, 0.20, True, Action.DIVERT_OFFSHORE, unit="m/s",
                 note="Includes 1-engine-out + wind dispersion reserve"),
        GateSpec("B03_IP_OFFSHORE", "RANGE", "ip_offshore_clear_m", RET, ">=", 200.0, 0.0, 0.20, False, Action.DIVERT_OFFSHORE, unit="m"),

        # --- 4. Final Catch Commit (Entry -> Glide -> Landing Burn) ---
        GateSpec("C01_TOWER_ARM_SYNC", "TOWER", "arm_track_err_rad", TERM, "<=", 0.15, 0.25, 0.15, True, Action.DIVERT_OFFSHORE, unit="rad"),
        GateSpec("C02_CARRIAGE_LOCK", "TOWER", "carriage_ok", TERM, "bool", 1.0, 1.0, 0.10, True, Action.DIVERT_OFFSHORE),
        GateSpec("C03_HYDRAULIC_DAMP", "TOWER", "hydraulic_bar", TERM, ">=", 160.0, 125.0, 0.20, True, Action.DIVERT_OFFSHORE, unit="bar"),
        GateSpec("C04_PAD_CLEARED", "TOWER", "pad_cleared", TERM | S_ENT, "bool", 1.0, 1.0, 0.0, True, Action.DIVERT_OFFSHORE,
                 note="Mandatory prior-stage clearance for dual Booster+Ship tower catch"),
        GateSpec("C05_NAV_EKF_COV", "NAV", "nav_pos_std_m", TERM, "<=", 0.18, 0.30, 0.20, True, Action.DIVERT_OFFSHORE, unit="m"),
        GateSpec("C06_NAV_MAHALANOBIS", "NAV", "ekf_nis", TERM, "<=", 9.21, 13.82, 0.25, True, Action.DIVERT_OFFSHORE,
                 note="Chi-square 3-DOF 99% / 99.9% innovation bounds"),
        GateSpec("C07_RADAR_LOCK", "NAV", "radar_lock", TERM, "bool", 1.0, 1.0, 0.20, True, Action.DIVERT_OFFSHORE),
        GateSpec("C08_PROP_LEVEL", "PROP", "catch_prop_margin_kg", TERM, ">=", 2_500.0, 0.0, 0.15, True, Action.DIVERT_OFFSHORE, unit="kg",
                 note="Evaluated strictly using isp_active"),
        GateSpec("C09_HEADER_PRESS", "PROP", "header_press_bar", TERM | S_ENT, ">=", 3.2, 2.5, 0.15, True, Action.DIVERT_OFFSHORE, unit="bar"),
        GateSpec("C10_SLOSH_AMP", "SLOSH", "slosh_wave_deg", TERM | RET, "<=", 22.0, 35.0, 0.20, False, Action.DIVERT_OFFSHORE, unit="deg"),
        GateSpec("C11_FIN_HINGE_TORQUE", "AERO", "hinge_torque_frac", TERM | S_ENT, "<=", 0.85, 1.05, 0.20, False, Action.DIVERT_OFFSHORE),
        GateSpec("C12_ACTUATOR_SAT", "GNC", "actuator_sat_frac", TERM | S_ENT, "<=", 0.90, 1.02, 0.25, False, Action.DIVERT_OFFSHORE),
        GateSpec("C13_FD_COMMIT_ENABLE", "FD", "fd_go_catch", TERM | S_ENT, "bool", 1.0, 1.0, 0.0, True, Action.DIVERT_OFFSHORE),

        # --- 5. Ship Orbital Return Gates ---
        GateSpec("S01_HEATSHIELD_INSP", "TPS", "tps_ok", S_ORB | S_ENT, "bool", 1.0, 1.0, 0.0, True, Action.DIVERT_OFFSHORE),
        GateSpec("S02_RCS_MARGIN", "RCS", "rcs_prop_frac", S_ORB | S_ENT, ">=", 0.25, 0.10, 0.20, True, Action.DIVERT_OFFSHORE),
        GateSpec("S03_DEORBIT_DV", "GNC", "deorbit_dv_margin_m_s", S_ORB, ">=", 25.0, 0.0, 0.20, True, Action.HOLD, unit="m/s"),
        GateSpec("S04_EARLY_HAWAII", "RANGE", "corridor_early_hi_km", S_ORB, "<=", 1_500.0, 1_800.0, 0.30, False, Action.HOLD, unit="km"),
        GateSpec("S05_MID_CHILE", "RANGE", "corridor_mid_chile_km", S_ORB, "<=", 1_750.0, 2_100.0, 0.30, False, Action.HOLD, unit="km"),
        GateSpec("S06_FINAL_HAWAII", "RANGE", "corridor_final_hi_km", S_ORB, "<=", 950.0, 1_200.0, 0.30, True, Action.DIVERT_OFFSHORE, unit="km"),
        GateSpec("S07_LANDING_RELIGHT", "PROP", "ship_lit_margin", S_ENT, ">=", 1.0, 0.0, 0.10, False, Action.REALLOCATE_ENGINE,
                 note="3->2->1 step-down engine health check"),
    ]


class CommitMatrix:
    """Stateful debounced evaluator emitting scorecards only on phase change or abort."""

    def __init__(self, specs: list[GateSpec] | None = None):
        self.specs = specs if specs is not None else build_default_starship_commit_matrix()
        self.rt = {s.id: GateRuntime() for s in self.specs}
        self._last_phase: str | None = None
        self._phase_enter_t: float = 0.0
        self._last_printed_abort: str = ""

    def reset(self) -> None:
        self.rt = {s.id: GateRuntime() for s in self.specs}
        self._last_phase = None
        self._phase_enter_t = 0.0
        self._last_printed_abort = ""

    @staticmethod
    def _eval_raw(spec: GateSpec, val: float) -> tuple[Severity, float, str]:
        if spec.op == "bool":
            ok = bool(val >= 0.5)
            return (Severity.GO, 1.0, "GO") if ok else (Severity.ABORT, 1.0, "NO-GO")
        if spec.op == ">=":
            if val < spec.abort_lim:
                return Severity.ABORT, spec.abort_lim, f"{val:.2f} < {spec.abort_lim:.2f}"
            if val < spec.warn_lim:
                return Severity.WARN, spec.warn_lim, f"WARN {val:.2f} < {spec.warn_lim:.2f}"
            return Severity.GO, spec.warn_lim, "OK"
        # "<="
        if val > spec.abort_lim:
            return Severity.ABORT, spec.abort_lim, f"{val:.2f} > {spec.abort_lim:.2f}"
        if val > spec.warn_lim:
            return Severity.WARN, spec.warn_lim, f"WARN {val:.2f} > {spec.warn_lim:.2f}"
        return Severity.GO, spec.warn_lim, "OK"

    def evaluate(
        self,
        t_s: float,
        dt: float,
        phase: str,
        telemetry: dict[str, float],
        print_events: bool = False,
    ) -> CommitReport:
        if phase != self._last_phase:
            self._last_phase = phase
            self._phase_enter_t = t_s
            phase_changed = True
        else:
            phase_changed = False

        t_phase = max(0.0, t_s - self._phase_enter_t)
        rows: list[GateEvaluation] = []
        hi_sev = Severity.GO
        hi_act = Action.NONE
        trig_id = ""
        trig_detail = ""

        for spec in self.specs:
            if phase not in spec.active_phases:
                continue
            rt = self.rt[spec.id]
            if t_phase < spec.blank_s and not rt.latched_abort:
                rows.append(GateEvaluation(spec.id, spec.subsystem, Severity.GO, Action.NONE,
                                           math.nan, spec.abort_lim, spec.unit, f"BLANK<{spec.blank_s:.2f}s"))
                continue
            if spec.metric not in telemetry:
                continue
            val = float(telemetry[spec.metric])
            if not math.isfinite(val):
                continue
            rt.last_val = val
            raw_sev, lim, det = self._eval_raw(spec, val)

            if rt.latched_abort:
                sev = Severity.ABORT
                det = f"LATCHED ({det})"
            elif raw_sev == Severity.ABORT:
                rt.timer_abort_s += max(0.0, dt)
                rt.timer_warn_s += max(0.0, dt)
                if rt.timer_abort_s >= spec.debounce_s:
                    sev = Severity.ABORT
                    if spec.latch:
                        rt.latched_abort = True
                else:
                    sev = Severity.WARN
                    det = f"DEBOUNCE {rt.timer_abort_s:.2f}/{spec.debounce_s:.2f}s ({det})"
            elif raw_sev == Severity.WARN:
                rt.timer_abort_s = max(0.0, rt.timer_abort_s - max(0.0, dt))
                rt.timer_warn_s += max(0.0, dt)
                sev = Severity.WARN if rt.timer_warn_s >= min(spec.debounce_s, 0.1) else Severity.GO
            else:
                rt.timer_abort_s = max(0.0, rt.timer_abort_s - 2.0 * max(0.0, dt))
                rt.timer_warn_s = max(0.0, rt.timer_warn_s - 2.0 * max(0.0, dt))
                sev = Severity.GO

            act = spec.action if sev == Severity.ABORT else Action.NONE
            if sev == Severity.ABORT and _act_rank(act) >= _act_rank(hi_act):
                hi_act = act
                trig_id = spec.id
                trig_detail = det
            if _sev_rank(sev) > _sev_rank(hi_sev):
                hi_sev = sev

            rows.append(GateEvaluation(spec.id, spec.subsystem, sev, act, val, lim, spec.unit, det))

        rep = CommitReport(
            t_s=t_s, phase=phase, t_phase_s=t_phase,
            all_go=(hi_sev != Severity.ABORT),
            highest_severity=hi_sev,
            recommended_action=hi_act,
            trigger_gate_id=trig_id,
            trigger_detail=trig_detail,
            rows=rows,
        )
        if print_events:
            abort_sig = f"{phase}:{trig_id}:{hi_act.value}" if hi_act != Action.NONE else ""
            if phase_changed or (abort_sig and abort_sig != self._last_printed_abort):
                print(rep.format_scorecard())
                self._last_printed_abort = abort_sig
        return rep


def compute_catch_prop_margin_kg(
    prop_rem_kg: float,
    mass_now_kg: float,
    v_down_m_s: float,
    z_rem_m: float,
    isp_active_s: float,
    reserve_kg: float = 2_500.0,
) -> float:
    """Live propellant margin strictly using isp_active (never hardcoded unscaled ISP_NOM)."""
    v_d = max(0.0, float(v_down_m_s))
    z_r = max(0.0, float(z_rem_m))
    dv_req = v_d + math.sqrt(2.0 * G0 * z_r)
    ve = max(1.0, float(isp_active_s) * G0)
    prop_req = mass_now_kg * (1.0 - math.exp(-dv_req / ve)) + reserve_kg
    return float(prop_rem_kg) - prop_req


def reallocate_booster_engines(
    active_mask: np.ndarray,
    eng_xy_m: np.ndarray,
    thrust_each_n: float,
    max_tvc_torque_nm: float,
    min_required: int = 2,
    failed_idx: int | None = None,
) -> tuple[np.ndarray, bool, str]:
    """Handle engine-out / ullage-bubble loss via symmetric downselect (e.g. 13->12->5->2)."""
    mask = np.asarray(active_mask, dtype=bool).copy()
    if failed_idx is not None and 0 <= failed_idx < len(mask):
        mask[failed_idx] = False

    def net_torque(m: np.ndarray) -> float:
        if not np.any(m):
            return 0.0
        tx = float(np.sum(eng_xy_m[m, 1] * thrust_each_n))
        ty = float(np.sum(-eng_xy_m[m, 0] * thrust_each_n))
        return math.hypot(tx, ty)

    n_lit = int(np.sum(mask))
    if n_lit < min_required:
        return mask, False, f"INSUFFICIENT ENGINES ({n_lit} < {min_required}) -> DIVERT"

    tau = net_torque(mask)
    if tau <= max_tvc_torque_nm:
        return mask, True, f"TRIMMED {n_lit} LIT (tau={tau*1e-3:.0f} kN*m)"

    # Drop the single opposing engine that minimizes residual pitch/yaw moment
    best_i = -1
    best_tau = tau
    for i in np.flatnonzero(mask):
        cand = mask.copy()
        cand[i] = False
        if int(np.sum(cand)) < min_required:
            continue
        ct = net_torque(cand)
        if ct < best_tau:
            best_tau = ct
            best_i = int(i)
    if best_i >= 0 and best_tau <= max_tvc_torque_nm:
        mask[best_i] = False
        n_lit = int(np.sum(mask))
        return mask, True, f"AUTO-DOWNSELECT -> {n_lit} LIT (dropped #{best_i} for trim, tau={best_tau*1e-3:.0f} kN*m)"

    return mask, False, f"UNTRIMMED ASYM ({n_lit} LIT, tau={tau*1e-3:.0f} kN*m) -> DIVERT"
