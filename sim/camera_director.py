"""Ring-centered CameraDirector for Starship V3 live MuJoCo viewer.

Hotkeys (avoiding MuJoCo's 0-5 geom group toggles & [ / ] XML camera cycling):
  6 = next camera mode
  7 = previous camera mode
  8 = reset to auto (hot-stage ring lock)
  9 = cycle focus target (ring -> ship -> booster)

In MuJoCo mjCAMERA_FREE:
  cam.pos = lookat - distance * [cos(az)*cos(el), sin(az)*cos(el), sin(el)]
  -> negative elevation = camera ABOVE lookat looking DOWN
  -> positive elevation = camera BELOW lookat looking UP
  -> az = 135 deg sits SE (+X, -Y), clear of the west tower (-X = -19.5 m)
"""
from __future__ import annotations

import math
import numpy as np
import mujoco

CAM_MODES = (
    "auto",
    "hotstage",
    "hs_orbit",
    "hs_topdown",
    "hs_up",
    "ship",
    "ship_tps",
    "ship_belly_aft",
    "pad",
    "chase",
    "aft",
    "wide",
    "free",
)

FOCUS_TARGETS = ("ring", "ship", "booster")


class CameraDirector:
    def __init__(
        self,
        mode: str = "auto",
        booster_h: float = 72.3,
        ring_local_z: float = 70.65,   # Midpoint of V3 open hot-stage truss (69.0-72.3 m)
        ship_h: float = 52.1,
    ) -> None:
        self.mode = mode if mode in CAM_MODES else "auto"
        self.booster_h = float(booster_h)
        self.ring_local_z = float(ring_local_z)
        self.ship_h = float(ship_h)
        self.focus = "ring"
        self._orbit_deg = 132.0
        self._prev_target: np.ndarray | None = None
        self._smooth_lookat: np.ndarray | None = None

    def on_key(self, keycode: int) -> None:
        if keycode == ord("6"):
            i = (CAM_MODES.index(self.mode) + 1) % len(CAM_MODES)
            self.mode = CAM_MODES[i]
            print(f"[CAM] mode -> {self.mode} (focus={self.focus})")
        elif keycode == ord("7"):
            i = (CAM_MODES.index(self.mode) - 1) % len(CAM_MODES)
            self.mode = CAM_MODES[i]
            print(f"[CAM] mode -> {self.mode} (focus={self.focus})")
        elif keycode == ord("8"):
            self.mode = "auto"
            self.focus = "ring"
            print("[CAM] mode -> auto (hot-stage ring lock)")
        elif keycode == ord("9"):
            i = (FOCUS_TARGETS.index(self.focus) + 1) % len(FOCUS_TARGETS)
            self.focus = FOCUS_TARGETS[i]
            print(f"[CAM] focus -> {self.focus} (mode={self.mode})")

    def _targets(
        self,
        booster_pos_w: np.ndarray,
        R_w: np.ndarray,
        ship_center_w: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ring_w = booster_pos_w + R_w @ np.array([0.0, 0.0, self.ring_local_z], dtype=np.float64)
        booster_mid_w = booster_pos_w + R_w @ np.array([0.0, 0.0, 0.50 * self.booster_h], dtype=np.float64)
        ship_w = np.asarray(ship_center_w, dtype=np.float64)
        return ring_w, ship_w, booster_mid_w

    def _preset(
        self,
        mode: str,
        phase: str,
        attached: bool,
        ring_w: np.ndarray,
        ship_w: np.ndarray,
        booster_mid_w: np.ndarray,
        booster_pos_w: np.ndarray,
        R_w: np.ndarray,
    ) -> tuple[np.ndarray, float, float, float]:
        sep_dist = float(np.linalg.norm(ship_w - ring_w))

        if mode == "auto":
            # Always stays dead-centered on the hot-stage ring across every phase
            if phase in ("MECO_BEAT", "HOT_STAGE"):
                return ring_w, float(np.clip(38.0 + 0.45 * sep_dist, 38.0, 110.0)), 130.0, -7.0
            if not attached or phase == "COAST":
                return ring_w, float(np.clip(58.0 + 0.65 * sep_dist, 58.0, 190.0)), 126.0, -10.0
            if booster_pos_w[2] < 180.0:
                # Pad/liftoff: centered on ring, wide enough to frame full 124.4 m stack
                return ring_w, 215.0, 134.0, -5.0
            return ring_w, 125.0, 132.0, -8.0

        if mode == "hotstage":
            return ring_w, float(np.clip(36.0 + 0.35 * sep_dist, 36.0, 105.0)), 132.0, -6.0

        if mode == "hs_orbit":
            self._orbit_deg = (self._orbit_deg + 0.22) % 360.0
            return ring_w, 42.0, self._orbit_deg, -9.0

        if mode == "hs_topdown":
            return ring_w, 46.0, 135.0, -68.0

        if mode == "hs_up":
            # Positive elevation = camera BELOW ring looking UP into Ship's 6 Raptor bells
            return ring_w, 26.0, 132.0, 32.0

        if mode == "ship":
            return ship_w, 92.0, 138.0, -8.0

        if mode == "ship_tps":
            # az=0 sits on -X_w (windward black TPS belly side) looking East (+X)
            return ship_w, 88.0, 14.0, -6.0

        if mode == "ship_belly_aft":
            ship_aft_w = ship_w - R_w @ np.array([0.0, 0.0, 0.42 * self.ship_h], dtype=np.float64)
            return ship_aft_w, 34.0, 18.0, 14.0

        if mode == "pad":
            return np.array([0.0, 0.0, 76.0], dtype=np.float64), 260.0, 134.0, 3.0

        if mode == "chase":
            return ring_w, 145.0, 152.0, -14.0

        if mode == "aft":
            aft_w = booster_pos_w + R_w @ np.array([0.0, 0.0, 12.0], dtype=np.float64)
            return aft_w, 38.0, 132.0, 12.0

        # wide
        return booster_mid_w, 360.0, 136.0, -18.0

    def update(
        self,
        viewer_ctx: object,
        model: mujoco.MjModel,
        booster_pos_w: np.ndarray,
        R_w: np.ndarray,
        ship_center_w: np.ndarray,
        phase: str,
        attached: bool,
    ) -> None:
        if viewer_ctx is None:
            return
        cam = viewer_ctx.cam
        # Respect user selection of onboard/static XML cameras ([ / ])
        if cam.type != mujoco.mjtCamera.mjCAMERA_FREE:
            self._prev_target = None
            return

        ring_w, ship_w, booster_mid_w = self._targets(booster_pos_w, R_w, ship_center_w)
        focus_map = {"ring": ring_w, "ship": ship_w, "booster": booster_mid_w}
        chosen_target = focus_map[self.focus]

        if self.mode == "free":
            if self._prev_target is not None:
                cam.lookat[:] += chosen_target - self._prev_target
            self._prev_target = chosen_target.copy()
            return

        target, dist, az, el = self._preset(
            self.mode, phase, attached, ring_w, ship_w, booster_mid_w, booster_pos_w, R_w
        )
        # Allow key 9 focus override on non-ship-specific views
        if self.focus != "ring" and self.mode in ("auto", "chase", "wide"):
            target = chosen_target

        # Gentle EMA smoothing on lookat prevents micro-jitter at hot-stage kick
        if self._smooth_lookat is None:
            self._smooth_lookat = target.copy()
        else:
            alpha = 0.25 if float(np.linalg.norm(target - self._smooth_lookat)) < 80.0 else 1.0
            self._smooth_lookat = (1.0 - alpha) * self._smooth_lookat + alpha * target

        cam.lookat[:] = self._smooth_lookat
        cam.distance = dist
        cam.azimuth = az
        cam.elevation = el
        self._prev_target = target.copy()

        # Scale clip planes dynamically so ring close-ups don't clip and 2,000 km ground stays clean
        extent = max(float(model.stat.extent), 1.0)
        znear_m = max(1.0, 0.025 * dist)
        zfar_m = max(2_200_000.0, 20.0 * max(0.0, float(booster_pos_w[2])) + 600_000.0)
        model.vis.map.znear = float(np.clip(znear_m / extent, 0.0005, 0.1))
        model.vis.map.zfar = float(max(model.vis.map.znear * 100.0, zfar_m / extent))
