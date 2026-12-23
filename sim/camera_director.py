"""Flight camera director for 124.4 m Starship V3 launch (correct MuJoCo el sign)."""
from __future__ import annotations

import math
import mujoco
import numpy as np

CAM_MODES = ("auto", "pad", "chase", "hotstage", "aft", "wide", "ship", "free")


class CameraDirector:
    def __init__(
        self,
        mode: str = "auto",
        booster_h: float = 72.3,
        ship_h: float = 52.1,
        pad_cam_pos: tuple[float, float, float] = (260.0, -360.0, 26.0),
    ) -> None:
        self.mode = mode if mode in CAM_MODES else "auto"
        self.booster_h = float(booster_h)
        self.ship_h = float(ship_h)
        self.pad_cam_pos = np.array(pad_cam_pos, dtype=np.float64)
        self.focus = "auto"  # auto | booster | ship
        self._snap = True
        self._smooth_lookat: np.ndarray | None = None
        self._prev_target: np.ndarray | None = None
        self._last_effective = ""

    def on_key(self, keycode: int) -> None:
        # Avoid 0-5 (MuJoCo reserves them for geom-group toggles); use 6/7/8/9.
        if keycode == ord("6"):
            idx = (CAM_MODES.index(self.mode) + 1) % len(CAM_MODES)
            self.mode = CAM_MODES[idx]
            self._snap = True
            print(f"[CAM] mode -> {self.mode} (6=next, 7=prev, 8=auto, 9=focus)")
        elif keycode == ord("7"):
            idx = (CAM_MODES.index(self.mode) - 1) % len(CAM_MODES)
            self.mode = CAM_MODES[idx]
            self._snap = True
            print(f"[CAM] mode -> {self.mode}")
        elif keycode == ord("8"):
            self.mode = "auto"
            self._snap = True
            print("[CAM] mode -> auto")
        elif keycode == ord("9"):
            order = ("auto", "booster", "ship")
            self.focus = order[(order.index(self.focus) + 1) % len(order)]
            self._snap = True
            print(f"[CAM] focus -> {self.focus}")

    @staticmethod
    def _set_from_eye(cam, eye: np.ndarray, target: np.ndarray) -> None:
        # In MuJoCo mjCAMERA_FREE: cam_pos = lookat - dist * [cos(el)cos(az), cos(el)sin(az), sin(el)]
        v = target - eye
        dist = max(1.0, float(np.linalg.norm(v)))
        az = math.degrees(math.atan2(v[1], v[0]))
        el = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
        cam.lookat[:] = target
        cam.distance = dist
        cam.azimuth = az
        cam.elevation = float(np.clip(el, -89.0, 89.0))

    def _effective_mode(self, phase: str, sep_dist: float) -> str:
        if self.mode != "auto":
            return self.mode
        if phase in ("MECO_BEAT", "HOT_STAGE"):
            return "hotstage"
        if phase == "COAST":
            return "ship" if sep_dist > 140.0 else "hotstage"
        return "chase"

    def _update_clip_planes(self, model: mujoco.MjModel, cam_dist: float) -> None:
        ext = max(float(model.stat.extent), 1.0)
        znear_m = max(0.25, min(30.0, 0.002 * max(cam_dist, 1.0)))
        model.vis.map.znear = znear_m / ext
        model.vis.map.zfar = max(float(model.vis.map.zfar), 2_200_000.0 / ext)

    def update(
        self,
        viewer_ctx,
        model: mujoco.MjModel,
        booster_pos: np.ndarray,
        booster_R: np.ndarray,
        ship_center_w: np.ndarray | None,
        phase: str,
        attached: bool,
        dt_wall: float = 0.016,
    ) -> None:
        cam = viewer_ctx.cam
        # Leave fixed XML cameras untouched when user cycles with [ / ]
        if cam.type != mujoco.mjtCamera.mjCAMERA_FREE:
            self._update_clip_planes(model, float(cam.distance))
            return

        b_up = booster_R @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        b_mid = booster_pos + b_up * (0.5 * self.booster_h)
        seam_w = booster_pos + b_up * self.booster_h
        aft_w = booster_pos + b_up * 2.0
        stack_mid = booster_pos + b_up * (0.5 * (self.booster_h + self.ship_h))
        s_mid = ship_center_w if ship_center_w is not None else (seam_w + b_up * (0.5 * self.ship_h))
        sep_dist = float(np.linalg.norm(s_mid - seam_w)) if not attached else 0.0

        eff = self._effective_mode(phase, sep_dist)
        if eff != self._last_effective:
            self._snap = True
            self._last_effective = eff

        if self.focus == "booster":
            primary = b_mid
        elif self.focus == "ship":
            primary = s_mid
        else:
            primary = stack_mid if attached else 0.5 * (b_mid + s_mid)

        if eff == "free":
            if self._prev_target is not None:
                cam.lookat[:] += primary - self._prev_target
            self._prev_target = primary.copy()
            self._update_clip_planes(model, float(cam.distance))
            return

        if eff == "pad":
            self._set_from_eye(cam, self.pad_cam_pos, primary)
            self._prev_target = primary.copy()
            self._update_clip_planes(model, float(cam.distance))
            return

        if eff == "chase":
            tgt, dist, az, el = primary, 330.0, 132.0, -7.0
        elif eff == "hotstage":
            tgt = seam_w if attached else 0.5 * (seam_w + s_mid)
            dist = float(np.clip(110.0 + 1.35 * sep_dist, 110.0, 360.0))
            az, el = 122.0, -6.0
        elif eff == "aft":
            tgt, dist, az, el = aft_w, 95.0, 136.0, 22.0
        elif eff == "wide":
            tgt, dist, az, el = primary, 980.0, 135.0, -20.0
        else:  # ship
            tgt, dist, az, el = s_mid, 170.0, 126.0, -8.0

        if self._snap or self._smooth_lookat is None:
            self._smooth_lookat = tgt.copy()
            cam.distance = dist
            cam.azimuth = az
            cam.elevation = el
            self._snap = False
        else:
            alpha = 1.0 - math.exp(-max(1e-3, min(dt_wall, 0.1)) / 0.18)
            self._smooth_lookat = self._smooth_lookat + alpha * (tgt - self._smooth_lookat)
            cam.distance = cam.distance + alpha * (dist - cam.distance)
            cam.azimuth = az
            cam.elevation = el

        cam.lookat[:] = self._smooth_lookat
        self._prev_target = primary.copy()
        self._update_clip_planes(model, float(cam.distance))
