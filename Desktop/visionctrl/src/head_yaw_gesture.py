"""
Calibrated 2D Geometric Head-Tilt Angle System for macOS Spaces switching.

Design Overview
───────────────
1. Geometry
   Head orientation is defined by a 2D line connecting two facial landmarks:
     P_top  : Superior landmark on top of forehead/face mesh (index 10)
     P_neck : Inferior landmark on chin/base of head (index 152)

   Head axis vector: V = P_top - P_neck

2. Calibration (run_calibration) — MANUAL 3-STAGE FLOW
   Captures three anchor positions live with MAD outlier filtering:
     Stage 1: NEUTRAL       – User faces straight ahead; establishes V_neutral
     Stage 2: RIGHT EXTREME – User tilts head right; captures positive angle threshold
     Stage 3: LEFT EXTREME  – User tilts head left; captures negative angle threshold

   Calibration validation checks minimum displacement (|angle| >= min_extreme_deg),
   correct sign convention (Right > 0, Left < 0), and landmark stability. On failure,
   displays explicit error details and offers [R] retry or [Q] abort.

   Persisted atomically (tmp -> os.replace) to models/head_yaw_calibration.json.

3. Signed Vector Angle Math
   Angle between V_neutral and V_current is computed via 2D dot and cross products:
     dot   = V_neutral . V_current
     cross = V_neutral_x * V_current_y - V_neutral_y * V_current_x
     angle = atan2(cross, dot) in degrees

   On mirrored camera feeds (cv2.flip(frame, 1)):
     Right head tilt  -> positive angle (e.g. +18.4°)
     Left head tilt   -> negative angle (e.g. -17.8°)

4. Dwell State Machine & 2-Second Hold
   IDLE -(angle crosses threshold)-> ARMED (starts wall-clock timer time.monotonic())
   ARMED -(angle drops below threshold before 2s)-> IDLE (timer cancelled!)
   ARMED -(held >= 2.0s wall-clock)-> FIRED (dispatches action)
   FIRED -(cooldown elapsed AND angle returns near neutral)-> IDLE
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable, Optional, Tuple

import numpy as np

from src.config import HeadYawConfig

CALIB_FILE = os.path.join("models", "head_yaw_calibration.json")


# ---------------------------------------------------------------------------
# Vector geometry & angle math
# ---------------------------------------------------------------------------

def compute_head_vector(
    top_head_px: Tuple[float, float], neck_px: Tuple[float, float]
) -> np.ndarray:
    """Return unit 2D vector from neck_px pointing toward top_head_px."""
    vx = top_head_px[0] - neck_px[0]
    vy = top_head_px[1] - neck_px[1]
    norm = math.hypot(vx, vy)
    if norm < 1e-6:
        return np.array([0.0, -1.0], dtype=np.float64)
    return np.array([vx / norm, vy / norm], dtype=np.float64)


def compute_signed_angle_deg(v_neutral: np.ndarray, v_current: np.ndarray) -> float:
    """Return signed angle in degrees from v_neutral to v_current.

    Right tilt in mirrored camera feed yields positive degrees;
    Left tilt yields negative degrees.
    """
    dot = float(v_neutral[0] * v_current[0] + v_neutral[1] * v_current[1])
    cross = float(v_neutral[0] * v_current[1] - v_neutral[1] * v_current[0])
    dot = float(np.clip(dot, -1.0, 1.0))
    angle_rad = math.atan2(cross, dot)
    return float(math.degrees(angle_rad))


def _robust_mean(samples: list[float], mad_factor: float) -> float:
    """Return MAD-filtered mean of samples."""
    arr = np.array(samples, dtype=np.float64)
    if len(arr) == 0:
        return 0.0
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    if mad < 1e-6:
        return float(med)
    mask = np.abs(arr - med) <= mad_factor * mad
    kept = arr[mask]
    if len(kept) < 3:
        kept = arr
    return float(kept.mean())


# ---------------------------------------------------------------------------
# Calibration Persistence & Model
# ---------------------------------------------------------------------------

@dataclass
class CalibrationResult:
    neutral_vx: float
    neutral_vy: float
    right_threshold_deg: float  # Positive degrees (e.g. +18.7)
    left_threshold_deg: float   # Negative degrees (e.g. -19.3)

    @property
    def neutral_vector(self) -> np.ndarray:
        norm = math.hypot(self.neutral_vx, self.neutral_vy)
        if norm < 1e-6:
            return np.array([0.0, -1.0], dtype=np.float64)
        return np.array([self.neutral_vx / norm, self.neutral_vy / norm], dtype=np.float64)

    @property
    def right_range(self) -> float:
        return abs(self.right_threshold_deg)

    @property
    def left_range(self) -> float:
        return abs(self.left_threshold_deg)


def save_calibration(cal: CalibrationResult, path: str = CALIB_FILE) -> None:
    """Atomically write calibration data to JSON."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    payload = {
        "neutral_vx": cal.neutral_vx,
        "neutral_vy": cal.neutral_vy,
        "right_threshold_deg": cal.right_threshold_deg,
        "left_threshold_deg": cal.left_threshold_deg,
    }
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def load_calibration(path: str = CALIB_FILE) -> Optional[CalibrationResult]:
    """Load calibration result from JSON file, returning None on error."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return CalibrationResult(
            neutral_vx=float(data["neutral_vx"]),
            neutral_vy=float(data["neutral_vy"]),
            right_threshold_deg=float(data["right_threshold_deg"]),
            left_threshold_deg=float(data["left_threshold_deg"]),
        )
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"[YawCalib] Could not parse {path!r} ({exc}) — press 'c' to recalibrate.")
        return None


# ---------------------------------------------------------------------------
# Manual 3-Stage Calibration Flow
# ---------------------------------------------------------------------------

def run_calibration(
    cfg: HeadYawConfig,
    next_obs_fn: Callable,
    render_fn: Callable,
    wait_key_fn: Callable,
    flush_fn: Callable,
) -> Optional[CalibrationResult]:
    """Run interactive 3-stage head tilt calibration flow.

    Returns CalibrationResult on success, or None if aborted with [Q].
    """
    ORD_C = ord("c")
    ORD_Q = ord("q")
    ORD_R = ord("r")

    def _wait_for_cq(prompt_text: str, top_p=None, neck_p=None, neutral_v=None) -> str:
        while True:
            render_fn(prompt_text, top_p, neck_p, neutral_v)
            k = wait_key_fn()
            if k == ORD_C:
                return "c"
            if k == ORD_Q:
                return "q"

    while True:
        flush_fn()
        time.sleep(0.2)

        # Stage 1: Neutral
        k = _wait_for_cq(
            "HEAD TILT CALIBRATION (1/3)\n"
            "Face the camera STRAIGHT AHEAD and hold still.\n"
            "Press [C] to capture NEUTRAL  |  [Q] to abort"
        )
        if k == "q":
            return None

        # Collect neutral samples
        neutral_vx_list, neutral_vy_list = [], []
        while len(neutral_vx_list) < cfg.calibration_frames:
            obs = next_obs_fn()
            if obs is not None and obs.top_head_px != (0.0, 0.0):
                vec = compute_head_vector(obs.top_head_px, obs.neck_px)
                neutral_vx_list.append(vec[0])
                neutral_vy_list.append(vec[1])
                render_fn(
                    f"NEUTRAL (1/3)\nCapturing... {len(neutral_vx_list)}/{cfg.calibration_frames} frames",
                    obs.top_head_px, obs.neck_px, vec
                )
            else:
                render_fn(
                    f"NEUTRAL (1/3)\nNo face detected... {len(neutral_vx_list)}/{cfg.calibration_frames} frames",
                    None, None, None
                )
            wait_key_fn()

        n_vx = _robust_mean(neutral_vx_list, cfg.outlier_mad_factor)
        n_vy = _robust_mean(neutral_vy_list, cfg.outlier_mad_factor)
        v_neutral = compute_head_vector((n_vx, n_vy), (0.0, 0.0))

        # Stage 2: Right Extreme
        k = _wait_for_cq(
            "HEAD TILT CALIBRATION (2/3)\n"
            "Tilt your head RIGHT and hold still.\n"
            "Press [C] to capture RIGHT EXTREME  |  [Q] to abort",
            neutral_v=v_neutral
        )
        if k == "q":
            return None

        right_angles = []
        while len(right_angles) < cfg.calibration_frames:
            obs = next_obs_fn()
            if obs is not None and obs.top_head_px != (0.0, 0.0):
                vec = compute_head_vector(obs.top_head_px, obs.neck_px)
                ang = compute_signed_angle_deg(v_neutral, vec)
                right_angles.append(ang)
                render_fn(
                    f"RIGHT EXTREME (2/3)\nCapturing... {len(right_angles)}/{cfg.calibration_frames} frames\n"
                    f"Current Angle: {ang:+.1f} deg",
                    obs.top_head_px, obs.neck_px, v_neutral
                )
            else:
                render_fn(
                    f"RIGHT EXTREME (2/3)\nNo face detected... {len(right_angles)}/{cfg.calibration_frames} frames",
                    None, None, v_neutral
                )
            wait_key_fn()

        right_thresh = _robust_mean(right_angles, cfg.outlier_mad_factor)

        # Stage 3: Left Extreme
        k = _wait_for_cq(
            "HEAD TILT CALIBRATION (3/3)\n"
            "Tilt your head LEFT and hold still.\n"
            "Press [C] to capture LEFT EXTREME  |  [Q] to abort",
            neutral_v=v_neutral
        )
        if k == "q":
            return None

        left_angles = []
        while len(left_angles) < cfg.calibration_frames:
            obs = next_obs_fn()
            if obs is not None and obs.top_head_px != (0.0, 0.0):
                vec = compute_head_vector(obs.top_head_px, obs.neck_px)
                ang = compute_signed_angle_deg(v_neutral, vec)
                left_angles.append(ang)
                render_fn(
                    f"LEFT EXTREME (3/3)\nCapturing... {len(left_angles)}/{cfg.calibration_frames} frames\n"
                    f"Current Angle: {ang:+.1f} deg",
                    obs.top_head_px, obs.neck_px, v_neutral
                )
            else:
                render_fn(
                    f"LEFT EXTREME (3/3)\nNo face detected... {len(left_angles)}/{cfg.calibration_frames} frames",
                    None, None, v_neutral
                )
            wait_key_fn()

        left_thresh = _robust_mean(left_angles, cfg.outlier_mad_factor)

        # Validation Checks
        failure_msg: Optional[str] = None
        if math.isnan(right_thresh) or math.isnan(left_thresh):
            failure_msg = "FACE TRACKING UNSTABLE — NaN value detected."
        elif right_thresh < cfg.min_extreme_deg:
            failure_msg = (
                f"RIGHT TILT TOO SMALL: {right_thresh:+.1f} deg "
                f"(minimum +{cfg.min_extreme_deg:.0f} deg).\n"
                "Please tilt your head further right."
            )
        elif left_thresh > -cfg.min_extreme_deg:
            failure_msg = (
                f"LEFT TILT TOO SMALL: {left_thresh:+.1f} deg "
                f"(minimum -{cfg.min_extreme_deg:.0f} deg).\n"
                "Please tilt your head further left."
            )

        if failure_msg is not None:
            prompt = (
                f"CALIBRATION FAILED\n\n"
                f"{failure_msg}\n\n"
                "Press [R] to retry from Stage 1  |  [Q] to abort"
            )
            while True:
                render_fn(prompt, None, None, v_neutral)
                k2 = wait_key_fn()
                if k2 == ORD_R:
                    break
                if k2 == ORD_Q:
                    return None
            continue  # Retry loop

        # Calibration passed!
        confirm_prompt = (
            f"CALIBRATION SUCCESSFUL!\n"
            f"Neutral Vector: ({v_neutral[0]:.2f}, {v_neutral[1]:.2f})\n"
            f"Right Threshold: {right_thresh:+.1f} deg\n"
            f"Left Threshold : {left_thresh:+.1f} deg\n\n"
            "Press [C] to save and complete calibration"
        )
        _wait_for_cq(confirm_prompt, neutral_v=v_neutral)
        return CalibrationResult(
            neutral_vx=float(v_neutral[0]),
            neutral_vy=float(v_neutral[1]),
            right_threshold_deg=right_thresh,
            left_threshold_deg=left_thresh,
        )


# ---------------------------------------------------------------------------
# HUD Telemetry Data Structure
# ---------------------------------------------------------------------------

@dataclass
class YawHUDFields:
    head_angle_deg: float = 0.0
    direction: str = "NEUTRAL"
    threshold_deg: float = 0.0
    state: str = "IDLE"
    hold_elapsed: float = 0.0
    hold_duration: float = 2.0
    label: str = ""
    progress: float = 0.0
    top_head_px: Optional[Tuple[float, float]] = None
    neck_px: Optional[Tuple[float, float]] = None
    neutral_v: Optional[np.ndarray] = None


# ---------------------------------------------------------------------------
# State Machine & Runtime Processor
# ---------------------------------------------------------------------------

class _DwellState(Enum):
    IDLE = auto()
    ARMED = auto()
    FIRED = auto()


class HeadYawGesture:
    """Processes frame-by-frame 2D head tilt angle and manages dwell timer."""

    def __init__(self, cfg: HeadYawConfig, cal: CalibrationResult):
        self._cfg = cfg
        self._cal = cal
        self._state = _DwellState.IDLE
        self._direction: Optional[str] = None
        self._arm_time: Optional[float] = None
        self._fire_time: Optional[float] = None
        self._smoothed_angle: float = 0.0

    def apply_calibration(self, cal: CalibrationResult) -> None:
        self._cal = cal
        self._reset_state()

    def _reset_state(self) -> None:
        self._state = _DwellState.IDLE
        self._direction = None
        self._arm_time = None
        self._initialized = False

    def update(
        self,
        top_head_px: Tuple[float, float],
        neck_px: Tuple[float, float],
        distance_cm: Optional[float] = None,
    ) -> Tuple[Optional[str], YawHUDFields]:
        """Process one frame. Returns (action_name, YawHUDFields)."""
        cfg = self._cfg
        now = time.monotonic()

        # Distance gate check
        if distance_cm is not None:
            if cfg.min_distance_cm is not None and distance_cm < cfg.min_distance_cm:
                self._reset_state()
                return None, YawHUDFields()
            if cfg.max_distance_cm is not None and distance_cm > cfg.max_distance_cm:
                self._reset_state()
                return None, YawHUDFields()

        v_neutral = self._cal.neutral_vector
        v_current = compute_head_vector(top_head_px, neck_px)
        raw_angle = compute_signed_angle_deg(v_neutral, v_current)

        # Exponential smoothing for angle stability
        alpha = cfg.smoothing_alpha
        if not hasattr(self, "_initialized") or not self._initialized:
            self._smoothed_angle = raw_angle
            self._initialized = True
        else:
            self._smoothed_angle = alpha * raw_angle + (1.0 - alpha) * self._smoothed_angle
        angle = self._smoothed_angle

        # Threshold checks with margin
        right_target = self._cal.right_threshold_deg + cfg.threshold_margin_deg
        left_target = self._cal.left_threshold_deg - cfg.threshold_margin_deg

        is_right = angle >= right_target
        is_left = angle <= left_target

        hud_direction = "RIGHT" if angle > 3.0 else ("LEFT" if angle < -3.0 else "NEUTRAL")
        target_thresh = self._cal.right_threshold_deg if is_right else (
            self._cal.left_threshold_deg if is_left else 0.0
        )

        hud = YawHUDFields(
            head_angle_deg=angle,
            direction=hud_direction,
            threshold_deg=target_thresh,
            state=self._state.name,
            hold_duration=cfg.dwell_seconds,
            top_head_px=top_head_px,
            neck_px=neck_px,
            neutral_v=v_neutral,
        )

        # Cooldown guard after firing
        if self._state == _DwellState.FIRED:
            if now - (self._fire_time or now) >= cfg.cooldown_seconds and abs(angle) < 5.0:
                self._reset_state()
                hud.state = "IDLE"
                return None, hud
            hud.state = "COOLDOWN"
            return None, hud

        # State Machine Logic
        if self._state == _DwellState.IDLE:
            if is_right:
                self._state = _DwellState.ARMED
                self._direction = "right"
                self._arm_time = now
                hud.state = "ARMED"
                hud.hold_elapsed = 0.0
                hud.progress = 0.0
                hud.label = f"Switching right...  0.0s / {cfg.dwell_seconds:.1f}s"
            elif is_left:
                self._state = _DwellState.ARMED
                self._direction = "left"
                self._arm_time = now
                hud.state = "ARMED"
                hud.hold_elapsed = 0.0
                hud.progress = 0.0
                hud.label = f"Switching left...  0.0s / {cfg.dwell_seconds:.1f}s"

        elif self._state == _DwellState.ARMED:
            # Check if threshold condition broke before 2.0s (timer cancellation!)
            still_valid = (self._direction == "right" and is_right) or (
                self._direction == "left" and is_left
            )
            if not still_valid:
                self._reset_state()
                hud.state = "IDLE"
                return None, hud

            elapsed = now - (self._arm_time or now)
            hud.hold_elapsed = elapsed
            hud.progress = min(elapsed / cfg.dwell_seconds, 1.0)
            hud.label = f"Switching {self._direction}...  {elapsed:.1f}s / {cfg.dwell_seconds:.1f}s"
            hud.state = "ARMED"

            if elapsed >= cfg.dwell_seconds:
                fired_direction = self._direction
                self._state = _DwellState.FIRED
                self._fire_time = now
                hud.state = "FIRED"
                hud.progress = 1.0
                return fired_direction, hud

        return None, hud
