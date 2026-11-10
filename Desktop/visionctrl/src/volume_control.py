"""
Calibrated Distance-Based Volume Mode system.

Design & Geometry:
  Uses scale-invariant 3D normalized MediaPipe landmarks (landmarks_norm via
  normalize_landmarks in features.py).
  Thumb tip = landmark 4 (cfg.THUMB_TIP)
  Index tip = landmark 8 (cfg.INDEX_TIP)

  3D distance:
    d = || norm[THUMB_TIP] - norm[INDEX_TIP] ||_2

2-Stage Calibration (run_volume_calibration):
  Stage 1: Minimum Distance (0% volume). Captures ~30 frames, computes robust MAD median.
  Stage 2: Maximum Distance (100% volume). Captures ~30 frames, computes robust MAD median.
  Validation: Requires (max_dist - min_dist) >= min_range (0.15). On failure, prompts retry/abort.
  Saved atomically to models/volume_calibration.json.

State Machine (VolumeModeManager):
  NORMAL -> (pinch thumb index detected) -> PINCH_HOLD
  PINCH_HOLD -> (held >= 2.0s wall-clock continuously) -> VOLUME_ACTIVE
  PINCH_HOLD -> (pinch breaks before 2.0s) -> CANCEL (returns to NORMAL)
  VOLUME_ACTIVE -> (pinch released OR thumbs_up gesture) -> NORMAL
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

from src import config as cfg
from src.features import normalize_landmarks

VOLUME_CALIB_FILE = os.path.join("models", "volume_calibration.json")


def compute_normalized_thumb_index_distance(landmarks_raw: np.ndarray) -> float:
    """Return scale-invariant 3D Euclidean distance between thumb tip (#4) and index tip (#8)."""
    norm = normalize_landmarks(landmarks_raw)
    thumb_3d = norm[cfg.THUMB_TIP]
    index_3d = norm[cfg.INDEX_TIP]
    return float(np.linalg.norm(thumb_3d - index_3d))


def compute_thumb_index_pixel_coords(
    landmarks_raw: np.ndarray, frame_w: int, frame_h: int
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Return 2D pixel coordinates for thumb tip and index tip."""
    t_raw = landmarks_raw[cfg.THUMB_TIP]
    i_raw = landmarks_raw[cfg.INDEX_TIP]
    thumb_px = (float(t_raw[0] * frame_w), float(t_raw[1] * frame_h))
    index_px = (float(i_raw[0] * frame_w), float(i_raw[1] * frame_h))
    return thumb_px, index_px


def _robust_median(samples: list[float], mad_factor: float = 1.5) -> float:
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
    return float(np.median(kept))


@dataclass
class VolumeCalibrationResult:
    volume_min_distance: float
    volume_max_distance: float

    @property
    def range_distance(self) -> float:
        return abs(self.volume_max_distance - self.volume_min_distance)


def save_volume_calibration(cal: VolumeCalibrationResult, path: str = VOLUME_CALIB_FILE) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    payload = {
        "volume_min_distance": cal.volume_min_distance,
        "volume_max_distance": cal.volume_max_distance,
    }
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def load_volume_calibration(path: str = VOLUME_CALIB_FILE) -> Optional[VolumeCalibrationResult]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return VolumeCalibrationResult(
            volume_min_distance=float(data["volume_min_distance"]),
            volume_max_distance=float(data["volume_max_distance"]),
        )
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        print(f"[VolumeCalib] Could not parse {path!r} ({exc}) — press 'v' to recalibrate.")
        return None


def run_volume_calibration(
    vol_cfg: cfg.VolumeConfig,
    next_hand_fn: Callable,
    render_fn: Callable,
    wait_key_fn: Callable,
    flush_fn: Callable,
) -> Optional[VolumeCalibrationResult]:
    ORD_C = ord("c")
    ORD_Q = ord("q")
    ORD_R = ord("r")

    def _wait_for_cq(prompt_text: str, hand_landmarks=None) -> str:
        while True:
            render_fn(prompt_text, hand_landmarks)
            k = wait_key_fn()
            if k == ORD_C:
                return "c"
            if k == ORD_Q:
                return "q"

    while True:
        flush_fn()
        time.sleep(0.2)

        # Stage 1: Minimum distance (0% volume)
        k = _wait_for_cq(
            "VOLUME CALIBRATION (1/2)\n"
            "Bring thumb and index finger to MINIMUM distance (0% volume).\n"
            "Press [C] to capture MINIMUM  |  [Q] to abort"
        )
        if k == "q":
            return None

        min_samples = []
        while len(min_samples) < vol_cfg.calibration_frames:
            hand_lm = next_hand_fn()
            if hand_lm is not None:
                d = compute_normalized_thumb_index_distance(hand_lm)
                min_samples.append(d)
                render_fn(
                    f"MINIMUM DISTANCE (1/2)\nCapturing... {len(min_samples)}/{vol_cfg.calibration_frames} frames\n"
                    f"Current Distance: {d:.2f}",
                    hand_lm
                )
            else:
                render_fn(
                    f"MINIMUM DISTANCE (1/2)\nNo hand detected... {len(min_samples)}/{vol_cfg.calibration_frames} frames",
                    None
                )
            wait_key_fn()

        min_dist = _robust_median(min_samples)

        # Stage 2: Maximum distance (100% volume)
        k = _wait_for_cq(
            "VOLUME CALIBRATION (2/2)\n"
            "Spread thumb and index finger to MAXIMUM distance (100% volume).\n"
            "Press [C] to capture MAXIMUM  |  [Q] to abort"
        )
        if k == "q":
            return None

        max_samples = []
        while len(max_samples) < vol_cfg.calibration_frames:
            hand_lm = next_hand_fn()
            if hand_lm is not None:
                d = compute_normalized_thumb_index_distance(hand_lm)
                max_samples.append(d)
                render_fn(
                    f"MAXIMUM DISTANCE (2/2)\nCapturing... {len(max_samples)}/{vol_cfg.calibration_frames} frames\n"
                    f"Current Distance: {d:.2f}",
                    hand_lm
                )
            else:
                render_fn(
                    f"MAXIMUM DISTANCE (2/2)\nNo hand detected... {len(max_samples)}/{vol_cfg.calibration_frames} frames",
                    None
                )
            wait_key_fn()

        max_dist = _robust_median(max_samples)

        # Validation Check
        if math.isnan(min_dist) or math.isnan(max_dist) or (max_dist - min_dist) < vol_cfg.min_range:
            prompt = (
                f"CALIBRATION FAILED\n\n"
                f"VOLUME RANGE TOO SMALL: min={min_dist:.2f}, max={max_dist:.2f} "
                f"(range={max_dist - min_dist:.2f}, required >= {vol_cfg.min_range:.2f}).\n\n"
                "Press [R] to retry  |  [Q] to abort"
            )
            while True:
                render_fn(prompt, None)
                k2 = wait_key_fn()
                if k2 == ORD_R:
                    break
                if k2 == ORD_Q:
                    return None
            continue

        # Confirmation
        confirm_prompt = (
            f"VOLUME CALIBRATION COMPLETE!\n"
            f"MIN Distance (0%): {min_dist:.2f}\n"
            f"MAX Distance (100%): {max_dist:.2f}\n\n"
            "Press [C] to save and exit"
        )
        _wait_for_cq(confirm_prompt)
        return VolumeCalibrationResult(
            volume_min_distance=min_dist,
            volume_max_distance=max_dist,
        )


@dataclass
class VolumeHUDTelemetry:
    active: bool = False
    state: str = "OFF"
    distance: float = 0.0
    volume_percent: float = 0.0
    hold_elapsed: float = 0.0
    hold_duration: float = 2.0
    thumb_px: Optional[Tuple[float, float]] = None
    index_px: Optional[Tuple[float, float]] = None


class _VolState(Enum):
    NORMAL = auto()
    PINCH_HOLD = auto()
    VOLUME_ACTIVE = auto()


class VolumeModeManager:
    """Manages volume mode hold timer, distance smoothing, interpolation, and exit conditions."""

    def __init__(self, vol_cfg: cfg.VolumeConfig, cal: Optional[VolumeCalibrationResult] = None):
        self._cfg = vol_cfg
        self._cal = cal or VolumeCalibrationResult(
            volume_min_distance=vol_cfg.min_volume_dist,
            volume_max_distance=vol_cfg.max_volume_dist,
        )
        self._state = _VolState.NORMAL
        self._hold_start_time: Optional[float] = None
        self._smoothed_dist: float = 0.0
        self._last_sent_vol: Optional[int] = None
        self._initialized: bool = False

    def apply_calibration(self, cal: VolumeCalibrationResult) -> None:
        self._cal = cal
        self.reset()

    def reset(self) -> None:
        self._state = _VolState.NORMAL
        self._hold_start_time = None
        self._initialized = False

    @property
    def is_active(self) -> bool:
        return self._state == _VolState.VOLUME_ACTIVE

    def update(
        self,
        hand_landmarks_raw: Optional[np.ndarray],
        classified_gesture: str,
        confidence: float,
        frame_w: int = 480,
        frame_h: int = 360,
    ) -> Tuple[Optional[float], VolumeHUDTelemetry]:
        """Process one frame.

        Returns:
            (volume_to_send_or_None, VolumeHUDTelemetry)
        """
        now = time.monotonic()
        cfg_val = self._cfg
        cal = self._cal

        # If hand tracking is absent
        if hand_landmarks_raw is None:
            if self._state == _VolState.VOLUME_ACTIVE or self._state == _VolState.PINCH_HOLD:
                self.reset()
            return None, VolumeHUDTelemetry(active=False, state="OFF")

        d_raw = compute_normalized_thumb_index_distance(hand_landmarks_raw)
        thumb_px, index_px = compute_thumb_index_pixel_coords(hand_landmarks_raw, frame_w, frame_h)

        # Distance smoothing
        if not self._initialized:
            self._smoothed_dist = d_raw
            self._initialized = True
        else:
            alpha = cfg_val.smoothing_alpha
            self._smoothed_dist = alpha * d_raw + (1.0 - alpha) * self._smoothed_dist
        d_eff = self._smoothed_dist

        # Map distance to volume percentage [0.0, 100.0]
        denom = cal.volume_max_distance - cal.volume_min_distance
        if denom < 1e-5:
            denom = 1.0
        norm_dist = (d_eff - cal.volume_min_distance) / denom
        vol_pct = float(np.clip(norm_dist * 100.0, 0.0, 100.0))

        # Check pinch condition
        is_pinch = (classified_gesture == "pinch_thumb_index" and confidence >= 0.70) or (d_raw <= cfg_val.pinch_threshold)
        is_thumbs_up = (classified_gesture == "thumbs_up" and confidence >= 0.70)

        telemetry = VolumeHUDTelemetry(
            active=(self._state == _VolState.VOLUME_ACTIVE),
            state=self._state.name,
            distance=d_eff,
            volume_percent=vol_pct,
            hold_duration=cfg_val.hold_seconds,
            thumb_px=thumb_px,
            index_px=index_px,
        )

        # State Machine Transitions
        if self._state == _VolState.NORMAL:
            if is_pinch:
                self._state = _VolState.PINCH_HOLD
                self._hold_start_time = now
                telemetry.state = "PINCH_HOLD"
                telemetry.hold_elapsed = 0.0
            return None, telemetry

        elif self._state == _VolState.PINCH_HOLD:
            if not is_pinch:
                # Pinch broke before 2.0s -> cancel!
                self.reset()
                telemetry.state = "OFF"
                return None, telemetry

            elapsed = now - (self._hold_start_time or now)
            telemetry.hold_elapsed = elapsed
            telemetry.state = "PINCH_HOLD"

            if elapsed >= cfg_val.hold_seconds:
                self._state = _VolState.VOLUME_ACTIVE
                telemetry.active = True
                telemetry.state = "VOLUME_ACTIVE"
                # Initial volume dispatch on activation
                vol_int = int(round(vol_pct))
                self._last_sent_vol = vol_int
                return float(vol_int), telemetry

            return None, telemetry

        elif self._state == _VolState.VOLUME_ACTIVE:
            # Exit condition 1: Thumbs-up gesture
            # Exit condition 2: Pinch released (thumb-index distance opens significantly)
            if is_thumbs_up or not is_pinch:
                self.reset()
                telemetry.active = False
                telemetry.state = "EXITED"
                return None, telemetry

            vol_int = int(round(vol_pct))
            # Deduping: only return volume if integer value changed
            if self._last_sent_vol is None or vol_int != self._last_sent_vol:
                self._last_sent_vol = vol_int
                return float(vol_int), telemetry

            return None, telemetry

        return None, telemetry
