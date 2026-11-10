import os
import sys
import math
import time
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import HeadYawConfig
from src.head_yaw_gesture import (
    CalibrationResult,
    HeadYawGesture,
    compute_head_vector,
    compute_signed_angle_deg,
    run_calibration,
)


def test_compute_head_vector_and_normalization():
    top_p = (240.0, 100.0)
    neck_p = (240.0, 260.0)
    vec = compute_head_vector(top_p, neck_p)
    assert np.allclose(vec, [0.0, -1.0], atol=1e-5)
    assert math.isclose(np.linalg.norm(vec), 1.0, abs_tol=1e-5)


def test_signed_angle_calculation_and_mirrored_sign():
    v_neutral = np.array([0.0, -1.0])

    # Physical RIGHT tilt (top head moves right in mirrored camera feed)
    v_right = np.array([0.316, -0.949])
    angle_right = compute_signed_angle_deg(v_neutral, v_right)
    assert angle_right > 10.0  # Positive angle for RIGHT tilt

    # Physical LEFT tilt (top head moves left in mirrored camera feed)
    v_left = np.array([-0.316, -0.949])
    angle_left = compute_signed_angle_deg(v_neutral, v_left)
    assert angle_left < -10.0  # Negative angle for LEFT tilt

    # Neutral position
    angle_neutral = compute_signed_angle_deg(v_neutral, v_neutral)
    assert math.isclose(angle_neutral, 0.0, abs_tol=1e-4)


def test_no_trigger_below_threshold():
    cfg = HeadYawConfig(dwell_seconds=2.0, cooldown_seconds=1.5)
    cal = CalibrationResult(
        neutral_vx=0.0, neutral_vy=-1.0, right_threshold_deg=18.0, left_threshold_deg=-18.0
    )
    gesture = HeadYawGesture(cfg, cal)

    # Angle below right threshold (+10 deg)
    top_below = (255.0, 100.0)
    neck = (240.0, 260.0)
    action, hud = gesture.update(top_below, neck, distance_cm=70.0)
    assert action is None
    assert hud.state == "IDLE"


def test_trigger_only_after_continuous_2s_hold(monkeypatch):
    cfg = HeadYawConfig(dwell_seconds=2.0, cooldown_seconds=1.5, smoothing_alpha=1.0)
    cal = CalibrationResult(
        neutral_vx=0.0, neutral_vy=-1.0, right_threshold_deg=18.0, left_threshold_deg=-18.0
    )
    gesture = HeadYawGesture(cfg, cal)

    top_right = (300.0, 100.0)  # > +18.0 deg (atan2(60, 160) = +20.5 deg)
    neck = (240.0, 260.0)

    start_time = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: start_time)

    # Frame 1: Arm
    action1, hud1 = gesture.update(top_right, neck, distance_cm=70.0)
    assert action1 is None
    assert hud1.state == "ARMED"

    # Frame 2: 1.0s elapsed (should NOT fire yet)
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 1.0)
    action2, hud2 = gesture.update(top_right, neck, distance_cm=70.0)
    assert action2 is None
    assert hud2.state == "ARMED"

    # Frame 3: 2.1s elapsed (should FIRE right action)
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 2.1)
    action3, hud3 = gesture.update(top_right, neck, distance_cm=70.0)
    assert action3 == "right"
    assert hud3.state == "FIRED"


def test_timer_cancellation_when_returning_to_neutral(monkeypatch):
    cfg = HeadYawConfig(dwell_seconds=2.0, cooldown_seconds=1.5, smoothing_alpha=1.0)
    cal = CalibrationResult(
        neutral_vx=0.0, neutral_vy=-1.0, right_threshold_deg=18.0, left_threshold_deg=-18.0
    )
    gesture = HeadYawGesture(cfg, cal)

    top_right = (300.0, 100.0)  # > +18.0 deg (atan2(60, 160) = +20.5 deg)
    top_neutral = (240.0, 100.0)
    neck = (240.0, 260.0)

    start_time = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: start_time)

    # Arm
    gesture.update(top_right, neck, distance_cm=70.0)

    # Return to neutral at 1.0s -> timer MUST cancel and return to IDLE
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 1.0)
    action, hud = gesture.update(top_neutral, neck, distance_cm=70.0)
    assert action is None
    assert hud.state == "IDLE"


def test_cooldown_behavior(monkeypatch):
    cfg = HeadYawConfig(dwell_seconds=2.0, cooldown_seconds=1.5, smoothing_alpha=1.0)
    cal = CalibrationResult(
        neutral_vx=0.0, neutral_vy=-1.0, right_threshold_deg=18.0, left_threshold_deg=-18.0
    )
    gesture = HeadYawGesture(cfg, cal)

    top_right = (300.0, 100.0)
    top_neutral = (240.0, 100.0)
    neck = (240.0, 260.0)

    start_time = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: start_time)
    gesture.update(top_right, neck, distance_cm=70.0)

    # Fire at 2.1s
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 2.1)
    gesture.update(top_right, neck, distance_cm=70.0)

    # Cooldown period (at 2.5s)
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 2.5)
    action, hud = gesture.update(top_neutral, neck, distance_cm=70.0)
    assert action is None
    assert hud.state == "COOLDOWN"

    # Cooldown finished (at 4.0s) & near neutral -> resets to IDLE
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 4.0)
    action_idle, hud_idle = gesture.update(top_neutral, neck, distance_cm=70.0)
    assert action_idle is None
    assert hud_idle.state == "IDLE"


def test_calibration_validation_checks():
    cfg = HeadYawConfig(min_extreme_deg=10.0, calibration_frames=5)

    # Fake observations where right tilt is too small (+2 deg)
    class FakeObs:
        def __init__(self, top_p, neck_p):
            self.top_head_px = top_p
            self.neck_px = neck_p

    obs_neutral = FakeObs((240.0, 100.0), (240.0, 260.0))
    obs_shallow_right = FakeObs((242.0, 100.0), (240.0, 260.0))
    obs_valid_left = FakeObs((190.0, 100.0), (240.0, 260.0))

    sequence = [obs_neutral]*5 + [obs_shallow_right]*5 + [obs_valid_left]*5
    seq_idx = 0

    def mock_next_obs():
        nonlocal seq_idx
        if seq_idx < len(sequence):
            res = sequence[seq_idx]
            seq_idx += 1
            return res
        return None

    def mock_render(text, top_p=None, neck_p=None, neutral_v=None):
        pass

    # Simulate keypresses: 'c' (neutral), 'c' (right), 'c' (left), 'q' (abort on failure prompt)
    keys = [ord("c"), ord("c"), ord("c"), ord("q")]
    key_idx = 0

    def mock_wait_key():
        nonlocal key_idx
        if key_idx < len(keys):
            k = keys[key_idx]
            key_idx += 1
            return k
        return ord("q")

    res = run_calibration(cfg, mock_next_obs, mock_render, mock_wait_key, lambda: None)
    assert res is None  # Fails quality check due to shallow right angle
