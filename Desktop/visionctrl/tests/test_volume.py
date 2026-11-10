import os
import sys
import math
import time
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import VolumeConfig
from src.volume_control import (
    VolumeCalibrationResult,
    VolumeModeManager,
    compute_normalized_thumb_index_distance,
    run_volume_calibration,
)


def _make_dummy_landmarks(thumb_dist_norm: float = 0.5) -> np.ndarray:
    """Generate dummy (21, 3) raw MediaPipe landmark array where normalized thumb-to-index distance = thumb_dist_norm."""
    # Wrist at (0.5, 0.5, 0.0), Middle MCP at (0.5, 0.4, 0.0) -> palm size = 0.1
    # Index tip (#8) at (0.5, 0.3, 0.0), Thumb tip (#4) at (0.5 + 0.1*thumb_dist_norm, 0.3, 0.0)
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[0] = [0.5, 0.5, 0.0]   # Wrist
    lm[9] = [0.5, 0.4, 0.0]   # Middle MCP (palm_ref = 0.1)
    lm[8] = [0.5, 0.3, 0.0]   # Index Tip
    lm[4] = [0.5 + 0.1 * thumb_dist_norm, 0.3, 0.0]  # Thumb Tip
    return lm


def test_normalized_thumb_index_distance():
    lm = _make_dummy_landmarks(thumb_dist_norm=0.62)
    d = compute_normalized_thumb_index_distance(lm)
    assert math.isclose(d, 0.62, abs_tol=1e-3)


def test_linear_interpolation_and_clamping():
    vol_cfg = VolumeConfig(hold_seconds=2.0, smoothing_alpha=1.0)
    cal = VolumeCalibrationResult(volume_min_distance=0.30, volume_max_distance=1.10)
    mgr = VolumeModeManager(vol_cfg, cal)
    mgr._state = mgr._state.__class__.VOLUME_ACTIVE  # Force volume active

    # Test 0% mapping
    _, hud_0 = mgr.update(_make_dummy_landmarks(0.30), "none", 0.0)
    assert math.isclose(hud_0.volume_percent, 0.0, abs_tol=1e-2)

    # Test 25% mapping
    _, hud_25 = mgr.update(_make_dummy_landmarks(0.50), "none", 0.0)
    assert math.isclose(hud_25.volume_percent, 25.0, abs_tol=1e-2)

    # Test 50% mapping
    _, hud_50 = mgr.update(_make_dummy_landmarks(0.70), "none", 0.0)
    assert math.isclose(hud_50.volume_percent, 50.0, abs_tol=1e-2)

    # Test 75% mapping
    _, hud_75 = mgr.update(_make_dummy_landmarks(0.90), "none", 0.0)
    assert math.isclose(hud_75.volume_percent, 75.0, abs_tol=1e-2)

    # Test 100% mapping
    _, hud_100 = mgr.update(_make_dummy_landmarks(1.10), "none", 0.0)
    assert math.isclose(hud_100.volume_percent, 100.0, abs_tol=1e-2)

    # Test clamping below min (0%)
    _, hud_below = mgr.update(_make_dummy_landmarks(0.10), "none", 0.0)
    assert hud_below.volume_percent == 0.0

    # Test clamping above max (100%)
    _, hud_above = mgr.update(_make_dummy_landmarks(1.50), "none", 0.0)
    assert hud_above.volume_percent == 100.0


def test_2s_pinch_activation(monkeypatch):
    vol_cfg = VolumeConfig(hold_seconds=2.0, smoothing_alpha=1.0, pinch_threshold=0.40)
    cal = VolumeCalibrationResult(volume_min_distance=0.30, volume_max_distance=1.10)
    mgr = VolumeModeManager(vol_cfg, cal)

    lm_pinch = _make_dummy_landmarks(0.35)  # < 0.40 pinch threshold

    start_time = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: start_time)

    # Frame 1: Pinch starts
    vol1, hud1 = mgr.update(lm_pinch, "pinch_thumb_index", 0.90)
    assert vol1 is None
    assert hud1.state == "PINCH_HOLD"
    assert not mgr.is_active

    # Frame 2: 1.0s elapsed (should not activate volume mode yet)
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 1.0)
    vol2, hud2 = mgr.update(lm_pinch, "pinch_thumb_index", 0.90)
    assert vol2 is None
    assert hud2.state == "PINCH_HOLD"
    assert not mgr.is_active

    # Frame 3: 2.1s elapsed (should activate volume mode)
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 2.1)
    vol3, hud3 = mgr.update(lm_pinch, "pinch_thumb_index", 0.90)
    assert vol3 is not None
    assert hud3.active
    assert mgr.is_active


def test_pinch_release_cancellation_before_2s(monkeypatch):
    vol_cfg = VolumeConfig(hold_seconds=2.0, smoothing_alpha=1.0, pinch_threshold=0.40)
    cal = VolumeCalibrationResult(volume_min_distance=0.30, volume_max_distance=1.10)
    mgr = VolumeModeManager(vol_cfg, cal)

    lm_pinch = _make_dummy_landmarks(0.35)
    lm_open = _make_dummy_landmarks(0.80)  # > 0.40 open

    start_time = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: start_time)
    mgr.update(lm_pinch, "pinch_thumb_index", 0.90)

    # Pinch breaks at 1.0s -> timer MUST cancel
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 1.0)
    vol, hud = mgr.update(lm_open, "none", 0.0)
    assert vol is None
    assert not mgr.is_active
    assert hud.state == "OFF"


def test_pinch_release_exit_after_activation(monkeypatch):
    vol_cfg = VolumeConfig(hold_seconds=2.0, smoothing_alpha=1.0, pinch_threshold=0.40)
    cal = VolumeCalibrationResult(volume_min_distance=0.30, volume_max_distance=1.10)
    mgr = VolumeModeManager(vol_cfg, cal)

    lm_pinch = _make_dummy_landmarks(0.35)
    lm_open = _make_dummy_landmarks(0.80)

    start_time = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: start_time)
    mgr.update(lm_pinch, "pinch_thumb_index", 0.90)

    # Activate at 2.1s
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 2.1)
    mgr.update(lm_pinch, "pinch_thumb_index", 0.90)
    assert mgr.is_active

    # Pinch released at 3.0s -> EXIT volume mode
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 3.0)
    vol, hud = mgr.update(lm_open, "none", 0.0)
    assert vol is None
    assert not mgr.is_active
    assert hud.state == "EXITED"


def test_thumbs_up_exits_volume_mode(monkeypatch):
    vol_cfg = VolumeConfig(hold_seconds=2.0, smoothing_alpha=1.0, pinch_threshold=0.40)
    cal = VolumeCalibrationResult(volume_min_distance=0.30, volume_max_distance=1.10)
    mgr = VolumeModeManager(vol_cfg, cal)

    lm_pinch = _make_dummy_landmarks(0.35)

    start_time = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: start_time)
    mgr.update(lm_pinch, "pinch_thumb_index", 0.90)

    # Activate at 2.1s
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 2.1)
    mgr.update(lm_pinch, "pinch_thumb_index", 0.90)
    assert mgr.is_active

    # Thumbs up gesture -> EXIT volume mode
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 3.0)
    vol, hud = mgr.update(lm_pinch, "thumbs_up", 0.90)
    assert vol is None
    assert not mgr.is_active
    assert hud.state == "EXITED"


def test_no_repeat_os_volume_updates_when_unchanged(monkeypatch):
    vol_cfg = VolumeConfig(hold_seconds=2.0, smoothing_alpha=1.0, pinch_threshold=0.40)
    cal = VolumeCalibrationResult(volume_min_distance=0.30, volume_max_distance=1.10)
    mgr = VolumeModeManager(vol_cfg, cal)

    lm_pinch = _make_dummy_landmarks(0.70)  # 50% volume

    start_time = 1000.0
    monkeypatch.setattr(time, "monotonic", lambda: start_time)
    mgr.update(lm_pinch, "pinch_thumb_index", 0.90)

    # Activate at 2.1s -> initial volume sent (50%)
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 2.1)
    vol1, _ = mgr.update(lm_pinch, "pinch_thumb_index", 0.90)
    assert vol1 == 50.0

    # Next frame with same volume (50%) -> deduped, returns None (no repeat OS call!)
    monkeypatch.setattr(time, "monotonic", lambda: start_time + 2.2)
    vol2, _ = mgr.update(lm_pinch, "pinch_thumb_index", 0.90)
    assert vol2 is None


def test_volume_calibration_validation_checks():
    vol_cfg = VolumeConfig(min_range=0.15, calibration_frames=5)

    # Fake landmark observations where min = 0.50 and max = 0.55 (range 0.05 < 0.15 required)
    lm_min = _make_dummy_landmarks(0.50)
    lm_max_shallow = _make_dummy_landmarks(0.55)

    sequence = [lm_min]*5 + [lm_max_shallow]*5
    seq_idx = 0

    def mock_next_hand():
        nonlocal seq_idx
        if seq_idx < len(sequence):
            res = sequence[seq_idx]
            seq_idx += 1
            return res
        return None

    def mock_render(text, lm=None):
        pass

    keys = [ord("c"), ord("c"), ord("q")]
    key_idx = 0

    def mock_wait_key():
        nonlocal key_idx
        if key_idx < len(keys):
            k = keys[key_idx]
            key_idx += 1
            return k
        return ord("q")

    res = run_volume_calibration(vol_cfg, mock_next_hand, mock_render, mock_wait_key, lambda: None)
    assert res is None  # Fails range check
