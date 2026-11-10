"""
Unit tests covering the pieces that don't require a camera or GPU:
feature extraction geometry, the rule-based classifier, the One Euro
filter, and the temporal validation state machine.

Run with: pytest tests/
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import config as cfg
from src.features import build_feature_vector, finger_extension_flags, normalize_landmarks
from src.filters import OneEuroFilter
from src.gesture_validation import GestureStateMachine
from src.rule_classifier import classify_static_rule_based
from src.config import ValidationConfig


def _synthetic_fist() -> np.ndarray:
    """All landmarks bunched near the wrist -> should read as 'fist'."""
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[cfg.WRIST] = [0.5, 0.5, 0]
    rng = np.random.default_rng(0)
    for i in range(21):
        if i == cfg.WRIST:
            continue
        lm[i] = [0.5 + rng.uniform(-0.02, 0.02), 0.5 + rng.uniform(-0.02, 0.02), 0]
    # push PIPs slightly below tips (smaller y = "up") to make it unambiguously curled:
    for tip, pip in zip(cfg.FINGER_TIPS[1:], cfg.FINGER_PIPS[1:]):
        lm[pip][1] = 0.48
        lm[tip][1] = 0.50
    return lm


def _synthetic_point() -> np.ndarray:
    lm = _synthetic_fist().copy()
    # extend index finger upward (smaller y) well past its PIP
    lm[cfg.INDEX_PIP] = [0.5, 0.45, 0]
    lm[cfg.INDEX_TIP] = [0.5, 0.25, 0]
    lm[cfg.INDEX_MCP] = [0.5, 0.48, 0]
    return lm


def test_normalize_landmarks_centers_on_wrist():
    lm = _synthetic_fist()
    norm = normalize_landmarks(lm)
    assert np.allclose(norm[cfg.WRIST][:2], [0, 0], atol=1e-5)


def test_feature_vector_shape():
    lm = _synthetic_point()
    feat = build_feature_vector(lm)
    assert feat.shape == (21 * 2 + 5 + 5 + 1,)
    assert feat.dtype == np.float32


def test_rule_classifier_detects_point():
    lm = _synthetic_point()
    label, conf = classify_static_rule_based(lm)
    assert label == "point"
    assert 0.0 < conf <= 1.0


def test_rule_classifier_detects_fist():
    lm = _synthetic_fist()
    label, conf = classify_static_rule_based(lm)
    assert label == "fist"


def test_one_euro_filter_smooths_step_input():
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    y0 = f.filter(0.0, timestamp=0.0)
    y1 = f.filter(10.0, timestamp=1.0 / 30)
    assert y0 == 0.0
    assert 0 < y1 < 10.0  # smoothed, not an instant jump


def test_validation_requires_stable_frames():
    sm = GestureStateMachine(ValidationConfig(min_confidence=0.5, stable_frames_required=3, cooldown_seconds=1.0))
    assert sm.update("pinch", 0.9) is None
    assert sm.update("pinch", 0.9) is None
    event = sm.update("pinch", 0.9)
    assert event is not None
    assert event.gesture == "pinch"


def test_validation_enforces_cooldown():
    sm = GestureStateMachine(ValidationConfig(min_confidence=0.5, stable_frames_required=1, cooldown_seconds=100.0))
    first = sm.update("fist", 0.9)
    assert first is not None
    second = sm.update("fist", 0.9)
    assert second is None  # within cooldown, same gesture


def test_validation_rejects_low_confidence():
    sm = GestureStateMachine(ValidationConfig(min_confidence=0.8, stable_frames_required=1))
    assert sm.update("pinch", 0.5) is None


def test_action_executor_new_methods_dry_run():
    from src.actions import ActionExecutor
    from src.config import VolumeConfig
    
    executor = ActionExecutor(VolumeConfig(), dry_run=True)
    executor.volume_up()
    executor.volume_down()
    executor.cancel()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
