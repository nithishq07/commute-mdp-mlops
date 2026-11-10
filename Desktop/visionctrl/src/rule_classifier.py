"""
Geometric rule-based static gesture classifier.

This exists as a zero-training-data fallback / sanity baseline: the MLP
(gesture_classifier.py) needs a labeled dataset you collect and train on
Colab, but this lets the whole pipeline run and be demoed before that
dataset exists. In production, prefer the MLP once trained — these hand
rules don't generalize as well across users.
"""
from typing import Tuple

import numpy as np

from src import config as cfg
from src.features import finger_extension_flags, normalize_landmarks, pinch_distance

PINCH_THRESHOLD = 0.35  # in palm-size-normalized units, tune via calibration


def classify_static_rule_based(landmarks_raw: np.ndarray) -> Tuple[str, float]:
    """
    Returns (gesture_label, confidence). Confidence here is a heuristic
    "how clearly does this match the pattern" score, not a calibrated
    probability — kept in [0,1] to interoperate with the same validation
    logic used for the MLP's softmax output.
    """
    norm = normalize_landmarks(landmarks_raw)
    ext = finger_extension_flags(norm)  # [thumb, index, middle, ring, pinky]
    thumb, index, middle, ring, pinky = ext

    pinch = pinch_distance(norm)
    if pinch < PINCH_THRESHOLD:
        confidence = 1.0 - (pinch / PINCH_THRESHOLD)
        return "pinch", float(np.clip(confidence, 0.6, 0.99))

    num_extended = int(ext.sum())

    if num_extended == 0:
        return "fist", 0.9
    if num_extended >= 4 and index and middle and ring and pinky:
        return "open_palm", 0.9
    if index and not middle and not ring and not pinky:
        return "point", 0.85
    if index and middle and not ring and not pinky:
        # Distinguish 'two_finger' (fingers together, for scroll) from
        # 'peace' (fingers spread in a V) via tip separation.
        index_tip = norm[cfg.INDEX_TIP][:2]
        middle_tip = norm[cfg.MIDDLE_TIP][:2]
        spread = float(np.linalg.norm(index_tip - middle_tip))
        if spread > 0.35:
            return "peace", 0.75
        return "two_finger", 0.8
    if thumb and not index and not middle and not ring and not pinky:
        # Distinguish thumbs_up (tip above wrist) from thumbs_down (tip below wrist).
        # In normalized coords, y increases downward, so tip_y > wrist_y means down.
        thumb_tip_y = norm[cfg.THUMB_TIP][1]
        wrist_y = norm[cfg.WRIST][1]
        if thumb_tip_y > wrist_y + 0.05:
            return "thumbs_down", 0.78
        return "thumbs_up", 0.75

    if index and middle and not ring and not pinky:
        index_tip = norm[cfg.INDEX_TIP][:2]
        middle_tip = norm[cfg.MIDDLE_TIP][:2]
        index_mid = norm[cfg.INDEX_MCP][:2]
        middle_mid = norm[cfg.MIDDLE_MCP][:2]
        spread = float(np.linalg.norm(index_tip - middle_tip))
        # finger_cross: tips are closer than their MCPs (fingers actually crossed)
        base_spread = float(np.linalg.norm(index_mid - middle_mid))
        if spread < base_spread * 0.6:
            return "finger_cross", 0.75
        if spread > 0.35:
            return "peace", 0.75
        return "two_finger", 0.8

    return "neutral", 0.5
