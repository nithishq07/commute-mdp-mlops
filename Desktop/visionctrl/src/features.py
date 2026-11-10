"""
Turns raw (21,3) landmark arrays into a normalized, scale/translation
invariant feature vector.

Design choice: normalize relative to the wrist and the middle-finger-MCP
distance (a stable "palm size" reference) rather than absolute pixel
coordinates. This is what lets the classifier generalize across users,
hand sizes, and distance-from-camera without retraining.
"""
import numpy as np

from src import config as cfg


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """
    Args:
        landmarks: (21, 3) array, MediaPipe normalized image coords.
    Returns:
        (21, 3) array translated so wrist = origin, scaled so palm size = 1.
    """
    origin = landmarks[cfg.WRIST].copy()
    centered = landmarks - origin

    palm_ref = np.linalg.norm(centered[cfg.MIDDLE_MCP][:2])
    scale = palm_ref if palm_ref > 1e-6 else 1.0
    return centered / scale


def fingertip_pip_distances(landmarks_norm: np.ndarray) -> np.ndarray:
    """Distance of each fingertip from its PIP joint — the core 'is finger
    extended' signal used by both the rule-based classifier and as MLP
    input features."""
    tips = landmarks_norm[cfg.FINGER_TIPS][:, :2]
    pips = landmarks_norm[cfg.FINGER_PIPS][:, :2]
    return np.linalg.norm(tips - pips, axis=1)


def finger_extension_flags(landmarks_norm: np.ndarray) -> np.ndarray:
    """
    Boolean-ish (0/1) vector: is each of the 5 fingers extended?
    Thumb uses x-displacement from MCP (works for a roughly-frontal hand);
    the other four use tip-above-pip in normalized y (image y grows downward,
    so 'extended' means tip.y < pip.y after wrist-relative flip handled by
    normalize_landmarks giving consistent sign).
    """
    flags = np.zeros(5, dtype=np.float32)

    thumb_tip = landmarks_norm[cfg.THUMB_TIP][:2]
    thumb_mcp = landmarks_norm[cfg.THUMB_MCP][:2]
    wrist = landmarks_norm[cfg.WRIST][:2]
    flags[0] = float(np.linalg.norm(thumb_tip - wrist) > np.linalg.norm(thumb_mcp - wrist) * 1.3)

    for i, (tip_idx, pip_idx) in enumerate(
        zip(cfg.FINGER_TIPS[1:], cfg.FINGER_PIPS[1:]), start=1
    ):
        tip_y = landmarks_norm[tip_idx][1]
        pip_y = landmarks_norm[pip_idx][1]
        flags[i] = float(tip_y < pip_y)  # tip higher (smaller y) than pip -> extended
    return flags


def pinch_distance(landmarks_norm: np.ndarray) -> float:
    thumb_tip = landmarks_norm[cfg.THUMB_TIP][:2]
    index_tip = landmarks_norm[cfg.INDEX_TIP][:2]
    return float(np.linalg.norm(thumb_tip - index_tip))


def build_feature_vector(landmarks_raw: np.ndarray) -> np.ndarray:
    """
    Full feature vector consumed by the static-gesture MLP.
    Composition (33-d):
      - 21*2 = 42 normalized x,y landmark coords          -> actually flattened below
      - 5 finger extension flags
      - 5 fingertip-pip distances
      - 1 pinch distance
    We flatten landmarks to keep spatial info the geometric rules can't
    capture (e.g. distinguishing 'peace' from 'two_finger' by finger spread).
    """
    norm = normalize_landmarks(landmarks_raw)
    flat_xy = norm[:, :2].flatten()  # 42
    ext = finger_extension_flags(norm)  # 5
    tip_pip = fingertip_pip_distances(norm)  # 5
    pinch = np.array([pinch_distance(norm)], dtype=np.float32)  # 1
    return np.concatenate([flat_xy, ext, tip_pip, pinch]).astype(np.float32)  # 53-d


FEATURE_VECTOR_SIZE = 21 * 2 + 5 + 5 + 1  # 53
