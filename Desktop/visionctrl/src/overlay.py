"""
Draws the real-time status HUD described in the proposal's UI section:
camera/hand/face status, estimated distance, detected gesture + confidence,
pointer status, volume, and current action — plus hand/face landmarks for
debugging.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import math
import cv2
import numpy as np

_GREEN = (80, 220, 100)
_WHITE = (240, 240, 240)
_YELLOW = (60, 220, 240)
_RED = (60, 60, 220)


@dataclass
class HUDState:
    hand_detected: bool = False
    face_detected: bool = False
    distance_cm: Optional[float] = None
    gesture: str = "none"
    confidence: float = 0.0
    pointer_active: bool = False
    volume_percent: Optional[float] = None
    current_action: str = "idle"
    fps: float = 0.0
    # Head-tilt telemetry & dwell indicator
    tilt_angle_deg: Optional[float] = None
    tilt_direction: Optional[str] = None
    tilt_threshold_deg: Optional[float] = None
    tilt_state: Optional[str] = None
    yaw_dwell_label: Optional[str] = None    # e.g. "Switching right...  1.2s / 2.0s"
    yaw_dwell_progress: Optional[float] = None  # 0.0 -> 1.0 while ARMED
    # Volume mode telemetry
    vol_mode_active: bool = False
    vol_mode_state: str = "OFF"
    vol_mode_dist: Optional[float] = None
    vol_mode_pct: Optional[float] = None


def draw_volume_visualization(
    frame: np.ndarray,
    thumb_px: Optional[Tuple[float, float]],
    index_px: Optional[Tuple[float, float]],
    distance: float = 0.0,
    volume_percent: float = 0.0,
) -> np.ndarray:
    """Draw index point, thumb point, line between them, and live distance/volume text."""
    if thumb_px is None or index_px is None:
        return frame

    pt_thumb = (int(thumb_px[0]), int(thumb_px[1]))
    pt_index = (int(index_px[0]), int(index_px[1]))

    # 1. Draw line between thumb and index (YELLOW)
    cv2.line(frame, pt_thumb, pt_index, (60, 220, 240), 2, cv2.LINE_AA)

    # 2. Draw endpoints: Thumb (GREEN), Index (CYAN / BLUE)
    cv2.circle(frame, pt_thumb, 6, (80, 220, 100), -1, cv2.LINE_AA)
    cv2.circle(frame, pt_index, 6, (255, 200, 50), -1, cv2.LINE_AA)

    # 3. Draw text above the midpoint
    mid_x = int((pt_thumb[0] + pt_index[0]) / 2.0)
    mid_y = int((pt_thumb[1] + pt_index[1]) / 2.0) - 12
    cv2.putText(
        frame, f"D:{distance:.2f} | {volume_percent:.0f}%",
        (mid_x, mid_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA
    )

    return frame


def draw_head_tilt_visualization(
    frame: np.ndarray,
    top_head_px: Optional[Tuple[float, float]],
    neck_px: Optional[Tuple[float, float]],
    neutral_v: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Draw top-of-head point, neck point, current head line, and neutral reference line."""
    if top_head_px is None or neck_px is None or top_head_px == (0.0, 0.0):
        return frame

    pt_top = (int(top_head_px[0]), int(top_head_px[1]))
    pt_neck = (int(neck_px[0]), int(neck_px[1]))

    # 1. Draw current head line (CYAN)
    cv2.line(frame, pt_neck, pt_top, (255, 255, 0), 2, cv2.LINE_AA)

    # 2. Draw neutral reference line (MAGENTA) originating at pt_neck if available
    if neutral_v is not None and (abs(neutral_v[0]) > 1e-3 or abs(neutral_v[1]) > 1e-3):
        length = math.hypot(pt_top[0] - pt_neck[0], pt_top[1] - pt_neck[1])
        ref_x = int(pt_neck[0] + neutral_v[0] * length)
        ref_y = int(pt_neck[1] + neutral_v[1] * length)
        cv2.line(frame, pt_neck, (ref_x, ref_y), (255, 0, 255), 2, cv2.LINE_AA)

    # 3. Draw key points: Top (GREEN), Neck (RED)
    cv2.circle(frame, pt_top, 5, (0, 255, 0), -1, cv2.LINE_AA)
    cv2.circle(frame, pt_neck, 5, (0, 0, 255), -1, cv2.LINE_AA)

    return frame


def draw_hud(frame: np.ndarray, state: HUDState) -> np.ndarray:
    h, w = frame.shape[:2]
    panel_w = 300
    # Panel height: standard lines + tilt lines + volume mode lines + dwell progress bar
    panel_h = 290
    if state.tilt_angle_deg is not None:
        panel_h += 30
    if state.vol_mode_active or state.vol_mode_state in ("PINCH_HOLD", "VOLUME_ACTIVE", "EXITED"):
        panel_h += 25

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (20, 20, 20), -1)
    frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

    lines = [
        (f"Camera: Active  FPS: {state.fps:.0f}", _WHITE),
        (f"Hand: {'Detected' if state.hand_detected else 'Not found'}",
         _GREEN if state.hand_detected else _RED),
        (f"Face: {'Detected' if state.face_detected else 'Not found'}",
         _GREEN if state.face_detected else _RED),
        (f"Distance: {state.distance_cm:.0f} cm" if state.distance_cm else "Distance: --", _WHITE),
        (f"Gesture: {state.gesture}", _YELLOW),
        (f"Confidence: {state.confidence * 100:.0f}%", _WHITE),
        (f"Pointer: {'Active' if state.pointer_active else 'Idle'}",
         _GREEN if state.pointer_active else _WHITE),
        (f"Volume: {state.volume_percent:.0f}%" if state.volume_percent is not None else "Volume: --", _WHITE),
        (f"Action: {state.current_action}", _YELLOW),
    ]

    if state.vol_mode_active or state.vol_mode_state in ("PINCH_HOLD", "VOLUME_ACTIVE", "EXITED"):
        vol_label = "ACTIVE" if state.vol_mode_active else state.vol_mode_state
        vol_col = _GREEN if state.vol_mode_active else _YELLOW
        lines.append((f"VOLUME MODE: {vol_label}", vol_col))

    if state.tilt_angle_deg is not None:
        sign = "+" if state.tilt_angle_deg >= 0 else ""
        tilt_color = _GREEN if (state.tilt_state and state.tilt_state != "IDLE") else _WHITE
        lines.append((f"HEAD ANGLE: {sign}{state.tilt_angle_deg:.1f} deg", tilt_color))
        if state.tilt_state:
            lines.append((f"TILT STATE: {state.tilt_state}", _YELLOW if state.tilt_state == "ARMED" else _WHITE))


    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (12, 26 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

    # ── Head-yaw dwell indicator (visible only while ARMED) ─────────────────
    _ORANGE_HUD = (30, 145, 255)   # BGR — distinct from gesture yellow
    _CYAN = (220, 200, 50)         # BGR for the fill bar
    if state.yaw_dwell_label is not None:
        label_y = 26 + len(lines) * 22
        cv2.putText(
            frame, state.yaw_dwell_label,
            (12, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, _ORANGE_HUD, 1, cv2.LINE_AA,
        )
    if state.yaw_dwell_progress is not None:
        progress = float(np.clip(state.yaw_dwell_progress, 0.0, 1.0))
        bar_y = panel_h - 10          # bottom of the HUD panel
        bar_x0, bar_x1 = 10, panel_w - 10
        bar_w = bar_x1 - bar_x0
        # Background track
        cv2.rectangle(frame, (bar_x0, bar_y - 6), (bar_x1, bar_y), (50, 50, 50), -1)
        # Filled progress
        fill_end = bar_x0 + int(bar_w * progress)
        if fill_end > bar_x0:
            cv2.rectangle(frame, (bar_x0, bar_y - 6), (fill_end, bar_y), _CYAN, -1)
        # Thin border
        cv2.rectangle(frame, (bar_x0, bar_y - 6), (bar_x1, bar_y), (100, 100, 100), 1)

    return frame



_ORANGE = (0, 165, 255)
_PURPLE = (240, 100, 200)

HAND_CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm/MCP connections
    (5, 9), (9, 13), (13, 17),
]


def draw_hand_landmarks(
    frame: np.ndarray,
    landmarks_px: np.ndarray,
    debug: bool = False,
    raw_dist: Optional[float] = None,
    vol_pct: Optional[float] = None,
) -> np.ndarray:
    # 1. Always draw all 21-landmark skeleton connections
    for start_idx, end_idx in HAND_CONNECTIONS:
        if start_idx < len(landmarks_px) and end_idx < len(landmarks_px):
            pt1 = (int(landmarks_px[start_idx][0]), int(landmarks_px[start_idx][1]))
            pt2 = (int(landmarks_px[end_idx][0]), int(landmarks_px[end_idx][1]))
            cv2.line(frame, pt1, pt2, _GREEN, 1, cv2.LINE_AA)

    if not debug:
        # Normal mode: skeleton lines + small dots on all 21 landmarks
        for (x, y) in landmarks_px:
            cv2.circle(frame, (int(x), int(y)), 3, _GREEN, -1)
        return frame

    # Debug / Calibration Mode: full detail

    # 2. Draw standard nodes (skip thumb tip & index tip — drawn specially below)
    for idx, (x, y) in enumerate(landmarks_px):
        if idx not in [4, 8]:
            cv2.circle(frame, (int(x), int(y)), 4, _GREEN, -1)

    # 3. Highlight landmarks 4 (thumb tip) and 8 (index tip)
    if len(landmarks_px) > 8:
        pt4 = (int(landmarks_px[4][0]), int(landmarks_px[4][1]))
        pt8 = (int(landmarks_px[8][0]), int(landmarks_px[8][1]))

        cv2.circle(frame, pt4, 7, _ORANGE, -1)
        cv2.circle(frame, pt4, 8, _WHITE, 1, cv2.LINE_AA)

        cv2.circle(frame, pt8, 7, _ORANGE, -1)
        cv2.circle(frame, pt8, 8, _WHITE, 1, cv2.LINE_AA)

        # 4. Draw dashed line between 4 and 8
        dist = np.linalg.norm(np.array(pt4) - np.array(pt8))
        if dist > 1e-3:
            gap = 8
            for i in range(0, int(dist), gap):
                r1 = i / dist
                r2 = min(i + gap / 2, dist) / dist
                p1 = (int((1 - r1) * pt4[0] + r1 * pt8[0]), int((1 - r1) * pt4[1] + r1 * pt8[1]))
                p2 = (int((1 - r2) * pt4[0] + r2 * pt8[0]), int((1 - r2) * pt4[1] + r2 * pt8[1]))
                cv2.line(frame, p1, p2, _PURPLE, 2, cv2.LINE_AA)

        # 5. Render distance/volume text near midpoint
        if raw_dist is not None and vol_pct is not None:
            mid_x = int((pt4[0] + pt8[0]) / 2)
            mid_y = int((pt4[1] + pt8[1]) / 2) - 10
            text = f"D: {raw_dist:.2f} ({vol_pct:.0f}%)"

            # Simple text background for readability
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(frame, (mid_x - 5, mid_y - th - 5), (mid_x + tw + 5, mid_y + 5), (20, 20, 20), -1)
            cv2.putText(frame, text, (mid_x, mid_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, _WHITE, 1, cv2.LINE_AA)

    return frame

