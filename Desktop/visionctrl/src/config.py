"""
Central configuration for VisionCtrl.

Keeping every tunable in one place makes the system calibratable per-user
and per-camera without touching pipeline logic.
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple

# ---------------------------------------------------------------------------
# MediaPipe hand landmark indices (21-point model)
# ---------------------------------------------------------------------------
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGER_TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
FINGER_PIPS = [THUMB_IP, INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP]
FINGER_MCPS = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]


# ---------------------------------------------------------------------------
# Gesture vocabulary (must match your 24-action VisionCtrl spec:
# 10 static, 8 dynamic, 6 head-pose)
# ---------------------------------------------------------------------------
STATIC_GESTURES = [
    "neutral",       # open hand / resting — no-op, resets state machine
    "point",         # index finger extended -> pointer control
    "pinch",         # thumb+index touching -> click
    "fist",          # closed fist -> select/confirm/open
    "open_palm",     # all fingers extended -> open selected (Cmd+O)
    "two_finger",    # index+middle extended -> scroll mode
    "peace",         # index+middle in V -> reserved
    "thumbs_up",     # reserved
    "ok_sign",       # reserved / confirm alt
    "rock_sign",     # reserved
    "thumbs_down",   # thumb pointing down -> close window (Cmd+W)
    "finger_cross",  # crossed index+middle -> quit app (Cmd+Q, hold-confirmed)
]

DYNAMIC_GESTURES = [
    "swipe_left",
    "swipe_right",
    "swipe_up",
    "swipe_down",
    "wave",
    "circle_cw",
    "circle_ccw",
    "push",
]

HEAD_POSE_GESTURES = [
    "nod",
    "shake",
    "tilt_left",
    "tilt_right",
    "look_up",
    "look_down",
]

ALL_GESTURES = STATIC_GESTURES + DYNAMIC_GESTURES + HEAD_POSE_GESTURES


# ---------------------------------------------------------------------------
# Gesture -> action mapping
# ---------------------------------------------------------------------------
GESTURE_ACTION_MAP = {
    "point": "move_pointer",
    "fist": "select",
    "open_palm": "open_application",
    "thumbs_down": "close_window",
    "finger_cross": "quit_app",
    "pinch_thumb_index": "volume_control",
    "pinch_thumb_middle": "drag_select",
}

# Duration a destructive gesture must be held before firing (wall-clock seconds)
QUIT_HOLD_FRAMES: int = 20  # Legacy frame threshold
QUIT_HOLD_SECONDS: float = 2.0
VOLUME_HOLD_SECONDS: float = 2.0


@dataclass
class ValidationConfig:
    """Temporal validation to suppress single-frame noise / accidental fires."""
    min_confidence: float = 0.70       # lower = easier to trigger gestures
    stable_frames_required: int = 3    # ~100ms at 30fps — faster response
    cooldown_seconds: float = 0.8      # prevent double-firing
    dynamic_window_frames: int = 30    # sequence length fed to GRU


@dataclass
class PointerConfig:
    """One Euro Filter params — tuned for hand-jitter vs. responsiveness."""
    min_cutoff: float = 0.3   # lower = smoother (less jitter on slow moves)
    beta: float = 0.7         # higher = faster catch-up on fast moves (less latency)
    d_cutoff: float = 1.0
    screen_size: Tuple[int, int] = (1920, 1080)
    # Active region within the camera frame that maps to the full screen.
    active_region: Tuple[float, float, float, float] = (0.1, 0.1, 0.9, 0.9)


@dataclass
class DistanceConfig:
    """Pinhole camera model distance estimation, calibrated per device."""
    known_face_width_cm: float = 14.0
    focal_length_px: float = 600.0  # run calibration.py to set this properly
    near_threshold_cm: float = 45.0
    far_threshold_cm: float = 120.0
    # Pointer sensitivity multiplier at near / normal / far distance bands
    sensitivity_near: float = 0.6
    sensitivity_normal: float = 1.0
    sensitivity_far: float = 1.5


@dataclass
class VolumeConfig:
    min_volume_dist: float = 0.30  # default palm-normalized distance (minimum 0% volume)
    max_volume_dist: float = 1.20  # default palm-normalized distance (maximum 100% volume)
    calibration_frames: int = 30   # frames to average per anchor during calibration
    min_range: float = 0.15        # minimum required (max_dist - min_dist) separation
    hold_seconds: float = 2.0      # 2-second wall-clock hold to enter volume mode
    smoothing_alpha: float = 0.3   # distance smoothing parameter
    pinch_threshold: float = 0.45  # normalized 3D landmark distance for pinch detection



@dataclass
class HeadYawConfig:
    """Calibrated 2D Geometric Head-Tilt Angle System for macOS Spaces switching.

    Calibration captures three anchor head tilt vectors/angles (NEUTRAL,
    RIGHT_EXTREME, LEFT_EXTREME) derived from facial landmark geometry (top of head
    #10 to chin #152). All runtime tilt angles are measured in signed degrees.
    """
    # --- calibration quality gate ---
    min_extreme_deg: float = 10.0   # |EXTREME - NEUTRAL| angle must exceed this; else re-prompt
    calibration_frames: int = 30    # frames to average per anchor point
    outlier_mad_factor: float = 1.5 # discard samples > factor * MAD from median

    # --- tilt gate & hysteresis ---
    threshold_margin_deg: float = 0.0  # margin in degrees beyond calibrated threshold
    smoothing_alpha: float = 0.3       # exponential smoothing parameter for tilt angle

    # --- dwell gate ---
    dwell_seconds: float = 2.0      # hold required before the Spaces action fires

    # --- post-fire cooldown ---
    cooldown_seconds: float = 1.5   # minimum gap between successive fires

    # --- distance gate ---
    min_distance_cm: Optional[float] = None  # set at runtime from DistanceConfig.near_threshold_cm
    max_distance_cm: Optional[float] = None  # set at runtime from DistanceConfig.far_threshold_cm



@dataclass
class AppConfig:

    camera_index: int = 0  # MacBook Air Camera is always [0] in AVFoundation
    frame_width: int = 480
    frame_height: int = 360
    target_fps: int = 30
    max_num_hands: int = 1
    detection_confidence: float = 0.5   
    tracking_confidence: float = 0.3
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    pointer: PointerConfig = field(default_factory=PointerConfig)
    distance: DistanceConfig = field(default_factory=DistanceConfig)
    volume: VolumeConfig = field(default_factory=VolumeConfig)
    head_yaw: HeadYawConfig = field(default_factory=HeadYawConfig)
    model_dir: str = "models"
    enable_dynamic_gestures: bool = True
    enable_head_pose: bool = True
    dry_run: bool = False  # if True, never actually calls pyautogui — logs only
