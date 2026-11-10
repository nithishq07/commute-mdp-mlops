"""
Face detection, distance-to-camera estimation, and head-pose estimation,
built on MediaPipe's FaceLandmarker (Tasks API — see hand_tracker.py's
module docstring for why this replaced the older `mp.solutions.face_mesh`).

Distance estimation uses the standard pinhole camera relationship:
    D = (f * W) / w
where W is the real-world face width (calibrated per-user is best, but a
population-average default is provided) and w is the observed face width
in pixels. Focal length f must be calibrated per-camera (see
tools/calibrate_distance.py) for numbers to be meaningfully accurate —
the default is a reasonable webcam ballpark, not a substitute for
calibration.

Head pose uses OpenCV's solvePnP against a canonical 3D face model and a
subset of the face mesh's 468 canonical landmarks, giving yaw/pitch/roll
in degrees.
"""
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
except ImportError as e:  # pragma: no cover
    raise ImportError("mediapipe is required.") from e

from src import config as cfg

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "models", "face_landmarker.task"
)

# Canonical face-mesh landmark indices (same topology as the legacy
# solutions.face_mesh 468-point model) used for face-width measurement
# and the solvePnP 6-point head-pose model.
_LEFT_FACE_EDGE = 234
_RIGHT_FACE_EDGE = 454
_NOSE_TIP = 1
_CHIN = 152
_LEFT_EYE_OUTER = 33
_RIGHT_EYE_OUTER = 263
_LEFT_MOUTH = 61
_RIGHT_MOUTH = 291
_TOP_OF_HEAD = 10  # Superior landmark on top of forehead/face mesh

# Generic 3D face model (mm) — approximate anthropometric averages, good
# enough for coarse yaw/pitch/roll, not for metric face measurement.
_MODEL_3D_POINTS = np.array([
    [0.0, 0.0, 0.0],          # nose tip
    [0.0, -63.6, -12.5],      # chin
    [-43.3, 32.7, -26.0],     # left eye outer corner
    [43.3, 32.7, -26.0],      # right eye outer corner
    [-28.9, -28.9, -24.1],    # left mouth corner
    [28.9, -28.9, -24.1],     # right mouth corner
], dtype=np.float64)


@dataclass
class FaceObservation:
    face_width_px: float
    landmarks_px: np.ndarray  # subset used for PnP, (6, 2)
    distance_cm: float
    top_head_px: Tuple[float, float] = (0.0, 0.0)
    neck_px: Tuple[float, float] = (0.0, 0.0)



@dataclass
class HeadPose:
    yaw_deg: float
    pitch_deg: float
    roll_deg: float


class FaceDistanceTracker:
    def __init__(
        self,
        distance_cfg: cfg.DistanceConfig,
        model_path: str = DEFAULT_MODEL_PATH,
        mode: str = "video",
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"MediaPipe face model not found at '{model_path}'. "
                "Run `python tools/download_models.py` first."
            )
        self.cfg = distance_cfg
        self.mode = mode
        running_mode = (
            mp_vision.RunningMode.VIDEO if mode == "video" else mp_vision.RunningMode.IMAGE
        )
        options = mp_vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path, delegate=BaseOptions.Delegate.CPU),
            running_mode=running_mode,
            num_faces=1,
            min_face_detection_confidence=0.6,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._start_time_ms = time.monotonic() * 1000

    def _next_timestamp_ms(self) -> int:
        return int(time.monotonic() * 1000 - self._start_time_ms)

    def process(self, frame_bgr: np.ndarray) -> Optional[FaceObservation]:
        h, w = frame_bgr.shape[:2]
        frame_rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        if self.mode == "video":
            result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())
        else:
            result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None

        lm = result.face_landmarks[0]
        left = np.array([lm[_LEFT_FACE_EDGE].x * w, lm[_LEFT_FACE_EDGE].y * h])
        right = np.array([lm[_RIGHT_FACE_EDGE].x * w, lm[_RIGHT_FACE_EDGE].y * h])
        face_width_px = float(np.linalg.norm(right - left))

        distance_cm = self._estimate_distance(face_width_px)

        pts_2d = np.array([
            [lm[_NOSE_TIP].x * w, lm[_NOSE_TIP].y * h],
            [lm[_CHIN].x * w, lm[_CHIN].y * h],
            [lm[_LEFT_EYE_OUTER].x * w, lm[_LEFT_EYE_OUTER].y * h],
            [lm[_RIGHT_EYE_OUTER].x * w, lm[_RIGHT_EYE_OUTER].y * h],
            [lm[_LEFT_MOUTH].x * w, lm[_LEFT_MOUTH].y * h],
            [lm[_RIGHT_MOUTH].x * w, lm[_RIGHT_MOUTH].y * h],
        ], dtype=np.float64)

        top_head_px = (float(lm[_TOP_OF_HEAD].x * w), float(lm[_TOP_OF_HEAD].y * h))
        neck_px = (float(lm[_CHIN].x * w), float(lm[_CHIN].y * h))

        return FaceObservation(
            face_width_px=face_width_px,
            landmarks_px=pts_2d,
            distance_cm=distance_cm,
            top_head_px=top_head_px,
            neck_px=neck_px,
        )

    def _estimate_distance(self, face_width_px: float) -> float:
        if face_width_px < 1e-3:
            return -1.0
        return (self.cfg.focal_length_px * self.cfg.known_face_width_cm) / face_width_px

    def sensitivity_multiplier(self, distance_cm: float) -> float:
        """Maps estimated distance to pointer-sensitivity scaling — the
        distance-aware interaction described in the proposal (close =
        precise/low-sensitivity, far = coarse/high-sensitivity)."""
        if distance_cm < 0:
            return self.cfg.sensitivity_normal
        if distance_cm < self.cfg.near_threshold_cm:
            return self.cfg.sensitivity_near
        if distance_cm > self.cfg.far_threshold_cm:
            return self.cfg.sensitivity_far
        return self.cfg.sensitivity_normal

    def close(self):
        self._landmarker.close()


def estimate_head_pose(
    face_obs: FaceObservation, frame_width: int, frame_height: int
) -> Optional[HeadPose]:
    """Runs solvePnP against the 6-point canonical model. Returns None if
    the pose is degenerate (rare, e.g. extreme profile with points nearly
    colinear in projection)."""
    focal_length = frame_width  # rough approximation; replace with calibrated intrinsics for production
    center = (frame_width / 2, frame_height / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1],
    ], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1))  # assume no lens distortion; calibrate if precision matters

    success, rotation_vec, _ = cv2.solvePnP(
        _MODEL_3D_POINTS, face_obs.landmarks_px, camera_matrix, dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return None

    rotation_mat, _ = cv2.Rodrigues(rotation_vec)
    pose_mat = cv2.hconcat((rotation_mat, np.zeros((3, 1))))
    _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
    pitch, yaw, roll = [float(a[0]) for a in euler_angles]
    return HeadPose(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)


def classify_head_gesture(pose_history: list) -> Optional[Tuple[str, float]]:
    """
    Very simple threshold + direction-reversal heuristic over a short
    history of HeadPose samples to detect nod / shake / tilt / look.
    A learned model (small MLP/GRU over pose angles) is a natural upgrade
    once you have labeled head-pose sequences, mirroring the hand pipeline.
    """
    if len(pose_history) < 8:
        return None

    yaws = np.array([p.yaw_deg for p in pose_history])
    pitches = np.array([p.pitch_deg for p in pose_history])
    rolls = np.array([p.roll_deg for p in pose_history])

    yaw_range = yaws.max() - yaws.min()
    pitch_range = pitches.max() - pitches.min()

    if pitch_range > 15 and _has_reversal(pitches):
        return "nod", min(1.0, pitch_range / 30)
    if yaw_range > 15 and _has_reversal(yaws):
        return "shake", min(1.0, yaw_range / 30)
    if rolls[-1] - rolls[0] > 12:
        return "tilt_right", 0.7
    if rolls[-1] - rolls[0] < -12:
        return "tilt_left", 0.7
    if pitches[-1] - pitches[0] > 12:
        return "look_down", 0.7
    if pitches[-1] - pitches[0] < -12:
        return "look_up", 0.7
    return None


def _has_reversal(series: np.ndarray) -> bool:
    """True if the signal changes direction at least once — distinguishes
    an oscillating nod/shake from a single continuous head turn."""
    diffs = np.diff(series)
    signs = np.sign(diffs)
    signs = signs[signs != 0]
    return bool(len(signs) > 1 and np.any(np.diff(signs) != 0))
