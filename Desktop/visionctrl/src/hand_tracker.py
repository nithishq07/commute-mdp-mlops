"""
Thin wrapper around MediaPipe's HandLandmarker (Tasks API) so the rest of
the pipeline depends on a small, stable interface (HandObservation)
instead of raw MediaPipe types.

NOTE ON MEDIAPIPE VERSIONS: recent MediaPipe releases removed the old
`mp.solutions.hands` API in favor of this Tasks API, which requires an
explicit model file (a .task bundle) rather than bundling weights inside
the pip package. Run `python tools/download_models.py` once after
installing requirements — it fetches hand_landmarker.task and
face_landmarker.task into models/.

Supports two running modes:
  "video" — for a live camera stream (main.py, collect_static_data.py,
            calibrate_distance.py). Requires monotonically increasing
            timestamps, handled internally via a frame counter.
  "image" — for one-off/independent images with no temporal relationship
            (tools/prepare_hagrid.py, batch dataset processing).
"""
import os
import time
from dataclasses import dataclass
from typing import List

import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.core.base_options import BaseOptions
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "mediapipe is required. Install with `pip install mediapipe`."
    ) from e

DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "models", "hand_landmarker.task"
)


@dataclass
class HandObservation:
    landmarks_norm: np.ndarray   # (21, 3) x,y,z in [0,1] image-normalized coords
    landmarks_px: np.ndarray     # (21, 2) pixel coords in the source frame
    handedness: str              # "Left" or "Right"
    detection_score: float
    frame_width: int
    frame_height: int


class HandTracker:
    def __init__(
        self,
        max_num_hands: int = 1,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.6,
        model_path: str = DEFAULT_MODEL_PATH,
        mode: str = "video",
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"MediaPipe hand model not found at '{model_path}'. "
                "Run `python tools/download_models.py` first."
            )
        self.mode = mode
        running_mode = (
            mp_vision.RunningMode.VIDEO if mode == "video" else mp_vision.RunningMode.IMAGE
        )
        options = mp_vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path, delegate=BaseOptions.Delegate.CPU),
            running_mode=running_mode,
            num_hands=max_num_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._start_time_ms = time.monotonic() * 1000

    def _next_timestamp_ms(self) -> int:
        return int(time.monotonic() * 1000 - self._start_time_ms)

    def process(self, frame_bgr: np.ndarray) -> List[HandObservation]:
        """
        Args:
            frame_bgr: HxWx3 BGR frame straight from OpenCV VideoCapture.
        Returns:
            List of HandObservation, one per detected hand (empty if none).
        """
        h, w = frame_bgr.shape[:2]
        frame_rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        if self.mode == "video":
            result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())
        else:
            result = self._landmarker.detect(mp_image)

        observations: List[HandObservation] = []
        if not result.hand_landmarks:
            return observations

        for hand_landmarks, handedness in zip(result.hand_landmarks, result.handedness):
            norm = np.array(
                [[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32
            )
            px = np.array(
                [[lm.x * w, lm.y * h] for lm in hand_landmarks], dtype=np.float32
            )
            label = handedness[0].category_name if handedness else "Unknown"
            score = handedness[0].score if handedness else 1.0
            observations.append(
                HandObservation(
                    landmarks_norm=norm,
                    landmarks_px=px,
                    handedness=label,
                    detection_score=float(score),
                    frame_width=w,
                    frame_height=h,
                )
            )
        return observations

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
