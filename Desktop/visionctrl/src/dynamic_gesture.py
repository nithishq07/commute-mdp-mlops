"""
Dynamic gesture recognition over a sliding window of frames.

Maintains a fixed-length deque of per-frame feature vectors and, once full,
runs the GRU on the whole window. A lightweight motion-based pre-filter
(net wrist displacement across the window) avoids running the GRU on
every single frame when the hand is essentially static — cheap to compute,
meaningful latency/CPU savings on modest hardware.

Sliding-window post-trigger strategy
──────────────────────────────────────
Previously the buffer was fully wiped after every trigger, creating a
~1-second blind spot (30 frames at 30 fps) before any new dynamic gesture
could fire. Now only the oldest STRIDE_FRAMES entries are discarded, so
the next classification window is ready after just STRIDE_FRAMES new
frames instead of a full seq_len cycle. A cooldown guard (_frames_since_trigger)
blocks re-classification during the stride period to prevent double-firing
from the same motion.
"""
import os
from collections import deque
from typing import Optional, Tuple

import numpy as np

from src import config as cfg
from src.features import build_feature_vector, normalize_landmarks

try:
    import torch
    import torch.nn.functional as F
    from src.models import DynamicGestureGRU
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

MOTION_TRIGGER_THRESHOLD = 0.25  # cumulative normalized wrist displacement to bother running GRU
STRIDE_FRAMES = 5                # frames to discard from the front of the buffer after a trigger


class DynamicGestureRecognizer:
    def __init__(
        self,
        model_dir: str = "models",
        seq_len: int = 30,
        device: str = "cpu",
    ):
        self.classes = cfg.DYNAMIC_GESTURES
        self.seq_len = seq_len
        self.device = device
        self._buffer: deque = deque(maxlen=seq_len)
        self._wrist_positions: deque = deque(maxlen=seq_len)
        self._frames_since_trigger: int = 0  # counts up each push; blocks re-fire during stride
        self._model = None

        checkpoint_path = os.path.join(model_dir, "dynamic_gesture_gru.pt")
        if _TORCH_AVAILABLE and os.path.exists(checkpoint_path):
            try:
                self._model = DynamicGestureGRU(num_classes=len(self.classes))
                state = torch.load(checkpoint_path, map_location=device)
                self._model.load_state_dict(state)
                self._model.to(device).eval()
            except Exception as e:
                print(f"[Warning] Could not load dynamic gesture checkpoint ({checkpoint_path}): {e}")
                self._model = None

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def push_frame(self, landmarks_raw: np.ndarray, feat: Optional[np.ndarray] = None) -> None:
        if feat is None:
            feat = build_feature_vector(landmarks_raw)
        self._buffer.append(feat)
        # Use raw landmarks_raw so the wrist position actually changes as the hand moves.
        wrist_xy = landmarks_raw[cfg.WRIST][:2]
        self._wrist_positions.append(wrist_xy)
        # Increment the cooldown counter every frame (reset to 0 in try_classify on trigger).
        if self._frames_since_trigger < STRIDE_FRAMES:
            self._frames_since_trigger += 1

    def _motion_magnitude(self) -> float:
        if len(self._wrist_positions) < 2:
            return 0.0
        pts = np.array(self._wrist_positions)
        deltas = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        return float(deltas.sum())

    def try_classify(self) -> Optional[Tuple[str, float]]:
        """
        Returns (gesture_label, confidence) if the buffer is full, motion
        exceeds threshold, a trained model is available, and the per-trigger
        cooldown (STRIDE_FRAMES) has elapsed since the last fire.
        Returns None otherwise — callers should treat None as "no dynamic
        gesture detected".

        Post-trigger behaviour (sliding window):
          Instead of wiping all 30 frames, only the oldest STRIDE_FRAMES
          entries are removed from both deques.  The next trigger is therefore
          available after just STRIDE_FRAMES new push_frame() calls (~167 ms
          at 30 fps) rather than a full seq_len cycle (~1 s).
        """
        if self._model is None or len(self._buffer) < self.seq_len:
            return None
        # Block re-classification during the stride cooldown window.
        if self._frames_since_trigger < STRIDE_FRAMES:
            return None
        if self._motion_magnitude() < MOTION_TRIGGER_THRESHOLD:
            return None

        seq = np.stack(self._buffer, axis=0)  # (seq_len, feature_dim)
        with torch.inference_mode():
            x = torch.from_numpy(seq).unsqueeze(0).to(self.device)  # (1, seq_len, feat)
            logits = self._model(x)
            probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        idx = int(np.argmax(probs))
        result = (self.classes[idx], float(probs[idx]))

        # Sliding-window stride: drop the oldest STRIDE_FRAMES entries instead
        # of wiping everything, so the buffer is immediately useful again.
        for _ in range(STRIDE_FRAMES):
            if self._buffer:
                self._buffer.popleft()
            if self._wrist_positions:
                self._wrist_positions.popleft()
        self._frames_since_trigger = 0  # restart cooldown countdown
        return result

    def reset(self):
        self._buffer.clear()
        self._wrist_positions.clear()
        self._frames_since_trigger = STRIDE_FRAMES  # allow immediate re-trigger after external reset
