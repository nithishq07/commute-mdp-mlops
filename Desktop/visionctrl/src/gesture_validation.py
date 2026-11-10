"""
Temporal validation and gesture state machine.

This is the piece the proposal calls out explicitly as differentiating a
robust system from "a basic gesture-controlled mouse": a gesture must be
(a) above a confidence threshold, (b) stable for N consecutive frames, and
(c) outside a post-action cooldown window before it's allowed to fire an
action. Without this, MLP jitter across adjacent frames (e.g. "point" vs
"neutral" flickering) causes rapid-fire spurious clicks.
"""
import time
from dataclasses import dataclass
from typing import Optional

from src.config import ValidationConfig


@dataclass
class ValidatedEvent:
    gesture: str
    confidence: float
    triggered_at: float


class GestureStateMachine:
    def __init__(self, validation_cfg: ValidationConfig):
        self.cfg = validation_cfg
        self._current_candidate: Optional[str] = None
        self._candidate_streak: int = 0
        self._last_fired_gesture: Optional[str] = None
        self._last_fired_time: float = 0.0

    def update(self, gesture: str, confidence: float) -> Optional[ValidatedEvent]:
        """
        Feed one frame's raw classification result in. Returns a
        ValidatedEvent only on the frame where a *new* stable gesture
        crosses the stability threshold and clears cooldown — i.e. this
        fires once per gesture "activation", not once per frame while held.
        """
        now = time.monotonic()

        if confidence < self.cfg.min_confidence:
            self._reset_candidate()
            return None

        if gesture == self._current_candidate:
            self._candidate_streak += 1
        else:
            self._current_candidate = gesture
            self._candidate_streak = 1

        if self._candidate_streak < self.cfg.stable_frames_required:
            return None

        # Stable. Only actually fire if this isn't a repeat of the last
        # fired gesture within the cooldown window (prevents holding a
        # pose from spamming the action every frame).
        same_as_last = gesture == self._last_fired_gesture
        within_cooldown = (now - self._last_fired_time) < self.cfg.cooldown_seconds
        if same_as_last and within_cooldown:
            return None

        self._last_fired_gesture = gesture
        self._last_fired_time = now
        return ValidatedEvent(gesture=gesture, confidence=confidence, triggered_at=now)

    def _reset_candidate(self):
        self._current_candidate = None
        self._candidate_streak = 0

    def is_continuous_gesture_active(self, gesture: str) -> bool:
        """
        For continuous actions (pointer movement while 'point' is held,
        scrolling while 'two_finger' is held) we want "is this gesture
        currently stable", independent of the fire-once cooldown logic
        above. Use this instead of `update()`'s return value for those.
        """
        return (
            self._current_candidate == gesture
            and self._candidate_streak >= self.cfg.stable_frames_required
        )
