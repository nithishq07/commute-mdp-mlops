"""
Maps the index-fingertip position to screen coordinates and drives the
OS cursor. Two things make this feel usable rather than "a laggy demo":

1. Active-region cropping: the full screen maps to a sub-rectangle of the
   camera frame (see PointerConfig.active_region) so the user doesn’t have
   to physically reach the frame edges to hit screen corners.
2. One Euro filtering + distance-aware sensitivity scaling, so pointer
   behavior adapts to how far the user is standing from the camera.
3. Detection-gap handling: when hand tracking is lost and then resumes,
   the filter is reset so the pointer snaps cleanly to the new position
   instead of rubber-banding from a stale state.
"""
import time
from typing import Optional, Tuple

from src.config import PointerConfig
from src.filters import PointerSmoother

# Maximum consecutive frames without detection before we reset the filter.
_MAX_GAP_FRAMES = 3


class PointerController:
    def __init__(self, pointer_cfg: PointerConfig, dry_run: bool = False):
        self.cfg = pointer_cfg
        self.dry_run = dry_run
        self._smoother = PointerSmoother(
            pointer_cfg.min_cutoff, pointer_cfg.beta, pointer_cfg.d_cutoff
        )
        self._pyautogui = None
        self._gap_frames = 0          # consecutive frames with no move_to call
        self._last_screen_pos = None  # last (x, y) we moved to
        if not dry_run:
            import pyautogui
            pyautogui.FAILSAFE = False
            pyautogui.PAUSE = 0  # zero delay between pyautogui calls
            self._pyautogui = pyautogui

    def frame_to_screen(self, x_norm: float, y_norm: float) -> Tuple[float, float]:
        x0, y0, x1, y1 = self.cfg.active_region
        # Clamp into the active region, then rescale [x0,x1]x[y0,y1] -> [0,1]x[0,1]
        cx = min(max(x_norm, x0), x1)
        cy = min(max(y_norm, y0), y1)
        u = (cx - x0) / (x1 - x0)
        v = (cy - y0) / (y1 - y0)
        screen_w, screen_h = self.cfg.screen_size
        return u * screen_w, v * screen_h

    def tick_no_hand(self):
        """Call once per frame when no hand is detected, so we know
        how long the gap has been."""
        self._gap_frames += 1

    def move_to(
        self, x_norm: float, y_norm: float, sensitivity: float = 1.0
    ) -> Tuple[float, float]:
        """
        Args:
            x_norm, y_norm: index fingertip position, normalized [0,1] in
                the camera frame.
            sensitivity: distance-aware multiplier from FaceDistanceTracker.
                Applied around the screen center so sensitivity changes
                don't cause a jump.
        Returns:
            The (x, y) screen coordinates the cursor was moved to.
        """
        # If we had a gap in detection, reset the filter so we don't
        # rubber-band from a stale position.
        if self._gap_frames >= _MAX_GAP_FRAMES:
            self._smoother.reset()
        self._gap_frames = 0

        raw_x, raw_y = self.frame_to_screen(x_norm, y_norm)
        screen_w, screen_h = self.cfg.screen_size
        cx, cy = screen_w / 2, screen_h / 2
        scaled_x = cx + (raw_x - cx) * sensitivity
        scaled_y = cy + (raw_y - cy) * sensitivity

        smooth_x, smooth_y = self._smoother.smooth(scaled_x, scaled_y)
        smooth_x = min(max(smooth_x, 0), screen_w - 1)
        smooth_y = min(max(smooth_y, 0), screen_h - 1)

        self._last_screen_pos = (smooth_x, smooth_y)

        if not self.dry_run and self._pyautogui is not None:
            try:
                self._pyautogui.moveTo(int(smooth_x), int(smooth_y), _pause=False)
            except Exception:
                pass
        return smooth_x, smooth_y

    def click(self, button: str = "left"):
        if not self.dry_run and self._pyautogui is not None:
            self._pyautogui.click(button=button)

    def reset(self):
        self._smoother.reset()
        self._gap_frames = 0
