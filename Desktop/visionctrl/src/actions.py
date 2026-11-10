"""
Executes the non-pointer computer actions: click, scroll, volume, media
control, drag-and-drop, app-open confirm. Kept separate from
pointer_control.py because these are discrete/event-driven rather than
continuous, and separately from gesture_validation.py because *what* an
action does shouldn't know *when* it's allowed to fire.

All OS calls are gated behind `dry_run` so the pipeline is safely testable
without a display/audio device (e.g. in CI or this sandbox).
"""
import platform
from typing import Optional

from src.config import VolumeConfig


class ActionExecutor:
    def __init__(self, volume_cfg: VolumeConfig, dry_run: bool = False):
        self.cfg = volume_cfg
        self.dry_run = dry_run
        self._pyautogui = None
        self._volume_backend = None

        if not dry_run:
            import pyautogui
            pyautogui.FAILSAFE = False  # prevent corner-drift from crashing the app
            self._pyautogui = pyautogui
            self._volume_backend = self._init_volume_backend()

    def _init_volume_backend(self):
        system = platform.system()
        if system == "Windows":
            try:
                from ctypes import cast, POINTER
                from comtypes import CLSCTX_ALL
                from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
                devices = AudioUtilities.GetSpeakers()
                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                return cast(interface, POINTER(IAudioEndpointVolume))
            except ImportError:
                return None  # falls back to keyboard volume keys
        return None  # macOS/Linux use osascript / amixer via shell, see set_volume()

    def click(self, button: str = "left"):
        if self.dry_run:
            return
        try:
            self._pyautogui.click(button=button)
        except Exception:
            pass

    def mouse_down(self):
        if not self.dry_run:
            self._pyautogui.mouseDown()

    def mouse_up(self):
        if not self.dry_run:
            self._pyautogui.mouseUp()

    def scroll(self, amount: int):
        """Positive = scroll up, negative = scroll down."""
        if not self.dry_run:
            self._pyautogui.scroll(amount)

    def set_volume(self, level_percent: float):
        """level_percent in [0, 100]."""
        level_percent = max(0.0, min(100.0, level_percent))
        if self.dry_run:
            return

        system = platform.system()
        if system == "Windows" and self._volume_backend is not None:
            self._volume_backend.SetMasterVolumeLevelScalar(level_percent / 100.0, None)
        elif system == "Darwin":
            import subprocess
            subprocess.run(
                ["osascript", "-e", f"set volume output volume {int(level_percent)}"],
                check=False,
            )
        elif system == "Linux":
            import subprocess
            subprocess.run(
                ["amixer", "-D", "pulse", "sset", "Master", f"{int(level_percent)}%"],
                check=False,
            )

    def pinch_distance_to_volume(self, pinch_norm_px: float) -> float:
        lo, hi = self.cfg.min_pinch_px, self.cfg.max_pinch_px
        clamped = max(lo, min(hi, pinch_norm_px))
        return (clamped - lo) / (hi - lo) * 100.0

    def media_play_pause(self):
        if not self.dry_run:
            self._pyautogui.press("playpause")

    def media_next(self):
        if not self.dry_run:
            self._pyautogui.press("nexttrack")

    def media_previous(self):
        if not self.dry_run:
            self._pyautogui.press("prevtrack")

    def open_selected(self):
        """Open the currently selected item in Finder / Explorer.

        macOS: sends Cmd+O — the universal 'Open' shortcut in Finder.
               This is cursor-independent and never triggers rename mode,
               unlike a simulated doubleClick() on an already-selected icon.
        Windows: falls back to Enter key (opens selected item in Explorer).
        """
        if self.dry_run:
            return
        try:
            system = platform.system()
            if system == "Darwin":
                # Cmd+O = File > Open in Finder — works for apps, folders, files
                self._pyautogui.hotkey("command", "o")
            elif system == "Windows":
                self._pyautogui.press("enter")
            else:
                # Linux / fallback
                self._pyautogui.press("enter")
        except Exception:
            pass

    def volume_up(self):
        if not self.dry_run:
            self._pyautogui.press("volumeup")

    def volume_down(self):
        if not self.dry_run:
            self._pyautogui.press("volumedown")

    def cancel(self):
        if not self.dry_run:
            self._pyautogui.press("escape")

    def close_window(self):
        """Close the current tab / window.

        macOS : Cmd+W
        Windows: Ctrl+W
        Linux  : Ctrl+W
        """
        if self.dry_run:
            return
        try:
            system = platform.system()
            if system == "Darwin":
                self._pyautogui.hotkey("command", "w")
            else:
                self._pyautogui.hotkey("ctrl", "w")
        except Exception:
            pass

    def spaces_right(self):
        """Switch to the next virtual desktop / Space to the right.

        macOS : Ctrl+Right  (Mission Control next Space)
        Windows: Ctrl+Win+Right
        Linux  : Super+Right (common for i3, GNOME, KDE)
        """
        if self.dry_run:
            return
        try:
            system = platform.system()
            if system == "Darwin":
                self._pyautogui.hotkey("ctrl", "right")
            elif system == "Windows":
                self._pyautogui.hotkey("ctrl", "win", "right")
            else:
                self._pyautogui.hotkey("super", "right")
        except Exception:
            pass

    def spaces_left(self):
        """Switch to the previous virtual desktop / Space to the left.

        macOS : Ctrl+Left
        Windows: Ctrl+Win+Left
        Linux  : Super+Left
        """
        if self.dry_run:
            return
        try:
            system = platform.system()
            if system == "Darwin":
                self._pyautogui.hotkey("ctrl", "left")
            elif system == "Windows":
                self._pyautogui.hotkey("ctrl", "win", "left")
            else:
                self._pyautogui.hotkey("super", "left")
        except Exception:
            pass

    def nav_back(self):

        """Navigate back in the active browser / Finder window.

        macOS : Cmd+[  (universal browser back — works in Safari, Chrome, Firefox, Finder)
        Windows: Alt+Left
        Linux  : Alt+Left
        """
        if self.dry_run:
            return
        try:
            system = platform.system()
            if system == "Darwin":
                self._pyautogui.hotkey("command", "[")
            else:
                self._pyautogui.hotkey("alt", "left")
        except Exception:
            pass

    def nav_forward(self):
        """Navigate forward in the active browser / Finder window.

        macOS : Cmd+]
        Windows: Alt+Right
        Linux  : Alt+Right
        """
        if self.dry_run:
            return
        try:
            system = platform.system()
            if system == "Darwin":
                self._pyautogui.hotkey("command", "]")
            else:
                self._pyautogui.hotkey("alt", "right")
        except Exception:
            pass

    def show_desktop(self):
        """Show Mission Control / desktop overview.

        macOS : Ctrl+Up  (Mission Control — expose all windows)
        Windows: win+d   (toggle show desktop)
        Linux  : super+d (common DE shortcut for show desktop)
        """
        if self.dry_run:
            return
        try:
            system = platform.system()
            if system == "Darwin":
                self._pyautogui.hotkey("ctrl", "up")
            elif system == "Windows":
                self._pyautogui.hotkey("win", "d")
            else:
                self._pyautogui.hotkey("super", "d")
        except Exception:
            pass

    def quit_app(self):
        """Quit the current application.

        macOS : Cmd+Q
        Windows: Alt+F4
        Linux  : Alt+F4
        NOTE: The caller (main.py) must enforce hold-confirmation (QUIT_HOLD_FRAMES)
              before calling this — this method fires immediately when called.
        """
        if self.dry_run:
            return
        try:
            system = platform.system()
            if system == "Darwin":
                self._pyautogui.hotkey("command", "q")
            else:
                self._pyautogui.hotkey("alt", "f4")
        except Exception:
            pass
