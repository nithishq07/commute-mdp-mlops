import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import config as cfg


def test_hold_timer_config_constants():
    assert hasattr(cfg, "QUIT_HOLD_SECONDS")
    assert hasattr(cfg, "VOLUME_HOLD_SECONDS")
    assert cfg.QUIT_HOLD_SECONDS == 2.0
    assert cfg.VOLUME_HOLD_SECONDS == 2.0
