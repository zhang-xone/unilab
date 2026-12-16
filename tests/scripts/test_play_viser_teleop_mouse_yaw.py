"""Teleop 鼠标 yaw：绝对模式（yaw 由光标位置决定，中线=0，不需要回中）。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

play_viser = pytest.importorskip("play_viser")


class _Slider:
    def __init__(self, value: float, lo: float = -8.0, hi: float = 8.0):
        self.value = value
        self.min = lo
        self.max = hi


class _Ctl:
    """假的 pynput mouse.Controller。"""

    def __init__(self, x: float):
        self.position = (float(x), 100.0)


def _env_stub():
    commands = np.zeros((2, 5), dtype=np.float64)
    cfg = SimpleNamespace(commands=SimpleNamespace(resampling_time=6.0))
    state = SimpleNamespace(info={"commands": commands})
    return SimpleNamespace(cfg=cfg, state=state)


def _handles(yaw=0.0, mouse_cb=True):
    return {
        "toggle": SimpleNamespace(value=True),
        "vx": _Slider(0.5),
        "yaw": _Slider(yaw),
        "height": _Slider(0.30, 0.18, 0.39),
        "mouse_yaw": SimpleNamespace(value=mouse_cb),
        "status": None,
    }


def _kb(cursor_x=960.0, **over):
    kb = {
        "mouse_yaw": True,
        "mouse_screen_w": 1920,
        "mouse_yaw_limit": 8.0,
        "mouse_invert": False,
        "_mouse_ctl": _Ctl(cursor_x),
    }
    kb.update(over)
    return kb


# ── 纯映射 ────────────────────────────────────────────────────────────────


def test_centre_of_screen_is_zero_yaw():
    assert play_viser._absolute_yaw(960, 1920, 8.0) == pytest.approx(0.0)


def test_right_edge_is_negative_full_scale():
    assert play_viser._absolute_yaw(1920, 1920, 8.0) == pytest.approx(-8.0)


def test_left_edge_is_positive_full_scale():
    assert play_viser._absolute_yaw(0, 1920, 8.0) == pytest.approx(8.0)


def test_quarter_positions_are_linear():
    assert play_viser._absolute_yaw(1440, 1920, 8.0) == pytest.approx(-4.0)
    assert play_viser._absolute_yaw(480, 1920, 8.0) == pytest.approx(4.0)


def test_out_of_range_cursor_is_clamped():
    assert play_viser._absolute_yaw(-500, 1920, 8.0) == pytest.approx(8.0)
    assert play_viser._absolute_yaw(5000, 1920, 8.0) == pytest.approx(-8.0)


def test_invert_flips_direction():
    assert play_viser._absolute_yaw(1920, 1920, 8.0, invert=True) == pytest.approx(8.0)


def test_zero_width_does_not_crash():
    assert abs(play_viser._absolute_yaw(10, 0, 8.0)) <= 8.0


# ── 接进 teleop 主写入路径 ────────────────────────────────────────────────


def test_teleop_writes_absolute_yaw_from_cursor_position():
    env = _env_stub()
    handles = _handles(yaw=0.0)
    state = {"kb": _kb(cursor_x=1920.0), "jump_hold": 0}
    play_viser._write_teleop_commands(env, handles, state)
    np.testing.assert_allclose(env.state.info["commands"][:, 2], -8.0)


def test_teleop_centre_cursor_gives_zero_command():
    env = _env_stub()
    handles = _handles(yaw=3.0)
    state = {"kb": _kb(cursor_x=960.0), "jump_hold": 0}
    play_viser._write_teleop_commands(env, handles, state)
    np.testing.assert_allclose(env.state.info["commands"][:, 2], 0.0)


def test_mouse_yaw_off_keeps_slider_value():
    env = _env_stub()
    handles = _handles(yaw=1.5, mouse_cb=False)
    state = {"kb": _kb(cursor_x=1920.0, mouse_yaw=False), "jump_hold": 0}
    play_viser._write_teleop_commands(env, handles, state)
    np.testing.assert_allclose(env.state.info["commands"][:, 2], 1.5)


def test_teleop_on_disables_resampling():
    env = _env_stub()
    play_viser._write_teleop_commands(env, _handles(), {"kb": _kb(), "jump_hold": 0})
    assert env.cfg.commands.resampling_time == 0.0


def test_teleop_off_restores_resampling():
    env = _env_stub()
    handles = _handles(mouse_cb=False)
    handles["toggle"].value = False
    state = {"kb": _kb(mouse_yaw=False), "jump_hold": 0, "sampling_disabled": True,
             "orig_resampling": 6.0}
    play_viser._write_teleop_commands(env, handles, state)
    assert env.cfg.commands.resampling_time == 6.0


def test_screen_width_helper_falls_back_without_display():
    """无 DISPLAY 时必须回落到默认值，不能抛异常。"""
    assert play_viser._screen_width(1234) > 0
