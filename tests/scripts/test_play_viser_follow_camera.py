"""相机跟随：all 模式下只能跟一个 slot，且必须用渲染偏移后的坐标。

回归背景（实测）：viser.max_envs=16 时主循环对**每个** slot 都调用
``_update_follow_camera``，16 个 slot 共用一个 ``last_base`` / ``pending``，
于是每次推的是"(本 slot 位置 − 上个 slot 位置)"，相机被不同机器人互相拉扯，
表现为"勾了相机跟随但根本不跟"。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import pytest

play_viser = pytest.importorskip("play_viser")


class _Handle:
    def __init__(self, value):
        self.value = value


def _entries(n: int) -> list[dict]:
    return [{"slot_idx": i, "position_offset": np.zeros(3)} for i in range(n)]


def test_all_mode_follows_only_slot_zero():
    entries = _entries(16)
    picked = play_viser._pick_follow_entry(entries, "all", 7)
    assert picked is entries[0]


def test_single_mode_follows_selected_slot():
    entries = _entries(4)
    assert play_viser._pick_follow_entry(entries, "single", 2) is entries[2]


def test_single_mode_clamps_out_of_range_selection():
    entries = _entries(3)
    assert play_viser._pick_follow_entry(entries, "single", 99) is entries[2]
    assert play_viser._pick_follow_entry(entries, "single", -5) is entries[0]


def test_no_entries_returns_none():
    assert play_viser._pick_follow_entry([], "all", 0) is None


class _Cam:
    def __init__(self, pos, look):
        self.position = np.asarray(pos, dtype=np.float64)
        self.look_at = np.asarray(look, dtype=np.float64)


class _Client:
    def __init__(self):
        self.camera = _Cam([0.0, 0.0, 1.0], [0.0, 0.0, 0.0])


class _Server:
    def __init__(self, n_clients=1):
        self._clients = {i: _Client() for i in range(n_clients)}

    def get_clients(self):
        return self._clients


class _Data:
    def __init__(self, base_xyz):
        self.xpos = np.asarray([base_xyz], dtype=np.float64)


def test_follow_uses_render_offset_not_raw_position():
    """all 模式下 slot 0 有偏移，相机平移量必须是"带偏移的位移"。"""
    server = _Server()
    entry = {"focus_body_id": 0, "position_offset": np.array([10.0, 0.0, 0.0])}
    state = {}

    entry["data"] = _Data([0.0, 0.0, 0.3])
    play_viser._update_follow_camera(entry, server, state)      # 第一次只记基准
    cam0 = server.get_clients()[0].camera.position.copy()

    entry["data"] = _Data([0.5, 0.0, 0.3])                      # 机器人前进 0.5 m
    play_viser._update_follow_camera(entry, server, state)
    moved = server.get_clients()[0].camera.position - cam0
    np.testing.assert_allclose(moved, [0.5, 0.0, 0.0], atol=1e-9)


def test_follow_does_not_move_before_threshold():
    server = _Server()
    entry = {
        "focus_body_id": 0,
        "position_offset": np.zeros(3),
        "data": _Data([0.0, 0.0, 0.3]),
    }
    state = {}
    play_viser._update_follow_camera(entry, server, state)
    cam0 = server.get_clients()[0].camera.position.copy()
    entry["data"] = _Data([0.005, 0.0, 0.3])                    # 5 mm < 2 cm 阈值
    play_viser._update_follow_camera(entry, server, state)
    np.testing.assert_allclose(server.get_clients()[0].camera.position, cam0)
