"""跳跃相关门控口径（``jump_gate_by_state``）：复旦口径 vs 命令口径。

背景：训练里 ``cmd_jump=1`` 只维持几十步，但 play/外部脚本可能长期灌 1。
旧实现有两处按**命令**门控（``cmd_jump > 0.5``），于是「命令恒为 1」会把

- ``lin_vel_z`` 的向下速度惩罚
- 台阶高度辅助（跳跃中不抬高度）

**永久关掉**，即使机器人根本没在跳。

复旦的做法是只看物理状态（``check_jump`` 里两轮离地 → ``was_in_flight``，
命令门控那行被注释掉了）。这里用 ``jump_gate_by_state`` 在两者间切换：
默认 True（复旦口径，按物理状态），False 退回旧行为，留作切回的接口。
"""

from types import SimpleNamespace

import numpy as np
import pytest

from unilab.envs.locomotion.balance_infantry.jumpvf import BalanceInfantryJumpEnv


def _env(gate_by_state, num_envs=3):
    env = object.__new__(BalanceInfantryJumpEnv)
    env._num_envs = num_envs
    env._np_dtype = np.float64
    env._cfg = SimpleNamespace(
        reward_config=SimpleNamespace(jump_gate_by_state=gate_by_state)
    )
    return env


def _info(jump_in_progress, cmd_jump):
    cmds = np.zeros((len(cmd_jump), 5), dtype=np.float64)
    cmds[:, 4] = np.asarray(cmd_jump, dtype=np.float64)
    return {
        "jump_in_progress": np.asarray(jump_in_progress, dtype=bool),
        "commands": cmds,
    }


def test_state_gate_ignores_persistent_jump_command():
    """命令恒为 1 但没在跳 → 不应被豁免（复旦口径）。"""
    env = _env(gate_by_state=True)
    info = _info([False, False, True], [1.0, 1.0, 1.0])

    mask = env._jump_gate_mask(info)

    assert mask.tolist() == [False, False, True]


def test_state_gate_uses_physics_not_command():
    """真正在跳（jump_in_progress）才豁免，命令为 0 也照样豁免。"""
    env = _env(gate_by_state=True)
    info = _info([True, False, False], [0.0, 0.0, 0.0])

    mask = env._jump_gate_mask(info)

    assert mask.tolist() == [True, False, False]


def test_command_gate_is_available_for_rollback():
    """切回旧口径：按 cmd_jump > 0.5 判定。"""
    env = _env(gate_by_state=False)
    info = _info([False, False, True], [1.0, 0.0, 0.0])

    mask = env._jump_gate_mask(info)

    assert mask.tolist() == [True, False, False]


def test_missing_state_key_falls_back_to_no_gate():
    """上游没给 jump_in_progress 时不能炸，按「没在跳」处理。"""
    env = _env(gate_by_state=True)
    info = {"commands": np.zeros((3, 5), dtype=np.float64)}

    mask = env._jump_gate_mask(info)

    assert mask.tolist() == [False, False, False]


def test_short_commands_do_not_break_command_gate():
    env = _env(gate_by_state=False)
    info = {"jump_in_progress": np.zeros(3, dtype=bool), "commands": np.zeros((3, 3))}

    mask = env._jump_gate_mask(info)

    assert mask.tolist() == [False, False, False]
