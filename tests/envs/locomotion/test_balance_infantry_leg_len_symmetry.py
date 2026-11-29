"""``leg_len_symmetry``：10×(L0_l - L0_r)²，只在跳跃窗口内且已离地时计。

系数 10 写在函数里、yaml 只给 scale -1.0，与复旦 ``nominal_state = -1.0`` 一一对应。
"""

from types import SimpleNamespace

import numpy as np
import pytest

from unilab.envs.locomotion.balance_infantry.jumpvf import BalanceInfantryJumpEnv


def _ctx(leg_l: list[float], leg_r: list[float], *, jumping: bool = True, airborne: bool = True):
    n = len(leg_l)
    return SimpleNamespace(
        num_envs=n,
        info={
            "leg_l": np.asarray(leg_l, dtype=np.float64),
            "leg_r": np.asarray(leg_r, dtype=np.float64),
            "jump_in_progress": np.full(n, jumping, dtype=bool),
            "was_in_flight": np.full(n, airborne, dtype=bool),
        },
    )


def _reward(ctx) -> np.ndarray:
    return BalanceInfantryJumpEnv._reward_leg_len_symmetry(SimpleNamespace(), ctx)


def test_squared_difference_when_airborne() -> None:
    """函数内已含 ×10（复旦系数）。"""
    raw = _reward(_ctx([0.17, 0.31, 0.30], [0.31, 0.17, 0.30]))
    assert raw == pytest.approx([10 * 0.14**2, 10 * 0.14**2, 0.0], abs=1e-6)


def test_zero_when_symmetric() -> None:
    raw = _reward(_ctx([0.25, 0.25], [0.25, 0.25]))
    assert np.allclose(raw, 0.0)


def test_gated_by_was_in_flight() -> None:
    """地面上两腿长度差本来就有（roll 平衡压一侧腿），不能罚。"""
    raw = _reward(_ctx([0.17], [0.31], airborne=False))
    assert np.allclose(raw, 0.0)


def test_gated_by_jump_in_progress() -> None:
    """非跳跃窗口不罚（比如普通行走）。"""
    raw = _reward(_ctx([0.17], [0.31], jumping=False))
    assert np.allclose(raw, 0.0)


def test_scale_minus_one_gives_fudan_magnitude() -> None:
    """yaml scale -1.0 × 函数内 10：14 cm 腿长差 = -0.196/步（与复旦等效）。"""
    raw = _reward(_ctx([0.17], [0.31]))
    assert float(raw[0]) * -1.0 == pytest.approx(-0.196, abs=1e-6)