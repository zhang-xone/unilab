"""``wheel_air_height`` 的形状：梯度集中在 10 cm 以上。

回归背景：该项曾用 ``margin=0.02 / full=0.20`` 线性升分，轮子刚离地 2 cm
就开始拿分；而且 ``wheel_h`` 一度用错地面参考（整体偏大 0.15），站立时就能
拿到 0.85 的 ratio。现在要求：

- ``wheel_h`` 用 ``wheel_ground_z``（与 ``wheel_world_z`` 同参考系）
- ``margin=0.10`` 以下恒 0，10→20 cm 线性升到 1
- 门控是 ``jump_in_progress & was_in_flight``：地面上不给分（轮底高度分辨不出
  "站着"和"起来了"，只靠接触判定挡）
"""

from types import SimpleNamespace

import numpy as np
import pytest

from unilab.envs.locomotion.balance_infantry.jumpvf import BalanceInfantryJumpEnv


def _cfg(margin: float = 0.10, full: float = 0.20) -> SimpleNamespace:
    return SimpleNamespace(
        reward_config=SimpleNamespace(
            wheel_air_margin=margin,
            wheel_air_full_height=full,
        )
    )


def _ctx(
    wheel_h: list[float], *, jumping: bool = True, airborne: bool = True
) -> SimpleNamespace:
    n = len(wheel_h)
    return SimpleNamespace(
        num_envs=n,
        info={
            "wheel_world_z": np.asarray(wheel_h, dtype=np.float64),
            "wheel_ground_z": np.zeros(n, dtype=np.float64),
            "ground_z": np.zeros(n, dtype=np.float64),
            "jump_in_progress": np.full(n, jumping, dtype=bool),
            "was_in_flight": np.full(n, airborne, dtype=bool),
        },
    )


def _reward(env: SimpleNamespace, ctx: SimpleNamespace) -> np.ndarray:
    return BalanceInfantryJumpEnv._reward_wheel_air_height(env, ctx)


def test_zero_below_margin() -> None:
    env = SimpleNamespace(_cfg=_cfg())
    raw = _reward(env, _ctx([0.0, 0.02, 0.05, 0.099]))
    assert np.allclose(raw, 0.0)


def test_linear_ramp_from_ten_to_twenty_cm() -> None:
    env = SimpleNamespace(_cfg=_cfg())
    raw = _reward(env, _ctx([0.10, 0.15, 0.20, 0.30]))
    assert raw == pytest.approx([0.0, 0.5, 1.0, 1.0], abs=1e-6)


def test_uses_wheel_ground_z_not_terrain_ground_z() -> None:
    """轮子离地高度必须走 wheel_ground_z；混用 ground_z 会偏大约 0.15。"""
    env = SimpleNamespace(_cfg=_cfg())
    ctx = _ctx([0.17])
    ctx.info["wheel_ground_z"] = np.array([0.15])  # 真实离地 0.02
    ctx.info["ground_z"] = np.array([0.0])  # 若误用 → 0.17 会拿 0.7
    raw = _reward(env, ctx)
    assert raw[0] == pytest.approx(0.0, abs=1e-9)


def test_gated_by_jump_in_progress() -> None:
    env = SimpleNamespace(_cfg=_cfg())
    raw = _reward(env, _ctx([0.20, 0.30], jumping=False))
    assert np.allclose(raw, 0.0)


def test_gated_by_was_in_flight() -> None:
    """地面上（未离地）轮底再高也不给分：轮底高度分辨不出站着和起来了。"""
    env = SimpleNamespace(_cfg=_cfg())
    raw = _reward(env, _ctx([0.20, 0.30], jumping=True, airborne=False))
    assert np.allclose(raw, 0.0)


def test_airborne_keeps_full_range() -> None:
    """离地时形状不变。"""
    env = SimpleNamespace(_cfg=_cfg())
    raw = _reward(env, _ctx([0.10, 0.15, 0.20], jumping=True, airborne=True))
    assert raw == pytest.approx([0.0, 0.5, 1.0], abs=1e-6)
