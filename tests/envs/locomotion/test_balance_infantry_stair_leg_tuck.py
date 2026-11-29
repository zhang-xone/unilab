"""台阶地形专用收腿奖励 ``stair_leg_tuck`` 的门控回归。

门控 = 台阶地形 & (scan_back_above − scan_front_above > stair_leg_tuck_min_step)。

背景：``scan_*_above`` 是"基座离地高度"，数值越大该点地形越低，所以
"前方地形更高"要写成 ``back − front > 阈值``。这个符号很容易写反，
写反后会变成"下台阶才收腿"。
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from unilab.envs.locomotion.balance_infantry.jumpvf import BalanceInfantryJumpEnv


def _cfg(
    min_step: float = 0.10,
    target: float = 0.17,
    soft_start: float = 0.37,
) -> SimpleNamespace:
    return SimpleNamespace(
        reward_config=SimpleNamespace(
            stair_leg_tuck_min_step=min_step,
            stair_leg_tuck_target=target,
            stair_leg_tuck_soft_start=soft_start,
        )
    )


def _ctx(
    front: list[float],
    back: list[float],
    *,
    on_stair: list[bool] | None = None,
    leg: float = 0.17,
) -> SimpleNamespace:
    n = len(front)
    stair = [True] * n if on_stair is None else on_stair
    return SimpleNamespace(
        num_envs=n,
        info={
            "scan_front_above": np.asarray(front, dtype=np.float64),
            "scan_back_above": np.asarray(back, dtype=np.float64),
            "on_stair_terrain": np.asarray(stair, dtype=bool),
            "leg_l": np.full(n, leg, dtype=np.float64),
            "leg_r": np.full(n, leg, dtype=np.float64),
        },
    )


def _reward(env: SimpleNamespace, ctx: SimpleNamespace) -> np.ndarray:
    return BalanceInfantryJumpEnv._reward_stair_leg_tuck(env, ctx)


def test_reward_is_one_when_legs_at_target_on_step_up() -> None:
    env = SimpleNamespace(_cfg=_cfg())
    # back 比 front 离地高 0.2 → 前方地形高 0.2 m（一级台阶）
    raw = _reward(env, _ctx([0.05], [0.25], leg=0.17))
    assert raw.shape == (1,)
    assert raw[0] == pytest.approx(1.0)


def test_reward_is_zero_without_stair_terrain() -> None:
    env = SimpleNamespace(_cfg=_cfg())
    raw = _reward(env, _ctx([0.05], [0.25], on_stair=[False]))
    assert raw[0] == 0.0


def test_reward_is_zero_when_step_is_below_threshold() -> None:
    env = SimpleNamespace(_cfg=_cfg(min_step=0.10))
    raw = _reward(env, _ctx([0.20], [0.25]))  # 高差 0.05 < 0.10
    assert raw[0] == 0.0


def test_reward_is_zero_when_front_is_lower_than_back() -> None:
    """下台阶（前方更低）不触发，避免符号写反。"""
    env = SimpleNamespace(_cfg=_cfg())
    raw = _reward(env, _ctx([0.25], [0.05]))
    assert raw[0] == 0.0


def test_shape_is_single_linear() -> None:
    """soft_start→0，target→1，中间线性，更短饱和。"""
    env = SimpleNamespace(_cfg=_cfg(target=0.17, soft_start=0.37))
    span = 0.37 - 0.17
    cases = {
        0.40: 0.0,  # 高于 soft_start：不给分
        0.37: 0.0,  # 边界
        0.361: (0.37 - 0.361) / span,
        0.30: (0.37 - 0.30) / span,
        0.25: (0.37 - 0.25) / span,
        0.17: 1.0,  # 目标：满分
        0.10: 1.0,  # 更短：饱和
    }
    for leg, expected in cases.items():
        raw = _reward(env, _ctx([0.05], [0.25], leg=leg))
        assert raw[0] == pytest.approx(expected, abs=1e-6), f"leg={leg}"


def test_max_leg_length_has_gradient_but_little_bias() -> None:
    """最长腿长 0.361（实测上限）：本身几乎不给分，但斜率必须存在。"""
    env = SimpleNamespace(_cfg=_cfg())
    raw_max = _reward(env, _ctx([0.05], [0.25], leg=0.361))[0]
    raw_shorter = _reward(env, _ctx([0.05], [0.25], leg=0.331))[0]
    assert raw_max < 0.06            # 完全伸直时基本不给分
    assert raw_shorter > raw_max     # 但要立刻有梯度
    # 斜率恒定 = 1/(soft-target) = 5.0 /m
    slope = (raw_shorter - raw_max) / 0.03
    assert slope == pytest.approx(1.0 / 0.20, rel=1e-3)


def test_two_legs_average_not_multiply() -> None:
    """两腿取平均：一条腿收起来应得一半分，而不是 exp 连乘。"""
    env = SimpleNamespace(_cfg=_cfg())
    ctx = _ctx([0.05], [0.25], leg=0.17)
    ctx.info["leg_r"] = np.array([0.36])
    raw = _reward(env, ctx)[0]
    assert raw == pytest.approx(0.5 * (1.0 + (0.37 - 0.36) / 0.20), abs=1e-6)

def test_task_yaml_weight_has_registered_implementation():
    """回归：yaml 里配了权重，代码里必须真有实现（借鉴 wheel_power 的教训）。"""
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    repo_root = Path(__file__).resolve().parents[3]
    GlobalHydra.instance().clear()
    with initialize_config_dir(
        config_dir=str(repo_root / "conf" / "ppo_sequence"), version_base="1.3"
    ):
        cfg = compose("config", overrides=["task=balance_infantry_jump_fudan_flat/mujoco"])
    scales = cfg.reward.scales
    assert float(scales["stair_leg_tuck"]) > 0.0
    assert callable(getattr(BalanceInfantryJumpEnv, "_reward_stair_leg_tuck", None))