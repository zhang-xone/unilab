"""台阶地形上的 vx 命令偏置：把 ``|vx|`` 抬离 0，但不越界、不影响其它地形。

台阶上的实现是**重新采样**（不是"保留符号抬幅度再 clip"）：
``|vx| < floor`` 的样本按 ``U(max(floor, 下界), min(上界, cap))`` 重采，
所以负采样不会退化成 0，正采样也不会全堆在 floor 上。

回归背景：

* 台阶地形（``pyramid_stairs`` / ``pyramid_stairs_inv``）上速度太小冲不上去，
  采样集中在 0 附近会让策略学不到"带速度上台阶"；
* 但每个 env 的速度命令范围由各自的课程决定，各不相同，所以偏置必须按
  "占当前范围的比例"来算，不能写死绝对值；
* spin 分块（就地旋转）要求 vx=0，调用方要自己把它的偏置清零，这里只验证
  ``min_abs_frac=0`` 时是恒等变换。
"""

import numpy as np
import pytest

from unilab.envs.locomotion.balance_infantry.jumpvf import (
    STAIR_TERRAIN_TYPES,
    apply_stair_command_limits,
    apply_terrain_vx_bias,
    get_terrain_cmdvx_limits,
    stair_terrain_mask,
)
from unilab.envs.locomotion.common.commands import Commands


def test_stairs_get_forward_bounds_other_terrain_does_not():
    lo, hi, frac = get_terrain_cmdvx_limits(
        ["flat", "pyramid_stairs", "pyramid_stairs_inv", "random_rough"],
        stair_min_abs_vx_frac=0.5,
        stair_vx_low=0.5,
    )
    np.testing.assert_allclose(frac, [0.0, 0.5, 0.5, 0.0])
    # 台阶：只加向前下界 0.5，上界不写死（跟随课程）
    np.testing.assert_allclose(lo[1:3], [0.5, 0.5])
    assert np.isposinf(hi[1]) and np.isposinf(hi[2])
    assert np.isneginf(lo[0]) and np.isposinf(hi[0])
    assert np.isneginf(lo[3]) and np.isposinf(hi[3])


@pytest.mark.parametrize("terrain", list(STAIR_TERRAIN_TYPES))
def test_bias_disabled_when_frac_is_zero(terrain):
    _, _, frac = get_terrain_cmdvx_limits([terrain], stair_min_abs_vx_frac=0.0)
    np.testing.assert_allclose(frac, [0.0])
    vx = np.array([0.02, -0.3, 0.0])
    out = apply_terrain_vx_bias(vx, np.array([-1.0]), np.array([1.0]), np.array([0.0]))
    np.testing.assert_allclose(out, vx)


def test_bias_resamples_sub_floor_samples_into_forward_range():
    """低于 floor 的样本（含负值）重新采样到 [floor, 上界]，已达标的不动。"""
    rng_state = np.random.get_state()
    try:
        np.random.seed(0)
        vx = np.array([-0.05, 0.03, -0.7, 0.9])
        out = apply_terrain_vx_bias(
            vx, np.array([-1.0]), np.array([1.0]), np.array([0.5])
        )
    finally:
        np.random.set_state(rng_state)
    # floor = 0.5 * max(|-1|, |1|) = 0.5
    assert np.all(out[:3] >= 0.5 - 1e-9)
    assert np.all(out <= 1.0 + 1e-9)
    # 负采样不再留在负区间/0
    assert np.all(out[:3] > 0.0)
    np.testing.assert_allclose(out[3], 0.9)


def test_bias_sampling_is_spread_not_piled_on_floor():
    """重采样的样本应分布在区间内，而不是全部等于 floor。"""
    rng_state = np.random.get_state()
    try:
        np.random.seed(1)
        out = apply_terrain_vx_bias(
            np.zeros(256), np.full(256, -1.0), np.full(256, 1.0), np.full(256, 0.5)
        )
    finally:
        np.random.set_state(rng_state)
    assert np.all(out >= 0.5 - 1e-9) and np.all(out <= 1.0 + 1e-9)
    assert out.std() > 0.05, f"样本几乎全挤在 floor 上: std={out.std()}"


def test_bias_uses_each_env_own_range():
    rng_state = np.random.get_state()
    try:
        np.random.seed(2)
        vx = np.array([0.02, 0.02])
        low = np.array([-1.0, -0.4])
        high = np.array([1.0, 0.4])
        out = apply_terrain_vx_bias(vx, low, high, np.array([0.5, 0.5]))
    finally:
        np.random.set_state(rng_state)
    # 第一个 env 的幅度上限 1.0 → floor 0.5（区间 [0.5, 1.0]）；第二个 0.4 → floor 0.2（[0.2, 0.4]）
    assert 0.5 - 1e-9 <= out[0] <= 1.0 + 1e-9
    assert 0.2 - 1e-9 <= out[1] <= 0.4 + 1e-9


def test_bias_never_leaves_the_command_range():
    # 范围不对称：负侧只有 -0.2，正侧到 1.0 → floor=0.5
    rng_state = np.random.get_state()
    try:
        np.random.seed(3)
        vx = np.array([-0.05, 0.05])
        low = np.array([-0.2, -0.2])
        high = np.array([1.0, 1.0])
        out = apply_terrain_vx_bias(vx, low, high, np.array([0.5, 0.5]))
    finally:
        np.random.set_state(rng_state)
    assert np.all(out >= low - 1e-9)
    assert np.all(out <= high + 1e-9)
    # 都在正向 floor 之上，不会出现 -0.2 这种"倒退"命令
    assert np.all(out >= 0.5 - 1e-9)


def test_bias_turns_zero_sample_into_positive_sampling():
    """采样恰为 0 时不再随机取符号，而是重采样成正值（台阶必须往前冲）。"""
    rng_state = np.random.get_state()
    try:
        np.random.seed(0)
        out = apply_terrain_vx_bias(
            np.zeros(64), np.full(64, -1.0), np.full(64, 1.0), np.full(64, 0.5)
        )
    finally:
        np.random.set_state(rng_state)
    assert np.all(out > 0.0)
    assert np.all(out >= 0.5 - 1e-9) and np.all(out <= 1.0 + 1e-9)


def test_bias_degrades_to_noop_with_infinite_bounds():
    """边界是 inf 时不抬：否则 floor 会变成 inf，命令直接失效。"""
    vx = np.array([0.02, -0.03])
    out = apply_terrain_vx_bias(
        vx, np.array([-np.inf]), np.array([np.inf]), np.array([0.5])
    )
    np.testing.assert_allclose(out, vx)


def test_commands_default_is_half():
    assert Commands().stair_min_abs_vx_frac == pytest.approx(0.5)


def _cfg(**kw):
    base = dict(
        stair_min_abs_vx_frac=0.5,
        stair_min_vx=0.5,
        stair_yaw_limit=float(np.pi),
    )
    base.update(kw)
    return SimpleNamespace(**base)


from types import SimpleNamespace


def test_mask_only_stairs():
    mask = stair_terrain_mask(["flat", "pyramid_stairs", "pyramid_stairs_inv", "plateau"])
    np.testing.assert_array_equal(mask, [False, True, True, False])


def test_stair_commands_forward_and_yaw_full():
    terrains = ["flat", "pyramid_stairs_inv"]
    lo, hi, frac, ylo, yhi = apply_stair_command_limits(
        terrains,
        np.array([-1.0, -1.0]),
        np.array([1.0, 3.0]),   # 台阶 env 的课程上限给到 3.0，才能看到 1.5 的硬上界
        np.array([-1.0, -1.0]),
        np.array([1.0, 1.0]),
        _cfg(),
    )
    # 台阶：下界 0.5，上界=课程上界（3.0）；yaw 放满 ±π
    assert lo[1] == pytest.approx(0.5) and hi[1] == pytest.approx(3.0)
    assert ylo[1] == pytest.approx(-np.pi) and yhi[1] == pytest.approx(np.pi)
    # 平地：原样
    assert lo[0] == pytest.approx(-1.0) and hi[0] == pytest.approx(1.0)
    assert ylo[0] == pytest.approx(-1.0) and yhi[0] == pytest.approx(1.0)


def test_stair_floor_wins_over_small_curriculum_cap():
    """课程上限 0.3 < stair_min_vx 0.5：台阶仍然给 0.5，而不是退化成 0.3。"""
    lo, hi, _, _, _ = apply_stair_command_limits(
        ["pyramid_stairs"],
        np.array([-0.2]),
        np.array([0.3]),
        np.array([-1.0]),
        np.array([1.0]),
        _cfg(),
    )
    assert lo[0] == pytest.approx(0.5)
    assert hi[0] == pytest.approx(0.5)


def test_upper_bound_follows_curriculum():
    """台阶上界不写死：课程上限 1.0 → 实际区间 [0.5, 1.0]。"""
    lo, hi, _, _, _ = apply_stair_command_limits(
        ["pyramid_stairs"],
        np.array([-0.2]),
        np.array([1.0]),
        np.array([-1.0]),
        np.array([1.0]),
        _cfg(),
    )
    assert lo[0] == pytest.approx(0.5)
    assert hi[0] == pytest.approx(1.0)
