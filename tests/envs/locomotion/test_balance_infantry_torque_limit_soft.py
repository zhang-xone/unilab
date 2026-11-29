"""``torque_limit_soft``：越接近限幅惩罚越大，按「偏置 + 半宽」归一化。

背景：实机部署反馈「电机容易打到限幅 + 电池容易欠压」，而 ``torques`` (Στ², 权重
-1e-4) 只占奖励预算 ~0.7%；MuJoCo 的 ``forcerange`` 又是硬裁剪，裁剪点以上梯度为零，
策略只会贴着限幅跑。

关节净力矩范围不对称，但本质是**电机相对一个偏置**在打顶（电机 ±40 N·m，气弹簧在
电机上叠加 ±7.3 的常值偏置）：

    前关节 [-32.7, +47.3]  →  bias = +7.3, half = 40
    后关节 [-47.3, +32.7]  →  bias = −7.3, half = 40
    轮子   [-4.0,  +4.0]   →  bias =  0.0, half = 4

所以判据是 ``|τ − bias| / half``。这里锁住：
1. 比值低于起点 → 0（不干扰正常行驶）；
2. 超过起点后二次增长，电机满输出（ratio = 1）时单关节贡献 1.0；
3. **偏置**：τ=0 时前腿电机输出为 0，不能算成"已用掉 15%"；
   且 τ = +47.3 与 τ = −32.7 都必须算满限幅（用 |τ|/47.3 会漏掉负向整段）；
4. **逐关节**：轮子饱和与腿饱和权重相同（Στ² 会差 140 倍）；
5. 拿不到限幅时恒 0，不影响别的 task。
"""

from types import SimpleNamespace

import numpy as np
import pytest

from unilab.envs.locomotion.balance_infantry.joystick import BalanceInfantryJoystickEnv

# 与 balance_infantry.xml 的 actuator forcerange 一致（电机 ±40 + 气弹簧 ±7.3）
FORCE_RANGE_LO = np.array([-32.7, -32.7, -47.3, -47.3, -4.0, -4.0])
FORCE_RANGE_HI = np.array([47.3, 47.3, 32.7, 32.7, 4.0, 4.0])
BIAS = 0.5 * (FORCE_RANGE_HI + FORCE_RANGE_LO)  # [7.3, 7.3, -7.3, -7.3, 0, 0]
HALF = 0.5 * (FORCE_RANGE_HI - FORCE_RANGE_LO)  # [40, 40, 40, 40, 4, 4]


def _env(limits=(BIAS, HALF), start=0.85):
    env = object.__new__(BalanceInfantryJoystickEnv)
    env._np_dtype = np.float64
    env._tau_limit = (
        None if limits is None else tuple(np.asarray(x, dtype=np.float64) for x in limits)
    )
    env._cfg = SimpleNamespace(reward_config=SimpleNamespace(torque_limit_start=start))
    return env


def _penalty(torques, **kwargs) -> np.ndarray:
    env = _env(**kwargs)
    tau = np.asarray(torques, dtype=np.float64)
    if tau.ndim == 1:
        tau = tau.reshape(1, -1)
    ctx = SimpleNamespace(info={"torques": tau}, num_envs=tau.shape[0])
    return env._reward_torque_near_limit(ctx)


def test_bias_and_half_derived_from_force_range() -> None:
    assert BIAS.tolist() == pytest.approx([7.3, 7.3, -7.3, -7.3, 0.0, 0.0])
    assert HALF.tolist() == pytest.approx([40.0, 40.0, 40.0, 40.0, 4.0, 4.0])


def test_zero_below_start_ratio() -> None:
    assert _penalty(np.full(6, 1.0))[0] == pytest.approx(0.0, abs=1e-12)
    # 前腿在偏置点 τ = bias = 7.3 → 电机输出 0 → 比值 0
    tau = np.full(6, 0.0)
    tau[0] = 7.3
    assert _penalty(tau)[0] == pytest.approx(0.0, abs=1e-12)


def test_offset_is_not_counted_as_used_travel() -> None:
    """τ = 0 时前腿电机输出为 0；按 |τ|/47.3 会错算成 15%。"""
    tau = np.zeros(6)
    assert _penalty(tau)[0] == pytest.approx(0.0, abs=1e-12)
    # 方向限幅口径下 0/47.3 = 0 也过，但 τ=+32.7 时两种口径分道扬镳：
    #   偏置口径 |32.7−7.3|/40 = 0.635 < 0.85 → 0
    #   方向口径 32.7/47.3 = 0.691 < 0.85 → 也 0，所以用更锋利的 τ=+40.05 验证
    tau[0] = 40.05  # 电机 (40.05-7.3)=32.75 → ratio 0.819 < 0.85
    assert _penalty(tau)[0] == pytest.approx(0.0, abs=1e-12)
    tau[0] = 47.3  # 电机满输出
    assert _penalty(tau)[0] == pytest.approx(1.0, abs=1e-9)


def test_both_ends_of_asymmetric_range_are_saturation() -> None:
    """+47.3（正向端）和 −32.7（负向端）都必须算满限幅。"""
    front_pos = np.zeros(6)
    front_pos[0] = 47.3
    front_neg = np.zeros(6)
    front_neg[0] = -32.7
    assert _penalty(front_pos)[0] == pytest.approx(1.0, abs=1e-9)
    assert _penalty(front_neg)[0] == pytest.approx(1.0, abs=1e-9)
    # 后腿反向：+32.7 / −47.3
    rear_pos = np.zeros(6)
    rear_pos[2] = 32.7
    rear_neg = np.zeros(6)
    rear_neg[2] = -47.3
    assert _penalty(rear_pos)[0] == pytest.approx(1.0, abs=1e-9)
    assert _penalty(rear_neg)[0] == pytest.approx(1.0, abs=1e-9)


def test_quadratic_growth_to_one_at_limit() -> None:
    tau = np.zeros(6)
    tau[4] = 4.0  # 轮子满限幅
    assert _penalty(tau)[0] == pytest.approx(1.0, abs=1e-9)
    # 六个关节全在各自满限幅 → 6.0
    assert _penalty(FORCE_RANGE_HI)[0] == pytest.approx(6.0, abs=1e-9)
    assert _penalty(FORCE_RANGE_LO)[0] == pytest.approx(6.0, abs=1e-9)
    # 中点：over=0.5 → 0.25
    tau = np.zeros(6)
    tau[5] = 4.0 * 0.925
    assert _penalty(tau)[0] == pytest.approx(0.25, abs=1e-9)


def test_per_joint_normalisation_keeps_wheel_saturation_visible() -> None:
    wheel = np.zeros(6)
    wheel[4] = 4.0
    leg = np.zeros(6)
    leg[0] = 47.3
    assert _penalty(wheel)[0] == pytest.approx(_penalty(leg)[0], rel=1e-12)
    # 反例：按 Στ² 计，轮子饱和 16 vs 腿饱和 2237，相差 140 倍
    assert float(np.sum(np.square(wheel))) * 100 < float(np.sum(np.square(leg)))


def test_start_ratio_is_configurable() -> None:
    tau = np.zeros(6)
    tau[4] = 4.0 * 0.95
    assert _penalty(tau, start=0.9)[0] > 0.0
    assert _penalty(tau, start=0.96)[0] == pytest.approx(0.0, abs=1e-12)


def test_missing_limits_disables_term() -> None:
    assert _penalty(np.full(6, 100.0), limits=None)[0] == pytest.approx(0.0, abs=1e-12)


def test_missing_or_misshaped_torques_is_zero() -> None:
    env = _env()
    ctx = SimpleNamespace(info={}, num_envs=3)
    assert env._reward_torque_near_limit(ctx).tolist() == [0.0, 0.0, 0.0]
    ctx = SimpleNamespace(info={"torques": np.zeros((3, 2))}, num_envs=3)
    assert env._reward_torque_near_limit(ctx).tolist() == [0.0, 0.0, 0.0]


def test_batched_envs_independent() -> None:
    tau = np.zeros((2, 6))
    tau[0, 4] = 4.0
    assert _penalty(tau).tolist() == pytest.approx([1.0, 0.0], abs=1e-9)


def test_reader_splits_force_range_into_bias_and_half() -> None:
    """读限幅的入口必须把 forcerange 拆成 (bias, half)，而不是各自的方向边界。"""
    env = object.__new__(BalanceInfantryJoystickEnv)
    env._np_dtype = np.float64
    env._backend = SimpleNamespace(
        get_actuator_force_range=lambda: np.stack([FORCE_RANGE_LO, FORCE_RANGE_HI], axis=1)
    )
    limits = env._read_actuator_torque_limits()
    assert limits is not None
    bias, half = limits
    assert bias.tolist() == pytest.approx(BIAS.tolist())
    assert half.tolist() == pytest.approx(HALF.tolist())


def test_reader_returns_none_when_range_is_unbounded() -> None:
    """forcerange 没写死（±inf）时整项禁用，避免半开半闭的假信号。"""
    env = object.__new__(BalanceInfantryJoystickEnv)
    env._np_dtype = np.float64
    rng = np.stack([FORCE_RANGE_LO, FORCE_RANGE_HI], axis=1).copy()
    rng[3] = [-np.inf, np.inf]
    env._backend = SimpleNamespace(get_actuator_force_range=lambda: rng)
    assert env._read_actuator_torque_limits() is None
