"""复旦台阶任务奖励 1:1 复刻的公式回归（joystick 环境）。

源：``fudan_rl_wheel_leg-main/plane/logs/wheel_legged/上台阶3_angz+/legged_robot.py``
    （``reward.fudan_exact_rewards: true`` 时生效，见
    ``conf/ppo_sequence/task/balance_infantry_joystick_flat/mujoco.yaml``）

这里有两条容易写错的点，专门锁死：
1. ``*_enhance`` 是**平移**到 0 的高斯（``exp(-e²/σ/10) − 1``，值域 [-1, 0]），
   不是普通高斯；它存在的意义就是让远端误差仍有梯度。
2. ``action_smooth`` / ``dof_pos_limits`` 在复旦原码里只取 ``[:2]``，即单侧
   （左腿）两关节——不是对称地管四条腿。本环境动作/关节序是
   ``[lf, rf, lr, rr, lw, rw]``，所以左腿两关节的索引是 ``[0, 2]``。
"""

from types import SimpleNamespace

import numpy as np
import pytest

from unilab.envs.locomotion.balance_infantry.joystick import BalanceInfantryJoystickEnv

SIGMA = 0.25


def _cfg(**over) -> SimpleNamespace:
    base = dict(tracking_sigma=SIGMA)
    base.update(over)
    return SimpleNamespace(reward_config=SimpleNamespace(**base))


def _ctx(n: int, **info) -> SimpleNamespace:
    payload = {"commands": np.zeros((n, 5), dtype=np.float64)}
    payload.update({k: np.asarray(v, dtype=np.float64) for k, v in info.items()})
    return SimpleNamespace(num_envs=n, info=payload)


def test_tracking_lin_vel_enhance_is_shifted_not_plain_gaussian() -> None:
    env = SimpleNamespace(_cfg=_cfg())
    # 误差 0 → 0（不是 1）
    ctx = _ctx(1, commands=np.array([[0.0, 0, 0, 0, 0]]), body_vx=np.array([0.0]))
    assert float(BalanceInfantryJoystickEnv._reward_tracking_lin_vel_enhance(env, ctx)[0]) == 0.0
    # 误差 √(σ·10) → exp(-1) - 1
    err = np.sqrt(SIGMA * 10.0)
    ctx = _ctx(1, commands=np.array([[err, 0, 0, 0, 0]]), body_vx=np.array([0.0]))
    got = float(BalanceInfantryJoystickEnv._reward_tracking_lin_vel_enhance(env, ctx)[0])
    assert got == pytest.approx(np.exp(-1.0) - 1.0, abs=1e-6)
    # 远端 → -1（仍有梯度，这是它相对 tracking_lin_vel 的唯一意义）
    ctx = _ctx(1, commands=np.array([[5.0, 0, 0, 0, 0]]), body_vx=np.array([0.0]))
    got = float(BalanceInfantryJoystickEnv._reward_tracking_lin_vel_enhance(env, ctx)[0])
    # σ·10 的尺度下 err=5 已衰减到 exp(-10)，只剩 4.5e-5 的残差
    assert got == pytest.approx(-1.0, abs=1e-4)


def test_fudan_tracking_lin_vel_is_plain_gaussian_with_fixed_sigma() -> None:
    env = SimpleNamespace(_cfg=_cfg())
    ctx = _ctx(1, commands=np.array([[0.0, 0, 0, 0, 0]]), body_vx=np.array([0.0]))
    assert float(BalanceInfantryJoystickEnv._reward_fudan_tracking_lin_vel(env, ctx)[0]) == 1.0
    ctx = _ctx(1, commands=np.array([[0.5, 0, 0, 0, 0]]), body_vx=np.array([0.0]))
    got = float(BalanceInfantryJoystickEnv._reward_fudan_tracking_lin_vel(env, ctx)[0])
    assert got == pytest.approx(np.exp(-0.25 / SIGMA), abs=1e-6)


def test_fudan_base_height_matches_exp_minus_1000_scaled_1p5() -> None:
    env = SimpleNamespace(_cfg=_cfg())
    ctx = _ctx(
        2,
        base_height_above_ground=np.array([0.28, 0.30]),
        commands=np.array([[0, 0, 0, 0.28, 0], [0, 0, 0, 0.28, 0]]),
    )
    got = BalanceInfantryJoystickEnv._reward_fudan_base_height(env, ctx)
    assert float(got[0]) == pytest.approx(1.5, abs=1e-6)
    assert float(got[1]) == pytest.approx(np.exp(-0.02**2 * 1000.0) * 1.5, abs=1e-6)


def test_base_height_enhance_is_shifted_gaussian_with_sigma_0p01() -> None:
    env = SimpleNamespace(_cfg=_cfg())
    ctx = _ctx(
        2,
        base_height_above_ground=np.array([0.28, 0.38]),
        commands=np.array([[0, 0, 0, 0.28, 0], [0, 0, 0, 0.28, 0]]),
    )
    got = BalanceInfantryJoystickEnv._reward_base_height_enhance(env, ctx)
    assert float(got[0]) == 0.0
    # 高度误差 0.10 → e²/0.01 = 1 → exp(-1) - 1
    assert float(got[1]) == pytest.approx(np.exp(-1.0) - 1.0, abs=1e-6)


def test_fudan_nominal_state_has_no_leg_length_term() -> None:
    """复旦只罚 Δθ₀²；本环境默认项额外加了 10·ΔL₀²，复刻版不能带上。"""
    env = SimpleNamespace(_cfg=_cfg())
    ctx = _ctx(
        1,
        swing_lw_theta=np.array([0.1]),
        swing_rw_theta=np.array([0.3]),
        leg_l=np.array([0.20]),
        leg_r=np.array([0.35]),  # 腿长差很大，但不该产生额外惩罚
    )
    got = float(BalanceInfantryJoystickEnv._reward_fudan_nominal_state(env, ctx)[0])
    assert got == pytest.approx(0.2**2, abs=1e-6)


def test_fudan_lin_vel_z_penalizes_upward_too() -> None:
    """本环境默认项只罚向下且跳跃时置 0；复旦是无门控的 vz²。"""
    env = SimpleNamespace(_cfg=_cfg())
    ctx = SimpleNamespace(
        num_envs=3,
        linvel=np.array([[0, 0, 0.3], [0, 0, -0.3], [0, 0, 0.0]], dtype=np.float64),
        info={"commands": np.array([[0, 0, 0, 0, 1.0]] * 3, dtype=np.float64)},
    )
    got = BalanceInfantryJoystickEnv._reward_fudan_lin_vel_z(env, ctx)
    assert float(got[0]) == pytest.approx(0.09, abs=1e-6)  # 向上也罚
    assert float(got[1]) == pytest.approx(0.09, abs=1e-6)
    assert float(got[2]) == 0.0


def test_fudan_action_smooth_uses_leg_indices_only() -> None:
    """复旦原式是 actions[:2] + actions[3:5] 两段（左右腿），轮子不罚。

    复旦 dof 序 [lf, lr, lw, rf, rr, rw] → 两段合起来 = 四个腿关节、跳过轮子。
    本环境序 [lf, rf, lr, rr, lw, rw] → 对应索引 [0, 1, 2, 3]。
    """
    env = SimpleNamespace(_cfg=_cfg())
    last = np.zeros((1, 6))
    prev2 = np.zeros((1, 6))

    def smooth(cur):
        ctx = SimpleNamespace(
            num_envs=1,
            info={"current_actions": cur, "last_actions": last, "_prev2_actions": prev2},
        )
        return float(BalanceInfantryJoystickEnv._reward_fudan_action_smooth(env, ctx)[0])

    # 轮子（4, 5）动多大都不计
    wheels = np.zeros((1, 6))
    wheels[0, 4] = 1.0
    wheels[0, 5] = 1.0
    assert smooth(wheels) == 0.0
    # 四个腿关节各自都应计入，且单动一维 → (1-0+0)² = 1
    for j in (0, 1, 2, 3):
        cur = np.zeros((1, 6))
        cur[0, j] = 1.0
        assert smooth(cur) == pytest.approx(1.0), f"腿关节 {j} 未计入"
    # 两腿同时动 → 2
    both = np.zeros((1, 6))
    both[0, 0] = 1.0
    both[0, 3] = 1.0
    assert smooth(both) == pytest.approx(2.0)


def test_dof_pos_limits_penalizes_depth_beyond_limits() -> None:
    """两条腿都查：越下限 -(q-lower)、越上限 (q-upper)，轮子不查。"""
    env = SimpleNamespace(
        _cfg=_cfg(),
        _fudan_leg_limits=np.array(
            [[-2.27, 2.40], [-2.27, 2.40], [-2.62, 1.57], [-2.62, 1.57]], dtype=np.float64
        ),
    )
    # [lf, rf, lr, rr, lw, rw]：lf 越上限 0.10，lr 越下限 0.10，右腿与轮子不越限
    q = np.array([[2.50, 0.0, -2.72, 0.0, 9.9, 9.9]], dtype=np.float64)
    ctx = SimpleNamespace(num_envs=1, dof_pos=q)
    got = float(BalanceInfantryJoystickEnv._reward_dof_pos_limits(env, ctx)[0])
    assert got == pytest.approx(0.10 + 0.10, abs=1e-6)
    # 右腿也算
    q_r = np.array([[0.0, 2.50, 0.0, -2.72, 0.0, 0.0]], dtype=np.float64)
    ctx_r = SimpleNamespace(num_envs=1, dof_pos=q_r)
    got_r = float(BalanceInfantryJoystickEnv._reward_dof_pos_limits(env, ctx_r)[0])
    assert got_r == pytest.approx(0.10 + 0.10, abs=1e-6)
    # 轮子越限不计
    q_w = np.array([[0.0, 0.0, 0.0, 0.0, 9.9, -99.0]], dtype=np.float64)
    ctx_w = SimpleNamespace(num_envs=1, dof_pos=q_w)
    assert float(BalanceInfantryJoystickEnv._reward_dof_pos_limits(env, ctx_w)[0]) == 0.0


def test_resolve_leg_limits_maps_by_name_not_by_position() -> None:
    """``get_joint_range()`` 是「全部非 free 关节」顺序（本机 14 个，含 8 个被动连杆），
    而 ``dof_pos`` 只有 6 个主动关节。按位置取前两行会拿到被动关节的 [0, 0] 限位，
    让该项变成常数惩罚；必须按名字解析。
    """
    names = [
        "left_front_joint", "left_rear_joint", "right_front_joint", "right_rear_joint",
        "left_wheel_joint", "right_wheel_joint",
        "left_front_child1_joint", "left_front_child2_joint", "left_front_child3_joint",
        "left_rear_child1_joint",
        "right_front_child1_joint", "right_front_child2_joint", "right_front_child3_joint",
        "right_rear_child1_joint",
    ]
    limits = {
        "left_front_joint": [-2.27, 2.40], "right_front_joint": [-2.27, 2.40],
        "left_rear_joint": [-2.62, 1.57], "right_rear_joint": [-2.62, 1.57],
        "left_wheel_joint": [0.0, 0.0], "right_wheel_joint": [0.0, 0.0],
    }
    for name in names[6:]:  # 被动连杆关节：随动，无位置限位
        limits[name] = [0.0, 0.0]
    qpos0 = 7  # 自由基座占 qpos[0:7]
    addr = {name: qpos0 + i for i, name in enumerate(names)}

    fake_backend = SimpleNamespace(
        get_joint_range=lambda: np.array([limits[n] for n in names], dtype=np.float64),
        get_joint_dof_pos_indices=lambda ns: np.array([addr[n] for n in ns], dtype=np.int64),
    )
    env = SimpleNamespace(_backend=fake_backend)
    got = BalanceInfantryJoystickEnv._resolve_fudan_leg_limits(env)
    # 结果按 get_global_dtype()（float32）存储
    # 顺序 [lf, rf, lr, rr]；并且要按复旦的软限位口径收缩：
    # 硬限位 前腿 [-2.27, 2.40] / 后腿 [-2.62, 1.57] → m ± 0.5·r·0.97
    def soft(lo, hi, k=0.97):
        m, r = 0.5 * (lo + hi), hi - lo
        return [m - 0.5 * r * k, m + 0.5 * r * k]

    front, rear = soft(-2.27, 2.40), soft(-2.62, 1.57)
    assert np.allclose(got, [front, front, rear, rear], atol=1e-6)
