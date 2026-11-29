"""台阶攀爬事件（``stair_climb_success`` / ``stair_climb_retreat``）的状态机。

判据必须能区分三件事，这是本文件锁住的核心：

    爬上去：  back  ↓↓↓ 落到「进入时的」front0    → 成功
    退开：    front ↑↑↑ 升到「进入时的」back0     → 退开
    原地伸腿：back/front 都不动，只有 base_z 涨    → 什么都不算

为什么必须用**进入时刻冻结**的初值：``scan_*_above`` 数值越大表示该地形越低。若拿
**当前** front 当参照判成功，机器人退回低地面时前后点同样等高，会被误判成爬升成功。

为什么成功还要校验 ``base_z`` 抬升：腿长行程 0.13→0.361 m，原地伸直能把机体顶高
近 0.18 m；只看 ``back <= front0`` 会漏掉"扫描点碰巧贴上"的假成功。
"""

from types import SimpleNamespace

import numpy as np

from unilab.envs.locomotion.balance_infantry.joystick import BalanceInfantryJoystickEnv

DT = 0.01
FRONT_ON_LOW = 0.15  # 前点：地形高 → 离地高度小
BACK_ON_LOW = 0.25  # 后点：地形低 → 离地高度大
BASE_Z = 0.20


def _env(num_envs=1, **overrides):
    cfg = SimpleNamespace(
        stair_climb_min_diff=0.08,
        stair_climb_tol=0.02,
        stair_climb_hold_s=0.20,
        stair_climb_timeout_s=4.0,
        stair_climb_rise_frac=0.30,
        stair_climb_cooldown_s=1.0,
        stair_climb_terminate_on_timeout=True,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    env = object.__new__(BalanceInfantryJoystickEnv)
    env._cfg = SimpleNamespace(reward_config=cfg)
    env._num_envs = num_envs
    env._np_dtype = np.float64
    env._init_stair_climb_state()
    return env


def _run(env, front, back, base_z, on_stair=True):
    """逐步推进，返回 (每步事件, 终止掩码列表)。

    判定不看命令：进入是纯几何条件（台阶地形 + 前高后低），
    所以这里不需要传 cmd。
    """
    n = env._num_envs
    events, terms = [], []
    for i in range(len(front)):
        term = env._update_stair_climb(
            np.full(n, float(front[i])),
            np.full(n, float(back[i])),
            np.full(n, bool(on_stair)),
            np.full(n, float(base_z[i])),
            DT,
        )
        events.append(int(env._stair_event[0]))
        terms.append(bool(term[0]))
    return events, terms


def _approach(n=40):
    """先进入台阶状态：前高后低，高差 0.10 m > min_diff。"""
    return (
        [FRONT_ON_LOW] * n,
        [BACK_ON_LOW] * n,
        [BASE_Z] * n,
    )


def test_success_when_back_rises_to_frozen_front():
    env = _env()
    f, b, z = _approach()
    # 后点逐步抬到前点初值，机体同步抬高 5 cm
    for i in range(40):
        k = min(i / 20.0, 1.0)
        f.append(FRONT_ON_LOW)
        b.append(BACK_ON_LOW - 0.10 * k)
        z.append(BASE_Z + 0.05 * k)
    events, terms = _run(env, f, b, z)

    assert env._stair_stat_success == 1
    assert env._stair_stat_retreat == 0
    assert events.count(1) == 1  # 事件标志必须活到奖励结算
    assert not any(terms)


def test_retreat_is_not_success():
    """前点降回后点初值 = 退开，不能记成成功（用当前 front 当参照就会误判）。"""
    env = _env()
    f, b, z = _approach()
    for i in range(40):
        k = min(i / 20.0, 1.0)
        f.append(FRONT_ON_LOW + 0.10 * k)  # 前点地形变低 → 离地高度变大
        b.append(BACK_ON_LOW)
        z.append(BASE_Z)
    events, terms = _run(env, f, b, z)

    assert env._stair_stat_retreat == 1
    assert env._stair_stat_success == 0
    assert events.count(2) == 1
    assert not any(terms)


def test_timeout_terminates_episode():
    env = _env()
    n = 500  # > timeout_s / DT = 400
    events, terms = _run(
        env,
        [FRONT_ON_LOW] * n,
        [BACK_ON_LOW] * n,
        [BASE_Z] * n,
    )

    assert env._stair_stat_timeout == 1
    assert env._stair_stat_success == 0
    assert events.count(3) == 1
    # 超时那一刻返回终止掩码，之后状态已清空
    first = terms.index(True)
    assert first == 400
    assert env._stair_stat_entered == 1


def test_timeout_without_termination_switch():
    env = _env(stair_climb_terminate_on_timeout=False)
    n = 500
    _, terms = _run(env, [FRONT_ON_LOW] * n, [BACK_ON_LOW] * n, [BASE_Z] * n)

    assert env._stair_stat_timeout == 1
    assert not any(terms)


def test_no_trigger_on_flat_ground():
    env = _env()
    f, b, z = [FRONT_ON_LOW] * 100, [FRONT_ON_LOW] * 100, [BASE_Z] * 100
    events, terms = _run(env, f, b, z)

    assert env._stair_stat_entered == 0
    assert not any(events)
    assert not any(terms)


def test_no_trigger_on_non_stair_terrain():
    """平地/起伏地形的扫描差会被地形起伏偶尔推过门限，必须靠地形掩码挡住。"""
    env = _env()
    f, b, z = _approach()
    events, _ = _run(env, f, b, z, on_stair=False)

    assert env._stair_stat_entered == 0
    assert not any(events)


def test_entry_is_geometry_only_and_ignores_command():
    """进入不看 cmd_vx：只要扫到台阶就进入判定，否则会觉得判据失效。"""
    env = _env()
    f, b, z = _approach()
    events, _ = _run(env, f, b, z)

    assert env._stair_stat_entered == 1
    assert not any(events)


def test_leaving_stair_terrain_counts_as_dropped():
    """离开台阶地形是静默退出：不罚、不计事件，但要有计数便于核对。"""
    env = _env()
    f, b, z = _approach()
    _run(env, f, b, z)  # 进入
    assert env._stair_stat_entered == 1

    _run(env, f[:5], b[:5], z[:5], on_stair=False)  # 掉出台阶地形
    assert env._stair_stat_dropped == 1
    assert env._stair_stat_success == 0
    assert env._stair_stat_retreat == 0
    assert env._stair_stat_timeout == 0


def test_pure_leg_extension_is_not_success():
    """机体抬高 20 cm 但后扫描点没上来 → 不是爬升成功。"""
    env = _env()
    f, b, z = _approach()
    for i in range(40):
        f.append(FRONT_ON_LOW)
        b.append(BACK_ON_LOW)  # 后点不动
        z.append(BASE_Z + 0.20 * min(i / 20.0, 1.0))
    events, terms = _run(env, f, b, z)

    assert env._stair_stat_success == 0
    assert env._stair_stat_entered == 1
    assert not any(terms)


def test_cooldown_blocks_immediate_reentry():
    """事件结束后 1 s 内不重新进入，避免同一个台阶连续刷分。"""
    env = _env()
    f, b, z = _approach()
    for i in range(40):  # 完成一次成功
        k = min(i / 20.0, 1.0)
        f.append(FRONT_ON_LOW)
        b.append(BACK_ON_LOW - 0.10 * k)
        z.append(BASE_Z + 0.05 * k)
    _run(env, f, b, z)
    assert env._stair_stat_success == 1

    # 冷却期内重新给出「前高后低」不应进入
    f2, b2, z2 = _approach(n=20)
    _run(env, f2, b2, z2)
    assert env._stair_stat_entered == 1

    # 冷却 1 s 之后可以再次进入
    f3, b3, z3 = _approach(n=200)
    _run(env, f3, b3, z3)
    assert env._stair_stat_entered == 2
