"""BalanceInfantryJumpPower 轮子功率模型回归。

约束：
  - ``P̂ = τ·ω + c_cu·τ² + c_ω·ω² + c0``，单轮先 relu 再相加（与实机 power.c 一致）；
  - ``wheel_power_limit`` 只罚超限：``P̂ ≤ limit*(1+margin)`` 时奖励恒为 0；
  - 系数默认值来自实机 power.c（``c_cu = k2/to_tor²``、``c0 = k3``），
    ``c_cu=1.372``、``c0=1.45`` 下 τ=4 N·m、ω=0 时两轮应为 46.8 W。
"""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco", reason="mujoco not installed")

from unilab.envs.locomotion.common.rewards import run_reward_dispatch  # noqa: E402

try:  # pragma: no cover - 平台相关
    from mujoco.batch_env import BatchEnvPool as _BatchEnvPool  # noqa: F401
except Exception:  # pragma: no cover
    pytest.skip("mujoco.batch_env not available", allow_module_level=True)

from unilab.base.registry import ensure_registries  # noqa: E402


def _make_env(num_envs: int = 1):
    ensure_registries()
    from unilab.base import registry

    return registry.make("BalanceInfantryJumpPower", sim_backend="mujoco", num_envs=num_envs)


def _power_ctx(ratio: float) -> SimpleNamespace:
    return SimpleNamespace(
        info={"wheel_power_ratio": np.array([ratio], dtype=np.float64)},
        num_envs=1,
    )


def test_wheel_power_reward_is_two_segment_quadratic() -> None:
    """分段：P̂/P_max ≤ soft 不罚；> soft 二次罚，且到 100% 上限时恰为 1.0。"""
    env = _make_env()
    try:
        assert "wheel_power_limit" in env._reward_fns, "wheel_power_limit 未注册"

        fn = env._reward_fns["wheel_power_limit"]
        soft = env._cfg.reward_config.wheel_power_soft_ratio
        span = 1.0 - soft

        assert fn(_power_ctx(0.0))[0] == 0.0
        assert fn(_power_ctx(0.5))[0] == 0.0, "不罚段必须为 0"
        assert fn(_power_ctx(soft))[0] == pytest.approx(0.0, abs=1e-12)

        # 罚段：u = (ratio - soft) / (1 - soft)，惩罚 = u²
        for ratio in (soft + 0.05, 0.95, 1.0, 1.2, 1.5):
            u = (ratio - soft) / span
            assert fn(_power_ctx(ratio))[0] == pytest.approx(u * u, rel=1e-5), f"ratio={ratio}"

        assert fn(_power_ctx(1.0))[0] == pytest.approx(1.0, rel=1e-5), "到上限惩罚应为 1.0"
        assert fn(_power_ctx(1.5))[0] > fn(_power_ctx(1.0))[0], "超限后应快速增长"

        reward = run_reward_dispatch(
            scales={"wheel_power_limit": -2.0},
            fns=env._reward_fns,
            ctx=_power_ctx(1.5),
            info={},
            enable_log=False,
            ctrl_dt=0.01,
        )
        assert np.all(np.isfinite(reward))
        # run_reward_dispatch 返回 weighted * ctrl_dt（与上面传入的 0.01 一致）
        expect = -2.0 * ((1.5 - soft) / span) ** 2 * 0.01
        assert reward[0] == pytest.approx(expect, rel=1e-5)
    finally:
        env.close()


def test_wheel_power_formula_matches_power_c_coefficients() -> None:
    """τ=4 N·m、ω=0 的堵转点：P = 2*(c_cu*16 + c0) = 46.8 W。"""
    env = _make_env()
    try:
        rc = env._cfg.reward_config
        tau = 4.0
        p_one = rc.wheel_power_cu * tau ** 2 + rc.wheel_power_const
        assert rc.wheel_power_omega2 == 0.0, "默认 omega2 应为 0"
        assert p_one == pytest.approx(23.402, rel=1e-6)

        # 机械项系数必须恰为 1.0（P = τ·ω 定义）：τ=1 N·m、ω=10 rad/s → 单轮 10+1.372+1.45
        tau_move, omega = 1.0, 10.0
        p_move = tau_move * omega + rc.wheel_power_cu * tau_move ** 2 + rc.wheel_power_const
        assert p_move == pytest.approx(12.822, rel=1e-6)
        assert rc.wheel_power_omega2 * omega ** 2 < 0.05, "ω² 项量级应可忽略"
        assert 2 * p_one == pytest.approx(46.804, rel=1e-6)
    finally:
        env.close()


def test_power_obs_has_limit_and_actual_channels() -> None:
    """actor obs 31 维：第 9 维 P_max/P_ref（cmd 之后，per-env 命令），末维 P̂/P_ref。"""
    env = _make_env(num_envs=8)
    try:
        rc = env._cfg.reward_config
        rc.wheel_power_cmd_random = True
        rc.wheel_power_limit_min = 70.0
        rc.wheel_power_limit_max = 120.0
        assert rc.wheel_power_ref == pytest.approx(100.0)
        assert env.obs_groups_spec["obs"] == 31

        obs, _ = env.reset(np.arange(8))
        assert np.asarray(obs["obs"]).shape[1] == 31
        cmd_w = np.asarray(env._wheel_power_cmd, dtype=float)
        assert np.all(cmd_w >= 70.0) and np.all(cmd_w <= 120.0)
        assert np.ptp(cmd_w) > 0.0, "P_max 命令应当逐 env 随机"

        def scale(raw: np.ndarray, idx: int) -> np.ndarray:
            if env._cfg.obs_manual_norm:
                return (raw - float(env._obs_mean[idx])) / (float(env._obs_std[idx]) + 1e-4)
            return raw

        ok_cmd = ok_act = False
        hist_act: list[np.ndarray] = []
        for _ in range(6):
            st = env.step(np.zeros((8, 6)))
            o = np.asarray(st.obs["obs"])
            assert o.shape[1] == 31 and np.all(np.isfinite(o))
            exp_cmd = scale(np.clip(np.asarray(st.info["wheel_power_cmd"]).reshape(-1) / 100.0, -3, 3), 9)
            ok_cmd = ok_cmd or np.allclose(o[:, 9], exp_cmd, atol=1e-5)
            hist_act.append(scale(np.clip(np.asarray(st.info["wheel_power"]) / 100.0, -3, 3), -1))
            ok_act = ok_act or any(np.allclose(o[:, -1], v, atol=1e-5) for v in hist_act)
        assert ok_cmd, f"第 9 维不是 P_max/100：{o[:, 9][:3]} vs {exp_cmd[:3]}"
        assert ok_act, f"末维不是 P̂/100：{o[:, -1][:3]}"
    finally:
        env.close()
