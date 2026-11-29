"""命令课程：更新节奏按 env reset，且与 num_envs / 全局窗口解耦。"""

from types import SimpleNamespace

import numpy as np

from unilab.envs.locomotion.common.curriculum import CurriculumManager


def _cfg(threshold: int = 2, threshold_bad: int = 4) -> SimpleNamespace:
    return SimpleNamespace(
        commands=SimpleNamespace(
            vel_limit=[[-3.0, 0.0, -5.0], [3.0, 0.0, 5.0]],
            cmd_curriculum_enabled=True,
            initial_vel_range=[-1.0, 1.0],
            initial_yaw_range=1.0,
            cmd_curriculum_sustain_threshold=threshold,
            cmd_curriculum_sustain_threshold_bad=threshold_bad,
            jump_curriculum_enabled=False,
        ),
        reward_config=SimpleNamespace(
            tracking_sigma_lin=0.25,
            tracking_sigma_ang=0.25,
            tracking_sigma_yaw=0.25,
            jump_curriculum_height_threshold=0.03,
        ),
        domain_rand=None,
    )


def _reset(cm: CurriculumManager, env_id: int, tracking: float, steps: int = 10) -> None:
    n = cm._num_envs
    ids = np.array([env_id], dtype=np.int64)
    tracking_sum = np.zeros(n, dtype=np.float64)
    tracking_sum[ids] = tracking * steps
    steps_arr = np.full(n, steps, dtype=np.float64)
    zeros = np.zeros(n, dtype=np.float64)
    cm.on_reset(ids, zeros, zeros, zeros, zeros, steps_arr, zeros, zeros, zeros, tracking_sum)


def test_num_envs_does_not_change_update_trigger() -> None:
    small = CurriculumManager(_cfg(threshold=1), 8)
    large = CurriculumManager(_cfg(threshold=1), 2048)
    _reset(small, 0, 0.9)
    _reset(large, 0, 0.9)

    assert small.cmd_vel_range_env[0, 1] > 1.0
    assert large.cmd_vel_range_env[0, 1] > 1.0


def test_promotion_uses_configured_per_env_sustain_threshold() -> None:
    cm = CurriculumManager(_cfg(threshold=3), 8)
    start = float(cm.cmd_vel_range_env[0, 1])

    _reset(cm, 0, 0.9)
    _reset(cm, 0, 0.9)
    assert float(cm.cmd_vel_range_env[0, 1]) == start

    _reset(cm, 0, 0.9)
    assert float(cm.cmd_vel_range_env[0, 1]) > start


def test_demotion_uses_configured_per_env_bad_threshold() -> None:
    cm = CurriculumManager(_cfg(threshold=1, threshold_bad=3), 8)
    _reset(cm, 0, 0.9)
    high = float(cm.cmd_vel_range_env[0, 1])
    assert high > 1.0

    _reset(cm, 0, 0.0)
    _reset(cm, 0, 0.0)
    assert float(cm.cmd_vel_range_env[0, 1]) == high

    _reset(cm, 0, 0.0)
    assert float(cm.cmd_vel_range_env[0, 1]) < high


def _cfg_reclaim(
    promote_step: float = 0.05,
    demote_step: float = 0.25,
    initial_vel_range: tuple[float, float] = (-2.0, 2.0),
    threshold: int = 1,
    threshold_bad: int = 1,
) -> SimpleNamespace:
    cfg = _cfg(threshold=threshold, threshold_bad=threshold_bad)
    cfg.commands.cmd_curriculum_mode = "reclaim"
    cfg.commands.cmd_curriculum_promote_step = promote_step
    cfg.commands.cmd_curriculum_demote_step = demote_step
    cfg.commands.initial_vel_range = list(initial_vel_range)
    return cfg


def test_reclaim_starts_from_initial_range_and_narrows_on_failure() -> None:
    """reclaim：从 initial_vel_range 起步，失败按固定步长收窄，最窄收到 ±1.0。"""
    cm = CurriculumManager(_cfg_reclaim(demote_step=0.25), 8)

    # 起点是 initial_vel_range ±2.0，不是 vel_limit ±3.0
    assert float(cm.cmd_vel_range_env[0, 1]) == 2.0
    assert float(cm.cmd_vel_range_env[0, 0]) == -2.0
    assert float(cm.cmd_yaw_range_env[0, 1]) == 1.0

    _reset(cm, 0, 0.0)  # 失败一次收窄 0.25
    assert abs(float(cm.cmd_vel_range_env[0, 1]) - 1.75) < 1e-6
    assert abs(float(cm.cmd_vel_range_env[0, 0]) + 1.75) < 1e-6
    assert float(cm.cmd_yaw_range_env[0, 1]) == 1.0  # 收窄到起点以下不压 yaw

    for _ in range(20):  # 一路收到地板 ±1.0 就停住
        _reset(cm, 0, 0.0)
    assert float(cm.cmd_vel_range_env[0, 1]) == 1.0
    assert float(cm.cmd_vel_range_env[0, 0]) == -1.0
    assert float(cm.cmd_yaw_range_env[0, 1]) == 1.0


def test_reclaim_widens_on_success_and_caps_at_vel_limit() -> None:
    cm = CurriculumManager(_cfg_reclaim(promote_step=0.05), 8)
    _reset(cm, 0, 0.9)  # 成功一次 +0.05
    assert abs(float(cm.cmd_vel_range_env[0, 1]) - 2.05) < 1e-6

    for _ in range(200):
        _reset(cm, 0, 0.9)
    assert float(cm.cmd_vel_range_env[0, 1]) == 3.0  # 封顶在 vel_limit
    assert float(cm.cmd_vel_range_env[0, 0]) == -3.0
    assert float(cm.cmd_yaw_range_env[0, 1]) == 5.0  # yaw 随进度到顶


def test_reclaim_yaw_interpolates_with_vx_progress() -> None:
    """yaw = init_yaw + (vx-vx_init)/(vx_max-vx_init) * (yaw_max-init_yaw)。"""
    cm = CurriculumManager(_cfg_reclaim(promote_step=0.1), 8)
    assert float(cm.cmd_yaw_range_env[0, 1]) == 1.0

    # 5 次成功 → vx=±2.5，进度 (2.5-2.0)/(3.0-2.0)=0.5 → yaw = 1 + 0.5*(5-1) = 3.0
    for _ in range(5):
        _reset(cm, 0, 0.9)
    assert abs(float(cm.cmd_vel_range_env[0, 1]) - 2.5) < 1e-5
    assert abs(float(cm.cmd_yaw_range_env[0, 1]) - 3.0) < 1e-5
    assert abs(float(cm.cmd_yaw_range_env[0, 0]) + 3.0) < 1e-5


def test_expand_mode_unchanged_by_default() -> None:
    """不写 cmd_curriculum_mode 时仍是旧的 expand 行为（jumpvf 等任务依赖它）。"""
    cm = CurriculumManager(_cfg(threshold=1), 8)
    assert cm._cmd_curriculum_mode == "expand"
    assert float(cm.cmd_vel_range_env[0, 1]) == 1.0
    _reset(cm, 0, 0.9)
    assert float(cm.cmd_vel_range_env[0, 1]) > 1.0
    assert float(cm.cmd_yaw_range_env[0, 1]) > 1.0
