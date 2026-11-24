from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from unilab.dtype_config import get_global_dtype
from unilab.envs.common.rotation import np_wrap_to_pi, np_yaw_from_quat

# 前向测距辅助（step_height_assist）区分的两类"前方地形抬高"。
# 台阶是离散的立面（测距接近 0），坡道是连续的斜面（测距随坡度变化），
# 同一个阈值的含义完全不同，所以阈值允许按类别单独配置。
STEP_ASSIST_STAIR_TYPES: tuple[str, ...] = (
    "pyramid_stairs",
    "pyramid_stairs_inv",
    "box_pyramid_stairs",
    "box_pyramid_stairs_inv",
)
STEP_ASSIST_SLOPE_TYPES: tuple[str, ...] = ("hf_pyramid_slope", "hf_pyramid_slope_inv")


@dataclass
class Commands:
    vel_limit: list[list[float]] = field(
        default_factory=lambda: [
            [-0.6, -0.4, -0.8],  # [vx_min, vy_min, vyaw_min]
            [1.0, 0.4, 0.8],  # [vx_max, vy_max, vyaw_max]
        ]
    )
    initial_vel_range: list[float] = field(default_factory=lambda: [-0.2, 0.2])
    initial_yaw_range: float = 1.0
    cmd_curriculum_enabled: bool = True
    jump_curriculum_enabled: bool = True
    # 跳跃总开关。False = 永不发出 cmd_jump（resample / auto_jump 两条路径都关掉），
    # 所有以 cmd_jump>0.5 或 jump_in_progress 为门控的奖励自动恒为 0。
    # 注意它和 jump_curriculum_enabled 不是一回事：后者只决定"要不要等跳跃课程解锁"，
    # 取 False 反而意味着"不用等，一直允许跳"。
    jump_enabled: bool = True
    auto_jump_threshold: float = 0.0   # 测距触发自动跳跃阈值 (m)，>0 启用
    auto_jump_hold_time: float = 0.4   # 自动跳跃触发后 cmd_jump 保持时长 (s)
    auto_jump_cooldown: float = 1.0    # 两次自动跳跃触发的最小间隔 (s)
    step_height_assist_threshold: float = 0.0  # 前向测距 < 该值(m) 视为前方地形抬高。台阶用它，也是总开关（0 = 全关）
    step_height_assist_threshold_slope: float | None = None  # 坡道专用阈值 (m)；None = 沿用上面，0 = 只关坡道
    step_height_assist_bias: float = 0.10      # 检测到台阶后 height_cmd 的抬升量 (m)
    step_height_assist_hold_time: float = 1.5  # 抬升保持时长 (s)，到期自动恢复原命令
    step_height_assist_rate: float = 0.4       # height_cmd 逼近目标的速率上限 (m/s)，防一步跳变
    # 台阶/上坡辅助生效的地形类型。默认台阶 + 坡道（两者都是"前方地形抬高"）；
    # 碎石陡凸起可自行加 "random_rough"，但会随每个凸起反复抬升，需配合调大阈值。
    step_height_assist_terrain_types: list[str] = field(
        default_factory=lambda: list(STEP_ASSIST_STAIR_TYPES) + list(STEP_ASSIST_SLOPE_TYPES)
    )
    cmd_curriculum_sustain_threshold: int = 4
    cmd_curriculum_sustain_threshold_bad: int = 4
    cmd_curriculum_eval_steps: int = 2000
    """速度课程评估窗口（env steps）；窗口内只统计 tracking，不按 episode 数触发。"""
    cmd_curriculum_min_cmd_speed: float = 0.0
    """只让 episode 平均 |cmd_vx| 超过该阈值的 episode 参与升/降速判定（0 = 不筛选）。

    置 0 时原地自转（vx=0）和站立 episode 也参与判定：它们天然 tracking≈1，
    会把速度范围一路推高，与策略真实可达速度脱钩。>0 时这类 episode 不参与
    升/降速，只把连续计数清零。
    """
    cmd_curriculum_mode: str = "expand"
    """速度课程方向。两种模式都从 ``initial_vel_range`` / ``initial_yaw_range`` 起步。

    ``expand``（默认）：成功按 ``high*0.2`` 等比放宽、失败等比收窄 —— "会了才给"，
    大速度要等课程一路解锁。

    ``reclaim``：对齐复旦 ``legged_robot.update_command_curriculum`` —— 失败时每侧收窄固定
    ``cmd_curriculum_demote_step``（最窄收到 ±1.0），成功时每侧放宽固定
    ``cmd_curriculum_promote_step``（最宽回 ``vel_limit``）。宽度由"能扛住多快"决定而不是
    由"多久没崩"决定，失败会立刻把该 env 的命令区间拉回可完成的水平。
    yaw 范围随 vx 从起点到 ``vel_limit`` 的进度线性插值到 ``vel_limit`` 的 yaw 上限。
    """
    cmd_curriculum_promote_step: float = 0.05
    """``reclaim`` 模式下每次成功晋级放宽的幅度 (m/s)，复旦取 0.05。"""
    cmd_curriculum_demote_step: float = 0.25
    """``reclaim`` 模式下每次失败收窄的幅度 (m/s)，复旦取 0.25。"""
    # ── 指令分块：按 env 划分 normal / dash / spin 三种采样区间 ──
    # dash_rel_envs + spin_rel_envs 之和应 < 1；剩余比例走 normal。
    # 三者互斥分配，所以同一策略里样本配比可控，不再靠"大 yaw 顺手把 vx 清零"实现自转。
    cmd_buckets_enabled: bool = False
    normal_yaw_limit: float = 3.0
    """normal 分块的 |yaw| 上限（rad/s），与课程 yaw 范围取较小值。
    『|yaw|>3 → cmd_vx 清零』的老规则已移除，normal 的 vx/yaw 独立采样、互不影响。"""
    dash_rel_envs: float = 0.0
    """dash 分块占比（0 = 关闭）。dash 的采样区间由 ``dash_range_mode`` 决定：
    ``slice``/``density`` 从该 env 的课程上界等比切出（仍受课程限制），只有
    ``absolute`` 直接读 ``dash_lin_vel_ranges``、绕过课程。"""
    dash_start_steps: int = 0
    """dash 分块生效的 env step（0 = 立即；每 iter = num_steps_per_env 步）。"""
    dash_yaw_ranges: list[list[float]] = field(
        default_factory=lambda: [[-1.0, 1.0]]
    )
    dash_lin_vel_ranges: list[list[float]] = field(
        default_factory=lambda: [[1.8, 2.8], [-2.8, -1.8]]
    )
    dash_range_mode: str = "slice"
    """dash 的 vx 取值方式。

    ``slice``   ：在课程对称范围的上 ``1-dash_slice_low_frac`` 段均匀采样，
                  形状仍是矩形（和 absolute 一样），但区间随课程等比伸缩，
                  不会在阈值附近塌成一个点；课程满量程时等于 ``[1.8, 2.8]``。
    ``absolute``：在 dash_lin_vel_ranges 里（先 clip 进课程范围）均匀采样。
    ``density`` ：按 ``p(|vx|) ∝ |vx|^dash_power`` 采样（偏高速，形状非矩形）。
    """
    dash_slice_low_frac: float = 0.642857
    """slice 模式下区间下界占课程上限的比例（0.642857 = 1.8/2.8，满量程时正好 1.8）。"""
    dash_power: float = 3.0
    """density 模式的幂次 k：k 越大越偏向高速（k=3 → 均值 0.8·hi）。"""
    spin_rel_envs: float = 0.0
    """spin 分块占比（0 = 关闭）：vx 强制 0、yaw 从 spin_yaw_ranges 采样。"""
    spin_yaw_ranges: list[list[float]] = field(
        default_factory=lambda: [[3.5, 7.5], [-7.5, -3.5]]
    )
    height_limit: list[float] = field(default_factory=lambda: [0.28, 0.32])
    jumph_range: list[float] = field(default_factory=lambda: [0.0, 0.3])
    resampling_time: float = 0.0
    heading_command: bool = False
    heading_range: list[float] = field(default_factory=lambda: [-3.14, 3.14])
    heading_control_stiffness: float = 0.5
    rel_standing_envs: float = 0.0
    stair_min_vx: float = 0.5
    """台阶地形上 vx 的**硬下界**（默认 0.5 m/s，只向前，不给后退/原地磨蹭）。

    上界不在这里控制，跟随该 env 的速度课程。
    """

    stair_yaw_limit: float = 3.141592653589793
    """台阶地形上 |yaw| 命令范围（默认 π），转向目标放满。"""

    stair_min_abs_vx_frac: float = 0.5
    """台阶地形上把 ``|vx|`` 抬离 0 的最小幅度比例（0 = 关闭）。

    台阶地形（``pyramid_stairs`` / ``pyramid_stairs_inv``）上速度太小冲不上去，
    所以采样后把 ``|vx|`` 抬到至少该比例 × 该 env 当前课程范围的幅度上限
    ``max(|vx_low|, |vx_high|)``，符号沿用采样值。用比例而不是绝对值，是因为
    每个 env 的速度命令范围由各自的课程决定，各不相同。
    """


def sample_velocity_commands(
    rng: np.random.Generator, num_samples: int, low: np.ndarray, high: np.ndarray
) -> np.ndarray:
    return np.asarray(
        rng.uniform(low=low, high=high, size=(num_samples, 3)), dtype=get_global_dtype()
    )


def zero_small_xy_commands(commands: np.ndarray, *, threshold: float = 0.2) -> None:
    """Zero ``commands[:, :2]`` in-place wherever its norm is below ``threshold``."""
    moving = np.linalg.norm(commands[:, :2], axis=1) > threshold
    commands[:, :2] *= moving[:, None]


def sample_heading_commands(env: Any, num_samples: int) -> np.ndarray:
    """Uniformly sample heading targets from ``env.cfg.commands.heading_range``."""
    heading_range = np.asarray(env.cfg.commands.heading_range, dtype=get_global_dtype())
    if heading_range.shape != (2,):
        raise ValueError(f"commands.heading_range must have shape (2,), got {heading_range.shape}")
    low, high = float(np.min(heading_range)), float(np.max(heading_range))
    return np.asarray(np.random.uniform(low, high, size=(num_samples,)), dtype=get_global_dtype())


def apply_heading_yaw_feedback(
    commands: np.ndarray,
    base_quat: np.ndarray,
    heading_commands: np.ndarray,
    *,
    stiffness: float,
    clip: float = 2.0,
) -> None:
    """In-place P-control on heading error → ``commands[:, 2]`` (yaw rate)."""
    heading = np_yaw_from_quat(base_quat)
    commands[:, 2] = np.clip(stiffness * np_wrap_to_pi(heading_commands - heading), -clip, clip)