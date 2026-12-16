from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
from collections import deque

import numpy as np
import time
import mujoco

from unilab.assets import ASSETS_ROOT_PATH
from unilab.base import registry
from unilab.base.scene import SceneCfg, TerrainSceneCfg
from unilab.base.backend import create_backend
from unilab.base.np_env import NpEnvState
from unilab.dtype_config import get_global_dtype
from unilab.envs.common.rotation import np_quat_mul, np_quat_apply, np_yaw_to_quat, np_yaw_from_quat, np_wrap_to_pi
from unilab.dr import DomainRandomizationCapabilities, ResetPlan, IntervalRandomizationPlan, ResetRandomizationPayload
from unilab.dr.dr_utils import build_interval_push_plan, validate_interval_push_support, zero_actions

from unilab.envs.locomotion.common.commands import (
    STEP_ASSIST_SLOPE_TYPES,
    STEP_ASSIST_STAIR_TYPES,
    Commands,
    apply_abs_vx_floor,
    zero_small_xy_commands,
)
from unilab.envs.locomotion.common.domain_rand import DomainRandConfig
from unilab.envs.locomotion.common.curriculum import CurriculumManager
from unilab.envs.locomotion.common.dr_provider import LocomotionDRProvider
from unilab.envs.locomotion.common import rewards as common_rewards
from unilab.envs.locomotion.common.rewards import (
    RewardContext,
    run_reward_dispatch,
)
from unilab.envs.locomotion.common.height_scan import (
    HeightScanConfig,
    combined_base_height_from_scan,
    height_scan_obs,
    init_height_scan_sensor,
    raw_height_scan_obs,
    terrain_height_below_base,
    terrain_out_of_bounds,
)
from unilab.envs.locomotion.common.terrain_spawn import (
    BaseSpawnManager,
    TerrainCurriculumCfg,
    TerrainSpawnManager,
)
from unilab.terrains import (
    SubTerrainCfg,
    TerrainGeneratorCfg,
    flat,
    hf_pyramid_slope,
    hf_pyramid_slope_inv,
    plateau,
    pyramid_stairs,
    pyramid_stairs_inv,
    random_rough,
    wave_terrain,
    box_plateau,
    box_pyramid_stairs,
    box_pyramid_stairs_inv,
)

from unilab.envs.locomotion.balance_infantry.base import (
    JOINT_LIMITS,
    NUM_BALANCE_ACTIONS,
    NUM_LEG_ACTIONS,
    NUM_WHEEL_ACTIONS,
    WHEEL_JOINT_INDICES,
    WHEEL_RADIUS,
    WHEELBASE,
    BalanceInfantryBaseCfg,
    BalanceInfantryBaseEnv,
    forward_kinematics_fivebar,
    vmc_feedforward_torques_no_ramp,
    vmc_mapping_fivebar,
    compute_vmc_torques_fivebar,
    compute_balance_motor_ctrl,
)


# =====================================================================
# 离地判定
# =====================================================================

# 接触力阈值（牛顿）。轮子/腿用同一个阈值，base 用更小的值：
# base 只有真正撞地时才有非零读数，1e-3 足以区分"没碰"和"轻擦"。

# 机器人 XML 里所有腿部接触传感器（左右各 7 个连杆：大腿/小腿/连杆 1/2 等）。
# was_in_flight 要求这些**全部**无接触，避免"腿撑地/蹭地"被当成腾空。
LEG_CONTACT_SENSOR_FIELDS: tuple[str, ...] = (
    "left_front_leg_contact_force",
    "left_front_leg1_contact_force",
    "left_front_child1_leg_contact_force",
    "left_rear_leg_contact_force",
    "left_rear_leg2_contact_force",
    "left_rear_child1_leg1_contact_force",
    "left_rear_child1_leg2_contact_force",
    "right_front_leg_contact_force",
    "right_front_leg1_contact_force",
    "right_front_child1_leg_contact_force",
    "right_rear_leg_contact_force",
    "right_rear_leg2_contact_force",
    "right_rear_child1_leg1_contact_force",
    "right_rear_child1_leg2_contact_force",
)


# =====================================================================
# 配置类
# =====================================================================


@dataclass
class BalanceInfantryJumpSensor:
    gyro: str = "gyro"
    accel: str = "accel"
    local_linvel: str = "local_linvel"
    upvector: str = "upvector"
    base_height_rangefinder: str = "base_height_rangefinder"
    base_pos: str = "base_pos"
    right_wheel: str = "right_wheel_pos"
    left_wheel: str = "left_wheel_pos"
    left_wheel_contact_force: str = "left_wheel_contact_force"
    right_wheel_contact_force: str = "right_wheel_contact_force"
    base_body_contact_force: str = "base_body_contact_force"
    base_center_contact_force: str = "base_center_contact_force"
    left_front_leg_contact_force: str = "left_front_leg_contact_force"
    left_front_child1_leg_contact_force: str = "left_front_child1_leg_contact_force"
    left_front_leg1_contact_force: str = "left_front_leg1_contact_force"
    left_rear_child1_leg2_contact_force: str = "left_rear_child1_leg2_contact_force"
    left_rear_leg_contact_force: str = "left_rear_leg_contact_force"
    left_rear_leg2_contact_force: str = "left_rear_leg2_contact_force"
    left_rear_child1_leg1_contact_force: str = "left_rear_child1_leg1_contact_force"
    right_front_leg_contact_force: str = "right_front_leg_contact_force"
    right_front_child1_leg_contact_force: str = "right_front_child1_leg_contact_force"
    right_front_leg1_contact_force: str = "right_front_leg1_contact_force"
    right_rear_child1_leg2_contact_force: str = "right_rear_child1_leg2_contact_force"
    right_rear_leg_contact_force: str = "right_rear_leg_contact_force"
    right_rear_leg2_contact_force: str = "right_rear_leg2_contact_force"
    right_rear_child1_leg1_contact_force: str = "right_rear_child1_leg1_contact_force"


@dataclass
class BalanceRewardConfig:
    """Balance 奖励配置 —— 参考 go2w/go2/g1 的标准设计：scales + fns(ctx) + dispatch。

    设计原则：
      - 量级差 < 1000 倍（避免 base_height=-3000 这种独大）
      - 高度 / 姿态用 square(z_err) 线性惩罚（标准形式，不是高斯）
      - 速度追踪用标准高斯 exp(-err²/sigma²)
      - 无离散脉冲惩罚（termination）
      - alive 给小正分替代"别死"的激励
    """

    clip_range: float = 0.0
    clip_ranges: dict[str, float] = field(default_factory=dict)
    torque_limit_start: float = 0.9
    """力矩软壁垒起点（``torque_limit_soft`` 用）。

    ``ratio = |τ − bias| / half`` 超过 ``torque_limit_start`` 之后二次增长，比值到 1.0
    （电机满输出）时单个关节贡献 1.0。0.9 = 留 10% 余量（腿 half=40 → 36 N·m 起罚，
    轮 half=4 → 3.6 N·m 起罚）。``(bias, half)`` 在 init 时由
    ``backend.get_actuator_force_range()`` 反解一次（冷路径）。
    """

    torque_limit_soft_legs_only: bool = True
    """``torque_limit_soft`` 是否只作用于四条腿（默认 True = 轮子不参与）。

    轮子的电气约束已由 ``_apply_wheel_power_limit`` 负责（超 P_max 等比削力矩），
    机械夹紧由 ``_ctrl_upper`` 的 ±4 N·m 兜住；再叠一条软壁垒等于对同一个限幅罚两次，
    而且跑起来时功率投影早把轮到力矩压到 1–2 N·m，那段 3.8→4.0 只在 v ≲ 0.21 m/s 才有意义。
    """

    scales: dict[str, float] = field(
        default_factory=lambda: {
            # ── 主任务 ──────────────────────────────
            "tracking_lin_vel": 0.0,
            "tracking_lin_vel_enhance": 0.0,
            "tracking_ang_vel": 0.0,
            "tracking_ang_vel_enhance": 0.0,
            "body_accel_tracking": 0.0,
            # ── 姿态 / 高度 ──────────────────
            "orientation": 0.0,
            "roll": 0.0,
            "pitch": 0.0,
            "base_height": 0.0,
            "lin_vel_z": 0.0,
            "ang_vel_xy": 0.0,
            # ── 腿 / 对称 ───────────────────
            "swing_vertical": 0.0,
            "swing_symmetry": 0.0,
            "leg_len_symmetry": 0.0,
            "swing_vel": 0.0,
            "nominal_state": 0.0,
            # ── 平滑 / 能耗 ─────────────
            "action_rate": 0.0,
            "torques": 0.0,
            "torque_limit_soft": 0.0,
            # ── 站立姿态保持 ────────────────
            "stand": 0.0,
            # ── 碰撞惩罚 ────────────────────────
            "collision": 0.0,
            # ── 台阶专用收腿（与跳跃无关）──
            "stair_leg_tuck": 0.0,
            # ── 台阶攀爬事件：成功后扫描点抬升到前点初值 = 1.0；
            #    前点降回后点初值 = 1.0（用负 scale 变成惩罚）──
            "stair_climb_success": 0.0,
            "stair_climb_retreat": 0.0,
            # ── 轮子功率超限（P̂/P_max > soft_ratio 后二次增长）──
            "wheel_power_limit": 0.0,
        }
    )
    base_height_target: float = 0.18
    base_height_sigma: float = 0.05      # 高度奖励的 σ
    leg_length_sigma: float = 0.02      # 腿长奖励的 σ
    tilt_precise_sigma: float = 0.07    # tilt 精确奖励的 σ（4°）
    tracking_sigma: float = 0.25
    tracking_sigma_lin: float = 0.2
    # ── 复旦台阶任务奖励 1:1 复刻开关 ──────────────────────────────
    # 来源：fudan_rl_wheel_leg-main/plane/logs/wheel_legged/上台阶3_angz+/legged_robot.py
    # True 时：tracking_lin_vel / base_height / nominal_state / lin_vel_z / action_smooth
    # 换成复旦原式，并启用 tracking_lin_vel_enhance / base_height_enhance / dof_pos_limits。
    fudan_exact_rewards: bool = False
    # 复旦的 dof_pos_limits 用的不是硬限位：_process_dof_props 里把 [lower, upper] 围绕中点
    # 按该比例向内缩（m ± 0.5·r·0.97），即两侧各让出 1.5% 量程。1.0 = 用硬限位。
    soft_dof_pos_limit: float = 0.97
    # tracking_lin_vel_quad 的容差边界（m/s）：|误差| < 此值给正分，超出转惩罚。
    tracking_quad_range: float = 1.0
    tracking_sigma_ang: float = 0.1
    tracking_sigma_yaw: float = 0.55
    tracking_sigma_dynamic: bool = True   # True: σ 随 cmd² 动态放大; False: 固定 σ²
    # ── 分层渐进式姿态终止 ──
    tilt_limit_tight: float = 20.0 * np.pi / 180.0
    swing_angle_limit: float = 45.0 * np.pi / 180.0  # 摆角 θ 过大终止
    min_height_tight: float = 0.22          # 高度终止线（m）
    # ── 课程完成后的终止收敛：完成后只剩 tilt（翻车）终止 ──
    # 届时关闭 vertex_touch / swing / height 三种姿态终止，只保留 tilt > tilt_limit_tight
    # 与地形出界（防止掉出地形后无限下坠）。tilt_limit_tight 本身不变。
    # 注意：本 env 另有历史行为 curriculum_done → 仅 up_z<0（完全倒置）终止；
    # term_loosen_enabled 打开时优先走 tilt 规则，两个开关都关则保持原逻辑。
    term_loosen_enabled: bool = False
    term_loosen_from_step: int = 0           # 生效的控制步（每 iter = num_steps_per_env 步）；0=立即
    air_spawn_max_height: float = 0.40       # 空中出生最大高度（m），随 curriculum scale 从 0 渐进至此值
    # 空中出生概率上限：实际概率 = air_spawn_probability × curriculum scale，
    # 所以开局全部地面出生，课程结束后最多该比例在空中，其余地面。
    # 1.0 = 课程结束后全部空中出生（历史行为）。
    air_spawn_probability: float = 1.0
    n_steps_delay: int = 40
    powerless_duration: float = 1.0  # reset 后无力时长（秒），期间扭矩=0/奖励=0/不终止
    powerless_curriculum_threshold: float = 0.125  # curriculum progress 超过此值才启用无力期（2400步≈100iter）
    powerless_probability: float = 0.2  # 每个 reset 随机启用无力期的概率
    # 无力期固定蹬腿前馈（N/腿）。独立于 control_config.vmc.feedforward_force：
    # 后者是常规 VMC 重力补偿系数（现在配 0），这里只想让断电瞬间有机械力把腿蹬出。
    # 0 = 关闭（无力期扭矩严格为 0，即旧行为）。
    powerless_feedforward_force: float = 150.0
    lift_force_max: float = 00.0  # 无力期竖直拉力最大值（N），课程 scale=0 时全量，scale→1 时归零
    # orientation_stand 的启用阈值
    stand_cmd_linvel_threshold: float = 0.1  # |cmd_vx| < 此值 → 认为应该站立
    stand_cmd_angvel_threshold: float = 0.1  # |cmd_yaw| < 此值 → 认为应该站立
    stand_tilt_threshold: float = 7.5 * np.pi / 180.0  # tilt > 此值 → 姿态已恶化
    # 注：站立惩罚（水平速度 / 角速度 / 轮速 / 抖动）只做归一化，归一化基准硬编码在
    # BalanceInfantryJoystickPowerEnv._STAND_*_MED 与 _JITTER_*_REF，没有可调权重，也不是配置项。
    # ── 站立抖动惩罚（罚速度的"变化率"，专抓来回振荡）──
    # 振荡的均值≈0、瞬时 |v| 很小，上面的 vel_sq 罚不动，但每步 Δv 很大。
    # 归一化尺度都是硬编码的（_STAND_*_MED / _JITTER_*_REF），没有可调权重，也不是配置项。
    # ── 三区域 spawn 概率（坡/粗糙/平地，三者之和不应超过 1.0）──
    slope_spawn_prob: float = 0.4   # 斜坡圈 spawn 概率
    rough_spawn_prob: float = 0.15  # 远处粗糙地形 spawn 概率（hfield 边缘）
    # 平地概率 = 1 - slope_spawn_prob - rough_spawn_prob
    # ── 跳跃命令 ──────────────────────────────
    # 第二条结算路：高位 + 上升快。不要求 was_in_flight，用于接住起跳瞬间
    # （接触判定有 2 步去抖，那时 was_in_flight 还没置位）。
    # ── 台阶地形专用收腿窗口（stair_leg_tuck）──
    # 门控 = 台阶地形 & (后扫描点离地 − 前扫描点离地) > stair_leg_tuck_min_step
    # 即前方地形比后方高出一级台阶。不看跳跃状态，纯几何触发。
    stair_leg_tuck_min_step: float = 0.10  # 前后扫描点地形高差阈值 (m)
    stair_leg_tuck_target: float = 0.17    # 目标腿长 (m)，低于/等于此值给满分
    # 形状：单段线性（腿长 L 从大到小）
    #   L >= soft_start → 0；L == target → 1；中间线性
    # 用线性而不是 exp：实测最长腿长 0.361，exp 在伸直处已饱和，只剩常数偏置。
    stair_leg_tuck_soft_start: float = 0.37  # 腿长高于此值完全不给分 (m)；实测最长腿长 0.361
    # ── 台阶攀爬事件判定（stair_climb_success / stair_climb_retreat）──────
    # 进入：台阶地形 & on_stair_terrain & (back_above − front_above) > min_diff
    # 此时冻结 front0 / back0 / base_z0（前高后低，前方有一级台阶）。
    # 成功：back_above <= front0 + tol      → 后点抬到前点「进入时的」高度
    #       （拿当前 front 当参照会把「退开」也判成功，必须用冻结初值）
    #       并且 base_z − base_z0 >= rise_frac × (back0 − front0)，排除原地伸腿
    # 退开：front_above >= back0 − tol      → 前点降回后点初值
    # 超时：timeout_s 内两种事件都没发生 → 终止 episode（不许在台阶前磨）
    stair_climb_min_diff: float = 0.08       # 进入门限：back − front > 此值 (m)
    stair_climb_tol: float = 0.02            # 高度比较容差 (m)
    stair_climb_hold_s: float = 0.20         # 事件需连续保持的时间 (s)
    stair_climb_timeout_s: float = 4.0       # 超时 (s) → 终止
    stair_climb_rise_frac: float = 0.30      # 成功需 base_z 抬升 ≥ frac × 初始高差
    # d0 = back0 − front0 在判定中被**上限截断**到一级台阶的高度。
    # 两个探测点在 ±0.20 m，间距 0.40 m；在金字塔/嵌套台阶上它们会跨到不同层，
    # 实测 d0 最大到 0.715 m（三级），导致 rise 需求 0.30×0.715 = 0.215 m
    # 比一级台阶上限 0.20 m 还高 → rise_ok 恒假、success 永远拿不到。
    # 截断后需求回到 0.30×max_step，单级台阶即可满足，语义与「爬上一级」一致。
    stair_climb_max_step: float = 0.25
    stair_climb_cooldown_s: float = 1.0      # 事件结束后冷却 (s)
    stair_climb_terminate_on_timeout: bool = True  # 超时是否直接终止 episode
    # ── 跳跃 Assist（辅助速度） ──────────────────────────
    # ── 华南虎风格：独立 probability + force_scale 双通道衰减 ──
    body_corner_clearance_threshold: float = 0.08  # 角点离地 < 此值（m）开始惩罚
    wheel_air_margin: float = 0.10                # 轮底高于此值才开始给分（m），梯度集中在 10cm 以上
    wheel_air_full_height: float = 0.20           # 轮底达到此高度时奖励满 1.0（m）

    # ── 轮子功率模型（单轮，SI：τ[N·m]、ω[rad/s]、P[W]）──
    # 对齐实机 reference/power.c 的 initial_give_power：
    #   P_i = Ct·I·rpm + k1·rpm² + k2·I² + k3
    # 换到仿真只需三个系数（机械项 P=τ·ω 系数固定 1.0，不用实机 Ct——比物理值小 12.8×）：
    #   c_cu = k2 = 1.372 W/(N·m)²（铜损，反推 R≈0.082Ω，与 M3508 吻合）
    #   c_ω  = k1 = 0（铁损/风阻 1.32e-5，可忽略）
    #   c0   = k3 = 1.45 W（空载/电调）
    wheel_power_cu: float = 1.372          # 铜损系数 W/(N·m)²（堵转实验可标定）
    # 铁损/风阻 W/(rad/s)²。power.c 的 k1=1.453e-7 乘的是**转子** rpm²，换成
    # 轮侧 rad/s 要乘减速比平方：1.453e-7 × (15.764×60/2π)² = 3.2926e-3。
    wheel_power_omega2: float = 3.2926e-3
    # 机械项系数（无量纲）。1 = 传动无损；power.c 的 Ct/to_tor 折算下来是 1.228，
    # 多出的 0.228 就是传动损耗（η ≈ 0.81）。1.228 = Ct × (1/to_tor) × 150.535。
    wheel_power_mech_scale: float = 1.228
    wheel_power_const: float = 1.45        # 每轮空载常数 W
    wheel_power_limit: float = 75.0        # 两轮合计功率上限 W（实机 max_power_limit=75）
    wheel_power_soft_ratio: float = 0.95   # 分段阈值：P̂/P_max ≥ 该比例开始罚（0.95=95%）
    wheel_power_ref: float = 100.0         # 观测归一化参考功率 W（固定常数，不随 limit 变化）
    wheel_power_cmd_random: bool = False   # True: 在 [min, max] 采样 P_max 作为命令
    wheel_power_limit_min: float = 70.0    # P_max 采样下界 W
    wheel_power_limit_max: float = 150.0   # P_max 采样上界 W
    wheel_power_cmd_resample_s: float = 0.0
    """功率命令的更新周期（秒）。0 = 每个 episode 只采一次（回合内恒定）。

    > 0 时回合内按该周期逐 env 重新采样，功率预算变成一条**时变**曲线——策略必须在
    预算变化后重排动作（降速/放弃差速/放弃加速），而不是只适应一个回合常值。
    周期太短（< 0.2 s）就退化成策略追不上的噪声；1–2 s 与常见指令重采样（6 s）之间
    留出足够的反应步数。
    """
    # ── 功率投影（超限自动缩力矩，对齐 power.c 的 chassis_power_control）──
    # 关 = 只测量/只观测（jump_power 的行为）；开 = 超 P_max 时把两轮力矩等比缩到恰好不超。
    wheel_power_projection_enabled: bool = True
    wheel_power_projection_min_k: float = 0.05  # 缩放系数下限，防止解出 0 导致轮子彻底失力
    wheel_power_projection_legs: bool = False   # True: 四条腿力矩一起缩（实机只限底盘电机，默认 False）
    


@dataclass(kw_only=True)
class BalanceRoughTerrainCfg(TerrainGeneratorCfg):
    size: tuple[float, float] = (8.0, 8.0)
    num_rows: int = 10
    num_cols: int = 10
    border_width: float = 1.0
    add_lights: bool = True
    horizontal_scale: float = 0.2

    sub_terrains: dict[str, SubTerrainCfg] = field(
        default_factory=lambda: {
            "flat": flat(proportion=0.2),
            "random_rough": random_rough(
                proportion=0.1,
                noise_range_min=(-0.05, 0.05),
                noise_range=(-0.10, 0.10),
                noise_step=0.005,
                border_width=0.2,
                downsampled_scale=0.2,
            ),
            "wave_terrain": wave_terrain(
                proportion=0.1,
                amplitude_range=(0.0, 0.1),
                num_waves=4,
                border_width=0.2,
            ),
            "pyramid_stairs": pyramid_stairs(
                proportion=0.1,
                step_height_range=(0.05, 0.22),
                step_width=0.6,
                platform_width=2.4,
                border_width=0.2,
            ),
            "pyramid_stairs_inv": pyramid_stairs_inv(
                proportion=0.1,
                step_height_range=(0.05, 0.22),
                step_width=0.6,
                platform_width=2.4,
                border_width=0.2,
            ),
            "box_pyramid_stairs": box_pyramid_stairs(
                proportion=0.05,
                step_height_range=(0.05, 0.22),
                step_width=0.3,
                platform_width=2.4,
                border_width=0.2,
            ),
            "box_pyramid_stairs_inv": box_pyramid_stairs_inv(
                proportion=0.05,
                step_height_range=(0.05, 0.22),
                step_width=0.6,
                platform_width=2.4,
                border_width=0.2,
            ),
            "hf_pyramid_slope": hf_pyramid_slope(
                proportion=0.15,
                slope_range=(0.0, 0.5),  # tan 值：实测坡面角 名义 20.8° / 最大 22.0°（22° 上限）
                platform_width=2.0,
                border_width=0.2,
            ),
            "hf_pyramid_slope_inv": hf_pyramid_slope_inv(
                proportion=0.15,
                slope_range=(0.0, 0.5),  # tan 值：实测坡面角 名义 20.8° / 最大 22.0°（22° 上限）
                platform_width=2.0,
                border_width=0.2,
            ),
            "plateau": box_plateau(
                proportion=0.1,
                platform_height_range=(0.02, 0.10),
                platform_width=3.0,
                border_width=0.4,
            ),
        }
    )

    def __post_init__(self):
        if self.selected_terrain_types:
            total_prop = sum(self.sub_terrains[t].proportion for t in self.selected_terrain_types)
            self.sub_terrains = {
                t: self.sub_terrains[t] for t in self.selected_terrain_types
            }
            norm = 1.0 / total_prop if total_prop > 0 else 1.0
            for sub in self.sub_terrains.values():
                object.__setattr__(sub, "proportion", sub.proportion * norm)
        self.num_cols = len(self.sub_terrains)


@dataclass
class RoughTerminationConfig:
    terrain_out_of_bounds: bool = True
    terrain_distance_buffer: float = 3.0


@registry.envcfg("BalanceInfantryJoystickPower")
@dataclass
class BalanceInfantryJoystickPowerCfg(BalanceInfantryBaseCfg):
    scene: SceneCfg = field(
        default_factory=lambda: SceneCfg(
            model_file=str(ASSETS_ROOT_PATH / "robots" / "balance_infantry" / "balance_infantry.xml"),
            fragment_files=[
                str(ASSETS_ROOT_PATH / "robots" / "balance_infantry" / "balance_infantry_task.xml"),
            ],
            terrain=TerrainSceneCfg(
                generator=BalanceRoughTerrainCfg(),
                hfield_name="terrain_hfield",
                geom_name="floor",
            ),
        )
    )
    max_episode_seconds: float = 20.0
    sensor: BalanceInfantryJumpSensor = field(default_factory=BalanceInfantryJumpSensor)
    commands: Commands = field(
        default_factory=lambda: Commands(
            vel_limit=[[-2.5, -2.5, -2.5], [2.5, 2.5, 2.5]],
            resampling_time=10.0,
            rel_standing_envs=0.1,
        )
    )
    domain_rand: DomainRandConfig = field(
        default_factory=lambda: DomainRandConfig(
            push_robots=True,
            push_interval=200,
            max_force=[15.0, 15.0, 2.0],
            push_body_name="base_link",
            curriculum_enabled=True,
            curriculum_warmup_steps=2_000,
            curriculum_full_steps=500_000,
            curriculum_initial_scale=0.05,
            curriculum_shape="smooth",
            randomize_body_mass=True,
            body_mass_multiplier_range=[0.9, 1.1],
            randomize_joint_friction=True,
            randomize_dof_armature=True,
        )
    )
    reward_config: BalanceRewardConfig = field(default_factory=BalanceRewardConfig)
    terrain_scan: HeightScanConfig = field(default_factory=HeightScanConfig)
    terrain_curriculum: TerrainCurriculumCfg = field(default_factory=TerrainCurriculumCfg)
    termination_config: RoughTerminationConfig = field(default_factory=RoughTerminationConfig)
    # Reset 时机器人放置位置的比例：periphery_ratio 为放置在外围的比例，
    # 1 - periphery_ratio 为放置在中心的比例。默认 0.5 表示各一半。
    spawn_periphery_ratio: float = 0.5
    # 调试开关：开启后按 debug_every_n_steps 周期性打印详细状态，并存储中间变量
    debug_enabled: bool = False
    # 调试打印间隔（控制步）。num_steps_per_env=24 时，2400 步 = 100 iter。
    debug_every_n_steps: int = 2400


# =====================================================================
# 领域随机化 Provider
# =====================================================================


def build_balance_backend_reset_randomization(
    env: Any, num_reset: int
) -> ResetRandomizationPayload | None:
    """Build reset DR payload for Balance.

    kp/kd are intentionally excluded -- they are sampled and applied
    inside the owner pre-step motor control via info_updates.
    """
    domain_rand = getattr(env.cfg, "domain_rand", None)
    if domain_rand is None:
        return None

    payload = ResetRandomizationPayload()
    if getattr(domain_rand, "randomize_base_mass", False):
        low, high = domain_rand.added_mass_range
        payload.base_mass_delta = np.random.uniform(low, high, size=(num_reset,))

    if getattr(domain_rand, "randomize_body_mass", False):
        base_body_mass = env._backend.get_body_mass()
        body_mass_template = np.asarray(base_body_mass, dtype=np.float64)
        low, high = domain_rand.body_mass_multiplier_range
        multipliers = np.ones((num_reset, body_mass_template.size), dtype=np.float64)
        leg_body_ids = env._backend.get_body_ids([
            "left_front_link", "left_front_child1_link", "left_front_child2_link", "left_front_child3_link",
            "left_rear_link", "left_rear_child1_link", "left_wheel_link",
            "right_front_link", "right_front_child1_link", "right_front_child2_link", "right_front_child3_link",
            "right_rear_link", "right_rear_child1_link", "right_wheel_link",
        ])
        multipliers[:, leg_body_ids] = np.random.uniform(low, high, size=(num_reset, len(leg_body_ids)))
        body_mass = np.broadcast_to(body_mass_template, multipliers.shape).copy()
        body_mass *= multipliers
        payload.body_mass = body_mass

    if getattr(domain_rand, "random_com", False):
        base_com_offset = np.zeros((num_reset, 3), dtype=np.float64)
        low, high = domain_rand.com_offset_x
        base_com_offset[:, 0] = np.random.uniform(low, high, size=(num_reset,))
        com_offset_y = getattr(domain_rand, "com_offset_y", None)
        if com_offset_y is not None:
            low, high = com_offset_y
            base_com_offset[:, 1] = np.random.uniform(low, high, size=(num_reset,))
        com_offset_z = getattr(domain_rand, "com_offset_z", None)
        if com_offset_z is not None:
            low, high = com_offset_z
            base_com_offset[:, 2] = np.random.uniform(low, high, size=(num_reset,))
        payload.base_com_offset = base_com_offset

    randomize_ground = bool(getattr(domain_rand, "randomize_ground_friction", False))
    randomize_wheel_ground = bool(getattr(domain_rand, "randomize_wheel_ground_friction", False))
    if randomize_ground or randomize_wheel_ground:
        base_geom_friction = env._backend.get_geom_friction()
        terrain_cfg = getattr(env._cfg.scene, "terrain", None)
        terrain_geom_name = terrain_cfg.geom_name if terrain_cfg is not None else "floor"
        ground_geom_id = env._backend.get_geom_id(terrain_geom_name)
        if base_geom_friction is None:
            raise ValueError("ground friction randomization requires a cached geom-friction table")
        if ground_geom_id is None:
            raise ValueError("ground friction randomization requires a ground geom id")
        geom_friction_template = np.asarray(base_geom_friction, dtype=np.float64)
        geom_friction = np.broadcast_to(
            geom_friction_template, (num_reset, *geom_friction_template.shape)
        ).copy()
        if randomize_wheel_ground:
            low, high = domain_rand.wheel_ground_friction_range
            wheel_ground_friction = np.random.uniform(low=low, high=high, size=(num_reset,))
            for wheel_geom_name in ("left_wheel_geom", "right_wheel_geom"):
                try:
                    wheel_geom_id = env._backend.get_geom_id(wheel_geom_name)
                except ValueError as exc:
                    raise ValueError(
                        f"wheel-ground friction randomization requires geom '{wheel_geom_name}'"
                    ) from exc
                geom_friction[:, wheel_geom_id, 0] = wheel_ground_friction
            geom_friction[:, ground_geom_id, 0] = wheel_ground_friction
        else:
            low, high = domain_rand.ground_friction_multiplier_range
            ground_friction_scale = np.random.uniform(low=low, high=high, size=(num_reset,))
            geom_friction[:, ground_geom_id, 0] = geom_friction_template[ground_geom_id, 0] * ground_friction_scale
            geom_friction[:, ground_geom_id, 1] = geom_friction_template[ground_geom_id, 1] * ground_friction_scale
        payload.geom_friction = geom_friction

    if getattr(domain_rand, "randomize_geom_solref", False):
        base_geom_solref = env._backend.get_geom_solref()
        terrain_geom_name = env._cfg.scene.terrain.geom_name if env._cfg.scene.terrain is not None else "floor"
        ground_geom_id = env._backend.get_geom_id(terrain_geom_name)
        if base_geom_solref is None:
            raise ValueError("geom solref randomization requires a cached geom-solref table")
        if ground_geom_id is None:
            raise ValueError("geom solref randomization requires a ground geom id")
        geom_solref_template = np.asarray(base_geom_solref, dtype=np.float64)
        low_tc, high_tc = domain_rand.geom_solref_timeconst_range
        low_dr, high_dr = domain_rand.geom_solref_dampratio_range
        geom_solref = np.broadcast_to(
            geom_solref_template, (num_reset, *geom_solref_template.shape)
        ).copy()
        geom_solref[:, ground_geom_id, 0] = np.random.uniform(
            low=low_tc, high=high_tc, size=(num_reset,)
        )
        geom_solref[:, ground_geom_id, 1] = np.random.uniform(
            low=low_dr, high=high_dr, size=(num_reset,)
        )
        payload.geom_solref = geom_solref

    if getattr(domain_rand, "randomize_inertia", False):
        base_inertia = np.asarray(env._backend._model.body_inertia, dtype=np.float64)
        low, high = domain_rand.inertia_multiplier_range
        multipliers = np.random.uniform(low, high, size=(num_reset, base_inertia.shape[0]))
        body_inertia = np.broadcast_to(base_inertia, (num_reset, *base_inertia.shape)).copy()
        body_inertia *= multipliers[:, :, np.newaxis]
        payload.body_inertia = body_inertia

    if getattr(domain_rand, "randomize_dof_armature", False):
        base_armature = np.asarray(env._backend._model.dof_armature, dtype=np.float64)
        dof_armature = np.broadcast_to(base_armature, (num_reset, base_armature.size)).copy()

        leg_main_joints = ["left_front_joint", "left_rear_joint", "right_front_joint", "right_rear_joint"]
        wheel_joints = ["left_wheel_joint", "right_wheel_joint"]
        passive_joints = [
            "left_front_child1_joint", "left_front_child2_joint", "left_front_child3_joint",
            "left_rear_child1_joint",
            "right_front_child1_joint", "right_front_child2_joint", "right_front_child3_joint",
            "right_rear_child1_joint",
        ]

        # dof_armature_multiplier_range 作为所有关节组的默认值；
        # 显式配置 leg_main/wheel/passive_* 时再覆盖。
        armature_default = getattr(domain_rand, "dof_armature_multiplier_range", [0.8, 1.2])
        for joint_names, multiplier_range in [
            (leg_main_joints, getattr(domain_rand, "leg_main_armature_multiplier_range", armature_default)),
            (wheel_joints, getattr(domain_rand, "wheel_armature_multiplier_range", armature_default)),
            (passive_joints, getattr(domain_rand, "passive_armature_multiplier_range", armature_default)),
        ]:
            low, high = multiplier_range
            dof_ids = env._backend.get_joint_dof_indices(joint_names)
            dof_armature[:, dof_ids] *= np.random.uniform(low, high, size=(num_reset, len(dof_ids)))

        payload.dof_armature = dof_armature

    if getattr(domain_rand, "randomize_joint_friction", False):
        # 移植自 balance_infantry/joystick.py：关节阻尼 / 干摩擦按组随机化。
        # 走 SimBackend 的公开 getter，不直接读 _model 私有字段。
        base_damping = np.asarray(env._backend.get_dof_damping(), dtype=np.float64)
        base_frictionloss = np.asarray(env._backend.get_dof_frictionloss(), dtype=np.float64)
        dof_damping = np.broadcast_to(base_damping, (num_reset, base_damping.size)).copy()
        dof_frictionloss = np.broadcast_to(base_frictionloss, (num_reset, base_frictionloss.size)).copy()

        leg_main_joints = ["left_front_joint", "left_rear_joint", "right_front_joint", "right_rear_joint"]
        wheel_joints = ["left_wheel_joint", "right_wheel_joint"]
        passive_joints = [
            "left_front_child1_joint", "left_front_child2_joint", "left_front_child3_joint",
            "left_rear_child1_joint",
            "right_front_child1_joint", "right_front_child2_joint", "right_front_child3_joint",
            "right_rear_child1_joint",
        ]

        damp_mult = getattr(domain_rand, "damping_multiplier_range", [0.1, 10.0])
        fric_mult = getattr(domain_rand, "frictionloss_multiplier_range", [0.1, 10.0])
        for joint_names in (leg_main_joints, wheel_joints, passive_joints):
            dof_ids = env._backend.get_joint_dof_indices(joint_names)
            dof_damping[:, dof_ids] *= np.random.uniform(
                damp_mult[0], damp_mult[1], size=(num_reset, len(dof_ids))
            )
            dof_frictionloss[:, dof_ids] *= np.random.uniform(
                fric_mult[0], fric_mult[1], size=(num_reset, len(dof_ids))
            )

        payload.dof_damping = dof_damping
        payload.dof_frictionloss = dof_frictionloss

    return None if payload.is_empty() else payload


# =====================================================================
# 地形相关 cmdvx 工具函数
# =====================================================================


STAIR_TERRAIN_TYPES: tuple[str, ...] = (
    "pyramid_stairs",
    "pyramid_stairs_inv",
    "box_pyramid_stairs",
    "box_pyramid_stairs_inv",
)
"""台阶类地形：这些地形上要把 |vx| 抬离 0，速度太小冲不上去。

hfield 版与 box geom 版都算：切换几何表示不应改变台阶相关的奖励门控
（stair_leg_tuck）和速度下限。
"""


def get_terrain_cmdvx_limits(
    terrain_types: list[str],
    *,
    stair_min_abs_vx_frac: float = 0.5,
    stair_vx_low: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """根据地形类型返回 cmdvx 的上下限，以及"抬离 0"的最小幅度比例。

    返回 ``(vx_low, vx_high, min_abs_frac)``：

    * ``vx_low/vx_high`` 是按地形收紧的**硬边界**。台阶地形上只加**下界**
      ``stair_vx_low``（默认 0.5）：台阶要冲上去，倒着走和在原地磨蹭都学不到东西；
      **上界不碰，跟随该 env 的速度课程**。其余地形下界也是 ±inf（不限制）。
      最终边界是 ``[max(课程下界, vx_low), 课程上界]``。
    * ``min_abs_frac`` 是**偏置**而非边界：台阶地形上，采样后的 ``|vx|`` 不得小于
      ``min_abs_frac × max(|vx_low|, |vx_high|)``，其余地形为 0（不偏置）。有了
      上面的硬下界之后这项在台阶上基本是冗余的，保留是为了兼容旧行为/可关闭硬界。

    原先按地形收紧的规则（需要恢复时打开对应分支即可）:
      - 金字塔 (pyramid_stairs / pyramid_stairs_inv): [-1.5, 1.5]
      - 平地 (flat): [-3.0, 3.0]
      - 粗糙/坡/波浪 (random_rough / hf_pyramid_slope / hf_pyramid_slope_inv / wave_terrain): [-2.0, 2.0]
      - 高台 (plateau): [-2.0, 2.0]
    """
    n = len(terrain_types)
    dtype = get_global_dtype()
    # ±inf 表示"不限制"：上层用 np.maximum(课程下界, t_low) / np.minimum(课程上界, t_high) 合并，
    # 与 inf 取 max/min 都是恒等操作，所以这里不会盖掉课程自己的上限。
    vx_low = np.full(n, -np.inf, dtype=dtype)
    vx_high = np.full(n, np.inf, dtype=dtype)
    min_abs_frac = np.zeros(n, dtype=dtype)
    for i, t in enumerate(terrain_types):
        if t in STAIR_TERRAIN_TYPES:
            min_abs_frac[i] = float(stair_min_abs_vx_frac)
            # 台阶：只加向前下界（单向），上界仍然跟随课程（不写死）
            vx_low[i] = float(stair_vx_low)

    # ── 按地形限速：暂时关闭，保留原始取值备查 ──
    # for i, t in enumerate(terrain_types):
    #     if t in ("pyramid_stairs", "pyramid_stairs_inv"):
    #         vx_low[i] = -1.5
    #         vx_high[i] = 1.5
    #     elif t in ("random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv", "wave_terrain"):
    #         vx_low[i] = -2.0
    #         vx_high[i] = 2.0
    #     elif t == "plateau":
    #         vx_low[i] = -2.0
    #         vx_high[i] = 2.0
    #     # flat 与其他地形: [-3.0, 3.0]
    return vx_low, vx_high, min_abs_frac


def enforce_stair_vx_floor(
    commands: np.ndarray, stair_mask: np.ndarray, floor: float
) -> np.ndarray:
    """把台阶 env 的 vx 抬到 ``floor`` 以上（原地修改并返回）。

    放在**命令最终写回前**做兜底：采样里的 clip 会被后续分支覆盖（spin 分块把
    vx 强制成 0、standing 清零等），实测台阶 env 会出现 vx=0。上界不动，跟随课程。
    """
    floor = float(floor)
    mask = np.asarray(stair_mask, dtype=bool)
    if floor <= 0.0 or commands.size == 0 or mask.shape[0] != commands.shape[0]:
        return commands
    if np.any(mask):
        commands[mask, 0] = np.maximum(commands[mask, 0], floor)
    return commands


def resolve_step_assist_threshold(
    stair: float,
    slope: float | None,
    stair_mask: np.ndarray,
    slope_mask: np.ndarray,
    dtype: Any = None,
) -> np.ndarray:
    """按地形类别解析前向测距阈值，返回 (n,) 数组。

    台阶是**离散立面**（射线打到立面时距离接近 0），坡道是**连续斜面**
    （``rf_h = h_base / tanθ``），同一个阈值在两类地形上的含义完全不同。

    - ``slope is None`` → 坡道沿用台阶阈值；
    - ``slope == 0.0`` → 只关坡道（台阶照常）。
    """
    stair_mask = np.asarray(stair_mask, dtype=bool)
    slope_mask = np.asarray(slope_mask, dtype=bool)
    if stair_mask.shape != slope_mask.shape:
        raise ValueError(
            f"stair_mask/slope_mask 形状不一致: {stair_mask.shape} vs {slope_mask.shape}"
        )
    thr = np.full(stair_mask.shape, float(stair), dtype=dtype)
    if slope is not None:
        thr[slope_mask] = float(slope)
    return thr


def stair_terrain_mask(terrain_types: list[str]) -> np.ndarray:
    """返回台阶地形（``pyramid_stairs`` / ``pyramid_stairs_inv``）的布尔掩码。"""
    return np.array([t in STAIR_TERRAIN_TYPES for t in terrain_types], dtype=bool)


def apply_stair_command_limits(
    terrain_types: list[str],
    vx_low: np.ndarray,
    vx_high: np.ndarray,
    yaw_low: np.ndarray,
    yaw_high: np.ndarray,
    commands_cfg: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """把台阶地形 env 的命令边界改成「只向前冲 + 全向转」。

    台阶地形：

    * ``vx ∈ [max(课程下界, stair_min_vx), 课程上界]``（下界默认 0.5）——
      倒着走和原地磨蹭都不给，保证每个台阶 episode 都是"带速度往上冲"；
      **上界不写死，跟随该 env 的速度课程**。
    * ``yaw ∈ [-stair_yaw_limit, +stair_yaw_limit]``（默认 π），转向目标放满。

    非台阶地形原样返回。台阶上**下界优先**：课程速度上限还没涨到
    ``stair_min_vx`` 时也按 ``stair_min_vx`` 给，保证每个台阶 episode 都是真冲。

    返回 ``(vx_low, vx_high, min_abs_frac, yaw_low, yaw_high)``。
    """
    dtype = get_global_dtype()
    frac = float(getattr(commands_cfg, "stair_min_abs_vx_frac", 0.5))
    stair_low = float(getattr(commands_cfg, "stair_min_vx", 0.5))
    yaw_lim = float(getattr(commands_cfg, "stair_yaw_limit", float(np.pi)))

    t_vx_low, t_vx_high, min_abs_frac = get_terrain_cmdvx_limits(
        terrain_types,
        stair_min_abs_vx_frac=frac,
        stair_vx_low=stair_low,
    )
    stair = stair_terrain_mask(terrain_types)
    merged_low = np.maximum(np.asarray(vx_low, dtype=dtype), t_vx_low)
    merged_high = np.minimum(np.asarray(vx_high, dtype=dtype), t_vx_high)
    # 台阶：下界优先。课程速度上限还没涨到 stair_min_vx 时也照样给 0.5，
    # 否则早期台阶 episode 全是 0.2 m/s 的"慢爬"，等于没提要求。
    merged_high = np.where(stair, np.maximum(merged_high, t_vx_low), merged_high)
    merged_low = np.minimum(merged_low, merged_high)

    merged_yaw_low = np.where(stair, -yaw_lim, np.asarray(yaw_low, dtype=dtype))
    merged_yaw_high = np.where(stair, yaw_lim, np.asarray(yaw_high, dtype=dtype))
    return merged_low, merged_high, min_abs_frac, merged_yaw_low, merged_yaw_high


def apply_terrain_vx_bias(
    vx: np.ndarray,
    vx_low: np.ndarray,
    vx_high: np.ndarray,
    min_abs_frac: np.ndarray,
) -> np.ndarray:
    """把台阶地形上的 ``cmd_vx`` **重新采样**到正向区间 ``[floor, 课程上界]``。

    幅度基准是该 env 当前命令范围的幅度上限 ``max(|vx_low|, |vx_high|)``，所以
    每个 env 用自己的课程范围，不会被拉成同一个绝对值。

    ``|vx| < floor`` 的样本（含负采样、0、以及偏小的正采样）直接按
    ``U(max(floor, vx_low), min(vx_high, cap))`` 重新采样，而不是"保留符号抬幅度
    再 clip"。旧做法在台阶上会把负采样夹成 0（原地不动），把正采样全堆在 floor
    上；改成采样后台阶上的速度命令恒为正、且区间内均匀分布。
    """
    vx = np.asarray(vx)
    frac = np.asarray(min_abs_frac, dtype=vx.dtype)
    if vx.size == 0 or not np.any(frac > 0.0):
        return vx
    # 边界/比例可能只给了 1 个值（或与 vx 等长），先广播到 vx 的形状。
    low = np.broadcast_to(np.asarray(vx_low, dtype=vx.dtype), vx.shape)
    high = np.broadcast_to(np.asarray(vx_high, dtype=vx.dtype), vx.shape)
    frac = np.broadcast_to(frac, vx.shape)
    cap = np.maximum(np.abs(low), np.abs(high))
    floor = frac * cap
    # 课程边界是 inf 时无从取上限，保持原值（否则会造出 inf 命令）。
    finite = np.isfinite(cap)
    mask = (frac > 0.0) & finite & (vx < floor)
    out = np.array(vx, copy=True)
    if np.any(mask):
        lo = np.maximum(floor, low)
        hi = np.minimum(high, cap)
        hi = np.maximum(hi, lo)
        out[mask] = np.random.uniform(lo[mask], hi[mask])
    return np.clip(out, vx_low, vx_high)


def get_terrain_plateau_mask(terrain_types: list[str]) -> np.ndarray:
    """返回高台地形 (plateau) 的布尔掩码。"""
    return np.array([t == "plateau" for t in terrain_types], dtype=bool)


class BalanceInfantryJumpDomainRandomizationProvider(LocomotionDRProvider):

    def _get_curriculum_scale(self, env: Any) -> float:
        curriculum = getattr(env, "_curriculum", None)
        return curriculum.scale if curriculum is not None else 1.0

    def validate(self, env: Any, capabilities: DomainRandomizationCapabilities) -> None:
        payload = build_balance_backend_reset_randomization(env, num_reset=1)
        if payload is not None:
            unsupported = capabilities.get_unsupported_reset_terms(payload.requested_terms())
            if unsupported:
                names = ", ".join(sorted(unsupported))
                raise NotImplementedError(
                    f"{env._backend.backend_type} backend does not support "
                    f"Balance reset randomization terms: {names}"
                )
        validate_interval_push_support(env, capabilities)

    # =================================================================
    # 区间随机化：定时推搡机器人
    # =================================================================

    def build_interval_randomization_plan(self, env: Any, step_counter: int):
        domain_rand = getattr(env.cfg, "domain_rand", None)
        if domain_rand is None or not getattr(domain_rand, "push_robots", False):
            return None

        # 初始化推搡状态缓存
        if not hasattr(self, "_push_remaining_steps"):
            self._push_remaining_steps = 0
            self._push_base_force = None
            self._push_leg_body_ids = None
            self._push_leg_force = None

        # 推搡持续中：继续施加已有力
        if self._push_remaining_steps > 0:
            self._push_remaining_steps -= 1
            return IntervalRandomizationPlan(
                push_perturbation_limit=self._push_base_force,
                body_ids=self._push_leg_body_ids,
                body_force=self._push_leg_force,
            )

        # 根据 curriculum 进度计算推搡间隔
        scale = self._get_curriculum_scale(env)
        pi_init = getattr(domain_rand, "push_interval_initial", None)
        pi_final = getattr(domain_rand, "push_interval_final", None)
        if pi_init is not None and pi_final is not None:
            current_push_interval = int(pi_init - scale * (pi_init - pi_final))
        else:
            current_push_interval = int(getattr(domain_rand, "push_interval", 200))
        if step_counter % current_push_interval != 0:
            return None

        backend = env._backend
        num_envs = backend._num_envs
        model = backend._model

        # base 推搡力
        base_force_base = domain_rand.max_force
        base_force = [float(f) * scale for f in base_force_base]

        # 腿推搡力（作用在 rear_child1_link 上）
        LEG_BODY_NAMES = ["right_rear_child1_link", "left_rear_child1_link"]
        leg_force_cfg = getattr(domain_rand, "leg_max_force", None)
        if leg_force_cfg is not None:
            LEG_MAX_FORCE_BASE = [float(x) for x in leg_force_cfg]
        else:
            LEG_MAX_FORCE_BASE = [20.0, 20.0, 3.0]
        LEG_MAX_FORCE = [f * scale for f in LEG_MAX_FORCE_BASE]

        leg_body_ids = []
        for bn in LEG_BODY_NAMES:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bn)
            if bid >= 0:
                leg_body_ids.append(bid)
        leg_body_ids = np.array(leg_body_ids, dtype=np.int32)

        if len(leg_body_ids) > 0:
            leg_fx = np.random.uniform(-LEG_MAX_FORCE[0], LEG_MAX_FORCE[0], (num_envs, len(leg_body_ids)))
            leg_fy = np.random.uniform(-LEG_MAX_FORCE[1], LEG_MAX_FORCE[1], (num_envs, len(leg_body_ids)))
            leg_fz = np.random.uniform(-LEG_MAX_FORCE[2], LEG_MAX_FORCE[2], (num_envs, len(leg_body_ids)))
            body_force = np.zeros((num_envs, len(leg_body_ids), 3), dtype=np.float64)
            body_force[:, :, 0] = leg_fx
            body_force[:, :, 1] = leg_fy
            body_force[:, :, 2] = leg_fz
        else:
            body_force = None

        # 推搡持续时长 3~8 步
        duration = int(np.random.randint(3, 9))
        self._push_remaining_steps = duration
        self._push_base_force = base_force
        self._push_leg_body_ids = leg_body_ids if len(leg_body_ids) > 0 else None
        self._push_leg_force = body_force

        return IntervalRandomizationPlan(
            push_perturbation_limit=base_force,
            body_ids=self._push_leg_body_ids,
            body_force=body_force,
        )

    # =================================================================
    # Reset 随机化：构建 reset 时的状态分布
    # =================================================================

    def build_reset_plan(self, env: Any, env_ids: np.ndarray) -> ResetPlan:
        num_reset = len(env_ids)
        scale = self._get_curriculum_scale(env)

        qpos = np.tile(env._init_qpos, (num_reset, 1))
        qvel = np.tile(env._init_qvel, (num_reset, 1))

        # -----------------------------------------------------------
        # 1. 初始位置随机化
        # -----------------------------------------------------------

        _xy_j = float(env.cfg.spawn_xy_jitter)
        if _xy_j > 0.0:
            qpos[:, 0:2] += np.random.uniform(-_xy_j, _xy_j, (num_reset, 2))  # xy 抖动

        # 高台地形：固定在平台正中心，清零 xy 偏移
        _get_terrain = getattr(env._spawn, "get_terrain_type_for", None)
        plateau_mask = np.zeros(num_reset, dtype=bool)
        if _get_terrain is not None:
            plateau_mask = np.array(
                [t == "plateau" for t in _get_terrain(env_ids)],
                dtype=bool,
            )
        qpos[plateau_mask, 0:2] = 0.0
        extra_z = np.asarray(
            np.random.uniform(0.0, env.cfg.reward_config.air_spawn_max_height, size=(num_reset,)) * scale,
            dtype=get_global_dtype(),
        )
        # 空中出生比例 = air_spawn_probability × scale：开局全地面，课程结束后最多该比例在空中。
        # scale=1 且 air_spawn_probability=1.0 时 1.0 - 1.0 = 0 → 无地面样本（历史行为）。
        _air_prob = float(getattr(env.cfg.reward_config, "air_spawn_probability", 1.0)) * scale
        _air_prob = min(max(_air_prob, 0.0), 1.0)
        ground_mask = np.random.uniform(size=(num_reset,)) < (1.0 - _air_prob)  # 前期地面，后期空中
        extra_z[ground_mask] = 0
        qpos[:, 2] += extra_z
        qpos[:, 0:3] = env._spawn.apply_spawn(env_ids, qpos[:, 0:3])  # 地形边界裁剪

        # -----------------------------------------------------------
        # 2. 初始朝向随机化（±180°，50% 朝前 / 50% 朝后）
        # -----------------------------------------------------------

        _facing = np.random.uniform(-np.pi, np.pi, (num_reset,))
        _backward = np.random.uniform(np.pi - np.pi, np.pi + np.pi, (num_reset,))
        _face_mask = np.random.uniform(size=(num_reset,)) < 0.5
        yaw = np.where(_face_mask, _facing, _backward)
        qpos[:, 3:7] = np_quat_mul(qpos[:, 3:7], np_yaw_to_quat(yaw))

        # -----------------------------------------------------------
        # 3. 初始姿态随机化（pitch / roll）
        # -----------------------------------------------------------
        # 权重归一化：4 维随机 → 迭代 3 次归一化，使总和为 2
        raw_w = np.random.uniform(0.0, 1.0, (num_reset, 4))
        w = raw_w.copy()
        for _ in range(3):
            w = np.clip(w, 0.0, 1.0)
            s = w.sum(axis=1, keepdims=True)
            s = np.where(s < 1e-6, 1.0, s)
            w = w / s * 2.0
        w = np.clip(w, 0.0, 1.0)
        w_pitch = w[:, 0]
        w_roll = w[:, 1]
        w_lin = w[:, 2]
        w_ang = w[:, 3]

        pitch_base = 0.0
        roll_base = 0.0
        pitch = np.random.uniform(-pitch_base * w_pitch * scale, +pitch_base * w_pitch * scale, (num_reset,))
        roll = np.random.uniform(-roll_base * w_roll * scale, +roll_base * w_roll * scale, (num_reset,))
        cpt, spt = np.cos(pitch / 2), np.sin(pitch / 2)
        q_pitch = np.stack([cpt, np.zeros(num_reset), spt, np.zeros(num_reset)], axis=1)
        cpr, spr = np.cos(roll / 2), np.sin(roll / 2)
        q_roll = np.stack([cpr, spr, np.zeros(num_reset), np.zeros(num_reset)], axis=1)
        qpos[:, 3:7] = np_quat_mul(np_quat_mul(q_roll, q_pitch), qpos[:, 3:7])

        # -----------------------------------------------------------
        # 4. 摆腿关节速度随机化
        # -----------------------------------------------------------

        swing_vel_base = 2.0
        leg_qvel_offsets = np.array([10, 17], dtype=np.int32)  # 右腿 / 左腿 swing 关节 qvel 索引
        swing_vel = np.random.uniform(-4.0, 4.0, (num_reset, len(leg_qvel_offsets)))
        qvel[:, 10] = qvel[:, 10] + swing_vel[:, 0]
        qvel[:, 17] = qvel[:, 17] + swing_vel[:, 1]

        # -----------------------------------------------------------
        # 5. 机体质心线速度 / 角速度随机化
        # -----------------------------------------------------------

        linvel_base_x = 4.2  # 前进方向最大线速度
        linvel_base_y = 1.0  # 侧向最大线速度
        angvel_base = 1.0    # 偏航最大角速度
        body_vx = np.asarray(
            np.random.uniform(0.0, linvel_base_x * w_lin * scale, size=(num_reset,)),
            dtype=get_global_dtype(),
        )
        body_vy = np.asarray(
            np.random.uniform(-linvel_base_y * w_lin * scale, +linvel_base_y * w_lin * scale, size=(num_reset,)),
            dtype=get_global_dtype(),
        )
        # 高台地形：无水平速度，从静止开始
        body_vx[plateau_mask] = 0.0
        body_vy[plateau_mask] = 0.0
        yaw = np_yaw_from_quat(qpos[:, 3:7])
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        qvel[:, 0] = body_vx * cos_yaw - body_vy * sin_yaw  # 世界系 vx
        qvel[:, 1] = body_vx * sin_yaw + body_vy * cos_yaw  # 世界系 vy
        qvel[:, 2] = 0.0
        qvel[:, 3:5] = np.asarray(
            np.random.uniform(-angvel_base * 0.1 * w_ang[:, np.newaxis] * scale, +angvel_base * 0.1 * w_ang[:, np.newaxis] * scale, size=(num_reset, 2)),
            dtype=get_global_dtype(),
        )
        qvel[:, 5] = np.asarray(
            np.random.uniform(-angvel_base * w_ang * scale, +angvel_base * w_ang * scale, size=(num_reset,)),
            dtype=get_global_dtype(),
        )

        # -----------------------------------------------------------
        # 6. 轮子速度随机化（根据 body 线速度/角速度反算 + 噪声）
        # -----------------------------------------------------------

        wheel_radius = 0.06
        wheelbase = 0.380
        wyaw = qvel[:, 5].copy()
        target_rw = (body_vx + 0.5 * wyaw * wheelbase) / wheel_radius  # 右轮目标角速度
        target_lw = (body_vx - 0.5 * wyaw * wheelbase) / wheel_radius  # 左轮目标角速度
        noise_ratio = 0.1
        noise_floor = 5.0
        noise_std = noise_ratio * np.maximum(np.maximum(np.abs(target_rw), np.abs(target_lw)), noise_floor) * scale
        rw_vel = target_rw + np.asarray(
            np.random.uniform(-noise_std, noise_std, size=(num_reset,)),
            dtype=get_global_dtype(),
        )
        lw_vel = target_lw + np.asarray(
            np.random.uniform(-noise_std, noise_std, size=(num_reset,)),
            dtype=get_global_dtype(),
        )
        qvel[:, 12] = rw_vel
        qvel[:, 19] = lw_vel

        # -----------------------------------------------------------
        # 7. 指令采样
        # -----------------------------------------------------------

        commands = self._sample_commands(env, num_reset, env_ids)

        # -----------------------------------------------------------
        # 8. 域随机化参数
        # -----------------------------------------------------------

        init_actions = np.zeros((num_reset, NUM_BALANCE_ACTIONS), dtype=get_global_dtype())
        rc = env._cfg.reward_config
        lift_scale = np.full(num_reset, max(0.0, 1.0 - 1.0 * scale), dtype=get_global_dtype())

        dr = getattr(env.cfg, "domain_rand", None)

        # 8.1 VMC / wheel / leg PD 参数随机化（独立采样）
        vmc_ff_mult = np.ones((num_reset, 1), dtype=get_global_dtype())
        wheel_kd_mult = np.ones((num_reset, 1), dtype=get_global_dtype())
        leg_kp_mult = np.ones((num_reset, 1), dtype=get_global_dtype())
        leg_kd_mult = np.ones((num_reset, 1), dtype=get_global_dtype())
        if dr is not None:
            if getattr(dr, "randomize_vmc_ff", False):
                low, high = dr.vmc_ff_multiplier_range
                vmc_ff_mult = np.random.uniform(low, high, size=(num_reset, 1)).astype(get_global_dtype())
            if getattr(dr, "randomize_wheel_kd", False):
                low, high = dr.wheel_kd_multiplier_range
                wheel_kd_mult = np.random.uniform(low, high, size=(num_reset, 1)).astype(get_global_dtype())
            if getattr(dr, "randomize_kp", False):
                low, high = dr.kp_multiplier_range
                leg_kp_mult = np.random.uniform(low, high, size=(num_reset, 1)).astype(get_global_dtype())
            if getattr(dr, "randomize_kd", False):
                low, high = dr.kd_multiplier_range
                leg_kd_mult = np.random.uniform(low, high, size=(num_reset, 1)).astype(get_global_dtype())

        # 8.2 力矩缩放随机化
        torque_scale = np.ones((num_reset, 1), dtype=get_global_dtype())
        if dr is not None and getattr(dr, "randomize_motor_torque", False):
            low, high = dr.torque_scale_range
            torque_scale = np.random.uniform(low, high, size=(num_reset, 1)).astype(get_global_dtype())

        # 8.3 执行器噪声随机化
        actuator_noise_std = np.zeros(num_reset, dtype=get_global_dtype())
        if dr is not None and getattr(dr, "actuator_noise", False):
            low, high = dr.actuator_noise_std_range
            actuator_noise_std = np.random.uniform(low, high, size=(num_reset,)).astype(get_global_dtype())

        # 8.4 动作平滑随机化
        cc = env._cfg.control_config
        action_smoothing = np.ones(num_reset, dtype=get_global_dtype())
        if cc.action_smoothing < 1.0:
            action_smoothing[:] = cc.action_smoothing

        # -----------------------------------------------------------
        # 9. 组装 ResetPlan
        # -----------------------------------------------------------

        info_updates: dict[str, Any] = {
            "commands": commands,
            "current_actions": init_actions,
            "last_actions": init_actions.copy(),
            "lift_force_scale": lift_scale,
            "vmc_ff_multiplier": vmc_ff_mult,
            "wheel_kd_multiplier": wheel_kd_mult,
            "leg_kp_multiplier": leg_kp_mult,
            "leg_kd_multiplier": leg_kd_mult,
            "action_smoothing": action_smoothing,
            "torque_scale": torque_scale,
            "actuator_noise_std": actuator_noise_std,
        }

        env._spawn.record_episode_start(env_ids, qpos[:, 0:3])

        return ResetPlan(
            env_ids=env_ids,
            qpos=qpos,
            qvel=qvel,
            info_updates=info_updates,
            randomization=build_balance_backend_reset_randomization(env, num_reset),
        )

    def _compute_reset_obs(self, env, env_ids, info_updates, linvel, gyro, gravity, dof_pos, dof_vel):
        env._compute_state()

        leg_len_l = env._vmc_L0[:, 0]
        leg_len_r = env._vmc_L0[:, 1]
        env._prev_leg_len[env_ids, 0] = leg_len_r[env_ids]
        env._prev_leg_len[env_ids, 1] = leg_len_l[env_ids]

        gravity_body = env._compute_gravity_body(env.get_base_quat()[env_ids])

        info_updates["swing_lw_theta"] = env._theta_vmc_l[env_ids]
        info_updates["swing_rw_theta"] = env._theta_vmc_r[env_ids]
        info_updates["_vmc_L0"] = env._vmc_L0[env_ids]
        info_updates["_vmc_theta_dot"] = env._vmc_theta_dot[env_ids]
        info_updates["_vmc_L0_dot"] = env._vmc_L0_dot[env_ids]
        info_updates["_action_t2"] = env._action_t2[env_ids]
        info_updates["_action_t3"] = env._action_t3[env_ids]
        info_updates["qacc"] = np.zeros((len(env_ids), NUM_BALANCE_ACTIONS), dtype=env._np_dtype)
        info_updates["torques"] = np.zeros((len(env_ids), NUM_BALANCE_ACTIONS), dtype=env._np_dtype)
        info_updates["_base_mass"] = env._cached_base_mass[env_ids]
        info_updates["_base_com"] = env._cached_base_com[env_ids]
        info_updates["_ground_friction"] = env._cached_ground_friction[env_ids]
        info_updates["_vmc_ff"] = env._vmc_ff[env_ids]

        dr = getattr(env._cfg, "domain_rand", None)
        if dr is not None and getattr(dr, "randomize_default_dof_pos", False):
            low, high = dr.randomize_default_dof_pos_range
            env._default_dof_pos[env_ids] = env._base_default_dof_pos[env_ids] + np.random.uniform(
                low, high, size=(len(env_ids), 4)
            ).astype(env._np_dtype)
        else:
            env._default_dof_pos[env_ids] = env._base_default_dof_pos[env_ids]

        return env._compute_obs(info_updates, gyro, gravity_body, dof_pos, dof_vel, local_linvel=linvel, env_ids=env_ids,
                              world_linvel=np.zeros((len(env_ids), 3), dtype=env._np_dtype))

    def _sample_commands(self, env, num_reset, env_ids=None):
        dtype = get_global_dtype()
        # 每个 env 用自己的课程边界（curriculum 是按 env 独立升降的）
        _ids = np.arange(num_reset) if env_ids is None else np.asarray(env_ids)
        vel_env = np.asarray(env._curriculum.cmd_vel_range_env, dtype=dtype)[_ids]
        yaw_env = np.asarray(env._curriculum.cmd_yaw_range_env, dtype=dtype)[_ids]
        vx_low_arr = vel_env[:, 0].copy()
        vx_high_arr = vel_env[:, 1].copy()
        yaw_low_arr = yaw_env[:, 0].copy()
        yaw_high_arr = yaw_env[:, 1].copy()

        # ── 地形相关 cmdvx 限制 / 台阶偏置 ──
        terrain_types = None
        if env_ids is not None and hasattr(env, '_spawn'):
            _get_terrain = getattr(env._spawn, "get_terrain_type_for", None)
            if _get_terrain is not None:
                terrain_types = _get_terrain(env_ids)
        if terrain_types is not None:
            (
                vx_low_arr,
                vx_high_arr,
                t_min_abs_frac,
                yaw_low_arr,
                yaw_high_arr,
            ) = apply_stair_command_limits(
                terrain_types,
                vx_low_arr,
                vx_high_arr,
                yaw_low_arr,
                yaw_high_arr,
                env.cfg.commands,
            )
        else:
            t_min_abs_frac = np.zeros(num_reset, dtype=dtype)

        use_buckets = bool(env._buckets_active())
        buckets = None
        if use_buckets:
            commands, buckets = env._sample_bucketed_commands(
                num_reset, vx_low_arr, vx_high_arr, yaw_low_arr, yaw_high_arr
            )
        else:
            commands = np.stack(
                [
                    np.random.uniform(vx_low_arr, vx_high_arr),
                    np.zeros(num_reset, dtype=dtype),
                    np.random.uniform(yaw_low_arr, yaw_high_arr),
                ],
                axis=1,
            ).astype(dtype)
        commands[:, 0] = np.clip(commands[:, 0], vx_low_arr, vx_high_arr)

        zero_small_xy_commands(commands, threshold=0.05)
        # 台阶地形：把 |vx| 抬离 0（放在 zero_small 之后，否则刚抬起来的命令又被清零）。
        # spin 分块本来要求 vx=0（就地旋转），不能抬，所以把它们的偏置清零。
        _bias_frac = t_min_abs_frac
        if buckets is not None:
            _bias_frac = np.where(np.asarray(buckets) == 2, 0.0, t_min_abs_frac)
        commands[:, 0] = apply_terrain_vx_bias(commands[:, 0], vx_low_arr, vx_high_arr, _bias_frac)

        # 全地形 |vx| 幅度下限：台阶已有正向硬下界（_bias_frac>0），不重复作用；
        # spin 分块要求 vx=0（就地旋转），也不能抬。
        _floor_frac = np.full(
            num_reset, float(getattr(env.cfg.commands, "cmd_min_abs_vx_frac", 0.0)), dtype=dtype
        )
        _floor_frac = np.where(_bias_frac > 0.0, 0.0, _floor_frac)
        if buckets is not None:
            _floor_frac = np.where(np.asarray(buckets) == 2, 0.0, _floor_frac)
        commands[:, 0] = apply_abs_vx_floor(commands[:, 0], vx_low_arr, vx_high_arr, _floor_frac)

        # 旧规则「|yaw|>3 → vx 清零」已移除：vx/yaw 组合完全由分块决定
        # （normal 交叠采样、dash 限 yaw、spin 强制 vx=0 并由 _spin_mask 标记）。
        if env_ids is not None:
            env._spin_mask[env_ids] = False
            if buckets is not None:
                env._cmd_bucket_env[env_ids] = buckets
                env._spin_mask[env_ids[buckets == 2]] = True

        standing_prob = float(getattr(env.cfg.commands, "rel_standing_envs", 0.0))
        if standing_prob > 0.0:
            standing = np.random.uniform(size=(num_reset,)) < min(standing_prob, 1.0)
            commands[standing, :3] = 0.0
        if getattr(env.cfg.commands, "heading_command", False):
            commands[:, 2] = 0.0

        if hasattr(env.cfg.commands, "height_limit"):
            hlim = np.asarray(env.cfg.commands.height_limit, dtype=dtype)
            height = np.asarray(
                np.random.uniform(float(hlim[0]), float(hlim[1]), size=(num_reset, 1)),
                dtype=dtype,
            )
            # ── 高台地形：高度目标设置为最大 ──
            if terrain_types is not None:
                plateau_mask = get_terrain_plateau_mask(terrain_types)
                if np.any(plateau_mask):
                    height[plateau_mask] = float(hlim[1])
        else:
            default_height = float(env.cfg.reward_config.base_height_target)
            height = np.full((num_reset, 1), default_height, dtype=dtype)
        commands = np.concatenate([commands, height], axis=1)

        # ── 跳跃命令：reset 时始终为 0，由中途 resample 触发 ──
        jump = np.zeros((num_reset, 1), dtype=dtype)
        commands = np.concatenate([commands, jump], axis=1)

        # 台阶兜底：只抬下界，上界跟随课程
        if terrain_types is not None:
            enforce_stair_vx_floor(
                commands,
                stair_terrain_mask(terrain_types),
                float(getattr(env.cfg.commands, "stair_min_vx", 0.0)),
            )
        return commands
# =====================================================================
# 主环境类
# =====================================================================


@registry.env("BalanceInfantryJoystickPower", sim_backend="mujoco")
class BalanceInfantryJoystickPowerEnv(BalanceInfantryBaseEnv):
    _cfg: BalanceInfantryJoystickPowerCfg

    def __init__(self, cfg: BalanceInfantryJoystickPowerCfg | None = None,
                 num_envs: int = 1, backend_type: str = "mujoco"):
        cfg = cfg or BalanceInfantryJoystickPowerCfg()
        if cfg.scene.terrain is not None and cfg.scene.terrain.generator is not None:
            _tg = cfg.scene.terrain.generator
            if getattr(_tg, "selected_terrain_types", None):
                _sel = _tg.selected_terrain_types
                _tp = sum(_tg.sub_terrains[t].proportion for t in _sel)
                _tg.sub_terrains = {t: _tg.sub_terrains[t] for t in _sel}
                _norm = 1.0 / _tp if _tp > 0 else 1.0
                for sub in _tg.sub_terrains.values():
                    object.__setattr__(sub, "proportion", sub.proportion * _norm)
                _tg.num_cols = len(_tg.sub_terrains)
        backend = create_backend(
            backend_type,
            cfg.scene,
            num_envs,
            cfg.sim_dt,
            base_name=cfg.asset.base_name,
            motrix_max_iterations=cfg.motrix_max_iterations,
        )
        super().__init__(cfg, backend, num_envs)
        self._np_dtype = get_global_dtype()

        # 力矩软壁垒用的逐关节限幅（冷路径读一次；拿不到就退回 None = 该项恒 0）
        self._tau_limit = self._read_actuator_torque_limits()
        # 软壁垒作用在哪些关节上：轮子的电气约束由功率投影负责（超 P_max 直接削力矩），
        # 机械夹紧由 _ctrl_upper 的 ±4 N·m 兜，力矩软壁垒只管腿的机械饱和，
        # 免得同一个轮子被两条项同时罚。
        _m = np.ones(NUM_BALANCE_ACTIONS, dtype=self._np_dtype)
        if bool(getattr(cfg.reward_config, "torque_limit_soft_legs_only", True)):
            _m[4:] = 0.0  # 4:6 是左右轮（与 motor_ctrl[:, 4:6] 的约定一致）
        self._tau_soft_weight = _m

        # 台阶攀爬事件状态机（每个 env 一份；reset 时清零）
        self._init_stair_climb_state()

        self._height_scan_dim = len(cfg.terrain_scan.measured_points_x) * len(
            cfg.terrain_scan.measured_points_y
        )
        init_height_scan_sensor(self, cfg.terrain_scan, cfg.asset.base_name)

        self._terrain_surface_sampler = getattr(backend, "terrain_surface_sampler", None)
        terrain_origins = getattr(backend, "terrain_origins", None)
        self._scene_terrain_origins = terrain_origins if terrain_origins is not None else None
        terrain_generator = cfg.scene.terrain.generator if cfg.scene.terrain is not None else None
        if self._scene_terrain_origins is not None and terrain_generator is not None:
            self._spawn = TerrainSpawnManager(
                num_envs,
                self._scene_terrain_origins,
                cell_size=float(terrain_generator.size[0]),
                cfg=cfg.terrain_curriculum,
                terrain_surface_sampler=self._terrain_surface_sampler,
                terrain_type_names=list(terrain_generator.sub_terrains.keys()),
            )

        try:
            self._right_wheel_body_id = self._backend.get_body_ids(["right_wheel_link"])[0]
            self._left_wheel_body_id = self._backend.get_body_ids(["left_wheel_link"])[0]
            self._base_body_id = self._backend.get_body_ids([cfg.asset.base_name])[0]
        except Exception:
            self._right_wheel_body_id = None
            self._left_wheel_body_id = None
            self._base_body_id = 0

        terrain_cfg = getattr(cfg.scene, 'terrain', None)
        geom_name = terrain_cfg.geom_name if terrain_cfg is not None else 'floor'
        self._ground_geom_id = self._backend.get_geom_id(geom_name)
        self._cached_base_mass = np.zeros(num_envs, dtype=self._np_dtype)
        self._cached_total_mass = np.zeros(num_envs, dtype=self._np_dtype)
        self._cached_base_com = np.zeros((num_envs, 3), dtype=self._np_dtype)
        self._cached_ground_friction = np.zeros((num_envs, 2), dtype=self._np_dtype)

        ctrl_range = np.asarray(self._backend.get_actuator_ctrl_range(), dtype=np.float64)
        self._ctrl_lower = ctrl_range[:, 0].astype(self._np_dtype)
        self._ctrl_upper = ctrl_range[:, 1].astype(self._np_dtype)

        wheel_cfg = np.asarray(self._cfg.control_config.wheel_kd, dtype=self._np_dtype)
        self._wheel_kd = np.broadcast_to(wheel_cfg, (num_envs, NUM_WHEEL_ACTIONS)).copy()
        self._base_wheel_kd = self._wheel_kd.copy()
        self._last_motor_ctrl = np.zeros((num_envs, NUM_BALANCE_ACTIONS), dtype=self._np_dtype)

        ctrl_cfg = self._cfg.control_config
        self._leg_kp = np.tile(np.array(ctrl_cfg.leg_kp, dtype=self._np_dtype), (num_envs, 1))
        self._leg_kd = np.tile(np.array(ctrl_cfg.leg_kd, dtype=self._np_dtype), (num_envs, 1))
        self._base_leg_kp = self._leg_kp.copy()
        self._base_leg_kd = self._leg_kd.copy()

        self._vmc_ff = np.full(num_envs, ctrl_cfg.vmc.feedforward_force, dtype=self._np_dtype)
        self._base_vmc_ff = self._vmc_ff.copy()
        self._effective_vmc_ff = self._vmc_ff.copy()

        self._base_default_dof_pos = np.broadcast_to(
            self.get_dof_pos()[0, :4].copy(), (num_envs, 4)
        )
        self._default_dof_pos = self._base_default_dof_pos.copy()

        self._backend.set_pre_step_control(self._pre_step_motor_control)

        self._curriculum = CurriculumManager(cfg, num_envs)
        if self._cfg.debug_enabled:
            _cc = cfg.commands
            print(
                "  [cmd_cfg] 生效的课程配置: "
                f"sustain={getattr(_cc, 'cmd_curriculum_sustain_threshold', '?')}  "
                f"bad={getattr(_cc, 'cmd_curriculum_sustain_threshold_bad', '?')}  "
                f"min_cmd_speed={getattr(_cc, 'cmd_curriculum_min_cmd_speed', '未配置→0')}  "
                f"initial_vel_range={getattr(_cc, 'initial_vel_range', '?')}  "
                f"vel_limit_x={_cc.vel_limit[1][0]}  "
                f"yaw_step={float(self._curriculum._cmd_yaw_step):.3f}"
                f"/{int(self._curriculum._cmd_promote_needed)}次  "
                f"enabled={getattr(_cc, 'cmd_curriculum_enabled', '?')}"
            )

        self._init_domain_randomization(BalanceInfantryJumpDomainRandomizationProvider())
        self._init_reward_functions()

        # 延迟终止 / 差分加速度所需缓冲
        self._vertex_touch_count = np.zeros(num_envs, dtype=np.int32)
        self._tilt_count = np.zeros(num_envs, dtype=np.int32)
        self._height_low_count = np.zeros(num_envs, dtype=np.int32)
        self._swing_count = np.zeros(num_envs, dtype=np.int32)
        
        self._flip_count = np.zeros(num_envs, dtype=np.int32)
        self._last_dof_vel_for_acc = np.zeros((num_envs, NUM_BALANCE_ACTIONS), dtype=self._np_dtype)
        self._last_rw_body = None   
        self._last_lw_body = None
        self._episode_steps = np.zeros(num_envs, dtype=np.int32)
        self._lift_force_scale = np.ones(num_envs, dtype=self._np_dtype)
        self._powerless_active = np.zeros(num_envs, dtype=bool)
        # ── 轮子功率：命令（每 episode 可随机）/ 实测 / 投影系数 ──
        self._wheel_power_cmd = np.full(
            num_envs, float(self._cfg.reward_config.wheel_power_limit), dtype=self._np_dtype)
        self._wheel_power_actual = np.zeros(num_envs, dtype=self._np_dtype)
        self._wheel_power_demand = np.zeros(num_envs, dtype=self._np_dtype)  # 投影前的"想要"
        self._wheel_power_ratio = np.zeros(num_envs, dtype=self._np_dtype)   # 施加上限比（≤1）
        self._wheel_power_demand_ratio = np.zeros(num_envs, dtype=self._np_dtype)  # 需求上限比（可 >1）
        self._wheel_power_scale = np.ones(num_envs, dtype=self._np_dtype)  # 投影用的 k
        # 时变功率命令：0 = 关（回合内恒定）；否则每隔 N 个控制步逐 env 重采样
        _pw_period_s = float(self._cfg.reward_config.wheel_power_cmd_resample_s) if hasattr(
            self._cfg.reward_config, "wheel_power_cmd_resample_s") else 0.0
        self._wheel_power_period_steps = int(round(_pw_period_s / max(float(self._cfg.ctrl_dt), 1e-6)))
        self._wheel_power_countdown = np.zeros(num_envs, dtype=np.int32)
        self._term_vertex = 0
        self._term_tilt = 0
        self._term_height_low = 0
        self._term_swing = 0
        self._term_loosened = False
        self._term_oob = 0            # 出界（terrain_out_of_bounds）
        self._term_stair_timeout = 0  # 台阶事件超时
        self._term_trunc = 0          # 到达 max_episode_seconds 被截断（不算摔倒）
        self._term_last_window = None  # 上一窗口的快照（窗口清零与 debug 打印同拍时的兜底）

        self._total_steps = 0
        self._term_window_steps = 0
        self._hit_vertex = 0
        self._hit_tilt = 0
        self._hit_height_low = 0
        self._hit_swing = 0
        

        self._episode_vel_sum = np.zeros(num_envs, dtype=self._np_dtype)
        self._episode_cmd_vel_sum = np.zeros(num_envs, dtype=self._np_dtype)
        self._episode_vel_sum_fwd = np.zeros(num_envs, dtype=self._np_dtype)
        self._episode_cmd_vel_sum_fwd = np.zeros(num_envs, dtype=self._np_dtype)
        self._episode_vel_sum_bwd = np.zeros(num_envs, dtype=self._np_dtype)
        self._episode_cmd_vel_sum_bwd = np.zeros(num_envs, dtype=self._np_dtype)
        self._episode_tilt_sum = np.zeros(num_envs, dtype=self._np_dtype)
        self._episode_swing_err_sum = np.zeros(num_envs, dtype=self._np_dtype)
        self._episode_height_err_sum = np.zeros(num_envs, dtype=self._np_dtype)
        self._episode_tracking_reward_sum = np.zeros(num_envs, dtype=self._np_dtype)
        self._spin_mask = np.zeros(num_envs, dtype=bool)
        # 指令分块标签：0=normal 1=dash 2=spin（仅统计用，不影响控制）
        self._cmd_bucket_env = np.zeros(num_envs, dtype=np.int8)
        self._leg_action_clip = 100.0  # curriculum 驱动，从 action_clip_initial 增长到 1.0
        self._prev_body_vx = np.zeros(num_envs, dtype=self._np_dtype)
        self._prev_world_vz = np.zeros(num_envs, dtype=self._np_dtype)
        # stand 抖动项的上一步速度（首次调用时按 shape 分配，见 _reward_stand）
        self._stand_prev_lin: np.ndarray | None = None
        self._stand_prev_ang: np.ndarray | None = None
        self._target_yaw = np.zeros(num_envs, dtype=self._np_dtype)
        # ── 手动观测归一化（31 维 = 底座 29 + 功率 2；obs_vel 打开时 34） ──
        # 组成: gyro(3) pitch(1) roll(1) cmd(4) last_act(6)
        #       dof_pos_err(4) dof_vel(6) vmc_θ(2) vmc_L0(2)
        #       [+ local_linvel(3) if obs_vel]
        self._obs_mean = np.array([
            0.0, 0.0, 0.0,     # 0-2:  gyro
            0.0,                # 3:    pitch
            0.0,                # 4:    roll
            0.0, 0.0, 0.29, 0.05,  # 5-8:  cmd(vx,vyaw,height,jump)
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # 9-14: last_actions
            0.0, 0.0, 0.0, 0.0, # 15-18: dof_pos_err
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,  # 19-24: dof_vel
            0.0, 0.0,           # 25-26: vmc_theta
            0.28, 0.28,         # 27-28: vmc_L0
            0.75,               # 29:   功率命令 P_max/P_ref（75W/100W）
            0.0,                # 30:   实测功率 P̂/P_ref（站立≈铜损+空载 3W）
        ], dtype=self._np_dtype)
        self._obs_std = np.array([
            0.34, 0.62, 2.0,      # 0-2:  gyro (z 2.0)
            0.15,               # 3:    pitch
            0.10,               # 4:    roll
            1.5, 2.0, 0.08, 0.22,  # 5-8:  cmd
            0.6, 0.6, 0.6, 0.6, 0.6, 0.6,  # 9-14: last_actions
            0.3, 0.3, 0.3, 0.3, # 15-18: dof_pos_err
            1.5, 1.5, 1.5, 1.5, 22.0, 22.0,  # 19-24: dof_vel (leg 1.5, wheel 22)
            0.4, 0.4,           # 25-26: vmc_theta
            0.05, 0.05,         # 27-28: vmc_L0
            0.30,               # 29:   功率命令
            0.50,               # 30:   实测功率
        ], dtype=self._np_dtype)
        if self._cfg.obs_vel:
            self._obs_mean = np.append(self._obs_mean, np.array([0.0, 0.0, 0.0], dtype=self._np_dtype))
            self._obs_std = np.append(self._obs_std, np.array([1.5, 0.5, 0.5], dtype=self._np_dtype))
        self._prev_leg_len = np.zeros((num_envs, 2), dtype=self._np_dtype)  # leg_length_rate 用
        # ── 轮子接触滤波（仅用于 wheel_contact / 离地判定，与跳跃无关）──
        self._contact_filt = np.ones((num_envs, 2), dtype=bool)
        self._last_contacts = np.zeros((num_envs, 2), dtype=bool)

        # ── VMC 状态缓冲 (五连杆) ──
        self._vmc_phi1 = np.zeros((num_envs, 2), dtype=self._np_dtype)
        self._vmc_phi4 = np.zeros((num_envs, 2), dtype=self._np_dtype)
        self._vmc_phi2 = np.zeros((num_envs, 2), dtype=self._np_dtype)
        self._vmc_phi3 = np.zeros((num_envs, 2), dtype=self._np_dtype)
        self._vmc_sigma1 = np.zeros((num_envs, 2), dtype=self._np_dtype)
        self._vmc_L0 = np.zeros((num_envs, 2), dtype=self._np_dtype)
        self._vmc_phi0 = np.zeros((num_envs, 2), dtype=self._np_dtype)
        self._vmc_L0_dot = np.zeros((num_envs, 2), dtype=self._np_dtype)
        self._vmc_phi0_dot = np.zeros((num_envs, 2), dtype=self._np_dtype)
        self._vmc_last_L0 = np.zeros((num_envs, 2), dtype=self._np_dtype)
        self._vmc_last_phi0 = np.zeros((num_envs, 2), dtype=self._np_dtype)
        self._vmc_last_gravity = np.zeros((num_envs, 3), dtype=self._np_dtype)
        self._vmc_theta_dot = np.zeros((num_envs, 2), dtype=self._np_dtype)
        # 奖励专用摆角速度 sitad：对 theta 差分并对 2π 解缠。
        # phi0 跨 atan2 分支切点（±π）时 theta 连续，因此不会产生 2π 假速度。
        self._swing_sitad = np.zeros((num_envs, 2), dtype=self._np_dtype)
        self._swing_last_theta = np.zeros((num_envs, 2), dtype=self._np_dtype)
        max_delay = max(self._cfg.control_config.action_delay_range)
        obs_delay_min, obs_delay_max = self._cfg.control_config.obs_delay_range
        if obs_delay_min == 0 and obs_delay_max == 0:
            obs_delay_min, obs_delay_max = self._cfg.control_config.action_delay_range
        self._max_delay = max(max_delay, obs_delay_max)
        self._vmc_targets_fifo = np.zeros((num_envs, max_delay + 1, 2, 3), dtype=self._np_dtype)
        self._action_delay_steps = np.zeros(num_envs, dtype=np.int32)
        self._obs_fifo = None
        self._obs_delay_steps = np.zeros(num_envs, dtype=np.int32)
        self._action_delay_range = (self._cfg.control_config.action_delay_range[0],
                                     self._cfg.control_config.action_delay_range[1])
        self._obs_delay_range = (obs_delay_min, obs_delay_max)
        self._vmc_targets = np.zeros((num_envs, 2, 3), dtype=self._np_dtype)  # 当前控制步目标
        self._vmc_F = np.zeros((num_envs, 2), dtype=self._np_dtype)        # VMC 虚拟推力
        self._vmc_T = np.zeros((num_envs, 2), dtype=self._np_dtype)        # VMC 虚拟力矩
        self._vmc_torques = np.zeros((num_envs, NUM_BALANCE_ACTIONS), dtype=self._np_dtype)  # VMC 计算的关节力矩
        self._vmc_J_lf = np.zeros((num_envs, 1), dtype=self._np_dtype)
        self._vmc_J_lr = np.zeros((num_envs, 1), dtype=self._np_dtype)
        self._vmc_J_rf = np.zeros((num_envs, 1), dtype=self._np_dtype)
        self._vmc_J_rr = np.zeros((num_envs, 1), dtype=self._np_dtype)
        self._vmc_just_reset = np.ones(num_envs, dtype=bool)

        self._prev_filtered_actions = np.zeros((num_envs, NUM_BALANCE_ACTIONS), dtype=self._np_dtype)
        self._action_smoothing = np.full(num_envs, float(self._cfg.control_config.action_smoothing), dtype=self._np_dtype)
        self._torque_scale = np.ones(num_envs, dtype=self._np_dtype)
        self._actuator_noise_std = np.zeros(num_envs, dtype=self._np_dtype)
        self._action_delay_steps = np.zeros(num_envs, dtype=np.int32)
        self._prev_targets_buffer = np.zeros((num_envs, NUM_BALANCE_ACTIONS), dtype=self._np_dtype)
        self._action_t2 = np.zeros((num_envs, NUM_BALANCE_ACTIONS), dtype=self._np_dtype)
        self._action_t3 = np.zeros((num_envs, NUM_BALANCE_ACTIONS), dtype=self._np_dtype)
        # 真实动作历史（供 action_smooth 二阶差分；与 critic 的 target 历史 _action_t2/t3 分开）
        self._prev_actions = np.zeros((num_envs, NUM_BALANCE_ACTIONS), dtype=self._np_dtype)
        self._prev2_actions = np.zeros((num_envs, NUM_BALANCE_ACTIONS), dtype=self._np_dtype)
        self._current_targets = np.zeros((num_envs, NUM_BALANCE_ACTIONS), dtype=self._np_dtype)
        self._cmd_vel_ref = float(self._cfg.commands.vel_limit[1][0])
        self._latest_obs_scaled = None

    def set_terrain_iteration(self, iteration: int) -> None:
        self._spawn.set_iteration(iteration)

    @property
    def obs_groups_spec(self) -> dict[str, int]:
        # 31 = 底座 29 + 功率命令 1 + 实测功率 1（功率两项只进 actor，不进 critic）
        obs_dim = 31 + (3 if self._cfg.obs_vel else 0)
        return {"obs": obs_dim, "critic": 68 + self._height_scan_dim}

    # -----------------------------------------------------------------
    # reset：清零缓存
    # -----------------------------------------------------------------

    def reset(self, env_indices: np.ndarray):
        env_ids = np.asarray(env_indices, dtype=np.int32)

        self._curriculum.on_reset(
            env_ids,
            self._episode_vel_sum_fwd,
            self._episode_cmd_vel_sum_fwd,
            self._episode_vel_sum_bwd,
            self._episode_cmd_vel_sum_bwd,
            self._episode_steps,
            self._episode_tilt_sum,
            self._episode_swing_err_sum,
            self._episode_height_err_sum,
            self._episode_tracking_reward_sum,
        )

        # 先清零 spin_mask，_sample_commands 里会重新设置
        self._spin_mask[env_ids] = False
        # 功率上限命令：每 episode 在 [min, max] 均匀采样（关闭随机时保持配置常量）
        _rc_pow = self._cfg.reward_config
        if bool(getattr(_rc_pow, "wheel_power_cmd_random", False)):
            self._wheel_power_cmd[env_ids] = np.random.uniform(
                float(_rc_pow.wheel_power_limit_min),
                float(_rc_pow.wheel_power_limit_max),
                size=env_ids.size,
            ).astype(self._np_dtype)
        else:
            self._wheel_power_cmd[env_ids] = float(_rc_pow.wheel_power_limit)
        # 静止空载功率 2·c0 作为占位：真正测量要等 reset 后的第一个 substep，
        # 留 0 会让重生那一帧的 obs 报一个物理上不存在的 0 W（两轮空载恒定要 2.9 W）。
        _pw_idle = 2.0 * float(_rc_pow.wheel_power_const)
        self._wheel_power_actual[env_ids] = _pw_idle
        self._wheel_power_demand[env_ids] = _pw_idle
        self._wheel_power_ratio[env_ids] = _pw_idle / self._wheel_power_cmd[env_ids]
        self._wheel_power_demand_ratio[env_ids] = _pw_idle / self._wheel_power_cmd[env_ids]
        self._wheel_power_scale[env_ids] = 1.0
        if self._wheel_power_period_steps > 0:
            self._wheel_power_countdown[env_ids] = self._wheel_power_period_steps
        self._prev_leg_len[env_ids] = 0.0
        self._prev_world_vz[env_ids] = 0.0
        self._contact_filt[env_ids] = False
        self._last_contacts[env_ids] = False
        self._prev_filtered_actions[env_ids] = 0.0
        self._reset_stair_climb_state(env_ids)
        self._stair_event[env_ids] = 0

        obs, info = super().reset(env_ids)

        self._cached_base_mass[env_ids] = self._backend.get_body_mass()[self._base_body_id]
        self._cached_total_mass[env_ids] = np.sum(self._backend.get_body_mass()[self._backend.get_body_subtree_ids(self._base_body_id)])
        self._cached_base_com[env_ids] = self._backend.get_body_ipos()[self._base_body_id]
        if self._ground_geom_id is not None:
            geom_friction = self._backend.get_geom_friction()
            self._cached_ground_friction[env_ids] = geom_friction[self._ground_geom_id, :2]

        dr = getattr(self._cfg, "domain_rand", None)
        if dr is not None:
            vmc_ff = np.asarray(info.get("vmc_ff_multiplier", np.ones((len(env_ids), 1))), dtype=self._np_dtype).flatten()
            wheel_kd = np.asarray(info.get("wheel_kd_multiplier", np.ones((len(env_ids), 1))), dtype=self._np_dtype).flatten()
            leg_kp = np.asarray(info.get("leg_kp_multiplier", np.ones((len(env_ids), 1))), dtype=self._np_dtype).flatten()
            leg_kd = np.asarray(info.get("leg_kd_multiplier", np.ones((len(env_ids), 1))), dtype=self._np_dtype).flatten()
            self._vmc_ff[env_ids] = self._base_vmc_ff[env_ids] * vmc_ff
            self._wheel_kd[env_ids] = self._base_wheel_kd[env_ids] * wheel_kd.reshape(-1, 1)
            self._leg_kp[env_ids] = self._base_leg_kp[env_ids] * leg_kp.reshape(-1, 1)
            self._leg_kd[env_ids] = self._base_leg_kd[env_ids] * leg_kd.reshape(-1, 1)
            self._cached_total_mass[env_ids] *= vmc_ff

        self._action_smoothing[env_ids] = np.asarray(
            info.get("action_smoothing", np.full(len(env_ids), self._cfg.control_config.action_smoothing)),
            dtype=self._np_dtype,
        )
        self._torque_scale[env_ids] = np.asarray(
            info.get("torque_scale", np.ones(len(env_ids))),
            dtype=self._np_dtype,
        ).flatten()
        self._actuator_noise_std[env_ids] = np.asarray(
            info.get("actuator_noise_std", np.zeros(len(env_ids))),
            dtype=self._np_dtype,
        ).flatten()

        self._vertex_touch_count[env_ids] = 0
        self._tilt_count[env_ids] = 0
        self._height_low_count[env_ids] = 0
        self._swing_count[env_ids] = 0
        
        self._flip_count[env_ids] = 0
        self._last_dof_vel_for_acc[env_ids] = 0.0
        self._last_motor_ctrl[env_ids] = 0.0
        cur_n = getattr(self, "_last_rw_body", None)
        total = cur_n.shape[0] if isinstance(cur_n, np.ndarray) else 0
        if total == 0 or total < int(env_ids.max()) + 1:
            n = len(self._vertex_touch_count)
            self._last_rw_body = np.zeros(n, dtype=get_global_dtype())
            self._last_lw_body = np.zeros(n, dtype=get_global_dtype())
            self._swing_first_step = np.ones(n, dtype=bool)
        self._swing_first_step[env_ids] = True
        self._episode_steps[env_ids] = 0
        self._lift_force_scale[env_ids] = info["lift_force_scale"]
        self._powerless_active[env_ids] = np.random.random(len(env_ids)) < self._cfg.reward_config.powerless_probability
        self._vmc_targets_fifo[env_ids] = 0.0
        self._vmc_targets[env_ids] = 0.0
        self._current_targets[env_ids] = self.default_angles
        self._prev_targets_buffer[env_ids] = self.default_angles
        self._action_t2[env_ids] = self.default_angles
        self._action_t3[env_ids] = self.default_angles
        self._prev_actions[env_ids] = 0.0
        self._prev2_actions[env_ids] = 0.0

        self._vmc_last_L0[env_ids] = 0.0
        self._vmc_last_phi0[env_ids] = 0.0
        self._vmc_last_gravity[env_ids] = 0.0
        self._vmc_just_reset[env_ids] = True
        self._vmc_L0[env_ids] = 0.0
        self._vmc_phi0[env_ids] = 0.0
        self._vmc_L0_dot[env_ids] = 0.0
        self._vmc_phi0_dot[env_ids] = 0.0
        self._swing_sitad[env_ids] = 0.0
        self._swing_last_theta[env_ids] = 0.0
        self._vmc_F[env_ids] = 0.0
        self._vmc_T[env_ids] = 0.0
        self._vmc_torques[env_ids] = 0.0

        self._episode_vel_sum[env_ids] = 0.0
        self._episode_cmd_vel_sum[env_ids] = 0.0
        self._episode_vel_sum_fwd[env_ids] = 0.0
        self._episode_cmd_vel_sum_fwd[env_ids] = 0.0
        self._episode_vel_sum_bwd[env_ids] = 0.0
        self._episode_cmd_vel_sum_bwd[env_ids] = 0.0
        self._episode_tilt_sum[env_ids] = 0.0
        self._episode_swing_err_sum[env_ids] = 0.0
        self._episode_height_err_sum[env_ids] = 0.0
        self._episode_tracking_reward_sum[env_ids] = 0.0
        self._target_yaw[env_ids] = 0.0

        return obs, info

    # -----------------------------------------------------------------
    # action → PD torque
    # -----------------------------------------------------------------

    def _maybe_resample_power_cmd(self) -> None:
        """时变功率命令：按 ``wheel_power_cmd_resample_s`` 逐 env 重采样 P_max。

        每个控制步调一次（``apply_action`` 开头）。重采样后的限值在本步的 substep 里
        立刻生效，随后 ``update_state`` 算出的 obs 第 29 列就是新值——策略看到的预算与
        它被约束的预算是同一个数，差一拍都不行。
        """
        period = self._wheel_power_period_steps
        if period <= 0:
            return
        due = self._wheel_power_countdown <= 0
        if np.any(due):
            rc = self._cfg.reward_config
            idx = np.flatnonzero(due)
            if bool(getattr(rc, "wheel_power_cmd_random", False)):
                self._wheel_power_cmd[idx] = np.random.uniform(
                    float(rc.wheel_power_limit_min),
                    float(rc.wheel_power_limit_max),
                    size=idx.size,
                ).astype(self._np_dtype)
            else:
                self._wheel_power_cmd[idx] = float(rc.wheel_power_limit)
            self._wheel_power_countdown[idx] = period
        self._wheel_power_countdown -= 1

    def apply_action(self, actions: np.ndarray, state: NpEnvState) -> np.ndarray:
        self._maybe_resample_power_cmd()
        leg_clip = self._leg_action_clip
        wheel_clip = self._cfg.control_config.clip_actions
        clipped = actions.copy()
        clipped[:, [0, 1, 2, 3]] = np.clip(actions[:, [0, 1, 2, 3]], -leg_clip, leg_clip)
        clipped[:, [4, 5]] = np.clip(actions[:, [4, 5]], -wheel_clip, wheel_clip)

        alpha = self._action_smoothing  # per-env 随机化 α (训练时 DR, 部署时固定)
        mask = alpha < 1.0
        if np.any(mask):
            smoothed = alpha[mask, np.newaxis] * clipped[mask] + (1.0 - alpha[mask, np.newaxis]) * self._prev_filtered_actions[mask]
            self._prev_filtered_actions[mask] = smoothed.copy()
            clipped[mask] = smoothed

        clipped_actions = np.asarray(clipped, dtype=self._np_dtype)
        # 动作历史后移：_prev_actions ← a_{t-1}，_prev2_actions ← a_{t-2}
        # 注意：_action_t2/_action_t3 存的是关节 target，不能用于动作差分
        self._prev2_actions[:] = self._prev_actions
        self._prev_actions[:] = state.info.get(
            "current_actions", np.zeros_like(self._prev_actions)
        )
        state.info["last_actions"] = state.info.get("current_actions", np.zeros_like(clipped_actions))

        exec_actions = clipped_actions

        self._action_t3[:] = self._action_t2
        self._action_t2[:] = self._prev_targets_buffer
        self._prev_targets_buffer[:] = self._current_targets

        ctrl_cfg = self._cfg.control_config
        default_dof = self._default_dof_pos  # (num_envs, 4): LF, RF, LR, RR

        # 腿关节：参考 CoD per-joint 物理限位缩放
        # action 0 → LF (joint 0), limits[0]=[-1.57, 2.40]
        lf_lower, lf_upper = JOINT_LIMITS[0]
        lf_default = default_dof[:, 0]
        lf_scale = ctrl_cfg.action_scale_joint
        lf_target = exec_actions[:, 0] * lf_scale + lf_default
        np.clip(lf_target, lf_lower, lf_upper, out=lf_target)

        # action 1 → RF (joint 1), limits[1]=[-1.57, 2.40]
        rf_lower, rf_upper = JOINT_LIMITS[1]
        rf_default = default_dof[:, 1]
        rf_scale = ctrl_cfg.action_scale_joint
        rf_target = exec_actions[:, 1] * rf_scale + rf_default
        np.clip(rf_target, rf_lower, rf_upper, out=rf_target)

        # action 2 → LR (joint 2), limits[2]=[-1.57, 1.57]
        lr_lower, lr_upper = JOINT_LIMITS[2]
        lr_default = default_dof[:, 2]
        lr_scale = ctrl_cfg.action_scale_joint
        lr_target = exec_actions[:, 2] * lr_scale + lr_default
        np.clip(lr_target, lr_lower, lr_upper, out=lr_target)

        # action 3 → RR (joint 3), limits[3]=[-1.57, 1.57]
        rr_lower, rr_upper = JOINT_LIMITS[3]
        rr_default = default_dof[:, 3]
        rr_scale = ctrl_cfg.action_scale_joint
        rr_target = exec_actions[:, 3] * rr_scale + rr_default
        np.clip(rr_target, rr_lower, rr_upper, out=rr_target)

        # 轮子：速度控制
        lw_target = exec_actions[:, 4] * ctrl_cfg.action_scale_wheel
        rw_target = exec_actions[:, 5] * ctrl_cfg.action_scale_wheel

        # DEBUG: 打印模型原始输出和目标
        if self._cfg.debug_enabled:
            if not hasattr(self, '_debug_apply_count'):
                object.__setattr__(self, '_debug_apply_count', 0)
            if not hasattr(self, '_debug_print_flag'):
                object.__setattr__(self, '_debug_print_flag', False)
        if self._cfg.debug_enabled and self._debug_print_flag:
            debug_obs = self._debug_last_obs
            obs_names = ["gyro_x","gyro_y","gyro_z","pitch","roll","cmd_vel","cmd_yaw","cmd_h","cmd_jump",
                         "act0","act1","act2","act3","act4","act5",
                         "dof_err_LF","dof_err_RF","dof_err_LR","dof_err_RR",
                         "dvel_LF","dvel_RF","dvel_LR","dvel_RR","dvel_LW","dvel_RW",
                         "theta_l","theta_r","L0_l","L0_r",
                         "power_cmd","power_act"]
            if self._cfg.obs_vel:
                obs_names += ["linvel_x","linvel_y","linvel_z"]
            print(f"\n[DEBUG #{self._debug_obs_count}] obs_raw ({len(obs_names)}d)=")
            for i in range(len(debug_obs)):
                name = obs_names[i] if i < len(obs_names) else f"col{i}"
                print(f"  [{i:2d}] {name:14s} = {debug_obs[i]:+.8f}")
            print(f"  model_action = {exec_actions[0]}")
            object.__setattr__(self, '_debug_print_flag', False)

        self._vmc_targets[:, 0, 0] = lf_target
        self._vmc_targets[:, 0, 1] = lr_target
        self._vmc_targets[:, 0, 2] = lw_target
        self._vmc_targets[:, 1, 0] = rf_target
        self._vmc_targets[:, 1, 1] = rr_target
        self._vmc_targets[:, 1, 2] = rw_target

        targets = np.zeros((clipped_actions.shape[0], NUM_BALANCE_ACTIONS), dtype=self._np_dtype)
        targets[:, 0] = lf_target
        targets[:, 1] = rf_target
        targets[:, 2] = lr_target
        targets[:, 3] = rr_target
        targets[:, 4] = lw_target
        targets[:, 5] = rw_target

        state.info["current_actions"] = clipped_actions
        self._current_targets[:] = targets

        return targets

    def _update_vmc_state(self) -> None:
        """更新 VMC 虚拟状态: 五连杆正运动学计算 L₀, φ₀, φ₂, φ₃, σ₁ 及其速度。

        电机 → 五连杆映射:
            左腿: φ₁ = dof_pos[2] (LR, 后大腿) + 150°,  φ₄ = dof_pos[0] (LF, 前大腿) + 30°
            右腿: φ₁ = dof_pos[3] (RR, 后大腿) + 150°,  φ₄ = dof_pos[1] (RF, 前大腿) + 30°
        """
        vmc_cfg = self._cfg.control_config.vmc
        joint_pos = self.get_dof_pos()
        sim_dt = float(self._cfg.sim_dt)

        phi1 = np.stack([
            joint_pos[:, 2] + 5*np.pi/6,       # 左腿: LR (后大腿) + 150°
            joint_pos[:, 3] + 5*np.pi/6,       # 右腿: RR (后大腿) + 150°
        ], axis=1)
        phi4 = np.stack([
            joint_pos[:, 0] + np.pi/6,          # 左腿: LF (前大腿) + 30°
            joint_pos[:, 1] + np.pi/6,          # 右腿: RF (前大腿) + 30°
        ], axis=1)

        L0, phi0, phi2, phi3, sigma1 = forward_kinematics_fivebar(
            phi1, phi4,
            vmc_cfg.L1, vmc_cfg.L2, vmc_cfg.L3, vmc_cfg.L4, vmc_cfg.L5,
        )

        self._vmc_phi1 = phi1
        self._vmc_phi4 = phi4
        self._vmc_L0 = L0
        self._vmc_phi0 = phi0
        self._vmc_phi2 = phi2
        self._vmc_phi3 = phi3
        self._vmc_sigma1 = sigma1

        if np.any(self._vmc_just_reset):
            self._vmc_last_L0[self._vmc_just_reset] = L0[self._vmc_just_reset]
            self._vmc_last_phi0[self._vmc_just_reset] = phi0[self._vmc_just_reset]
            self._vmc_L0_dot[self._vmc_just_reset] = 0.0
            self._vmc_phi0_dot[self._vmc_just_reset] = 0.0
            self._vmc_just_reset[:] = False
        else:
            self._vmc_L0_dot = (L0 - self._vmc_last_L0) / sim_dt
            self._vmc_phi0_dot = (phi0 - self._vmc_last_phi0) / sim_dt

        self._vmc_last_L0 = L0.copy()
        self._vmc_last_phi0 = phi0.copy()

    def _compute_state(self) -> None:
        """每物理步：更新 VMC 原始量 → 派生状态量 (θ, θ̇, world-frame θ)。"""
        just_reset = self._vmc_just_reset.copy()
        self._update_vmc_state()
        quat = self.get_base_quat()
        gravity_body = self._compute_gravity_body(quat)

        if np.any(just_reset):
            self._vmc_last_gravity[just_reset] = gravity_body[just_reset]
            pitch_dot = np.zeros(len(gravity_body), dtype=self._np_dtype)
        else:
            sim_dt = float(self._cfg.sim_dt)
            pitch_dot = (gravity_body[:, 0] - self._vmc_last_gravity[:, 0]) / sim_dt

        self._vmc_last_gravity = gravity_body.copy()
        pitch = np.arcsin(np.clip(gravity_body[:, 0], -1.0, 1.0))

        self._vmc_theta_dot = -self._vmc_phi0_dot - pitch_dot[:, np.newaxis]
        self._theta_vmc_l = (np.pi / 2 - self._vmc_phi0[:, 0] + pitch + np.pi) % (2.0 * np.pi) - np.pi
        self._theta_vmc_r = (np.pi / 2 - self._vmc_phi0[:, 1] + pitch + np.pi) % (2.0 * np.pi) - np.pi

        # 奖励用摆角速度 sitad：直接对 theta 差分。theta 已 mod 2π 折回 [-π, π]，
        # phi0 跨 atan2 分支切点时 theta 连续；这里再做一次最短弧解缠兜底。
        theta_cur = np.column_stack([self._theta_vmc_l, self._theta_vmc_r])
        theta_delta = theta_cur - self._swing_last_theta
        theta_delta = (theta_delta + np.pi) % (2.0 * np.pi) - np.pi
        self._swing_sitad = theta_delta / float(self._cfg.sim_dt)
        if np.any(just_reset):
            self._swing_sitad[just_reset] = 0.0
        self._swing_last_theta = theta_cur.copy()

    def _compute_vmc_torques(self, backend: Any) -> np.ndarray:
        """纯 VMC 重力前馈: mg/cos(θ) → 雅可比映射 → 关节力矩。

        Returns:
            vmc_torques: shape (num_envs, 6), 叠加到 PD 力矩上的 VMC 前馈力矩
        """
        vmc_cfg = self._cfg.control_config.vmc

        # VMC 前馈力退火: curriculum scale=0 → 满前馈, scale=1 → 目标值
        # play 模式不跑课程，scale 恒停在初值 0，会拿到满额 feedforward_force；
        # 而训练结束时 scale=1、前馈已退到 ff_anneal_target。按 scale=1 处理让 play
        # 用的是训练末态的前馈，避免 play 与训练不一致。
        curriculum_scale = 1.0 if getattr(self, "_play_mode", False) else self._get_curriculum_scale()
        target_ff = float(getattr(vmc_cfg, "ff_anneal_target", 0.0))
        base_annealed = self._base_vmc_ff * (1.0 - curriculum_scale) + target_ff * curriculum_scale
        # where= 版本：np.where 会把两个分支都算一遍，0/0 会产生 nan 并抛
        # RuntimeWarning（结果虽被丢弃，日志里仍然是一堆告警）。
        _base_ff = self._base_vmc_ff
        dr_mult = np.divide(self._vmc_ff, _base_ff, out=np.ones_like(_base_ff), where=_base_ff > 1e-6)
        effective_vmc_ff = base_annealed * dr_mult
        self._effective_vmc_ff = effective_vmc_ff

        theta_world = np.column_stack([self._theta_vmc_l, self._theta_vmc_r])
        theta_abs = np.abs(theta_world)
        ramp = np.clip((np.pi / 3 - theta_abs) / (np.pi / 6), 0.0, 1.0)
        feedforward = effective_vmc_ff.reshape(-1, 1) / np.cos(np.clip(theta_world, -1.5, 1.5)) * ramp

        tau1, tau4 = compute_vmc_torques_fivebar(
            self._vmc_phi1, self._vmc_phi4,
            self._vmc_phi0, self._vmc_phi2, self._vmc_phi3, self._vmc_sigma1,
            self._vmc_L0,
            self._vmc_L0_dot,
            theta_world, self._vmc_theta_dot,
            theta_world, self._vmc_L0,
            vmc_cfg.L1, vmc_cfg.L4,
            np.zeros_like(theta_world), np.zeros_like(theta_world),
            np.zeros_like(theta_world), np.zeros_like(theta_world),
            feedforward,
        )

        # 存储 VMC 虚拟力/力矩，供调试打印
        self._vmc_F = feedforward
        self._vmc_T = np.zeros_like(feedforward)

        vmc_torques = np.zeros((self._num_envs, NUM_BALANCE_ACTIONS), dtype=self._np_dtype)
        vmc_torques[:, 0] = tau4[:, 0]   # τ₄ → LF (左前)
        vmc_torques[:, 2] = tau1[:, 0]   # τ₁ → LR (左后)
        vmc_torques[:, 3] = tau1[:, 1]   # τ₁ → RR (右后)
        vmc_torques[:, 1] = tau4[:, 1]   # τ₄ → RF (右前)

        # Jacobian 列（每腿 2 关节 → 1 个沿腿方向的力），供后续反推 F_actual
        F_safe = np.where(np.abs(feedforward) > 1e-3, feedforward, np.copysign(1e-3, feedforward))
        self._vmc_J_lf = (vmc_torques[:, 0:1] / F_safe[:, 0:1]).astype(self._np_dtype)
        self._vmc_J_lr = (vmc_torques[:, 2:3] / F_safe[:, 0:1]).astype(self._np_dtype)
        self._vmc_J_rf = (vmc_torques[:, 1:2] / F_safe[:, 1:2]).astype(self._np_dtype)
        self._vmc_J_rr = (vmc_torques[:, 3:4] / F_safe[:, 1:2]).astype(self._np_dtype)

        return vmc_torques

    def _compute_vmc_feedforward_torques(self, force: float | None = None) -> np.ndarray:
        """无力期专用：只有一个不淡出的重力前馈（Tp = 0，轮驱为 0）。

        ``force`` 给定时用这个**固定**力（N/腿），与 ``feedforward_force`` / DR / 课程
        全部无关；``None`` 时退回 ``_effective_vmc_ff``（旧行为）。
        """
        vmc_cfg = self._cfg.control_config.vmc
        ff = (
            self._effective_vmc_ff
            if force is None
            else np.full_like(self._effective_vmc_ff, float(force))
        )
        theta_world = np.column_stack([self._theta_vmc_l, self._theta_vmc_r])
        return vmc_feedforward_torques_no_ramp(
            ff, theta_world,
            self._vmc_phi1, self._vmc_phi4, self._vmc_phi0,
            self._vmc_phi2, self._vmc_phi3, self._vmc_sigma1, self._vmc_L0,
            vmc_cfg.L1, vmc_cfg.L4, self._num_envs, self._np_dtype,
        )

    def _pre_step_motor_control(self, backend: Any, policy_ctrl: np.ndarray) -> np.ndarray:
        lift_force = np.zeros((self._num_envs, 1, 3), dtype=self._np_dtype)
        lift_force[:, 0, 2] = (self._cfg.reward_config.lift_force_max * self._lift_force_scale
                               / self._cfg.sim_substeps)
        backend.apply_body_force(np.array([self._base_body_id]), lift_force)

        self._compute_state()

        joint_pos = self.get_dof_pos()
        joint_vel = self.get_dof_vel()

        self._vmc_targets_fifo[:, 1:, :, :] = self._vmc_targets_fifo[:, :-1, :, :]
        self._vmc_targets_fifo[:, 0, :, :] = self._vmc_targets

        delay_idx = np.random.randint(
            self._action_delay_range[0], self._action_delay_range[1] + 1, self._num_envs,
        ).astype(np.int32)
        lf_ref = self._vmc_targets_fifo[np.arange(self._num_envs), delay_idx, 0, 0]
        lr_ref = self._vmc_targets_fifo[np.arange(self._num_envs), delay_idx, 0, 1]
        lw_ref = self._vmc_targets_fifo[np.arange(self._num_envs), delay_idx, 0, 2]
        rf_ref = self._vmc_targets_fifo[np.arange(self._num_envs), delay_idx, 1, 0]
        rr_ref = self._vmc_targets_fifo[np.arange(self._num_envs), delay_idx, 1, 1]
        rw_ref = self._vmc_targets_fifo[np.arange(self._num_envs), delay_idx, 1, 2]

        joint_targets = np.column_stack([lf_ref, rf_ref, lr_ref, rr_ref, lw_ref, rw_ref])

        motor_ctrl = compute_balance_motor_ctrl(
            joint_targets, joint_pos, joint_vel,
            self._leg_kp, self._leg_kd, self._wheel_kd,
            self._ctrl_lower, self._ctrl_upper,
            np.zeros_like(joint_pos),
        )

        vmc_torques = self._compute_vmc_torques(backend)
        self._vmc_torques = vmc_torques.copy()
        motor_ctrl += vmc_torques

        powerless_steps = int(self._curriculum.effective_powerless_duration / self._cfg.ctrl_dt)
        mask = (self._episode_steps < powerless_steps) & self._powerless_active
        if np.any(mask):
            # 无力期：关掉 PD 与轮驱，只保留**固定**的蹬腿前馈。
            # 用 powerless_feedforward_force（独立常量），不吃 feedforward_force ——
            # 后者是常规 VMC 重力补偿系数（配 0），吃它会让这段又变回纯 0 扭矩。
            _pw_ff = float(getattr(self._cfg.reward_config, "powerless_feedforward_force", 0.0))
            if _pw_ff > 0.0:
                motor_ctrl[mask] = self._compute_vmc_feedforward_torques(_pw_ff)[mask]
            else:
                motor_ctrl[mask] = 0.0

        motor_ctrl *= self._torque_scale[:, np.newaxis]

        noise_add = np.random.randn(*motor_ctrl.shape).astype(self._np_dtype) * self._actuator_noise_std[:, np.newaxis]
        motor_ctrl += noise_add
        np.clip(motor_ctrl, self._ctrl_lower, self._ctrl_upper, out=motor_ctrl)

        # ── 轮子功率：先测，再（可选）投影回上限以内 ──
        motor_ctrl = self._apply_wheel_power_limit(motor_ctrl, joint_vel)

        self._last_motor_ctrl = motor_ctrl.copy()

        if self._cfg.debug_enabled:
            self._debug_joint_pos = joint_pos
            self._debug_joint_vel = joint_vel
            self._debug_motor_ctrl = motor_ctrl
        return motor_ctrl

    # -----------------------------------------------------------------
    # 轮子功率：测量 + 超限投影
    # -----------------------------------------------------------------

    def _wheel_power_of(self, tau_w: np.ndarray, omega_w: np.ndarray) -> np.ndarray:
        """单轮功率 W，形状同入参。

        ``P = relu(τ·ω + c_cu·τ² + c_ω·ω² + c0)``

        与实机 ``reference/power.c`` 的 ``initial_give_power`` 逐项对应：机械项 τ·ω、
        铜损 k2·I²（换成 c_cu·τ²）、铁损/风阻 k1·rpm²（换成 c_ω·ω²）、空载常数 k3。
        负功率（被反拖 / 回馈）按实机做法置 0 不计入总功率。

        单位换算（power.c 里 τ 走 mA、ω 走转子 rpm，这里走轮侧 N·m / rad/s，
        减速比 15.764 ⇒ 1 rad/s ≈ 150.535 rpm）：
        ``c_cu = k2/to_tor² = 1.372``、``c_ω = k1·150.535² = 3.2926e-3``。
        ``c_mech = Ct/to_tor×150.535 = 1.228``——power.c 拟合的是**电池侧输入功率**，
        多出的 0.228 是传动损耗（η≈0.81），不是 1。
        """
        rc = self._cfg.reward_config
        cm = float(rc.wheel_power_mech_scale)
        cu = float(rc.wheel_power_cu)
        cw = float(rc.wheel_power_omega2)
        c0 = float(rc.wheel_power_const)
        p = cm * tau_w * omega_w + cu * tau_w * tau_w + cw * omega_w * omega_w + c0
        return np.maximum(p, 0.0)

    def _apply_wheel_power_limit(self, motor_ctrl: np.ndarray, joint_vel: np.ndarray) -> np.ndarray:
        """测两轮总功率；超 ``wheel_power_cmd`` 时解出缩放系数 k，把轮力矩等比缩回上限。

        解的就是 ``power.c:104-110`` 的同一条式子——总功率对 k 是二次的：

            A·k² + B·k + C = P_max
            A = c_cu·Στ²      B = Στ·ω      C = Σ(c_ω·ω² + c0)

        取正根并夹进 ``[min_k, 1]``。``A≈0``（轮力矩≈0、只剩铜损）时退化为线性解。

        注意 relu 的方向是 ``relu(t) ≥ t``：被反拖的轮子贡献 0 而不是负值，"负功率抵扣"消失，
        所以闭式解**不**保证不超限（左轮驱动 + 右轮反拖即反例：解出 k=0.99 而实测 18 W 对
        上限 10 W）。因此闭式解之后必须用真实 relu 功率复核，超了改走二分——P(k) 是凸的
        （A≥0，relu 单调凸，求和保持凸），P(0) ≤ 上限时可行集是区间 [0, k*]，二分成立。
        只缩两轮（实机限的就是底盘电机）；``wheel_power_projection_legs=True`` 时四腿一起缩。

        副作用：写入 ``_wheel_power_actual``（投影后真正施加的功率）/ ``_wheel_power_ratio``
        / ``_wheel_power_scale``（本步 k），供观测与日志使用。
        """
        rc = self._cfg.reward_config
        tau_w = motor_ctrl[:, 4:6]
        omega_w = joint_vel[:, 4:6]
        p_demand = self._wheel_power_of(tau_w, omega_w).sum(axis=1)
        p_lim = np.maximum(np.asarray(self._wheel_power_cmd, dtype=p_demand.dtype), 1e-6)
        projected = False

        if bool(getattr(rc, "wheel_power_projection_enabled", False)):
            self._wheel_power_scale[:] = 1.0   # 未超限的 env 必须回 1，否则会残留上一步的 k
            over = p_demand > p_lim
            projected = bool(np.any(over))
            if projected:
                idx = np.nonzero(over)[0]
                tw, ow = tau_w[idx], omega_w[idx]
                A = float(rc.wheel_power_cu) * np.sum(tw * tw, axis=1)
                B = float(rc.wheel_power_mech_scale) * np.sum(tw * ow, axis=1)
                C = (float(rc.wheel_power_omega2) * np.sum(ow * ow, axis=1)
                     + 2.0 * float(rc.wheel_power_const))
                target = p_lim[idx]
                with np.errstate(divide="ignore", invalid="ignore"):
                    disc = B * B - 4.0 * A * (C - target)
                    quad_ok = A > 1e-12
                    k_quad = np.where(
                        quad_ok,
                        (-B + np.sqrt(np.maximum(disc, 0.0))) / (2.0 * np.where(quad_ok, A, 1.0)),
                        np.nan,
                    )
                    lin_ok = np.abs(B) > 1e-12
                    k_lin = np.where(lin_ok, (target - C) / np.where(lin_ok, B, 1.0), np.nan)
                    k = np.where(np.isnan(k_quad), k_lin, k_quad)
                k = np.nan_to_num(k, nan=1.0, posinf=1.0, neginf=0.0)
                k = np.clip(k, float(getattr(rc, "wheel_power_projection_min_k", 0.05)), 1.0)
                # relu 是 relu(t) ≥ t：被反拖的轮子贡献为 0 而不是负值，"负功率抵扣"消失，
                # 闭式解就可能仍然超限（左轮 0.8 + 右轮 −0.5 就是反例）。用真实 relu 功率
                # 复核，超了的改为二分。P(k) 是凸的（A≥0、relu 单调凸、求和凸），且 P(0)
                # ≤ 上限时可行集是 [0, k*]，二分不变量成立；P(0) 就超限则取 min_k 兜底。
                p_true = self._wheel_power_of(tw * k[:, np.newaxis], ow).sum(axis=1)
                bad = p_true > target + 1e-3   # 1 mW 容差：float32 舍入不算超限，别让闭式解白跑二分
                if np.any(bad):
                    bi = np.nonzero(bad)[0]
                    t_b, o_b, g_b = tw[bi], ow[bi], target[bi]
                    lo = np.zeros(bi.size, dtype=k.dtype)
                    hi = np.ones(bi.size, dtype=k.dtype)
                    reachable = self._wheel_power_of(np.zeros_like(t_b), o_b).sum(axis=1) <= g_b
                    for _ in range(12):   # 2^-12 ≈ 2.4e-4 的 k 精度足够，且只在 rare 分支跑
                        mid = 0.5 * (lo + hi)
                        p_mid = self._wheel_power_of(t_b * mid[:, np.newaxis], o_b).sum(axis=1)
                        ok = p_mid <= g_b
                        lo = np.where(ok, mid, lo)
                        hi = np.where(ok, hi, mid)
                    k[bi] = np.where(reachable, lo, float(getattr(rc, "wheel_power_projection_min_k", 0.05)))
                motor_ctrl[idx, 4:6] = tw * k[:, np.newaxis]
                if bool(getattr(rc, "wheel_power_projection_legs", False)):
                    motor_ctrl[idx, :4] *= k[:, np.newaxis]
                np.clip(motor_ctrl, self._ctrl_lower, self._ctrl_upper, out=motor_ctrl)
                self._wheel_power_scale[idx] = k.astype(self._np_dtype)
        else:
            self._wheel_power_scale[:] = 1.0

        # 记录**实际施加**的功率（投影后），这才是实机电池侧能看到的东西。
        # 没有动过力矩时等于需求，复用即可——热路径上省一次整组功率计算。
        if projected:
            p_applied = self._wheel_power_of(motor_ctrl[:, 4:6], omega_w).sum(axis=1)
        else:
            p_applied = p_demand
        self._wheel_power_actual = p_applied.astype(self._np_dtype)
        self._wheel_power_ratio = (p_applied / p_lim).astype(self._np_dtype)
        # 需求组：投影不削的时候与施加组相同；被削过就 > 1，用来区分
        # "贴着上限跑"（ratio≈1）和"想要三倍上限被砍下来"（demand_ratio≈3）。
        self._wheel_power_demand = p_demand.astype(self._np_dtype)
        self._wheel_power_demand_ratio = (p_demand / p_lim).astype(self._np_dtype)
        return motor_ctrl

    # -----------------------------------------------------------------
    # 传感器辅助
    # -----------------------------------------------------------------

    def get_accel(self) -> np.ndarray:
        return np.asarray(self._backend.get_sensor_data(self._cfg.sensor.accel), dtype=get_global_dtype())

    def get_upvector(self) -> np.ndarray:
        return np.asarray(self._backend.get_sensor_data(self._cfg.sensor.upvector), dtype=get_global_dtype())

    @staticmethod
    def _compute_gravity_body(quat: np.ndarray) -> np.ndarray:
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        gx = 2 * (x * z - w * y)
        gy = 2 * (y * z + w * x)
        gz = 1 - 2 * (x * x + y * y)
        return np.stack([gx, gy, gz], axis=1)

    def get_wheel_pos(self) -> tuple[np.ndarray, np.ndarray]:
        rw = np.asarray(self._backend.get_sensor_data(self._cfg.sensor.right_wheel), dtype=get_global_dtype())
        lw = np.asarray(self._backend.get_sensor_data(self._cfg.sensor.left_wheel), dtype=get_global_dtype())
        return rw, lw

    def get_base_pos(self) -> np.ndarray:
        return np.asarray(self._backend.get_sensor_data(self._cfg.sensor.base_pos), dtype=get_global_dtype())

    def get_base_quat(self) -> np.ndarray:
        return np.asarray(self._backend.get_base_quat(), dtype=get_global_dtype())

    def get_world_linvel(self) -> np.ndarray:
        return np.asarray(self._backend.get_base_lin_vel(), dtype=get_global_dtype())

    # -----------------------------------------------------------------
    # observation
    # -----------------------------------------------------------------

    def _compute_obs(self, info, gyro, gravity_body, dof_pos, dof_vel, local_linvel=None, env_ids=None, world_linvel=None):
        _t_start = time.perf_counter()
        n = gyro.shape[0]
        dtype = get_global_dtype()
        noise_cfg = self._cfg.noise_config
        last_actions = np.asarray(info.get("last_actions", np.zeros((n, NUM_BALANCE_ACTIONS), dtype=dtype)), dtype=dtype)
        commands = np.asarray(info.get("commands", np.zeros((n, 5), dtype=dtype)), dtype=dtype)

        pitch = np.arcsin(np.clip(gravity_body[:, 0], -1.0, 1.0)).reshape(-1, 1)
        roll = np.arcsin(np.clip(-gravity_body[:, 1], -1.0, 1.0)).reshape(-1, 1)

        if local_linvel is None:
            local_linvel = np.zeros((n, 3), dtype=dtype)

        if world_linvel is None:
            world_linvel = np.zeros((n, 3), dtype=dtype)

        yaw_error = np.asarray(info.get("yaw_error", np.zeros(n, dtype=dtype)), dtype=dtype)

        noisy_gyro = self._obs_noise(gyro, noise_cfg.scale_gyro)
        noisy_dof_vel = self._obs_noise(dof_vel, noise_cfg.scale_joint_vel)
        noisy_pitch, noisy_roll = self._noisy_attitude(gravity_body)

        default_dof_pos = self._default_dof_pos[env_ids] if env_ids is not None else self._default_dof_pos

        vmc_cols = self._vmc_obs_columns(info, noisy=True)
        vmc_theta_l, vmc_theta_r, vmc_L0_l, vmc_L0_r = (
            vmc_cols[0], vmc_cols[1], vmc_cols[4], vmc_cols[5],
        )

        obs_cols = [
            noisy_gyro, noisy_pitch, noisy_roll,
            commands[:, [0, 2, 3, 4]],
            last_actions,
            self._obs_noise(
                dof_pos[:, :4] - default_dof_pos[:, :4],
                noise_cfg.scale_joint_angle,
            ),
            noisy_dof_vel,
            vmc_theta_l, vmc_theta_r, vmc_L0_l, vmc_L0_r,
        ]

        # ── 功率观测：命令 P_max/P_ref + 实测 P̂/P_ref（两者同一分母，差值可直接比）──
        # 分母是固定常数 wheel_power_ref，不随命令变化，否则"≥1"的含义会飘。
        _p_ref = max(float(getattr(self._cfg.reward_config, "wheel_power_ref", 100.0)), 1e-6)
        _p_cmd_src = np.asarray(self._wheel_power_cmd, dtype=dtype)
        _p_act_src = np.asarray(self._wheel_power_actual, dtype=dtype)
        if env_ids is not None:
            _p_cmd_src = _p_cmd_src[env_ids]
            _p_act_src = _p_act_src[env_ids]
        power_cmd = (_p_cmd_src / _p_ref).reshape(-1, 1)
        power_act = np.clip((_p_act_src / _p_ref).reshape(-1, 1), 0.0, 3.0)
        power_cmd = self._obs_noise(power_cmd, noise_cfg.scale_wheel_power)
        power_act = self._obs_noise(power_act, noise_cfg.scale_wheel_power)
        obs_cols.append(power_cmd)
        obs_cols.append(power_act)

        if self._cfg.obs_vel:
            obs_cols.append(self._obs_noise(local_linvel, noise_cfg.scale_linvel))
        obs_flat = np.asarray(np.concatenate(obs_cols, axis=1), dtype=dtype)

        if self._cfg.debug_enabled and env_ids is None:
            if not hasattr(self, '_debug_obs_count'):
                object.__setattr__(self, '_debug_obs_count', 0)
            self._debug_obs_count += 1
            _dbg_every = max(int(getattr(self._cfg, "debug_every_n_steps", 2400)), 1)
            if self._debug_obs_count % _dbg_every == 0:  # 默认每 2400 控制步（≈100 iter）打印一次
                object.__setattr__(self, '_debug_last_obs', obs_flat[0].copy())
                object.__setattr__(self, '_debug_print_flag', True)

        if self._cfg.obs_manual_norm:
            obs_scaled = np.clip(obs_flat, -100.0, 100.0).astype(dtype, copy=False)
            obs_scaled = (obs_scaled - self._obs_mean) / (self._obs_std + 1e-4)
        else:
            obs_scaled = np.clip(obs_flat, -100.0, 100.0).astype(dtype, copy=False)

        _t_actor_end = time.perf_counter()
        _t_critic_start = time.perf_counter()
        wheel_pos_l_fmod = np.fmod(dof_pos[:, 4] + np.pi, 2 * np.pi) - np.pi
        wheel_pos_r_fmod = np.fmod(dof_pos[:, 5] + np.pi, 2 * np.pi) - np.pi
        critic_flat = np.asarray(np.concatenate([
            world_linvel,
            gyro, pitch, roll, commands[:, [0, 2, 3, 4]], last_actions,
            wheel_pos_l_fmod.reshape(-1, 1),
            wheel_pos_r_fmod.reshape(-1, 1),
            local_linvel,
        ] + self._vmc_obs_columns(info, noisy=False), axis=1), dtype=dtype)

        action_t2 = np.asarray(info.get("_action_t2", np.zeros((n, NUM_BALANCE_ACTIONS), dtype=dtype)), dtype=dtype)
        action_t3 = np.asarray(info.get("_action_t3", np.zeros((n, NUM_BALANCE_ACTIONS), dtype=dtype)), dtype=dtype)
        dof_acc = np.asarray(info.get("qacc", np.zeros((n, NUM_BALANCE_ACTIONS), dtype=dtype)), dtype=dtype)
        torques = np.asarray(info.get("torques", np.zeros((n, NUM_BALANCE_ACTIONS), dtype=dtype)), dtype=dtype)
        base_mass = np.asarray(info.get("_base_mass", np.zeros(n, dtype=dtype)), dtype=dtype).reshape(-1, 1)
        base_com = np.asarray(info.get("_base_com", np.zeros((n, 3), dtype=dtype)), dtype=dtype)
        ground_friction = np.asarray(info.get("_ground_friction", np.zeros((n, 2), dtype=dtype)), dtype=dtype)
        feedforward_force = np.asarray(info.get("_vmc_ff", np.zeros(n, dtype=dtype)), dtype=dtype).reshape(-1, 1)

        dof_pos_wrapped = dof_pos.copy()
        dof_pos_wrapped[:, 4] = wheel_pos_l_fmod
        dof_pos_wrapped[:, 5] = wheel_pos_r_fmod

        _t_scan_start = time.perf_counter()
        _height_scan_out = self._box_aware_height_scan(self._cfg.terrain_scan, n)
        _t_scan_end = time.perf_counter()

        critic = np.concatenate([
            critic_flat,
            action_t2,
            action_t3,
            dof_acc,
            torques,
            base_mass,
            base_com,
            feedforward_force,
            dof_pos_wrapped,
            ground_friction[:, 0].reshape(-1, 1),
            ground_friction[:, 1].reshape(-1, 1),
            _height_scan_out,
        ], axis=1, dtype=dtype)
        if self._obs_fifo is None:
            obs_dim = obs_scaled.shape[1]
            self._obs_fifo = np.zeros((self._num_envs, self._max_delay + 1, obs_dim), dtype=dtype)
        if self._latest_obs_scaled is None:
            self._latest_obs_scaled = np.zeros_like(self._obs_fifo[:, 0, :])
        if env_ids is not None:
            self._latest_obs_scaled[env_ids] = obs_scaled
            self._obs_fifo[env_ids] = obs_scaled[:, np.newaxis, :]
            delay_idx = np.random.randint(
                self._obs_delay_range[0], self._obs_delay_range[1] + 1, len(env_ids),
            ).astype(np.int32)
            delay_idx = np.clip(delay_idx, 0, self._max_delay)
            obs_delayed = self._obs_fifo[env_ids, self._max_delay - delay_idx, :]
        else:
            self._obs_fifo[:, :-1, :] = self._obs_fifo[:, 1:, :]
            self._latest_obs_scaled = obs_scaled
            self._obs_fifo[:, -1, :] = obs_scaled
            delay_idx = np.random.randint(
                self._obs_delay_range[0], self._obs_delay_range[1] + 1, n,
            ).astype(np.int32)
            delay_idx = np.clip(delay_idx, 0, self._max_delay)
            obs_delayed = self._obs_fifo[np.arange(n), self._max_delay - delay_idx, :]
        _t_end = time.perf_counter()
        self._obs_timings = {
            'actor_norm': (_t_actor_end - _t_start) * 1000,
            'critic_prep': (_t_scan_start - _t_critic_start) * 1000,
            'height_scan': (_t_scan_end - _t_scan_start) * 1000,
            'fifo': (_t_end - _t_scan_end) * 1000,
        }
        return {"obs": obs_delayed, "critic": critic}

    def _box_aware_height_scan(self, scan_cfg, num_obs):
        heights = height_scan_obs(self, scan_cfg, num_obs)
        sampler = getattr(self, "_terrain_surface_sampler", None)
        if sampler is None:
            return heights
        boxes = getattr(sampler, "_boxes", None)
        if not boxes:
            return heights

        dtype = get_global_dtype()
        base_pos = np.asarray(self._backend.get_base_pos(), dtype=dtype)
        if base_pos.shape[0] != num_obs:
            return heights

        scan_radius_x = float(max(abs(p) for p in scan_cfg.measured_points_x))
        scan_radius_y = float(max(abs(p) for p in scan_cfg.measured_points_y))

        near_mask = np.zeros(num_obs, dtype=bool)
        for box in boxes:
            bx, by, bsx, bsy = box.pos[0], box.pos[1], box.size[0], box.size[1]
            near_mask |= (
                (np.abs(base_pos[:, 0] - bx) <= bsx + scan_radius_x) &
                (np.abs(base_pos[:, 1] - by) <= bsy + scan_radius_y)
            )
        if not np.any(near_mask):
            return heights

        base_quat = np.asarray(self._backend.get_base_quat(), dtype=dtype)
        if base_quat.shape[0] != num_obs:
            return heights

        offsets = self._height_scan_offsets
        if offsets is None:
            return heights
        P = offsets.shape[0]
        if P != heights.shape[1]:
            return heights

        near_idx = np.where(near_mask)[0]
        ox, oy = offsets[:, 0], offsets[:, 1]
        bp_near = base_pos[near_idx]
        qw = base_quat[near_idx, 0]
        qx = base_quat[near_idx, 1]
        qy = base_quat[near_idx, 2]
        qz = base_quat[near_idx, 3]
        cos_yaw = 1.0 - 2.0 * (qy * qy + qz * qz)
        sin_yaw = 2.0 * (qw * qz + qx * qy)

        world_x = bp_near[:, 0:1] + cos_yaw[:, None] * ox[None, :] - sin_yaw[:, None] * oy[None, :]
        world_y = bp_near[:, 1:2] + sin_yaw[:, None] * ox[None, :] + cos_yaw[:, None] * oy[None, :]

        heights_near = heights[near_idx].copy()
        tmp_x = np.empty(world_x.shape, dtype=dtype)
        tmp_y = np.empty(world_y.shape, dtype=dtype)
        for box in boxes:
            np.subtract(world_x, box.pos[0], out=tmp_x)
            np.abs(tmp_x, out=tmp_x)
            inside_x = tmp_x <= box.size[0]
            np.subtract(world_y, box.pos[1], out=tmp_y)
            np.abs(tmp_y, out=tmp_y)
            inside = inside_x & (tmp_y <= box.size[1])
            if not np.any(inside):
                continue
            box_top = box.pos[2] + box.size[2]
            corrected = np.clip(
                bp_near[:, 2:3] - scan_cfg.vertical_offset - box_top,
                -1.0, 1.0,
            ) * scan_cfg.scale
            heights_near[inside] = np.broadcast_to(corrected, heights_near.shape)[inside]

        heights = heights.copy()
        heights[near_idx] = heights_near
        return np.asarray(heights, dtype=dtype)

    def _surface_height_at_scan_points(self) -> tuple[np.ndarray, np.ndarray] | None:
        """扫描点上的地表世界 z（走 ``_terrain_surface_sampler``，含 box 顶面）。

        与 ``_box_aware_height_scan`` 同一套点（``_height_scan_offsets``，yaw 对齐），
        但直接问地形采样器，拿到的是未裁剪、未缩放的原始高度，可以直接和
        ``base_height_above_ground`` 对比。``height_scan_obs`` 只读 hfield，在
        box 地形（如 ``box_pyramid_stairs_inv``）上会漏掉台阶。

        Returns:
            ``(surface_z (N, P), base_pos (N, 3))``；采样器或扫描点未就绪时返回 None。
        """
        sampler = getattr(self, "_terrain_surface_sampler", None)
        offsets = getattr(self, "_height_scan_offsets", None)
        if sampler is None or offsets is None:
            return None
        dtype = get_global_dtype()
        base_pos = np.asarray(self._backend.get_base_pos(), dtype=dtype)
        base_quat = np.asarray(self._backend.get_base_quat(), dtype=dtype)
        if base_pos.shape[0] != self._num_envs or base_quat.shape[0] != self._num_envs:
            return None
        qw = base_quat[:, 0]
        qx = base_quat[:, 1]
        qy = base_quat[:, 2]
        qz = base_quat[:, 3]
        cos_yaw = 1.0 - 2.0 * (qy * qy + qz * qz)
        sin_yaw = 2.0 * (qw * qz + qx * qy)
        ox = offsets[:, 0]
        oy = offsets[:, 1]
        world_x = base_pos[:, 0:1] + cos_yaw[:, None] * ox[None, :] - sin_yaw[:, None] * oy[None, :]
        world_y = base_pos[:, 1:2] + sin_yaw[:, None] * ox[None, :] + cos_yaw[:, None] * oy[None, :]
        xy = np.stack([world_x, world_y], axis=-1)
        return np.asarray(sampler.sample_height(xy), dtype=dtype), base_pos

    def _scan_height_stats(
        self,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """扫描点的前/后/全网格平均三种离地口径（含 ``+0.141*up_z``，同 ``base_height_above_ground``）。

        前后两点取 y 最接近 0 的那一行、x 最接近 ``+0.2``（前）和 ``-0.2``（后）的两列，
        注意返回值越大表示该点地形**越低**。

        第三个返回值是整个扫描网格（默认 7×3，x∈±0.3、y∈±0.1）对基座高度的平均，
        给**奖励**用：单点口径在台阶边缘会整级跳变（15 cm 台阶一越就跳 15 cm），
        配合 σ=0.04 的高度奖励会让"跨上台阶"瞬间从 0.76 掉到 ≈0，策略因此总想退回
        低处。平均口径把整级跳变摊到整个跨步过程中，平地上两者完全相等。
        终止判定仍用单点口径（``base_height_above_ground``），阈值需要精确值。

        一次采样同时给出三个值，不额外付采样成本。

        Returns:
            ``(front_above, back_above, mean_above)``；采样器未就绪时全 ``None``。
        """
        sampled = self._surface_height_at_scan_points()
        if sampled is None:
            return None, None, None
        surface, base_pos = sampled
        dtype = get_global_dtype()
        offsets = self._height_scan_offsets
        xs = np.asarray(self._cfg.terrain_scan.measured_points_x, dtype=np.float64)
        ys = np.asarray(self._cfg.terrain_scan.measured_points_y, dtype=np.float64)
        j = int(np.argmin(np.abs(ys)))
        i_front = int(np.argmin(np.abs(xs - 0.2)))
        i_back = int(np.argmin(np.abs(xs + 0.2)))
        idx_front = i_front * len(ys) + j
        idx_back = i_back * len(ys) + j
        up_z = np.asarray(self.get_upvector(), dtype=dtype)[:, 2]
        hip = 0.141 * up_z
        front = np.asarray(base_pos[:, 2] - surface[:, idx_front] + hip, dtype=dtype)
        back = np.asarray(base_pos[:, 2] - surface[:, idx_back] + hip, dtype=dtype)
        mean_above = np.asarray(base_pos[:, 2] - np.mean(surface, axis=1) + hip, dtype=dtype)
        return front, back, mean_above

    def _stair_terrain_mask(self) -> np.ndarray:
        """每个 env 是否落在台阶地形上（``STAIR_TERRAIN_TYPES``）。"""
        spawn = getattr(self, "_spawn", None)
        cols = getattr(spawn, "type_cols", None)
        if cols is None:
            return np.zeros(self._num_envs, dtype=bool)
        stair_cols = getattr(self, "_stair_type_cols", None)
        if stair_cols is None:
            names = getattr(spawn, "_terrain_type_names", ())
            stair_cols = np.asarray(
                [i for i, n in enumerate(names) if n in STAIR_TERRAIN_TYPES], dtype=np.int64
            )
            self._stair_type_cols = stair_cols
        if stair_cols.size == 0:
            return np.zeros(self._num_envs, dtype=bool)
        return np.asarray(np.isin(np.asarray(cols), stair_cols), dtype=bool)

    def _vmc_obs_columns(self, info: dict, noisy: bool = True) -> list[np.ndarray]:
        """VMC 观测列: 角度 (θ, θ̇) + 腿长 (L₀, L̇₀)。

        Args:
            info: state.info dict，用于 reset 时传入初始值。
            noisy: True 加观测噪声（actor），False 返回原始值（critic）。
        """
        noise_cfg = self._cfg.noise_config
        theta_l = info.get("swing_lw_theta")
        theta_r = info.get("swing_rw_theta")
        vmc_theta_dot = info.get("_vmc_theta_dot")
        vmc_L0 = info.get("_vmc_L0")
        vmc_L0_dot = info.get("_vmc_L0_dot")
        if theta_l is None:
            theta_l = self._theta_vmc_l
        if theta_r is None:
            theta_r = self._theta_vmc_r
        if vmc_theta_dot is None:
            vmc_theta_dot = self._vmc_theta_dot
        if vmc_L0 is None:
            vmc_L0 = self._vmc_L0
        if vmc_L0_dot is None:
            vmc_L0_dot = self._vmc_L0_dot
        if noisy:
            theta_l = self._obs_noise(theta_l.reshape(-1, 1), noise_cfg.scale_vmc_phi0)
            theta_r = self._obs_noise(theta_r.reshape(-1, 1), noise_cfg.scale_vmc_phi0)
            vmc_theta_dot = self._obs_noise(vmc_theta_dot, noise_cfg.scale_vmc_phi0_dot)
            vmc_L0 = self._obs_noise(vmc_L0, noise_cfg.scale_vmc_L0)
            vmc_L0_dot = self._obs_noise(vmc_L0_dot, noise_cfg.scale_vmc_L0_dot)
        else:
            theta_l = theta_l.reshape(-1, 1)
            theta_r = theta_r.reshape(-1, 1)
        return [
            theta_l,                                  # θ 左腿摆角
            theta_r,                                  # θ 右腿摆角
            vmc_theta_dot[:, 0].reshape(-1, 1),       # θ̇ (sitad) 左腿
            vmc_theta_dot[:, 1].reshape(-1, 1),       # θ̇ (sitad) 右腿
            vmc_L0[:, 0].reshape(-1, 1),              # L₀ 左腿
            vmc_L0[:, 1].reshape(-1, 1),              # L₀ 右腿
            vmc_L0_dot[:, 0].reshape(-1, 1),          # L̇₀ (L0d) 左腿
            vmc_L0_dot[:, 1].reshape(-1, 1),          # L̇₀ (L0d) 右腿
        ]

    # =================================================================
    # 奖励系统（go2w 规范：scales + fns(ctx) + dispatch）
    # =================================================================

    def _read_actuator_torque_limits(self) -> tuple[np.ndarray, np.ndarray] | None:
        """读执行器的力矩限幅，拆成 ``(偏置 bias, 半宽 half)``，形状各 ``(6,)``。

        饱和边界不对称，但本质是**电机相对于一个偏置**在打顶：电机 ±40 N·m，气弹簧
        在电机上叠加 ``±7.3`` 的**常值偏置**，所以关节净范围变成
        ``[-32.7, +47.3]``（前）/ ``[-47.3, +32.7]``（后）。由 forcerange 反解：

            bias = (hi + lo) / 2        # 前 +7.3，后 −7.3，轮 0
            half = (hi − lo) / 2        # 腿 40，轮 4

        用 ``(bias, half)`` 而不是两个独立的方向限幅：饱和的是**电机**，判据是
        ``|τ − bias| = half``。若直接用 ``|τ| / hi``（或按符号取 hi/lo），偏置就被算进
        了"已用掉的余量"，中间段的比值是错的（例如 τ = 0 时前腿实际电机输出为 0，
        方向限幅却报 32.7/47.3 的 15%）。

        只在 init 调一次（冷路径）。取不到时返回 ``None``，``torque_limit_soft``
        自动退化为恒 0，不影响其它 task。
        """
        try:
            force_range = np.asarray(
                self._backend.get_actuator_force_range(), dtype=np.float64
            )
        except (NotImplementedError, AttributeError):
            return None
        if force_range.ndim != 2 or force_range.shape[0] != NUM_BALANCE_ACTIONS:
            return None
        lo = np.asarray(force_range[:, 0], dtype=np.float64)
        hi = np.asarray(force_range[:, 1], dtype=np.float64)
        with np.errstate(invalid="ignore"):
            bias = 0.5 * (hi + lo)
            half = 0.5 * (hi - lo)
        valid = np.isfinite(bias) & np.isfinite(half) & (half > 0.0)
        if not bool(valid.all()):
            # 任一关节没写死限幅（mjtNum 的 ±inf）：整项禁用，避免半开半闭的假信号
            return None
        return (
            np.asarray(bias, dtype=self._np_dtype),
            np.asarray(half, dtype=self._np_dtype),
        )

    def _reward_torque_near_limit(self, ctx: RewardContext) -> np.ndarray:
        """越接近限幅罚越大（``torque_limit_soft``）。

        ``ratio = |τ_j − bias_j| / half_j``，``over = max(0, ratio − start) / (1 − start)``，
        返回 ``Σ_j over²``：``ratio ≤ start`` 时为 0，到电机满输出（ratio = 1）时单关节
        贡献 1.0，中间二次增长——梯度在**撞到硬裁剪之前**就出现（``forcerange`` 裁剪点
        以上梯度为零，这正是策略一直贴着限幅跑的原因）。

        逐关节归一化是关键：腿 half = 40、轮 half = 4，直接罚 ``Στ²`` 时轮的 16 会被腿的
        1600 完全掩盖。

        ``torque_limit_soft_legs_only=True``（默认）时轮子不参与：轮子的电气约束已经由
        ``_apply_wheel_power_limit`` 负责（超 P_max 直接等比削力矩），机械夹紧由
        ``_ctrl_upper`` 的 ±4 N·m 兜住，再叠一条软壁垒只是对同一个物理限幅罚两次。
        """
        num_envs = int(ctx.num_envs)
        limits = getattr(self, "_tau_limit", None)
        if limits is None:
            return np.zeros(num_envs, dtype=self._np_dtype)
        bias, half = limits
        torques = ctx.info.get("torques", None)
        if torques is None:
            return np.zeros(num_envs, dtype=self._np_dtype)
        torques = np.asarray(torques, dtype=self._np_dtype)
        if torques.ndim != 2 or torques.shape[1] != bias.shape[0]:
            return np.zeros(num_envs, dtype=self._np_dtype)
        start = float(getattr(self._cfg.reward_config, "torque_limit_start", 0.85))
        start = min(max(start, 0.0), 0.999)
        span = 1.0 - start
        ratio = np.abs(torques - bias) / np.maximum(half, 1e-6)
        over = np.maximum(ratio - start, 0.0) / span
        weight = getattr(self, "_tau_soft_weight", None)
        if weight is not None and weight.shape[0] == over.shape[1]:
            over = over * weight
        return np.asarray(np.sum(np.square(over), axis=1), dtype=self._np_dtype)

    def _init_reward_functions(self) -> None:
        self._reward_fns: dict[str, Any] = {
            # ── 标准共享 ───────────────────
            "lin_vel_z": self._reward_lin_vel_z,
            "ang_vel_xy": self._reward_ang_vel_xy,
            "roll": self._reward_roll,
            "pitch": self._reward_pitch,
            "orientation": self._reward_orientation,
            "tilt_precise": self._reward_tilt_precise,
            "action_rate": common_rewards.action_rate,
            "action_smooth": self._reward_action_smooth,
            "dof_vel": self._reward_dof_vel,
            "dof_acc": common_rewards.dof_acc,
            "torques": common_rewards.dof_torques_l2,
            "torque_limit_soft": self._reward_torque_near_limit,
            # ── Balance 特有：
            # ——速度追踪奖励（复旦风格） ——————————————————
            "tracking_lin_vel": self._reward_tracking_lin_vel,
            "tracking_ang_vel": self._reward_tracking_ang_vel,
            "tracking_lin_vel_precise": self._reward_tracking_lin_vel_precise,
            "tracking_lin_vel_quad": self._reward_tracking_lin_vel_quad,
            "tracking_ang_vel_precise": self._reward_tracking_ang_vel_precise,
            "tracking_ang_vel_quad": self._reward_tracking_ang_vel_quad,
            "tracking_yaw": self._reward_tracking_yaw,
            # ——高度奖励 ——————————————————
            "base_height": self._reward_base_height,
            "base_height_precise": self._reward_base_height_precise,
            "leg_length_rate": self._reward_leg_length_rate,
            # ——腿摆角 / 对称惩罚 ───────────────────────
            "swing_vertical": self._reward_swing_vertical,
            "swing_symmetry": self._reward_swing_symmetry,
            "leg_len_symmetry": self._reward_leg_len_symmetry,
            "swing_vel": self._reward_swing_vel,
            # ── 机体加速度跟踪 ─────
            "body_accel_tracking": self._reward_body_accel_tracking,
            # ── 轮子空转/打滑惩罚 ───────────────────────────
            "wheel_slip": self._reward_wheel_slip,
            # ── 轮子功率超限（P̂/P_max 过 soft_ratio 后二次增长）──
            "wheel_power_limit": self._reward_wheel_power_limit,
            # ── 碰撞惩罚（机体接触地面） ────────
            "collision": self._reward_collision,
            # ── 终止条件按步惩罚 ────────────────
            "vertex_penalty": self._reward_vertex_penalty,
            "body_corner_clearance": self._reward_body_corner_clearance,
            # ── 站立惩罚 ──────
            "stand": self._reward_stand,
            # ── 自转漂移（只作用于 spin 分块） ──
            "spin_drift": self._reward_spin_drift,
            # ── 台阶地形专用收腿（独立项，仅看地形几何，与跳跃无关）──
            "stair_leg_tuck": self._reward_stair_leg_tuck,
            # ── 台阶攀爬事件（后点抬到前点初值 = 成功；前点退回后点初值 = 退开）──
            "stair_climb_success": self._reward_stair_climb_success,
            "stair_climb_retreat": self._reward_stair_climb_retreat,
            # ── 腿对称 / 摆角归零惩罚（复旦风格） ──
            "nominal_state": self._reward_nominal_state,
            # ── 轮子接触惩罚 ──────────────────
            "wheel_contact": self._reward_wheel_contact,
            # ── 复旦台阶任务复刻项（原式见 _reward_fudan_* 注释）──
            "tracking_lin_vel_enhance": self._reward_tracking_lin_vel_enhance,
            "base_height_enhance": self._reward_base_height_enhance,
            "dof_pos_limits": self._reward_dof_pos_limits,
        }
        if bool(getattr(self._cfg.reward_config, "fudan_exact_rewards", False)):
            # 复旦原式与本环境同名项语义不同者，只在开关打开时替换。
            self._reward_fns.update(
                {
                    "tracking_lin_vel": self._reward_fudan_tracking_lin_vel,
                    "base_height": self._reward_fudan_base_height,
                    "nominal_state": self._reward_fudan_nominal_state,
                    "lin_vel_z": self._reward_fudan_lin_vel_z,
                    "action_smooth": self._reward_fudan_action_smooth,
                }
            )
            # 冷路径：只在 init 解析一次关节限位（热路径不得访问 asset/model 元数据）。
            self._fudan_leg_limits = self._resolve_fudan_leg_limits()

    # =================================================================
    # 复旦台阶任务奖励（1:1 复刻）
    # 源：fudan_rl_wheel_leg-main/plane/logs/wheel_legged/上台阶3_angz+/legged_robot.py
    # 复旦的 scale 已在 _prepare_reward_function 里预乘 dt，本环境 dispatch 末尾统一乘
    # ctrl_dt，故此处只写 raw。裁剪语义一致：两边都先把 raw*scale 裁到 ±clip，
    # 复旦台阶任务 clip_single_reward=1，即 yaml 里 clip_range: 1.0。
    # ─────────────────────────────────────────────────────────────────

    def _reward_tracking_lin_vel_enhance(self, ctx: RewardContext) -> np.ndarray:
        """复旦 _reward_tracking_lin_vel_enhance：exp(-e²/σ/10) − 1，值域 [-1, 0]。

        这是复旦解决"远处没梯度"的关键：高斯核在误差大时衰减到 0，梯度随之消失，
        而一堆惩罚项始终在奖励"别动"；平移版在任意大的误差下仍保留梯度。
        """
        dtype = get_global_dtype()
        commands = np.asarray(ctx.info["commands"], dtype=dtype)
        body_vx = np.asarray(ctx.info["body_vx"], dtype=dtype)
        sigma = float(getattr(self._cfg.reward_config, "tracking_sigma", 0.25))
        lin_vel_error = np.square(commands[:, 0] - body_vx)
        return np.asarray(np.exp(-lin_vel_error / sigma / 10.0) - 1.0, dtype=dtype)

    def _reward_base_height_enhance(self, ctx: RewardContext) -> np.ndarray:
        """复旦 _reward_base_height_enhance：exp(-e²/0.001/10) − 1，值域 [-1, 0]。"""
        dtype = get_global_dtype()
        actual = np.asarray(
            ctx.info.get("base_height_avg_above_ground", ctx.info["base_height_above_ground"]),
            dtype=dtype,
        ).reshape(-1)
        target = np.asarray(ctx.info["commands"][:, 3], dtype=dtype).reshape(-1)
        err = np.square(actual - target)
        return np.asarray(np.exp(-err / 0.001 / 10.0) - 1.0, dtype=dtype)

    def _reward_fudan_tracking_lin_vel(self, ctx: RewardContext) -> np.ndarray:
        """复旦 _reward_tracking_lin_vel：exp(-(cmd_x − base_lin_vel_x)²/σ)，σ 固定 0.25。

        与本环境默认实现的差别：默认版把 vx 乘了 cos(pitch)、且支持 σ 随 cmd² 放大；
        复旦原版直接用机体系前向速度、σ 恒定。
        """
        dtype = get_global_dtype()
        commands = np.asarray(ctx.info["commands"], dtype=dtype)
        body_vx = np.asarray(ctx.info["body_vx"], dtype=dtype)
        sigma = float(getattr(self._cfg.reward_config, "tracking_sigma", 0.25))
        return np.asarray(np.exp(-np.square(commands[:, 0] - body_vx) / sigma), dtype=dtype)

    def _reward_fudan_base_height(self, ctx: RewardContext) -> np.ndarray:
        """复旦 _reward_base_height（scale>0 分支）：exp(-e²·1000)·1.5。

        本环境默认同名项是 raw = 1-(err/σ)²（跳跃窗口内给满）；复旦是 exp 形状、
        且不带任何跳跃门控。
        """
        dtype = get_global_dtype()
        actual = np.asarray(
            ctx.info.get("base_height_avg_above_ground", ctx.info["base_height_above_ground"]),
            dtype=dtype,
        ).reshape(-1)
        target = np.asarray(ctx.info["commands"][:, 3], dtype=dtype).reshape(-1)
        return np.asarray(np.exp(-np.square(actual - target) * 1000.0) * 1.5, dtype=dtype)

    def _reward_fudan_nominal_state(self, ctx: RewardContext) -> np.ndarray:
        """复旦 _reward_nominal_state（scale<0 分支）：Δθ₀²，只罚左右摆角差。

        本环境默认项额外加了 10·ΔL₀²（左右腿长差），复旦台阶任务没有这一部分。
        """
        dtype = get_global_dtype()
        theta_l = np.asarray(
            ctx.info.get("swing_lw_theta", np.zeros((ctx.num_envs, 1))), dtype=dtype
        ).reshape(-1)
        theta_r = np.asarray(
            ctx.info.get("swing_rw_theta", np.zeros((ctx.num_envs, 1))), dtype=dtype
        ).reshape(-1)
        return np.asarray(np.square(theta_r - theta_l), dtype=dtype)

    def _reward_fudan_lin_vel_z(self, ctx: RewardContext) -> np.ndarray:
        """复旦 _reward_lin_vel_z：``square(self.base_lin_vel[:, 2])``，无门控、无剪裁。

        关键：复旦的 ``base_lin_vel`` 是 ``quat_rotate_inverse(base_quat, root_linvel)``，
        即**机体系**速度；本环境默认项用的是**世界系** vz。上坡/抬头时两者差
        ``vx·sin(pitch)``，爬台阶时这项会被系统性地放大。这里改用机体系。
        """
        dtype = get_global_dtype()
        vz = np.asarray(
            ctx.info.get("body_vz", ctx.linvel[:, 2]), dtype=dtype
        ).reshape(-1)
        return np.asarray(np.square(vz), dtype=dtype)

    def _reward_fudan_action_smooth(self, ctx: RewardContext) -> np.ndarray:
        """复旦 _reward_action_smooth：两组二阶差分平方和，只算腿关节、不含轮子。

        复旦原式是 ``actions[:, :2]`` 加 ``actions[:, 3:5]`` 两段求和，其 dof 序为
        [lf, lr, lw, rf, rr, rw]，即 ``[:2]`` = 左腿两关节、``[3:5]`` = 右腿两关节、
        中间/末尾的轮子被跳过 —— **两条腿都罚**。
        本环境动作序为 [lf, rf, lr, rr, lw, rw]，对应的腿关节是索引 [0, 1, 2, 3]。
        """
        dtype = get_global_dtype()
        current = np.asarray(ctx.info["current_actions"], dtype=dtype)
        last = np.asarray(ctx.info["last_actions"], dtype=dtype)
        second_last = np.asarray(
            ctx.info.get("_prev2_actions", np.zeros_like(current)), dtype=dtype
        )
        idx = [0, 1, 2, 3]
        diff = current[:, idx] - 2.0 * last[:, idx] + second_last[:, idx]
        return np.asarray(np.sum(np.square(diff), axis=1), dtype=dtype)

    def _resolve_fudan_leg_limits(self) -> np.ndarray | None:
        """解析四条腿主关节的位置限位 (4, 2) = [[low, high], ...]，顺序 [lf, rf, lr, rr]。冷路径。

        ``get_joint_range()`` 返回的是**全部非 free 关节**（本机 14 个，含 8 个被动连杆
        关节）按 joint id 排序；而 ``dof_pos``（和动作）只有 6 个主动关节、顺序为
        [lf, rf, lr, rr, lw, rw]。所以不能按位置取前几行，必须按名字解析：用
        ``get_joint_dof_pos_indices`` 拿到各关节的 qpos 地址，减去非 free 关节的起始
        地址，就是它在 ``get_joint_range()`` 里的序号。
        """
        backend = self._backend
        leg_main = ["left_front_joint", "left_rear_joint", "right_front_joint", "right_rear_joint"]
        wheel = ["left_wheel_joint", "right_wheel_joint"]
        passive = [
            "left_front_child1_joint", "left_front_child2_joint", "left_front_child3_joint",
            "left_rear_child1_joint",
            "right_front_child1_joint", "right_front_child2_joint", "right_front_child3_joint",
            "right_rear_child1_joint",
        ]
        all_names = leg_main + wheel + passive
        try:
            rng = backend.get_joint_range()
            qadr = np.asarray(backend.get_joint_dof_pos_indices(all_names), dtype=np.int64)
        except (NotImplementedError, AttributeError):
            return None
        if rng is None:
            return None
        rng = np.asarray(rng, dtype=get_global_dtype())
        if rng.shape[0] != qadr.shape[0]:
            raise ValueError(
                f"get_joint_range() 返回 {rng.shape[0]} 行，但按名字解析出 {qadr.shape[0]} 个关节；"
                "两者必须同序才能按名字取限位"
            )
        limits = np.asarray(rng[qadr - int(qadr.min())], dtype=np.float64)
        # 复旦 _process_dof_props：软限位 = 中点 ± 半量程 × soft_dof_pos_limit
        _rc = getattr(getattr(self, "_cfg", None), "reward_config", None)
        soft = float(getattr(_rc, "soft_dof_pos_limit", 0.97))
        mid = 0.5 * (limits[:, 0] + limits[:, 1])
        half = 0.5 * (limits[:, 1] - limits[:, 0]) * soft
        limits = np.stack([mid - half, mid + half], axis=1).astype(np.float64)
        by_name = dict(zip(all_names, limits))
        # 返回顺序与 idx=[0,1,2,3] 对齐：lf, rf, lr, rr
        return np.stack(
            [
                by_name["left_front_joint"],
                by_name["right_front_joint"],
                by_name["left_rear_joint"],
                by_name["right_rear_joint"],
            ]
        )

    def _reward_dof_pos_limits(self, ctx: RewardContext) -> np.ndarray:
        """复旦 _reward_dof_pos_limits：两条腿共 4 个关节的越限深度之和。

        复旦原式分两段：``dof_pos[:, :2]`` 与 ``dof_pos[:, 3:5]``，各做
        ``-(q - lower).clip(max=0) + (q - upper).clip(min=0)`` 再整体求和；
        其 dof 序 [lf, lr, lw, rf, rr, rw] 下两段就是左右腿，轮子不查。
        本环境序 [lf, rf, lr, rr, lw, rw] 对应索引 [0, 1, 2, 3]。
        """
        dtype = get_global_dtype()
        limits = getattr(self, "_fudan_leg_limits", None)
        if limits is None:
            return np.zeros(ctx.num_envs, dtype=dtype)
        idx = [0, 1, 2, 3]
        q = np.asarray(ctx.dof_pos, dtype=dtype)[:, idx]
        out_of_limits = -np.clip(q - limits[:, 0], None, 0.0)
        out_of_limits += np.clip(q - limits[:, 1], 0.0, None)
        return np.asarray(np.sum(out_of_limits, axis=1), dtype=dtype)

    # ── A. 姿态 / 高度 ──────────────────────────────────────────────

    def _reward_wheel_contact(self, ctx: RewardContext) -> np.ndarray:
        """轮子接触惩罚：轮子应保持接地，每个离地的轮子扣 1 分。"""
        contact_filt = np.asarray(ctx.info.get("contact_filt", np.ones((ctx.num_envs, 2), dtype=bool)), dtype=bool)
        return np.asarray((2 - np.sum(contact_filt, axis=1)).astype(get_global_dtype()), dtype=get_global_dtype())

    def _reward_collision(self, ctx: RewardContext) -> np.ndarray:
        """主动碰撞惩罚：统计多少个 penalised 刚体接触地面（轮子除外）。

        对齐复旦原版：`penalize_contacts_on = ["lf", "rf", "base"]`，阈值 ‖F‖ > 0.1 N。
        复旦用子串匹配 URDF 刚体名，`lf` 命中的是 lf0_Link + lf1_Link 两条前腿连杆，
        `rf` 同理，`base` 命中 base_link。故共 5 个刚体，每个贡献 1.0 原始惩罚：
          base_link / left_front_link(lf0) / left_front_child1_link(lf1) /
          right_front_link(rf0) / right_front_child1_link(rf1)
        """
        threshold = 0.1  # N（复旦原版 contact_forces > 0.1）
        info = ctx.info
        penalised = [
            np.asarray(info["base_body_contact_force"], dtype=get_global_dtype()).flatten(),
            np.asarray(info["left_front_leg_contact_force"], dtype=get_global_dtype()).flatten(),
            np.asarray(info["left_front_child1_leg_contact_force"], dtype=get_global_dtype()).flatten(),
            np.asarray(info["right_front_leg_contact_force"], dtype=get_global_dtype()).flatten(),
            np.asarray(info["right_front_child1_leg_contact_force"], dtype=get_global_dtype()).flatten(),
        ]
        stacked = np.stack(penalised, axis=-1)  # (N, 5)
        return (stacked > threshold).astype(get_global_dtype()).sum(axis=-1)  # (N,)
    def _reward_vertex_penalty(self, ctx: RewardContext) -> np.ndarray:
        """机体接触惩罚：步数越多扣越多。"""
        return self._vertex_touch_count.astype(get_global_dtype())

    def _reward_ang_vel_xy(self, ctx: RewardContext) -> np.ndarray:
        raw = common_rewards.ang_vel_xy(ctx)
        return raw

    def _reward_lin_vel_z(self, ctx: RewardContext) -> np.ndarray:
        """复旦 ``_reward_lin_vel_z``：机体系垂直速度平方，双向、无剪裁。

        复旦的 ``base_lin_vel`` 是 ``quat_rotate_inverse(base_quat, root_linvel)``，即机体系；
        旧实现用世界系 vz 且只罚下沉（``clip(vz, None, 0)``），口径不同且不罚向上弹跳。
        """
        dtype = get_global_dtype()
        vz = np.asarray(ctx.info.get("body_vz", ctx.linvel[:, 2]), dtype=dtype).reshape(-1)
        return np.asarray(np.square(vz), dtype=dtype)

    def _reward_base_height(self, ctx: RewardContext) -> np.ndarray:
        """机身高度**惩罚**：raw = (err/σ)²，配负权重（yaml 里 ``base_height: -1.0``）。

        σ 取 ``base_height_sigma``（0.12）。err=0 处贡献 0，"做对了给分"由
        ``base_height_precise``（窄核 σ/3）负责，两项不重复记分。
        远场无界，但 dispatch 会把 ``raw*scale`` 裁到 ``±clip_range``（1.0），
        所以每步最多 -1，不会因为一次大误差吞掉整局。
        """
        rc = self._cfg.reward_config
        sigma = float(getattr(rc, "base_height_sigma", 0.10))
        actual_height = np.asarray(
            ctx.info.get("base_height_avg_above_ground", ctx.info["base_height_above_ground"]),
            dtype=get_global_dtype(),
        )
        target_height = np.asarray(ctx.info["commands"][:, 3], dtype=get_global_dtype())

        err = actual_height - target_height
        return np.asarray(np.square(err / sigma), dtype=get_global_dtype())

    def _reward_base_height_precise(self, ctx: RewardContext) -> np.ndarray:
        """高度精确奖励：phi = exp(-(h - cmd_h)² / (σ/3)²)，σ = base_height_sigma。"""
        rc = self._cfg.reward_config
        sigma = float(getattr(rc, "base_height_sigma", 0.10)) / 3.0
        actual_height = np.asarray(
            ctx.info.get("base_height_avg_above_ground", ctx.info["base_height_above_ground"]),
            dtype=get_global_dtype(),
        )
        target_height = np.asarray(ctx.info["commands"][:, 3], dtype=get_global_dtype())
        err = actual_height - target_height
        return np.asarray(np.exp(-np.square(err) / (sigma * sigma)), dtype=get_global_dtype())

    def _reward_body_corner_clearance(self, ctx: RewardContext) -> np.ndarray:
        """机身最低角点离地不足 ``body_corner_clearance_threshold`` 时的惩罚（平方，0~1）。

        直立时角点约 0.143 m、阈值 0.06 m，机身下沉 8 cm 以上落进惩罚区。
        """
        min_z = np.asarray(ctx.info["body_corner_min_z"], dtype=get_global_dtype())
        threshold = float(getattr(self._cfg.reward_config, "body_corner_clearance_threshold", 0.08))
        below = np.maximum(0.0, 1.0 - min_z / threshold)
        return np.asarray(np.square(below), dtype=get_global_dtype())

    def _reward_leg_length_rate(self, ctx: RewardContext) -> np.ndarray:
        """腿长变化率惩罚：惩罚左右腿长速度的平方和，促进平滑的腿长控制。

        计算腿长速度 (m/s)，与 dof_vel 等速率惩罚保持量纲一致。
        """
        leg_l = np.asarray(ctx.info["leg_l"], dtype=get_global_dtype())
        leg_r = np.asarray(ctx.info["leg_r"], dtype=get_global_dtype())
        prev = np.asarray(ctx.info["_prev_leg_len"], dtype=get_global_dtype())
        prev_r = prev[:, 0]
        prev_l = prev[:, 1]
        dt = float(self._cfg.ctrl_dt)
        vel_r = (leg_r - prev_r) / dt
        vel_l = (leg_l - prev_l) / dt
        return np.asarray(np.square(vel_r) + np.square(vel_l), dtype=get_global_dtype())

    def _reward_tracking_lin_vel(self, ctx: RewardContext) -> np.ndarray:
        """机体系前向速度追踪，对齐复旦 ``_reward_tracking_lin_vel``。

        直接比较 ``body_vx``，不再做 ``cos(pitch)`` 水平投影：台阶地形 pitch 只有
        ±10° 量级，投影修正 <3%，收益极小；反过来会把跟踪误差和姿态耦合起来，
        策略可以靠抬头/低头改写测得的 vx，与 ``orientation`` 惩罚方向冲突。
        sigma = sigma_base * cmd²（``tracking_sigma_dynamic=True`` 时）。
        """
        commands = ctx.info["commands"]
        vx = ctx.info["body_vx"]
        lin_vel_error = np.square(commands[:, 0] - vx)
        sigma_base = ctx.tracking_sigma_lin if ctx.tracking_sigma_lin is not None else ctx.tracking_sigma
        sigma = np.maximum(sigma_base * sigma_base, sigma_base * np.square(commands[:, 0])) if ctx.tracking_sigma_dynamic else sigma_base
        raw = np.exp(-lin_vel_error / sigma)
        return np.asarray(raw, dtype=get_global_dtype())

    def _reward_tracking_ang_vel(self, ctx: RewardContext) -> np.ndarray:
        """和 common_rewards.tracking_ang_vel 一样的高斯形式，只是在末尾加姿态门控。

        作用：避免 policy 为了追角速度指令（转向）而甩倾斜/乱晃腿——
        姿态好才给全额（×1.2），姿态差打折扣（×0.6），和直线速度的门控保持一致。
        sigma = sigma_base * cmd²：cmd=1rad/s 时 sigma=0.25，cmd=2rad/s 时 sigma=1.0。
        """
        commands = ctx.info["commands"]
        ang_vel_error = np.square(commands[:, 2] - ctx.gyro[:, 2])
        sigma_base = ctx.tracking_sigma_ang if ctx.tracking_sigma_ang is not None else ctx.tracking_sigma
        sigma = np.maximum(sigma_base * sigma_base, sigma_base * np.square(commands[:, 2])) if ctx.tracking_sigma_dynamic else sigma_base
        raw = np.exp(-ang_vel_error / sigma)
        return np.asarray(raw, dtype=get_global_dtype())

    def _reward_tracking_lin_vel_precise(self, ctx: RewardContext) -> np.ndarray:
        """精度加强版线速度追踪：σ = 原 σ / 10，对微小误差更敏感。

        符号约定：本仓库的惩罚项一律「raw ≥ 0 + 负权重」，所以这里返回
        （1 - exp(-err²/(σ/10))）* 2，恒 ≥ 0，误差小 → 0，误差大 → 2。
        数值上等价于复旦 `tracking_lin_vel_enhance = (exp(-err²/(σ/10)) - 1) * 2`
        配 **正** 权重 1.0：两边都是 1.0 份 → 最大 -2.0。
        """
        commands = ctx.info["commands"]
        vx = ctx.info["body_vx"]
        gravity_body = ctx.info["gravity_body"]
        cos_pitch = np.cos(np.arcsin(np.clip(gravity_body[:, 0], -1.0, 1.0)))
        vx_horiz = vx * cos_pitch
        lin_vel_error = np.square(commands[:, 0] - vx_horiz)
        sigma_base = (ctx.tracking_sigma_lin if ctx.tracking_sigma_lin is not None else ctx.tracking_sigma) / 10.0
        sigma = np.maximum(0.25 * 0.25, sigma_base * np.square(commands[:, 0])) if ctx.tracking_sigma_dynamic else sigma_base
        raw = (1.0 - np.exp(-lin_vel_error / sigma)) * 2.0
        return np.asarray(raw, dtype=get_global_dtype())

    def _reward_tracking_lin_vel_quad(self, ctx: RewardContext) -> np.ndarray:
        """容差奖励（1−形状）：范围内给正分，范围外转惩罚，配 **正** scale。

        raw = 1 − (e / range)²，range 取 ``tracking_quad_range``（默认 0.5 m/s）：

        - ``e = 0``     → +1.0（满额）
        - ``e = range`` →  0（容差边界，不奖不罚）
        - ``e > range`` → 负，且按 e² 继续下降（1.5 range 处 −1.25）

        与旧的 ``-e²`` 配负 scale 相比：范围内是**主动奖励**而不是"少罚一点"，范围外
        的斜率也更大（旧版 e=1.0 时 −1.0，新版 −3.0），既能拉速度又不像纯二次项那样
        在好跟踪区无谓扣分。
        """
        commands = ctx.info["commands"]
        vx = ctx.info["body_vx"]
        gravity_body = ctx.info["gravity_body"]
        cos_pitch = np.cos(np.arcsin(np.clip(gravity_body[:, 0], -1.0, 1.0)))
        vx_horiz = vx * cos_pitch
        lin_vel_error = np.square(commands[:, 0] - vx_horiz)
        rng = float(getattr(self._cfg.reward_config, "tracking_quad_range", 0.5))
        return np.asarray(lin_vel_error / max(rng * rng, 1e-9), dtype=get_global_dtype())

    def _reward_tracking_ang_vel_precise(self, ctx: RewardContext) -> np.ndarray:
        """精度加强版角速度追踪，惩罚式：raw = 1 - exp(-err²/(σ/10))，配负权重。

        与 `_reward_tracking_lin_vel_precise` 同一套符号约定（raw ≥ 0 + 负权重）：
        误差 0 → 0，误差大 → 1（由负权重施加惩罚）。
        注意这不是 `exp()` 那版的数值等价改写，而是把"跟得准给奖励"改成"跟不准才扣分"，
        两者相差一个常数项。
        """
        commands = ctx.info["commands"]
        ang_vel_error = np.square(commands[:, 2] - ctx.gyro[:, 2])
        sigma_base = (ctx.tracking_sigma_ang if ctx.tracking_sigma_ang is not None else ctx.tracking_sigma) / 10.0
        sigma = np.maximum(0.25 * 0.25, sigma_base * np.square(commands[:, 2])) if ctx.tracking_sigma_dynamic else sigma_base
        raw = 1.0 - np.exp(-ang_vel_error / sigma)
        return np.asarray(raw, dtype=get_global_dtype())

    def _reward_tracking_ang_vel_quad(self, ctx: RewardContext) -> np.ndarray:
        """二次惩罚项：对大角速度误差施加无上限惩罚，弥补 exp 奖励在大误差时梯度消失的缺陷。

        返回 raw = error²，由 scale 控制惩罚强度。
        推荐 scale 为负值（如 -0.3），误差 1 rad/s 时惩罚 ≈0.3，误差 2 rad/s 时惩罚 ≈1.2。
        """
        commands = ctx.info["commands"]
        ang_vel_error = np.square(commands[:, 2] - ctx.gyro[:, 2])
        return np.asarray(ang_vel_error, dtype=get_global_dtype())

    def _reward_tracking_yaw(self, ctx: RewardContext) -> np.ndarray:
        yaw_error = np.asarray(ctx.info.get("yaw_error", np.zeros(ctx.num_envs, dtype=get_global_dtype())), dtype=get_global_dtype())
        sigma = ctx.tracking_sigma_yaw if ctx.tracking_sigma_yaw is not None else (ctx.tracking_sigma_ang if ctx.tracking_sigma_ang is not None else ctx.tracking_sigma)
        raw = np.exp(-np.square(yaw_error) / sigma)
        return np.asarray(raw, dtype=get_global_dtype())

    def _reward_swing_vertical(self, ctx: RewardContext) -> np.ndarray:
        """腿杆摆角归零惩罚，等同复旦原版 pen_theta_no0 = Σθ0²。

        swing_target_theta 恒为 0，故 raw = θ_rw² + θ_lw²（无门控、无动态目标）。
        """
        err_rw = np.asarray(ctx.info["swing_err_rw"], dtype=get_global_dtype())
        err_lw = np.asarray(ctx.info["swing_err_lw"], dtype=get_global_dtype())
        raw = np.square(err_rw) + np.square(err_lw)

        return np.asarray(raw, dtype=get_global_dtype())


    def _reward_swing_vel(self, ctx: RewardContext) -> np.ndarray:
        """摆角速度惩罚（返回 ≤ 0）—— 从 info 读，不需要假设关节索引"""
        return np.asarray(ctx.info["swing_vel_sq"], dtype=get_global_dtype())

    def _reward_swing_symmetry(self, ctx: RewardContext) -> np.ndarray:
        """左右腿不对称惩罚（1-exp(-(θ_r-θ_l)²/0.1)，对称→0，不对称→1；配合负 scale）。

        对应复旦原版 `nominal_state` 的"左右对称"部分（复旦另有 10×(L0l-L0r)² 腿长差项）。
        """
        rw_theta = ctx.info["swing_rw_theta"]
        lw_theta = ctx.info["swing_lw_theta"]
        ang_diff = np.square(rw_theta - lw_theta)
        return np.asarray(1.0 - np.exp(-ang_diff / 0.1), dtype=get_global_dtype())

    def _reward_leg_len_symmetry(self, ctx: RewardContext) -> np.ndarray:
        """左右腿长不对称惩罚：10×(L0_l - L0_r)²。

        形状和系数照搬复旦 ``_reward_nominal_state`` 的 b 项
        （``10 * torch.square(L0[:,0] - L0[:,1])``，配合 ``nominal_state = -1.0``），
        所以这里 10 写在函数里、yaml 只给 -1.0，与复旦配置一一对应。
        与 ``swing_symmetry``（只压 θ）互补：θ 对称不代表腿一样长。
        """
        dtype = get_global_dtype()
        leg_l = np.asarray(ctx.info["leg_l"], dtype=dtype)
        leg_r = np.asarray(ctx.info["leg_r"], dtype=dtype)
        return np.asarray(10.0 * np.square(leg_l - leg_r), dtype=dtype)

    # ── 站立惩罚：只有归一化，没有相对权重 ──
    # 每一项除以自己「站立静止时的实测中位」，所以站立时各项贡献都 ≈1.0，
    # 总 raw ≈ 项数（3~4）。要整体调大小只动 yaml 里的 stand: 倍数。
    # 标定：model_9100 训练策略、零速度命令、4 次 rollout 汇总 33408 样本的中位数。
    #   注意单项中位 rollout 间波动大（ang/vel 在 1.13~2.50），所以是 ±40% 的粗标定。
    _STAND_VEL_MED = 0.00354    # (m/s)²，水平速度平方
    _STAND_ANG_MED = 0.00547    # (rad/s)²，roll/pitch 角速度平方
    _STAND_WHEEL_MED = 3.22     # (rad/s)²，两轮角速度平方和（单轮 |ω| 中位 1.27 rad/s）
    # 自转分块（cmd_yaw≠0）的 gate_yaw≈0，stand 本来就不生效，所以这里不用再 mask。

    # 抖动项的归一化尺度：Δv 和 Δω 各自除以下面的 ref，让两者量级可比。
    # 标定：同上（同一个 ckpt + 站立静止），调 ref 让 抖动项 ≈ 其它项之和。
    # 实测抖动/其它项之和：ref 28/170 → 0.10~0.14；10.5/64 → 0.69；10.0/61 → 0.81/1.07/0.93。
    # 反例：随机策略（Gaussian(0,0.3)）会把比值抬到 ~7 倍，不能用随机策略标定。
    _JITTER_LIN_REF = 10.0  # m/s²
    _JITTER_ANG_REF = 61.0  # rad/s²

    def _reward_spin_drift(self, ctx: RewardContext) -> np.ndarray:
        """原地自转时罚「世界坐标系下的水平漂移」：自转允许，整体跑开才罚。

        为什么用世界系：``ctx.linvel`` 来自 ``backend.get_base_lin_vel()``（MuJoCo 是
        free joint 的 ``qvel[0:3]``，global frame）。自转会把 body 系的 x/y 轴一起转走，
        同一段世界位移在 body 系的投影会随朝向变化，不适合当"漂移"的度量。

        为什么只在 spin 分块生效：其他 env 的位移由 ``tracking_lin_vel`` 管，
        这里再罚一遍会双重惩罚。ωz 不参与，所以不惩罚旋转本身。

        Returns:
            raw = vx_world² + vy_world²  [m²/s²]，非 spin env 恒为 0。
        """
        spin_mask = np.asarray(
            ctx.info.get("spin_mask", np.zeros(ctx.num_envs, dtype=bool)), dtype=bool
        )
        vel_sq = np.square(ctx.linvel[:, 0]) + np.square(ctx.linvel[:, 1])
        return np.where(spin_mask, vel_sq, np.zeros_like(vel_sq))

    def _reward_stand(self, ctx: RewardContext) -> np.ndarray:
        """站立惩罚：无速度命令时惩罚机体运动。

        当 |cmd_vx| 和 |cmd_yaw| 都小于阈值时，认为应该站立不动，
        此时惩罚（各项只做归一化，没有相对权重；站立时每项 ≈1.0）：
          1. 机体水平速度（vx² + vy²，世界系）       / _STAND_VEL_MED
          2. 机体角速度（roll² + pitch²，不含 yaw）   / _STAND_ANG_MED
          3. 轮子空转（ω_rw² + ω_lw²）               / _STAND_WHEEL_MED
          4. 抖动（Δv、Δω 的变化率）                 / _JITTER_*_REF
        所以站立时 raw ≈ 3~4，整体幅度只由 yaml 的 stand: 倍数控制。
        垂直速度 vz² 曾有一项，实测只占 0.2% 已删除。

        用 sigmoid 软切换平滑过渡，避免硬切换导致梯度不连续：
          gate = σ((threshold - |cmd|) / width)
        |cmd| << threshold → gate ≈ 1（站立，全额惩罚）
        |cmd| >> threshold → gate ≈ 0（运动，不惩罚）

        原地自转不在这里处理：cmd_yaw≠0 会让 gate_yaw≈0，自转时的漂移由
        独立奖励 ``spin_drift`` 负责。
        """
        rc = self._cfg.reward_config
        commands = ctx.info["commands"]
        cmd_vx = commands[:, 0]
        cmd_yaw = commands[:, 2]

        vx_threshold = float(rc.stand_cmd_linvel_threshold)
        yaw_threshold = float(rc.stand_cmd_angvel_threshold)
        width = 0.03

        gate_vx = 1.0 / (1.0 + np.exp(np.clip((np.abs(cmd_vx) - vx_threshold) / width, -50, 50)))
        gate_yaw = 1.0 / (1.0 + np.exp(np.clip((np.abs(cmd_yaw) - yaw_threshold) / width, -50, 50)))
        gate = gate_vx * gate_yaw

        base_contact_force = ctx.info.get("base_body_contact_force", np.zeros((ctx.num_envs, 1)))
        touch_mask = base_contact_force.flatten() > 1.0
        gate = np.where(touch_mask, 1.0, gate)

        # 落地前跳过：reset 后前 30 步（0.24s）机体还在下落，不计入 stand
        landing_delay = 40
        landed = self._episode_steps >= landing_delay
        gate = np.where(landed, gate, 0.0)

        # 水平速度：ctx.linvel 是世界系速度（backend.get_base_lin_vel()）。
        # 原地自转的漂移由独立奖励 spin_drift 管，这里不做 spin 特判。
        vx_now = ctx.linvel[:, 0]
        vy_now = ctx.linvel[:, 1]
        vel_sq = np.square(vx_now) + np.square(vy_now)
        ang_vel_xy = np.square(ctx.gyro[:, 0]) + np.square(ctx.gyro[:, 1])
        # 轮子空转：站立时轮子应基本不动（实测残留 |ω|≈1.27 rad/s = 7.6 cm/s）。
        rw_vel = np.asarray(ctx.info["rw_vel"], dtype=get_global_dtype())
        lw_vel = np.asarray(ctx.info["lw_vel"], dtype=get_global_dtype())
        wheel_sq = np.square(rw_vel) + np.square(lw_vel)

        # 跳跃期间关闭 stand 惩罚（身体运动是跳的一部分，不该罚）


        raw = (
            vel_sq / self._STAND_VEL_MED
            + ang_vel_xy / self._STAND_ANG_MED
            + wheel_sq / self._STAND_WHEEL_MED
        )

        # ── 抖动项：罚「速度的变化率」，而不是速度本身 ──
        # 慢速漂移已被 vel_sq 覆盖；而"来回抖"的均值≈0、瞬时 |v| 很小，
        # vel_sq 几乎罚不到，但每步 Δv 很大 —— 这一项专门抓它。
        # 与 vel_sq 互补：vel_sq 罚"有速度"，这里罚"速度在变"。
        # 量纲由 _JITTER_*_REF 归一化，没有单独的权重。
        dt = float(self._cfg.ctrl_dt)
        cur_lin = np.stack([vx_now, vy_now], axis=1)
        cur_ang = np.asarray(ctx.gyro[:, 0:2], dtype=cur_lin.dtype)
        if self._stand_prev_lin is None:
            self._stand_prev_lin = cur_lin.copy()
            self._stand_prev_ang = cur_ang.copy()
        # reset 后前两步吸附，避免 0 → v 的假跳变被计成抖动
        warm = np.asarray(self._episode_steps < 2, dtype=bool)
        self._stand_prev_lin[warm] = cur_lin[warm]
        self._stand_prev_ang[warm] = cur_ang[warm]
        acc_lin_sq = np.sum(np.square((cur_lin - self._stand_prev_lin) / dt), axis=1)
        acc_ang_sq = np.sum(np.square((cur_ang - self._stand_prev_ang) / dt), axis=1)
        raw = raw + (
            acc_lin_sq / (self._JITTER_LIN_REF * self._JITTER_LIN_REF)
            + acc_ang_sq / (self._JITTER_ANG_REF * self._JITTER_ANG_REF)
        )
        self._stand_prev_lin = cur_lin.copy()
        self._stand_prev_ang = cur_ang.copy()
        return np.asarray(gate * raw, dtype=get_global_dtype())

    def _reward_dof_vel(self, ctx: RewardContext) -> np.ndarray:
        """关节速度平方惩罚，只罚腿关节（0,1,2,3），不罚轮子（4,5）。"""
        assert ctx.dof_vel is not None
        return np.asarray(np.sum(np.square(ctx.dof_vel[:, :4]), axis=1), dtype=get_global_dtype())

    def _reward_action_smooth(self, ctx: RewardContext) -> np.ndarray:
        """动作二阶差分惩罚，只罚腿动作（0,1,2,3），不罚轮子（4,5）。"""
        current = np.asarray(ctx.info["current_actions"], dtype=get_global_dtype())
        last = np.asarray(ctx.info["last_actions"], dtype=get_global_dtype())
        second_last = np.asarray(
            ctx.info.get("_prev2_actions", np.zeros_like(current)),
            dtype=get_global_dtype(),
        )
        # 一阶用 last_actions (a_{t-1})，二阶用 _prev2_actions (a_{t-2})，同为真实动作
        diff = current[:, :4] - 2 * last[:, :4] + second_last[:, :4]
        return np.asarray(np.sum(np.square(diff), axis=1), dtype=get_global_dtype())

    # ── J. 跳跃奖励（复旦风格：基于接触滤波）──────────────────

    def _reward_nominal_state(self, ctx: RewardContext) -> np.ndarray:
        """复旦 ``_reward_nominal_state``：只罚左右摆角差 ``Δθ₀²``，配负 scale。

        复旦台阶任务只有这一项；旧实现额外加了 ``10·ΔL₀²``（左右腿长差），会抑制
        "单腿撑高/收腿" 这类台阶动作，与地形需求冲突，故去掉。
        """
        dtype = get_global_dtype()
        theta0_l = np.asarray(ctx.info.get("swing_lw_theta", np.zeros((ctx.num_envs, 1))), dtype=dtype).reshape(-1)
        theta0_r = np.asarray(ctx.info.get("swing_rw_theta", np.zeros((ctx.num_envs, 1))), dtype=dtype).reshape(-1)
        return np.asarray(np.square(theta0_r - theta0_l), dtype=dtype)

    # ── K. 原跳跃奖励（保留阶段相关奖励）──────────────────

    # -----------------------------------------------------------------
    # 台阶攀爬事件（stair_climb_success / stair_climb_retreat）
    # -----------------------------------------------------------------

    def _init_stair_climb_state(self) -> None:
        """分配台阶攀爬事件的 per-env 状态。reset 时也走这里清零。"""
        n = int(self._num_envs)
        dtype = self._np_dtype
        self._stair_active = np.zeros(n, dtype=bool)
        self._stair_front0 = np.zeros(n, dtype=dtype)
        self._stair_back0 = np.zeros(n, dtype=dtype)
        self._stair_base_z0 = np.zeros(n, dtype=dtype)
        self._stair_timer = np.zeros(n, dtype=dtype)
        self._stair_hold_ok = np.zeros(n, dtype=np.int32)
        self._stair_hold_back = np.zeros(n, dtype=np.int32)
        self._stair_cooldown = np.zeros(n, dtype=dtype)
        # 本控制步的事件标志：0=无 1=成功 2=退开 3=超时
        self._stair_event = np.zeros(n, dtype=np.int8)
        # 累计统计（只用于调试打印）
        self._stair_stat_success = 0
        self._stair_stat_retreat = 0
        self._stair_stat_timeout = 0
        self._stair_stat_entered = 0
        self._stair_stat_dropped = 0
        # 上一次打印时的累计值快照，用来算窗口增量
        self._stair_stat_prev = (0, 0, 0, 0, 0)

    def _reset_stair_climb_state(self, env_ids: np.ndarray) -> None:
        """reset 部分 env 时清掉它们的台阶状态（不销毁累计统计）。"""
        if env_ids.size == 0:
            return
        self._stair_active[env_ids] = False
        self._stair_front0[env_ids] = 0.0
        self._stair_back0[env_ids] = 0.0
        self._stair_base_z0[env_ids] = 0.0
        self._stair_timer[env_ids] = 0.0
        self._stair_hold_ok[env_ids] = 0
        self._stair_hold_back[env_ids] = 0
        self._stair_cooldown[env_ids] = 0.0
        # 注意：不清 _stair_event。事件标志要活到本步奖励结算完，
        # 由 reset() 显式清零，否则成功/退开的奖励永远是 0。

    def _update_stair_climb(
        self,
        front: np.ndarray,
        back: np.ndarray,
        on_stair: np.ndarray,
        base_z: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """推进台阶攀爬状态机，返回「本步超时应终止」的布尔掩码。

        判据（全部用**进入时刻冻结**的初值，避免把退开误判成成功）：

        - 进入：台阶地形 & ``back − front > stair_climb_min_diff``（**不看命令**，
          否则「扫到台阶却没判定」会让人以为判据失效）
        - 成功：``back <= front0 + tol`` 且 ``base_z − base_z0 >= rise_frac·d0``
          且保持 ``stair_climb_hold_s``（``d0 = back0 − front0``）
        - 退开：``front >= back0 − tol`` 且保持 ``stair_climb_hold_s``
        - 超时：``stair_climb_timeout_s`` 内无事件 → 可选终止
        - 冷却：事件后 ``stair_climb_cooldown_s`` 内不重新进入

        注意 ``scan_*_above`` 数值越大表示该点地形**越低**，所以
        "前方地形更高"是 ``back > front``，"后点抬到前点"是 ``back`` 变小到
        ``front0``。

        入参直接复用 ``info`` 里已算好的扫描量，避免重复采样地形。
        """
        dtype = get_global_dtype()
        n = int(self._num_envs)
        self._stair_event[:] = 0

        rc = self._cfg.reward_config
        min_diff = float(getattr(rc, "stair_climb_min_diff", 0.08))
        tol = float(getattr(rc, "stair_climb_tol", 0.02))
        hold_steps = max(1, int(round(float(getattr(rc, "stair_climb_hold_s", 0.2)) / max(dt, 1e-6))))
        timeout_s = float(getattr(rc, "stair_climb_timeout_s", 4.0))
        rise_frac = float(getattr(rc, "stair_climb_rise_frac", 0.3))
        cooldown_s = float(getattr(rc, "stair_climb_cooldown_s", 1.0))
        terminate_on_timeout = bool(getattr(rc, "stair_climb_terminate_on_timeout", True))

        if front is None or back is None:
            return np.zeros(n, dtype=bool)
        front = np.asarray(front, dtype=dtype).reshape(-1)
        back = np.asarray(back, dtype=dtype).reshape(-1)
        on_stair = np.asarray(on_stair, dtype=bool).reshape(-1)
        base_z = np.asarray(base_z, dtype=dtype).reshape(-1)
        if front.size != n:
            return np.zeros(n, dtype=bool)

        # 冷却递减
        self._stair_cooldown = np.maximum(self._stair_cooldown - dt, 0.0)

        # 进入只看几何：不限制 cmd_vx。命令为 0 时也进入判定，
        # 这样「扫到台阶却没判定」不会发生；惩罚仍只由几何事件触发。
        can_enter = on_stair & (self._stair_cooldown <= 0.0) & ~self._stair_active
        enter = can_enter & ((back - front) > min_diff)
        if np.any(enter):
            self._stair_active[enter] = True
            self._stair_front0[enter] = front[enter]
            self._stair_back0[enter] = back[enter]
            self._stair_base_z0[enter] = base_z[enter]
            self._stair_timer[enter] = 0.0
            self._stair_hold_ok[enter] = 0
            self._stair_hold_back[enter] = 0
            self._stair_stat_entered += int(np.count_nonzero(enter))

        # 离开台阶地形：静默退出（不计事件，但计数便于核对数字自洽）
        drop = self._stair_active & (~on_stair)
        if np.any(drop):
            self._stair_stat_dropped += int(np.count_nonzero(drop))
            self._reset_stair_climb_state(np.where(drop)[0])

        active = self._stair_active
        if not np.any(active):
            return np.zeros(n, dtype=bool)

        self._stair_timer[active] += dt
        d0 = np.clip(
            self._stair_back0 - self._stair_front0,
            0.0,
            float(getattr(rc, "stair_climb_max_step", 0.25)),
        )
        rise_ok = (base_z - self._stair_base_z0) >= (rise_frac * d0)
        ok_now = active & (back <= (self._stair_front0 + tol)) & rise_ok
        back_now = active & (front >= (self._stair_back0 - tol))

        self._stair_hold_ok = np.where(ok_now, self._stair_hold_ok + 1, 0).astype(np.int32)
        self._stair_hold_back = np.where(back_now, self._stair_hold_back + 1, 0).astype(np.int32)

        success = active & (self._stair_hold_ok >= hold_steps)
        retreat = active & (self._stair_hold_back >= hold_steps) & ~success
        timeout = active & (self._stair_timer > timeout_s) & ~success & ~retreat

        if np.any(success):
            self._stair_event[success] = 1
            self._stair_stat_success += int(np.count_nonzero(success))
        if np.any(retreat):
            self._stair_event[retreat] = 2
            self._stair_stat_retreat += int(np.count_nonzero(retreat))
        if np.any(timeout):
            self._stair_event[timeout] = 3
            self._stair_stat_timeout += int(np.count_nonzero(timeout))

        finished = success | retreat | timeout
        if np.any(finished):
            idx = np.where(finished)[0]
            self._reset_stair_climb_state(idx)
            self._stair_cooldown[idx] = cooldown_s

        if terminate_on_timeout and np.any(timeout):
            return timeout
        return np.zeros(n, dtype=bool)

    def _reward_stair_climb_success(self, ctx: RewardContext) -> np.ndarray:
        """成功爬上一级台阶：本步事件标志为 1 时返回 1.0（乘正 scale）。"""
        return (np.asarray(self._stair_event) == 1).astype(get_global_dtype())

    def _reward_stair_climb_retreat(self, ctx: RewardContext) -> np.ndarray:
        """从台阶前退回：本步事件标志为 2 时返回 1.0（乘负 scale 变惩罚）。"""
        return (np.asarray(self._stair_event) == 2).astype(get_global_dtype())

    def _reward_stair_leg_tuck(self, ctx: RewardContext) -> np.ndarray:
        """台阶地形专用收腿奖励：前方比后方高出一级台阶时把腿收起来。

        与 ``leg_tuck`` 完全独立（新开一项，不并入原奖励）。触发条件只有几何，
        不看跳跃状态：

        ``门控 = 台阶地形 & (scan_back_above − scan_front_above > stair_leg_tuck_min_step)``

        注意 ``scan_*_above`` 是"基座离地高度"，数值越大表示该点地形**越低**，
        所以"前方地形更高"写成 ``back − front > 阈值``。

        形状：单段线性，两腿取平均（不是 exp 连乘）。

        ``raw = clip((soft_start − L₀) / (soft_start − target), 0, 1)``

        为什么不用 ``leg_tuck`` 的 ``exp(-err*4)``：实测**最长腿长 0.361 m**，
        完全伸直时 exp 只剩 ``exp(-4*0.19) ≈ 0.47`` 的两腿连乘值 0.22，几乎是个
        常数偏置，梯度也饱和。``soft_start`` 贴在最长腿长上（0.37），曲线全部落在
        可达区间内，斜率恒为 ``1/(0.37−0.17) = 5.0 /m``。
        """
        dtype = get_global_dtype()
        rc = self._cfg.reward_config
        on_stair = np.asarray(
            ctx.info.get("on_stair_terrain", np.zeros(ctx.num_envs, dtype=bool)), dtype=bool
        )
        front = np.asarray(
            ctx.info.get("scan_front_above", np.zeros(ctx.num_envs, dtype=dtype)), dtype=dtype
        )
        back = np.asarray(
            ctx.info.get("scan_back_above", np.zeros(ctx.num_envs, dtype=dtype)), dtype=dtype
        )
        min_step = float(getattr(rc, "stair_leg_tuck_min_step", 0.10))
        target = float(getattr(rc, "stair_leg_tuck_target", 0.17))
        soft = float(getattr(rc, "stair_leg_tuck_soft_start", 0.37))
        active = on_stair & ((back - front) > min_step)
        leg_l = np.asarray(ctx.info["leg_l"], dtype=dtype)
        leg_r = np.asarray(ctx.info["leg_r"], dtype=dtype)

        span = max(soft - target, 1e-6)
        shape_l = np.clip((soft - leg_l) / span, 0.0, 1.0)
        shape_r = np.clip((soft - leg_r) / span, 0.0, 1.0)
        raw = 0.5 * (shape_l + shape_r)
        return np.asarray(raw * active.astype(dtype), dtype=dtype)

    def _reward_roll(self, ctx: RewardContext) -> np.ndarray:
        g = ctx.gravity
        assert g is not None
        roll = np.arcsin(np.clip(-g[:, 1], -1.0, 1.0))
        reward = np.square(roll)
        return np.asarray(reward, dtype=get_global_dtype())

    def _reward_orientation(self, ctx: RewardContext) -> np.ndarray:
        # 复旦原版：Σ g_xy²，空中不额外打折
        return np.asarray(common_rewards.orientation(ctx), dtype=get_global_dtype())

    def _reward_pitch(self, ctx: RewardContext) -> np.ndarray:
        g = ctx.gravity
        assert g is not None
        pitch = np.arcsin(np.clip(g[:, 0], -1.0, 1.0))
        reward = np.square(pitch)
        return np.asarray(reward, dtype=get_global_dtype())

    def _reward_tilt_precise(self, ctx: RewardContext) -> np.ndarray:
        rc = self._cfg.reward_config
        threshold = float(getattr(rc, "tilt_precise_sigma", 0.07))
        tilt = np.asarray(ctx.info["tilt"], dtype=get_global_dtype())
        return np.clip(1.0 - tilt / threshold, 0.0, 1.0)

    def _reward_wheel_power_limit(self, ctx: RewardContext) -> np.ndarray:
        """轮子功率超限惩罚：ratio = P_demand/P_max，soft = wheel_power_soft_ratio。

        ratio ≤ soft 时为 0；soft → 1.0 区间线性升到 1，超过 1.0 后按
        ``1 + (ratio - 1) * 2`` 继续增长。

        这里必须用**需求**比而不是施加比：投影保证施加功率 ≤ P_max，施加比的渐近上限
        就是 1.0，用它会让 ``ratio > 1`` 这支永远走不到，也无法区分"贴着上限跑"和
        "想要三倍上限、被砍到上限"。罚需求才是对的行为——否则策略永远开满轮子让投影
        兜底，力矩被削的抖动只能靠跟踪项间接反映。
        """
        dtype = get_global_dtype()
        ratio = np.asarray(
            getattr(self, "_wheel_power_demand_ratio", np.zeros(self._num_envs, dtype=dtype)),
            dtype=dtype,
        )
        soft = float(getattr(self._cfg.reward_config, "wheel_power_soft_ratio", 0.95))
        soft = min(max(soft, 1e-3), 0.999)
        below = np.clip((ratio - soft) / (1.0 - soft), 0.0, 1.0)
        above = np.maximum(ratio - 1.0, 0.0) * 2.0
        return np.asarray(below + above, dtype=dtype)

    def _reward_wheel_slip(self, ctx: RewardContext) -> np.ndarray:
        """轮子空转/打滑惩罚：按左右轮分别计算，考虑差速转向。

        左轮期望线速度 = vx - 0.5*ω*L
        右轮期望线速度 = vx + 0.5*ω*L
        """
        rw_vel = ctx.info["rw_vel"]
        lw_vel = ctx.info["lw_vel"]
        vx = ctx.info["body_vx"]
        wyaw = ctx.gyro[:, 2]
        L = 0.380

        expected_left = vx - 0.5 * wyaw * L
        expected_right = vx + 0.5 * wyaw * L

        slip_left = np.square(lw_vel * 0.06 - expected_left)
        slip_right = np.square(rw_vel * 0.06 - expected_right)
        return (slip_left + slip_right) * 0.5

    def _reward_body_accel_tracking(self, ctx: RewardContext) -> np.ndarray:
        """世界坐标系下的加速度跟踪奖励（带方向对齐的摆腿门控）。

        target_accel = k_accel * (cmd_vx - vx_horiz)  （P 控制器：水平面投影速度误差 → 期望加速度）
        actual_accel = (vx_horiz - prev_vx_horiz) / ctrl_dt  （实际水平面投影加速度）
        奖励：exp(-(target - actual)² / σ²)

        与 tracking_lin_vel 的区别：tracking 奖"最终速度对了"，
        本项奖"加速度方向和大小对了"——
        强制 policy 真的加速/减速，而不是靠倾斜身体蹭速度分。

        方向对齐摆腿门控（新增）：
          - 前进加速（cmd_vx - vx_horiz > 0）：腿应后摆（theta > target）→ swing_err 正
          - 后退/减速（cmd_vx - vx_horiz < 0）：腿应前摆（theta < target）→ swing_err 负          - 方向对了时 swing_err 与 speed_err 同号 → aligned_swing > 0 → gate 增长
          - 死区内不需要加速 → gate = 1（满分）
        只有摆腿方向与加速方向一致时才给奖励，防止靠倾斜身体 / 车轮空转蹭分。
        """
        commands = ctx.info["commands"]
        cmd_vx = commands[:, 0]
        vx = ctx.info["body_vx"]
        gravity_body = ctx.info["gravity_body"]
        cos_pitch = np.cos(np.arcsin(np.clip(gravity_body[:, 0], -1.0, 1.0)))
        vx_horiz = vx * cos_pitch
        ctrl_dt = float(self._cfg.ctrl_dt)
        k_accel = 2.0  # m/s² per (m/s error)：误差 0.5 m/s → 目标 1.0 m/s²

        prev_vx = ctx.info.get("prev_body_vx", vx)
        prev_vx_horiz = prev_vx * cos_pitch
        actual_accel = (vx_horiz - prev_vx_horiz) / ctrl_dt

        # ── 死区：|cmd_vx − vx| < 0.15 m/s 时直接给满分 ──
        speed_err = cmd_vx - vx_horiz
        in_deadzone = np.abs(speed_err) < 0.10
        target_accel = k_accel * speed_err
        target_accel = np.clip(target_accel, -1.5, 1.5)

        sigma = 1.5   # (m/s²)²：err = √1.5 ≈ 1.22 m/s² 时 reward 降到 37%
        err_sq = np.square(target_accel - actual_accel)
        raw = np.where(in_deadzone, 1.0, np.exp(-err_sq / sigma))

        # 该项未在 yaml 中配置，永远不参与 dispatch；原来用于门控的
        # `_soft_posture_gate` 已删除，这里不去调用它，避免启用时立刻 AttributeError。
        return np.asarray(raw, dtype=get_global_dtype())

    # ── 主计算：构建 context + dispatch ────────────────────────────
    def _compute_reward(
        self,
        info: dict,
        linvel: np.ndarray,
        gyro: np.ndarray,
        gravity_body: np.ndarray,
        dof_pos: np.ndarray,
        dof_vel: np.ndarray,
        base_pos: np.ndarray,
        num_envs: int,
    ) -> np.ndarray:
        rc = self._cfg.reward_config
        dtype = get_global_dtype()

        powerless_steps = int(self._curriculum.effective_powerless_duration / self._cfg.ctrl_dt)
        powerless_mask = (self._episode_steps < powerless_steps) & self._powerless_active

        base_height_target = info["commands"][:, 3].copy()

        ctx = RewardContext(
            info=info,
            linvel=linvel,
            gyro=gyro,
            dof_pos=dof_pos,
            dof_vel=dof_vel,
            num_envs=num_envs,
            default_angles=np.asarray(self.default_angles, dtype=self._np_dtype),
            tracking_sigma=rc.tracking_sigma,
            tracking_sigma_lin=self._curriculum.tracking_sigma_lin,
            tracking_sigma_ang=self._curriculum.tracking_sigma_ang,
            tracking_sigma_yaw=self._curriculum.tracking_sigma_yaw,
            tracking_sigma_dynamic=bool(getattr(rc, 'tracking_sigma_dynamic', True)),
            base_height_target=base_height_target,
            base_height=info.get("base_height_above_ground", np.zeros(num_envs, dtype=dtype)),
            gravity=gravity_body,
        )
        reward = run_reward_dispatch(
            scales=rc.scales,
            fns=self._reward_fns,
            ctx=ctx,
            info=info,
            enable_log=True,
            ctrl_dt=float(self._cfg.ctrl_dt),
            clip_range=float(getattr(rc, "clip_range", 0.0)),
            clip_ranges=getattr(rc, "clip_ranges", None) or None,
        )
        reward[powerless_mask] = 0.0
        return reward

    # -----------------------------------------------------------------
    # commands 刷新
    # -----------------------------------------------------------------

    def _update_commands(self, info: dict) -> None:
        """标准项目写法：初始化 + 按 resampling_time 周期性刷新命令。

        - steps: info["steps"] 为 (num_envs,) uint32 数组，每环境独立递增
        - resample: steps % interval_steps == 0 时刷新对应 env 的 cmd
        - 保持 5 维：[vx, vy, vyaw, height, jump]
        - 调用 zero_small_xy_commands + rel_standing_envs 与 reset 时保持一致
        """
        if getattr(self, "_play_mode", False):
            # play 模式不重采样命令；跳跃已移除，第 5 列恒 0。
            _cmds = info.get("commands")
            if _cmds is not None and _cmds.shape[1] >= 5:
                _cmds[:, 4] = 0.0  # 跳跃已移除：第 5 列恒 0（保留列以维持观测维度）
                # 台阶辅助：play 脚本每帧用 keyboard commander 覆盖 commands[:, :4]（含 height），
                # 这里在覆盖之后重新叠加偏移，否则测得的高度抬升只能存活一帧。
                _off = getattr(self, "_h_assist_offset", None)
                if _off is not None and np.any(_off > 0):
                    _amax = float(np.asarray(self._cfg.commands.height_limit)[1])
                    _cmds[:, 3] = np.minimum(_cmds[:, 3] + _off, _amax)
            return
        dtype = get_global_dtype()
        n = self._num_envs

        # —— ① 初始化：commands 缺失 / 形状不对时兜底 ——
        commands = np.asarray(info.get("commands"), dtype=dtype)
        if commands is None or commands.shape != (n, 5):
            default_height = float(self._cfg.reward_config.base_height_target)
            commands = np.concatenate(
                [np.zeros((n, 3), dtype=dtype), np.full((n, 1), default_height, dtype=dtype), np.zeros((n, 1), dtype=dtype)],
                axis=1,
            )

        # —— ② 每环境步数计数（对齐 go2w：只读，框架每步自动递增）——
        steps = np.asarray(
            info.get("steps", np.zeros((n,), dtype=np.uint32)),
            dtype=np.uint32,
        )

        # —— ③ 周期性重采样（resampling_time > 0 才开启）——
        resampling_time = float(getattr(self._cfg.commands, "resampling_time", 0.0))
        resample_mask = np.zeros(n, dtype=bool)
        if resampling_time > 0.0:
            interval_steps = max(int(round(resampling_time / float(self._cfg.ctrl_dt))), 1)
            resample_mask = (steps > 0) & ((steps % interval_steps) == 0)
            if np.any(resample_mask):
                num_resample = int(np.count_nonzero(resample_mask))
                resample_indices = np.where(resample_mask)[0]
                # 每个 env 用自己的课程边界（curriculum 按 env 独立升降）
                _vel_env = np.asarray(self._curriculum.cmd_vel_range_env, dtype=dtype)[resample_indices]
                _yaw_env = np.asarray(self._curriculum.cmd_yaw_range_env, dtype=dtype)[resample_indices]
                vx_low_arr = _vel_env[:, 0].copy()
                vx_high_arr = _vel_env[:, 1].copy()
                yaw_low_arr = _yaw_env[:, 0].copy()
                yaw_high_arr = _yaw_env[:, 1].copy()

                # ── 地形相关 cmdvx 限制 / 台阶偏置 ──
                terrain_types = None
                if hasattr(self, '_spawn'):
                    _get_terrain = getattr(self._spawn, "get_terrain_type_for", None)
                    if _get_terrain is not None:
                        terrain_types = _get_terrain(resample_indices)
                if terrain_types is not None:
                    (
                        vx_low_arr,
                        vx_high_arr,
                        t_min_abs_frac,
                        yaw_low_arr,
                        yaw_high_arr,
                    ) = apply_stair_command_limits(
                        terrain_types,
                        vx_low_arr,
                        vx_high_arr,
                        yaw_low_arr,
                        yaw_high_arr,
                        self._cfg.commands,
                    )
                else:
                    t_min_abs_frac = np.zeros(num_resample, dtype=dtype)

                use_buckets = self._buckets_active()
                buckets = None
                if use_buckets:
                    new_cmd, buckets = self._sample_bucketed_commands(
                        num_resample, vx_low_arr, vx_high_arr, yaw_low_arr, yaw_high_arr
                    )
                else:
                    new_cmd = np.stack(
                        [
                            np.random.uniform(vx_low_arr, vx_high_arr),
                            np.zeros(num_resample, dtype=dtype),
                            np.random.uniform(yaw_low_arr, yaw_high_arr),
                        ],
                        axis=1,
                    ).astype(dtype)
                new_cmd[:, 0] = np.clip(new_cmd[:, 0], vx_low_arr, vx_high_arr)

                zero_small_xy_commands(new_cmd, threshold=0.05)
                # 台阶地形：把 |vx| 抬离 0（放在 zero_small 之后，否则刚抬起来的命令又被清零）。
                # spin 分块本来要求 vx=0（就地旋转），不能抬，所以把它们的偏置清零。
                _bias_frac = t_min_abs_frac
                if buckets is not None:
                    _bias_frac = np.where(np.asarray(buckets) == 2, 0.0, t_min_abs_frac)
                new_cmd[:, 0] = apply_terrain_vx_bias(
                    new_cmd[:, 0], vx_low_arr, vx_high_arr, _bias_frac
                )
                self._spin_mask[resample_indices] = False
                # 旧规则「|yaw|>3 → vx 清零」已移除，vx/yaw 组合完全由分块决定
                if buckets is not None:
                    self._cmd_bucket_env[resample_indices] = buckets
                    self._spin_mask[resample_indices[buckets == 2]] = True
                standing_prob = float(getattr(self._cfg.commands, "rel_standing_envs", 0.0))
                if standing_prob > 0.0:
                    standing = np.random.uniform(size=(num_resample,)) < min(standing_prob, 1.0)
                    new_cmd[standing, :3] = 0.0
                if hasattr(self._cfg.commands, "height_limit"):
                    hlim = np.asarray(self._cfg.commands.height_limit, dtype=dtype)
                    height = np.asarray(
                        np.random.uniform(float(hlim[0]), float(hlim[1]), size=(num_resample, 1)),
                        dtype=dtype,
                    )
                    # ── 高台地形：高度目标设置为最大 ──
                    if terrain_types is not None:
                        plateau_mask = get_terrain_plateau_mask(terrain_types)
                        if np.any(plateau_mask):
                            height[plateau_mask] = float(hlim[1])
                else:
                    default_height = float(self._cfg.reward_config.base_height_target)
                    height = np.full((num_resample, 1), default_height, dtype=dtype)
                # 跳跃已移除：第 5 列恒 0（保留列以维持观测维度）
                jump = np.zeros((num_resample, 1), dtype=dtype)

                new_cmd_5d = np.concatenate([new_cmd, height, jump], axis=1)
                commands[resample_mask] = new_cmd_5d

        # ── 台阶辅助（测距触发）：扫到即抬，每步增量应用 ──
        # commands 只在重采样/重置时整行改写，所以不能每步直接 +offset（会叠加到已抬高的值上）。
        # 这里记录"未抬升基准" h_base 与"已烘进去的偏移" baked，只应用差值；
        # 一旦发现命令被外部改写（|cur-(h_base+baked)|>1e-4），就把当前值当作新基准。
        _off = getattr(self, "_h_assist_offset", None)
        if _off is not None and commands.shape[1] >= 5:
            if not hasattr(self, "_h_assist_h_base"):
                self._h_assist_h_base = np.asarray(commands[:, 3], dtype=dtype).copy()
                self._h_assist_baked = np.zeros(n, dtype=dtype)
            _cur = np.asarray(commands[:, 3], dtype=dtype)
            _moved = np.abs(_cur - (self._h_assist_h_base + self._h_assist_baked)) > 1e-4
            if np.any(_moved):
                self._h_assist_h_base[_moved] = _cur[_moved]
                self._h_assist_baked[_moved] = 0.0
            _want = np.asarray(_off, dtype=dtype).copy()
            _want[np.asarray(commands[:, 4], dtype=dtype) > 0.5] = 0.0   # 跳跃中不抬
            _delta = _want - self._h_assist_baked
            if np.any(np.abs(_delta) > 1e-6):
                _amax = float(np.asarray(self._cfg.commands.height_limit)[1])
                commands[:, 3] = np.minimum(self._h_assist_h_base + _want, _amax)
                self._h_assist_baked = _want.copy()

        # ── 台阶地形：每步兜底把 vx 抬到 stair_min_vx 以上 ──
        # 采样路径里的 clip 会被后续的 spin 分块（vx 强制 0）、standing 清零等分支
        # 覆盖掉，实测会出现台阶 env 的 vx=0。这里在命令最终写回前统一兜一次底，
        # 保证台阶上任何一步都是"向前冲"。上界不碰，仍然跟随课程。
        _floor = float(getattr(self._cfg.commands, "stair_min_vx", 0.0))
        if _floor > 0.0:
            if not hasattr(self, "_stair_env_mask"):
                _gt = getattr(getattr(self, "_spawn", None), "get_terrain_type_for", None)
                self._stair_env_mask = (
                    stair_terrain_mask(_gt(np.arange(n))) if _gt is not None
                    else np.zeros(n, dtype=bool)
                )
            enforce_stair_vx_floor(commands, self._stair_env_mask, _floor)

        info["commands"] = commands
        info["_cmd_resample_mask"] = resample_mask

    def _update_contacts(self, sensors: dict, info: dict) -> None:
        """轮子接触滤波（2 步去抖）。原 _check_flight 里的腾空/落地统计已随跳跃逻辑移除。"""
        wheel_contact = np.column_stack([
            sensors["left_wheel_contact_force"].flatten(),
            sensors["right_wheel_contact_force"].flatten(),
        ])
        contact = wheel_contact > 1.0
        self._contact_filt = np.logical_or(contact, self._last_contacts)
        self._last_contacts = contact.copy()
        info["contact_filt"] = self._contact_filt.copy()

    # -----------------------------------------------------------------
    # update_state：状态计算 → 塞 info → 调用 _compute_reward → 构建 obs
    # -----------------------------------------------------------------

    def update_state(self, state: NpEnvState) -> NpEnvState:
        t0 = time.perf_counter()
        self._update_commands(state.info)
        sensors = self._read_sensors()
        t1 = time.perf_counter()

        # 台阶/上坡辅助（参考华南虎 step_up）：机体前方测距扫到障碍 → 抬高 height command。
        # 台阶和坡道用**各自的阈值**：台阶是立面（命中时距离≈0），坡道是斜面（距离随坡度变化）。
        # 触发地形由 step_height_assist_terrain_types 决定（默认台阶 + 坡道）。
        # 注意：必须写 _update_commands 里的 height 数组，直接写 commands[:,3] 会被整行覆盖抹掉。
        h_assist_bias = float(getattr(self._cfg.commands, "step_height_assist_bias", 0.0))
        h_assist_thr = float(getattr(self._cfg.commands, "step_height_assist_threshold", 0.0))
        h_assist_thr_slope = getattr(self._cfg.commands, "step_height_assist_threshold_slope", None)
        _thr_max = max(h_assist_thr, 0.0 if h_assist_thr_slope is None else float(h_assist_thr_slope))
        if _thr_max > 0.0 and h_assist_bias > 0.0:
            dtype = get_global_dtype()
            n = self._num_envs
            if not hasattr(self, "_h_assist_offset"):
                self._h_assist_offset = np.zeros(n, dtype=dtype)
                self._h_assist_timer = np.zeros(n, dtype=np.int32)
                _tn = tuple(getattr(self._spawn, "_terrain_type_names", ()) or ())
                _assist_types = tuple(
                    getattr(
                        self._cfg.commands,
                        "step_height_assist_terrain_types",
                        tuple(STEP_ASSIST_STAIR_TYPES) + tuple(STEP_ASSIST_SLOPE_TYPES),
                    )
                )
                self._h_assist_cols = tuple(i for i, nm in enumerate(_tn) if nm in _assist_types)
                self._h_assist_stair_cols = tuple(
                    i for i, nm in enumerate(_tn) if nm in STEP_ASSIST_STAIR_TYPES
                )
                self._h_assist_slope_cols = tuple(
                    i for i, nm in enumerate(_tn) if nm in STEP_ASSIST_SLOPE_TYPES
                )
            hold_steps = max(int(round(float(getattr(self._cfg.commands, "step_height_assist_hold_time", 1.5)) / float(self._cfg.ctrl_dt))), 1)
            rf_h = np.asarray(self._backend.get_sensor_data(self._cfg.sensor.base_height_rangefinder), dtype=dtype)
            if rf_h.ndim == 2:
                rf_h = rf_h[:, 0]
            _cols = getattr(self._spawn, "type_cols", None)

            def _cols_mask(cols: tuple[int, ...]) -> np.ndarray:
                if _cols is None or not cols:
                    return np.zeros(n, dtype=bool)
                return np.isin(np.asarray(_cols), np.asarray(cols, dtype=np.int64))

            assist_mask = _cols_mask(self._h_assist_cols)
            stair_mask = _cols_mask(self._h_assist_stair_cols)
            slope_mask = _cols_mask(self._h_assist_slope_cols)
            # 每个 env 用自己地形的阈值（slope=None 沿用台阶值，0 = 只关坡道）
            thr = resolve_step_assist_threshold(
                h_assist_thr, h_assist_thr_slope,
                stair_mask, slope_mask, dtype=dtype,
            )
            # 持续命中也只续期，不重算 offset，避免限幅器永远只爬一步
            scan_hit = (rf_h > 0) & (rf_h < thr) & assist_mask
            self._h_assist_last_hit = int(np.count_nonzero(scan_hit))
            self._h_assist_last_hit_stair = int(np.count_nonzero(scan_hit & stair_mask))
            self._h_assist_last_hit_slope = int(np.count_nonzero(scan_hit & slope_mask))
            self._h_assist_last_terrain = int(np.count_nonzero(assist_mask))
            if np.any(scan_hit):
                self._h_assist_timer[scan_hit] = hold_steps
            step_max = max(float(getattr(self._cfg.commands, "step_height_assist_rate", 0.4)) * float(self._cfg.ctrl_dt), 1e-6)
            want = np.where(self._h_assist_timer > 0, h_assist_bias, 0.0).astype(dtype)
            self._h_assist_offset = self._h_assist_offset + np.clip(
                want - self._h_assist_offset, -step_max, step_max
            )
            self._h_assist_timer = np.maximum(self._h_assist_timer - 1, 0)

            # 事件统计：每次抬升结束后，记录该次抬升期间实际达到的最高高度命令
            if not hasattr(self, "_h_assist_peak"):
                self._h_assist_peak = np.zeros(n, dtype=dtype)
                self._h_assist_prev_off = np.zeros(n, dtype=dtype)
                self._h_assist_done = []          # 最近 50 次抬升结束时的峰值命令
            _cmd_now2 = np.asarray(state.info["commands"])[:, 3]
            _active2 = self._h_assist_offset > 1e-6
            _peak_now = np.maximum(self._h_assist_peak, _cmd_now2)
            _ended = (self._h_assist_prev_off > 1e-6) & (~_active2)
            if np.any(_ended):
                self._h_assist_done.extend(float(v) for v in _peak_now[_ended])
                del self._h_assist_done[:-50]
            self._h_assist_peak = np.where(_active2, _peak_now, 0.0).astype(dtype)
            self._h_assist_prev_off = self._h_assist_offset.copy()

        self._update_contacts(sensors, state.info)
        t2 = time.perf_counter()
        self._curriculum.step(self.step_counter)

        commands = state.info["commands"]
        _dt = float(self._cfg.ctrl_dt)

        self._update_yaw(state.info, commands, _dt)
        t3 = time.perf_counter()

        # ── VMC 替代传感器：摆角 θ = π/2 - φ₀ - pitch (world-frame)，来自 _compute_state ──
        rw_theta = self._theta_vmc_r.reshape(-1)  # 右腿
        lw_theta = self._theta_vmc_l.reshape(-1)  # 左腿
        tilt, base_body_contact_force, terminated = self._detect_termination(
            sensors["gravity_body"], sensors["base_pos"], sensors["base_body_contact_force"], commands, sensors["upvector"], sensors["local_linvel"],
        )
        t4 = time.perf_counter()
        kin = self._compute_kinematics(sensors["dof_vel"], rw_theta, lw_theta, _dt)
        t5 = time.perf_counter()

        self._populate_info(state.info, sensors, tilt, base_body_contact_force, terminated, rw_theta, lw_theta, kin)

        # 台阶攀爬事件：成功/退开计入奖励；超时可终止 episode。
        # 放在 _populate_info 之后，直接复用已算好的扫描量，避免重复采样地形。
        stair_timeout = self._update_stair_climb(
            state.info.get("scan_front_above"),
            state.info.get("scan_back_above"),
            state.info.get("on_stair_terrain"),
            state.info.get("base_z"),
            _dt,
        )
        self._term_stair_timeout += int(np.sum(stair_timeout))
        if np.any(stair_timeout):
            terminated = np.asarray(terminated, dtype=bool) | stair_timeout
            state.info["terminated"] = terminated

        self._prev_leg_len[:, 0] = self._vmc_L0[:, 1]
        self._prev_leg_len[:, 1] = self._vmc_L0[:, 0]

        rc = self._cfg.reward_config

        t6 = time.perf_counter()
        reward = self._compute_reward(
            state.info, sensors["world_linvel"], sensors["gyro"], sensors["gravity_body"],
            sensors["dof_pos"], sensors["dof_vel"], sensors["base_pos"], self._num_envs,
        )
        t7 = time.perf_counter()

        self._prev_body_vx = sensors["local_linvel"][:, 0].copy()
        self._prev_world_vz = sensors["world_linvel"][:, 2].copy()
        self._accumulate_curriculum_stats(state.info, sensors["local_linvel"], commands, sensors["gyro"])

        # 截断了多少个：撞 max_episode_seconds 是"没摔倒"，必须和真终止分开统计，
        # 否则 Mean length 涨上去也分不清是变强了还是学会磨蹭。
        _me = self._cfg.max_episode_steps
        if _me:
            self._term_trunc += int(np.sum(state.info["steps"] >= _me - 1))

        if self._cfg.debug_enabled:
            self._debug_print(state.info, reward, commands, sensors, tilt, base_body_contact_force)

        t8 = time.perf_counter()
        obs = self._compute_obs(
            state.info, sensors["gyro"], sensors["gravity_body"], sensors["dof_pos"],
            sensors["dof_vel"],
            local_linvel=sensors["local_linvel"],
            world_linvel=sensors["world_linvel"],
        )
        t9 = time.perf_counter()
        self._update_state_timings = {
            'sensor_read': (t1 - t0) * 1000,
            'yaw_update': (t3 - t2) * 1000,
            'detect_term': (t4 - t3) * 1000,
            'kinematics': (t5 - t4) * 1000,
            'populate_info': (t6 - t5) * 1000,
            'compute_reward': (t7 - t6) * 1000,
            'compute_obs': (t9 - t8) * 1000,
            'total': (t9 - t0) * 1000,
        }
        state = state.replace(obs=obs, reward=reward, terminated=terminated)

        done = state.terminated | state.truncated
        if np.any(done):
            done_indices = np.where(done)[0]
            stats = self._spawn.update_on_done(
                done_indices,
                self._backend.get_base_pos()[done_indices],
                episode_tracking_reward_sum=self._episode_tracking_reward_sum,
                episode_steps=self._episode_steps,
            )
            if stats:
                if "log" not in state.info:
                    state.info["log"] = {}
                for k, v in stats.items():
                    key = f"terrain_curriculum/{k}"
                    if k in ("num_promoted", "num_demoted", "num_skipped", "mean_walked"):
                        state.info["log"][key] = float(state.info["log"].get(key, 0.0) + v)
                    else:
                        state.info["log"][key] = float(v)

        return state

    # -----------------------------------------------------------------
    # update_state 子步骤
    # -----------------------------------------------------------------

    def _read_sensors(self) -> dict[str, np.ndarray]:
        quat = self.get_base_quat()
        return {
            "gyro": self.get_gyro(),
            "upvector": self.get_upvector(),
            "gravity_body": self._compute_gravity_body(quat),
            "dof_pos": self.get_dof_pos(),
            "dof_vel": self.get_dof_vel(),
            "base_pos": self.get_base_pos(),
            "world_linvel": self.get_world_linvel(),
            "local_linvel": self.get_local_linvel(),
            "left_wheel_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.left_wheel_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "left_wheel_cf_z": np.asarray(
                self._backend.get_sensor_data(self._cfg.sensor.left_wheel_contact_force), dtype=get_global_dtype(),
            )[:, -1].reshape(-1, 1),
            "right_wheel_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.right_wheel_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "right_wheel_cf_z": np.asarray(
                self._backend.get_sensor_data(self._cfg.sensor.right_wheel_contact_force), dtype=get_global_dtype(),
            )[:, -1].reshape(-1, 1),
            "left_front_leg_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.left_front_leg_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "left_front_child1_leg_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.left_front_child1_leg_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "left_front_leg1_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.left_front_leg1_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "left_rear_child1_leg2_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.left_rear_child1_leg2_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "left_rear_leg_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.left_rear_leg_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "base_body_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.base_body_contact_force), dtype=get_global_dtype(),
                ).reshape(-1, 3),
                axis=1,
            ).reshape(-1, 1)
            + np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.base_center_contact_force), dtype=get_global_dtype(),
                ).reshape(-1, 3),
                axis=1,
            ).reshape(-1, 1),
            "left_rear_leg2_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.left_rear_leg2_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "left_rear_child1_leg1_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.left_rear_child1_leg1_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "right_front_leg_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.right_front_leg_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "right_front_child1_leg_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.right_front_child1_leg_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "right_front_leg1_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.right_front_leg1_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "right_rear_child1_leg2_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.right_rear_child1_leg2_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "right_rear_leg_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.right_rear_leg_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "right_rear_leg2_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.right_rear_leg2_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
            "right_rear_child1_leg1_contact_force": np.linalg.norm(
                np.asarray(
                    self._backend.get_sensor_data(self._cfg.sensor.right_rear_child1_leg1_contact_force), dtype=get_global_dtype(),
                )[:, -3:],
                axis=1,
            ).reshape(-1, 1),
        }

    def _update_yaw(self, info: dict, commands: np.ndarray, _dt: float) -> None:
        base_quat = self.get_base_quat()
        base_yaw = np_yaw_from_quat(base_quat)

        first_step_mask = self._episode_steps == 0
        if np.any(first_step_mask):
            self._target_yaw[first_step_mask] = base_yaw[first_step_mask]

        resample_mask = info.get("_cmd_resample_mask", np.zeros_like(first_step_mask, dtype=bool))
        if np.any(resample_mask):
            self._target_yaw[resample_mask] = base_yaw[resample_mask]

        self._target_yaw += commands[:, 2] * _dt
        self._target_yaw = np_wrap_to_pi(self._target_yaw)

        yaw_error = np_wrap_to_pi(self._target_yaw - base_yaw)
        info["yaw_error"] = yaw_error

    @staticmethod
    def _compute_swing_angles(rw: np.ndarray, lw: np.ndarray, hip_z: float = 0.141) -> tuple[np.ndarray, np.ndarray]:
        """保留兼容接口，实际不再使用传感器数据。"""
        return rw, lw

    def _term_loosen_active(self, rc: Any) -> bool:
        """课程完成后是否收敛终止：True 时只剩 tilt（翻车）+ 地形出界终止。

        ``term_loosen_from_step`` 用控制步计数（``self.step_counter``，每 iter =
        ``num_steps_per_env`` 步；0 = 立即生效）。首次生效打印一次，便于在日志里定位切换点。
        """
        if not getattr(rc, "term_loosen_enabled", False):
            return False
        active = int(self.step_counter) >= int(getattr(rc, "term_loosen_from_step", 0))
        if active and not self._term_loosened:
            self._term_loosened = True
            print(
                f"[TERM] 课程完成收敛 step={int(self.step_counter)} → 只保留 tilt 终止："
                f"tilt>{float(rc.tilt_limit_tight):.3f}rad"
                f"（vertex_touch / swing / min_height 三种姿态终止已关闭，地形出界仍生效）",
                flush=True,
            )
        return active

    def _detect_termination(self, gravity_body: np.ndarray, base_pos: np.ndarray, base_body_contact_force: np.ndarray, commands: np.ndarray, upvector: np.ndarray, local_linvel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rc = self._cfg.reward_config
        tilt = np.arccos(np.clip(gravity_body[:, 2], 0.0, 1.0))

        powerless_steps = int(self._curriculum.effective_powerless_duration / self._cfg.ctrl_dt)
        powerless_mask = (self._episode_steps < powerless_steps) & self._powerless_active

        body_corner_min_z = combined_base_height_from_scan(self) - np.abs(gravity_body[:, 0]) * 0.28 - np.abs(gravity_body[:, 1]) * 0.14
        vertex_touch = (body_corner_min_z < 0.03) & ~powerless_mask

        angle_limit = rc.tilt_limit_tight
        body_tilt_too_high = (tilt > angle_limit) & ~powerless_mask

        base_height = combined_base_height_from_scan(self) + 0.141 * upvector[:, 2]
        height_collapse = (base_height < rc.min_height_tight) & ~powerless_mask

        max_swing = np.maximum(np.abs(self._theta_vmc_l), np.abs(self._theta_vmc_r))
        swing_too_high = (max_swing > rc.swing_angle_limit) & ~powerless_mask

        self._vertex_touch_count = np.where(vertex_touch, self._vertex_touch_count + 1, 0)
        self._tilt_count = np.where(body_tilt_too_high, self._tilt_count + 1, 0)
        self._height_low_count = np.where(height_collapse, self._height_low_count + 1, 0)
        self._swing_count = np.where(swing_too_high, self._swing_count + 1, 0)

        # 课程完成后仅翻车终止：机体向上向量有向下分量
        curriculum_done = self._curriculum.scale >= 1.0
        is_flipped = upvector[:, 2] < 0.0
        self._flip_count = np.where(is_flipped, self._flip_count + 1, 0)

        # term_loosen_enabled 打开时与其余 balance_infantry env 一致：只保留 tilt 终止
        term_loosen = self._term_loosen_active(rc)
        if term_loosen:
            terminated = (self._tilt_count >= rc.n_steps_delay) & ~powerless_mask
        elif curriculum_done:
            terminated = (self._flip_count >= rc.n_steps_delay) & ~powerless_mask
        else:
            terminated = (
                (self._vertex_touch_count >= rc.n_steps_delay)
                | (self._tilt_count >= rc.n_steps_delay)
                | (self._height_low_count >= rc.n_steps_delay)
                | (self._swing_count >= rc.n_steps_delay)
            ) & ~powerless_mask

        if self._cfg.termination_config.terrain_out_of_bounds:
            terrain_cfg = self._cfg.scene.terrain.generator if self._cfg.scene.terrain is not None else None
            oob = terrain_out_of_bounds(
                self,
                terrain_cfg,
                float(self._cfg.termination_config.terrain_distance_buffer),
            )
            terminated = terminated | (oob & ~powerless_mask)
            self._term_oob += int(np.sum(oob & ~powerless_mask))

        n_envs = self._num_envs
        self._episode_steps += 1
        self._total_steps += n_envs
        self._term_window_steps += n_envs
        self._hit_vertex += int(np.sum(vertex_touch))
        self._hit_tilt += int(np.sum(body_tilt_too_high))
        self._hit_height_low += int(np.sum(height_collapse))
        self._hit_swing += int(np.sum(swing_too_high))
        

        if np.any(terminated):
            self._term_vertex += int(np.sum((self._vertex_touch_count >= rc.n_steps_delay) & terminated))
            self._term_tilt += int(np.sum((self._tilt_count >= rc.n_steps_delay) & terminated))
            self._term_height_low += int(np.sum((self._height_low_count >= rc.n_steps_delay) & terminated))
            self._term_swing += int(np.sum((self._swing_count >= rc.n_steps_delay) & terminated))
            

        if self._term_window_steps >= 200 * n_envs:
            # 先留快照再清零：清零发生在 debug 打印之前，不留快照就会打出一整行 0。
            self._term_last_window = (
                self._term_vertex, self._term_tilt, self._term_height_low, self._term_swing,
                self._term_oob, self._term_stair_timeout, self._term_trunc,
                self._hit_vertex, self._hit_tilt, self._hit_height_low, self._hit_swing,
                self._term_window_steps,
            )
            self._term_vertex = self._term_tilt = self._term_height_low = self._term_swing = 0
            self._term_oob = self._term_stair_timeout = self._term_trunc = 0
            self._term_window_steps = 0
            self._hit_vertex = self._hit_tilt = self._hit_height_low = self._hit_swing = 0

        return tilt, base_body_contact_force, terminated

    def _compute_kinematics(self, dof_vel: np.ndarray, rw_theta: np.ndarray, lw_theta: np.ndarray, _dt: float) -> dict[str, np.ndarray]:
        torques = self._last_motor_ctrl.copy()
        qacc = (dof_vel - self._last_dof_vel_for_acc) / _dt
        self._last_dof_vel_for_acc[:] = dof_vel

        # 用 sitad（theta 差分，已解缠）而不是 phi0_dot：phi0 跨 atan2 分支切点
        # 时 phi0_dot 会产生 ±2π/sim_dt 的假速度，把该项的均值放大上千倍。
        swing_vel_sq = self._swing_sitad[:, 0] ** 2 + self._swing_sitad[:, 1] ** 2

        if hasattr(self, "_swing_first_step"):
            swing_vel_sq = np.where(self._swing_first_step, 0.0, swing_vel_sq)
            self._swing_first_step = np.zeros_like(self._swing_first_step, dtype=bool)

        self._last_rw_body = rw_theta.copy()
        self._last_lw_body = lw_theta.copy()

        # 从总力矩反推实际腿推力 F_actual，供 reward 使用
        tau_total = torques[:, :4]
        denom_l = self._vmc_J_lf ** 2 + self._vmc_J_lr ** 2 + 1e-6
        denom_r = self._vmc_J_rf ** 2 + self._vmc_J_rr ** 2 + 1e-6
        F_actual_l = (self._vmc_J_lf * tau_total[:, 0:1] + self._vmc_J_lr * tau_total[:, 2:3]) / denom_l
        F_actual_r = (self._vmc_J_rf * tau_total[:, 1:2] + self._vmc_J_rr * tau_total[:, 3:4]) / denom_r
        F_actual = np.concatenate([F_actual_l, F_actual_r], axis=1)

        if not hasattr(self, '_kin_diag_printed'):
            object.__setattr__(self, '_kin_diag_printed', True)
            #  print(f"  [KIN-DIAG] J_lf/J_lr={float(self._vmc_J_lf[0]):.2f}/{float(self._vmc_J_lr[0]):.2f}  "
            #       f"J_rf/J_rr={float(self._vmc_J_rf[0]):.2f}/{float(self._vmc_J_rr[0]):.2f}  "
            #       f"τ[:4]={torques[0,:4]}  FF={float(self._vmc_F[0,0]):.1f}/{float(self._vmc_F[0,1]):.1f}")

        return {
            "torques": torques,
            "qacc": qacc,
            "swing_vel_sq": swing_vel_sq,
            "wheel_vel_avg": np.mean(dof_vel[:, WHEEL_JOINT_INDICES], axis=1),
            "lw_vel": dof_vel[:, WHEEL_JOINT_INDICES[0]],
            "rw_vel": dof_vel[:, WHEEL_JOINT_INDICES[1]],
            "_vmc_F_actual": F_actual,
        }

    def _compute_vmc_contact_world_z(self, base_z: np.ndarray, gravity_body: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """计算左右腿 VMC C 点的世界 z 坐标。

        C 点 (body frame) = [L0·cos(φ₀), ±hip_y, hip_z - L0·sin(φ₀)]
        C 点世界 z = base_z + R[2,:] · C_body = base_z - gravity_body · C_body
        """
        hip_y = np.array([0.187, -0.187], dtype=self._np_dtype)
        hip_z = 0.141

        c_world_z = []
        for leg in range(2):
            L0 = self._vmc_L0[:, leg]
            phi0 = self._vmc_phi0[:, leg]
            c_body = np.stack([
                L0 * np.cos(phi0),
                np.full_like(L0, hip_y[leg]),
                hip_z - L0 * np.sin(phi0),
            ], axis=1)
            c_world_z.append(base_z + np.sum(gravity_body * c_body, axis=1))

        return c_world_z[0], c_world_z[1]

    def _populate_info(self, info: dict, sensors: dict, tilt: np.ndarray, base_body_contact_force: np.ndarray,
                       terminated: np.ndarray, rw_theta: np.ndarray, lw_theta: np.ndarray,
                       kin: dict) -> None:
        swing_target_theta = np.full_like(rw_theta, np.deg2rad(0.0))
        leg_r = self._vmc_L0[:, 1].reshape(-1)
        leg_l = self._vmc_L0[:, 0].reshape(-1)
        c_left_z, c_right_z = self._compute_vmc_contact_world_z(sensors["base_pos"][:, 2], sensors["gravity_body"])
        wheel_world_z = np.minimum(c_left_z, c_right_z)
        g_body = sensors["gravity_body"]
        _scan_base = combined_base_height_from_scan(self)
        # 地面高度：直接向地形采样器要基座脚下的地面世界 z（真实地形高度）。
        ground_z = terrain_height_below_base(self)
        # wheel_air_height 专用地面参考：必须和 wheel_world_z 用同一个基座参考系。
        # wheel_world_z 由 _compute_vmc_contact_world_z 用 sensors["base_pos"] 算出，
        # 而该传感器比 qpos 根（combined_base_height_from_scan / 采样器用的是它）高
        # 约 0.155*up_z。这里保留同一个偏移，两者相减才是真实轮子离地高度；
        # 若改用 terrain_height_below_base，wheel_h 会被整体抬高 0.15
        # （实测站立时 0.02 → 0.17，ratio 0.01 → 0.85）。
        wheel_ground_z = sensors["base_pos"][:, 2] - _scan_base
        base_height = _scan_base + 0.141 * sensors["upvector"][:, 2]
        # 台阶地形专用：前/后扫描点的离地高度（含 hip 偏移，口径同 base_height_above_ground）
        _front_above, _back_above, _mean_above = self._scan_height_stats()
        _stair_mask = self._stair_terrain_mask()
        body_corner_min_z = _scan_base - np.abs(g_body[:, 0]) * 0.28 - np.abs(g_body[:, 1]) * 0.14
        theta_err = np.maximum(np.abs(rw_theta - swing_target_theta), np.abs(lw_theta - swing_target_theta))
        info.update({
            "tilt": tilt,
            "base_z": sensors["base_pos"][:, 2],
            "base_height_above_ground": _scan_base + 0.141 * sensors["upvector"][:, 2],
            # 奖励用平均口径（见 _scan_height_stats）：网格平均，台阶边缘不整级跳变。
            # 终止判定等仍用上面的单点精确口径。
            "base_height_avg_above_ground": (
                _mean_above
                if _mean_above is not None
                else _scan_base + 0.141 * sensors["upvector"][:, 2]
            ),
            "wheel_ground_z": wheel_ground_z,
            "scan_front_above": (
                _front_above
                if _front_above is not None
                else np.zeros(self._num_envs, dtype=get_global_dtype())
            ),
            "scan_back_above": (
                _back_above
                if _back_above is not None
                else np.zeros(self._num_envs, dtype=get_global_dtype())
            ),
            "on_stair_terrain": _stair_mask,
            "body_corner_min_z": body_corner_min_z,
            "theta_err": theta_err,
            "torques": kin["torques"],
            "qacc": kin["qacc"],
            "_vmc_F_actual": kin["_vmc_F_actual"],
            "swing_rw_theta": rw_theta,
            "swing_lw_theta": lw_theta,
            "swing_vel_sq": kin["swing_vel_sq"],
            "wheel_vel_avg": kin["wheel_vel_avg"],
            "rw_vel": kin["rw_vel"],
            "lw_vel": kin["lw_vel"],
            "swing_target_theta": swing_target_theta,
            "swing_err_rw": rw_theta - swing_target_theta,
            "swing_err_lw": lw_theta - swing_target_theta,
            "terminated": terminated,
            "base_body_contact_force": base_body_contact_force,
            "left_front_leg_contact_force": sensors["left_front_leg_contact_force"],
            "left_front_child1_leg_contact_force": sensors["left_front_child1_leg_contact_force"],
            "left_front_leg1_contact_force": sensors["left_front_leg1_contact_force"],
            "left_rear_child1_leg2_contact_force": sensors["left_rear_child1_leg2_contact_force"],
            "left_rear_leg_contact_force": sensors["left_rear_leg_contact_force"],
            "left_rear_leg2_contact_force": sensors["left_rear_leg2_contact_force"],
            "left_rear_child1_leg1_contact_force": sensors["left_rear_child1_leg1_contact_force"],
            "right_front_leg_contact_force": sensors["right_front_leg_contact_force"],
            "right_front_child1_leg_contact_force": sensors["right_front_child1_leg_contact_force"],
            "right_front_leg1_contact_force": sensors["right_front_leg1_contact_force"],
            "right_rear_child1_leg2_contact_force": sensors["right_rear_child1_leg2_contact_force"],
            "right_rear_leg_contact_force": sensors["right_rear_leg_contact_force"],
            "right_rear_leg2_contact_force": sensors["right_rear_leg2_contact_force"],
            "right_rear_child1_leg1_contact_force": sensors["right_rear_child1_leg1_contact_force"],
            "prev_body_vx": self._prev_body_vx,
            "_prev_world_vz": self._prev_world_vz,
            "body_vx": sensors["local_linvel"][:, 0],
            "body_vy": sensors["local_linvel"][:, 1],
            "body_vz": sensors["local_linvel"][:, 2],
            "upvector": sensors["upvector"],
            "gravity_body": sensors["gravity_body"],
            "leg_r": leg_r,
            "leg_l": leg_l,
            "_prev_leg_len": self._prev_leg_len.copy(),
            "wheel_world_z": wheel_world_z,
            "ground_z": ground_z,
            "spin_mask": self._spin_mask,
            "contact_filt": self._contact_filt,
            "left_wheel_cf_z": sensors.get("left_wheel_cf_z", np.zeros((self._num_envs, 1))),
            "right_wheel_cf_z": sensors.get("right_wheel_cf_z", np.zeros((self._num_envs, 1))),
            "_action_t2": self._action_t2.copy(),
            "_prev2_actions": self._prev2_actions.copy(),
            "_action_t3": self._action_t3.copy(),
            "_base_mass": self._cached_base_mass,
            "_total_mass": self._cached_total_mass,
            "_base_com": self._cached_base_com,
            "_ground_friction": self._cached_ground_friction,
            "_vmc_ff": self._vmc_ff,
            "_vmc_F": self._vmc_F,
            "_vmc_torques": self._vmc_torques,
            "_vmc_phi1": self._vmc_phi1,
            "_vmc_phi4": self._vmc_phi4,
            "_vmc_phi0": self._vmc_phi0,
            "_vmc_phi2": self._vmc_phi2,
            "_vmc_phi3": self._vmc_phi3,
            "_vmc_sigma1": self._vmc_sigma1,
            "_vmc_L0": self._vmc_L0,
            "_vmc_L0_dot": self._vmc_L0_dot,
            "_vmc_theta_dot": self._vmc_theta_dot,
        })

    def _buckets_active(self) -> bool:
        """指令分块是否启用（任一区间占比 > 0）。"""
        cc = self._cfg.commands
        if not bool(getattr(cc, "cmd_buckets_enabled", False)):
            return False
        dash_rel = float(getattr(cc, "dash_rel_envs", 0.0))
        if int(self.step_counter) < int(getattr(cc, "dash_start_steps", 0)):
            dash_rel = 0.0
        return dash_rel > 0.0 or float(getattr(cc, "spin_rel_envs", 0.0)) > 0.0

    @staticmethod
    def _clip_ranges_to_cmd_range(
        ranges: list[tuple[float, float]], lo: float, hi: float
    ) -> list[tuple[float, float]]:
        """把区间列表 clip 进课程范围 ``[lo, hi]``，被夹空的区间丢弃。

        全部被夹空时退回整个课程范围 ``[(lo, hi)]``：此时 dash 与 normal 的 vx 同分布，
        只保留 dash 的 yaw 约束，等课程涨上来后自动恢复成高速区间。
        """
        out: list[tuple[float, float]] = []
        for a, b in ranges:
            a2 = max(min(float(a), float(b)), float(lo))
            b2 = min(max(float(a), float(b)), float(hi))
            if a2 < b2:
                out.append((a2, b2))
        return out or [(float(lo), float(hi))]

    @staticmethod
    def _pick_range_per_env(
        ranges: list[tuple[float, float]], lo_env: np.ndarray, hi_env: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """把区间列表逐 env clip 进各自的 ``[lo_env, hi_env]``，每个 env 抽一个仍非空的区间。

        全部被夹空时退回该 env 自己的 ``[lo_env, hi_env]``，与
        :meth:`_clip_ranges_to_cmd_range` 的标量语义一致。
        """
        if len(ranges) == 0:
            # 空区间列表：退回各 env 的课程范围（旧实现靠 _clip_ranges_to_cmd_range 兜底）
            return lo_env, hi_env
        R = np.sort(np.asarray(ranges, dtype=np.float64).reshape(-1, 2), axis=1)
        a = np.maximum(R[:, 0][None, :], lo_env[:, None])
        b = np.minimum(R[:, 1][None, :], hi_env[:, None])
        keys = np.where(b > a, np.random.random((lo_env.size, R.shape[0])), np.inf)
        row = np.arange(lo_env.size)
        idx = np.argmin(keys, axis=1)
        ok = np.isfinite(keys[row, idx])
        return np.where(ok, a[row, idx], lo_env), np.where(ok, b[row, idx], hi_env)

    def _sample_bucketed_commands(
        self,
        n: int,
        vx_low: float | np.ndarray,
        vx_high: float | np.ndarray,
        yaw_low: float | np.ndarray,
        yaw_high: float | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """按 env 互斥分块采样 (vx, 0, yaw)，返回 ``(commands, buckets)``。

        ``vx_low`` / ``vx_high`` / ``yaw_low`` / ``yaw_high`` 允许是标量（全体共享）或
        长度 ``n`` 的数组（每个 env 用自己的课程边界）。数组形式下所有分块逐 env 取界，
        三块配比与标量版完全一致。

        顺序是 **先 clip、再分块**：dash 的高速区间先被 clip 进该 env 的课程范围
        ``[vx_low, vx_high]``，再在 clip 后的区间里采样，所以任何分块的指令都不会
        超过该 env 课程当前允许的速度。

        buckets: 0 = normal（vx 走课程范围，yaw 限在 normal_yaw_limit 内）、
                 1 = dash（vx 取 clip 后的 dash_lin_vel_ranges）、
                 2 = spin（vx = 0，yaw 取 spin_yaw_ranges）。
        三块用一次均匀抽样切分，所以同一策略内配比稳定，且 dash/spin 互不重叠。
        """
        cc = self._cfg.commands
        dtype = self._np_dtype
        cmds = np.zeros((n, 3), dtype=dtype)
        buckets = np.zeros((n,), dtype=np.int8)
        if n == 0:
            return cmds, buckets

        def _as_env_array(x: float | np.ndarray) -> np.ndarray:
            arr = np.asarray(x, dtype=np.float64).reshape(-1)
            return np.full(n, float(arr[0])) if arr.size == 1 else arr

        vx_lo = _as_env_array(vx_low)
        vx_hi = _as_env_array(vx_high)
        yaw_lo = _as_env_array(yaw_low)
        yaw_hi = _as_env_array(yaw_high)

        dash_rel = float(getattr(cc, "dash_rel_envs", 0.0))
        if int(self.step_counter) < int(getattr(cc, "dash_start_steps", 0)):
            dash_rel = 0.0
        spin_rel = float(getattr(cc, "spin_rel_envs", 0.0))
        dash_rel = float(np.clip(dash_rel, 0.0, 1.0))
        spin_rel = float(np.clip(spin_rel, 0.0, 1.0 - dash_rel))

        u = np.random.uniform(size=(n,))
        dash_mask = u < dash_rel
        spin_mask = (u >= dash_rel) & (u < dash_rel + spin_rel)
        normal_mask = ~(dash_mask | spin_mask)

        # ── normal：该 env 的课程范围采样，yaw 收在 normal_yaw_limit 内 ──
        if int(normal_mask.sum()) > 0:
            ny = float(getattr(cc, "normal_yaw_limit", 3.0))
            y_lim = np.maximum(
                0.0, np.minimum(np.minimum(np.abs(yaw_lo), np.abs(yaw_hi)), ny)
            )
            m = normal_mask
            cmds[m, 0] = np.random.uniform(vx_lo[m], vx_hi[m])
            cmds[m, 2] = np.random.uniform(-y_lim[m], y_lim[m])

        # ── dash：区间先 clip 进该 env 的课程范围，再在 clip 后的区间里采样 ──
        n_dash = int(dash_mask.sum())
        if n_dash > 0:
            m = dash_mask
            dash_mode = str(getattr(cc, "dash_range_mode", "slice")).lower()
            hi_pos = np.maximum(0.0, vx_hi[m])
            hi_neg = np.maximum(0.0, -vx_lo[m])
            sgn = np.where(np.random.uniform(size=n_dash) < 0.5, 1.0, -1.0)
            cap = np.where(sgn > 0.0, hi_pos, hi_neg)
            if dash_mode == "density":
                # 幂律密度：|vx| = hi · U^(1/(k+1))，p(|vx|) ∝ |vx|^k（形状非矩形）
                k = max(0.0, float(getattr(cc, "dash_power", 3.0)))
                mag = cap * np.power(np.random.uniform(size=n_dash), 1.0 / (k + 1.0))
                cmds[m, 0] = (sgn * mag).astype(dtype)
            elif dash_mode == "slice":
                # 课程范围的上 (1-frac) 段，矩形（形状与 absolute 相同），随课程等比伸缩
                frac = float(np.clip(getattr(cc, "dash_slice_low_frac", 0.642857), 0.0, 1.0))
                cmds[m, 0] = (sgn * np.random.uniform(frac * cap, cap)).astype(dtype)
            else:
                raw_ranges = [
                    tuple(map(float, r)) for r in getattr(cc, "dash_lin_vel_ranges", []) if len(r) == 2
                ]
                lo, hi = self._pick_range_per_env(raw_ranges, vx_lo[m], vx_hi[m])
                cmds[m, 0] = np.random.uniform(lo, hi)

            dash_yaw_ranges = [
                tuple(map(float, r)) for r in getattr(cc, "dash_yaw_ranges", []) if len(r) == 2
            ]
            ylo, yhi = self._pick_range_per_env(dash_yaw_ranges, yaw_lo[m], yaw_hi[m])
            cmds[m, 2] = np.random.uniform(ylo, yhi)
            buckets[m] = 1

        # ── spin：原地旋转（yaw 区间同样先 clip 进该 env 的课程 yaw 范围）──
        n_spin = int(spin_mask.sum())
        if n_spin > 0:
            m = spin_mask
            spin_yaw_ranges = [
                tuple(map(float, r)) for r in getattr(cc, "spin_yaw_ranges", []) if len(r) == 2
            ]
            ylo, yhi = self._pick_range_per_env(spin_yaw_ranges, yaw_lo[m], yaw_hi[m])
            cmds[m, 2] = np.random.uniform(ylo, yhi)
            cmds[m, 0] = 0.0
            buckets[m] = 2

        return cmds, buckets

    def _accumulate_curriculum_stats(self, info: dict, local_linvel: np.ndarray, commands: np.ndarray, gyro: np.ndarray) -> None:
        self._last_commands = commands  # 仅供 debug 打印分块统计，不参与任何逻辑
        self._episode_vel_sum += np.abs(local_linvel[:, 0])
        self._episode_cmd_vel_sum += np.abs(commands[:, 0])

        fwd = commands[:, 0] > 0.05
        bwd = commands[:, 0] < -0.05
        self._episode_vel_sum_fwd += np.where(fwd & (local_linvel[:, 0] > 0), np.abs(local_linvel[:, 0]), 0.0)
        self._episode_cmd_vel_sum_fwd += np.where(fwd, np.abs(commands[:, 0]), 0.0)
        self._episode_vel_sum_bwd += np.where(bwd & (local_linvel[:, 0] < 0), np.abs(local_linvel[:, 0]), 0.0)
        self._episode_cmd_vel_sum_bwd += np.where(bwd, np.abs(commands[:, 0]), 0.0)

        tilt = np.asarray(info.get("tilt", np.zeros(self._num_envs)), dtype=self._np_dtype)
        err_rw = np.abs(np.asarray(info.get("swing_err_rw", np.zeros(self._num_envs)), dtype=self._np_dtype))
        err_lw = np.abs(np.asarray(info.get("swing_err_lw", np.zeros(self._num_envs)), dtype=self._np_dtype))
        self._episode_tilt_sum += tilt
        self._episode_swing_err_sum += np.maximum(err_rw, err_lw)

        rc = self._cfg.reward_config
        s = rc.scales
        sigma_lin = self._curriculum.tracking_sigma_lin
        lin_vel_error = np.square(commands[:, 0] - local_linvel[:, 0])
        # 课程用静态 σ_base；不再对 |cmd|≤1 额外减半，与 tracking_lin_vel 同口径。
        sigma = sigma_lin

        tracking_total = s["tracking_lin_vel"] * np.exp(-lin_vel_error / sigma)
        max_tracking = s["tracking_lin_vel"]
        self._episode_tracking_reward_sum += tracking_total / max_tracking

        roll_aware_height = np.asarray(info.get("base_height_above_ground", np.zeros(self._num_envs)), dtype=self._np_dtype)
        target_height = np.asarray(info["commands"][:, 3], dtype=self._np_dtype)
        self._episode_height_err_sum += (np.abs(roll_aware_height - target_height))
    
    # 打印调试信息，间隔由 cfg.debug_every_n_steps 控制（默认 2400 控制步 ≈ 100 iter）
    def _debug_print(
        self, info, reward, commands, sensors, tilt, base_body_contact_force,
    ):
        # 用内部计数器而不是 steps[0]：env 0 重置后 steps 会归零，导致打印频率远高于设定值。
        if not hasattr(self, "_debug_state_count"):
            object.__setattr__(self, "_debug_state_count", 0)
        object.__setattr__(self, "_debug_state_count", self._debug_state_count + 1)
        _every = max(int(getattr(self._cfg, "debug_every_n_steps", 2400)), 1)
        if self._debug_state_count % _every != 0:
            return

        gyro = sensors["gyro"]
        upvector = sensors["upvector"]
        gravity_body = sensors["gravity_body"]
        dof_vel = sensors["dof_vel"]
        base_pos = sensors["base_pos"]
        world_linvel = sensors["world_linvel"]
        local_linvel = sensors["local_linvel"]
        torques = info.get("torques", np.zeros_like(dof_vel))

        tilt_raw = float(np.mean(np.sqrt(np.sum(np.square(upvector[:, :2]), axis=1))))
        base_z_mean = float(np.mean(base_pos[:, 2]))
        base_h_mean = float(np.mean(info.get("base_height_above_ground", base_pos[:, 2])))
        cos_pitch_raw = float(np.mean(np.cos(np.arcsin(np.clip(gravity_body[:, 0], -1.0, 1.0)))))
        vx_abs = float(np.mean(np.abs(local_linvel[:, 0])))
        vx_mean = float(np.mean(local_linvel[:, 0]))
        vx_cmd_abs = float(np.mean(np.abs(commands[:, 0])))
        vx_cmd_mean = float(np.mean(commands[:, 0]))
        vz_raw = float(np.mean(np.abs(world_linvel[:, 2])))
        angv_raw = float(np.mean(np.sqrt(np.sum(np.square(gyro[:, :2]), axis=1))))
        angv_cmd_abs = float(np.mean(np.abs(commands[:, 2])))
        wheel_v_raw = float(np.mean(info["wheel_vel_avg"]))
        rw_vel_raw = float(np.mean(info["rw_vel"]))
        lw_vel_raw = float(np.mean(info["lw_vel"]))
        swing_vel_raw = float(np.rad2deg(np.mean(np.sqrt(info["swing_vel_sq"]))))
        rw_theta_deg = float(np.rad2deg(np.mean(info["swing_rw_theta"])))
        lw_theta_deg = float(np.rad2deg(np.mean(info["swing_lw_theta"])))
        swing_sym_deg = float(np.rad2deg(np.abs(np.mean(info["swing_rw_theta"] - info["swing_lw_theta"]))))

        all_vmc_l = float(np.rad2deg(np.mean(getattr(self, '_theta_vmc_l', np.zeros(self._num_envs)))))
        all_vmc_r = float(np.rad2deg(np.mean(getattr(self, '_theta_vmc_r', np.zeros(self._num_envs)))))

        fwd_mask = commands[:, 0] > 0.02
        bwd_mask = commands[:, 0] < -0.02
        left_mask = commands[:, 2] > 0.05
        right_mask = commands[:, 2] < -0.05

        swing_target = info["swing_target_theta"]
        swing_err_rw = info["swing_err_rw"]
        swing_err_lw = info["swing_err_lw"]

        all_cmd_vx = float(np.mean(commands[:, 0]))
        all_vx = float(np.mean(local_linvel[:, 0]))
        all_wheel_avg = float(np.mean(info["wheel_vel_avg"])) * 0.06
        all_rw_v = float(np.mean(info["rw_vel"])) * 0.06
        all_lw_v = float(np.mean(info["lw_vel"])) * 0.06
        all_cmd_ang = float(np.mean(commands[:, 2]))
        all_w_signed = float(np.mean(gyro[:, 2]))
        L = 0.380
        all_tg_rw = all_cmd_vx + 0.5 * all_cmd_ang * L
        all_tg_lw = all_cmd_vx - 0.5 * all_cmd_ang * L
        all_theta_tg = float(np.rad2deg(np.mean(swing_target)))
        all_rw_err = float(np.rad2deg(np.mean(np.abs(swing_err_rw))))
        all_lw_err = float(np.rad2deg(np.mean(np.abs(swing_err_lw))))
        all_rw_theta = float(np.rad2deg(np.mean(info["swing_rw_theta"])))
        all_lw_theta = float(np.rad2deg(np.mean(info["swing_lw_theta"])))

        if left_mask.sum() > 0:
            left_cmd_ang = float(np.mean(commands[left_mask, 2]))
            left_w = float(np.mean(gyro[left_mask, 2]))
        else:
            left_cmd_ang = 0.0
            left_w = 0.0

        if right_mask.sum() > 0:
            right_cmd_ang = float(np.mean(commands[right_mask, 2]))
            right_w = float(np.mean(gyro[right_mask, 2]))
        else:
            right_cmd_ang = 0.0
            right_w = 0.0

        if fwd_mask.sum() > 0:
            fwd_cmd_vx = float(np.mean(commands[fwd_mask, 0]))
            fwd_cmd_ang = float(np.mean(commands[fwd_mask, 2])) 
            fwd_vx = float(np.mean(local_linvel[fwd_mask, 0]))
            fwd_wheel_avg = float(np.mean(info["wheel_vel_avg"][fwd_mask])) * 0.06
            fwd_rw_v = float(np.mean(info["rw_vel"][fwd_mask])) * 0.06
            fwd_lw_v = float(np.mean(info["lw_vel"][fwd_mask])) * 0.06
            fwd_tg_rw = fwd_cmd_vx + 0.5 * fwd_cmd_ang * L
            fwd_tg_lw = fwd_cmd_vx - 0.5 * fwd_cmd_ang * L
            fwd_theta_tg = float(np.rad2deg(np.mean(swing_target[fwd_mask])))
            fwd_rw_err = float(np.rad2deg(np.mean(np.abs(swing_err_rw[fwd_mask]))))
            fwd_lw_err = float(np.rad2deg(np.mean(np.abs(swing_err_lw[fwd_mask]))))
            fwd_rw_theta = float(np.rad2deg(np.mean(info["swing_rw_theta"][fwd_mask])))
            fwd_lw_theta = float(np.rad2deg(np.mean(info["swing_lw_theta"][fwd_mask])))
            fwd_vmc_l = float(np.rad2deg(np.mean(self._theta_vmc_l[fwd_mask])))
            fwd_vmc_r = float(np.rad2deg(np.mean(self._theta_vmc_r[fwd_mask])))
        else:
            fwd_cmd_vx = all_cmd_vx
            fwd_vx = all_vx
            fwd_cmd_ang = all_cmd_ang
            fwd_wheel_avg = all_wheel_avg
            fwd_rw_v = all_rw_v
            fwd_lw_v = all_lw_v
            fwd_tg_rw = all_tg_rw
            fwd_tg_lw = all_tg_lw
            fwd_theta_tg = all_theta_tg
            fwd_rw_err = all_rw_err
            fwd_lw_err = all_lw_err
            fwd_rw_theta = all_rw_theta
            fwd_lw_theta = all_lw_theta
            fwd_vmc_l = all_vmc_l
            fwd_vmc_r = all_vmc_r

        if bwd_mask.sum() > 0:
            bwd_cmd_vx = float(np.mean(commands[bwd_mask, 0]))
            bwd_cmd_ang = float(np.mean(commands[bwd_mask, 2])) 
            bwd_vx = float(np.mean(local_linvel[bwd_mask, 0]))
            bwd_wheel_avg = float(np.mean(info["wheel_vel_avg"][bwd_mask])) * 0.06
            bwd_rw_v = float(np.mean(info["rw_vel"][bwd_mask])) * 0.06
            bwd_lw_v = float(np.mean(info["lw_vel"][bwd_mask])) * 0.06
            bwd_tg_rw = bwd_cmd_vx + 0.5 * bwd_cmd_ang * L           # ← 新增
            bwd_tg_lw = bwd_cmd_vx - 0.5 * bwd_cmd_ang * L           # ← 新增
            bwd_theta_tg = float(np.rad2deg(np.mean(swing_target[bwd_mask])))
            bwd_rw_err = float(np.rad2deg(np.mean(np.abs(swing_err_rw[bwd_mask]))))
            bwd_lw_err = float(np.rad2deg(np.mean(np.abs(swing_err_lw[bwd_mask]))))
            bwd_rw_theta = float(np.rad2deg(np.mean(info["swing_rw_theta"][bwd_mask])))
            bwd_lw_theta = float(np.rad2deg(np.mean(info["swing_lw_theta"][bwd_mask])))
            bwd_vmc_l = float(np.rad2deg(np.mean(self._theta_vmc_l[bwd_mask])))
            bwd_vmc_r = float(np.rad2deg(np.mean(self._theta_vmc_r[bwd_mask])))
        else:
            bwd_cmd_vx = all_cmd_vx
            bwd_cmd_ang = all_cmd_ang
            bwd_vx = all_vx
            bwd_wheel_avg = all_wheel_avg
            bwd_rw_v = all_rw_v
            bwd_lw_v = all_lw_v
            bwd_tg_rw = all_tg_rw
            bwd_tg_lw = all_tg_lw
            bwd_theta_tg = all_theta_tg
            bwd_rw_err = all_rw_err
            bwd_lw_err = all_lw_err
            bwd_rw_theta = all_rw_theta
            bwd_lw_theta = all_lw_theta
            bwd_vmc_l = all_vmc_l
            bwd_vmc_r = all_vmc_r

        print(f"[state] total_reward=" f"{float(np.mean(reward)):+.4f}")
        ff_mean = float(np.mean(self._vmc_ff / (self._base_vmc_ff + 1e-8)))
        as_mean = float(np.mean(self._action_smoothing))
        friction0 = float(np.mean(self._cached_ground_friction[:, 0]))
        friction1 = float(np.mean(self._cached_ground_friction[:, 1]))
        pitch_all = np.rad2deg(np.arcsin(np.clip( gravity_body[:, 0], -1.0, 1.0)))
        roll_all  = np.rad2deg(np.arcsin(np.clip(-gravity_body[:, 1], -1.0, 1.0)))
        pitch_mean = float(np.mean(pitch_all))
        roll_mean  = float(np.mean(roll_all))
        pitch_abs  = float(np.mean(np.abs(pitch_all)))
        roll_abs   = float(np.mean(np.abs(roll_all)))
        up_x = float(np.mean(upvector[:, 0]))
        up_y = float(np.mean(upvector[:, 1]))
        up_z = float(np.mean(upvector[:, 2]))
        h_tg_mean = float(np.mean(commands[:, 3]))
        h_mean = float(np.mean(info.get("base_height_above_ground", np.zeros_like(base_z_mean))))
        vmc_l0_l = float(np.mean(self._vmc_L0[:, 0]))
        vmc_l0_r = float(np.mean(self._vmc_L0[:, 1]))
        leg_tgt = h_tg_mean
        roll_rad = np.deg2rad(roll_mean)
        tgt_l = leg_tgt + 0.21 * np.tan(roll_rad)
        tgt_r = leg_tgt - 0.21 * np.tan(roll_rad)
        pol_lr = float(np.mean(self._vmc_targets[:, 0, 1]))
        pol_rr = float(np.mean(self._vmc_targets[:, 1, 1]))
        yaw_err = info.get("yaw_error", np.zeros(self._num_envs, dtype=self._np_dtype))
        yaw_err_deg = float(np.rad2deg(np.mean(np.abs(yaw_err))))

        vmc_phi0_l = float(np.rad2deg(np.mean(self._vmc_phi0[:, 0])))
        vmc_phi0_r = float(np.rad2deg(np.mean(self._vmc_phi0[:, 1])))
        pol_lf = float(np.mean(self._vmc_targets[:, 0, 0]))
        pol_rf = float(np.mean(self._vmc_targets[:, 1, 0]))
        vmc_l_x = float(np.mean(self._vmc_L0[:, 0] * np.cos(self._vmc_phi0[:, 0])))
        vmc_l_z = float(np.mean(self._vmc_L0[:, 0] * np.sin(self._vmc_phi0[:, 0])))
        vmc_r_x = float(np.mean(self._vmc_L0[:, 1] * np.cos(self._vmc_phi0[:, 1])))
        vmc_r_z = float(np.mean(self._vmc_L0[:, 1] * np.sin(self._vmc_phi0[:, 1])))

        print(f"  [DR]  ff×{ff_mean:.2f}  α={as_mean:.2f}  τ_scale={float(np.mean(self._torque_scale)):.2f}  noise={float(np.mean(self._actuator_noise_std)):.3f}  fric=({friction0:.2f},{friction1:.2f})")
        print(f"  [pose] tilt={np.rad2deg(tilt.mean()):+.1f}°  pitch={pitch_mean:+.1f}°(|{pitch_abs:.1f}°)  roll={roll_mean:+.1f}°(|{roll_abs:.1f}°)  upvec=({up_x:+.2f},{up_y:+.2f},{up_z:+.2f})  cos={cos_pitch_raw:.3f}  corner_z={float(np.mean(info.get('body_corner_min_z', np.zeros(1)))):.3f}")

        left_contact_force = sensors.get("left_wheel_contact_force", np.zeros((self._num_envs, 1)))
        right_contact_force = sensors.get("right_wheel_contact_force", np.zeros((self._num_envs, 1)))
        wheel_contact_force = np.maximum(left_contact_force, right_contact_force)
        print(f"  [contact] lw={float(np.mean(left_contact_force)):.1f}  rw={float(np.mean(right_contact_force)):.1f}  "
              f"lwZ={float(np.mean(sensors.get('left_wheel_cf_z', np.zeros((self._num_envs,1))))):.1f}  rwZ={float(np.mean(sensors.get('right_wheel_cf_z', np.zeros((self._num_envs,1))))):.1f}  "
              f"airborne={int(np.sum(wheel_contact_force < 1e-6))}/{self._num_envs}")
        body_contact_parts = {
            "base": sensors.get("base_body_contact_force"),
            "lf_leg": sensors.get("left_front_leg_contact_force"),
            "lf_c1": sensors.get("left_front_child1_leg_contact_force"),
            "lf_l1": sensors.get("left_front_leg1_contact_force"),
            "lr_c2": sensors.get("left_rear_child1_leg2_contact_force"),
            "lr_leg": sensors.get("left_rear_leg_contact_force"),
            "lr_leg2": sensors.get("left_rear_leg2_contact_force"),
            "lr_c1": sensors.get("left_rear_child1_leg1_contact_force"),
            "rf_leg": sensors.get("right_front_leg_contact_force"),
            "rf_c1": sensors.get("right_front_child1_leg_contact_force"),
            "rf_l1": sensors.get("right_front_leg1_contact_force"),
            "rr_c2": sensors.get("right_rear_child1_leg2_contact_force"),
            "rr_leg": sensors.get("right_rear_leg_contact_force"),
            "rr_leg2": sensors.get("right_rear_leg2_contact_force"),
            "rr_c1": sensors.get("right_rear_child1_leg1_contact_force"),
        }
        nonzero_parts = []
        body_envs = 0
        for name, val in body_contact_parts.items():
            if val is not None:
                m = float(np.mean(val))
                if m > 1e-6:
                    nonzero_parts.append(f"{name}={m:.1f}")
                    body_envs = max(body_envs, int(np.sum(np.asarray(val).flatten() > 1e-6)))
        if nonzero_parts:
            print(f"  [contact] body: {'  '.join(nonzero_parts)}  envs={body_envs}")

        # 功率：命令 / 需求 / 施加 / 投影系数（env 均值）。这里读到的是**本拍**的值
        # （update_state 内，substep 已全部跑完），不受 apply_action 那一个控制步的滞后影响。
        _p_shaved = float(np.mean(self._wheel_power_scale < 0.999))
        print(
            f"  [power] cmd={float(np.mean(self._wheel_power_cmd)):6.1f}W  "
            f"demand={float(np.mean(self._wheel_power_demand)):6.1f}W  "
            f"applied={float(np.mean(self._wheel_power_actual)):6.1f}W  "
            f"k={float(np.mean(self._wheel_power_scale)):.3f}  "
            f"ratio={float(np.mean(self._wheel_power_ratio)):.3f}  "
            f"demand_ratio={float(np.mean(self._wheel_power_demand_ratio)):.3f}  "
            f"shaved={_p_shaved * 100:.0f}%"
        )

        _assist_done = getattr(self, "_h_assist_done", [])
        _assist_end_n = len(_assist_done)
        _assist_end_mean = float(np.mean(_assist_done)) if _assist_end_n else -1.0
        # 高度扫描里"机体后一格 / 前一格"那两点（y 取 0，x 取最接近 -0.2 / +0.2 的列）。
        # 正下方那点没有信息量：它的 xy 就是 base_xy，结果恒等于 base_h。
        _scan_xs = self._cfg.terrain_scan.measured_points_x
        _scan_ys = self._cfg.terrain_scan.measured_points_y
        _raw_scan, _raw_base_pos = raw_height_scan_obs(self, int(self._num_envs))
        _box_scan = self._surface_height_at_scan_points()

        def _scan_point(target_x: float):
            """返回 (坐标标签, box 口径高度, hfield 口径高度)，口径同 base_h（含 +0.141*up_z）。"""
            _xs_arr = np.asarray(_scan_xs, dtype=np.float64)
            _ys_arr = np.asarray(_scan_ys, dtype=np.float64)
            _i = int(np.argmin(np.abs(_xs_arr - target_x)))
            _j = int(np.argmin(np.abs(_ys_arr)))
            _idx = _i * len(_scan_ys) + _j
            _label = f"({_scan_xs[_i]:+.2f},{_scan_ys[_j]:+.2f})"
            _hip_off = float(np.mean(0.141 * upvector[:, 2]))
            _box_v = None
            _hfield_v = None
            if _box_scan is not None:
                _surf, _surf_base_pos = _box_scan
                _box_v = float(np.mean(_surf_base_pos[:, 2] - _surf[:, _idx]) + _hip_off)
            if (
                _raw_scan is not None
                and _raw_base_pos is not None
                and _raw_scan.shape[1] > _idx
            ):
                _hfield_v = float(
                    np.mean(_raw_base_pos[:, 2] - _raw_scan[:, _idx]) + _hip_off
                )
            return _label, _box_v, _hfield_v

        _back_label, _back_box, _back_hfield = _scan_point(-0.2)
        _front_label, _front_box, _front_hfield = _scan_point(0.2)
        if _back_box is None and _back_hfield is None:
            _mid_tag = "scan_back=n/a  "
        else:
            _mid_tag = f"scan_back={_back_label} box={_back_box:.3f} hfield={_back_hfield:.3f}  "
            if _front_box is not None:
                _mid_tag += f"scan_front={_front_label} box={_front_box:.3f}  "
            if _back_box is not None and _front_box is not None:
                # box/hfield 值是"基座离地高度"，越大地形越低。
                # 换成直观的地形高差：正 = 前面比后面高（要上台阶）。
                _mid_tag += f"Δ前-后={_back_box - _front_box:+.3f}  "
        _on_stair = np.asarray(
            info.get("on_stair_terrain", np.zeros(self._num_envs, dtype=bool)), dtype=bool
        )
        _delta = np.asarray(
            info.get("scan_back_above", np.zeros(self._num_envs)), dtype=np.float64
        ) - np.asarray(info.get("scan_front_above", np.zeros(self._num_envs)), dtype=np.float64)
        _tuck_min = float(getattr(self._cfg.reward_config, "stair_leg_tuck_min_step", 0.10))
        _fire = _on_stair & (_delta > _tuck_min)
        # Δmax 必须分开看：全局最大值会落在坡道/random_rough/地形块边界上，
        # 与台阶无关（台阶地形自身只有 5 个高度层，±0.2 m 两点的最大差只有一级）。
        _dmax_stair = float(_delta[_on_stair].max()) if _on_stair.any() else 0.0
        _mid_tag += (
            f"stair={int(_on_stair.sum())} fire={int(_fire.sum())} "
            f"Δmax={_dmax_stair:+.3f}(stair)/{float(_delta.max()):+.3f}(all)  "
        )
        print(f"  [h]    base_h={base_h_mean:.3f}(abs:{base_z_mean:.3f})  {_mid_tag}h={h_mean:.3f}/tg={h_tg_mean:.3f}  |  L0=({vmc_l0_l:.3f},{vmc_l0_r:.3f})  roll_tgt=({tgt_l:.3f},{tgt_r:.3f})  |  assist={int(np.sum(getattr(self, '_h_assist_timer', np.zeros(self._num_envs, dtype=np.int32)) > 0))}  assist_hit={int(getattr(self, '_h_assist_last_hit', 0))}/{int(getattr(self, '_h_assist_last_terrain', 0))}(S{int(getattr(self, '_h_assist_last_hit_stair', 0))}/L{int(getattr(self, '_h_assist_last_hit_slope', 0))})  assist_end={_assist_end_mean:.3f}(n={_assist_end_n})")
        print(f"  [joint] jpos=({float(np.rad2deg(np.mean(self._debug_joint_pos[:, 0]))):+.1f},{float(np.rad2deg(np.mean(self._debug_joint_pos[:, 1]))):+.1f},{float(np.rad2deg(np.mean(self._debug_joint_pos[:, 2]))):+.1f},{float(np.rad2deg(np.mean(self._debug_joint_pos[:, 3]))):+.1f})°  tgt=({np.rad2deg(pol_lf):+.1f},{np.rad2deg(pol_rf):+.1f},{np.rad2deg(pol_lr):+.1f},{np.rad2deg(pol_rr):+.1f})°")

        policy_lw_raw = float(np.mean(info["current_actions"][:, 4]))
        policy_rw_raw = float(np.mean(info["current_actions"][:, 5]))
        print(f"  [vel]  vx={vx_mean:+.3f}(tg:{vx_cmd_mean:+.3f})  |vx|={vx_abs:.3f}(tg:{vx_cmd_abs:.3f})  vz={vz_raw:+.3f}  w={angv_raw:+.3f}(tg:{angv_cmd_abs:.3f})  yaw_err={yaw_err_deg:+.1f}°")
        print(f"  [wheel] avg={wheel_v_raw * 0.06:+.3f}m/s  lw={lw_vel_raw * 0.06:+.3f}  rw={rw_vel_raw * 0.06:+.3f}  |  pol_lw={policy_lw_raw:+.1f}(v={policy_lw_raw * 0.06:+.2f})  pol_rw={policy_rw_raw:+.1f}(v={policy_rw_raw * 0.06:+.2f})  |  max={max(float(np.max(info['rw_vel'])), float(np.max(info['lw_vel']))) * 0.06:+.2f}  min={min(float(np.min(info['rw_vel'])), float(np.min(info['lw_vel']))) * 0.06:+.2f}")
        print(f"  [vmc]   θ_l={all_vmc_l:+.1f}°  θ_r={all_vmc_r:+.1f}°  φ₀=({vmc_phi0_l:.1f},{vmc_phi0_r:.1f})°  C=({vmc_l_x:+.3f},{vmc_l_z:+.3f})({vmc_r_x:+.3f},{vmc_r_z:+.3f})  θ̇_vel={swing_vel_raw:+.1f}°/s  step={int(self._episode_steps.mean())}")

        if fwd_mask.sum() > 0:
            fwd_policy_lw = float(np.mean(info['current_actions'][fwd_mask, 4]))
            fwd_policy_rw = float(np.mean(info['current_actions'][fwd_mask, 5]))
        else:
            fwd_policy_lw = policy_lw_raw
            fwd_policy_rw = policy_rw_raw
        if bwd_mask.sum() > 0:
            bwd_policy_lw = float(np.mean(info['current_actions'][bwd_mask, 4]))
            bwd_policy_rw = float(np.mean(info['current_actions'][bwd_mask, 5]))
        else:
            bwd_policy_lw = policy_lw_raw
            bwd_policy_rw = policy_rw_raw

        print(f"  [fwd]  cmd_vx={fwd_cmd_vx:+.2f}  vx={fwd_vx:+.2f}  wheel={fwd_wheel_avg:+.2f}(lw:{fwd_lw_v:+.2f}/rw:{fwd_rw_v:+.2f})  pol=({fwd_policy_lw:+.1f},{fwd_policy_rw:+.1f})  θ_l={fwd_vmc_l:+.1f}°  θ_r={fwd_vmc_r:+.1f}°")
        print(f"  [bwd]  cmd_vx={bwd_cmd_vx:+.2f}  vx={bwd_vx:+.2f}  wheel={bwd_wheel_avg:+.2f}(lw:{bwd_lw_v:+.2f}/rw:{bwd_rw_v:+.2f})  pol=({bwd_policy_lw:+.1f},{bwd_policy_rw:+.1f})  θ_l={bwd_vmc_l:+.1f}°  θ_r={bwd_vmc_r:+.1f}°")

        sigma_arr_debug = float(getattr(self._cfg.reward_config, "base_height_sigma", 0.05))
        sigma_mean = sigma_arr_debug
        height_err_mean = float(np.mean(np.abs(info.get("base_height_above_ground", np.zeros_like(commands[:, 3])) - commands[:, 3])))
        height_err_max = float(np.max(np.abs(info.get("base_height_above_ground", np.zeros_like(commands[:, 3])) - commands[:, 3])))
        print(f"  [h_rwd] sigma={sigma_mean:.4f}  err_mean={height_err_mean:.4f}  err_max={height_err_max:.4f}")

        wheel_z = info.get("wheel_world_z")
        if wheel_z is not None:
            wheel_z_mean = float(np.mean(wheel_z))
            wheel_z_min = float(np.min(wheel_z))
            lvl3 = int(np.sum(wheel_z > 0.35))
            lvl2 = int(np.sum((wheel_z > 0.18) & (wheel_z <= 0.35)))
            lvl1 = int(np.sum((wheel_z > 0.10) & (wheel_z <= 0.18)))
            lvl0 = int(np.sum(wheel_z <= 0.10))
            print(f"  [wheel_z] mean={wheel_z_mean:.3f} min={wheel_z_min:.3f}  L3={lvl3} L2={lvl2} L1={lvl1} L0={lvl0}")

        vmc_F_r = float(np.mean(self._vmc_F[:, 1]))
        vmc_F_l = float(np.mean(self._vmc_F[:, 0]))
        vmc_T_r = float(np.mean(self._vmc_T[:, 1]))
        vmc_T_l = float(np.mean(self._vmc_T[:, 0]))
        vmc_tau = self._vmc_torques
        vmc_tau_lf = float(np.mean(vmc_tau[:, 0]))
        vmc_tau_rf = float(np.mean(vmc_tau[:, 1]))
        vmc_tau_lr = float(np.mean(vmc_tau[:, 2]))
        vmc_tau_rr = float(np.mean(vmc_tau[:, 3]))
        print(f"  [torque] rms={float(np.sqrt(np.mean(np.sum(np.square(torques), axis=1)))):+.2f}  rw={float(np.mean(np.abs(torques[:, 5]))):+.2f}  lw={float(np.mean(np.abs(torques[:, 4]))):+.2f}  R_leg={float(np.mean(np.abs(torques[:, 1]))):+.2f}/{float(np.mean(np.abs(torques[:, 3]))):+.2f}  L_leg={float(np.mean(np.abs(torques[:, 0]))):+.2f}/{float(np.mean(np.abs(torques[:, 2]))):+.2f}")
        print(f"  [VMC]   F=({vmc_F_l:+.1f},{vmc_F_r:+.1f})N  T=({vmc_T_l:+.1f},{vmc_T_r:+.1f})N·m  τ_vmc=(LF:{vmc_tau_lf:+.2f},RF:{vmc_tau_rf:+.2f},LR:{vmc_tau_lr:+.2f},RR:{vmc_tau_rr:+.2f})N·m")
        # 窗口刚好在这一步清零时用快照，避免打出整行 0
        if self._term_window_steps == 0 and self._term_last_window is not None:
            (_tv, _tt, _thl, _tsw, _too, _tst, _ttr, _hv, _ht, _hhl, _hsw, _tw_raw) = self._term_last_window
            _tw = max(_tw_raw, 1)
        else:
            (_tv, _tt, _thl, _tsw, _too, _tst, _ttr, _hv, _ht, _hhl, _hsw) = (
                self._term_vertex, self._term_tilt, self._term_height_low, self._term_swing,
                self._term_oob, self._term_stair_timeout, self._term_trunc,
                self._hit_vertex, self._hit_tilt, self._hit_height_low, self._hit_swing,
            )
            _tw = max(self._term_window_steps, 1)
        print(f"  [term]  mode={'tilt_only' if self._term_loosened else 'full'}  rate={((_tv + _tt + _thl + _tsw) / _tw * 1000):.1f}/1k  touch={_hv / _tw * 1000:.0f}  tilt={_ht / _tw * 1000:.0f}  h_low={_hhl / _tw * 1000:.0f}  swing={_hsw / _tw * 1000:.0f}  body_contact_force={float(np.mean(base_body_contact_force)):.2f}({float(np.max(base_body_contact_force)):.2f})  base_h={base_h_mean:.3f}")
        # 摔倒之外的终止源：出界 / 台阶超时 / 截断。这三个不算"摔"，但都会压 Mean length。
        print(f"  [term2] fall={((_tv + _tt + _thl + _tsw) / _tw * 1000):.1f}/1k  "
              f"oob={_too / _tw * 1000:.1f}/1k  stair_to={_tst / _tw * 1000:.1f}/1k  "
              f"trunc={_ttr / _tw * 1000:.1f}/1k")
        print(f"  [info]  step={int(self._episode_steps.mean())}  total={self._total_steps}  cur={self._curriculum.scale:.2f}  vx_range=[{float(self._curriculum.cmd_vel_range[0, 0]):+.2f},{float(self._curriculum.cmd_vel_range[0, 1]):+.2f}]  yaw_range=[{float(self._curriculum.cmd_yaw_range[0]):+.2f},{float(self._curriculum.cmd_yaw_range[1]):+.2f}]  σ_ang={self._curriculum.tracking_sigma_ang:.2f}  σ_yaw={self._curriculum.tracking_sigma_yaw:.2f}"
              )
        # ── 课程诊断：命令范围升降次数 ──
        _promote_n, _demote_n = self._curriculum.pop_cmd_curriculum_stats()
        _vr = np.asarray(self._curriculum.cmd_vel_range)
        print(f"  [cmd_curriculum] promote={_promote_n} demote={_demote_n} (since last debug)  "
              f"vx_range 全体均值=[{float(_vr[:, 0].mean()):+.2f},{float(_vr[:, 1].mean()):+.2f}]  "
              f"最宽=[{float(_vr[:, 0].min()):+.2f},{float(_vr[:, 1].max()):+.2f}]")
        if bool(getattr(self._cfg.commands, "cmd_buckets_enabled", False)):
            _bc = np.bincount(np.asarray(self._cmd_bucket_env, dtype=np.int64), minlength=3)
            _cm = getattr(self, "_last_commands", None)
            _dash_vx = ""
            if _cm is not None and _bc[1] > 0:
                _dash_vx = f"  dash|vx|均值={np.abs(_cm[self._cmd_bucket_env == 1, 0]).mean():.2f}"
            print(f"  [cmd_buckets] normal={_bc[0]} dash={_bc[1]} spin={_bc[2]}  "
                  f"(占比 {_bc[0]/max(_bc.sum(),1):.0%}/{_bc[1]/max(_bc.sum(),1):.0%}/{_bc[2]/max(_bc.sum(),1):.0%}){_dash_vx}")
        _diag = getattr(self._curriculum, "_last_cmd_diag", None)
        if _diag is not None and _diag["mean_tracking"].size > 0:
            _mt = _diag["mean_tracking"]
            _pr = _diag["participates"]
            print(f"  [cmd_tracking] n={_mt.size}  mean_tracking: "
                  f"p10={np.percentile(_mt, 10):.2f} p50={np.percentile(_mt, 50):.2f} p90={np.percentile(_mt, 90):.2f}  "
                  f"bad(<0.4)={float((_mt < 0.4).mean()) * 100:.0f}%  good(>0.7)={float((_mt > 0.7).mean()) * 100:.0f}%  "
                  f"参与={int(_pr.sum())}/{_mt.size}  cmd|vx|均值={float(_diag['cmd_speed_mean'].mean()):.2f}")
        # ── 课程诊断：每种地形上的等级分布与升降（净变化，同段内升降相抵会漏计）──
        # BaseSpawnManager（无地形课程）没有 enabled / levels，只有
        # TerrainSpawnManager 才有，所以这里必须用 getattr 兜底。
        if getattr(self._spawn, "enabled", False):
            _types = np.asarray(self._spawn.get_terrain_type_for(np.arange(self._num_envs)))
            _lv = np.asarray(self._spawn.levels)
            _prev = getattr(self, "_terrain_lv_prev", None)
            if _prev is None or _prev.shape != _lv.shape:
                _d = np.zeros_like(_lv)
            else:
                _d = _lv - _prev
            self._terrain_lv_prev = _lv.copy()
            # 每种地形的速度范围：课程名义 → 地形夹紧后 → 本步实际采样
            _vr_env = np.asarray(self._curriculum.cmd_vel_range_env)
            _t_lo, _t_hi, _t_frac = get_terrain_cmdvx_limits(_types.tolist())
            _eff_lo = np.maximum(_vr_env[:, 0], _t_lo)
            _eff_hi = np.minimum(_vr_env[:, 1], _t_hi)
            # 地形不限速时 _t_hi / _t_lo 是 inf，打印时回落到课程边界（真正生效的那个）
            _eff_hi_show = np.where(np.isfinite(_eff_hi), _eff_hi, _vr_env[:, 1])
            # 台阶偏置：|vx| 的抬升下限（0 = 该地形不偏置）
            _eff_lo_show = np.where(np.isfinite(_eff_lo), _eff_lo, _vr_env[:, 0])
            _vx_floor = _t_frac * np.maximum(np.abs(_eff_lo_show), np.abs(_eff_hi_show))
            _cmd_vx = np.asarray(commands[:, 0], dtype=self._np_dtype)
            _act_vx = np.asarray(local_linvel[:, 0], dtype=self._np_dtype)
            _sig = float(self._curriculum.tracking_sigma_lin)
            _trk = np.exp(-np.square(_cmd_vx - _act_vx) / _sig)
            _parts = []
            for _t in sorted(set(_types.tolist())):
                _m = _types == _t
                _bias = (
                    f"  离0≥{float(_vx_floor[_m].mean()):.2f}"
                    if float(_t_frac[_m].mean()) > 0.0
                    else ""
                )
                _parts.append(
                    f"{_t:16s} n={int(_m.sum()):4d}  等级{float(_lv[_m].mean()):.1f}/{int(_lv[_m].max())}"
                    f"  升{int((_d[_m] > 0).sum()):3d}降{int((_d[_m] < 0).sum()):3d}"
                    f"  范围±{float(_eff_hi_show[_m].mean()):.2f}"
                    f"{_bias}"
                    f"  命令{float(np.abs(_cmd_vx[_m]).mean()):.2f}"
                    f"  实跑{float(np.abs(_act_vx[_m]).mean()):.2f}"
                    f"  跟踪{float(_trk[_m].mean()) * 100:.0f}%"
                )
            print("  [terrain] " + "  ".join(_parts))
            # ── 台阶攀爬事件统计（本窗口增量 + 当前在判定的 env 数）──
            # 累计值在 _stair_stat_* 里，这里减上一次打印的快照，得到窗口增量，
            # 这样每个 debug 周期都能看出「这一段时间发生了什么」。
            _ent = int(getattr(self, "_stair_stat_entered", 0))
            _ok = int(getattr(self, "_stair_stat_success", 0))
            _bk = int(getattr(self, "_stair_stat_retreat", 0))
            _to = int(getattr(self, "_stair_stat_timeout", 0))
            _dr = int(getattr(self, "_stair_stat_dropped", 0))
            _prev = getattr(self, "_stair_stat_prev", (0, 0, 0, 0, 0))
            _d_ent, _d_ok, _d_bk, _d_to, _d_dr = (
                _ent - _prev[0], _ok - _prev[1], _bk - _prev[2], _to - _prev[3], _dr - _prev[4]
            )
            self._stair_stat_prev = (_ent, _ok, _bk, _to, _dr)
            _active = int(np.count_nonzero(getattr(self, "_stair_active", np.zeros(0, dtype=bool))))
            _rate = f"{_d_ok / _d_ent * 100:.0f}%" if _d_ent > 0 else "—"
            print(
                f"  [climb] 判定中{_active:4d}  窗口 进入{_d_ent:4d} 成功{_d_ok:4d}"
                f" 退开{_d_bk:4d} 超时{_d_to:4d} 丢弃{_d_dr:4d}  成功率{_rate}"
                f"  累计 进入{_ent} 成功{_ok} 退开{_bk} 超时{_to} 丢弃{_dr}"
            )
            # ── 成功判据分解：为什么判定中的 env 拿不到成功 ──
            # 成功 = back ≤ front0+tol 且 base_z−base_z0 ≥ rise_frac·d0，两条同时满足并保持。
            # 这里对「当前在判定中」的 env 逐条统计，直接指出卡在哪一条。
            # d0 是进入时刻冻结的前后高差；它在嵌套台阶上会被跨多级污染，
            # 把 rise 需求抬到不可达的高度（例如 d0=0.72 → 需抬 21 cm）。
            _act_mask = np.asarray(getattr(self, "_stair_active", np.zeros(0, dtype=bool)), dtype=bool)
            if _act_mask.any():
                _ii = np.where(_act_mask)[0]
                _rc = self._cfg.reward_config
                _tol = float(getattr(_rc, "stair_climb_tol", 0.02))
                _rf = float(getattr(_rc, "stair_climb_rise_frac", 0.30))
                _dtype = self._np_dtype
                _bz = np.asarray(info.get("base_z", np.zeros(self._num_envs)), dtype=_dtype)[_ii]
                _bk_now = np.asarray(
                    info.get("scan_back_above", np.zeros(self._num_envs)), dtype=_dtype
                )[_ii]
                _d0 = np.clip(
                    self._stair_back0[_ii] - self._stair_front0[_ii],
                    0.0,
                    float(getattr(_rc, "stair_climb_max_step", 0.25)),
                )
                _rise = _bz - self._stair_base_z0[_ii]
                _need = _rf * _d0
                _back_ok = _bk_now <= (self._stair_front0[_ii] + _tol)
                _rise_ok = _rise >= _need
                print(
                    f"  [climb2] n={_ii.size:4d}  d0中位={float(np.median(_d0)):.3f}"
                    f" 最大={float(_d0.max()):.3f}  {_rf:.2f}·d0={float(np.mean(_need)):.3f}"
                    f"  | 已抬{float(np.mean(_rise)):.3f}"
                    f"  后点达标{int(_back_ok.sum()):4d}  抬升达标{int(_rise_ok.sum()):4d}"
                    f"  两者{int((_back_ok & _rise_ok).sum()):4d}"
                    f"  仅差抬升{int((_back_ok & ~_rise_ok).sum()):4d}"
                    f"  仅差后点{int((~_back_ok & _rise_ok).sum()):4d}"
                )
        # ── 力矩饱和诊断（实机电机打限幅 / 电池欠压的对策验收指标）──
        _lim = getattr(self, "_tau_limit", None)
        if _lim is not None:
            _bias, _half = _lim
            _tau = np.asarray(info.get("torques", ()), dtype=self._np_dtype)
            if _tau.ndim == 2 and _tau.shape[1] == _bias.shape[0]:
                _ratio = np.abs(_tau - _bias) / np.maximum(_half, 1e-6)
                _sat = float((_ratio >= 0.99).any(axis=1).mean()) * 100.0
                _per = "/".join(f"{float(v):.2f}" for v in _ratio.mean(axis=0))
                print(f"  [tau] 饱和率(任意关节≥99%)={_sat:.1f}%  各关节均值={_per}")
        if hasattr(self, '_update_state_timings'):
            t = self._update_state_timings
            b = info.get('timing', {})
            print(f"  [timing] total={t['total']:.1f}ms  sensor={t['sensor_read']:.1f}  yaw={t['yaw_update']:.1f}  term={t['detect_term']:.1f}  kin={t['kinematics']:.1f}  info={t['populate_info']:.1f}  reward={t['compute_reward']:.1f}  obs={t['compute_obs']:.1f}")
            # ── solver 诊断 ──
            _nc_mn, _nc_mx, _ne_mn, _ne_mx, _ni_mn, _ni_mx = -1.0, -1, -1.0, -1, -1.0, -1
            _st_mn, _st_mx = -1.0, -1.0
            _sl_us, _sl_bh, _sl_nc, _sl_ne = -1.0, -1.0, -1, -1
            try:
                from unilab.base.backend.mujoco.backend import _sample_solver_stats as _jvf_sss
                _stats = _jvf_sss(self._backend.model, self._backend._physics_state,
                                  self._backend.num_envs, n_sample=32,
                                  ctrl=self._backend.last_ctrl)
                if _stats:
                    (_nc_mn, _nc_mx, _ne_mn, _ne_mx, _ni_mn, _ni_mx,
                     _st_mn, _st_mx, _sl_us, _sl_bh, _sl_nc, _sl_ne) = _stats
            except Exception:
                pass
            print(f"  [step]   backend: physics={b.get('backend_physics_ms',0):.1f}ms"
                  f"  cpu/w={b.get('backend_pool_cpu_ratio',0):.2f}"
                  f"  ss={b.get('backend_pool_substeps','-')}"
                  f"  ncon={_nc_mx}/{_nc_mn:.0f}  nefc={_ne_mx}/{_ne_mn:.0f}"
                  f"  niter={_ni_mx}/{_ni_mn:.0f}  mj_step_us={_st_mx:.0f}/{_st_mn:.0f}"
                  f"  slow={_sl_us:.0f}us@bh={_sl_bh:.3f}(ncon{_sl_nc}/nefc{_sl_ne})"
                  f"  set_ctrl={b.get('backend_set_ctrl_ms',0):.1f}  refresh={b.get('backend_refresh_cache_ms',0):.1f}  apply_action={b.get('apply_action_ms',0):.1f}  reset_done={b.get('reset_done_ms',0):.1f}  env_step_total={b.get('env_step_total_ms',0):.1f}ms")
            if hasattr(self, '_obs_timings'):
                o = self._obs_timings
                print(f"  [obs breakdown] actor={o['actor_norm']:.1f}  critic_prep={o['critic_prep']:.1f}  height_scan={o['height_scan']:.1f}  fifo={o['fifo']:.1f}")


registry.register_env("BalanceInfantryJoystickPower", BalanceInfantryJoystickPowerEnv, sim_backend="motrix")