#!/usr/bin/env python
"""自动搜索自动跳跃参数: 台阶地形随机出生 → 扫阈值 → 统计"跳上台阶"成功率.

为什么不复用 viewer 脚本的那套键盘流程
--------------------------------------
判定"成功上台阶"必须同时知道: 触发时距障碍多远、滞空多高、最后落在第几级台阶。
viewer 只打印不判定, 所以这里单独跑一个 headless 批量循环, 但**观测构造、策略加载、
动作延迟、力矩换算全部从 test_quantized_mix 导入**, 保证与手动测试完全同源,
不存在"搜索时用一套控制、部署时用另一套"的风险。

两种失败必须分开统计
--------------------
* 没触发: 射线在触发窗口外看到障碍之前就撞上了 —— 阈值/射线高度问题
* 触发了没上去: 起跳时机或跳跃质量不够 —— 策略/时序问题
把两者混成一个"成功率"会看不出该调哪个参数, 所以表里单列 "触发%".

射线高度可以在运行时改
----------------------
`base_height_rangefinder` 挂在 site `base_rangefinder_site`(XML 里 pos="0.30 0 0",
zaxis=+x, 即机体前方 0.30 m、base 高度处水平前打)。MuJoCo 允许直接改
`model.site_pos[site, 2]`, 所以 --rf_z_list 可以扫"射线相对 base 的高度偏移",
不需要改 XML 就能回答"要不要把雷达挪低"。

用法
----
    # 只扫阈值(射线保持 XML 原样), 20 次/trial, 结果写 CSV
    python quantize/search_jump_threshold.py \
        --model logs/.../model_5300.pt \
        --jump_model logs/.../BalanceInfantryJumpvf/.../model_7400.pt \
        --trials 20 --csv /tmp/jump_search.csv

    # 阈值 × 射线高度 二维扫描(回答"雷达要不要挪低")
    python quantize/search_jump_threshold.py ... --rf_z_list 0,-0.10,-0.20,-0.30

    # 粗扫后自动在最优值附近细扫
    python quantize/search_jump_threshold.py ... --refine
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from collections import deque

import mujoco
import numpy as np
import torch

import test_quantized_mix as tqm


# ═══════════════════════════════════════════════════════════════
# scene_step.xml 几何（台阶沿 +x 上升）
#   floor 平面 z=0
#   step1: box half=(2.5,2.5,0.025)  pos=(6,0,0.025) → x∈[3.5,8.5] 顶面 z=0.05
#   step2: box half=(1.75,1.75,0.075) pos=(6,0,0.125) → x∈[4.25,7.75] 顶面 z=0.20
#   step3: box half=(1.0,1.0,0.11)   pos=(6,0,0.31)   → x∈[5.0,7.0]   顶面 z=0.42
# ═══════════════════════════════════════════════════════════════
STEP_TOPS = (0.0, 0.05, 0.20, 0.42)      # 下标 = 台阶等级（0 = 地面）
STEP_X_RANGE = {1: (3.5, 8.5), 2: (4.25, 7.75), 3: (5.0, 7.0)}
STEP_Y_HALF = {1: 2.5, 2: 1.75, 3: 1.0}
LEVEL_TOL = 0.035                        # 轮底高度与台阶顶面的匹配容差 (m)
WHEEL_RADIUS = 0.0611                      # 与 test_quantized_mix 一致


def level_from_air(air: float, x: float, y: float) -> int:
    """按"轮底离地高度 + 落点 xy"反推站在第几级台阶; -1 = 对不上任何一级。"""
    best, best_err = -1, 1e9
    for lvl, top in enumerate(STEP_TOPS):
        err = abs(air - top)
        if err > LEVEL_TOL:
            continue
        if lvl == 0:
            # 地面: 只要不在任何台阶的水平范围内
            inside = any(
                STEP_X_RANGE[k][0] <= x <= STEP_X_RANGE[k][1] and abs(y) <= STEP_Y_HALF[k]
                for k in STEP_X_RANGE
            )
            if inside:
                continue
        else:
            lo, hi = STEP_X_RANGE[lvl]
            if not (lo <= x <= hi and abs(y) <= STEP_Y_HALF[lvl]):
                continue
        if err < best_err:
            best, best_err = lvl, err
    return best


def level_from_contacts(model, data) -> int:
    """按最终接触的 geom 名判定站在第几级台阶：step1/step2/step3 → 1/2/3, floor → 0。

    比"轮底离地高度去凑台阶顶面"稳：轮子压在台阶棱边上时高度是中间值，
    高度法会判成 -1，而接触法能给出"确实踩在 step2 上"。"""
    lvl = -1
    for i in range(int(data.ncon)):
        c = data.contact[i]
        for g in (int(c.geom1), int(c.geom2)):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if name.startswith("step"):
                try:
                    lvl = max(lvl, int(name[-1]))
                except ValueError:
                    pass
            elif name == "floor":
                lvl = max(lvl, 0)
    return lvl


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """二项比例 Wilson 置信区间（小样本比正态近似稳）。"""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - r) / d), min(1.0, (c + r) / d)


# ═══════════════════════════════════════════════════════════════
# 控制栈（与 test_quantized_mix.main() 内的 controller 同源）
# ═══════════════════════════════════════════════════════════════
class PolicyStack:
    def __init__(self, walk_path: str, jump_path: str | None, device: torch.device,
                 action_smooth: float = 0.0, obs_noise_level: float = 0.0,
                 obs_noise_seed: int | None = None) -> None:
        self.device = device
        self.mode = tqm.detect_control_mode(walk_path)
        self.action_smooth = float(action_smooth)
        self.obs_noise_level = float(obs_noise_level)
        self.obs_rng = np.random.default_rng(obs_noise_seed)

        tqm.warn_if_trained_params_mismatch(walk_path)
        ckpt = torch.load(walk_path, map_location=device, weights_only=False)
        tqm._apply_ckpt_dims(ckpt)
        self.walk_inf, self.walk_norm = tqm.load_quantized_model(walk_path, device, ckpt=ckpt)

        self.jump_inf, self.jump_norm = None, None
        if jump_path is not None:
            jckpt = torch.load(jump_path, map_location=device, weights_only=False)
            self.jump_inf, self.jump_norm = tqm.load_quantized_model(jump_path, device, ckpt=jckpt)

    def reset(self) -> None:
        self.obs_hist = deque(maxlen=tqm.OBS_HISTORY_LENGTH)
        self.jump_hist = deque(maxlen=tqm.OBS_HISTORY_LENGTH)
        self.active = "walk"
        self.last_actions = np.zeros(6, dtype=np.float32)
        self.filtered = np.zeros(6, dtype=np.float64)
        self.fifo = np.zeros((tqm.ACTION_DELAY + 1, 6), dtype=np.float64)

    def step(self, model, data, q: np.ndarray, qvel: np.ndarray, *,
             cmd_vel: float, cmd_yaw_rate: float, cmd_height: float,
             yaw_error: float, default_dof_pos: np.ndarray, cmd_jump: float,
             pitch: float) -> tuple[np.ndarray, float]:
        """返回 (力矩 tau[6], pred_vx)。"""
        obs = tqm.build_observation(
            model, data, q, qvel, self.last_actions,
            cmd_vel, cmd_yaw_rate, cmd_height, yaw_error, default_dof_pos, cmd_jump,
        )
        if self.obs_noise_level > 0.0:
            obs = tqm.deploy_obs.add_observation_noise(
                obs, self.obs_noise_level, rng=self.obs_rng,
            )

        want = "jump" if (self.jump_inf is not None and cmd_jump > 0.5) else "walk"
        if want != self.active:
            (self.jump_hist if want == "jump" else self.obs_hist).clear()
            self.active = want
        inf = self.jump_inf if self.active == "jump" else self.walk_inf
        norm = self.jump_norm if self.active == "jump" else self.walk_norm
        hist = self.jump_hist if self.active == "jump" else self.obs_hist

        hist.append(obs)
        if len(hist) == tqm.OBS_HISTORY_LENGTH:
            obs_hist = np.concatenate(list(hist)).astype(np.float32)
        else:
            obs_hist = np.tile(obs, tqm.OBS_HISTORY_LENGTH).astype(np.float32)

        oh_n, o_n = tqm.normalize_obs(obs_hist, obs, norm, self.device)
        with torch.no_grad():
            raw_action, latent = inf(oh_n, o_n)
        raw_action = raw_action.cpu().numpy()[0]
        pred_vx = float(latent[0, 0].cpu().numpy())

        raw_action[tqm.LEG_CLIP_INDICES] = np.clip(
            raw_action[tqm.LEG_CLIP_INDICES], -tqm.LEG_CLIP, tqm.LEG_CLIP)
        raw_action[tqm.WHEEL_CLIP_INDICES] = np.clip(
            raw_action[tqm.WHEEL_CLIP_INDICES], -tqm.WHEEL_CLIP, tqm.WHEEL_CLIP)

        smooth = self.action_smooth
        self.filtered = (1 - smooth) * raw_action + smooth * self.filtered
        self.last_actions = self.filtered.copy()

        self.fifo[1:] = self.fifo[:-1]
        self.fifo[0] = self.filtered.copy()
        delayed = self.fifo[tqm.ACTION_DELAY].copy()

        if self.mode == "vmc":
            tau = tqm.vmc_action_to_torque(delayed, q, qvel, pitch, default_dof_pos)
        else:
            vmc = tqm.compute_vmc_feedforward(q, pitch, default_dof_pos)
            tau = tqm.raw_action_to_torque(delayed, q, qvel, default_dof_pos, vmc)
        tau[:4] = np.clip(tau[:4], -40.0, 40.0)
        return tau, pred_vx


# ═══════════════════════════════════════════════════════════════
# 单次试验
# ═══════════════════════════════════════════════════════════════
def run_trial(*, model, data, ctx: dict, stack: PolicyStack, dist: float,
              vx: float, cmd_height: float, cooldown: float, hold: float,
              spawn_x: float | None, yaw_range: tuple[float, float], y_jitter: float,
              settle_time: float, max_time: float, post_land: float,
              target_step: int, jump_enable: bool, rng: np.random.Generator,
              give_up_dist: float = 1.5, give_up_time: float = 6.0) -> dict:
    key_id = ctx["key_id"]
    joint_qpos = ctx["joint_qpos"]
    joint_dofadr = ctx["joint_dofadr"]
    act_ids = ctx["act_ids"]
    wheel_ids = ctx["wheel_body_ids"]
    rf_adr = ctx["rf_adr"]

    # ── 重置到 keyframe：出生点保持场景原样，只随机朝向 ──
    mujoco.mj_resetDataKeyframe(model, data, key_id)
    if spawn_x is not None:
        data.qpos[0] = float(spawn_x)
    if y_jitter > 0:
        data.qpos[1] = float(rng.uniform(-y_jitter, y_jitter))
    x0 = float(data.qpos[0])
    y0 = float(data.qpos[1])
    yaw0 = float(np.deg2rad(rng.uniform(*yaw_range)))
    data.qpos[3:7] = [math.cos(yaw0 / 2), 0.0, 0.0, math.sin(yaw0 / 2)]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    default_dof_pos = np.array([data.qpos[joint_qpos[i]] for i in range(4)], dtype=np.float32)
    stack.reset()

    dt = float(model.opt.timestep)
    ctrl_steps = int(tqm.CTRL_STEPS)

    # 计时器（秒）
    jump_timer = 0.0
    cd_timer = 0.0
    cmd_jump = 0.0
    target_yaw = yaw0

    triggered = 0
    gave_up = False
    trig_dists: list[float] = []
    flown = False
    max_air = 0.0
    t_sim = 0.0
    t_land = None
    step_i = 0

    while t_sim < (settle_time + max_time):
        approaching = t_sim >= settle_time
        cmd_vx = vx if approaching else 0.0

        q = np.array([data.qpos[i] for i in joint_qpos])
        qvel = np.array([data.qvel[joint_dofadr[i]] for i in range(6)])
        qw, qx, qy, qz = data.qpos[3:7]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qx * qz - qw * qy))))
        yaw_error = math.atan2(math.sin(target_yaw - yaw), math.cos(target_yaw - yaw))

        is_ctrl = (step_i % ctrl_steps == 0)
        if is_ctrl:
            tau, _ = stack.step(
                model, data, q, qvel,
                cmd_vel=cmd_vx, cmd_yaw_rate=0.0, cmd_height=cmd_height,
                yaw_error=yaw_error, default_dof_pos=default_dof_pos,
                cmd_jump=cmd_jump, pitch=pitch,
            )
            for i in range(6):
                data.ctrl[act_ids[i]] = tau[i]

        mujoco.mj_step(model, data)
        step_i += 1
        t_sim += dt

        # ── 状态量（只在前进阶段统计：开局从 keyframe 高度落地的过程不算跳跃）──
        if approaching:
            if wheel_ids:
                wz = min(float(data.xpos[b, 2]) for b in wheel_ids)
                air = wz - WHEEL_RADIUS
            else:
                air = 0.0
            max_air = max(max_air, air)
            if air > 0.05:
                flown = True
            if flown and t_land is None and air < 0.01:
                t_land = t_sim

        # ── 自动跳跃扫描（与 test_quantized_mix 同一判据）──
        if jump_enable and rf_adr is not None and approaching:
            rf = float(data.sensordata[rf_adr])
            cd_timer = max(0.0, cd_timer - dt)
            if jump_timer > 0.0:
                jump_timer -= dt
                if jump_timer <= 0.0:
                    jump_timer = 0.0
                    cmd_jump = 0.0
            elif cd_timer <= 0.0 and 0.0 < rf < dist:
                cmd_jump = 1.0
                jump_timer = hold
                cd_timer = cooldown
                triggered += 1
                trig_dists.append(rf)

        # 落地之后再跑 post_land 秒就收工
        if t_land is not None and (t_sim - t_land) >= post_land:
            break

        # 朝向随机后可能一路背对台阶：跑够 give_up_time 还没靠近就判定本轮无效，
        # 否则每组要白跑满 max_time（随机方向下这一步能省一半以上时间）。
        if give_up_time > 0.0 and approaching and (t_sim - settle_time) > give_up_time:
            _wx, _wy = float(data.qpos[0]), float(data.qpos[1])
            if abs(_wy) > 3.2 or (_wx - x0) < -give_up_dist:
                gave_up = True
                break

    # ── 结果判定 ──
    fx, fy, fz = float(data.qpos[0]), float(data.qpos[1]), float(data.qpos[2])
    qw, qx, qy, qz = data.qpos[3:7]
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qx * qz - qw * qy))))
    roll = math.asin(max(-1.0, min(1.0, -2.0 * (qy * qz + qw * qx))))
    if wheel_ids:
        wz = min(float(data.xpos[b, 2]) for b in wheel_ids)
        air_end = wz - WHEEL_RADIUS
    else:
        air_end = 0.0
    level = level_from_contacts(model, data)
    if level < 0:
        level = level_from_air(air_end, fx, fy)
    # 站在台阶上时轮底本来就高于地面（5/20/42cm），所以"落地"不能用 air<0.02 判，
    # 而是"与 floor/step 有接触"= level>=0；低于 0 说明还在空中或正在翻。
    settled = bool(level >= 0)
    fallen = bool(fz < 0.20 or abs(math.degrees(pitch)) > 60 or abs(math.degrees(roll)) > 60)

    return {
        "x0": x0, "y0": y0, "yaw0": math.degrees(yaw0),
        "triggered": triggered,
        "trig_dist": float(np.mean(trig_dists)) if trig_dists else float("nan"),
        "flown": flown,
        "max_air": max_air,
        "t_land": t_land if t_land is not None else float("nan"),
        "end_x": fx, "end_y": fy, "end_z": fz, "end_air": air_end,
        "level": level,
        "fallen": fallen,
        "settled": settled,
        "gave_up": gave_up,
        "success": bool(level >= target_step and settled and not fallen and not gave_up),
    }


# ═══════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════
def main() -> None:
    p = argparse.ArgumentParser(description="自动搜索自动跳跃阈值（台阶地形随机出生）")
    p.add_argument("--model", required=True, help="行走策略 checkpoint")
    p.add_argument("--jump_model", default=None, help="跳跃策略 checkpoint（cmd_jump=1 时切换）")
    p.add_argument("--scene", default="step", help="场景 (默认 step)")
    p.add_argument("--trials", type=int, default=20, help="每组参数的试验次数 (默认 20)")
    p.add_argument("--dist_list", default=None,
                   help="阈值列表, 逗号分隔; 不给则用 --dist_min/--dist_max/--dist_step")
    p.add_argument("--dist_min", type=float, default=0.10)
    p.add_argument("--dist_max", type=float, default=0.50)
    p.add_argument("--dist_step", type=float, default=0.05)
    p.add_argument("--rf_z_list", default="0.0",
                   help="射线相对 base 的高度偏移列表(米, 0=XML 原值); 逗号分隔")
    p.add_argument("--vx_list", default="0.4", help="前进速度命令列表 m/s, 逗号分隔")
    p.add_argument("--target_step", type=int, default=2, choices=(1, 2, 3),
                   help="成功判定: 最终站在第几级及以上 (默认 2, 20cm 那一级)")
    p.add_argument("--cooldown", type=float, default=1.5, help="触发冷却 s")
    p.add_argument("--hold", type=float, default=float(tqm.JUMP_HOLD_SEC), help="cmd_jump 保持 s")
    p.add_argument("--cmd_height", type=float, default=0.2594)
    p.add_argument("--spawn_x", type=float, default=None,
                   help="出生 x 覆盖（默认 None = 保持场景 keyframe 原位）")
    p.add_argument("--y_jitter", type=float, default=0.0, help="出生 y 随机幅度 m（默认 0=原位）")
    p.add_argument("--yaw_range", default="-180,180",
                   help="出生朝向随机范围 deg, MIN,MAX（默认 -180,180=全向随机）。"
                        "台阶1 前立面在 x=3.5、y∈±2.5，从原点出发只有 |yaw|≲35° 能正面撞上台阶")
    p.add_argument("--settle_time", type=float, default=0.8, help="开局站立稳定时长 s")
    p.add_argument("--max_time", type=float, default=25.0,
                   help="前进阶段最长时长 s（默认 25: 从原点走到台阶约 3.5m）")
    p.add_argument("--post_land", type=float, default=1.0, help="落地后继续观察时长 s")
    p.add_argument("--give_up_dist", type=float, default=1.5,
                   help="背对台阶走出该距离就提前收工 (m)")
    p.add_argument("--give_up_time", type=float, default=6.0,
                   help="至少跑这么久才允许提前收工 (s), 0=不提前收工")
    p.add_argument("--action_smooth", type=float, default=0.0)
    p.add_argument("--obs_noise_level", type=float, default=0.0,
                   help="观测噪声倍率 (0=关闭, 搜索时建议 0 降方差)")
    p.add_argument("--no_jump", action="store_true", help="不发自动跳跃(基线: 只靠行走能否上去)")
    p.add_argument("--refine", action="store_true", help="粗扫后在最优点附近细扫一轮")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--csv", default=None, help="把每组结果写到 CSV")
    p.add_argument("--verbose", action="store_true", help="每次试验打一行")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)

    scene_dir = os.path.join(tqm._SCRIPT_DIR, "..", "..", "..", "..",
                             "assets", "robots", "balance_infantryv1")
    scene_map = {
        "step": os.path.join(scene_dir, "scene_step.xml"),
        "flat": os.path.join(scene_dir, "scene_flat.xml"),
        "rmuc": os.path.join(scene_dir, "scene_rmuc.xml"),
        "rough": os.path.join(scene_dir, "scene_rough.xml"),
    }
    scene_path = scene_map.get(args.scene, scene_map["step"])
    print(f"场景: {scene_path}")
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)

    joint_names = [
        "left_front_joint", "right_front_joint", "left_rear_joint", "right_rear_joint",
        "left_wheel_joint", "right_wheel_joint",
    ]
    joint_qpos = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                  for n in joint_names]
    joint_dofadr = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                    for n in joint_names]
    act_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n + "_actuator")
               for n in joint_names]
    wheel_ids = [b for b in (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wheel_link"),
                             mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wheel_link"))
                 if b >= 0]

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
    if key_id < 0:
        raise SystemExit("[ERROR] 场景里没有 keyframe 'home'，无法保证与测试脚本同姿态起步")

    rf_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "base_height_rangefinder")
    rf_adr = int(model.sensor_adr[rf_sid]) if rf_sid >= 0 else None
    rf_site = (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "base_rangefinder_site")
               if rf_sid >= 0 else -1)
    if rf_site >= 0:
        print(f"射线 site 原始相对位置 = {np.round(model.site_pos[rf_site], 3).tolist()}")

    def _resolve(path: str | None) -> str | None:
        """相对路径先按 cwd 解析，再按 quantize/.. 解析（与 test_quantized_mix 一致）。"""
        if path is None or os.path.isabs(path):
            return path
        for base in (os.getcwd(), tqm._SCRIPT_DIR, tqm._PARENT_DIR):
            cand = os.path.join(base, path)
            if os.path.isfile(cand):
                return cand
        return path

    walk_path = _resolve(args.model)
    jump_path = _resolve(args.jump_model)

    stack = PolicyStack(
        walk_path, jump_path, device,
        action_smooth=args.action_smooth,
        obs_noise_level=args.obs_noise_level,
        obs_noise_seed=args.seed,
    )
    print(f"控制模式: {stack.mode.upper()}   跳跃策略: {'有' if stack.jump_inf else '无'}")

    ctx = {
        "key_id": key_id, "joint_qpos": joint_qpos, "joint_dofadr": joint_dofadr,
        "act_ids": act_ids, "wheel_body_ids": wheel_ids, "rf_adr": rf_adr,
    }

    dists = ([float(x) for x in args.dist_list.split(",")] if args.dist_list
             else [round(float(d), 3) for d in np.arange(args.dist_min,
                                                         args.dist_max + 1e-9, args.dist_step)])
    rf_zs = [float(x) for x in args.rf_z_list.split(",")]
    vxs = [float(x) for x in args.vx_list.split(",")]
    yaw_range = tuple(float(x) for x in args.yaw_range.split(","))
    spawn_x = None if args.spawn_x is None else float(args.spawn_x)

    rows: list[dict] = []

    def sweep(dist_list: list[float], rf_z_list: list[float], vx_list: list[float],
              trials: int, tag: str) -> None:
        total = len(dist_list) * len(rf_z_list) * len(vx_list) * trials
        done = 0
        t0 = time.time()
        for rf_z in rf_z_list:
            if rf_site >= 0:
                model.site_pos[rf_site, 2] = rf_z
                mujoco.mj_forward(model, data)
            for vx in vx_list:
                for dist in dist_list:
                    recs = []
                    for _ in range(trials):
                        rec = run_trial(
                            model=model, data=data, ctx=ctx, stack=stack,
                            dist=dist, vx=vx, cmd_height=args.cmd_height,
                            cooldown=args.cooldown, hold=args.hold,
                            spawn_x=spawn_x, yaw_range=yaw_range,
                            y_jitter=args.y_jitter, settle_time=args.settle_time,
                            max_time=args.max_time, post_land=args.post_land,
                            target_step=args.target_step,
                            jump_enable=not args.no_jump, rng=rng,
                            give_up_dist=args.give_up_dist,
                            give_up_time=args.give_up_time,
                        )
                        recs.append(rec)
                        done += 1
                        if args.verbose:
                            print(f"    [{'success' if rec['success'] else 'fail   '}] "
                                  f"x0={rec['x0']:+.2f} yaw={rec['yaw0']:+.1f}° "
                                  f"触发{rec['triggered']}次 落点x={rec['end_x']:.2f} "
                                  f"轮底={rec['end_air']:+.3f} 等级={rec['level']} "
                                  f"滞空最高={rec['max_air']:.3f} 落地={rec['settled']} "
                                  f"摔倒={rec['fallen']}")
                    n = len(recs)
                    trig = sum(1 for r in recs if r["triggered"] > 0)
                    succ = sum(1 for r in recs if r["success"])
                    lo, hi = wilson(succ, n)
                    td = [r["trig_dist"] for r in recs if not math.isnan(r["trig_dist"])]
                    airs = [r["max_air"] for r in recs]
                    lv = [r["level"] for r in recs]
                    row = {
                        "tag": tag, "rf_z": rf_z, "vx": vx, "dist": dist, "n": n,
                        "trigger_rate": trig / n, "success_rate": succ / n,
                        "succ_lo": lo, "succ_hi": hi,
                        "mean_trig_dist": float(np.mean(td)) if td else float("nan"),
                        "mean_max_air": float(np.mean(airs)),
                        "levels": {int(k): lv.count(k) for k in sorted(set(lv))},
                        "falls": sum(1 for r in recs if r["fallen"]),
                        "gave_up": sum(1 for r in recs if r["gave_up"]),
                    }
                    rows.append(row)
                    el = time.time() - t0
                    print(f"  rf_z={rf_z:+.2f} vx={vx:+.2f} dist={dist:.2f} | "
                          f"触发 {trig:2d}/{n} ({trig/n*100:3.0f}%)  "
                          f"成功 {succ:2d}/{n} ({succ/n*100:3.0f}% "
                          f"[{lo*100:.0f},{hi*100:.0f}])  "
                          f"等级分布 {row['levels']}  摔倒 {row['falls']}  "
                          f"背向放弃 {row['gave_up']}  "
                          f"| {done}/{total} {el:.0f}s")

    print("\n" + "=" * 96)
    print(f"粗扫: {len(dists)} 个阈值 × {len(rf_zs)} 个射线高度 × {len(vxs)} 个速度 "
          f"× {args.trials} 次")
    print(f"成功判定: 最终站在第 {args.target_step} 级及以上 (={STEP_TOPS[args.target_step]*100:.0f}cm)"
          f"，且未摔倒")
    print("=" * 96)
    sweep(dists, rf_zs, vxs, args.trials, "coarse")

    best = max(rows, key=lambda r: (r["success_rate"], r["trigger_rate"]))
    print(f"\n粗扫最优: dist={best['dist']:.3f} rf_z={best['rf_z']:+.2f} vx={best['vx']:+.2f} "
          f"→ 成功 {best['success_rate']*100:.0f}% "
          f"[{best['succ_lo']*100:.0f},{best['succ_hi']*100:.0f}]  "
          f"触发 {best['trigger_rate']*100:.0f}%")

    if args.refine and best["success_rate"] > 0.0:
        span = args.dist_step
        fine = [round(float(d), 3) for d in np.arange(
            max(0.02, best["dist"] - span), best["dist"] + span + 1e-9, span / 5)]
        print(f"\n细扫: {fine} @ rf_z={best['rf_z']:+.2f} vx={best['vx']:+.2f}")
        sweep(fine, [best["rf_z"]], [best["vx"]], max(args.trials, 20), "fine")
        best = max(rows, key=lambda r: (r["success_rate"], r["trigger_rate"]))
        print(f"\n细扫最优: dist={best['dist']:.3f} rf_z={best['rf_z']:+.2f} vx={best['vx']:+.2f} "
              f"→ 成功 {best['success_rate']*100:.0f}% 触发 {best['trigger_rate']*100:.0f}%")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                rr = dict(r)
                rr["levels"] = str(rr["levels"])
                w.writerow(rr)
        print(f"\nCSV: {args.csv}")

    print("\n" + "=" * 96)
    print("结论")
    print("=" * 96)
    print(f"  最优参数: auto_jump_dist = {best['dist']:.2f} m   "
          f"rf_z = {best['rf_z']:+.2f} m   vx = {best['vx']:.2f} m/s")
    print(f"  成功率 {best['success_rate']*100:.0f}%  "
          f"(95% CI {best['succ_lo']*100:.0f}~{best['succ_hi']*100:.0f}%, n={best['n']})  "
          f"触发率 {best['trigger_rate']*100:.0f}%")
    if best["trigger_rate"] == 0.0:
        print("  ⚠ 一次都没触发 —— 阈值不是主要矛盾: 请用 --rf_z_list 扫射线高度,"
              " 或确认 step 立面确实高于射线")
    elif best["success_rate"] == 0.0:
        print("  ⚠ 触发了但一次都没上去 —— 起跳时机/滞空高度不够, 先看 mean_max_air")


if __name__ == "__main__":
    main()
