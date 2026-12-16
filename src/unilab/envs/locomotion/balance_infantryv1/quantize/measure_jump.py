#!/usr/bin/env python
"""量化单次跳跃：抬升多高、靠什么抬起来的、蹬腿角度变化多大。

为什么需要这个
--------------
训练日志里的 ``reward/wheel_air_height`` 是"轮底离地高度"的门控均值，且形状在
0.20 m 处饱和；实测 9500 轮之后所有 ckpt 都挤在 0.277~0.281，**无法区分谁跳得更高**。
更关键的是它含"收腿"分量 —— 腿缩回去 15 cm 就能让轮底抬高 15 cm，而机体中心几乎没动。
所以这里直接量三个互不替代的量：

* ``base_rise``    机体中心真实抬升（qpos[2] 峰值 − 起跳前基线）
* ``air_peak``     轮底离地峰值（含收腿）
* ``tuck``         air_peak − base_rise ≈ 收腿贡献
* ``leg_swing``    四条腿关节角相对基线的最大变化（"蹬腿"幅度）

上来先站定、再按固定速度前进着跳（默认），可用 ``--cmd_vel 0`` 改成原地跳对比。

用法
----
    python quantize/measure_jump.py \
        --model 2026-11-23_12-22-26_mujoco/model_5000.pt \
        --jump_run 2026-11-27_23-41-32_mujoco \
        --ckpt_list 16000,15900,15800,15700,14200,9500,19900 \
        --cmd_vel 0.4 --dump 16000
"""

from __future__ import annotations

import argparse
import math
import os

import mujoco
import numpy as np
import torch

import test_quantized_mix as tqm
from search_jump_threshold import PolicyStack, WHEEL_RADIUS


def _resolve(path: str | None) -> str | None:
    if path is None or os.path.isabs(path):
        return path
    for base in (os.getcwd(), tqm._SCRIPT_DIR, tqm._PARENT_DIR):
        cand = os.path.join(base, path)
        if os.path.isfile(cand):
            return cand
    return path


def run_trial(*, model, data, ctx, stack, cmd_vel: float, hold: float,
              settle: float, window: float, settle_vel: float | None = None,
              dump_steps: int = 0) -> dict:
    key_id, joint_qpos, joint_dofadr = ctx["key_id"], ctx["joint_qpos"], ctx["joint_dofadr"]
    act_ids, wheel_ids = ctx["act_ids"], ctx["wheel_body_ids"]

    mujoco.mj_resetDataKeyframe(model, data, key_id)
    data.qpos[0] = ctx["spawn_x"]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    default_dof_pos = np.array([data.qpos[joint_qpos[i]] for i in range(4)], dtype=np.float32)
    stack.reset()

    dt = float(model.opt.timestep)
    ctrl_steps = int(tqm.CTRL_STEPS)
    t = 0.0
    step_i = 0
    z_hist, q_hist = [], []
    samples = []

    def control(cmd_vx, cmd_jump, target_yaw):
        q = np.array([data.qpos[i] for i in joint_qpos])
        qvel = np.array([data.qvel[joint_dofadr[i]] for i in range(6)])
        qw, qx, qy, qz = data.qpos[3:7]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qx * qz - qw * qy))))
        yaw_err = math.atan2(math.sin(target_yaw - yaw), math.cos(target_yaw - yaw))
        tau, _ = stack.step(model, data, q, qvel, cmd_vel=cmd_vx, cmd_yaw_rate=0.0,
                            cmd_height=0.2594, yaw_error=yaw_err,
                            default_dof_pos=default_dof_pos, cmd_jump=cmd_jump, pitch=pitch)
        for i in range(6):
            data.ctrl[act_ids[i]] = tau[i]

    # ── 阶段 1：按 settle_vel 前进（默认与跳跃同一速度，使起跳姿态就是行走姿态）──
    sv = cmd_vel if settle_vel is None else settle_vel
    while t < settle:
        if step_i % ctrl_steps == 0:
            control(sv, 0.0, 0.0)
        mujoco.mj_step(model, data)
        step_i += 1
        t += dt
    z_pre = float(data.qpos[2])
    q_pre = np.array([data.qpos[i] for i in joint_qpos[:4]])
    if wheel_ids:
        air_pre = min(float(data.xpos[b, 2]) for b in wheel_ids) - WHEEL_RADIUS
    else:
        air_pre = 0.0

    used_walk_model = stack.active
    t_jump = 0.0
    peak = dict(z=z_pre, air=air_pre, vz=float(data.qvel[2]), pitch=0.0, swing=0.0)
    flight_t = 0.0
    while t_jump < window:
        cmd_jump = 1.0 if t_jump < hold else 0.0
        if step_i % ctrl_steps == 0:
            control(cmd_vel, cmd_jump, 0.0)
        mujoco.mj_step(model, data)
        step_i += 1
        t += dt
        t_jump += dt

        q = np.array([data.qpos[i] for i in joint_qpos[:4]])
        qw, qx, qy, qz = data.qpos[3:7]
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qx * qz - qw * qy))))
        air = (min(float(data.xpos[b, 2]) for b in wheel_ids) - WHEEL_RADIUS) if wheel_ids else 0.0
        swing = float(np.max(np.abs(q - q_pre)))
        peak["z"] = max(peak["z"], float(data.qpos[2]))
        peak["air"] = max(peak["air"], air)
        peak["vz"] = max(peak["vz"], float(data.qvel[2]))
        peak["pitch"] = max(peak["pitch"], abs(math.degrees(pitch)))
        peak["swing"] = max(peak["swing"], math.degrees(swing))
        if air > 0.03:
            flight_t += dt
        if dump_steps and step_i % 10 == 0 and t_jump <= hold + 0.2:
            samples.append((t_jump, float(data.qpos[2]), air, math.degrees(swing),
                            float(data.qvel[2]), 1.0 if cmd_jump > 0.5 else 0.0))

    return dict(z_pre=z_pre, air_pre=air_pre, base_rise=peak["z"] - z_pre,
                air_peak=peak["air"], vz_peak=peak["vz"], pitch_peak=peak["pitch"],
                leg_swing=peak["swing"], flight_t=flight_t,
                tuck=(peak["air"] - (peak["z"] - z_pre)), samples=samples,
                walk_model=used_walk_model, hold=hold)


def main() -> None:
    p = argparse.ArgumentParser(description="量化单次跳跃的抬升高度与蹬腿幅度")
    p.add_argument("--model", required=True, help="行走策略")
    p.add_argument("--jump_model", default=None, help="单个跳跃 ckpt（与 --jump_run+--ckpt_list 二选一）")
    p.add_argument("--jump_run", default=None, help="跳跃 run 目录名（相对 quantize/ 或绝对）")
    p.add_argument("--ckpt_list", default=None, help="逗号分隔的迭代号, 如 16000,15900")
    p.add_argument("--scene", default="flat")
    p.add_argument("--spawn_x", type=float, default=0.0)
    p.add_argument("--cmd_vel", type=float, default=0.4, help="跳的时候给的前进速度（0=原地跳）")
    p.add_argument("--hold", type=float, default=float(tqm.JUMP_HOLD_SEC))
    p.add_argument("--settle", type=float, default=1.2)
    p.add_argument("--settle_vel", type=float, default=None,
                   help="站定阶段速度（默认与 --cmd_vel 相同，即边跑边跳）")
    p.add_argument("--window", type=float, default=1.2)
    p.add_argument("--dump", type=int, default=0, help="对指定迭代号打印逐 10 步轨迹")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    scene_dir = os.path.join(tqm._SCRIPT_DIR, "..", "..", "..", "..",
                             "assets", "robots", "balance_infantryv1")
    scene_map = {"flat": "scene_flat.xml", "step": "scene_step.xml",
                 "rmuc": "scene_rmuc.xml"}
    scene_path = os.path.join(scene_dir, scene_map.get(args.scene, "scene_flat.xml"))
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)

    joint_names = ["left_front_joint", "right_front_joint", "left_rear_joint",
                   "right_rear_joint", "left_wheel_joint", "right_wheel_joint"]
    ctx = dict(
        key_id=mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home"),
        joint_qpos=[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                    for n in joint_names],
        joint_dofadr=[model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)]
                      for n in joint_names],
        act_ids=[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n + "_actuator")
                 for n in joint_names],
        wheel_body_ids=[b for b in (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wheel_link"),
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_wheel_link")) if b >= 0],
        spawn_x=args.spawn_x,
    )

    ckpts: list[str] = []
    if args.jump_model:
        ckpts = [args.jump_model]
    else:
        if not (args.jump_run and args.ckpt_list):
            raise SystemExit("[ERROR] 需要 --jump_model，或 --jump_run + --ckpt_list")
        run_dir = args.jump_run
        if not os.path.isdir(run_dir):
            run_dir = os.path.join(tqm._SCRIPT_DIR, "..", "..", "..", "..", "..", "..",
                                   "logs", "rsl_rl_sequence", "BalanceInfantryJumpvf",
                                   args.jump_run)
        run_dir = os.path.normpath(run_dir)
        for c in args.ckpt_list.split(","):
            ckpts.append(os.path.join(run_dir, f"model_{int(c)}.pt"))

    device = torch.device(args.device)
    walk_path = _resolve(args.model)
    print(f"场景 {os.path.basename(scene_path)}  cmd_vel={args.cmd_vel}  "
          f"hold={args.hold}s  站定 {args.settle}s  观察 {args.window}s")
    print(f"{'ckpt':>12} {'起跳前z':>8} {'峰值z':>8} {'抬升cm':>7} {'轮底cm':>7} "
          f"{'收腿cm':>7} {'vz峰':>6} {'滞空ms':>7} {'蹬腿°':>6} {'俯仰°':>6}")
    for ck in ckpts:
        jump_path = _resolve(ck)
        stack = PolicyStack(walk_path, jump_path, device)
        r = run_trial(model=model, data=data, ctx=ctx, stack=stack, cmd_vel=args.cmd_vel,
                      hold=args.hold, settle=args.settle, window=args.window,
                      settle_vel=args.settle_vel,
                      dump_steps=10 if args.dump and str(args.dump) in os.path.basename(ck) else 0)
        name = os.path.basename(ck).replace("model_", "").replace(".pt", "")
        print(f"{name:>12} {r['z_pre']:8.3f} {r['z_pre']+r['base_rise']:8.3f} "
              f"{r['base_rise']*100:7.1f} {r['air_peak']*100:7.1f} {r['tuck']*100:7.1f} "
              f"{r['vz_peak']:6.2f} {r['flight_t']*1000:7.0f} {r['leg_swing']:6.1f} "
              f"{r['pitch_peak']:6.1f}")
        if r["samples"]:
            print("\n   t(s)   base_z  轮底   蹬腿°   vz   jump")
            for s in r["samples"]:
                print(f"  {s[0]:5.2f}  {s[1]:6.3f}  {s[2]:+6.3f}  {s[3]:6.1f}  "
                      f"{s[4]:+5.2f}  {s[5]:.0f}")
            print()


if __name__ == "__main__":
    main()
