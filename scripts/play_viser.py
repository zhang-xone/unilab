# pyright: reportMissingImports=false, reportAttributeAccessIssue=false, reportArgumentType=false, reportOptionalMemberAccess=false, reportOptionalSubscript=false
"""Viser-based interactive viewer for trained MuJoCo policies.

Opens a web-based 3D viewer (powered by *viser*) so you can inspect a trained
policy from any browser — no local display or GLFW required.  Supports multiple
environments with an in-browser dropdown to switch between them.

Prerequisites::

    uv sync --extra viser

Usage::

    # Zero-action mode (no checkpoint needed)
    uv run scripts/play_viser.py task=go2_joystick_flat/mujoco interactive.action_mode=zero

    # With a trained policy
    uv run scripts/play_viser.py task=go2_joystick_flat/mujoco interactive.action_mode=policy

    # Multiple environments with env switching
    uv run scripts/play_viser.py task=go2_joystick_flat/mujoco algo.num_envs=4 viser.port=8080

    # Motion tracking task
    uv run scripts/play_viser.py task=g1_motion_tracking/mujoco interactive.action_mode=policy

Camera controls (browser):
    Left-drag    - rotate
    Scroll       - zoom
    Right-drag   - pan
"""

import argparse
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

ROOT_DIR = Path(__file__).parent.parent
SRC_DIR = ROOT_DIR / "src"

# Jump 按钮按下后保持 cmd_jump=1 的控制步数。play_interactive 用 env 内部计时器
# 做落地清零，这里保持固定窗口即可覆盖一次起跳，行为简单可预测。
_PLAY_TELEOP_JUMP_HOLD_STEPS = 5
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from unilab.training import (
    ensure_registries,
    get_entrypoint_log_root,
)
from unilab.training.rsl_rl import (
    RslRlVecEnvWrapper,
    get_policy_obs_dims,
    normalize_ppo_train_cfg,
)
from unilab.visualization.interactive_playback import (
    PlaybackControls,
    create_rsl_rl_playback_session,
    select_torch_device,
)
from unilab.visualization.render_many import get_grid_offsets
from unilab.visualization.viser_scene import (
    VISER_AVAILABLE,
    MujocoViserScene,
    build_visible_env_indices,
)

ensure_registries()

from unilab.base import registry

try:
    from rsl_rl.runners import OnPolicyRunner
except ImportError:
    print("Could not import rsl_rl. Please ensure it is installed.")
    sys.exit(1)

if not VISER_AVAILABLE:
    print("[play_viser] viser is not installed. Install with: uv sync --extra viser")
    sys.exit(1)

import mujoco
import viser  # noqa: E402
from play_interactive import (  # noqa: E402
    SUPPORTED_INTERACTIVE_ALGOS,
    PlayInteractiveArgs,
    _available_backends_for_task,
    _backend_adapter,
    _build_playback_config,
    _compose_interactive_config,
    _create_sequence_playback_session,
    _infer_checkpoint_actor_input_dim,
    resolve_checkpoint,
)

# --------------------------------------------------------------------------- #
# Core viewer                                                                 #
# --------------------------------------------------------------------------- #


def _algo_config_dict(cfg: DictConfig) -> dict[str, Any]:
    """Return the composed PPO algo config as a plain dict.

    Args:
        cfg: Hydra config for the current playback run.

    Returns:
        The resolved ``cfg.algo`` subtree as a mutable dict for rsl_rl.
    """
    train_cfg_raw = OmegaConf.to_container(cfg.algo, resolve=True)
    if not isinstance(train_cfg_raw, dict):
        raise TypeError("cfg.algo must resolve to a dict")
    return cast(dict[str, Any], train_cfg_raw)


def _load_env_playback_model(env: Any, env_index: int) -> mujoco.MjModel:
    """Resolve the MuJoCo model that the viser scene is built from.

    优先使用场景的 ``visual_model_file``：大网格场景（例如 RMUC2027 赛场）的物理
    模型含 5.7 万个碰撞 geom，`MujocoViserScene._build` 会逐个注册成 viser 节点
    （实测 80,583 条 persistent messages，浏览器直接卡死）；视觉场景通常只有一两
    百个 geom。两者 qpos/qvel/状态维度一致时，物理状态可以直接 ``mj_setState``
    同步过去，不需要任何映射。维度不一致或加载失败时回退到物理模型。

    Args:
        env: UniLab env exposing the playback-model contract.
        env_index: Selected vectorized environment index.

    Returns:
        The MuJoCo model assigned to the selected env.
    """
    model = env.get_playback_model(env_index)
    if not isinstance(model, mujoco.MjModel):
        raise TypeError(f"Expected mujoco.MjModel for playback, got {type(model)!r}")

    visual_model_file = getattr(getattr(env, "_backend", None), "scene_visual_model_file", None)
    if not visual_model_file:
        return model

    try:
        visual_model = mujoco.MjModel.from_xml_path(str(visual_model_file))
    except Exception as exc:  # noqa: BLE001
        print(f"[play_viser] visual model load failed ({exc}); using physics model")
        return model

    state_spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    visual_dims = (visual_model.nq, visual_model.nv, mujoco.mj_stateSize(visual_model, state_spec))
    physics_dims = (model.nq, model.nv, mujoco.mj_stateSize(model, state_spec))
    if visual_dims != physics_dims:
        print(
            "[play_viser] visual model state dims "
            f"{visual_dims} != physics {physics_dims}; using physics model"
        )
        return model

    # 只在视觉模型确实更省时切换；轻量场景（物理模型本身只有几十个 geom）没必要换。
    if visual_model.ngeom >= model.ngeom:
        return model

    print(
        f"[play_viser] viewer model = visual scene ({visual_model.ngeom} geom) "
        f"instead of physics model ({model.ngeom} geom)"
    )
    return visual_model


def _clamp(value: float, lo: float, hi: float) -> float:
    """把 *value* 夹到 ``[lo, hi]``。"""
    return float(min(max(float(value), float(lo)), float(hi)))


def _screen_width(default: int = 1920) -> int:
    """探测屏幕宽度（绝对 yaw 要用它把光标 x 归一化）。拿不到就用 *default*。"""
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        width = int(root.winfo_screenwidth())
        root.destroy()
        return width if width > 0 else int(default)
    except Exception:
        return int(default)


def _absolute_yaw(
    cursor_x: float,
    screen_width: int,
    yaw_limit: float,
    *,
    invert: bool = False,
) -> float:
    """把光标 x 映射成绝对 yaw：屏幕中线 = 0，左右边缘 = ±``yaw_limit``。

    和相对累加（``yaw -= dx * sens``）不同，这里**不看位移**，只看光标现在在哪，
    所以不需要回中：把鼠标放回屏幕中间，yaw 就是 0。

    Args:
        cursor_x: 光标横坐标（像素）。
        screen_width: 屏幕宽度（像素）。
        yaw_limit: 边缘处的 yaw 上限（rad/s）。
        invert: 为 True 时左右反向。

    Returns:
        夹到 ``[-yaw_limit, yaw_limit]`` 的 yaw。
    """
    half = max(float(screen_width), 1.0) / 2.0
    frac = (float(cursor_x) - half) / half
    frac = min(max(frac, -1.0), 1.0)
    # 和原来的相对模式保持同一手感：鼠标往右 = yaw 变负
    yaw = frac * float(yaw_limit) if invert else -frac * float(yaw_limit)
    return float(yaw)


def _scene_offset(offset_xy: np.ndarray) -> tuple[float, float, float]:
    """Convert a 2D grid offset into a 3D scene offset.

    Args:
        offset_xy: XY grid offset.

    Returns:
        XYZ offset tuple with zero Z displacement.
    """
    return (float(offset_xy[0]), float(offset_xy[1]), 0.0)


def _start_keyboard_teleop(
    env: Any, state: dict[str, Any], cfg: DictConfig, handles: dict[str, Any]
) -> Any | None:
    """Start a global keyboard listener that drives the Teleop sliders.

    viser 1.0.30 没有键盘 API，浏览器里的按键不会回到 Python。这里用 pynput 的
    全局钩子：按键不经过 viser 的事件通道，浏览器有焦点时同样生效。

    键盘和滑块共用同一个数据源（``handles[*].value``）：按键直接改滑块值。
    如果键盘自己维护一份数值，按过键之后滑块就被永久忽略——这正是之前
    "高度命令锁死"的原因。

    键位与 play_interactive 对齐：
        T/G 前后、F/H 转向、J 跳、Y/U 高度、M 切换鼠标 yaw（移动即转向）、
        Enter 清零；方向键等价于 TGFH。

    Args:
        env: Playback env exposing ``cfg.commands`` limits.
        state: Shared teleop state dict (``kb`` / ``listener`` are stored here).
        cfg: Composed config, read for ``interactive.keyboard_step_*``.
        handles: GUI handles; values are written in place so sliders stay in sync.

    Returns:
        The running listener, or None when pynput is unavailable.
    """
    try:
        from pynput import keyboard as kb_mod, mouse as mouse_mod
    except Exception as exc:  # noqa: BLE001
        print(f"[play_viser] 键盘控制不可用（pynput 未安装: {exc}）；uv pip install pynput")
        return None

    height_limit = None
    vel = np.asarray([[-2.8, 0.0, -8.0], [2.8, 0.0, 8.0]], dtype=np.float64)
    cmds_cfg = getattr(getattr(env, "cfg", None), "commands", None)
    if cmds_cfg is not None:
        vel = np.asarray(getattr(cmds_cfg, "vel_limit", vel), dtype=np.float64)
        height_limit = getattr(cmds_cfg, "height_limit", None)

    step_lin = float(OmegaConf.select(cfg, "interactive.keyboard_step_lin", default=0.5))
    step_ang = float(OmegaConf.select(cfg, "interactive.keyboard_step_ang", default=0.5))
    step_h = 0.01

    # 跳跃保持步数对齐 play_interactive：取 cfg.commands.auto_jump_hold_time
    # （本 task 是 0.6s，ctrl_dt=0.01 → 60 步）。硬编码 5 步（0.05s）太短，
    # cmd_jump=1 一闪而过，策略来不及进入起跳判定。
    jump_steps = _PLAY_TELEOP_JUMP_HOLD_STEPS
    if cmds_cfg is not None:
        _hold_t = getattr(cmds_cfg, "auto_jump_hold_time", None)
        if _hold_t is not None:
            _dt = float(getattr(env.cfg, "ctrl_dt", 0.01) or 0.01)
            jump_steps = max(int(round(float(_hold_t) / _dt)), 1)
    state["jump_hold_steps"] = jump_steps

    screen_width = int(
        OmegaConf.select(cfg, "interactive.mouse_yaw_screen_width", default=0) or 0
    )
    if screen_width <= 0:
        screen_width = _screen_width()

    # 只存控制状态；数值统一放在 handles 里。
    kb: dict[str, Any] = {
        "active": False,
        "mouse_yaw": False,
        "_last_x": None,
        "_last_move_t": 0.0,
        "_tick": 0,
        # 绝对模式：yaw = f(光标 x)，屏幕中线 = 0，不需要回中。
        "mouse_screen_w": screen_width,
        "mouse_invert": bool(
            OmegaConf.select(cfg, "interactive.mouse_yaw_invert", default=False)
        ),
        "mouse_yaw_limit": float(vel[1, 2]),
        "_mouse_ctl": mouse_mod.Controller(),
    }
    state["kb"] = kb

    h_lo = float(np.asarray(height_limit)[0]) if height_limit is not None else 0.0
    h_hi = float(np.asarray(height_limit)[1]) if height_limit is not None else 0.0

    def _height_handle() -> Any | None:
        return handles.get("height")

    def _teleop_on() -> bool:
        """Teleop 勾选框状态：不勾时键盘/鼠标一律不接管（走环境自己的自动命令）。"""
        h = handles.get("toggle")
        return bool(h.value) if h is not None else False

    def on_press(key: Any) -> None:
        if not _teleop_on():
            return
        # 方向键映射到 TGFH，保留旧手感。
        char = getattr(key, "char", None)
        if key == kb_mod.Key.up:
            char = "t"
        elif key == kb_mod.Key.down:
            char = "g"
        elif key == kb_mod.Key.left:
            char = "f"
        elif key == kb_mod.Key.right:
            char = "h"

        moved = True
        if char in ("t", "T"):
            handles["vx"].value = _clamp(float(handles["vx"].value) + step_lin, vel[0, 0], vel[1, 0])
        elif char in ("g", "G"):
            handles["vx"].value = _clamp(float(handles["vx"].value) - step_lin, vel[0, 0], vel[1, 0])
        elif char in ("f", "F"):
            handles["yaw"].value = _clamp(float(handles["yaw"].value) + step_ang, vel[0, 2], vel[1, 2])
        elif char in ("h", "H"):
            handles["yaw"].value = _clamp(float(handles["yaw"].value) - step_ang, vel[0, 2], vel[1, 2])
        elif char in ("j", "J"):
            state["jump_hold"] = int(state.get("jump_hold_steps", _PLAY_TELEOP_JUMP_HOLD_STEPS))
        elif char in ("y", "Y") and _height_handle() is not None:
            _h = _height_handle()
            _h.value = _clamp(float(_h.value) + step_h, h_lo, h_hi)
        elif char in ("u", "U") and _height_handle() is not None:
            _h = _height_handle()
            _h.value = _clamp(float(_h.value) - step_h, h_lo, h_hi)
        elif char in ("m", "M"):
            kb["mouse_yaw"] = not kb["mouse_yaw"]
            _cb = handles.get("mouse_yaw")
            if _cb is not None:
                _cb.value = bool(kb["mouse_yaw"])
            print(
                f"[play_viser] 鼠标 yaw {'ON' if kb['mouse_yaw'] else 'OFF'}"
                f"（绝对模式：屏幕中线=0，左右边缘=±{float(kb.get('mouse_yaw_limit', 0.0)):.1f} rad/s，"
                f"屏幕宽 {int(kb.get('mouse_screen_w', 0))}px）"
            )
            moved = False
        elif key in (kb_mod.Key.enter, kb_mod.Key.backspace):
            handles["vx"].value = 0.0
            handles["yaw"].value = 0.0
        else:
            moved = False
        if moved:
            kb["active"] = True
            _h = _height_handle()
            print(
                f"[play_viser] kb vx={float(handles['vx'].value):+.2f} "
                f"yaw={float(handles['yaw'].value):+.2f} "
                f"h={float(_h.value) if _h is not None else None}"
            )

    listener = kb_mod.Listener(on_press=on_press)
    listener.daemon = True
    listener.start()

    state["listener"] = listener
    print("[play_viser] 键盘: T/G 前后, F/H 转向, J 跳, Y/U 高度, M 鼠标yaw(绝对), Enter 清零")
    return listener


def _resolve_follow_body_id(model: Any, cfg: DictConfig) -> int:
    """Resolve the body the follow camera should track (cold path only)."""
    name = str(OmegaConf.select(cfg, "interactive.camera_focus_body_name", default="") or "")
    candidates = [name] if name else []
    candidates.extend(["base", "base_link", "torso", "trunk"])
    for candidate in candidates:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, candidate)
        if body_id >= 0:
            return int(body_id)
    return 1 if model.nbody > 1 else -1


def _pick_follow_entry(
    entries: list[dict[str, Any]], mode: str, selected_visible_idx: int
) -> dict[str, Any] | None:
    """挑出相机该跟的那个入口。

    之前是"每个 slot 都调一次"并共用一个 last_base：all 模式下 16 个 slot 交替把
    ``(本slot位置 - 上个slot位置)`` 累加进 pending，相机被推来推去，等于完全不跟。
    现在只跟一个：single 模式跟当前选中，all 模式跟 slot 0。
    """
    if not entries:
        return None
    if mode == "single":
        idx = min(max(int(selected_visible_idx), 0), len(entries) - 1)
        return entries[idx]
    return entries[0]


def _update_follow_camera(entry: dict[str, Any], server: Any, state: dict[str, Any]) -> None:
    """Translate the client camera with the robot so it stays in view.

    只平移、不改朝向：用户拖出来的视角角度保留，走路时相机不抢控制权。
    因为相机本来就指着机器人，平移量就等于机器人位移。
    """
    body_id = int(entry.get("focus_body_id", -1))
    if body_id < 0:
        return
    # all 模式下每个 slot 都带渲染偏移，跟随必须用"画在屏幕上的"位置，
    # 否则相机会跟着未偏移的原始坐标跑，越跟越偏。
    offset = np.asarray(entry.get("position_offset", np.zeros(3)), dtype=np.float64)
    base = np.asarray(entry["data"].xpos[body_id], dtype=np.float64) + offset
    last = state.get("last_base")
    if last is None:
        state["last_base"] = base
        return
    pending = np.asarray(state.get("pending", np.zeros(3, dtype=np.float64)), dtype=np.float64)
    pending = pending + (base - last)
    state["last_base"] = base
    # 累积到 2cm 再推一次：既不会每帧刷 websocket，也不会慢慢落后。
    if float(np.linalg.norm(pending[:2])) < 0.02:
        state["pending"] = pending
        return
    state["pending"] = np.zeros(3, dtype=np.float64)
    pushed = 0
    for client in server.get_clients().values():
        cam = client.camera
        try:
            # getter 内部有 `assert update_timestamp != 0`：客户端还没回传过相机
            # 状态时读到它就会抛 AssertionError，这里跳过这一帧等它同步。
            pos = np.asarray(cam.position, dtype=np.float64)
            look = np.asarray(cam.look_at, dtype=np.float64)
        except AssertionError:
            continue
        cam.position = pos + pending
        cam.look_at = look + pending
        pushed += 1
    state["dbg"] = int(state.get("dbg", 0)) + 1
    if state["dbg"] % 50 == 0:
        print(
            f"[follow] base={np.round(base, 3).tolist()} push={pushed} "
            f"clients={len(server.get_clients())}"
        )


def _write_teleop_commands(env: Any, handles: dict[str, Any], state: dict[str, Any]) -> None:
    """Sync the Teleop GUI into the env velocity commands, once per control step.

    必须在 ``playback_session.advance`` 之前调用：advance 内部会 step，
    本步观测必须看到本步指令（与 play_interactive 的 KeyboardCommander 一致）。

    这里不依赖 viser 的 ``on_update`` 回调，而是每步主动读 ``handles["toggle"].value``
    并幂等地同步 ``resampling_time``——回调在某些控件/版本上不触发时，滑块会静默失效。

    commands 布局由 env 决定，balance_infantry 为 ``[vx, vy, yaw, height, jump]``；
    按实际列数裁剪，缺哪维就不写哪维。
    """
    if not handles:
        return

    kb = state.get("kb")
    if kb is not None:
        # 勾选框是唯一数据源；M 键会把它写成同值，所以两边不会打架。
        _cb = handles.get("mouse_yaw")
        kb["mouse_yaw"] = bool(_cb.value) if _cb is not None else bool(kb.get("mouse_yaw"))
        # 绝对模式：yaw 由光标当前位置决定，屏幕中线 = 0，不看位移、不回中。
        if kb["mouse_yaw"] and bool(handles["toggle"].value):
            _ctl = kb.get("_mouse_ctl")
            if _ctl is not None:
                try:
                    _cx = float(_ctl.position[0])
                except Exception:
                    _cx = None
                if _cx is not None:
                    _yaw_abs = _absolute_yaw(
                        _cx,
                        int(kb.get("mouse_screen_w", 1920)),
                        float(kb.get("mouse_yaw_limit", 8.0)),
                        invert=bool(kb.get("mouse_invert", False)),
                    )
                    _lo = getattr(handles["yaw"], "min", None)
                    _hi = getattr(handles["yaw"], "max", None)
                    if _lo is None or _hi is None:
                        _lo, _hi = -1e9, 1e9
                    handles["yaw"].value = _clamp(_yaw_abs, float(_lo), float(_hi))
    # 只看勾选框：不勾时键盘/鼠标不影响命令，环境按自己的 resampling 跑自动命令。
    enabled = bool(handles["toggle"].value)
    tick = int(state.get("tick", 0)) + 1
    state["tick"] = tick

    # status 只在 10Hz 或开关变化时刷新：每步刷会把 GUI 消息通道挤满，
    # 浏览器上传的勾选/滑块事件容易被挤掉（表现为服务端一直读到初始值）。
    status_handle = handles.get("status")
    prev_enabled = state.get("_prev_enabled")
    if status_handle is not None and (tick % 10 == 0 or enabled != prev_enabled):
        _last = state.get("last_written")
        status_handle.value = (
            f"teleop={'on' if enabled else 'off'}  "
            f"vx={float(handles['vx'].value):+.2f}  yaw={float(handles['yaw'].value):+.2f}  "
            f"cmd={np.round(_last, 2) if _last is not None else 'n/a'}"
        )
        state["_prev_enabled"] = enabled
    cmds_cfg = getattr(getattr(env, "cfg", None), "commands", None)

    # ① 开/关时切换指令重采样。重采样一旦还在跑，滑块值每 resampling_time 就被覆盖。
    if cmds_cfg is not None:
        if enabled and not state.get("sampling_disabled", False):
            state["orig_resampling"] = float(getattr(cmds_cfg, "resampling_time", 0.0))
            state["sampling_disabled"] = True
            print("[play_viser] Teleop ON: 指令重采样已停止，由滑块驱动。")
        elif not enabled and state.get("sampling_disabled", False):
            cmds_cfg.resampling_time = float(state.get("orig_resampling", 0.0))
            state["sampling_disabled"] = False
            print("[play_viser] Teleop OFF: 恢复指令重采样。")
        if enabled:
            cmds_cfg.resampling_time = 0.0

    if not enabled:
        return

    # ② 写入 commands。第一次 advance 之前 env.state 还是 None，跳过即可。
    env_state = getattr(env, "state", None)
    info = getattr(env_state, "info", None) if env_state is not None else None
    command_arr = info.get("commands") if isinstance(info, dict) else None
    if not isinstance(command_arr, np.ndarray):
        return

    cols = int(command_arr.shape[1])
    # 唯一数据源是 handles：键盘按键已经直接写进滑块，这里不再有第二份数值，
    # 所以拖滑块和按键不会互相覆盖。
    target_vx = float(handles["vx"].value)
    target_yaw = float(handles["yaw"].value)
    target_h = float(handles["height"].value) if handles.get("height") is not None else None

    command_arr[:, 0] = target_vx
    if cols > 2:
        command_arr[:, 2] = target_yaw
    if cols > 3 and target_h is not None:
        command_arr[:, 3] = float(target_h)
    if cols > 4:
        # 只驱动 cmd_jump，不碰 height：高度目标由用户自己调到 [0.18, 0.30]，
        # 这里自动夹取会覆盖掉用户的手动设定。
        if int(state["jump_hold"]) > 0:
            command_arr[:, 4] = 1.0
            state["jump_hold"] = int(state["jump_hold"]) - 1
        else:
            command_arr[:, 4] = 0.0
    state["last_written"] = command_arr[0].copy()


def _plan_env_layout(models: list[Any], spacing: float) -> list[dict[str, Any]]:
    """决定每个 slot 的渲染偏移 / 是否跳过世界几何。

    所有 env 共用同一个 ``MjModel``（同一张地形、同一套机器人）时，正确画法是
    **地形只画一份、机器人各按自己的 qpos 画在同一个世界里**（就是 MuJoCo viewer
    的效果），而不是"每个 slot 复制整套模型再按网格错开"——后者会让 16 张 82×34 m
    的地形叠在一起。模型互不相同时退回旧的网格排列。

    Args:
        models: 每个可见 slot 的 playback model。
        spacing: 网格排列时相邻 slot 的间距（米）。

    Returns:
        每个 slot 一个字典：``offset`` / ``skip_world_geoms`` / ``render_plane``。
    """
    count = len(models)
    if count == 0:
        return []
    shared_model = count > 1 and all(model is models[0] for model in models)
    if shared_model:
        return [
            {
                "offset": (0.0, 0.0, 0.0),
                "skip_world_geoms": idx > 0,
                "render_plane": idx == 0,
            }
            for idx in range(count)
        ]
    offsets = get_grid_offsets(count, spacing=spacing)
    return [
        {
            "offset": _scene_offset(offsets[idx]),
            "skip_world_geoms": False,
            "render_plane": idx == 0,
        }
        for idx in range(count)
    ]


def _build_scene_entries(
    server: Any,
    env: Any,
    *,
    mode: str,
    selected_visible_idx: int,
    visible_env_indices: np.ndarray,
    spacing: float,
) -> list[dict[str, Any]]:
    """Construct viser scenes and MuJoCo data objects for active env views.

    Args:
        server: Active viser server.
        env: UniLab env exposing the playback-model contract.
        mode: Display mode, either ``single`` or ``all``.
        selected_visible_idx: Selected viewer slot in single-env mode.
        visible_env_indices: Runtime env indices exposed in the viewer.
        spacing: Grid spacing for all-env layout.

    Returns:
        Scene-entry dictionaries consumed by the playback loop.
    """
    entries: list[dict[str, Any]] = []
    visible_envs = int(len(visible_env_indices))
    if mode == "single":
        env_idx = int(visible_env_indices[selected_visible_idx])
        mj_model = _load_env_playback_model(env, env_idx)
        entries.append(
            {
                "slot_idx": selected_visible_idx,
                "runtime_env_idx": env_idx,
                "position_offset": np.zeros(3, dtype=np.float64),
                "model": mj_model,
                "data": mujoco.MjData(mj_model),
                "scene": MujocoViserScene(server, mj_model, name_prefix="/mujoco/single"),
            }
        )
        return entries

    models = [_load_env_playback_model(env, int(idx)) for idx in visible_env_indices]
    layout = _plan_env_layout(models, spacing)
    for local_idx, env_idx in enumerate(visible_env_indices):
        env_idx = int(env_idx)
        mj_model = models[local_idx]
        slot = layout[local_idx]
        entries.append(
            {
                "slot_idx": local_idx,
                "runtime_env_idx": env_idx,
                "position_offset": np.asarray(slot["offset"], dtype=np.float64),
                "model": mj_model,
                "data": mujoco.MjData(mj_model),
                "scene": MujocoViserScene(
                    server,
                    mj_model,
                    name_prefix=f"/mujoco/env_{local_idx}",
                    position_offset=slot["offset"],
                    render_plane=bool(slot["render_plane"]),
                    skip_world_geoms=bool(slot["skip_world_geoms"]),
                ),
            }
        )
    return entries


def _close_scene_entries(entries: list[dict[str, Any]]) -> None:
    """Remove all active viser scenes owned by the playback loop.

    Args:
        entries: Scene-entry dictionaries created by ``_build_scene_entries``.

    Returns:
        None.
    """
    for entry in entries:
        entry["scene"].close()


def play_viser(args: PlayInteractiveArgs, cfg: DictConfig, *, algo: str = "ppo") -> None:
    device = select_torch_device()
    print(f"[play_viser] Device: {device}")

    # --- Validate backend ---------------------------------------------------
    available_backends = _available_backends_for_task(args.task)
    if available_backends and "mujoco" not in available_backends:
        print(
            f"[play_viser] Task {args.task} does not support MuJoCo backend. "
            f"Available: {available_backends or ('<none>',)}"
        )
        return

    # --- Create environment --------------------------------------------------
    num_envs = int(OmegaConf.select(cfg, "viser.max_envs") or 1)

    def _create_env(env_count: int):
        if cfg is None:
            return registry.make(args.task, num_envs=env_count, sim_backend="mujoco")
        from unilab.training import create_env

        env_cfg_override = _backend_adapter(cfg).build_play_env_cfg_override()
        return create_env(
            cfg,
            num_envs=env_count,
            env_cfg_override=env_cfg_override,
            sim_backend="mujoco",
            task_name=args.task,
        )

    def _log(message: str) -> None:
        print(f"[play_viser] {message}")

    playback_cfg = _build_playback_config(args, num_envs=num_envs)
    if algo == "ppo_sequence":
        # ppo_sequence 的 algo 段用 runner/algorithm 结构（runner.policy_class_name），
        # 不能走 ppo 的 create_rsl_rl_playback_session（那里读 algo.policy.class_name
        # 会 KeyError），必须用 sequence 的 env wrapper + runner。
        playback_session, _policy_obs_mode, _checkpoint_path = _create_sequence_playback_session(
            playback_cfg=playback_cfg,
            env_factory=_create_env,
            algo_config=_algo_config_dict(cfg),
            root_dir=ROOT_DIR,
            device=device,
            checkpoint_resolver=resolve_checkpoint,
            entrypoint_log_root=get_entrypoint_log_root,
            log=_log,
        )
    else:
        playback_session, _policy_obs_mode, _checkpoint_path = create_rsl_rl_playback_session(
            playback_cfg=playback_cfg,
            env_factory=_create_env,
            algo_config=_algo_config_dict(cfg),
            root_dir=ROOT_DIR,
            device=device,
            checkpoint_resolver=resolve_checkpoint,
            checkpoint_input_dim_reader=_infer_checkpoint_actor_input_dim,
            entrypoint_log_root=get_entrypoint_log_root,
            wrapper_cls=RslRlVecEnvWrapper,
            runner_cls=OnPolicyRunner,
            policy_obs_dims_getter=get_policy_obs_dims,
            train_cfg_normalizer=normalize_ppo_train_cfg,
            log=_log,
        )
    env = playback_session.env

    # --- GUI controls --------------------------------------------------------
    max_visible_envs = min(int(OmegaConf.select(cfg, "viser.max_envs") or num_envs), num_envs)
    env_options = tuple(f"env_{i}" for i in range(max_visible_envs))
    initial_env_idx = int(OmegaConf.select(cfg, "viser.env_idx") or 0)
    initial_env_idx = min(initial_env_idx, max_visible_envs - 1)
    initial_mode = str(OmegaConf.select(cfg, "viser.display_mode") or "all")
    if initial_mode not in {"single", "all"}:
        initial_mode = "all"
    visible_env_indices = build_visible_env_indices(num_envs, max_visible_envs)

    # --- Load MuJoCo model for visualization ---------------------------------
    if bool(getattr(args, "use_env_visual_model", True)):
        print(
            "[play_viser] Using backend playback models for visualization so per-env "
            "MuJoCo model variants (for example object scale) stay correct."
        )
    state_spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    ctrl_dt = env.cfg.ctrl_dt
    render_spacing = float(
        OmegaConf.select(cfg, "training.render_spacing") or getattr(env.cfg, "render_spacing", 1.0)
    )

    # --- Setup viser server --------------------------------------------------
    port = int(OmegaConf.select(cfg, "viser.port") or 8080)
    server = viser.ViserServer(port=port)

    with server.gui.add_folder("Controls"):
        display_dropdown = server.gui.add_dropdown(
            "Display",
            options=("all", "single"),
            initial_value=initial_mode,
        )
        env_dropdown = server.gui.add_dropdown(
            "Environment",
            options=env_options,
            initial_value=env_options[initial_env_idx],
        )
        pause_button = server.gui.add_button("Pause / Resume")
        step_button = server.gui.add_button("Step")
        speed_slider = server.gui.add_slider(
            "Speed",
            min=0.1,
            max=5.0,
            step=0.1,
            initial_value=1.0,
        )
        camera_follow_cb = server.gui.add_checkbox(
            "相机跟随",
            bool(OmegaConf.select(cfg, "interactive.camera_follow_body", default=False)),
            hint="跟随机器人平移；机器人不动时相机完全自由。",
        )

    # --- Teleop: 手动指令（等价于 play_interactive 的键盘 Commander） ---------
    # commands 布局由 env 决定，当前 balance_infantry 为 [vx, vy, yaw, height, jump]。
    teleop_state: dict[str, Any] = {"jump_hold": 0}
    teleop_handles: dict[str, Any] = {}
    # GUI 在第一次 advance 之前构建，此时 env.state 还是 None，所以维度信息只能取自 cfg。
    cmds_cfg = getattr(env.cfg, "commands", None)
    vel_limit_cfg = getattr(cmds_cfg, "vel_limit", None)
    if cmds_cfg is not None and vel_limit_cfg is not None:
        vel_limit = np.asarray(vel_limit_cfg, dtype=np.float64)
        height_limit = getattr(cmds_cfg, "height_limit", None)
        with server.gui.add_folder("Teleop"):
            teleop_toggle = server.gui.add_checkbox(
                "Teleop (手动指令)", False,
                hint="勾选后停止指令重采样，下方滑块直接驱动 commands。",
            )
            vx_slider = server.gui.add_slider(
                "vx", min=float(vel_limit[0, 0]), max=float(vel_limit[1, 0]),
                step=0.05, initial_value=0.0,
            )
            yaw_slider = server.gui.add_slider(
                "yaw", min=float(vel_limit[0, 2]), max=float(vel_limit[1, 2]),
                step=0.1, initial_value=0.0,
            )
            height_slider = None
            if height_limit is not None:
                height_slider = server.gui.add_slider(
                    "height", min=float(np.asarray(height_limit)[0]),
                    max=float(np.asarray(height_limit)[1]),
                    step=0.005, initial_value=float(np.asarray(height_limit)[1]),
                )
            jump_button = server.gui.add_button("Jump")
            mouse_yaw_cb = server.gui.add_checkbox(
                "鼠标yaw (M)", False,
                hint="绝对模式：yaw 由光标位置决定，屏幕中线=0，左右边缘=±上限。",
            )

            @jump_button.on_click
            def _on_jump(_event: Any) -> None:
                teleop_state["jump_hold"] = int(teleop_state.get("jump_hold_steps", _PLAY_TELEOP_JUMP_HOLD_STEPS))

            status_text = server.gui.add_text(
                "server sees", "teleop=off", disabled=True,
                hint="服务端每步实际读到的值；如果这里不跟着变，说明 GUI 状态没传到 Python。",
            )

            @teleop_toggle.on_update
            def _on_toggle_event(_event: Any) -> None:
                # 诊断用：只要浏览器勾选/取消能打到这里，说明 浏览器→Python 事件通道是通的。
                print(f"[play_viser] checkbox event -> {teleop_toggle.value}")

        teleop_handles.update(
            toggle=teleop_toggle, vx=vx_slider, yaw=yaw_slider,
            height=height_slider, jump=jump_button,
            mouse_yaw=mouse_yaw_cb,
            status=status_text,
        )
        # 键盘走进程内全局钩子，不依赖 viser 的浏览器事件通道。
        _start_keyboard_teleop(env, teleop_state, cfg, teleop_handles)
    else:
        print("[play_viser] Teleop 面板未创建：该 task 没有 cfg.commands.vel_limit。")

    controls = PlaybackControls(
        paused=bool(getattr(args, "start_paused", False)),
        speed=float(getattr(args, "speed", 1.0)),
    )
    speed_slider.value = controls.speed
    env_idx = {"value": initial_env_idx}
    display_mode = {"value": initial_mode}
    visible_envs = {"value": max_visible_envs}
    scene_entries = {
        "value": _build_scene_entries(
            server,
            env,
            mode=display_mode["value"],
            selected_visible_idx=env_idx["value"],
            visible_env_indices=visible_env_indices,
            spacing=render_spacing,
        )
    }

    def _rebuild_scenes() -> None:
        _close_scene_entries(scene_entries["value"])
        scene_entries["value"] = _build_scene_entries(
            server,
            env,
            mode=display_mode["value"],
            selected_visible_idx=env_idx["value"],
            visible_env_indices=visible_env_indices,
            spacing=render_spacing,
        )
        if display_mode["value"] == "single":
            runtime_idx = int(visible_env_indices[env_idx["value"]])
            print(f"[play_viser] Showing env_{env_idx['value']} (runtime env {runtime_idx})")
        else:
            print(
                "[play_viser] Showing "
                f"{visible_envs['value']} env slots mapped to runtime envs "
                f"{visible_env_indices.tolist()}"
            )

    @pause_button.on_click
    def _on_pause_click(event: Any) -> None:
        del event
        paused = controls.toggle_pause()
        status = "paused" if paused else "resumed"
        print(f"[play_viser] {status}")

    @step_button.on_click
    def _on_step_click(event: Any) -> None:
        del event
        if not controls.paused:
            controls.pause()
            print("[play_viser] paused for single-step mode")
        controls.request_single_step()
        print("[play_viser] single step requested")

    @display_dropdown.on_update
    def _on_display_mode_update(event: Any) -> None:
        del event
        display_mode["value"] = str(display_dropdown.value)
        env_dropdown.disabled = display_mode["value"] == "all"
        _rebuild_scenes()

    @env_dropdown.on_update
    def _on_env_switch(event: Any) -> None:
        del event
        selected = env_dropdown.value
        idx = int(selected.split("_")[1])
        env_idx["value"] = idx
        if display_mode["value"] == "single":
            _rebuild_scenes()
        else:
            print(f"[play_viser] Selected env_{idx} (runtime env {int(visible_env_indices[idx])})")

    env_dropdown.disabled = display_mode["value"] == "all"

    playback_session.reset()

    follow_enabled = bool(camera_follow_cb.value)
    follow_state: dict[str, Any] = {"enabled": follow_enabled, "last_base": None}
    if follow_enabled:
        for entry in scene_entries["value"]:
            entry["focus_body_id"] = _resolve_follow_body_id(entry["model"], cfg)
        print(
            "[play_viser] 相机跟随机器人已启用 "
            f"(body id = {[e.get('focus_body_id') for e in scene_entries['value']]})；"
            "关闭：interactive.camera_follow_body=false"
        )

    print(f"[play_viser] Server running at http://localhost:{port}")
    print(f"[play_viser] {num_envs} environment(s) loaded. Open browser to view.")
    if display_mode["value"] == "all":
        print(
            "[play_viser] Rendering "
            f"{visible_envs['value']} env slots simultaneously from runtime envs "
            f"{visible_env_indices.tolist()}."
        )
    print("[play_viser] Press Ctrl+C to quit.")

    # --- Main loop -----------------------------------------------------------
    try:
        with torch.inference_mode():
            while True:
                t0 = time.perf_counter()

                # 运行时可切换相机跟随；切换瞬间重置基准，避免位置跳变。
                _follow_now = bool(camera_follow_cb.value)
                if _follow_now != follow_state["enabled"]:
                    follow_state["enabled"] = _follow_now
                    follow_state["last_base"] = None
                    follow_state["pending"] = np.zeros(3, dtype=np.float64)
                    print(f"[play_viser] 相机跟随 {'ON' if _follow_now else 'OFF'}")

                controls.set_speed(float(speed_slider.value))
                _write_teleop_commands(env, teleop_handles, teleop_state)
                playback_session.advance(controls)

                physics_batch = playback_session.physics_state()
                for entry in scene_entries["value"]:
                    phys = physics_batch[int(entry["runtime_env_idx"])].astype(np.float64)
                    mujoco.mj_setState(entry["model"], entry["data"], phys, state_spec)
                    # 显示模型只做正运动学（算出 geom_xpos/geom_xmat 供渲染）。
                    # 不用 mj_forward：它会顺带跑碰撞和约束求解，在视觉场景上纯属浪费，
                    # 而且视觉模型本来就不该出现在任何碰撞路径里——物理碰撞始终由
                    # backend 的物理模型负责，这里的 data 只用于显示。
                    mujoco.mj_kinematics(entry["model"], entry["data"])
                    entry["scene"].update(entry["data"])
                # 只跟一个目标：逐 slot 调用会把不同机器人的位移混进同一个 pending。
                if follow_state["enabled"]:
                    _follow_entry = _pick_follow_entry(
                        scene_entries["value"], display_mode["value"], env_idx["value"]
                    )
                    if _follow_entry is not None:
                        _update_follow_camera(_follow_entry, server, follow_state)

                # Real-time pacing
                target_dt = controls.target_dt(ctrl_dt)
                elapsed = time.perf_counter() - t0
                if target_dt - elapsed > 0:
                    time.sleep(target_dt - elapsed)

    except KeyboardInterrupt:
        print("\n[play_viser] Shutting down.")
    finally:
        _close_scene_entries(scene_entries["value"])


# --------------------------------------------------------------------------- #
# Hydra entry point                                                           #
# --------------------------------------------------------------------------- #


def _build_play_args(cfg: DictConfig) -> PlayInteractiveArgs:
    return PlayInteractiveArgs(
        task=str(cfg.training.task_name),
        load_run=str(cfg.algo.load_run),
        checkpoint=(
            str(OmegaConf.select(cfg, "algo.checkpoint"))
            if OmegaConf.select(cfg, "algo.checkpoint") not in (None, -1, "-1")
            else None
        ),
        action_mode=str(cfg.interactive.action_mode),
        policy_obs_mode=str(cfg.interactive.policy_obs_mode),
        algo_log_name=str(cfg.algo.algo_log_name),
        log_root=(
            str(cfg.training.log_root)
            if OmegaConf.select(cfg, "training.log_root") is not None
            else None
        ),
        show_target_bodies=bool(cfg.interactive.show_target_bodies),
        show_reward_debug=bool(cfg.interactive.show_reward_debug),
        target_show_axes=bool(cfg.interactive.target_show_axes),
        target_body_names=str(cfg.interactive.target_body_names),
        target_max_bodies=int(cfg.interactive.target_max_bodies),
        target_marker_radius=float(cfg.interactive.target_marker_radius),
        target_axis_length=float(cfg.interactive.target_axis_length),
        target_marker_alpha=float(cfg.interactive.target_marker_alpha),
        reward_debug_show_velocity=bool(cfg.interactive.reward_debug_show_velocity),
        reward_debug_lin_vel_scale=float(cfg.interactive.reward_debug_lin_vel_scale),
        reward_debug_ang_vel_scale=float(cfg.interactive.reward_debug_ang_vel_scale),
        reward_debug_show_connectors=bool(cfg.interactive.reward_debug_show_connectors),
        reward_debug_show_global_anchor=bool(cfg.interactive.reward_debug_show_global_anchor),
        camera_follow_body=bool(cfg.interactive.camera_follow_body),
        camera_focus_body_name=str(cfg.interactive.camera_focus_body_name),
        camera_height_offset=float(cfg.interactive.camera_height_offset),
        camera_distance=(
            float(cfg.interactive.camera_distance)
            if OmegaConf.select(cfg, "interactive.camera_distance") is not None
            else None
        ),
        camera_elevation=(
            float(cfg.interactive.camera_elevation)
            if OmegaConf.select(cfg, "interactive.camera_elevation") is not None
            else None
        ),
        camera_azimuth=(
            float(cfg.interactive.camera_azimuth)
            if OmegaConf.select(cfg, "interactive.camera_azimuth") is not None
            else None
        ),
        use_env_visual_model=bool(cfg.interactive.use_env_visual_model),
        speed=float(OmegaConf.select(cfg, "interactive.speed", default=1.0)),
        start_paused=bool(OmegaConf.select(cfg, "interactive.start_paused", default=False)),
    )


def _parse_cli(argv: Sequence[str]) -> tuple[str, list[str]]:
    """Split ``--algo`` from the Hydra overrides passed to this script."""
    parser = argparse.ArgumentParser(
        prog="play_viser.py",
        description="Open a browser (viser) viewer for a policy playback config.",
    )
    parser.add_argument(
        "--algo",
        choices=SUPPORTED_INTERACTIVE_ALGOS,
        default="ppo",
        help="Config group to read; selects conf/<algo> and its algo runtime.",
    )
    parser.add_argument("overrides", nargs=argparse.REMAINDER, help="Hydra overrides.")
    namespace = parser.parse_args(list(argv))
    overrides = [str(item) for item in namespace.overrides]
    if overrides and overrides[0] == "--":
        overrides = overrides[1:]
    return str(namespace.algo), overrides


def main(argv: Sequence[str] | None = None) -> None:
    algo, overrides = _parse_cli(sys.argv[1:] if argv is None else argv)
    cfg = _compose_interactive_config(algo, overrides)
    if str(cfg.training.sim_backend) != "mujoco":
        raise ValueError("play_viser.py only supports MuJoCo backend; use task=<task>/mujoco.")
    play_viser(_build_play_args(cfg), cfg, algo=algo)


if __name__ == "__main__":
    main()
