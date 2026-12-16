# pyright: reportMissingImports=false
"""浏览器版 ``test_quantized_mix``：用 viser 在浏览器里跑量化 / 混合策略。

底层入口就是 ``test_quantized_mix.py --viser``；本脚本只是把参数固定成浏览器模式：

    uv run --no-sync scripts/play_viser_quantized_mix.py \
        --model logs/rsl_rl_sequence/BalanceInfantryV1JoystickFlat/<run>/model_9900.pt \
        --scene rmuc2027 --cmd_vel 1.0

浏览器打开 http://localhost:8080 （``--viser_port`` 可改，``--headless`` 走无窗口模式）。

约定:
  - 需要 ``uv sync --extra viser``。
  - 场景 ``rmuc2027`` 用 v0 资产里编译好的 ``scene_rmuc2027.mjb``（5.7 万 geom）做物理，
    浏览器渲染用同目录的 ``scene_rmuc2027_visual.xml``（191 geom），每帧 ``mj_setState``
    同步整状态；其余场景默认拿物理模型渲染。
  - 浏览器左侧有 ``手动指令`` 面板：vx / yaw / height 滑块、Jump、暂停、NN、自动跳跃、重置。
  - 键位和 ``scripts/play_viser.py`` 一致（pynput 全局钩子，viser 没有浏览器键盘 API）：
    T/G 前后、F/H 转向、J 跳、Y/U 高度、M 鼠标 yaw、Enter 清零、Space 暂停、
    Backspace 重置、K 自动跳跃；方向键等价 TGFH。要求浏览器和本进程在同一台机器/display；
    否则用面板滑块。
  - 训练用的 hfield 地形不在这里（viser 场景构建不支持 HFIELD）；台阶测试用
    ``--scene step`` / ``--scene box_pyramid``。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unilab.envs.locomotion.balance_infantryv1.quantize.test_quantized_mix import main


def _run(argv: list[str]) -> None:
    if "--headless" not in argv and "--viser" not in argv:
        argv = ["--viser", *argv]
    sys.argv = [sys.argv[0], *argv]
    main()


if __name__ == "__main__":
    _run(sys.argv[1:])
