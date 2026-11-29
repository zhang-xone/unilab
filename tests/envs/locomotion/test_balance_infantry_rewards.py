"""BalanceInfantry 奖励注册回归：yaml 里有权重、代码里必须真的有实现。

回归背景：``wheel_power`` 在 yaml 里配了 -0.03，但函数没注册进 ``_reward_fns``，
``run_reward_dispatch`` 会静默跳过（``name not in fns``），奖励从未生效。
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
