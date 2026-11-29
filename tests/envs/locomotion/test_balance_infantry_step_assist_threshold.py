"""前向测距辅助（step_height_assist）的坡道阈值回归。

台阶与坡道是两种不同的"前方地形抬高"几何：
- 台阶是**离散立面**：射线打到立面时 ``rf_h ≈ 0``，任何合理阈值都触发；
- 坡道是**连续斜面**：``rf_h = h_base / tanθ``，能否触发完全由阈值决定。

所以只有**坡道**需要单独阈值（``step_height_assist_threshold_slope``），
台阶沿用原有的 ``step_height_assist_threshold``。这里锁定两条不变量：
1. ``None`` 必须真的沿用台阶值（不是被当成 0 关掉）；
2. ``0.0`` 必须只关坡道，台阶照常。
"""

from __future__ import annotations

import numpy as np
import pytest

from unilab.envs.locomotion.balance_infantry.jumpvf import resolve_step_assist_threshold
from unilab.envs.locomotion.common.commands import (
    STEP_ASSIST_SLOPE_TYPES,
    STEP_ASSIST_STAIR_TYPES,
    Commands,
)


def test_none_inherits_stair_value() -> None:
    stair = np.array([True, False, False])
    slope = np.array([False, True, False])
    thr = resolve_step_assist_threshold(0.8, None, stair, slope)
    np.testing.assert_allclose(thr, [0.8, 0.8, 0.8])


def test_slope_gets_its_own_value() -> None:
    stair = np.array([True, True, False, False])
    slope = np.array([False, False, True, True])
    thr = resolve_step_assist_threshold(0.8, 1.5, stair, slope)
    np.testing.assert_allclose(thr, [0.8, 0.8, 1.5, 1.5])


def test_zero_disables_only_slope() -> None:
    """0.0 只关坡道，台阶仍然生效——这是 None 与 0 的关键区别。"""
    stair = np.array([True, False])
    slope = np.array([False, True])
    thr = resolve_step_assist_threshold(0.8, 0.0, stair, slope)
    np.testing.assert_allclose(thr, [0.8, 0.0])
    rf_h = np.array([0.05, 0.05])
    hit = (rf_h > 0) & (rf_h < thr)
    np.testing.assert_array_equal(hit, np.array([True, False]))


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="形状不一致"):
        resolve_step_assist_threshold(0.8, None, np.zeros(3, bool), np.zeros(4, bool))


def test_commands_defaults_cover_stairs_and_slopes() -> None:
    cmd = Commands()
    types = set(cmd.step_height_assist_terrain_types)
    assert set(STEP_ASSIST_STAIR_TYPES) <= types
    assert set(STEP_ASSIST_SLOPE_TYPES) <= types
    # 默认不改变现有行为：坡道沿用台阶阈值
    assert cmd.step_height_assist_threshold_slope is None