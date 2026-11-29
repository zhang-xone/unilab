"""基座脚下地面高度必须向地形采样器要，而不是拿两个 base_z 相减。

背景：``sensors["base_pos"]``（base_link 的 framepos）实测比 backend 的 qpos 视图
高约 0.155*up_z，所以 ``base_pos_z - _scan_base`` 反推出的地面比真实地面高同样的量。

注意这条偏移**不能**统一抹掉：``wheel_world_z`` 也是用 ``sensors["base_pos"]``
算的，两者必须同参考系，所以 ``wheel_air_height`` 用单独的
``info["wheel_ground_z"] = base_pos_z - _scan_base``。``ground_z`` 保留真实地形
高度给别的项用。详见 ``test_balance_infantry_wheel_air_height.py``。
"""

import numpy as np

from unilab.envs.locomotion.common.height_scan import terrain_height_below_base


class _FakeBackend:
    def __init__(self, base_pos: np.ndarray) -> None:
        self._base_pos = base_pos

    def get_base_pos(self) -> np.ndarray:
        return self._base_pos


class _FakeSampler:
    def __init__(self, heights: np.ndarray) -> None:
        self._heights = heights
        self.calls: list[np.ndarray] = []

    def sample_height(self, xy: np.ndarray) -> np.ndarray:
        self.calls.append(np.asarray(xy).copy())
        return self._heights


class _FakeEnv:
    def __init__(self, base_pos: np.ndarray, sampler: _FakeSampler | None) -> None:
        self._backend = _FakeBackend(base_pos)
        self._cfg = None
        self._terrain_surface_sampler = sampler


def test_returns_sampler_height_not_base_z_minus_height():
    base_pos = np.array([[1.0, 2.0, -0.388], [-3.0, 0.5, 0.272]])
    # 真实地面：采样器给的就是答案，不需要任何减法
    sampler = _FakeSampler(np.array([-0.607, 0.032]))
    env = _FakeEnv(base_pos, sampler)

    assert np.allclose(terrain_height_below_base(env), [-0.607, 0.032])
    # 采样点必须是基座自己的 xy
    np.testing.assert_allclose(sampler.calls[0], [[1.0, 2.0], [-3.0, 0.5]])


def test_falls_back_to_zero_without_sampler():
    env = _FakeEnv(np.array([[0.0, 0.0, 0.4]]), None)
    assert np.allclose(terrain_height_below_base(env), [0.0])


def test_handles_empty_batch():
    env = _FakeEnv(np.zeros((0, 3)), _FakeSampler(np.zeros((0,))))
    assert terrain_height_below_base(env).shape == (0,)