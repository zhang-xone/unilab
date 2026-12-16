"""共享地形渲染：多个 env 共用同一个 MjModel 时，地形只画一份、机器人不错开。

回归背景（实测）：viser.max_envs=16 时每个 slot 都独立建一套场景再按
``render_spacing=1.0`` 网格错开，而地形是 82 m × 34 m 的整张 hfield，
于是 16 张地形互相重叠。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

play_viser = pytest.importorskip("play_viser")

_TINY_XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="robot" pos="0 0 0.5">
      <freejoint/>
      <geom name="torso" type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_shared_model_renders_one_terrain_without_offsets():
    model = object()
    layout = play_viser._plan_env_layout([model] * 16, spacing=1.0)
    assert len(layout) == 16
    assert all(np.allclose(slot["offset"], (0.0, 0.0, 0.0)) for slot in layout)
    # 只有 slot 0 画世界几何（地形/地板），其余只画机器人
    assert layout[0]["skip_world_geoms"] is False
    assert all(slot["skip_world_geoms"] for slot in layout[1:])
    # 地板平面也只有 slot 0 画
    assert layout[0]["render_plane"] is True
    assert all(slot["render_plane"] is False for slot in layout[1:])


def test_distinct_models_fall_back_to_grid_layout():
    models = [object() for _ in range(4)]
    layout = play_viser._plan_env_layout(models, spacing=3.0)
    offsets = [slot["offset"] for slot in layout]
    assert offsets[0] == (0.0, 0.0, 0.0)
    assert any(np.linalg.norm(np.asarray(o)) > 1e-9 for o in offsets[1:])
    assert all(slot["skip_world_geoms"] is False for slot in layout)


def test_single_model_is_not_treated_as_shared():
    layout = play_viser._plan_env_layout([object()], spacing=1.0)
    assert layout[0]["skip_world_geoms"] is False
    np.testing.assert_allclose(layout[0]["offset"], (0, 0, 0))


def test_empty_layout():
    assert play_viser._plan_env_layout([], spacing=1.0) == []


# --------------------------------------------------------------------------
# 场景层：skip_world_geoms 只留 body 上的 geom
# --------------------------------------------------------------------------


class _SceneNs:
    def __init__(self):
        self.added = []

    def set_up_direction(self, _):
        pass

    def add_box(self, name, **kwargs):
        self.added.append(("box", name))
        return _HandleStub()

    def add_grid(self, name, **kwargs):
        self.added.append(("grid", name))
        return _HandleStub()


class _HandleStub:
    def __init__(self):
        self.position = None
        self.wxyz = None

    def remove(self):
        pass


class _ServerStub:
    def __init__(self):
        self.scene = _SceneNs()

    def atomic(self):
        class _Ctx:
            def __enter__(self_inner):
                return None

            def __exit__(self_inner, *exc):
                return False

        return _Ctx()


def test_scene_skips_world_geoms_when_asked():
    mujoco = pytest.importorskip("mujoco")
    from unilab.visualization.viser_scene import MujocoViserScene

    model = mujoco.MjModel.from_xml_string(_TINY_XML)
    server = _ServerStub()
    scene = MujocoViserScene(server, model, skip_world_geoms=True)
    built = sorted(scene._handles.keys())
    world_geoms = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) == 0]
    assert world_geoms, "测试模型里应该有 world geom（地板）"
    assert not set(built) & set(world_geoms)
    assert len(built) == model.ngeom - len(world_geoms)
