"""``compute_airborne_mask``：真正离地 = 两轮 + base + 所有腿部连杆都无接触。

回归背景：``was_in_flight`` 曾经只查左右轮和 base_box，腿部的 14 个接触传感器
完全不参与。结果是"腿撑地/蹭地、轮子离地"也会被判成腾空，飞行类奖励被提前点亮。
"""

import numpy as np
import pytest

from unilab.envs.locomotion.balance_infantry.jumpvf import (
    LEG_CONTACT_SENSOR_FIELDS,
    compute_airborne_mask,
)


def test_all_off_is_airborne() -> None:
    mask = compute_airborne_mask(
        wheel_contact_force=np.zeros((2, 2)),
        body_contact_force=np.zeros(2),
        leg_contact_forces=np.zeros((2, len(LEG_CONTACT_SENSOR_FIELDS))),
    )
    assert mask.tolist() == [True, True]


def test_wheel_touching_not_airborne() -> None:
    mask = compute_airborne_mask(
        wheel_contact_force=np.array([[0.0, 30.0], [0.0, 0.0]]),
        body_contact_force=np.zeros(2),
        leg_contact_forces=np.zeros((2, len(LEG_CONTACT_SENSOR_FIELDS))),
    )
    assert mask.tolist() == [False, True]


def test_body_touching_not_airborne() -> None:
    mask = compute_airborne_mask(
        wheel_contact_force=np.zeros((1, 2)),
        body_contact_force=np.array([5.0]),
        leg_contact_forces=np.zeros((1, len(LEG_CONTACT_SENSOR_FIELDS))),
    )
    assert mask.tolist() == [False]


@pytest.mark.parametrize("leg_index", [0, 6, len(LEG_CONTACT_SENSOR_FIELDS) - 1])
def test_any_leg_touching_not_airborne(leg_index: int) -> None:
    """轮子全离地，但只要有一条腿接触，就不算离地。"""
    legs = np.zeros((2, len(LEG_CONTACT_SENSOR_FIELDS)))
    legs[1, leg_index] = 8.0
    mask = compute_airborne_mask(
        wheel_contact_force=np.zeros((2, 2)),
        body_contact_force=np.zeros(2),
        leg_contact_forces=legs,
    )
    assert mask.tolist() == [True, False]


def test_light_leg_touch_ignored() -> None:
    """阈值以下（<1 N）的接触不算着地，避免数值噪声把腾空判死。"""
    legs = np.zeros((1, len(LEG_CONTACT_SENSOR_FIELDS)))
    legs[0, 0] = 0.5
    mask = compute_airborne_mask(
        wheel_contact_force=np.zeros((1, 2)),
        body_contact_force=np.zeros(1),
        leg_contact_forces=legs,
    )
    assert mask.tolist() == [True]


def test_legs_none_keeps_old_behaviour() -> None:
    mask = compute_airborne_mask(
        wheel_contact_force=np.zeros((1, 2)),
        body_contact_force=np.zeros(1),
        leg_contact_forces=None,
    )
    assert mask.tolist() == [True]


def test_sensor_field_list_matches_robot_xml() -> None:
    """14 个腿部接触传感器必须都在机器人 XML 里存在（否则 get_sensor_data 会抛错）。"""
    from pathlib import Path

    xml = (
        Path(__file__).resolve().parents[3]
        / "src/unilab/assets/robots/balance_infantry/balance_infantry.xml"
    ).read_text()
    for name in LEG_CONTACT_SENSOR_FIELDS:
        assert f'name="{name}"' in xml, f"XML 里缺少传感器 {name}"
    assert len(LEG_CONTACT_SENSOR_FIELDS) == 14