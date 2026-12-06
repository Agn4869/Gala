from math import pi
import pytest
from gala.navigation.goal import Pose2D
from gala.navigation.forward_task import ForwardTask


def test_forward_is_latched_at_command_heading_and_uses_world_error():
    task = ForwardTask(Pose2D(2.0, 1.0, pi / 2), 0.5)
    assert task.goal.y == pytest.approx(1.5)
    progress, error, steady = task.measure(Pose2D(2.0, 1.47, pi / 2), 0.02)
    assert progress == pytest.approx(0.47)
    assert error == pytest.approx(0.03)
    assert steady
    assert not task.measure(Pose2D(2.3, 1.5, pi / 2), 0.01)[2]
    assert not task.measure(task.goal, 0.3)[2]
    assert not task.measure(Pose2D(2.0, 1.5, 0.0), 0.01)[2]


@pytest.mark.parametrize("distance", [-1.0, float("nan"), float("inf")])
def test_invalid_command(distance):
    with pytest.raises(ValueError):
        ForwardTask(Pose2D(0, 0, 0), distance)
