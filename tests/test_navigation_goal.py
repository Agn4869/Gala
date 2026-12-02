from math import pi

import pytest

from gala.navigation.goal import GoalController, Pose2D, wrap_angle


def test_approach_is_bounded():
    command = GoalController().command(Pose2D(0, 0, 0), Pose2D(2, 0, 0))
    assert command.phase == "approach"
    assert command.forward_mps == pytest.approx(0.25)
    assert command.yaw_rate_radps == 0


def test_turn_before_walking():
    command = GoalController().command(Pose2D(0, 0, pi / 2), Pose2D(2, 0, 0))
    assert command.phase == "turn"
    assert command.forward_mps == 0
    assert command.yaw_rate_radps < 0


def test_align_and_stop():
    controller = GoalController()
    goal = Pose2D(1, 0, pi / 2)
    assert controller.command(Pose2D(1, 0, 0), goal).phase == "align"
    command = controller.command(goal, goal)
    assert (command.forward_mps, command.yaw_rate_radps, command.phase) == (0, 0, "at_goal")


def test_angle_wrap_and_invalid_pose():
    assert wrap_angle(2 * pi) == pytest.approx(0)
    with pytest.raises(ValueError):
        GoalController().command(Pose2D(float("nan"), 0, 0), Pose2D(0, 0, 0))
