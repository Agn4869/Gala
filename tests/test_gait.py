from math import pi
import pytest

from gala.navigation.goal import MotionCommand
from gala.whole_body.gait import FivePointGait, LinkPose

Q = (1.,0.,0.,0.)
STAND = tuple(LinkPose(p,Q) for p in [
    (0.,0.,0.8), (0.,0.25,0.55), (0.,-0.25,0.55),
    (0.,0.10,0.05), (0.,-0.10,0.05),
])
WALK = MotionCommand(.2,0.,"approach")
STOP = MotionCommand(0.,0.,"at_goal")


def test_stationary_preview():
    g = FivePointGait(STAND)
    assert g.preview(STOP) == (STAND,)*5
    assert g.settled


def test_preview_is_nonmutating_and_stance_is_fixed():
    g = FivePointGait(STAND)
    frames = g.preview(WALK)
    assert len(frames) == 5 and all(len(f)==5 for f in frames)
    assert all(f[4] == STAND[4] for f in frames)
    assert frames[-1][3].position[2] > STAND[3].position[2]
    assert g.poses() == STAND
    assert g.advance(WALK) == frames[0]


def test_alternation_and_stop():
    g = FivePointGait(STAND)
    for _ in range(40):
        g.advance(WALK)
    assert g.poses()[0].position[0] > .1
    assert g.feet[0].position[0] > 0
    for _ in range(150):
        g.advance(STOP)
    assert g.settled
    pose = g.poses()
    assert g.preview(STOP) == (pose,)*5
    assert pose[3].position[2] == pytest.approx(STAND[3].position[2])
    assert pose[3].position[0] == pytest.approx(pose[4].position[0],abs=.002)


def test_turn_changes_orientation_and_keeps_unit_quaternions():
    g = FivePointGait(STAND)
    for _ in range(40):
        g.advance(MotionCommand(0.,.4,"turn"))
    assert g.poses()[0].quaternion[3] > 0
    for p in g.poses():
        assert sum(v*v for v in p.quaternion) == pytest.approx(1.)
    assert g.poses()[0].position == STAND[0].position


def test_invalid_command():
    g = FivePointGait(STAND)
    with pytest.raises(ValueError):
        g.preview(MotionCommand(float("nan"),0.,"approach"))
