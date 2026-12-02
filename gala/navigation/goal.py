"""Simulation-only planar goal controller, independent of the gait backend."""
from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, pi, sin


def wrap_angle(value: float) -> float:
    return (value + pi) % (2 * pi) - pi


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class MotionCommand:
    forward_mps: float
    yaw_rate_radps: float
    phase: str


@dataclass(frozen=True)
class GoalController:
    position_tolerance: float = 0.10
    yaw_tolerance: float = pi / 18
    max_forward: float = 0.25
    max_yaw_rate: float = 0.5
    position_gain: float = 0.5
    yaw_gain: float = 1.5
    turn_threshold: float = pi / 9

    def __post_init__(self) -> None:
        for value in vars(self).values():
            if not isfinite(value) or value <= 0:
                raise ValueError("controller parameters must be finite and positive")
        if self.yaw_tolerance >= pi or self.turn_threshold >= pi / 2:
            raise ValueError("invalid angular tolerances")

    def command(self, current: Pose2D, goal: Pose2D) -> MotionCommand:
        if not all(isfinite(v) for p in (current, goal) for v in vars(p).values()):
            raise ValueError("poses must be finite")
        dx, dy = goal.x - current.x, goal.y - current.y
        distance = hypot(dx, dy)
        if distance <= self.position_tolerance:
            error = wrap_angle(goal.yaw - current.yaw)
            if abs(error) <= self.yaw_tolerance:
                return MotionCommand(0.0, 0.0, "at_goal")
            return MotionCommand(0.0, self._turn(error), "align")
        error = wrap_angle(atan2(dy, dx) - current.yaw)
        if abs(error) > self.turn_threshold:
            return MotionCommand(0.0, self._turn(error), "turn")
        speed = min(self.max_forward, self.position_gain * distance) * cos(error)
        return MotionCommand(speed, self._turn(error), "approach")

    def _turn(self, error: float) -> float:
        return max(-self.max_yaw_rate, min(self.max_yaw_rate, self.yaw_gain * error))
