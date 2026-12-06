"""A forward goal is latched in world coordinates at command time."""

from dataclasses import dataclass
from math import cos, hypot, isfinite, sin
from gala.navigation.goal import Pose2D, wrap_angle


@dataclass(frozen=True)
class ForwardTask:
    start: Pose2D
    distance: float

    def __post_init__(self):
        if not isfinite(self.distance) or self.distance < 0:
            raise ValueError("forward distance must be finite and non-negative")

    @property
    def goal(self):
        return Pose2D(
            self.start.x + self.distance * cos(self.start.yaw),
            self.start.y + self.distance * sin(self.start.yaw),
            self.start.yaw,
        )

    def measure(self, pose, speed):
        dx, dy = pose.x - self.start.x, pose.y - self.start.y
        progress = dx * cos(self.start.yaw) + dy * sin(self.start.yaw)
        error = hypot(self.goal.x - pose.x, self.goal.y - pose.y)
        steady = (
            error <= 0.10 and abs(wrap_angle(self.goal.yaw - pose.yaw)) <= 0.175 and speed <= 0.10
        )
        return progress, error, steady
