"""Kinematic five-keypoint walking references; simulation only.

World-frame positions (metres), WXYZ unit quaternions and the official
pelvis/left wrist/right wrist/left ankle/right ankle ordering. This is not a
balance controller: physical feasibility must be checked with HoloMotion.
"""
from copy import deepcopy
from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, pi, sin, sqrt

from gala.navigation.goal import MotionCommand

Vec3 = tuple[float, float, float]
Quat = tuple[float, float, float, float]
LINK_NAMES = ("pelvis", "left_wrist_yaw_link", "right_wrist_yaw_link",
              "left_ankle_roll_link", "right_ankle_roll_link")
DT = 0.02
HORIZON = 5


def _yaw(q: Quat) -> float:
    w, x, y, z = q
    return atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


def _rotate_xy(x: float, y: float, yaw: float):
    return cos(yaw)*x - sin(yaw)*y, sin(yaw)*x + cos(yaw)*y


def _rotate_quat(q: Quat, angle: float) -> Quat:
    c, s = cos(angle/2), sin(angle/2)
    w, x, y, z = q
    return c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w


def _smooth(u: float) -> float:
    return u*u*u*(10 + u*(-15 + 6*u))


def _mix(a, b, u):
    return tuple(x + u*(y-x) for x, y in zip(a, b))


@dataclass(frozen=True)
class LinkPose:
    position: Vec3
    quaternion: Quat

    def __post_init__(self):
        if len(self.position) != 3 or len(self.quaternion) != 4:
            raise ValueError("expected xyz and WXYZ")
        if not all(isfinite(v) for v in (*self.position, *self.quaternion)):
            raise ValueError("nonfinite pose")
        n = sqrt(sum(v*v for v in self.quaternion))
        if abs(n-1) > 1e-4:
            raise ValueError("quaternion must be unit length")


@dataclass(frozen=True)
class GaitConfig:
    step_time: float = 0.65
    swing_height: float = 0.035
    max_forward: float = 0.25
    max_yaw_rate: float = 0.5
    stop_tolerance: float = 0.002

    def __post_init__(self):
        if not all(isfinite(v) and v > 0 for v in vars(self).values()):
            raise ValueError("positive finite gait parameters required")
        if self.step_time < 0.3 or self.max_forward*self.step_time > 0.25:
            raise ValueError("unsupported step duration or displacement")
        if self.max_yaw_rate*self.step_time > 0.5:
            raise ValueError("unsupported turn per step")


@dataclass
class _Step:
    foot: int
    start: LinkPose
    finish: LinkPose
    foot_yaw_delta: float
    root_start: Vec3
    root_end: Vec3
    yaw_start: float
    yaw_end: float
    elapsed: float = 0.0


class FivePointGait:
    """Alternating swing feet with fixed world-frame stance references.

    Initialize from measured stable standing poses on a flat surface.
    Commands are latched for a complete step; zero command completes an
    active swing and brings both feet to the final nominal stance.
    preview() does not mutate state; advance() commits reference time.
    """
    def __init__(self, standing: tuple[LinkPose, ...], config: GaitConfig | None = None):
        if len(standing) != 5:
            raise ValueError("five standing poses required")
        self.config = config or GaitConfig()
        self.initial = tuple(standing)
        self.root = standing[0].position
        self.yaw = self.initial_yaw = _yaw(standing[0].quaternion)
        self.local_offsets = []
        for p in standing:
            dx, dy, dz = (a-b for a,b in zip(p.position, self.root))
            x, y = _rotate_xy(dx, dy, -self.yaw)
            self.local_offsets.append((x,y,dz))
        self.feet = [standing[3], standing[4]]
        self.foot_yaws = [self.yaw, self.yaw]
        self.next_foot = 0
        self.step: _Step | None = None

    def _nominal(self, index: int, root: Vec3, yaw: float) -> LinkPose:
        x,y,z = self.local_offsets[index]
        dx,dy = _rotate_xy(x,y,yaw)
        p = (root[0]+dx, root[1]+dy, root[2]+z)
        return LinkPose(p, _rotate_quat(self.initial[index].quaternion, yaw-self.initial_yaw))

    def _bounded(self, command: MotionCommand):
        v, w = command.forward_mps, command.yaw_rate_radps
        if not isfinite(v) or not isfinite(w):
            raise ValueError("nonfinite motion command")
        return max(0.0,min(v,self.config.max_forward)), max(-self.config.max_yaw_rate,min(w,self.config.max_yaw_rate))

    def _begin(self, v: float, w: float) -> bool:
        T = self.config.step_time
        yaw_end = self.yaw+w*T
        if abs(v) > 1e-8 or abs(w) > 1e-8:
            dx,dy = _rotate_xy(v*T,0.0,(self.yaw+yaw_end)/2)
            root_end = (self.root[0]+dx,self.root[1]+dy,self.root[2])
            foot = self.next_foot
        else:
            root_end = self.root
            yaw_end = self.yaw
            errors = []
            for i in range(2):
                target = self._nominal(i+3, root_end, yaw_end)
                a,b = self.feet[i].position,target.position
                errors.append(hypot(a[0]-b[0],a[1]-b[1]) + abs(self.foot_yaws[i]-yaw_end)*0.1)
            foot = max(range(2),key=errors.__getitem__)
            if errors[foot] <= self.config.stop_tolerance:
                return False
        finish = self._nominal(foot+3,root_end,yaw_end)
        self.step = _Step(foot,self.feet[foot],finish,yaw_end-self.foot_yaws[foot],
                          self.root,root_end,self.yaw,yaw_end)
        return True

    @property
    def settled(self) -> bool:
        """Reference is stationary with both feet close to final stance."""
        if self.step is not None:
            return False
        for i, foot in enumerate(self.feet):
            target = self._nominal(i+3,self.root,self.yaw)
            a,b = foot.position,target.position
            if hypot(a[0]-b[0],a[1]-b[1])+abs(self.foot_yaws[i]-self.yaw)*0.1 > self.config.stop_tolerance:
                return False
        return True

    def poses(self) -> tuple[LinkPose, ...]:
        root,yaw = self.root,self.yaw
        feet = self.feet.copy()
        if self.step is not None:
            s = self.step
            u = min(1.0,s.elapsed/self.config.step_time)
            h = _smooth(u)
            root = _mix(s.root_start,s.root_end,h)
            yaw = s.yaw_start + h*(s.yaw_end-s.yaw_start)
            x,y,z = _mix(s.start.position,s.finish.position,h)
            feet[s.foot] = LinkPose((x,y,z+self.config.swing_height*sin(pi*u)**2),
                                     _rotate_quat(s.start.quaternion,h*s.foot_yaw_delta))
        return tuple(self._nominal(i,root,yaw) for i in range(3)) + tuple(feet)

    def advance(self, command: MotionCommand, dt: float = DT) -> tuple[LinkPose, ...]:
        if not isfinite(dt) or dt < 0 or dt > self.config.step_time:
            raise ValueError("dt must be within one step")
        v,w = self._bounded(command)
        remaining = dt
        while remaining > 1e-10:
            if self.step is None and not self._begin(v,w):
                break
            s = self.step
            delta = min(remaining,self.config.step_time-s.elapsed)
            s.elapsed += delta
            remaining -= delta
            if s.elapsed >= self.config.step_time-1e-10:
                self.feet[s.foot] = s.finish
                self.foot_yaws[s.foot] = s.yaw_end
                self.root,self.yaw = s.root_end,s.yaw_end
                self.next_foot = 1-s.foot
                self.step = None
        return self.poses()

    def preview(self, command: MotionCommand) -> tuple[tuple[LinkPose, ...], ...]:
        future = deepcopy(self)
        return tuple(future.advance(command,DT) for _ in range(HORIZON))
