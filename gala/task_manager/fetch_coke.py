"""Measured-state contract and deterministic Fetch a Coke task monitor."""

from dataclasses import dataclass
from enum import Enum
from math import isfinite


class Stage(str, Enum):
    OBSERVE_FRIDGE = "observe_fridge"
    WALK_TO_FRIDGE = "walk_to_fridge"
    REACH_HANDLE = "reach_handle"
    OPEN_DOOR = "open_door"
    OBSERVE_COKE = "observe_coke"
    REACH_COKE = "reach_coke"
    GRASP_COKE = "grasp_coke"
    EXTRACT_AND_RETREAT = "extract_and_retreat"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass(frozen=True)
class SkillGoal:
    skill: Stage
    target_id: str
    frame_id: str
    timestamp_s: float
    confidence: float
    timeout_s: float

    def __post_init__(self):
        if not self.target_id or not self.frame_id or not isfinite(self.timestamp_s):
            raise ValueError("invalid goal identity or timestamp")
        if not (0 <= self.confidence <= 1) or self.timeout_s <= 0:
            raise ValueError("invalid confidence or timeout")


@dataclass(frozen=True)
class TaskObservation:
    time_s: float
    fridge_visible: bool = False
    at_standoff: bool = False
    handle_reached: bool = False
    handle_contact: bool = False
    door_angle_rad: float = 0.0
    coke_visible: bool = False
    coke_reached: bool = False
    coke_contact: bool = False
    coke_outside_fridge: bool = False
    coke_off_shelf: bool = False
    stable_hold_s: float = 0.0
    robot_upright: bool = True


@dataclass(frozen=True)
class SkillFeedback:
    stage: Stage
    status: str
    failure_reason: str | None
    measured_door_angle_rad: float
    coke_contact: bool
    time_s: float


class FetchCokeMonitor:
    """Only measurements can advance the task; no object poses are set here."""

    STAGES = tuple(s for s in Stage if s not in (Stage.COMPLETE, Stage.FAILED))
    TIMEOUT_S = {s: 20.0 for s in STAGES}

    def __init__(self):
        self.stage = Stage.OBSERVE_FRIDGE
        self.entered_s = 0.0
        self.failure_reason = None
        self.last_time_s = -1.0

    def update(self, obs: TaskObservation) -> SkillFeedback:
        if not isfinite(obs.time_s) or obs.time_s < self.last_time_s:
            raise ValueError("observation time must be finite and monotonic")
        self.last_time_s = obs.time_s
        if self.stage not in (Stage.COMPLETE, Stage.FAILED):
            if not obs.robot_upright:
                self.stage, self.failure_reason = Stage.FAILED, "robot_fell"
            elif obs.time_s - self.entered_s > self.TIMEOUT_S[self.stage]:
                self.stage, self.failure_reason = Stage.FAILED, "stage_timeout"
            else:
                passed = {
                    Stage.OBSERVE_FRIDGE: obs.fridge_visible,
                    Stage.WALK_TO_FRIDGE: obs.at_standoff,
                    Stage.REACH_HANDLE: obs.handle_reached,
                    Stage.OPEN_DOOR: obs.handle_contact and obs.door_angle_rad >= 1.0472,
                    Stage.OBSERVE_COKE: obs.coke_visible,
                    Stage.REACH_COKE: obs.coke_reached,
                    Stage.GRASP_COKE: obs.coke_contact and obs.coke_off_shelf,
                    Stage.EXTRACT_AND_RETREAT: (
                        obs.coke_contact and obs.coke_off_shelf and obs.coke_outside_fridge
                        and obs.stable_hold_s >= 2.0
                    ),
                }[self.stage]
                if passed:
                    index = self.STAGES.index(self.stage) + 1
                    self.stage = self.STAGES[index] if index < len(self.STAGES) else Stage.COMPLETE
                    self.entered_s = obs.time_s
        status = "failed" if self.stage is Stage.FAILED else "complete" if self.stage is Stage.COMPLETE else "running"
        return SkillFeedback(self.stage, status, self.failure_reason, obs.door_angle_rad,
                             obs.coke_contact, obs.time_s)


def parse_fetch_coke_instruction(text: str) -> Stage:
    normalized = "".join(text.lower().split())
    if ("冰箱" in normalized and ("可乐" in normalized or "coke" in normalized)) or (
        "fridge" in normalized and "coke" in normalized
    ):
        return Stage.OBSERVE_FRIDGE
    raise ValueError("unsupported task instruction")
