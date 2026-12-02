# Five-point gait baseline

Simulation-only candidate, not a validated locomotion policy.

GoalController produces bounded forward velocity and yaw rate. FivePointGait
latches commands at step boundaries, alternates ankle swing, holds the stance
ankle fixed in the world, interpolates pelvis and swing positions smoothly,
and preserves nominal wrist offsets. Zero command finishes the current step
and aligns both feet to the final stance. A copied state produces the five
future frames at 20, 40, 60, 80, 100 ms without advancing the live generator.
reference.lower_reference converts the world poses to the existing lower
wrapper's tensor arguments; it does not use the boxing upper policy.

The initial pose must be measured in a stable flat-ground simulation. This
baseline does not solve contact dynamics, ZMP, lateral weight transfer,
collision avoidance, or model tracking error. A measured-state watchdog and
controlled stop/reset are required before using it in a physics loop. Never
send these outputs to hardware. The preview uses synthetic geometry.

## Local checks

    uv sync --extra dev
    uv run pytest
    uv run python experiments/preview_gait.py --output gait_preview.csv

## Server verification

Use Python 3.11 and the pinned upstream version documented in
holoboxing_reference.md, plus official matching lower assets. First run
upstream's official simulation. Then build the single-G1 MuJoCo scene,
validate standing references and lower inference, and inspect tracking error,
contact forces, falls, and clearance before testing walking or turning.
No GPU or physics verification is implied by these unit tests.
