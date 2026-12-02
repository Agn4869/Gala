# Architecture

Task Manager -> Navigation / Dexterous Hand -> Whole Body -> HoloMotion -> PD -> MuJoCo / G1.

Perception provides object and robot state. Navigation computes a target standing pose; the motion adapter converts it to the verified HoloMotion command format. Hand control is separate initially. Keep upstream HoloMotion unchanged. Verify model version, observation history, masks, coordinate frames, action scaling and control frequency before connecting the simulator. No direct hardware commands in the first milestone.
