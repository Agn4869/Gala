"""Ground-truth-only MuJoCo measurements for diagnostics and task scoring."""

from math import hypot

import mujoco
import numpy as np

from gala.task_manager.fetch_coke import TaskObservation


class GroundTruthObserver:
    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.door_q = model.joint("fridge_door_hinge").qposadr[0]
        self.can_body = model.body("coke_can").id
        self.can_geom = model.geom("coke_can_geom").id
        self.handle_geom = model.geom("fridge_handle").id
        self.handle_body = model.body("fridge_door").id
        self.wrist_body = model.body("right_wrist_yaw_link").id
        self.pelvis_body = model.body("pelvis").id
        def under_right_wrist(body_id: int) -> bool:
            while body_id > 0:
                if body_id == self.wrist_body:
                    return True
                body_id = int(model.body_parentid[body_id])
            return False

        self.hand_geoms = {i for i in range(model.ngeom)
                           if under_right_wrist(int(model.geom_bodyid[i]))
                           and model.geom_contype[i] != 0}
        self.hold_since = None

    def observe(self, data: mujoco.MjData) -> TaskObservation:
        can = data.xpos[self.can_body]
        handle = data.geom_xpos[self.handle_geom]
        wrist = data.xpos[self.wrist_body]
        pelvis = data.xpos[self.pelvis_body]
        door_angle = float(data.qpos[self.door_q])
        handle_contact = False
        can_grasp_groups = set()
        for contact in data.contact:
            pair = {contact.geom1, contact.geom2}
            handle_contact |= self.handle_geom in pair and bool(pair & self.hand_geoms)
            if self.can_geom in pair:
                for geom in pair & self.hand_geoms:
                    body_name = self.model.body(self.model.geom_bodyid[geom]).name
                    for group in ("thumb", "index", "middle"):
                        if f"right_{group}_" in body_name or f"right_hand_{group}" in body_name:
                            can_grasp_groups.add(group)
        can_contact = "thumb" in can_grasp_groups and bool(can_grasp_groups & {"index", "middle"})
        off_shelf = float(can[2] - 0.061) > 0.90
        outside = bool(can[0] < 1.07 or abs(can[1]) > 0.36)
        held = can_contact and off_shelf and outside
        self.hold_since = (data.time if self.hold_since is None else self.hold_since) if held else None
        hold_s = 0.0 if self.hold_since is None else data.time - self.hold_since
        upright = bool(pelvis[2] >= 0.45 and data.xmat[self.pelvis_body, 8] >= 0.5)
        return TaskObservation(
            time_s=float(data.time),
            fridge_visible=True,  # simulator truth, never a vision claim
            at_standoff=hypot(pelvis[0] - 0.35, pelvis[1]) <= 0.15,
            handle_reached=np.linalg.norm(wrist - handle) <= 0.06,
            handle_contact=handle_contact,
            door_angle_rad=door_angle,
            coke_visible=door_angle >= 1.0472,
            coke_reached=np.linalg.norm(wrist - can) <= 0.08,
            coke_contact=can_contact,
            coke_outside_fridge=outside,
            coke_off_shelf=off_shelf,
            stable_hold_s=hold_s,
            robot_upright=upright,
        )
