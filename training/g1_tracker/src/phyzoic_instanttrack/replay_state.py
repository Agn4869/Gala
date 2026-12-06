"""Write one InstantTrack frame to a committed native replay scene."""

from contextlib import ExitStack
import json

import torch
from instanttrack.mdp import unflatten_state
from instanttrack.rotations import mat_to_quat, mv3, so3_exp
from simapp import physics, simulation


_ROOT_WIDTH = 13
_JOINT_COUNT = 29
_ROBOT_WIDTH = _ROOT_WIDTH + 2 * _JOINT_COUNT
_PAYLOAD_WIDTH = 12
_PELVIS = ('humanoid::pelvis',)
_PAYLOAD = ('payload',)


def _env_origin():
    layout = json.loads(physics.layout_json())
    origins = layout.get('env_origins')
    if origins is None:
        origins = json.loads(simulation.info_json()).get('env_origins', [[0.0, 0.0, 0.0]])
    origin = torch.tensor(origins, dtype=torch.float32, device='cpu')
    if origin.shape != (1, 3) or not torch.isfinite(origin).all():
        raise RuntimeError('Native replay requires one finite XYZ environment origin.')
    return origin


def _open_view(stack, field, names, width, *, access):
    view = stack.enter_context(physics.create_state_view({
        'version': 2,
        'access': access,
        'dtype': 'float32',
        'layout': 'env_major_packed',
        'selection_value_layout': 'dense_env',
        'entries': [{'field': field, 'entity_names': list(names)}],
    }))
    if view.shape != (1, width) or view.dtype != 'float32' or view.device.lower() != 'cpu':
        raise RuntimeError(
            f'Native replay field {field!r} requires a CPU float32 view of shape (1, {width}); '
            f'got {view.device} {view.dtype} {view.shape}.'
        )
    entry, = view.metadata['entries']
    if (entry['field'] != field or tuple(entry['entity_names']) != names
            or entry['offset'] != 0 or entry['width'] != width):
        raise RuntimeError(f'Native replay field {field!r} resolved an unexpected range: {entry!r}.')
    return view


class ReplayStateWriter:
    """Bind the single CPU environment of the committed native replay host."""

    def __init__(self, joint_names, box):
        names = tuple(joint_names)
        if len(names) != _JOINT_COUNT or len(set(names)) != _JOINT_COUNT:
            raise ValueError(f'Native replay requires {_JOINT_COUNT} distinct trajectory joint names.')
        joints = tuple(f'humanoid::{name}' for name in names)
        self._row_width = _ROBOT_WIDTH + (_PAYLOAD_WIDTH if box else 0)
        self._origin = _env_origin()

        with ExitStack() as stack:
            with ExitStack() as read_stack:
                com_view = _open_view(read_stack, 'body_com_local_position', _PELVIS, 3, access='read')
                self._pelvis_com = torch.empty((1, 3), dtype=torch.float32, device='cpu')
                com_view.read_into(self._pelvis_com.numpy())
            self._pelvis_view, self._pelvis, self._pelvis_array = self._bind_write(
                stack, 'body_rigid_state', _PELVIS, _ROOT_WIDTH
            )
            self._q_view, self._q, self._q_array = self._bind_write(
                stack, 'joint_position', joints, _JOINT_COUNT
            )
            self._qd_view, self._qd, self._qd_array = self._bind_write(
                stack, 'joint_velocity', joints, _JOINT_COUNT
            )
            self._payload_view = None
            if box:
                self._payload_view, self._payload, self._payload_array = self._bind_write(
                    stack, 'body_rigid_state', _PAYLOAD, _ROOT_WIDTH
                )
            self._views = stack.pop_all()

    @staticmethod
    def _bind_write(stack, field, names, width):
        view = _open_view(stack, field, names, width, access='write')
        buffer = torch.empty(view.shape, dtype=torch.float32, device='cpu')
        return view, buffer, buffer.numpy()

    @torch.no_grad()
    def write(self, state):
        """Apply one trajectory row. The caller synchronizes rendering."""
        if (not isinstance(state, torch.Tensor) or state.device.type != 'cpu'
                or state.dtype != torch.float32 or state.shape != (1, self._row_width)):
            raise ValueError(f'Expected a CPU float32 trajectory tensor of shape (1, {self._row_width}).')

        position, rotation, linear, angular, q, qd = unflatten_state(state[:, :_ROBOT_WIDTH])
        # Public state stores the link pose and the COM velocity in the Z-up world frame.
        com_velocity = linear + torch.linalg.cross(angular, mv3(rotation, self._pelvis_com), dim=-1)
        self._pack_root(self._pelvis, position, mat_to_quat(rotation), com_velocity, angular)
        self._q.copy_(q)
        self._qd.copy_(qd)
        if self._payload_view is not None:
            payload = state[:, _ROBOT_WIDTH:]
            payload_rotation = mat_to_quat(so3_exp(payload[:, 3:6]))
            self._pack_root(self._payload, payload[:, :3], payload_rotation, payload[:, 6:9], payload[:, 9:12])

        self._pelvis_view.write_from(self._pelvis_array)
        self._q_view.write_from(self._q_array)
        self._qd_view.write_from(self._qd_array)
        if self._payload_view is not None:
            self._payload_view.write_from(self._payload_array)

    def _pack_root(self, target, position, quat_wxyz, linear, angular):
        torch.add(position, self._origin, out=target[:, :3])
        target[:, 3:6] = quat_wxyz[:, 1:]
        target[:, 6] = quat_wxyz[:, 0]
        target[:, 7:10] = linear
        target[:, 10:13] = angular

    def close(self):
        """Release native views while the owning host is active."""
        self._views.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
