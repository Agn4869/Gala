"""Visual-only staging and camera framing for single G1 demonstrations."""
import json
from pathlib import Path

import numpy as np


def display_urdf(physics_urdf):
    path = Path(physics_urdf)
    display = path.with_name('g1_showcase.urdf')
    return str(display) if path.name == 'g1_surface_contacts.urdf' and display.is_file() else str(path)


class ShowcaseView:
    def __init__(self, positions, *, terrain=False, box=False, task=None):
        positions = np.asarray(positions, dtype=float)
        self.xy = positions[:, :2]
        self.span = np.linalg.norm(np.ptp(self.xy, axis=0))
        self.center = (self.xy.min(axis=0) + self.xy.max(axis=0)) * .5
        self.floor_height = positions[0, 2]
        self.terrain = terrain
        self.box = box
        # A symmetric 0.5-second window keeps steps from shaking the camera.
        padded = np.pad(positions, ((12, 12), (0, 0)), mode='edge')
        kernel = np.ones(25) / 25
        self.path = np.column_stack([np.convolve(padded[:, axis], kernel, mode='valid') for axis in range(3)])
        self.offset = np.array((1.70, -1.81, 1.15))
        if box:
            self.offset = np.array((1.12, -2.12, 1.03))
        if terrain and self.span > 1.8:
            self.offset = np.array((1.23, -2.85, 1.48))
        if task == 'gate':
            # Look through the opening so the near post does not hide the torso.
            self.offset = np.array((2.58, -1.60, 1.23))
        if 1.1 < self.span < 1.55:
            self.offset *= 1.23

    def camera(self, frame):
        row = self.path[min(frame, len(self.path) - 1)]
        xy = self.center if self.span < 1.55 else row[:2]
        if 1.1 < self.span < 1.55:
            xy = (self.center + row[:2]) * .5
        target = np.array([*xy, .78])
        if self.terrain:
            target[2] += .70 * max(0., min(.65, row[2] - self.floor_height))
        if self.box:
            target[:2] += [.16, .03]
        return target + self.offset, target

    def stage(self, backend):
        api, world = backend.api, backend.world_name

        for name, pos, size, color in self.cuboids():
            props = dict(position=pos, length=size[0], width=size[1], height=size[2])
            if not api.actor_create(world, name, 'Cuboid', json.dumps(props)) or not api.actor_set(world, name, 'color', color):
                raise RuntimeError(f'Could not author native display object {name}: {api.last_error}')

    def cuboids(self):
        # This visual Cuboid aligns with the top of the physical ground at z=0.
        yield 'ShowcaseFloor', [0., 0., -.05], [100., 100., .10], [.24, .215, .19, 1.]
        displacement = self.xy[-1] - self.xy[0]
        distance = np.linalg.norm(displacement)
        if distance <= 1.4:
            return
        direction = displacement / distance
        side = np.array([-direction[1], direction[0]])
        for i in range(int(distance) + 2):
            pos = self.xy[0] + i * direction + .90 * side
            yield f'ShowcaseMark{i}', [*pos, .0006], [.055, .12, .001], [.32, .29, .26, 1.]

    @staticmethod
    def hide_grid(backend):
        api = backend.api
        ok, names = api.world_get('/main', 'actorNames')
        if not ok:
            raise RuntimeError('Cannot enumerate the native ground visual.')
        names = names.split(',') if isinstance(names, str) else names
        for name in {str(x).strip() for x in names} & {'地面', 'ground'}:
            if not api.actor_set('/main', name, 'visible', False):
                raise RuntimeError(f'Could not hide the grid for {name}')
