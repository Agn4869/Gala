"""Author the native world used by InstantTrack case playback.

This module deliberately authors scene data only. Playback state, cameras and
presentation-only geometry belong to the replay controller.
"""
import json
import math
from pathlib import Path
import time

from phyzoiclab.sim.pose import editor_euler


def _quat(item):
    half_yaw = float(item.get("yaw", 0.0)) / 2.0
    half_pitch = float(item.get("pitch", 0.0)) / 2.0
    cy, sy = math.cos(half_yaw), math.sin(half_yaw)
    cp, sp = math.cos(half_pitch), math.sin(half_pitch)
    return (-sy * sp, cy * sp, sy * cp, cy * cp)


def _box(scene, name, position, size, color, *, static, mass=1., friction=1.):
    actor = scene.create(name, 'PhysicsModelBox', dict(position=position, objectPosition=position,
                                                       geomSize=size, mass=mass, mu=friction, isStatic=static))
    actor.set('color', color)
    return actor


def _settle_robot(app):
    deadline = time.monotonic() + .30
    while True:
        app.update()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(.01, remaining))


def stage_scene(app, motion_dir, model_path, terrain, box):
    """Create and return ``/main/Scene`` populated for a native replay.

    ``terrain`` is the parsed parkour layout (or ``None``); ``box`` indicates
    an object-conditioned case. The case directory may contain lift/place
    metadata with a ``table`` tuple ``(x, y, height, width, depth)``.
    """
    from simapp import app as project_api, scene as scene_api

    world = '/main/Scene'
    scene = scene_api.get(world) if scene_api.contains(world) else scene_api.create(world)
    if not scene_api.is_z_up():
        raise RuntimeError('The current Phyzoic replay SDK requires a Z-up world.')
    model = Path(model_path).resolve()
    project_api.import_file(model.parent)
    robot = scene.create('humanoid', 'PhysicsModelComplex', {
        'asset_path': f'prc:/{model.parent.name}/{model.name}',
        '_alignType': 'origin', 'position': (0., 0., .76), 'objectPosition': (0., 0., .76),
        'enableSelfCollisions': False,
    })
    _settle_robot(app)
    robot.set('fixBaseMode', '2')
    _settle_robot(app)

    if box:
        _box(scene, 'payload', (.44, .04, .18), (.30, .32, .36), (.9, .49, .12),
             static=False, mass=1.5)
        for name in ('lift.json', 'place.json'):
            path = motion_dir / name
            if path.is_file():
                table = json.loads(path.read_text(encoding='utf-8')).get('table')
                if table is not None:
                    x, y, height, width, depth = table
                    _box(scene, 'landing_table', (x, y, height/2), (width, depth, height),
                         (.23, .51, .68), static=True, friction=.9)
                break

    if terrain:
        for item in terrain['obstacles']:
            actor = _box(scene, item['name'], item['center'], item['size'], item['color'], static=True)
            if item.get('pitch') or item.get('yaw'):
                actor.set('rotation', editor_euler(_quat(item)))
    return scene


def commit_scene(app, scene):
    """Pump async PhysicsModelComplex stages, then compile the native world."""
    from simapp import simulation

    for _ in range(32):
        app.update()
    simulation.commit(scene.path)
    # Start publishes solver buffers. Pause before presenting recorded poses.
    simulation.start()
    simulation.pause()
    simulation.synchronize()
