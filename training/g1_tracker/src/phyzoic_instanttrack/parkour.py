"""Build stationary parkour obstacles in the native Phyzoic scene."""
import json
import math
import os
from dataclasses import replace
from pathlib import Path

from phyzoiclab.assets import AssetInitialStateCfg, RigidObjectCfg
from phyzoiclab.sensors import ContactSensorCfg

from .settings import z_up_host


def orient_obstacles(backend, terrain):
    from phyzoiclab.sim.pose import editor_euler
    for item in terrain['obstacles']:
        pitch, yaw = item.get('pitch',0.)/2, item.get('yaw',0.)/2
        if not (pitch or yaw):
            continue
        quat = (-math.sin(yaw)*math.sin(pitch),math.cos(yaw)*math.sin(pitch),
                math.sin(yaw)*math.cos(pitch),math.cos(yaw)*math.cos(pitch))
        if not backend.api.actor_set(backend.world_name,item['name'],'rotation',list(editor_euler(quat))):
            raise RuntimeError('Could not orient native obstacle '+item['name'])


def add_terrain(cfg, evaluate):
    if not z_up_host():
        raise ValueError('The parkour scenes require the Z-up Phyzoic Lab.')
    scene = json.loads(Path(os.environ['PHYZOIC_IT_TERRAIN']).read_text(encoding='utf-8'))
    entities = dict(cfg.entities)
    sensors = []
    if evaluate:
        for label, targets in scene.get('ground_sensors', {}).items():
            name = 'ground_' + label
            entities[name] = ContactSensorCfg(name=name, prim_path='ground', filter_paths=tuple(targets),
                                              track_forces=False)
            sensors.append(name)
    for item in scene['obstacles']:
        name = item['name']
        half_yaw = item.get('yaw', 0.) / 2
        half_pitch = item.get('pitch', 0.) / 2
        cy, sy = math.cos(half_yaw), math.sin(half_yaw)
        cp, sp = math.cos(half_pitch), math.sin(half_pitch)
        entities[name] = RigidObjectCfg(
            name=name, prim_path='/main/Scene/' + name, primitive='box', static=True,
            track_state=False, friction=1., size=tuple(item['size']), color=tuple(item['color']),
            init_state=AssetInitialStateCfg(pos=tuple(item['center']),
                                           rot=(-sy*sp, cy*sp, sy*cp, cy*cp)))
        if evaluate:
            for label, targets in item['sensors'].items():
                key = name + '_' + label
                entities[key] = ContactSensorCfg(name=key, prim_path=name, filter_paths=tuple(targets),
                                                track_forces=False)
                sensors.append(key)
    return replace(cfg, entities=entities), scene, sensors
