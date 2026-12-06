"""Standard-library-only launch configuration; imported before the host."""
from pathlib import Path
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SIM_ROOT = Path('C:/Program Files/Phyzoic/Phyzoic 2026b')


def configure_surface_contacts():
    os.environ.setdefault('PHYZOIC_IT_CONTACT_URDF',str(ROOT/'data/g1_description/g1_surface_contacts.urdf'))
    if _uses_legacy_solver_options():
        os.environ.setdefault('PHYZOIC_IT_CONTACT_TIME','.003')
    os.environ.setdefault('PHYZOIC_IT_CONTACT_SUBSTEPS','16')


def configure_host(root):
    """Use the Lab bundled with the selected host, including its matching world-frame contract."""
    root = Path(root)
    source = root/'PhyzoicLab/source/phyzoiclab'
    manifest = json.loads((root/'versionInfo/components.json').read_text(encoding='utf-8-sig'))
    version = next(item['buildVersion'] for item in manifest['components'] if item['name']=='phyzoic')
    if source.is_dir():
        sys.path.insert(0,str(source))
    # The Z-up SDK validates gravity in sim_adapter; check the actual bundled contract.
    adapter = source/'phyzoiclab/sim/sim_adapter.py'
    z_up = adapter.is_file() and 'requires Z-up' in adapter.read_text(encoding='utf-8')
    os.environ['PHYZOIC_IT_UP_AXIS']='z' if z_up else 'y'
    os.environ['PHYZOIC_IT_BUILD']=version
    return dict(build=version, up_axis=os.environ['PHYZOIC_IT_UP_AXIS'], lab_source=str(source))


def z_up_host():
    return os.environ.get('PHYZOIC_IT_UP_AXIS')=='z'


def _uses_legacy_solver_options():
    build = tuple(int(part) for part in os.environ.get('PHYZOIC_IT_BUILD', '0').split('.'))
    return build < (26, 0, 2, 2605)


def simulation_settings(device='cuda:0', headless=True):
    substeps=int(os.environ.get('PHYZOIC_IT_CONTACT_SUBSTEPS',4))
    if substeps < 1:
        raise ValueError('The number of physical substeps must be positive.')
    solver_options = dict(njmax=1024, nconmax=256, contact_capacity_budget_mib=2048,
                          integrator='implicitfast')
    # Newer hosts choose the executor through device and use native contact settings.
    if _uses_legacy_solver_options():
        solver_options.update(use_mujoco_cpu=device == 'cpu', use_cpu=device == 'cpu',
                              use_mujoco_contacts=True)
    return dict(dt=.02/substeps, render_interval=substeps, device=device,
                headless=headless, execution_mode='direct', execution_substeps=1,
                solver_options=solver_options)


def scene_settings(num_envs=1):
    return dict(num_envs=num_envs, env_spacing=3.0, replicate_physics=True)
