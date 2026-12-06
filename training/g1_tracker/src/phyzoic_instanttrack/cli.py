"""Host-owning CLI. Keep this module free of numerical-library imports."""
import argparse
import hashlib
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
from .settings import ROOT, DEFAULT_SIM_ROOT, simulation_settings, scene_settings


def main():
    parser = argparse.ArgumentParser(description='InstantTrack v1.2 on Phyzoic')
    parser.add_argument('command', choices=('check', 'train', 'eval', 'play'))
    parser.add_argument('--sim-root', type=Path, default=DEFAULT_SIM_ROOT)
    parser.add_argument('--device', default='cuda:2')
    parser.add_argument('--num-envs', type=int, default=None)
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--loop', action='store_true', help='repeat the selected motion in play mode')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--onnx', type=Path, help='Evaluate a HoloMotion-profile ONNX with its source checkpoint')
    parser.add_argument('--phase-policies', type=Path,
                        help='JSON list of three trained policies for a continuous parkour evaluation or playback')
    parser.add_argument('--motion-dir', type=Path, default=ROOT / 'data/lafan1_g1')
    parser.add_argument('--clip', default=None)
    parser.add_argument('--box-task', choices=('lift', 'place'))
    parser.add_argument('--all-clips', action='store_true', help='evaluate every clip or cycle clips in looping playback')
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--record-every', type=int, default=5,
                        help='save a rollout state every N control steps (1 for jump analysis)')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--compile', action='store_true', dest='compile_updates')
    parser.add_argument('--cuda-graph', action='store_true')
    args, learner_args = parser.parse_known_args()
    requested_device = args.device
    # This host's MuJoCo-Warp executor commits logical cuda:0 even when
    # admitted cuda:N. Isolate the selected physical device before launch so
    # physics, Torch and their shared stream agree without using another GPU.
    if args.device.startswith('cuda:'):
        index = int(args.device.split(':')[1])
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        if visible:
            devices = visible.split(',')
            if index >= len(devices):
                parser.error('--device is outside CUDA_VISIBLE_DEVICES')
            selected = devices[index]
        else:
            selected = str(index)
        os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
        os.environ['CUDA_VISIBLE_DEVICES'] = selected
        args.device = 'cuda:0'
    if args.command != 'train' and learner_args:
        parser.error(f'Unknown arguments: {learner_args}')
    if args.command in ('eval', 'play') and args.checkpoint is None:
        parser.error('--checkpoint is required for learned-policy evaluation/playback')
    if args.phase_policies and (args.command not in ('eval','play') or args.all_clips or args.loop):
        parser.error('--phase-policies requires one uninterrupted eval or play')
    if args.loop and args.command != 'play':
        parser.error('--loop is only available in play mode')
    if args.all_clips and (args.command not in ('eval', 'play') or args.clip):
        parser.error('--all-clips is available for eval/play and cannot be combined with --clip')
    if args.all_clips and args.command == 'play' and not args.loop:
        parser.error('Cycling playback requires --loop')
    if args.steps < 1:
        parser.error('--steps must be positive')
    if args.record_every < 1:
        parser.error('--record-every must be positive')
    if not (ROOT / 'data/g1_description/g1_29dof.xml').exists():
        parser.error(f'Missing packaged G1 model: {ROOT / "data/g1_description/g1_29dof.xml"}')
    reference_files = sorted(args.motion_dir.glob('*.csv'))
    if not reference_files:
        parser.error(f'No motion CSV files in {args.motion_dir}')
    if args.box_task:
        if len(reference_files) != 1 or reference_files[0].stem != args.box_task:
            parser.error(f'Choose the paired {args.box_task} motion directory for --box-task {args.box_task}.')
        scene_path = reference_files[0].with_suffix('.json')
        if not scene_path.is_file() or json.loads(scene_path.read_text())['task'] != args.box_task:
            parser.error(f'Missing or mismatched box scene metadata: {scene_path}')
    n = args.num_envs or (len(reference_files) if args.all_clips and args.command == 'eval' else
                         128 if args.command == 'train' else 2 if args.command == 'check' and args.device != 'cpu' else 1)
    if n < 1:
        parser.error('--num-envs must be positive')
    if args.onnx and (args.command != 'eval' or args.device != 'cpu' or n != 1
                      or args.phase_policies or not args.onnx.is_file()):
        parser.error('--onnx requires CPU single-environment eval and an existing ONNX file.')
    if args.device == 'cpu' and n > 1:
        parser.error('The native MuJoCo CPU path supports one environment; select a CUDA device for parallel training.')
    if args.command == 'eval' and args.all_clips and n != len(reference_files):
        parser.error('--all-clips evaluation requires one environment per reference clip')
    if args.command in ('eval', 'play') and n != 1 and not (args.command == 'eval' and args.all_clips):
        parser.error('Policy eval/play currently run one environment; use check for parallel state validation.')
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
    run_dir = args.run_dir or ROOT / 'runs' / f'{args.command}-{stamp}'
    if args.command == 'train' and (run_dir / 'last.pt').exists() and not args.checkpoint:
        parser.error('This directory already contains a trained checkpoint; choose a new --run-dir or explicitly resume it.')
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.command == 'train':
        if args.clip:
            clip = args.motion_dir / f'{args.clip}.csv'
            if not clip.is_file() or Path(args.clip).name != args.clip:
                parser.error(f'Unknown motion clip: {args.clip}')
            reference_files = [clip]
        selected_dir = run_dir / 'motions'
        selected_dir.mkdir(exist_ok=True)
        names = {p.name for p in reference_files}
        other_clips = [p.name for p in selected_dir.glob('*.csv') if p.name not in names]
        if other_clips:
            parser.error(f'This run directory contains other reference clips: {other_clips}; choose a new --run-dir.')
        references = []
        for clip in reference_files:
            selected_clip = selected_dir / clip.name
            sha = hashlib.sha256(clip.read_bytes()).hexdigest()
            if selected_clip.exists() and hashlib.sha256(selected_clip.read_bytes()).hexdigest() != sha:
                parser.error(f'Saved reference differs: {clip.name}; use a new --run-dir for a changed motion library.')
            references.append(dict(file=clip.name, sha256=sha))
        # Validate the complete selection before mutating any saved reference.
        for clip in reference_files:
            selected_clip = selected_dir / clip.name
            if clip.resolve() != selected_clip.resolve():
                shutil.copy2(clip, selected_clip)
            if args.box_task:
                for suffix in ('.npz', '.json'):
                    src, dst = clip.with_suffix(suffix), selected_clip.with_suffix(suffix)
                    digest = hashlib.sha256(src.read_bytes()).hexdigest()
                    if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
                        raise ValueError(f'Changed box reference or scene: {src.name}')
                    if src.resolve() != dst.resolve():
                        shutil.copy2(src, dst)
                    references.append(dict(file=src.name, sha256=digest))
        terrain = args.motion_dir / 'parkour.json'
        if terrain.is_file():
            saved = selected_dir / terrain.name
            digest = hashlib.sha256(terrain.read_bytes()).hexdigest()
            if saved.exists() and hashlib.sha256(saved.read_bytes()).hexdigest() != digest:
                parser.error('Saved parkour terrain differs; choose a new run directory.')
            if terrain.resolve() != saved.resolve():
                shutil.copy2(terrain, saved)
            references.append(dict(file=terrain.name, sha256=digest))
        elif (selected_dir / 'parkour.json').exists():
            parser.error('This run already contains a parkour terrain; choose the matching motion directory.')
        manifest = args.motion_dir / 'manifest.json'
        if manifest.exists() and manifest.resolve() != (selected_dir / 'manifest.json').resolve():
            shutil.copy2(manifest, selected_dir / 'manifest.json')
        (run_dir / 'references.json').write_text(json.dumps(references, indent=2), encoding='utf-8')
        args.motion_dir = selected_dir.resolve()
    os.environ['PHYZOIC_IT_DEVICE'] = args.device
    terrain = args.motion_dir.resolve() / 'parkour.json'
    if terrain.is_file():
        os.environ['PHYZOIC_IT_TERRAIN'] = str(terrain)
    else:
        os.environ.pop('PHYZOIC_IT_TERRAIN', None)
    os.environ['PHYZOIC_IT_GUI'] = '1' if args.gui else '0'
    from .settings import configure_host,configure_surface_contacts,z_up_host
    host = configure_host(args.sim_root)
    if z_up_host() and (ROOT/'data/g1_description/g1_surface_contacts.urdf').is_file():
        configure_surface_contacts()
    from phyzoiclab.app import AppLauncher, build_simulation_config
    config = build_simulation_config(simulation_settings(args.device, not args.gui), scene_settings(n))
    (run_dir / 'launch.json').write_text(json.dumps(dict(
        command=args.command, sim_root=str(args.sim_root), device=args.device,
        requested_device=requested_device, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        num_envs=n, upstream='InstantTrack v1.2.0@0e3a596970408f5e129a3b252f60484011288493',
        physics='Phyzoic native; fixed friction/mass, noisy observations and resets',
        contact_robot=os.environ.get('PHYZOIC_IT_CONTACT_URDF'),
        contact_time_constant=os.environ.get('PHYZOIC_IT_CONTACT_TIME'),
        host=host, configuration=config), indent=2), encoding='utf-8')
    with AppLauncher(sim_root=args.sim_root, headless=not args.gui,
                     simulation_config=config, session_dir=Path(os.environ.get('PHYZOIC_G1_SESSIONS', ROOT / '.phyzoiclab/sessions'))) as launcher:
        import torch
        if args.device.startswith('cuda'):
            torch.cuda.set_device(args.device)
        elif args.command != 'train':
            # A single G1 observation/network is small; avoid a large CPU
            # thread pool's scheduling cost during interactive playback.
            torch.set_num_threads(1)
        print(f'[runtime] torch={torch.__version__} device={args.device} Phyzoic={args.sim_root}', flush=True)
        if args.command == 'train':
            from instanttrack.training.config import phyzoic_flags
            saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)['args'] if args.checkpoint else None
            flags = phyzoic_flags(args, n, run_dir, saved)
            sys.argv = ['instanttrack.train', *flags, *learner_args]
            runpy.run_module('instanttrack.train', run_name='__main__')
        else:
            from .validation import run
            run(args, n, run_dir, launcher)
    print(f'[saved] {run_dir}', flush=True)
    return 0
