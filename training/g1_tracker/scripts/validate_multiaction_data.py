"""Validate the packaged, mixed-source 36-column G1 reference CSV library."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

FAMILIES = {
    'locomotion': ('walk', 'run', 'sprint'),
    'expressive': ('dance', 'taichi'),
    'combat': ('fight', 'boxing', 'guard', 'dodge'),
    'aerial': ('jump', 'cartwheel', 'hurdle'),
    'recovery': ('fallandgetup', 'getup', 'fall'),
    'obstacle': ('climb', 'gate', 'course', 'terrain'),
    'object_interaction': ('lift', 'place', 'box'),
}


def family(name):
    key = name.lower()
    for label, prefixes in FAMILIES.items():
        if key.startswith(prefixes):
            return label
    raise ValueError(f'Unclassified motion: {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('motion_dir', type=Path)
    args = parser.parse_args()
    files = sorted(args.motion_dir.glob('*.csv'))
    if len(files) != 41:
        parser.error(f'Expected the 40 LAFAN clips plus taichi_flow; found {len(files)}.')
    records = []
    total_seconds = 0.0
    for path in files:
        values = np.loadtxt(path, delimiter=',', dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 36 or values.shape[0] < 2:
            raise ValueError(f'{path.name}: expected at least two rows and 36 columns; got {values.shape}.')
        if not np.isfinite(values).all():
            raise ValueError(f'{path.name}: non-finite CSV values.')
        quat_norm = np.linalg.norm(values[:, 3:7], axis=1)
        if np.max(np.abs(quat_norm - 1.0)) > 2e-3:
            raise ValueError(f'{path.name}: root quaternion is not normalized.')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        seconds = (values.shape[0] - 1) / 30.0
        total_seconds += seconds
        records.append(dict(file=path.name, family=family(path.stem), source_fps=30,
                            frames=int(values.shape[0]), seconds=round(seconds, 4), sha256=digest))
    manifest = dict(format='G1 36-column CSV; XYZ metres, XYZW quaternion, 29 joint radians',
                    source_fps=30, resample_fps=50, clips=records,
                    total_source_hours=round(total_seconds / 3600, 5))
    output = args.motion_dir / 'manifest.json'
    output.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(clips=len(records), family_counts={f: sum(r['family'] == f for r in records)
                       for f in sorted({r['family'] for r in records})},
                       hours=manifest['total_source_hours'], manifest=str(output)), indent=2))


if __name__ == '__main__':
    main()
