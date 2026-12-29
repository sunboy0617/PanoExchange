#!/usr/bin/env python3
"""Run one bundled example without the original dataset or training caches."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example', choices=['carla_night', 'carla_3agent', 'carla_4agent'], required=True)
    parser.add_argument('--stage', choices=['all', 'stage1', 'stage2'], default='all')
    parser.add_argument('--settings', type=Path, default=Path(os.environ.get('PANOEXCHANGE_SETTINGS', ROOT / '.local/runtime.json')))
    parser.add_argument('--output-dir', default='outputs/demos')
    parser.add_argument('--cache-dir', default='cache/demos')
    parser.add_argument('--stage1-checkpoint')
    parser.add_argument('--stage2-checkpoint')
    parser.add_argument('--check-inputs', action='store_true', help='Validate the bundled input only; no weights or GPU required')
    args = parser.parse_args()
    example = ROOT / 'examples' / args.example
    profile = json.loads((example / 'demo.json').read_text())
    settings_path = args.settings.resolve()
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    python = settings.get('stage2_python', sys.executable)
    command = [python, '-u', '-m', 'panoexchange.pipelines.infer', '--case', str(example / 'case.json')]
    if args.check_inputs:
        command.append('--check-inputs')
    else:
        if not settings:parser.error('Configure model paths and interpreters in --settings (see examples/README.md)')
        for stage in ['stage1', 'stage2']:
            checkpoint = getattr(args, stage + '_checkpoint') or settings.get(profile[stage + '_checkpoint_key'])
            if not checkpoint:parser.error('Missing model setting: ' + profile[stage + '_checkpoint_key'])
            command += ['--' + stage + '-checkpoint', checkpoint]
        command += ['--stage', args.stage, '--output-dir', args.output_dir, '--cache-dir', args.cache_dir]
        for key in ['stage1_steps', 'steps', 'stage1_seed', 'seed', 'pers_guidance', 'pano_guidance']:
            command += ['--' + key.replace('_', '-'), str(profile[key])]
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1', PANOEXCHANGE_SETTINGS=str(settings_path))
    subprocess.run(command, cwd=ROOT, env=env, check=True)

if __name__ == '__main__':
    main()
