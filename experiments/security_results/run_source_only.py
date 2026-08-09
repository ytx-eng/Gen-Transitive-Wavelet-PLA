"""Run 3 attacks on Source-only baseline ckpt."""
import sys
import os
import json
import shutil
import subprocess
import time
from pathlib import Path

_BUNDLE_ROOT = Path(__file__).resolve().parents[2]
ROOT = _BUNDLE_ROOT
ATTACKS_DIR = _BUNDLE_ROOT / 'attacks'
OUT_DIR = _BUNDLE_ROOT / 'results' / 'tables'
OUT_DIR.mkdir(parents=True, exist_ok=True)

CKPT = 'stage4_source_only.pth'
PROTO = 'stage4_source_only_prototypes.pth'
METHOD = 'SourceOnly'

ATTACKS = [
    ('explanation', 'run_explanation_backdoor.py', 'attack_explanation_backdoor.json'),
    ('datafree', 'run_datafree_backdoor.py', 'attack_datafree_backdoor.json'),
    ('collusion', 'run_collusion_impersonation.py', 'attack_collusion_impersonation.json'),
]

results = {}
for attack, script, orig_json in ATTACKS:
    out_json = OUT_DIR / f'attack_{attack}_{METHOD}.json'
    if out_json.exists():
        out_json.unlink()

    cmd = [
        'python', str(ATTACKS_DIR / script),
        '--ckpt', str(ROOT / 'checkpoints' / CKPT),
        '--prototypes_ckpt', str(ROOT / 'checkpoints' / PROTO),
        '--data_root', str(_BUNDLE_ROOT / 'data' / 'wisig'),
        '--max_per_file', '2',
        '--num_classes', '50',
        '--target_device', '1',
    ]
    if attack == 'explanation':
        cmd += ['--source_device', '4', '--poison_rate', '0.1', '--trigger_source', 'explained', '--trigger_strength', '0.05', '--num_bands', '3']
    elif attack == 'datafree':
        cmd += ['--source_device', '4', '--steps', '50', '--trigger_eps', '0.08', '--mode', 'input']
    elif attack == 'collusion':
        cmd += ['--attacker_device', '4', '--malicious_rx', '6', '7', '8', '9', '10', '11', '--collusion_strength', '0.6']

    print(f'\n=== {METHOD} × {attack} ===')
    t0 = time.time()
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUTF8'] = '1'
    result = subprocess.run(cmd, cwd=str(ATTACKS_DIR), capture_output=True, text=True, errors='replace', env=env)
    dt = time.time() - t0
    print(f'[Time] {dt:.1f}s')

    orig = OUT_DIR / orig_json
    if result.returncode == 0 and orig.exists():
        shutil.copy(orig, out_json)
        with open(out_json) as f:
            data = json.load(f)
        r = data.get('results', {})
        print(f'  Results: {list(r.keys())[:5]}')
        results[f'{METHOD} × {attack}'] = data
    else:
        err = (result.stderr or '')[-300:]
        out = (result.stdout or '')[-300:]
        print(f'[ERROR] rc={result.returncode}')
        print(f'stderr: {err}')
        print(f'stdout: {out}')
        results[f'{METHOD} × {attack}'] = {'error': err, 'stdout': out}

# Save summary
summary_path = OUT_DIR / f'attack_{METHOD}_summary.json'
with open(summary_path, 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(f'\n[OK] Summary: {summary_path}')
