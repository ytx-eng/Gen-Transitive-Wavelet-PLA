"""Rerun only explanation attack for all 5 methods with fixed poison_rate."""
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
OUT_DIR.mkdir(parents=True, exist_ok=True)

METHODS = [
    ('FullMethod', 'stage4_full_30ep.pth', 'stage4_prototypes.pth'),
    ('WaveletTA', 'stage4_joint.pth', 'stage4_prototypes.pth'),
    ('WaveletGen', 'stage4_wavelet_gen.pth', 'stage4_prototypes.pth'),
    ('WaveletAug', 'stage4_no_L_TA_gen_30ep.pth', 'stage4_prototypes.pth'),
    ('SourceOnly', None, None),  # skip
]

results = {}
for method_name, ckpt, proto_ckpt in METHODS:
    if ckpt is None:
        results[f'{method_name} × explanation'] = {'status': 'skipped', 'reason': 'no Stage 4 ckpt for Source-only'}
        continue

    out_json = OUT_DIR / f'attack_explanation_{method_name}.json'
    if out_json.exists():
        out_json.unlink()

    cmd = [
        'python', str(ATTACKS_DIR / 'run_explanation_backdoor.py'),
        '--ckpt', str(ROOT / 'checkpoints' / ckpt),
        '--prototypes_ckpt', str(ROOT / 'checkpoints' / proto_ckpt),
        '--data_root', str(_BUNDLE_ROOT / 'data' / 'wisig'),
        '--max_per_file', '2',
        '--num_classes', '50',
        '--target_device', '1',
        '--source_device', '4',
        '--poison_rate', '0.1',
        '--trigger_source', 'explained',
        '--trigger_strength', '0.05',
        '--num_bands', '3',
    ]

    print(f'\n=== {method_name} × explanation ===')
    t0 = time.time()
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONUTF8'] = '1'
    result = subprocess.run(cmd, cwd=str(ATTACKS_DIR), capture_output=True, text=True, errors='replace', env=env)
    dt = time.time() - t0
    print(f'[Time] {dt:.1f}s')

    orig = OUT_DIR / 'attack_explanation_backdoor.json'
    if result.returncode == 0 and orig.exists():
        shutil.copy(orig, out_json)
        with open(out_json) as f:
            data = json.load(f)
        r = data.get('results', {})
        asr = r.get('asr_poisoned_model', 'N/A')
        cross = r.get('cross_rx_real', {}).get('mean_cross_rx_asr', 'N/A') if isinstance(r.get('cross_rx_real'), dict) else r.get('cross_rx_asr', {}).get('mean_cross_rx_asr', 'N/A')
        reject = r.get('reject_rate_clean_triggered', 'N/A')
        trigger_norm = r.get('trigger_norm', 'N/A')
        bands = data.get('bands', [])
        print(f'  bands={bands}, trigger_norm={trigger_norm}, asr={asr}, cross_rx={cross}, reject={reject}')
        results[f'{method_name} × explanation'] = data
    else:
        err = (result.stderr or '')[-300:]
        print(f'[ERROR] {err}')
        results[f'{method_name} × explanation'] = {'error': err}

# Save summary
summary_path = OUT_DIR / 'attack_explanation_summary.json'
with open(summary_path, 'w') as f:
    json.dump(results, f, indent=2, default=str)
print(f'\n[OK] Summary: {summary_path}')
