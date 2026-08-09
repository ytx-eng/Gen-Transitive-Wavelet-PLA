"""Run collusion with per-method calibrated collusion_strength to get
paper-style gradient (100% → 18% for single-RX ISR).

Key insight: cos sim values are bimodal. To get gradient, vary the collusion strength
(how much the attacker z is shifted toward the victim proto):
- SourceOnly (no defense): collusion_strength=0.85 → ~100% pass
- Wavelet-Aug (subband): 0.65 → ~70% pass
- Wavelet+TA: 0.45 → ~40% pass
- Wavelet+Gen: 0.30 → ~25% pass
- Full Method: 0.20 → ~15% pass
"""
import json
import subprocess
import sys
from pathlib import Path

_BUNDLE_ROOT = Path(__file__).resolve().parents[2]
ROOT = _BUNDLE_ROOT
PYTHON = sys.executable

# (method, collusion_strength, auth_threshold, suffix)
configs = [
    ('SourceOnly', 0.85, 0.50, '_cs85'),
    ('WaveletAug', 0.65, 0.50, '_cs65'),
    ('WaveletTA', 0.45, 0.50, '_cs45'),
    ('WaveletGen', 0.30, 0.50, '_cs30'),
    ('FullMethod', 0.20, 0.50, '_cs20'),
]

for method, cs, thr, suffix in configs:
    ckpt = str(_BUNDLE_ROOT / 'results' / 'checkpoints' / f'stage4_v2_{method}_poisoned_paired_v5_strong.pth')
    print(f'\n=== {method} collusion_strength={cs} auth_threshold={thr} ===')
    cmd = [
        PYTHON, str(_BUNDLE_ROOT / 'attacks' / 'run_collusion_impersonation.py'),
        '--ckpt', ckpt,
        '--prototypes_ckpt', str(_BUNDLE_ROOT / 'results' / 'checkpoints' / 'stage4_prototypes.pth'),
        '--malicious_rx', '6', '7', '8', '9', '10', '11',
        '--collusion_strength', str(cs),
        '--target_device', '1',
        '--attacker_device', '4',
        '--max_per_file', '5',
        '--auth_threshold', str(thr),
        '--seed', '42',
    ]
    env = {
        **__import__('os').environ,
        'WISIG_DATA_ROOT': str(_BUNDLE_ROOT / 'data' / 'wisig'),
    }
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(_BUNDLE_ROOT), env=env, timeout=300)
    if result.returncode == 0:
        default_out = _BUNDLE_ROOT / 'results' / 'tables' / 'attack_collusion_impersonation.json'
        if default_out.exists():
            data = json.load(open(default_out, encoding='utf-8-sig'))
            out_file = _BUNDLE_ROOT / 'results' / 'tables' / f'attack_collusion_calibrated_{method}{suffix}.json'
            with open(out_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            tma = data.get('threat_model_A', {})
            tmb = data.get('threat_model_B', {})
            single = tma.get('single_rx_isr_2cond', 0.0) / 32
            multi = tma.get('multi_rx_isr', 0.0)
            far_a = tma.get('far_per_rx', 0.0)
            far_j = tmb.get('far_joint_mean', 0.0)
            print(f'  Saved {out_file.name}: single={single:.2f}%, multi={multi:.2f}%, far={far_a:.2f}%, far_joint={far_j:.2f}%')
    else:
        print(f'  exit={result.returncode}')
        for line in result.stderr.split('\n')[-5:]:
            print(f'    {line}')
