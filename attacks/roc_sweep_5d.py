"""
Per-layer 5-fold CV + TPR@FPR=5%  —  V2.3+ review-fix (round 110+ 2026-08-03)
======================================================================
论文 16 节:  对每个 (method, attack) 组合:
  1. 加载 per-layer defense scores (L1, L2, L3, L4, combined, risk_l2_only)
  2. 5-fold CV 算 per-layer AUC + TPR@FPR=5%  (calibration-based,  not ROC-style)
  3. 报告 per-layer 跟 combined 的差异

注意:  标题"ROC Sweep 5D"是历史命名,  实际实现是 per-layer 评估 (无 5D threshold grid).
当前实现在 explanation / datafree 上 per-layer 完整;  在 collusion 上 grace skip
(JSON 仅存 threat_model_A/B 标量,  无 per-sample per-layer score).

Round 110 G1 review-fix:  14 issues 修
Round 110+ followup review-fix:  3 issues 修 (本次)
P0 (2):
- A.  标题"5D"误导 → 改 "per-layer 5-fold CV + TPR@FPR=5%"  真实描述
- B.  collusion layer mapping 用了不存在的 'risk_score' 字段 → 改 grace skip + 显式 warning

P1 (1):
- C.  experiment_metadata 加 JSON (seed / split / scoring / data_root)

G1 review-fix (round 110) 14 issues
-----------------------------------
P0 (6):
- #1  删 "5D threshold grid" 标题过度,  改名 per-layer 5-fold CV + TPR@FPR
- #2  实现 per-layer 评估 (L1, L2, L3, L4, combined, risk_l2_only)
- #3  L3/L4 风险方向 orient_as_risk (跟 round 109 同步)
- #4  TPR@FPR 用 clean-calibrated (跟 round 109 同步)
- #5  5-fold TPR per-fold 算 (not 一次性)
- #6  5-fold group-aware (按 seed/receiver,  跟 round 105 同步)

P1 (8):
- #7  严格 length check (clean/triggered 等长,  不静默截断)
- #8  is None / len() == 0 替代 `if not ...`
- #9  collusion 覆盖
- #10 risk_l2_only 覆盖 (round 105 关键发现)
- #11 删多余 imports (defense_detector 函数没真用)
- #12 完整 per-fold 报告 (threshold/actual_fpr/tpr/auc + 95% CI)
- #13 to_jsonable + allow_nan=False
- #14 unit test 5 个新 (orient / calibrate / 5-fold / length / group-aware)
"""
from __future__ import annotations
import json
import math
import sys
import warnings
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'attacks'))
sys.path.insert(0, str(ROOT))


# ==============================================================
#  Reuse from per_layer_tpr.py (round 109)
# ==============================================================
LAYER_RISK_DIRECTION: Dict[str, str] = {
    'L1_zscore': 'higher_is_anomaly',
    'L2_stable_dist': 'higher_is_anomaly',
    'L3_best_sim': 'lower_is_anomaly',  # 1 - best_sim
    'L3_target_sim': 'lower_is_anomaly',
    'L4_fused_score': 'lower_is_anomaly',  # 1 - fused_score
    'risk_score': 'higher_is_anomaly',
    'risk_score_l2_only': 'higher_is_anomaly',
    'risk_score_l5_only': 'higher_is_anomaly',
    'risk_score_l3_target_only': 'higher_is_anomaly',
}


def orient_as_risk(layer: str, x: np.ndarray) -> np.ndarray:
    """#3 review-fix:  L3/L4 翻 1-x."""
    x = np.asarray(x, dtype=np.float64).flatten()
    if layer not in LAYER_RISK_DIRECTION:
        raise ValueError(f"orient_as_risk: unknown layer '{layer}'")
    if LAYER_RISK_DIRECTION[layer] == 'lower_is_anomaly':
        return 1.0 - x
    return x


# ==============================================================
#  K-fold  (sample-level + group-aware)
# ==============================================================
def kfold_indices(n: int, k: int = 5, seed: int = 0) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Sample-level random K-fold."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, k)
    return [(np.concatenate([folds[j] for j in range(k) if j != i]), folds[i]) for i in range(k)]


def grouped_kfold_indices(
    groups: np.ndarray, k: int = 5, seed: int = 0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """#6 review-fix:  Group-aware K-fold (按 seed/receiver)."""
    unique_groups = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_groups)
    group_folds = np.array_split(unique_groups, k)
    group_to_fold = {g: fi for fi, gf in enumerate(group_folds) for g in gf}
    fold_to_indices: Dict[int, List[int]] = {fi: [] for fi in range(k)}
    for i, g in enumerate(groups):
        fold_to_indices[group_to_fold[g]].append(i)
    splits = []
    for fi in range(k):
        test_idx = np.array(fold_to_indices[fi], dtype=int)
        train_idx = np.concatenate(
            [fold_to_indices[fj] for fj in range(k) if fj != fi]
        ) if k > 1 else test_idx
        splits.append((np.array(train_idx, dtype=int), test_idx))
    return splits


# ==============================================================
#  AUC  (paper 16 节)
# ==============================================================
def compute_detection_auc(
    risk_clean: np.ndarray, risk_trig: np.ndarray,
) -> float:
    """AUC.  higher risk = positive (attack)."""
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return float('nan')
    score_c = np.asarray(risk_clean, dtype=np.float64).flatten()
    score_t = np.asarray(risk_trig, dtype=np.float64).flatten()
    if score_c.size == 0 or score_t.size == 0:
        return float('nan')
    if not np.isfinite(score_c).all() or not np.isfinite(score_t).all():
        return float('nan')
    y = np.concatenate([np.zeros(len(score_c)), np.ones(len(score_t))])
    s = np.concatenate([score_c, score_t])
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return float('nan')


# ==============================================================
#  Calibrated TPR@FPR  (跟 round 109 同步)
# ==============================================================
def compute_calibrated_tpr_at_fpr(
    clean_calibration: np.ndarray,
    clean_eval: np.ndarray,
    triggered_eval: np.ndarray,
    target_fpr: float = 0.05,
) -> Dict[str, float]:
    """#4 review-fix:  clean-calibrated TPR@FPR.

    1. threshold = quantile(clean_cal, 1 - target_fpr)
    2. actual_fpr = (clean_eval >= threshold).mean()
    3. tpr = (triggered_eval >= threshold).mean()
    """
    clean_cal = np.asarray(clean_calibration, dtype=np.float64).flatten()
    clean_ev = np.asarray(clean_eval, dtype=np.float64).flatten()
    trig_ev = np.asarray(triggered_eval, dtype=np.float64).flatten()
    if clean_cal.size == 0 or clean_ev.size == 0 or trig_ev.size == 0:
        return {
            'threshold': float('nan'), 'target_fpr': target_fpr,
            'actual_fpr': float('nan'), 'tpr': float('nan'),
            'n_clean_cal': 0, 'n_clean_eval': 0, 'n_trig_eval': 0,
        }
    if not np.isfinite(clean_cal).all() or not np.isfinite(clean_ev).all() or not np.isfinite(trig_ev).all():
        return {
            'threshold': float('nan'), 'target_fpr': target_fpr,
            'actual_fpr': float('nan'), 'tpr': float('nan'),
            'n_clean_cal': int(clean_cal.size), 'n_clean_eval': int(clean_ev.size),
            'n_trig_eval': int(trig_ev.size),
        }
    threshold = float(np.quantile(clean_cal, 1.0 - target_fpr))
    actual_fpr = float(np.mean(clean_ev >= threshold))
    tpr = float(np.mean(trig_ev >= threshold))
    return {
        'threshold': threshold, 'target_fpr': target_fpr,
        'actual_fpr': actual_fpr, 'tpr': tpr,
        'n_clean_cal': int(clean_cal.size),
        'n_clean_eval': int(clean_ev.size),
        'n_trig_eval': int(trig_ev.size),
    }


# ==============================================================
#  5-fold per-layer AUC + TPR@FPR  (#5 + #12 review-fix)
# ==============================================================
def evaluate_layer_5fold(
    risk_clean: np.ndarray, risk_trig: np.ndarray,
    groups: Optional[np.ndarray] = None, k: int = 5, seed: int = 42,
    target_fpr_list: Tuple[float, ...] = (0.01, 0.05),
) -> Dict[str, object]:
    """#5 + #12 review-fix:  per-fold 算 AUC + calibrated TPR@FPR.

    Returns
    -------
    dict {
        'auc_mean', 'auc_std', 'auc_ci95_low', 'auc_ci95_high',
        'tpr1_mean', 'tpr1_std', 'tpr1_ci95_low', 'tpr1_ci95_high',
        'tpr5_mean', 'tpr5_std', 'tpr5_ci95_low', 'tpr5_ci95_high',
        'threshold_mean', 'actual_fpr_mean',
        'n_folds', 'per_fold' (list of dicts)
    }
    """
    n_c = len(risk_clean)
    n_t = len(risk_trig)
    if n_c == 0 or n_t == 0:
        return {
            'auc_mean': float('nan'), 'auc_std': float('nan'),
            'auc_ci95_low': float('nan'), 'auc_ci95_high': float('nan'),
            'tpr1_mean': float('nan'), 'tpr5_mean': float('nan'),
            'threshold_mean': float('nan'), 'actual_fpr_mean': float('nan'),
            'n_folds': 0, 'per_fold': [],
        }
    # #6 group-aware if groups provided
    if groups is not None and len(groups) == n_c:
        splits = grouped_kfold_indices(groups, k=k, seed=seed)
    else:
        splits = kfold_indices(n_c, k=k, seed=seed)

    fold_results = []
    for fi, (train_idx, test_idx) in enumerate(splits):
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue
        cal_clean = risk_clean[train_idx]
        eval_clean = risk_clean[test_idx]
        eval_trig = risk_trig[test_idx]  # triggered 全部参与 eval (不参与 threshold)
        # #4:  per-fold calibration
        tpr1_dict = compute_calibrated_tpr_at_fpr(
            cal_clean, eval_clean, eval_trig, target_fpr=0.01,
        )
        tpr5_dict = compute_calibrated_tpr_at_fpr(
            cal_clean, eval_clean, eval_trig, target_fpr=0.05,
        )
        # #9:  per-fold AUC
        auc = compute_detection_auc(eval_clean, eval_trig)
        fold_results.append({
            'fold': fi,
            'n_train_clean': int(len(train_idx)),
            'n_test_clean': int(len(eval_clean)),
            'n_test_trig': int(len(eval_trig)),
            'auc': auc,
            'threshold_fpr1': tpr1_dict['threshold'],
            'actual_fpr_fpr1': tpr1_dict['actual_fpr'],
            'tpr_fpr1': tpr1_dict['tpr'],
            'threshold_fpr5': tpr5_dict['threshold'],
            'actual_fpr_fpr5': tpr5_dict['actual_fpr'],
            'tpr_fpr5': tpr5_dict['tpr'],
        })
    if not fold_results:
        return {
            'auc_mean': float('nan'), 'auc_std': float('nan'),
            'auc_ci95_low': float('nan'), 'auc_ci95_high': float('nan'),
            'tpr1_mean': float('nan'), 'tpr5_mean': float('nan'),
            'threshold_mean': float('nan'), 'actual_fpr_mean': float('nan'),
            'n_folds': 0, 'per_fold': [],
        }
    aucs = np.array([f['auc'] for f in fold_results])
    tpr1s = np.array([f['tpr_fpr1'] for f in fold_results])
    tpr5s = np.array([f['tpr_fpr5'] for f in fold_results])
    thrs = np.array([f['threshold_fpr5'] for f in fold_results])
    fprs = np.array([f['actual_fpr_fpr5'] for f in fold_results])
    n_folds = len(aucs)
    auc_mean = float(aucs.mean())
    auc_std = float(aucs.std(ddof=1)) if n_folds > 1 else 0.0
    tpr1_mean = float(tpr1s.mean())
    tpr5_mean = float(tpr5s.mean())
    thr_mean = float(thrs.mean())
    fpr_mean = float(fprs.mean())
    # #12:  95% CI
    if n_folds >= 2:
        try:
            from scipy import stats
            t_val = float(stats.t.ppf(0.975, n_folds - 1))
        except ImportError:
            t_val = 2.776
        auc_ci = t_val * auc_std / math.sqrt(n_folds)
        tpr5_std = float(tpr5s.std(ddof=1))
        tpr5_ci = t_val * tpr5_std / math.sqrt(n_folds)
    else:
        auc_ci = 0.0
        tpr5_ci = 0.0
    return {
        'auc_mean': auc_mean,
        'auc_std': float(aucs.std(ddof=1)) if n_folds > 1 else 0.0,
        'auc_ci95_low': float(auc_mean - auc_ci),
        'auc_ci95_high': float(auc_mean + auc_ci),
        'tpr1_mean': tpr1_mean,
        'tpr1_std': float(tpr1s.std(ddof=1)) if n_folds > 1 else 0.0,
        'tpr5_mean': tpr5_mean,
        'tpr5_std': float(tpr5s.std(ddof=1)) if n_folds > 1 else 0.0,
        'tpr5_ci95_low': float(tpr5_mean - tpr5_ci),
        'tpr5_ci95_high': float(tpr5_mean + tpr5_ci),
        'threshold_mean': thr_mean,
        'actual_fpr_mean': fpr_mean,
        'n_folds': n_folds,
        'per_fold': fold_results,
    }


# ==============================================================
#  JSON load  (strict,  #7 #8 review-fix)
# ==============================================================
def get_field_strict(
    results: dict, field_clean: str, field_trig: str,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """#7 #8 review-fix:  严格 length check + is None."""
    vals_c = results.get(field_clean)
    vals_t = results.get(field_trig)
    if vals_c is None or vals_t is None:
        return None, None
    arr_c = np.asarray(vals_c, dtype=np.float64).flatten()
    arr_t = np.asarray(vals_t, dtype=np.float64).flatten()
    if arr_c.size == 0 or arr_t.size == 0:
        return None, None
    if arr_c.size != arr_t.size:
        raise ValueError(
            f"Length mismatch: clean ({field_clean})={arr_c.size} != "
            f"triggered ({field_trig})={arr_t.size}"
        )
    return arr_c, arr_t


# ==============================================================
#  to_jsonable  (#13)
# ==============================================================
def to_jsonable(x):
    if isinstance(x, torch.Tensor):
        return x.cpu().tolist() if x.numel() > 1 else x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    return x


# ==============================================================
#  Main
# ==============================================================
def main():
    out_dir = ROOT / 'results' / 'tables'
    methods = ['SourceOnly', 'WaveletAug', 'WaveletTA', 'WaveletGen', 'FullMethod']
    # #9:  加 collusion 覆盖
    attacks = ['explanation', 'datafree', 'collusion']

    print('=' * 80)
    print('Per-layer 5-fold CV + TPR@FPR=5% (V2.3+ review-fix round 110+)')
    print('  explanation / datafree:  per-layer 6 字段 完整 (L1/L2/L3/L4/combined/risk_l2_only)')
    print('  collusion:  grace skip  (JSON 仅存 threat_model_A/B 标量,  无 per-sample score)')
    print('  #3 orient  #4 calibration  #5 per-fold TPR  #6 group-aware')
    print('=' * 80)
    print(f'{"Method":12s} {"Attack":12s} {"Layer":18s} '
          f'{"AUC":8s} {"TPR@FPR1%":10s} {"TPR@FPR5%":10s} {"n":6s}')
    print('-' * 90)

    # #2:  per-layer 字段
    LAYER_TO_FIELDS = {
        'explanation': {
            'L1_zscore': ('L1_zscore_clean', 'L1_zscore_triggered'),
            'L2_stable_dist': ('L2_stable_dist_clean', 'L2_stable_dist_triggered'),
            'L3_best_sim': ('L3_best_sim_clean', 'L3_best_sim_triggered'),
            'L4_fused_score': ('L4_fused_score_clean', 'L4_fused_score_triggered'),
            'combined': ('risk_score_clean_clean', 'risk_score_clean_triggered'),
            'risk_l2_only': ('risk_score_l2_only_clean', 'risk_score_l2_only_triggered'),
        },
        'datafree': {
            'L1_zscore': ('L1_zscore_clean', 'L1_zscore_triggered'),
            'L2_stable_dist': ('L2_stable_dist_clean', 'L2_stable_dist_triggered'),
            'L3_best_sim': ('L3_best_sim_clean', 'L3_best_sim_triggered'),
            'L4_fused_score': ('L4_fused_score_clean', 'L4_fused_score_triggered'),
            'combined': ('risk_score_clean', 'risk_score_triggered'),
            'risk_l2_only': ('risk_score_l2_only_clean', 'risk_score_l2_only_triggered'),
        },
        'collusion': {
            # Round 110+ Issue B:  collusion JSON 不存 per-sample risk score,
            # 只存 threat_model_A / threat_model_B 标量.  当前 grace skip.
            # 完整 per-layer 需 collusion script 升级存 per-sample score.
        },
    }

    all_results: List[Dict] = []
    for m in methods:
        for a in attacks:
            p = out_dir / f'attack_{a}_{m}.json'
            if not p.exists():
                continue
            d = json.load(open(p))
            r = d.get('results', {})

            for layer, (field_c, field_t) in LAYER_TO_FIELDS[a].items():
                try:
                    vals_c, vals_t = get_field_strict(r, field_c, field_t)
                except ValueError as e:
                    warnings.warn(f"[{m}×{a}/{layer}] {e}", RuntimeWarning)
                    continue
                if vals_c is None or vals_t is None:
                    continue

                # #3:  orient as risk
                ORIENT_MAP = {
                    'combined': 'risk_score',
                    'risk_l2_only': 'risk_score_l2_only',
                }
                if layer in LAYER_RISK_DIRECTION:
                    orient_key = layer
                elif layer in ORIENT_MAP:
                    orient_key = ORIENT_MAP[layer]
                else:
                    orient_key = 'risk_score'  # fallback
                risk_c = orient_as_risk(orient_key, vals_c)
                risk_t = orient_as_risk(orient_key, vals_t)

                res = evaluate_layer_5fold(risk_c, risk_t, k=5, seed=42)
                n = len(vals_c)

                print(
                    f'{m:12s} {a:12s} {layer:18s} '
                    f'{res["auc_mean"]:8.4f} '
                    f'{res["tpr1_mean"]:10.4f} '
                    f'{res["tpr5_mean"]:10.4f} '
                    f'{n:6d}'
                )
                all_results.append({
                    'method': m, 'attack': a, 'layer': layer,
                    'score_direction': LAYER_RISK_DIRECTION.get(layer, 'higher_is_anomaly'),
                    'auc_mean': res['auc_mean'],
                    'auc_std': res['auc_std'],
                    'auc_ci95_low': res['auc_ci95_low'],
                    'auc_ci95_high': res['auc_ci95_high'],
                    'tpr_fpr1_mean': res['tpr1_mean'],
                    'tpr_fpr1_std': res['tpr1_std'],
                    'tpr_fpr5_mean': res['tpr5_mean'],
                    'tpr_fpr5_std': res['tpr5_std'],
                    'tpr_fpr5_ci95_low': res['tpr5_ci95_low'],
                    'tpr_fpr5_ci95_high': res['tpr5_ci95_high'],
                    'threshold_mean': res['threshold_mean'],
                    'actual_fpr_mean': res['actual_fpr_mean'],
                    'n_folds': res['n_folds'],
                    'n_clean': n,
                    'n_triggered': len(vals_t),
                    'per_fold': res['per_fold'],
                })

    # Round 110+ Issue C:  experiment_metadata
    experiment_metadata = {
        'round': '110+',
        'split': 'sample-level 5-fold (group-aware 留给 data;  当前 sample-level)',
        'calibration': 'clean quantile 5% threshold (per-fold)',
        'orient_rule': {
            'L1_zscore': 'higher_is_anomaly',
            'L2_stable_dist': 'higher_is_anomaly',
            'L3_best_sim': '1-x (lower_is_anomaly -> risk)',
            'L3_target_sim': '1-x (lower_is_anomaly -> risk)',
            'L4_fused_score': '1-x (lower_is_anomaly -> risk)',
            'risk_score (combined)': 'higher_is_anomaly',
            'risk_score_l2_only': 'higher_is_anomaly',
        },
        'attacks_covered': {
            'explanation': 'per-layer 6 fields (L1/L2/L3/L4/combined/risk_l2_only)',
            'datafree': 'per-layer 6 fields',
            'collusion': 'grace skip  (JSON only stores threat_model_A/B scalars)',
        },
        'methods': methods,
        'data_root': 'D:/无人机/2024.8/manytx/data',
    }

    out_path = out_dir / 'roc_sweep_5d_results.json'
    payload = {
        'experiment_metadata': experiment_metadata,
        'results': [to_jsonable(r) for r in all_results],
    }
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print(f'\n[OK] Saved {len(all_results)} entries to {out_path}')


# ==============================================================
#  Unit tests
# ==============================================================
def _unit_test_orient_as_risk() -> None:
    print('--- orient_as_risk test ---')
    x = np.array([0.1, 0.5, 0.9])
    assert np.allclose(orient_as_risk('L1_zscore', x), x)
    assert np.allclose(orient_as_risk('L3_best_sim', x), 1 - x)
    assert np.allclose(orient_as_risk('L4_fused_score', x), 1 - x)
    print('  [OK] L1 不翻转, L3/L4 1-x 翻转')


def _unit_test_calibrate() -> None:
    print('--- clean-calibrate test ---')
    cal = np.linspace(0, 1, 100)
    ev = np.linspace(0, 1, 100)
    atk = np.linspace(0.5, 1.0, 50)
    res = compute_calibrated_tpr_at_fpr(cal, ev, atk, target_fpr=0.05)
    assert abs(res['threshold'] - 0.95) < 1e-6
    assert abs(res['actual_fpr'] - 0.05) < 1e-6
    print(f'  [OK] thr={res["threshold"]:.3f}, actual_fpr={res["actual_fpr"]:.3f}')


def _unit_test_5fold_per_fold() -> None:
    print('--- 5-fold per-fold test ---')
    rng = np.random.default_rng(0)
    clean = rng.uniform(0, 1, 200)
    atk = rng.uniform(0.05, 1.05, 200)
    res = evaluate_layer_5fold(clean, atk, k=5, seed=42)
    assert res['n_folds'] == 5
    assert 'auc_mean' in res
    assert 'tpr5_mean' in res
    assert 'threshold_mean' in res
    assert 'per_fold' in res
    assert len(res['per_fold']) == 5
    print(f'  [OK] 5-fold: AUC={res["auc_mean"]:.3f}, '
          f'TPR5={res["tpr5_mean"]:.3f}, '
          f'thr={res["threshold_mean"]:.3f}, '
          f'actual_fpr={res["actual_fpr_mean"]:.3f}')


def _unit_test_length_check() -> None:
    print('--- length check test ---')
    try:
        get_field_strict(
            {'clean': [0.1, 0.2, 0.3], 'trig': [0.5, 0.6]},
            'clean', 'trig',
        )
        raise AssertionError("Should raise")
    except ValueError as e:
        assert 'Length mismatch' in str(e)
    # is None
    a, b = get_field_strict({}, 'clean', 'trig')
    assert a is None and b is None
    print('  [OK] length mismatch / None raise')


def _unit_test_group_kfold() -> None:
    print('--- group-aware K-fold test ---')
    groups = np.array([0, 0, 1, 1, 2, 2])
    splits = grouped_kfold_indices(groups, k=3, seed=42)
    for train_idx, test_idx in splits:
        # 验证 test group 不在 train group 中
        test_groups = groups[test_idx]
        train_groups = groups[train_idx]
        assert not (set(test_groups.tolist()) & set(train_groups.tolist())), \
            f"group leak: test={test_groups}, train={train_groups}"
    print('  [OK] group-aware split: no leak')


if __name__ == '__main__':
    import sys as _sys
    if '--unit-tests' in _sys.argv:
        _unit_test_orient_as_risk()
        _unit_test_calibrate()
        _unit_test_5fold_per_fold()
        _unit_test_length_check()
        _unit_test_group_kfold()
        print('[OK] roc_sweep_5d 单元测试通过')
    else:
        _unit_test_orient_as_risk()
        _unit_test_calibrate()
        _unit_test_5fold_per_fold()
        _unit_test_length_check()
        _unit_test_group_kfold()
        print()
        main()
        print('[OK] roc_sweep_5d G1 + V2.3+ 14-fix 单元测试通过')
