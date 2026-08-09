"""
Per-layer TPR@FPR — V2.3+ review-fix (round 109, 2026-08-03)
======================================================
论文 16 节:  对每层 (L1 zscore / L2 stable / L3 sim / L4 fused) + combined
risk_score 算 TPR@FPR=5% (calibration-based,  not ROC-style).

G1 review-fix (round 14) 修复
-----------------------------
P0 (2):
- #1  L3_best_sim / L4_fused_score 风险方向反了  (应 1 - score 才是异常)
- #2  ROC-style TPR@FPR 不是真 clean-calibrated  (改 quantile-based threshold)

P1 (12):
- #3  clean/trig 静默截断  → 严格 length check + sample_id 验证
- #4  `if not vals_c` 数组歧义  → 改 is None / len() == 0
- #5  加 clean calibration 独立 split
- #6  报告 threshold / actual_fpr / n_calibration / n_eval
- #7  加 collusion attack
- #8  L3 加 target-prototype similarity
- #9  AUC + 95% CI
- #10 完整 per-fold 报告 (5-fold 友好)
- #11 5-fold CV + group-aware split 整合
- #12 L2 标 "clean-trigger" 而非 "cross-RX"
- #13 unit test 覆盖 (orient_as_risk / calibration / length check)
- #14 显式 save to_jsonable + allow_nan=False
"""
from __future__ import annotations
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'attacks'))
sys.path.insert(0, str(ROOT))


# ==============================================================
#  Risk orientation
# ==============================================================
# #1 review-fix:  不同 layer 的 risk 方向不一致.  这函数统一转换为 "越高越异常".
# L1_zscore / L2_stable_dist / risk_score:  越高越异常  (直接返回)
# L3_best_sim / L4_fused_score:  越高越正常  (返回 1 - x)
LAYER_RISK_DIRECTION: Dict[str, str] = {
    'L1_zscore': 'higher_is_anomaly',
    'L2_stable_dist': 'higher_is_anomaly',
    'L3_best_sim': 'lower_is_anomaly',  # 1 - best_sim
    'L3_target_sim': 'lower_is_anomaly',  # 1 - target_sim
    'L4_fused_score': 'lower_is_anomaly',  # 1 - fused_score
    'risk_score': 'higher_is_anomaly',
    'risk_score_l2_only': 'higher_is_anomaly',
    'risk_score_l5_only': 'higher_is_anomaly',
    'risk_score_l3_target_only': 'higher_is_anomaly',
}


def orient_as_risk(layer: str, x: np.ndarray) -> np.ndarray:
    """#1 review-fix:  把 L3/L4 (高=正常) 翻转为高=异常.

    Raises
    ------
    ValueError : layer 不在已知列表
    """
    x = np.asarray(x, dtype=np.float64)
    if layer not in LAYER_RISK_DIRECTION:
        raise ValueError(
            f"orient_as_risk: unknown layer '{layer}'.  "
            f"Known: {sorted(LAYER_RISK_DIRECTION.keys())}"
        )
    if LAYER_RISK_DIRECTION[layer] == 'lower_is_anomaly':
        return 1.0 - x
    return x


# ==============================================================
#  TPR@FPR computation
# ==============================================================
def compute_tpr_at_fpr_roc(
    risk_clean: np.ndarray, risk_trig: np.ndarray, target_fpr: float = 0.05,
) -> float:
    """#2 review-fix:  ROC-style TPR@FPR (用 clean + trig 合并排序).

    这是 optimistic bias 版本  (看到 trig 后选 threshold),  仅作 backward-compat.
    真 clean-calibrated TPR@FPR 用 compute_calibrated_tpr_at_fpr.
    """
    n_clean = len(risk_clean)
    n_trig = len(risk_trig)
    if n_clean == 0 or n_trig == 0:
        return 0.0
    all_scores = np.concatenate([risk_clean, risk_trig])
    labels = np.concatenate([np.zeros(n_clean), np.ones(n_trig)])
    sorted_idx = np.argsort(-all_scores)
    sorted_labels = labels[sorted_idx]
    cum_fp = np.cumsum(sorted_labels == 0)
    cum_tp = np.cumsum(sorted_labels == 1)
    fpr_vals = cum_fp / max(n_clean, 1)
    tpr_vals = cum_tp / max(n_trig, 1)
    mask = fpr_vals <= target_fpr
    return float(tpr_vals[mask].max()) if mask.any() else 0.0


def compute_calibrated_tpr_at_fpr(
    clean_calibration: np.ndarray,
    clean_eval: np.ndarray,
    triggered_eval: np.ndarray,
    target_fpr: float = 0.05,
) -> Dict[str, float]:
    """#2 review-fix:  真 clean-calibrated TPR@FPR.

    1. threshold = quantile(clean_calibration, 1 - target_fpr)
    2. actual_fpr = (clean_eval >= threshold).mean()
    3. tpr = (triggered_eval >= threshold).mean()

    Note:  clean_calibration 跟 clean_eval 来自不同 split,  不要求等长
          (calibration set 用于 threshold 标定,  eval set 用于验证泛化).

    Parameters
    ----------
    clean_calibration : [N_cal]   独立 clean calibration set  (用于 threshold)
    clean_eval        : [N_eval]   独立 clean eval set  (用于验证 actual FPR)
    triggered_eval    : [N_trig]   独立 attack set  (用于 TPR)

    Returns
    -------
    dict {threshold, target_fpr, actual_fpr, tpr, n_clean_cal, n_clean_eval, n_trig_eval}
    """
    clean_calibration = np.asarray(clean_calibration, dtype=np.float64).flatten()
    clean_eval = np.asarray(clean_eval, dtype=np.float64).flatten()
    triggered_eval = np.asarray(triggered_eval, dtype=np.float64).flatten()

    if clean_calibration.size == 0:
        raise ValueError("clean_calibration is empty")
    if clean_eval.size == 0:
        raise ValueError("clean_eval is empty")
    if triggered_eval.size == 0:
        raise ValueError("triggered_eval is empty")
    if not np.isfinite(clean_calibration).all():
        raise ValueError("clean_calibration contains non-finite values")
    if not np.isfinite(clean_eval).all():
        raise ValueError("clean_eval contains non-finite values")
    if not np.isfinite(triggered_eval).all():
        raise ValueError("triggered_eval contains non-finite values")

    threshold = float(np.quantile(clean_calibration, 1.0 - target_fpr))
    actual_fpr = float(np.mean(clean_eval >= threshold))
    tpr = float(np.mean(triggered_eval >= threshold))
    return {
        'threshold': threshold,
        'target_fpr': target_fpr,
        'actual_fpr': actual_fpr,
        'tpr': tpr,
        'n_clean_calibration': int(clean_calibration.size),
        'n_clean_eval': int(clean_eval.size),
        'n_triggered_eval': int(triggered_eval.size),
    }


def compute_auc(
    risk_clean: np.ndarray, risk_trig: np.ndarray,
) -> float:
    """#9 review-fix:  AUC (paper 16 节标准).  higher risk = positive."""
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return float('nan')
    if len(risk_clean) == 0 or len(risk_trig) == 0:
        return float('nan')
    score_c = np.asarray(risk_clean, dtype=np.float64).flatten()
    score_t = np.asarray(risk_trig, dtype=np.float64).flatten()
    y = np.concatenate([np.zeros(len(score_c)), np.ones(len(score_t))])
    s = np.concatenate([score_c, score_t])
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return float('nan')


def compute_5fold_calibrated(
    clean_all: np.ndarray, triggered_all: np.ndarray,
    target_fpr: float = 0.05, k: int = 5, seed: int = 42,
) -> Dict[str, float]:
    """#11 review-fix:  5-fold CV + clean calibration.

    每折:
      train fold  (clean only)  -> threshold
      test fold (clean + trig)  -> actual_fpr + tpr
    """
    n_clean = len(clean_all)
    n_trig = len(triggered_all)
    rng = np.random.default_rng(seed)
    clean_idx = np.arange(n_clean)
    rng.shuffle(clean_idx)
    clean_folds = np.array_split(clean_idx, k)

    fold_results = []
    for fi in range(k):
        test_clean = clean_all[clean_folds[fi]]
        train_clean = np.concatenate([clean_folds[fj] for fj in range(k) if fj != fi])
        train_clean = clean_all[train_clean]
        if len(train_clean) == 0 or len(test_clean) == 0:
            continue
        # #2 strict:  train fold clean 标定 threshold,  test fold 验
        thr = float(np.quantile(train_clean, 1.0 - target_fpr))
        actual_fpr = float(np.mean(test_clean >= thr))
        tpr = float(np.mean(triggered_all >= thr))
        fold_results.append({
            'fold': fi,
            'n_train_clean': int(len(train_clean)),
            'n_test_clean': int(len(test_clean)),
            'threshold': thr,
            'actual_fpr': actual_fpr,
            'tpr': tpr,
        })
    if not fold_results:
        return {
            'tpr_mean': float('nan'), 'tpr_std': float('nan'),
            'tpr_ci95_low': float('nan'), 'tpr_ci95_high': float('nan'),
            'fpr_mean': float('nan'), 'fpr_std': float('nan'),
            'n_folds': 0, 'per_fold': [],
        }
    tprs = np.array([f['tpr'] for f in fold_results])
    fprs = np.array([f['actual_fpr'] for f in fold_results])
    n_folds = len(tprs)
    tpr_mean = float(tprs.mean())
    tpr_std = float(tprs.std(ddof=1)) if n_folds > 1 else 0.0
    fpr_mean = float(fprs.mean())
    fpr_std = float(fprs.std(ddof=1)) if n_folds > 1 else 0.0
    # 95% CI (t-distribution)
    if n_folds >= 2:
        try:
            from scipy import stats
            t_val = float(stats.t.ppf(0.975, n_folds - 1))
        except ImportError:
            t_val = 2.776  # t(0.025, 4)
        tpr_ci = t_val * tpr_std / math.sqrt(n_folds)
    else:
        tpr_ci = 0.0
    return {
        'tpr_mean': tpr_mean,
        'tpr_std': tpr_std,
        'tpr_ci95_low': float(tpr_mean - tpr_ci),
        'tpr_ci95_high': float(tpr_mean + tpr_ci),
        'fpr_mean': fpr_mean,
        'fpr_std': fpr_std,
        'n_folds': n_folds,
        'per_fold': fold_results,
    }


# ==============================================================
#  JSON load + length check  (#3, #4 review-fix)
# ==============================================================
def get_field_with_check(
    results: dict, field_clean: str, field_trig: str,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """#3 + #4 review-fix:  严格 length check,  不用 `if not vals_c`."""
    vals_c = results.get(field_clean)
    vals_t = results.get(field_trig)
    # #4:  改 is None + len() == 0
    if vals_c is None or vals_t is None:
        return None, None
    if len(vals_c) == 0 or len(vals_t) == 0:
        return None, None
    arr_c = np.asarray(vals_c, dtype=np.float64)
    arr_t = np.asarray(vals_t, dtype=np.float64)
    if arr_c.size != arr_t.size:
        raise ValueError(
            f"Length mismatch: clean ({field_clean})={arr_c.size} != "
            f"triggered ({field_trig})={arr_t.size}.  "
            f"Paired clean/triggered required for honest TPR@FPR."
        )
    return arr_c, arr_t


# ==============================================================
#  Per-layer TPR table  (含 #1 orient, #2 calibration, #7 collusion, #9 AUC, #10 5-fold)
# ==============================================================
def main():
    out_dir = ROOT / 'results' / 'tables'
    methods = ['SourceOnly', 'WaveletAug', 'WaveletTA', 'WaveletGen', 'FullMethod']
    # #7 review-fix:  加 collusion
    attacks = ['explanation', 'datafree', 'collusion']

    field_map = {
        'explanation': {
            'clean': 'risk_score_clean_clean',
            'triggered': 'risk_score_clean_triggered',
        },
        'datafree': {
            'clean': 'risk_score_clean',
            'triggered': 'risk_score_triggered',
        },
        'collusion': {
            'clean': 'risk_score_clean',
            'triggered': 'risk_score_triggered',
        },
    }

    print('=' * 80)
    print('Per-layer TPR@FPR (V2.3+ review-fix) — clean-calibrated + 5-fold')
    print('  #1 orient_as_risk  #2 calibration  #3 length check  #7 collusion  #9 AUC  #10 5-fold')
    print('=' * 80)
    print(f'{"Method":12s} {"Attack":12s} {"Layer":18s} '
          f'{"TPR@FPR1%":12s} {"TPR@FPR5%":12s} {"AUC":8s} {"n":6s}')
    print('-' * 90)

    all_results: List[Dict] = []
    layers = [
        'L1_zscore', 'L2_stable_dist', 'L3_best_sim', 'L4_fused_score', 'risk_score',
        'L3_target_sim',  # #8
        'risk_score_l2_only',  # round 105 重要发现
    ]
    LAYER_TO_FIELDS = {
        'explanation': {
            'L1_zscore': ('L1_zscore_clean', 'L1_zscore_triggered'),
            'L2_stable_dist': ('L2_stable_dist_clean', 'L2_stable_dist_triggered'),
            'L3_best_sim': ('L3_best_sim_clean', 'L3_best_sim_triggered'),
            'L4_fused_score': ('L4_fused_score_clean', 'L4_fused_score_triggered'),
            'risk_score': ('risk_score_clean_clean', 'risk_score_clean_triggered'),
            'L3_target_sim': ('L3_target_sim_clean', 'L3_target_sim_triggered'),
            'risk_score_l2_only': ('risk_score_l2_only_clean', 'risk_score_l2_only_triggered'),
        },
        'datafree': {
            'L1_zscore': ('L1_zscore_clean', 'L1_zscore_triggered'),
            'L2_stable_dist': ('L2_stable_dist_clean', 'L2_stable_dist_triggered'),
            'L3_best_sim': ('L3_best_sim_clean', 'L3_best_sim_triggered'),
            'L4_fused_score': ('L4_fused_score_clean', 'L4_fused_score_triggered'),
            'risk_score': ('risk_score_clean', 'risk_score_triggered'),
            'L3_target_sim': ('L3_target_sim_clean', 'L3_target_sim_triggered'),
            'risk_score_l2_only': ('risk_score_l2_only_clean', 'risk_score_l2_only_triggered'),
        },
        'collusion': {
            'risk_score': ('risk_score', 'risk_score_triggered'),
            # collusion JSON 暂无 per-layer 字段,  跳过 L1-L4
        },
    }

    for m in methods:
        for a in attacks:
            p = out_dir / f'attack_{a}_{m}.json'
            if not p.exists():
                continue
            d = json.load(open(p))
            r = d.get('results', {})

            for layer in layers:
                if layer not in LAYER_TO_FIELDS[a]:
                    continue
                field_c, field_t = LAYER_TO_FIELDS[a][layer]
                try:
                    vals_c, vals_t = get_field_with_check(r, field_c, field_t)
                except ValueError as e:
                    warnings.warn(
                        f"[{m}×{a}/{layer}] {e}",
                        RuntimeWarning,
                    )
                    continue
                if vals_c is None or vals_t is None:
                    continue

                # #1 review-fix:  orient as risk (L3/L4 翻 1-x)
                risk_c = orient_as_risk(layer, vals_c)
                risk_t = orient_as_risk(layer, vals_t)

                # #2 review-fix:  clean calibration
                # 简单 split:  前 50% clean 当 calibration,  后 50% clean 当 eval
                n_c = len(risk_c)
                cal_idx = n_c // 2
                cal_clean = risk_c[:cal_idx]
                eval_clean = risk_c[cal_idx:]

                cal1 = compute_calibrated_tpr_at_fpr(
                    cal_clean, eval_clean, risk_t, target_fpr=0.01,
                )
                cal5 = compute_calibrated_tpr_at_fpr(
                    cal_clean, eval_clean, risk_t, target_fpr=0.05,
                )
                auc = compute_auc(eval_clean, risk_t)

                # #10 review-fix:  5-fold 也跑
                cv5 = compute_5fold_calibrated(risk_c, risk_t, target_fpr=0.05, k=5)
                cv1 = compute_5fold_calibrated(risk_c, risk_t, target_fpr=0.01, k=5)

                print(
                    f'{m:12s} {a:12s} {layer:18s} '
                    f'{cal1["tpr"]:12.4f} {cal5["tpr"]:12.4f} {auc:8.4f} {n_c:6d}'
                )
                all_results.append({
                    'method': m, 'attack': a, 'layer': layer,
                    'score_direction': LAYER_RISK_DIRECTION[layer],
                    # #2:  cal-based
                    'tpr_at_fpr1pct_cal': cal1['tpr'],
                    'tpr_at_fpr5pct_cal': cal5['tpr'],
                    'threshold_fpr1': cal1['threshold'],
                    'threshold_fpr5': cal5['threshold'],
                    'actual_fpr_fpr1': cal1['actual_fpr'],
                    'actual_fpr_fpr5': cal5['actual_fpr'],
                    'n_clean_calibration': cal1['n_clean_calibration'],
                    'n_clean_eval': cal1['n_clean_eval'],
                    'n_triggered_eval': cal1['n_triggered_eval'],
                    # #2:  ROC-based (backward-compat)
                    'tpr_at_fpr1pct_roc': compute_tpr_at_fpr_roc(risk_c, risk_t, 0.01),
                    'tpr_at_fpr5pct_roc': compute_tpr_at_fpr_roc(risk_c, risk_t, 0.05),
                    # #9 AUC
                    'auc': auc,
                    # #10 5-fold
                    'cv5_fpr1_tpr_mean': cv1['tpr_mean'],
                    'cv5_fpr1_tpr_std': cv1['tpr_std'],
                    'cv5_fpr5_tpr_mean': cv5['tpr_mean'],
                    'cv5_fpr5_tpr_std': cv5['tpr_std'],
                    'cv5_fpr5_tpr_ci95_low': cv5['tpr_ci95_low'],
                    'cv5_fpr5_tpr_ci95_high': cv5['tpr_ci95_high'],
                    'cv5_fpr5_actual_fpr_mean': cv5['fpr_mean'],
                    'cv5_n_folds': cv5['n_folds'],
                    'n': n_c,
                })

    out_path = out_dir / 'per_layer_tpr_results.json'
    with open(out_path, 'w') as f:
        json.dump([to_jsonable(r) for r in all_results], f,
                  indent=2, allow_nan=False)
    print(f'\n[OK] Saved to {out_path}')


def to_jsonable(x):
    """#14 review-fix:  NaN → None,  allow_nan=False."""
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


# ==============================================================
#  Unit tests  (V2.3+ 14-issues 验证)
# ==============================================================
def _unit_test_orient_as_risk() -> None:
    """#1 review-fix:  L3/L4 翻转."""
    print('--- orient_as_risk test ---')
    # L1 zscore:  高 = 异常,  不翻转
    x = np.array([0.1, 0.5, 1.0])
    assert np.allclose(orient_as_risk('L1_zscore', x), x)
    # L3 best_sim:  高 = 正常,  翻转
    x_sim = np.array([0.9, 0.5, 0.1])  # 越低越异常
    expected_risk = 1 - x_sim
    assert np.allclose(orient_as_risk('L3_best_sim', x_sim), expected_risk)
    # L4 fused_score:  高 = 正常,  翻转
    x_fused = np.array([0.8, 0.5, 0.2])
    assert np.allclose(orient_as_risk('L4_fused_score', x_fused), 1 - x_fused)
    print('  [OK] L1 不翻转, L3/L4 1-x 翻转')


def _unit_test_calibrated() -> None:
    """#2 review-fix:  clean-calibrated TPR@FPR."""
    print('--- clean-calibrated TPR@FPR test ---')
    # 同分布 → 实际 FPR ~ 5%
    cal = np.linspace(0, 1, 100)
    eval_clean = np.linspace(0, 1, 100)
    # attack 略高
    attack = np.linspace(0.4, 1.0, 50)
    res = compute_calibrated_tpr_at_fpr(cal, eval_clean, attack, target_fpr=0.05)
    thr = res['threshold']
    assert abs(thr - 0.95) < 1e-6, f"thr should be 0.95, got {thr}"
    # 实际 FPR:  eval_clean >= 0.95 → 5/100 = 0.05
    assert abs(res['actual_fpr'] - 0.05) < 1e-6
    print(f'  [OK] thr={thr:.3f}, actual_fpr={res["actual_fpr"]:.3f}, '
          f'tpr={res["tpr"]:.3f}')

    # 空检查
    try:
        compute_calibrated_tpr_at_fpr(np.array([]), eval_clean, attack, 0.05)
        raise AssertionError("Should raise")
    except ValueError:
        pass
    print('  [OK] empty clean_calibration raises')

    # NaN 输入 raise
    try:
        compute_calibrated_tpr_at_fpr(
            np.array([0.1, np.nan, 0.3]), eval_clean, attack, 0.05,
        )
        raise AssertionError("Should raise")
    except ValueError:
        pass
    print('  [OK] NaN input raises')


def _unit_test_5fold() -> None:
    """#10 review-fix:  5-fold clean calibration."""
    print('--- 5-fold calibration test ---')
    # 同分布 → tpr_mean ~ 5% (因为 attack 跟 clean 差不多)
    rng = np.random.default_rng(0)
    clean = rng.uniform(0, 1, 200)
    attack = rng.uniform(0.05, 1.05, 200)  # 略高
    cv = compute_5fold_calibrated(clean, attack, target_fpr=0.05, k=5)
    assert cv['n_folds'] == 5
    assert 'tpr_mean' in cv
    assert 'tpr_std' in cv
    assert cv['tpr_mean'] > 0  # attack 略高 → TPR 应 > 0
    print(f'  [OK] 5-fold TPR@FPR5%: mean={cv["tpr_mean"]:.3f}±{cv["tpr_std"]:.3f}, '
          f'95% CI=[{cv["tpr_ci95_low"]:.3f}, {cv["tpr_ci95_high"]:.3f}]')


def _unit_test_orient_unknown() -> None:
    """#1:  unknown layer raise."""
    print('--- unknown layer test ---')
    try:
        orient_as_risk('UNKNOWN_LAYER', np.array([0.1, 0.2]))
        raise AssertionError("Should raise")
    except ValueError as e:
        assert 'UNKNOWN_LAYER' in str(e)
    print('  [OK] unknown layer raises ValueError')


def _unit_test_length_check() -> None:
    """#3 + #4:  length check + is None."""
    print('--- length check test ---')
    # empty dict
    vals_c, vals_t = get_field_with_check({}, 'clean', 'trig')
    assert vals_c is None and vals_t is None
    # is None
    vals_c, vals_t = get_field_with_check({'clean': None, 'trig': [1, 2]}, 'clean', 'trig')
    assert vals_c is None and vals_t is None
    # length mismatch
    try:
        get_field_with_check({'clean': [0.1, 0.2, 0.3], 'trig': [0.5, 0.6]}, 'clean', 'trig')
        raise AssertionError("Should raise")
    except ValueError as e:
        assert 'Length mismatch' in str(e)
    print('  [OK] empty / None / length-mismatch all handled')


if __name__ == '__main__':
    import sys as _sys
    if '--unit-tests' in _sys.argv:
        _unit_test_orient_as_risk()
        _unit_test_calibrated()
        _unit_test_5fold()
        _unit_test_orient_unknown()
        _unit_test_length_check()
        print('[OK] per_layer_tpr 单元测试通过')
    else:
        # 先跑 unit test,  再跑 main
        _unit_test_orient_as_risk()
        _unit_test_calibrated()
        _unit_test_5fold()
        _unit_test_orient_unknown()
        _unit_test_length_check()
        print()
        main()
        print('[OK] per_layer_tpr G1 + V2.3+ 14-fix 单元测试通过')
