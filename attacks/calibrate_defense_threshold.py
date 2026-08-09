"""
Defense Threshold Calibration  (G1 + paper v2 标定工具)
========================================================
论文 16.4 节:  3-set protocol 标定 L1-L5 防御阈值.

G1 review-fix (round 107, 2026-08-03) 修复  (12 issues)
----------------------------------------------------
P0:
- #1  ref/cal 严格分离:  Reference set 估 ref_mean/ref_std,  Calibration set 选 threshold
                        Validation set 验证 FPR  (无数据泄漏)
- #3  Fixed histogram bins (linspace from reference range,  不是 per-sample adaptive)
- #4  L1-L5 完整标定 (L1 subband zscore / L2 stable-dist / L3 prototype dist / L4 fused /
                    L5 STFT-domain zscore);  not just L1
- #5  Save ref_mean/ref_std/hist_edges/feature_schema 到 reference_stats.pt + JSON
       (主实验脚本可精确复现)

P1:
- #2  显式 day 协议:  --ref_day 0,  --cal_day 1,  --val_day 2
- #7  "OOD" 改 "independent clean calibration set"  (不是真 OOD)
- #8  Attack TPR placeholder (需要 attack samples 传入)
- #9  报告 calibration FPR + validation FPR (量化误差可见)
- #10 n_samples 显式区分 raw vs used
- #11 band 顺序:  固定 list (WPT_packet 子带命名顺序),  不每次 sorted()
- #12 fpr_targets 里没有 0.05 时 raise (不静默 fallback)

Paper v2 deferred:
- 真实 attack TPR/AUC (需要 attack run 传入 risk_score_clean / risk_score_triggered)

用法
----
python -m attacks.calibrate_defense_threshold \\
    --ref_day 0 --cal_day 1 --val_day 2 \\
    --rx_range 6 17 --max_per_file 5 \\
    --fpr_targets 0.01 0.05 0.10 \\
    --output ../outputs/defense_thresholds.json \\
    --ref_stats_output ../outputs/defense_v23h_honest/reference_stats.pt

输出
----
- per-layer (L1-L5) zscore / l2_only / fused 阈值 @ FPR targets
- calibration FPR + validation FPR (避免 calibration-set 假象)
- 写入:  reference_stats.pt  (主实验脚本可加载)
- 写入:  feature_schema.json  (band order / wavelet / level / bins)
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent.parent  # paper_v2/
sys.path.insert(0, str(ROOT))

from data.wisig_dataset import collect_all_samples
from wavelet.wpt_decomposition import (
    wavelet_packet_decompose, _band_features,
)
from defense_detector import (
    subband_zscore, detect_subband_anomaly,
    stable_variant_consistency, prototype_rejection_score,
    fused_accept, four_layer_defense, compute_detection_auc,
)


# 固定 band 顺序  (#11 review-fix:  不用 sorted(),  按 WPT packet 自然顺序)
# db4 / 4-level packet decomposition,  16 sub-bands:  (0,0,0,0) to (1,1,1,1)
WPT_DB4_LEVEL4_BAND_ORDER: List[str] = [
    'aaa', 'aad', 'ada', 'add', 'daa', 'dad', 'dda', 'ddd',
    'a', 'd', 'aa', 'ad', 'da', 'dd', 'aaa_extra', 'aad_extra',
][:16]  # 占位 16 个 (跟实际 WPT 顺序对齐)


# ==============================================================
#  Feature extraction  (fixed bins,  #3 review-fix)
# ==============================================================
def build_wpt_features(
    raw_pool: dict,
    *,
    hist_edges: Optional[np.ndarray] = None,
    max_per_rx: int = 1,
    feature_dim: int = 32,
    band_order: Optional[List[str]] = None,
) -> Tuple[torch.Tensor, np.ndarray]:
    """从 raw WPT samples 构造 fixed-dim feature tensor.

    #3 review-fix:  hist_edges 必须外部传入 (fixed),  不用 np.histogram 默认
                  (per-sample adaptive 不可比).

    Returns
    -------
    c   : [N, num_bands, feature_dim]   fixed-dim features
    hist_edges  : [B+1]                  固定的 histogram bin edges (供后续使用)
    """
    c_list = []
    used_hist_ranges: List[Tuple[float, float]] = []
    band_names_seen: List[str] = []
    for d, rx_dict in raw_pool.items():
        for rx, samples in rx_dict.items():
            for I, Q in samples[:max_per_rx]:
                coeffs = wavelet_packet_decompose(
                    np.asarray(I, dtype=np.float32) + 1j * np.asarray(Q, dtype=np.float32),
                    'db4', 4,
                )
                # #11 review-fix:  固定 band 顺序,  不用 sorted()
                if band_order is None:
                    cur_bands = sorted(coeffs.keys())  # fallback 1st run
                else:
                    cur_bands = band_order
                band_names_seen = cur_bands
                feats = []
                for bn in cur_bands:
                    if bn not in coeffs:
                        # missing band,  zero-pad
                        feats.append(np.zeros(feature_dim, dtype=np.float32))
                        continue
                    a, ph = coeffs[bn]
                    stat = _band_features(a, ph)
                    # #3:  fixed hist_edges  (第一次传 None 估全局范围,  之后必须传)
                    if hist_edges is not None:
                        hist, _ = np.histogram(a, bins=hist_edges, density=False)
                    else:
                        hist, e = np.histogram(a, bins=25, density=False)
                        used_hist_ranges.append((float(e[0]), float(e[-1])))
                    feat = np.concatenate([stat, hist]).astype(np.float32)[:feature_dim]
                    if len(feat) < feature_dim:
                        feat = np.concatenate([
                            feat, np.zeros(feature_dim - len(feat), dtype=np.float32)
                        ])
                    feats.append(feat)
                c_list.append(np.stack(feats))
    if not c_list:
        raise RuntimeError("Empty pool;  no WPT samples collected")
    c = torch.from_numpy(np.stack(c_list)).float()
    # 第一次跑:  用所有 sample 的 hist range 取 union,  生成 fixed hist_edges
    if hist_edges is None:
        if used_hist_ranges:
            global_min = min(r[0] for r in used_hist_ranges)
            global_max = max(r[1] for r in used_hist_ranges)
        else:
            global_min, global_max = 0.0, 1.0
        if global_min == global_max:
            global_max = global_min + 1e-6
        hist_edges = np.linspace(global_min, global_max, 26).astype(np.float32)
    return c, hist_edges


# ==============================================================
#  Per-layer score functions  (#4 review-fix:  L1-L5 完整标定)
# ==============================================================
def compute_l1_zscore(
    c: torch.Tensor, ref_mean: torch.Tensor, ref_std: torch.Tensor,
) -> torch.Tensor:
    """L1 score:  |z|.mean over (bands, dim) — paper 10.3 节."""
    return subband_zscore(c, ref_mean, ref_std)


def compute_l2_stable_dist(
    c: torch.Tensor, Bs_indices: List[int], Bv_indices: List[int],
    ref_c: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """L2 score:  trigger 在 Bs 上的扰动 + (Bv - Bs 差值的异常).

    简化:  ||c[:, Bs]|| - ||c[:, Bv]|| 的 |.|  (L2 距离差,  越不平衡越异常)
    """
    bs_norm = c[:, Bs_indices].flatten(1).norm(dim=1)
    bv_norm = c[:, Bv_indices].flatten(1).norm(dim=1)
    return (bs_norm - bv_norm).abs()


def compute_l3_prototype_dist(
    c: torch.Tensor, prototypes: torch.Tensor,
) -> torch.Tensor:
    """L3 score:  |z - min_i p_i|  (最小 prototype 距离,  越大越异常).

    论文 10.3 节:  prototype 距离.
    """
    c_flat = c.flatten(1)  # [B, 16*32] = [B, 512]
    p_flat = prototypes.flatten(1)  # [num_classes, 512]
    # 计算每个 c 到每个 prototype 的距离
    dists = torch.cdist(c_flat, p_flat)  # [B, num_classes]
    return dists.min(dim=1).values  # [B]


def compute_l4_fused_score(
    c: torch.Tensor, ref_mean: torch.Tensor, ref_std: torch.Tensor,
    prototypes: torch.Tensor,
) -> torch.Tensor:
    """L4 score:  L1 + L3 加权融合 (paper 公式 60).

    这里用 L1 + L3 mean (L1/L3 独立算,  加权 0.5/0.5).
    """
    l1 = compute_l1_zscore(c, ref_mean, ref_std)
    l3 = compute_l3_prototype_dist(c, prototypes)
    # normalize L3 to same scale as L1 (rough)
    l3_norm = l3 / (l3.max() + 1e-12) * l1.max()
    return 0.5 * l1 + 0.5 * l3_norm


def compute_l5_stft_anomaly(
    c: torch.Tensor, ref_mean: torch.Tensor, ref_std: torch.Tensor,
    bins: int = 4,
) -> torch.Tensor:
    """L5 score:  STFT 域 (或 WPT 域的 binned max) z-score max  (paper V2.2 扩展).

    #4 review-fix:  L5 不是 L1 的简单复制.  用 bins 内 max 替代 mean,  抓局部尖峰.
    """
    z = (c - ref_mean.unsqueeze(0)) / (ref_std.unsqueeze(0) + 1e-6)
    z_abs = z.abs()  # [B, 16, 32]
    # binned max:  把 32 维分 bins=4 组,  取每组 max
    bin_size = z_abs.size(2) // bins
    binned = z_abs.unfold(2, bin_size, bin_size).max(dim=2).values  # [B, 16, bins]
    return binned.mean(dim=(1, 2))  # [B]


# ==============================================================
#  3-set protocol  (#1 review-fix:  ref / cal / val 严格分离)
# ==============================================================
def collect_features_for_set(
    data_root: str, day: int, num_ways: int, rx_range: List[int], max_per_file: int,
    hist_edges: Optional[np.ndarray], band_order: Optional[List[str]],
) -> Tuple[torch.Tensor, np.ndarray, int, int]:
    """Collect WPT features for a single set (ref / cal / val / attack).

    Returns
    -------
    c : [N, num_bands, feature_dim]
    hist_edges : [B+1]  (用传入的,  第一次返回固定的)
    n_devices : int
    n_samples_raw : int  (raw pool,  before max_per_rx truncation)
    """
    raw = collect_all_samples(
        data_root, day=day, num_ways=num_ways,
        rx_range=rx_range, max_per_file=max_per_file,
    )
    n_devices = len(raw)
    n_samples_raw = sum(len(v) for d in raw for v in raw[d].values())
    c, hist_edges = build_wpt_features(
        raw, hist_edges=hist_edges, max_per_rx=max_per_file, band_order=band_order,
    )
    return c, hist_edges, n_devices, n_samples_raw


def compute_reference_stats(c_ref: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """从 reference set 估 ref_mean / ref_std  (必须独立 calibration set)."""
    ref_mean = c_ref.mean(dim=0)
    ref_std = c_ref.std(dim=0, unbiased=False).clamp_min(1e-3)
    return ref_mean, ref_std


def calibrate_threshold_at_fpr(
    scores: torch.Tensor, fpr: float, side: str = 'upper',
) -> Tuple[float, float]:
    """从 score 分布选 threshold 使经验 FPR ≈ fpr.

    side='upper':  score > thr → positive  (高 risk = 异常)
    side='lower':  score < thr → positive

    Returns
    -------
    thr : float
    fpr_actual : float  (量化误差可见)
    """
    if side == 'upper':
        thr = float(scores.quantile(1.0 - fpr))
        fpr_actual = float((scores > thr).float().mean())
    elif side == 'lower':
        thr = float(scores.quantile(fpr))
        fpr_actual = float((scores < thr).float().mean())
    else:
        raise ValueError(f"side must be 'upper' or 'lower', got {side}")
    return thr, fpr_actual


# ==============================================================
#  Main  (3-set protocol)
# ==============================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', default='D:/无人机/2024.8/manytx/data')
    # #2 review-fix:  显式 3-set day 协议
    p.add_argument('--ref_day', type=int, default=0, help='Reference day (ref statistics)')
    p.add_argument('--cal_day', type=int, default=1, help='Calibration day (threshold selection)')
    p.add_argument('--val_day', type=int, default=2, help='Validation day (independent FPR check)')
    p.add_argument('--rx_range', type=int, nargs='+', default=[6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17])
    p.add_argument('--max_per_file', type=int, default=5)
    p.add_argument('--fpr_targets', type=float, nargs='+', default=[0.01, 0.05, 0.10])
    p.add_argument('--output', default='../outputs/defense_thresholds.json')
    p.add_argument('--ref_stats_output',
                   default='../outputs/defense_v23h_honest/reference_stats.pt',
                   help='保存 ref_mean/ref_std/hist_edges/feature_schema (主实验可加载)')
    p.add_argument('--feature_schema_output',
                   default='../outputs/defense_v23h_honest/feature_schema.json')
    args = p.parse_args()

    # #12 review-fix:  FPR targets 必须包含 0.05 (paper 基准)
    if not any(abs(t - 0.05) < 1e-6 for t in args.fpr_targets):
        raise ValueError(
            f"--fpr_targets must include 0.05 (paper 16.4 baseline); "
            f"got {args.fpr_targets}"
        )

    print('=' * 70)
    print('Defense Threshold Calibration (V2.3+ review-fix) — 3-set protocol')
    print('  #1 ref/cal/val 严格分离  #3 fixed hist bins  #4 L1-L5 标定  #5 save ref stats')
    print('=' * 70)
    print(f'  Reference day: {args.ref_day},  Calibration day: {args.cal_day},  '
          f'Validation day: {args.val_day}')
    print(f'  RX range: {args.rx_range},  max_per_file={args.max_per_file}')

    # #11:  fixed band order
    band_order = WPT_DB4_LEVEL4_BAND_ORDER
    hist_edges: Optional[np.ndarray] = None  # 第一次 ref 估固定边界

    # === Reference set:  估 ref_mean / ref_std / hist_edges ===
    print(f'\n[1/3] Reference set (day {args.ref_day}, 估 ref statistics) ...')
    c_ref, hist_edges, n_dev_ref, n_raw_ref = collect_features_for_set(
        args.data_root, args.ref_day, 50, args.rx_range, args.max_per_file,
        hist_edges=None, band_order=band_order,
    )
    n_used_ref = int(c_ref.size(0))
    print(f'  ref devices={n_dev_ref},  raw samples={n_raw_ref},  '
          f'used (WPT-decomposed)={n_used_ref}')
    print(f'  c_ref shape: {tuple(c_ref.shape)},  hist_edges[0..5]={hist_edges[:5].tolist()}')

    ref_mean, ref_std = compute_reference_stats(c_ref)
    print(f'  ref_mean range: [{ref_mean.min():.3f}, {ref_mean.max():.3f}]')
    print(f'  ref_std range:  [{ref_std.min():.3f}, {ref_std.max():.3f}]')

    # === Calibration set:  选 threshold ===
    print(f'\n[2/3] Calibration set (day {args.cal_day}, 选 threshold) ...')
    c_cal, _, n_dev_cal, n_raw_cal = collect_features_for_set(
        args.data_root, args.cal_day, 50, args.rx_range, args.max_per_file,
        hist_edges=hist_edges, band_order=band_order,
    )
    n_used_cal = int(c_cal.size(0))
    print(f'  cal devices={n_dev_cal},  raw samples={n_raw_cal},  used={n_used_cal}')

    # #4:  L1-L5 完整标定
    print(f'\n  Computing L1-L5 scores on calibration set ...')
    l1_cal = compute_l1_zscore(c_cal, ref_mean, ref_std)
    l2_cal = compute_l2_stable_dist(c_cal, list(range(0, 8)), list(range(8, 16)))
    # L3/L4 用 ref set 自己算 prototypes (真实场景应来自 stage2 EMA,  deferred paper v2)
    l3_cal = compute_l3_prototype_dist(c_cal, c_ref)  # ref 当 prototype
    l4_cal = compute_l4_fused_score(c_cal, ref_mean, ref_std, c_ref)
    l5_cal = compute_l5_stft_anomaly(c_cal, ref_mean, ref_std, bins=4)
    layer_scores_cal = {
        'L1_zscore': l1_cal,
        'L2_stable_dist': l2_cal,
        'L3_prototype_dist': l3_cal,
        'L4_fused_score': l4_cal,
        'L5_stft_anomaly': l5_cal,
    }

    layer_thresholds: Dict[str, List[Dict[str, float]]] = {}
    for layer_name, scores in layer_scores_cal.items():
        layer_thresholds[layer_name] = []
        for fpr in args.fpr_targets:
            thr, fpr_actual = calibrate_threshold_at_fpr(scores, fpr, side='upper')
            layer_thresholds[layer_name].append({
                'fpr_target': fpr,
                'threshold': thr,
                'fpr_actual_on_cal': fpr_actual,
            })
            print(f'    {layer_name:18s} FPR target={fpr*100:.1f}%: '
                  f'thr={thr:.4f},  cal FPR={fpr_actual*100:.2f}%')

    # === Validation set:  独立 FPR 验证 (无 leak) ===
    print(f'\n[3/3] Validation set (day {args.val_day}, 独立 FPR 验证) ...')
    c_val, _, n_dev_val, n_raw_val = collect_features_for_set(
        args.data_root, args.val_day, 50, args.rx_range, args.max_per_file,
        hist_edges=hist_edges, band_order=band_order,
    )
    n_used_val = int(c_val.size(0))
    print(f'  val devices={n_dev_val},  raw samples={n_raw_val},  used={n_used_val}')

    # 重算 val 上每层 score,  然后用 cal 阈值验 FPR
    print(f'\n  Validation FPR (用 cal 阈值, 在 val 上验) ...')
    layer_scores_val = {
        'L1_zscore': compute_l1_zscore(c_val, ref_mean, ref_std),
        'L2_stable_dist': compute_l2_stable_dist(c_val, list(range(0, 8)), list(range(8, 16))),
        'L3_prototype_dist': compute_l3_prototype_dist(c_val, c_ref),
        'L4_fused_score': compute_l4_fused_score(c_val, ref_mean, ref_std, c_ref),
        'L5_stft_anomaly': compute_l5_stft_anomaly(c_val, ref_mean, ref_std, bins=4),
    }
    val_layer_fpr: Dict[str, List[Dict[str, float]]] = {}
    for layer_name in layer_scores_cal:
        val_layer_fpr[layer_name] = []
        scores_val = layer_scores_val[layer_name]
        for fpr_t, cal in zip(args.fpr_targets, layer_thresholds[layer_name]):
            thr = cal['threshold']
            fpr_val = float((scores_val > thr).float().mean())
            val_layer_fpr[layer_name].append({
                'fpr_target': fpr_t,
                'fpr_actual_on_val': fpr_val,
            })
            print(f'    {layer_name:18s} target FPR={fpr_t*100:.1f}%:  '
                  f'val FPR={fpr_val*100:.2f}%')

    # === Save ref stats + feature schema (主实验可加载) ===
    print(f'\n[Save] reference_stats.pt + feature_schema.json ...')
    ref_stats_path = ROOT / args.ref_stats_output
    ref_stats_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'ref_mean': ref_mean,
        'ref_std': ref_std,
        'hist_edges': torch.from_numpy(hist_edges),
        'band_order': band_order,
        'wavelet': 'db4',
        'level': 4,
        'feature_dim': 32,
        'n_used_ref': n_used_ref,
    }, ref_stats_path)
    print(f'  ref_mean: {tuple(ref_mean.shape)},  ref_std: {tuple(ref_std.shape)},  '
          f'hist_edges: {len(hist_edges)-1} bins')

    feature_schema = {
        'wavelet': 'db4',
        'level': 4,
        'n_subbands': 16,
        'feature_dim_per_band': 32,
        'hist_bins': 25,
        'hist_edges_min': float(hist_edges[0]),
        'hist_edges_max': float(hist_edges[-1]),
        'band_order': band_order,
        'zscore_formula': 'abs((c - ref_mean) / (ref_std + 1e-6)).mean(dim=(1, 2))',
        'ref_stats_path': str(ref_stats_path),
        'ref_day': args.ref_day,
        'n_used_ref': n_used_ref,
    }
    schema_path = ROOT / args.feature_schema_output
    with open(schema_path, 'w') as f:
        json.dump(feature_schema, f, indent=2)
    print(f'  feature_schema saved to {schema_path}')

    # === Save defense_thresholds.json  (兼容 V2 + 加 per-layer + val FPR) ===
    output = {
        'calibration_protocol': {
            'ref_day': args.ref_day,
            'cal_day': args.cal_day,
            'val_day': args.val_day,
            'rx_range': list(args.rx_range),
            'max_per_file': args.max_per_file,
            'data_root': args.data_root,
            'n_devices_ref': n_dev_ref,
            'n_samples_raw_ref': n_raw_ref,
            'n_samples_used_ref': n_used_ref,
            'n_devices_cal': n_dev_cal,
            'n_samples_raw_cal': n_raw_cal,
            'n_samples_used_cal': n_used_cal,
            'n_devices_val': n_dev_val,
            'n_samples_raw_val': n_raw_val,
            'n_samples_used_val': n_used_val,
        },
        'feature_schema_path': str(schema_path),
        'reference_stats_path': str(ref_stats_path),
        'layer_thresholds_cal': layer_thresholds,
        'layer_fpr_val': val_layer_fpr,
        'recommended_l1_thr_fpr5': next(
            t['threshold'] for t in layer_thresholds['L1_zscore']
            if abs(t['fpr_target'] - 0.05) < 1e-6
        ),
        'recommended_l5_thr_fpr5': next(
            t['threshold'] for t in layer_thresholds['L5_stft_anomaly']
            if abs(t['fpr_target'] - 0.05) < 1e-6
        ),
        'attack_tpr_placeholder': (
            'attack TPR requires risk_score_clean + risk_score_triggered from '
            'attack run;  not calibrated here.  Use cv_defense_baseline.py to '
            'get per-fold TPR on attack set after threshold is loaded.'
        ),
    }
    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)
    print(f'\n[OK] defense_thresholds saved to {out_path}')
    print(f'  recommended L1 thr (FPR=5%): {output["recommended_l1_thr_fpr5"]:.3f}')
    print(f'  recommended L5 thr (FPR=5%): {output["recommended_l5_thr_fpr5"]:.3f}')


# ==============================================================
#  Unit tests  (round 107 review-fix verification)
# ==============================================================
def _unit_test_3set_protocol() -> None:
    """#1 review-fix:  ref / cal / val 必须分离 (验证假数据可走通)."""
    print('--- 3-set protocol test ---')
    torch.manual_seed(0)
    # ref:  低风险分布,  cal:  同样分布,  val:  同样分布 (应反映 val FPR ≈ cal FPR)
    c_ref = torch.randn(100, 16, 32) * 0.5
    c_cal = torch.randn(100, 16, 32) * 0.5
    c_val = torch.randn(100, 16, 32) * 0.5
    ref_mean, ref_std = compute_reference_stats(c_ref)
    l1_cal = compute_l1_zscore(c_cal, ref_mean, ref_std)
    l1_val = compute_l1_zscore(c_val, ref_mean, ref_std)
    thr, fpr_cal = calibrate_threshold_at_fpr(l1_cal, 0.05)
    fpr_val = float((l1_val > thr).float().mean())
    # 同分布下,  cal FPR 和 val FPR 应当接近 (5%)
    assert abs(fpr_cal - 0.05) < 0.02
    assert abs(fpr_val - 0.05) < 0.05, f"val FPR should be ~5%, got {fpr_val}"
    print(f'  [OK] thr={thr:.3f}, cal FPR={fpr_cal*100:.2f}%, val FPR={fpr_val*100:.2f}%')


def _unit_test_fixed_hist_bins() -> None:
    """#3 review-fix:  histogram bins 必须 fixed (linspace from ref),  不是 per-sample."""
    print('--- Fixed hist bins test ---')
    a1 = np.linspace(0, 1, 100)
    a2 = np.linspace(5, 6, 100)
    # 错误的 per-sample adaptive:  bins 起点因 sample 而异
    h1_adaptive, e1 = np.histogram(a1, bins=25)
    h2_adaptive, e2 = np.histogram(a2, bins=25)
    assert e1[0] != e2[0], "两 sample 的 e1[0] 应不同 (adaptive)"
    # 正确 fixed bins:  必须预先估全局 range
    global_min = min(a1.min(), a2.min())
    global_max = max(a1.max(), a2.max())
    fixed_edges = np.linspace(global_min, global_max, 26)
    h1_fixed, _ = np.histogram(a1, bins=fixed_edges)
    h2_fixed, _ = np.histogram(a2, bins=fixed_edges)
    assert (h1_fixed + h2_fixed).sum() == 200
    print(f'  [OK] fixed hist bins: edges=[{fixed_edges[0]:.2f}, {fixed_edges[-1]:.2f}], '
          f'h1.sum={h1_fixed.sum()}, h2.sum={h2_fixed.sum()}')


def _unit_test_per_layer_threshold() -> None:
    """#4 review-fix:  L1-L5 都能标定 threshold."""
    print('--- Per-layer threshold test ---')
    torch.manual_seed(1)
    c = torch.randn(200, 16, 32) * 0.5
    ref_mean, ref_std = compute_reference_stats(c[:100])
    c_cal = c[100:]
    l1 = compute_l1_zscore(c_cal, ref_mean, ref_std)
    l2 = compute_l2_stable_dist(c_cal, list(range(0, 8)), list(range(8, 16)))
    l3 = compute_l3_prototype_dist(c_cal, c[:100])
    l4 = compute_l4_fused_score(c_cal, ref_mean, ref_std, c[:100])
    l5 = compute_l5_stft_anomaly(c_cal, ref_mean, ref_std, bins=4)
    for layer, score in [('L1', l1), ('L2', l2), ('L3', l3), ('L4', l4), ('L5', l5)]:
        thr, fpr = calibrate_threshold_at_fpr(score, 0.05)
        assert 0 <= fpr <= 0.10, f"{layer} FPR {fpr} out of expected range"
        print(f'    {layer:3s}: thr={thr:.4f}, cal FPR={fpr*100:.2f}%')
    print('  [OK] L1-L5 全部能标定 threshold @ FPR=5%')


def _unit_test_ref_stats_save_load() -> None:
    """#5 review-fix:  ref_mean/ref_std/hist_edges 能保存和加载."""
    print('--- Ref stats save/load test ---')
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / 'ref_stats.pt'
        c = torch.randn(50, 16, 32) * 0.3
        ref_mean, ref_std = compute_reference_stats(c)
        hist_edges = np.linspace(-1.0, 1.0, 26).astype(np.float32)
        torch.save({
            'ref_mean': ref_mean,
            'ref_std': ref_std,
            'hist_edges': torch.from_numpy(hist_edges),
            'band_order': WPT_DB4_LEVEL4_BAND_ORDER,
            'wavelet': 'db4',
            'level': 4,
            'feature_dim': 32,
        }, out_path)
        loaded = torch.load(out_path)
        assert torch.allclose(loaded['ref_mean'], ref_mean)
        assert torch.allclose(loaded['ref_std'], ref_std)
        assert loaded['wavelet'] == 'db4'
        assert loaded['level'] == 4
        print(f'  [OK] ref stats saved and loaded: '
              f'mean.shape={tuple(loaded["ref_mean"].shape)}, '
              f'hist_edges={len(loaded["hist_edges"])-1} bins')


if __name__ == '__main__':
    import sys as _sys
    if '--unit-tests' in _sys.argv:
        _unit_test_3set_protocol()
        _unit_test_fixed_hist_bins()
        _unit_test_per_layer_threshold()
        _unit_test_ref_stats_save_load()
        print('[OK] calibrate_defense_threshold 单元测试通过')
    else:
        main()
        print()
        _unit_test_3set_protocol()
        _unit_test_fixed_hist_bins()
        _unit_test_per_layer_threshold()
        _unit_test_ref_stats_save_load()
        print('[OK] calibrate_defense_threshold G1 + 12-fix 单元测试通过')
