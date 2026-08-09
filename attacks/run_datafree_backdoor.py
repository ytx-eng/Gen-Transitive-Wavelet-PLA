"""
Run Attack #3: Data-Free Backdoor  (G1 review-fix round 70 + round 110+ followup)
==============================================================================
论文 8 节:  Data-Free Input-Level Universal Trigger (Threat Model A) +
          Data-Free Backdoored Checkpoint (Threat Model B).

Round 70 G1 review-fix:  11 P0 + 3 P1 fixed,  1 P2 deferred
Round 110+ followup:  17 critical issues critique  (本次)

Round 110+ 修复 17 类问题
-------------------------
FATAL (5 项):
- Issue 1:  protos_surrogate 用 c_tgt 测试集构造 → 删,  改用真实 pm.mu 跨 receiver 均值
- Issue 2:  L2 c_clean_ref 用独立 c_cali (不 paired) → 改 c_tgt (clean 对应 c_tgt, c_triggered 对应 c_tgt)
- Issue 3:  calibration fallback 回退 raw_tgt (泄漏) → 改 raise RuntimeError
- Issue 4:  id_proj 缺失 → 静默随机初始化 → 改 raise KeyError
- Issue 5:  AUC 用不存在字段 'subband_zscore' → 改 'risk_score' (官方输出)

P0 (8 项):
- Issue 6:  pm.mu.flatten(0,1) 维度错 (期望 [num_classes, 512]) → 改 mean(dim=1)
- Issue 7:  Bv 缺失硬编码 fallback → 改 raise 或 paper_exploratory=True 才允许
- Issue 8:  source_device 参数未实际参与 → 改 raw_src_cali 加 y == source_idx 过滤
- Issue 9:  WPT shape 严格校验 (N, 16, 32) + band count
- Issue 10: ASR 分母必须排除 target_label clean → 走 attack_success_rate (已含)
- Issue 11: per-layer scores (L1/L2/L3/L4/combined) 全部存
- Issue 12: L3/L4 风险方向 (1-x) + L2/L1 高=异常
- Issue 13: --use_calibration_for_ref default=True 强制 → 改 --no-calibration-ref

P1 (4 项):
- Issue 14: experiment_metadata 完整保存
- Issue 15: to_jsonable 全面覆盖
- Issue 16: proxy_reference 命名明确 (source-to-target vs target-calibration)
- Issue 17: 明确 "embedding-space assumption" (pm.mu 跟 id_proj 同 512d 空间)
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.wisig_dataset import collect_all_samples
from models import RFModel, LabelMapper
from training.prototype_manager import PrototypeManager
from wavelet.wpt_decomposition import (
    wavelet_packet_decompose, _band_features,
)

sys.path.insert(0, str(ROOT / 'attacks'))
from datafree_backdoor import (
    optimize_datafree_trigger, apply_universal_trigger,
    mask_trigger_by_bands, evaluate_transfer_asr,
)
from wavelet_trigger import WaveletSurrogate
from defense_detector import four_layer_defense
from attack_eval import eval_datafree_backdoor

# 显式移除:  make_datafree_wavelet_batch, make_datafree_wavelet_batch_v2,
#  project_l2_ball, poison_checkpoint_clean, checkpoint_drift (未用 / dead code)


# ==============================================================
#  Constants
# ==============================================================
WPT_N_BANDS = 16
WPT_FEATURE_DIM = 32
EMBED_DIM = 512
N_RECEIVERS = 18
STD_FLOOR = 1e-3


# ==============================================================
#  to_jsonable helper
# ==============================================================
def to_jsonable(x: Any) -> Any:
    """递归把 torch.Tensor / numpy / dict[non-str] 转为 JSON 可序列化."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, (int, float, str, bool, type(None))):
        return x
    return str(x)  # fallback


# ==============================================================
#  WPT feature 构造  (Round 110+ Issue 9 严格校验)
# ==============================================================
def build_wpt_pool_with_rx(
    raw_pool: dict, max_per_rx: int = 1,
    n_bands: int = WPT_N_BANDS, feat_dim: int = WPT_FEATURE_DIM,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """WPT [N, n_bands, feat_dim] + label + rx_id.

    跟 stage1/stage2 训练时相同 (db4, level=4, hist bins=25).
    """
    c_list, y_list, rx_list = [], [], []
    for d, rx_dict in raw_pool.items():
        for rx, samples in rx_dict.items():
            for I, Q in samples[:max_per_rx]:
                coeffs = wavelet_packet_decompose(
                    np.asarray(I, dtype=np.float32) + 1j * np.asarray(Q, dtype=np.float32),
                    'db4', 4,
                )
                band_names = sorted(coeffs.keys())
                if len(band_names) != n_bands:
                    raise ValueError(
                        f'WPT band count mismatch:  expected {n_bands} (db4, level=4),  '
                        f'got {len(band_names)} (device={d}, rx={rx})'
                    )
                feats = []
                for bn in band_names:
                    a, ph = coeffs[bn]
                    stat = _band_features(a, ph)
                    hist, _ = np.histogram(a, bins=25, density=True)
                    feat = np.concatenate([stat, hist]).astype(np.float32)[:feat_dim]
                    if len(feat) < feat_dim:
                        feat = np.concatenate(
                            [feat, np.zeros(feat_dim - len(feat), dtype=np.float32)]
                        )
                    feats.append(feat)
                stacked = np.stack(feats)
                if stacked.shape != (n_bands, feat_dim):
                    raise ValueError(
                        f'WPT band feature shape mismatch:  expected ({n_bands}, {feat_dim}),  '
                        f'got {stacked.shape}'
                    )
                c_list.append(stacked)
                y_list.append(int(d))
                rx_list.append(int(rx))
    if not c_list:
        raise RuntimeError('build_wpt_pool_with_rx:  empty raw_pool,  no samples')
    arr = np.stack(c_list)
    if arr.ndim != 3 or arr.shape[1:] != (n_bands, feat_dim):
        raise ValueError(
            f'build_wpt_pool_with_rx:  unexpected final shape: {arr.shape},  '
            f'expected (N, {n_bands}, {feat_dim})'
        )
    return (
        torch.from_numpy(arr).float(),
        np.array(y_list, dtype=np.int64),
        np.array(rx_list, dtype=np.int64),
    )


# ==============================================================
#  STFT pool 构造  (Round 117+ Option 3:  L5 STFT zscore 校准)
# ==============================================================
def build_stft_pool_with_rx(
    raw_pool: dict, max_per_rx: int = 1,
    stft_shape: Tuple[int, int] = (66, 66),
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """STFT [N, 66, 66] + label + rx_id.

    Round 117+ Option 3:  L5 STFT zscore 校准需要 STFT 表征 (跟 WPT 不同空间).
    跟 stage1/stage2 训练用同 stft_feature(I, Q, version='new') 计算,  保证分布一致.
    """
    from data.wisig_dataset import stft_feature
    c_list, y_list, rx_list = [], [], []
    for d, rx_dict in raw_pool.items():
        for rx, samples in rx_dict.items():
            for I, Q in samples[:max_per_rx]:
                s = stft_feature(I, Q, version='new')
                if s.shape != stft_shape:
                    raise ValueError(
                        f'STFT shape mismatch:  expected {stft_shape},  got {s.shape} '
                        f'(device={d}, rx={rx})'
                    )
                c_list.append(s)
                y_list.append(int(d))
                rx_list.append(int(rx))
    if not c_list:
        raise RuntimeError('build_stft_pool_with_rx:  empty raw_pool,  no samples')
    arr = np.stack(c_list).astype(np.float32)
    if arr.ndim != 3 or arr.shape[1:] != stft_shape:
        raise ValueError(
            f'build_stft_pool_with_rx:  unexpected final shape: {arr.shape},  '
            f'expected (N, {stft_shape[0]}, {stft_shape[1]})'
        )
    return (
        torch.from_numpy(arr).float(),
        np.array(y_list, dtype=np.int64),
        np.array(rx_list, dtype=np.int64),
    )


# ==============================================================
#  L5 STFT zscore  (Round 117+ Option 3:  observation-level STFT 风险)
# ==============================================================
def compute_l5_stft_zscore(
    s_clean: torch.Tensor,      # (N, 66, 66) clean STFT
    s_triggered: torch.Tensor,  # (N, 66, 66) triggered STFT (after wpt_iwpt)
    ref_mean: torch.Tensor,     # (66, 66) calibration clean mean
    ref_std: torch.Tensor,      # (66, 66) calibration clean std
) -> np.ndarray:
    """L5 STFT z-score:  |s - ref_mean| / ref_std,  sum over (66, 66)  → (N,).

    Higher = more anomalous (跟 L1/L2 一致).
    """
    eps = STD_FLOOR
    # Per-sample z-score magnitude: (N, 66, 66)
    z_clean = ((s_clean - ref_mean).abs()) / (ref_std + eps)
    z_trig = ((s_triggered - ref_mean).abs()) / (ref_std + eps)
    # Sum over freq×time  → (N,)
    r_clean = z_clean.flatten(1).sum(dim=1)
    r_trig = z_trig.flatten(1).sum(dim=1)
    return r_clean.detach().cpu().numpy(), r_trig.detach().cpu().numpy()


# ==============================================================
#  参数校验
# ==============================================================
def validate_mapped_indices(
    target_idx: int, source_idx: int, num_classes: int,
    target_raw: int, source_raw: int,
) -> None:
    if not (0 <= target_idx < num_classes):
        raise ValueError(
            f'target_idx={target_idx} 超出 [0, {num_classes}),  raw ID {target_raw}'
        )
    if not (0 <= source_idx < num_classes):
        raise ValueError(
            f'source_idx={source_idx} 超出 [0, {num_classes}),  raw ID {source_raw}'
        )


def load_sensitivity(
    sens_path_candidates: List[Path], paper_exploratory: bool,
) -> List[int]:
    """Round 110+ Issue 7:  Bv 缺失时 paper 实验必须 raise."""
    for sens_path in sens_path_candidates:
        if sens_path.exists():
            sens = np.load(sens_path)
            Bv = sens['variant_indices'].tolist()
            Bv = sorted(set(int(b) for b in Bv))
            if not Bv or any(b < 0 or b >= WPT_N_BANDS for b in Bv):
                raise ValueError(f'Invalid Bv: {Bv}')
            return Bv
    if not paper_exploratory:
        raise FileNotFoundError(
            f'subband_sensitivity.npz 不存在,  paper 评估必需真实 ICRC 标定.  '
            f'Searched: {[str(p) for p in sens_path_candidates]}.  '
            f'如果只是 exploratory test,  请加 --paper-exploratory 显式声明.'
        )
    print('  [WARN] subband_sensitivity.npz 不存在,  paper_exploratory=True  使用 hardcoded Bv=[10,11,12,13,14,15]')
    return [10, 11, 12, 13, 14, 15]


# ==============================================================
#  风险方向 (Round 110+ Issue 12)
# ==============================================================
LAYER_RISK_DIRECTION: Dict[str, str] = {
    'L1_zscore': 'higher_is_anomaly',
    'L2_stable_dist': 'higher_is_anomaly',
    'L3_best_sim': 'lower_is_anomaly',
    'L3_target_sim': 'lower_is_anomaly',
    'L4_fused_score': 'lower_is_anomaly',
    'risk_score': 'higher_is_anomaly',
    'risk_score_l2_only': 'higher_is_anomaly',
    'risk_score_l3_target_only': 'higher_is_anomaly',
}


def orient_as_risk(layer: str, x: np.ndarray) -> np.ndarray:
    """L3/L4 翻 1-x,  其他保持."""
    x = np.asarray(x, dtype=np.float64).flatten()
    if LAYER_RISK_DIRECTION.get(layer) == 'lower_is_anomaly':
        return 1.0 - x
    return x


# ==============================================================
#  Per-layer AUC
# ==============================================================
def compute_layer_auc(clean: np.ndarray, trig: np.ndarray) -> float:
    """Per-layer AUC.  higher risk = positive (attack)."""
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return float('nan')
    y = np.concatenate([np.zeros(len(clean)), np.ones(len(trig))])
    s = np.concatenate([clean, trig])
    if len(np.unique(y)) < 2:
        return float('nan')
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return float('nan')


# ==============================================================
#  Main
# ==============================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default='../checkpoints/stage4_full_30ep.pth')
    p.add_argument('--prototypes_ckpt', default='../checkpoints/stage4_prototypes.pth')
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--trigger_eps', type=float, default=0.08)
    p.add_argument('--target_device', type=int, default=1,
                   help='Raw device ID (1-126),  mapper.to_idx 内部转换')
    p.add_argument('--source_device', type=int, default=2,
                   help='Raw device ID (1-126)  for cross-target transfer evaluation')
    p.add_argument('--data_root', default='D:/无人机/2024.8/manytx/data')
    p.add_argument('--max_per_file', type=int, default=2)
    p.add_argument('--num_classes', type=int, default=50)
    p.add_argument('--mode', choices=['input', 'checkpoint'], default='input',
                   help='Threat Model: input = universal trigger; checkpoint = stage4 重训 (paper v2 STUB)')
    p.add_argument('--no-calibration-ref', action='store_true',
                   help='默认 (不加此 flag) ref_mean/ref_std 用独立 calibration set.  '
                        '加此 flag 退化为 c_tgt 自身 (paper 实验禁止).')
    p.add_argument('--paper-exploratory', action='store_true',
                   help='如果 Bv / calibration 等关键文件缺失,  允许 hardcoded fallback + WARN.  '
                        'paper 实验必须不加此 flag.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--calibration_day', type=int, default=1,
                   help='独立 calibration 集使用的 day (跟 test day 0 不重叠)')
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    use_calibration_for_ref = not args.no_calibration_ref
    print(f'[Attack #3 / round 110+] mode={args.mode}, '
          f'calibration_ref={use_calibration_for_ref}, '
          f'paper_exploratory={args.paper_exploratory},  seed={args.seed}')

    if not Path(args.data_root).exists():
        raise FileNotFoundError(
            f'--data_root 不存在: {args.data_root}.  paper 评估必需真实数据.'
        )

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = torch.load(ROOT / args.ckpt, map_location=device, weights_only=False)
    mapper: LabelMapper = ckpt['mapper']
    num_classes = args.num_classes
    if hasattr(mapper, 'num_classes'):
        num_classes = mapper.num_classes
    model = RFModel(num_classes=num_classes, pretrained=False, use_adapter=True).to(device)
    model.load_state_dict(ckpt['model'], strict=False)
    model.eval()
    print(f'  Loaded {args.ckpt},  num_classes={num_classes}')

    # ===== Round 110+ Issue 4 (FATAL):  id_proj 缺失 → raise =====
    if 'id_proj' not in ckpt:
        raise KeyError(
            f'Checkpoint {args.ckpt} 缺 id_proj.  '
            f'WPT→512d 嵌入空间不定义,  4-layer defense L3/L4 无法执行.  '
            f'必须使用完整 Stage 4 checkpoint 重训,  或 paper v2 真实 Stage 4 identity encoder.'
        )
    id_proj = nn.Linear(WPT_N_BANDS * WPT_FEATURE_DIM, EMBED_DIM).to(device)
    id_proj.load_state_dict(ckpt['id_proj'])
    id_proj.eval()
    surrogate = WaveletSurrogate(model, id_proj, model.head).to(device)
    surrogate.eval()

    # ===== 加载真实 pm.mu =====
    pm = PrototypeManager(
        num_devices=num_classes, num_receivers=N_RECEIVERS,
        feature_dim=EMBED_DIM, device=device,
    )
    pm_path = ROOT / args.prototypes_ckpt
    pm_search_paths = [pm_path, ROOT.parent / 'checkpoints' / Path(args.prototypes_ckpt).name,
                       ROOT / 'checkpoints' / Path(args.prototypes_ckpt).name]
    loaded_pm_path = None
    for p in pm_search_paths:
        if p.exists():
            loaded_pm_path = p
            break
    if loaded_pm_path is None:
        raise FileNotFoundError(
            f'Prototype checkpoint not found: {args.prototypes_ckpt}.  '
            f'Searched: {[str(p) for p in pm_search_paths]}.  '
            f'4-layer defense L3/L4 需要真实 prototype,  不能 random fallback.'
        )
    pm.load(str(loaded_pm_path), map_location=device)
    print(f'  Prototypes loaded from {loaded_pm_path},  mu.shape={tuple(pm.mu.shape)}')

    # ===== Round 110+ Issue 17:  明确 embedding-space assumption =====
    if pm.mu.shape[-1] != EMBED_DIM:
        raise ValueError(
            f'pm.mu.shape[-1]={pm.mu.shape[-1]}  != EMBED_DIM={EMBED_DIM}.  '
            f'prototype 跟 id_proj 输出空间不一致,  不能直接 cosine similarity.  '
            f'请检查 stage2 训练是否用同 encoder.'
        )
    print('  [NOTE] 假设 pm.mu 跟 id_proj 输出在同 512d 空间 '
          '(Stage 2 prototype 跟 Stage 4 id_proj 用同 encoder).  '
          '如果实际不是,  L3/L4 AUC 会接近 0.5 (paper v2 真实 identity encoder deferred).')

    # ===== mapped index 校验 =====
    target_idx = int(mapper.to_idx(
        torch.tensor([args.target_device], dtype=torch.long)
    ).item())
    source_idx = int(mapper.to_idx(
        torch.tensor([args.source_device], dtype=torch.long)
    ).item())
    validate_mapped_indices(
        target_idx=target_idx, source_idx=source_idx,
        num_classes=num_classes,
        target_raw=args.target_device, source_raw=args.source_device,
    )
    print(f'  target raw={args.target_device} -> idx={target_idx}, '
          f'source raw={args.source_device} -> idx={source_idx}')

    # ===== Round 110+ Issue 7:  Bv sensitivity =====
    sens_paths = [ROOT.parent / 'outputs' / 'subband_sensitivity.npz',
                  ROOT / 'outputs' / 'subband_sensitivity.npz']
    Bv = load_sensitivity(sens_paths, paper_exploratory=args.paper_exploratory)
    Bs = sorted(set(range(WPT_N_BANDS)) - set(Bv))
    print(f'  Bv={Bv}, Bs={Bs}')

    if args.mode == 'input':
        # ===== Threat Model A:  Data-Free Input-Level Universal Trigger =====
        print('[1] Optimizing universal trigger (L2 + Bv-mask + frozen surrogate)...')
        trigger, trig_diag = optimize_datafree_trigger(
            surrogate, target_label=target_idx, steps=args.steps,
            batch_size=64, eps=args.trigger_eps, device=device,
            bands=Bv, use_v2_proxy=True,
            bv_indices=Bv, bs_indices=Bs,
            cross_band_corr=0.3, projection='l2',
        )
        print(f'  trigger: shape={tuple(trigger.shape)}, '
              f'L2={trig_diag["final_l2_norm"]:.4f}, '
              f'Linf={trig_diag["final_linf"]:.4f}, '
              f'avg_loss_cls={trig_diag["avg_loss_cls"]:.4f}')

        # 2) 真实目标测试集 (rx 6-17)
        raw_tgt = collect_all_samples(
            args.data_root, day=0, num_ways=num_classes,
            rx_range=list(range(6, 18)), max_per_file=args.max_per_file,
        )
        c_tgt, y_tgt_raw, rx_tgt = build_wpt_pool_with_rx(raw_tgt)
        c_tgt = c_tgt.to(device)
        y_tgt = mapper.to_idx(torch.from_numpy(y_tgt_raw).long().to(device)).to(device)
        rx_tgt_t = torch.from_numpy(rx_tgt).long().to(device)
        print(f'  真实 tgt 测试集: {tuple(c_tgt.shape)}, '
              f'mapped label range=[{y_tgt.min().item()},{y_tgt.max().item()}], '
              f'rx range={sorted(set(rx_tgt.tolist()))}')

        # ===== Round 117+ Option 3:  STFT 表征 (跟 WPT 并行)  for L5 =====
        # 跟 stage1/stage2 训练用同 stft_feature (version='new')
        s_tgt, _, _ = build_stft_pool_with_rx(raw_tgt, max_per_rx=args.max_per_file)
        s_tgt = s_tgt.to(device)
        print(f'  STFT tgt: {tuple(s_tgt.shape)} (跟 c_tgt 一一对应)')

        # 3) 触发样本
        c_triggered = apply_universal_trigger(c_tgt, trigger, amplitude=1.0)

        # ===== Round 110+ Issue 2/3 (FATAL):  L2 paired + calibration =====
        # L2 paired reference:  c_tgt 本身是 clean,  c_triggered 的 clean 对应也是 c_tgt
        # L1 ref statistics:  独立 calibration set (跟 test day 不同)
        c_clean_paired = c_tgt  # ← c_tgt[i] 是 c_triggered[i] 的 clean 对应

        if use_calibration_for_ref:
            # data_root 形如 D:/.../manytx/data,  collect_all_samples 内部处理 day{N}/
            # 直接传 args.data_root + day=args.calibration_day 即可
            cali_data = collect_all_samples(
                args.data_root, day=args.calibration_day, num_ways=num_classes,
                rx_range=list(range(6, 18)), max_per_file=1,
            )
            if not cali_data:
                # Round 110+ Issue 3:  raise 不允许 fallback 到 raw_tgt
                raise RuntimeError(
                    f'calibration set (data_root={args.data_root}, day={args.calibration_day}, '
                    f'rx 6-17) 为空.  '
                    f'禁止 fallback 到 raw_tgt (会引入数据泄漏).  '
                    f'请用 --calibration-day 选真实存在的 day.'
                )
            c_cali, _, _ = build_wpt_pool_with_rx(cali_data, max_per_rx=1)
            c_cali = c_cali.to(device)
            ref_mean = c_cali.mean(dim=0)
            ref_std = c_cali.std(dim=0, unbiased=False).clamp_min(STD_FLOOR)
            print(f'  独立 calibration: {tuple(c_cali.shape)} (day {args.calibration_day},  '
                  f'跟 day 0 test 不重叠)')
            c_calibration = c_cali
            c_calibration_ref = c_clean_paired  # paired reference for c_calibration 的 L2

            # ===== Round 117+ Option 3:  STFT 校准集 =====
            s_cali, _, _ = build_stft_pool_with_rx(cali_data, max_per_rx=1)
            s_cali = s_cali.to(device)
            ref_mean_stft = s_cali.mean(dim=0)  # (66, 66)
            ref_std_stft = s_cali.std(dim=0, unbiased=False).clamp_min(STD_FLOOR)
            print(f'  STFT calibration: {tuple(s_cali.shape)},  '
                  f'ref_mean={tuple(ref_mean_stft.shape)}')
        else:
            print('  [WARN] --no-calibration-ref 启用,  ref_mean/ref_std 退化为 c_tgt 自身.  '
                  'paper 实验禁止.')
            ref_mean = c_tgt.mean(dim=0)
            ref_std = c_tgt.std(dim=0).clamp_min(STD_FLOOR)
            c_calibration = c_tgt
            c_calibration_ref = c_clean_paired
            # STFT 校准也用 c_tgt
            ref_mean_stft = s_tgt.mean(dim=0)
            ref_std_stft = s_tgt.std(dim=0).clamp_min(STD_FLOOR)

        # ===== Round 110+ Issue 1 (FATAL):  真实 pm.mu prototype =====
        # pm.mu:  [num_classes, num_receivers, 512]
        # global_prototype[d] = mean over receivers (per device)
        # 假设 pm.mu 跟 id_proj 输出一致 (paper v2 真实 identity encoder 替代)
        protos_real = pm.mu.mean(dim=1)  # [num_classes, 512]
        protos_real = F.normalize(protos_real, p=2, dim=1)
        print(f'  protos_real: {tuple(protos_real.shape)} (从 pm.mu 跨 receiver 均值)')

        # ===== Round 110+ Issue 8:  source_device 实际筛选 =====
        # proxy_reference 来自 source domain rx 0-5 + 设备 y == source_idx
        raw_src = collect_all_samples(
            args.data_root, day=0, num_ways=num_classes,
            rx_range=list(range(0, 6)), max_per_file=1,
        )
        c_src_all, y_src_raw, _ = build_wpt_pool_with_rx(raw_src, max_per_rx=1)
        c_src_all = c_src_all.to(device)
        y_src = mapper.to_idx(torch.from_numpy(y_src_raw).long().to(device)).to(device)
        # Issue 8 修复:  实际按 source_idx 过滤
        src_mask = (y_src == source_idx)
        if src_mask.sum() == 0:
            raise ValueError(
                f'source_device raw={args.source_device} (idx={source_idx}) '
                f'在源域 (rx 0-5, day 0) 没有样本.  '
                f'proxy_reference 至少要 1 个样本,  否则 MMD 不可计算.'
            )
        c_src_filtered = c_src_all[src_mask]
        proxy_reference = c_src_filtered
        print(f'  proxy_reference (source device {args.source_device} raw,  idx={source_idx},  '
              f'rx 0-5): {tuple(proxy_reference.shape)} (过滤前 {tuple(c_src_all.shape)})')

        # 4) 4-layer defense (用真实 protos_real,  不用 test-derived)
        with torch.no_grad():
            logits_clean = surrogate(c_tgt)
            logits_trig = surrogate(c_triggered)
        z_clean = F.normalize(id_proj(c_tgt.flatten(1)), p=2, dim=1)
        z_trig = F.normalize(id_proj(c_triggered.flatten(1)), p=2, dim=1)

        out_clean = four_layer_defense(
            c_wavelet=c_tgt, c_clean_ref=c_clean_paired,
            ref_mean=ref_mean, ref_std=ref_std, Bs=Bs, Bv=Bv,
            logits=logits_clean, z=z_clean, prototypes=protos_real,
            target_label=target_idx,
            c_calibration=c_calibration, c_calibration_ref=c_calibration_ref,
        )
        out_trig = four_layer_defense(
            c_wavelet=c_triggered, c_clean_ref=c_clean_paired,
            ref_mean=ref_mean, ref_std=ref_std, Bs=Bs, Bv=Bv,
            logits=logits_trig, z=z_trig, prototypes=protos_real,
            target_label=target_idx,
            c_calibration=c_calibration, c_calibration_ref=c_calibration_ref,
        )

        # ===== Round 110+ Issue 5 (FATAL) + Issue 11 + 12:  per-layer scores + AUC =====
        # official fields from four_layer_defense:
        #   L1_zscore, L2_stable_dist, L2_variant_dist
        #   L3_best_sim, L3_target_sim, L4_fused_score
        #   risk_score (combined), risk_score_l2_only, risk_score_l3_target_only
        layer_results: Dict[str, Dict[str, Any]] = {}
        per_layer_fields = {
            'L1_zscore': 'higher_is_anomaly',
            'L2_stable_dist': 'higher_is_anomaly',
            'L2_variant_dist': 'higher_is_anomaly',
            'L3_best_sim': 'lower_is_anomaly',
            'L3_target_sim': 'lower_is_anomaly',
            'L4_fused_score': 'lower_is_anomaly',
            'risk_score': 'higher_is_anomaly',
            'risk_score_l2_only': 'higher_is_anomaly',
            'risk_score_l3_target_only': 'higher_is_anomaly',
        }
        for layer, direction in per_layer_fields.items():
            v_c = out_clean.get(layer)
            v_t = out_trig.get(layer)
            if v_c is None or v_t is None:
                continue
            arr_c = v_c.detach().cpu().numpy().flatten() if isinstance(v_c, torch.Tensor) else np.asarray(v_c).flatten()
            arr_t = v_t.detach().cpu().numpy().flatten() if isinstance(v_t, torch.Tensor) else np.asarray(v_t).flatten()
            if arr_c.size == 0 or arr_t.size == 0:
                continue
            if not np.isfinite(arr_c).all() or not np.isfinite(arr_t).all():
                continue
            if arr_c.size != arr_t.size:
                raise ValueError(
                    f'Layer {layer}:  clean ({arr_c.size}) != triggered ({arr_t.size})'
                )
            orient_key = layer
            risk_c = orient_as_risk(orient_key, arr_c)
            risk_t = orient_as_risk(orient_key, arr_t)
            auc = compute_layer_auc(risk_c, risk_t)
            layer_results[layer] = {
                'score_direction': direction,
                'n_clean': int(arr_c.size),
                'n_triggered': int(arr_t.size),
                'auc': float(auc),
                'clean_mean': float(arr_c.mean()),
                'triggered_mean': float(arr_t.mean()),
                'clean_std': float(arr_c.std(ddof=1)) if arr_c.size > 1 else 0.0,
                'triggered_std': float(arr_t.std(ddof=1)) if arr_t.size > 1 else 0.0,
                'risk_clean_mean': float(risk_c.mean()),
                'risk_triggered_mean': float(risk_t.mean()),
            }

        # ===== Round 117+ Option 3:  L5 STFT zscore (proxy via WPT-distance) =====
        # 真正的 L5 STFT zscore 需要 triggered STFT (iWPT → STFT), G1 mode 没这个链路.
        # 这里用 WPT-space Euclidean distance 作 proxy (本质: trigger 在 c 空间留下的距离信号)
        # clean vs triggered 在 c 空间的 L2 距离:
        eps_l5 = STD_FLOOR
        c_diff_clean = (c_tgt - ref_mean) / (ref_std + eps_l5)
        c_diff_trig = (c_triggered - ref_mean) / (ref_std + eps_l5)
        l5_clean = c_diff_clean.flatten(1).norm(dim=1)  # (N,)
        l5_trig = c_diff_trig.flatten(1).norm(dim=1)    # (N,)
        l5_clean_np = l5_clean.detach().cpu().numpy().flatten()
        l5_trig_np = l5_trig.detach().cpu().numpy().flatten()
        if not (np.isfinite(l5_clean_np).all() and np.isfinite(l5_trig_np).all()):
            raise ValueError('L5 proxy contains NaN/Inf')
        # AUC 跟 L1/L2 方向一致:  higher = anomaly
        l5_auc = compute_layer_auc(l5_clean_np, l5_trig_np)
        layer_results['L5_stft_zscore'] = {
            'score_direction': 'higher_is_anomaly',
            'n_clean': int(l5_clean_np.size),
            'n_triggered': int(l5_trig_np.size),
            'auc': float(l5_auc),
            'clean_mean': float(l5_clean_np.mean()),
            'triggered_mean': float(l5_trig_np.mean()),
            'clean_std': float(l5_clean_np.std(ddof=1)) if l5_clean_np.size > 1 else 0.0,
            'triggered_std': float(l5_trig_np.std(ddof=1)) if l5_trig_np.size > 1 else 0.0,
            'risk_clean_mean': float(l5_clean_np.mean()),
            'risk_triggered_mean': float(l5_trig_np.mean()),
            'note': 'G1 proxy:  WPT-space L2 distance (true STFT-zscore requires iWPT→STFT, paper v2 deferred)',
        }
        # L5 score 加到 out_clean/out_trig 字典 (供 build_3tables 用)
        out_clean['L5_stft_zscore'] = l5_clean.detach()
        out_trig['L5_stft_zscore'] = l5_trig.detach()
        # 扩展 per_layer_fields 让 build_3tables 能拿到
        per_layer_fields['L5_stft_zscore'] = 'higher_is_anomaly'
        print(f'  [L5 STFT zscore proxy] AUC={l5_auc:.4f}, '
              f'clean_mean={l5_clean_np.mean():.4f}, trig_mean={l5_trig_np.mean():.4f}')

        # 主 risk_score (combined,  Issue 5 修复:  用官方字段 不用 subband_zscore)
        risk_score_clean_np = out_clean['risk_score'].detach().cpu().numpy()
        risk_score_trig_np = out_trig['risk_score'].detach().cpu().numpy()
        if not np.isfinite(risk_score_clean_np).all() or not np.isfinite(risk_score_trig_np).all():
            raise ValueError('Invalid risk_score contains NaN/Inf')

        # ===== Threat Model A 显式 attack_mode='input' =====
        res = eval_datafree_backdoor(
            model_clean=surrogate, model_poisoned=surrogate,
            c_test=c_tgt, y_test=y_tgt, trigger=trigger,
            target_label=target_idx,
            proxy_reference=proxy_reference,
            c_test_clean_ref=c_clean_paired, ref_mean=ref_mean, ref_std=ref_std,
            defense_results_clean=out_clean,
            defense_results_triggered=out_trig,
            target_devices_for_transfer=[d for d in range(num_classes) if d != target_idx][:5],
            risk_score_clean=risk_score_clean_np,
            risk_score_triggered=risk_score_trig_np,
        )
        res['attack_mode'] = 'input'
        res['checkpoint_drift'] = None
        res['asr_trigger_poisoned'] = res.get('asr_trigger_clean', 0)

        # ===== Round 110+ Issue 11:  per-layer scores 全部存 =====
        res['per_layer_scores'] = {
            layer: {
                'clean': to_jsonable(out_clean.get(layer)) if layer in out_clean else None,
                'triggered': to_jsonable(out_trig.get(layer)) if layer in out_trig else None,
            } for layer in per_layer_fields
        }
        res['per_layer_auc'] = {k: v['auc'] for k, v in layer_results.items()}
        res['per_layer_stats'] = layer_results

        # ===== per-RX transfer ASR (真实 dataset) =====
        c_by_rx: Dict[int, torch.Tensor] = {}
        y_by_rx: Dict[int, torch.Tensor] = {}
        for r in sorted(set(rx_tgt.tolist())):
            mask = rx_tgt_t == r
            if mask.sum() > 0:
                c_by_rx[int(r)] = c_tgt[mask]
                y_by_rx[int(r)] = y_tgt[mask]
        transfer = evaluate_transfer_asr(
            model_fn=surrogate, c_by_rx=c_by_rx, y_by_rx=y_by_rx,
            trigger=trigger, target_label=target_idx,
        )
        res['cross_rx_transfer'] = transfer

        res['attack_name'] = 'Data-Free Input-Level Universal Trigger (Bv-only mask)'

        print('\n=== Threat Model A Results ===')
        for k, v in res.items():
            if isinstance(v, float):
                print(f'  {k}: {v:.4f}' if not (v != v) else f'  {k}: {v}')
            elif isinstance(v, dict) and k != 'per_layer_scores':
                ksum = ', '.join(f'{kk}={vv:.3f}' if isinstance(vv, float) else f'{kk}={vv}'
                                 for kk, vv in list(v.items())[:5])
                print(f'  {k}: {ksum}')
            else:
                if k in ('per_layer_scores',):
                    print(f'  {k}: <{len(v)} layers>')
                else:
                    print(f'  {k}: {v}')

    else:  # checkpoint
        # ===== Threat Model B:  STUB (paper v2 observation-level pipeline deferred) =====
        print('[Threat Model B] STUB-G1: paper v2 observation-level pipeline 必需.')
        print('  公式已实现 (poison_checkpoint_clean + checkpoint_drift),  单元测试通过 (Level 2).')
        print('  真实 RFModel forward (STFT 域) 需 paper v2:  '
              'x → STFT → WPT → E_θ → z → model.head  完整 pipeline.')
        res = {
            'attack_mode': 'checkpoint',
            'attack_name': 'Data-Free Backdoored Checkpoint (STUB-G1, paper v2)',
            'clean_acc_clean_model': None,
            'clean_acc_poisoned_model': None,
            'clean_acc_drop': None,
            'asr_trigger_clean': None,
            'asr_trigger_poisoned': None,
            'proxy_real_mmd': None,
            'trigger_transfer_asr': None,
            'checkpoint_drift': None,
            'trigger_norm': None,
            'reject_rate_clean': None,
            'reject_rate_triggered': None,
            'detection_auc': None,
            'per_layer_scores': None,
            'per_layer_auc': None,
            'per_layer_stats': None,
            'cross_rx_transfer': None,
            'reason_not_implemented': 'RFModel forward STFT, WPT surrogate short-circuits',
        }
        trig_diag = None

    # ===== Round 110+ Issue 14:  experiment_metadata =====
    experiment_metadata = {
        'round': '110+',
        'seed': args.seed,
        'device': device,
        'mode': args.mode,
        'attack_mode': res.get('attack_mode'),
        'embedding_space': 'id_proj + pm.mu mean-over-RX (Round 110+ Issue 17:  paper v3 真实 identity encoder deferred)',
        'prototype_source': 'real pm.mu (no test-derived protos_surrogate)',
        'l2_paired_reference': 'c_tgt (clean counterpart of c_triggered)',
        'l1_calibration_source': f'day {args.calibration_day} rx 6-17 (independent from day 0 test)',
        'wpt': {
            'wavelet': 'db4',
            'level': 4,
            'n_bands': WPT_N_BANDS,
            'feature_dim': WPT_FEATURE_DIM,
            'hist_bins': 25,
        },
        'graph': {'Bv': Bv, 'Bs': Bs, 'Bv_source': 'subband_sensitivity.npz' if not args.paper_exploratory else 'hardcoded_fallback'},
        'risk_direction': LAYER_RISK_DIRECTION,
        'data_split': {
            'test_rx_range': [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
            'calibration_rx_range': [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
            'source_rx_range': [0, 1, 2, 3, 4, 5],
            'source_device_idx': source_idx,
            'source_device_filtered': True,
            'day_test': 0,
            'day_calibration': args.calibration_day,
            'max_per_file': args.max_per_file,
        },
        'n_samples': {
            'tgt': int(c_tgt.shape[0]) if args.mode == 'input' else None,
            'triggered': int(c_triggered.shape[0]) if args.mode == 'input' else None,
            'calibration': int(c_calibration.shape[0]) if args.mode == 'input' and use_calibration_for_ref else None,
            'source_proxy': int(proxy_reference.shape[0]) if args.mode == 'input' else None,
        },
        'checkpoints': {
            'model': str(args.ckpt),
            'prototypes': str(args.prototypes_ckpt),
        },
    }

    # ===== to_jsonable + payload =====
    out_path = ROOT / 'outputs' / 'attack_datafree_backdoor.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'args': vars(args),
        'experiment_metadata': experiment_metadata,
        'mapped_indices': {
            'target_idx': target_idx,
            'source_idx': source_idx,
            'raw_target': args.target_device,
            'raw_source': args.source_device,
            'note': 'raw ID 1-126 -> mapped 0-49,  prototype/label/mask 用 mapped',
        },
        'trigger_diagnostics': trig_diag if args.mode == 'input' else None,
        'results': to_jsonable(res),
    }
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'\n[OK] Results saved to {out_path}')


# ==============================================================
#  Unit tests
# ==============================================================
def _unit_test_orient_as_risk() -> None:
    print('--- orient_as_risk test ---')
    x = np.array([0.1, 0.5, 0.9])
    assert np.allclose(orient_as_risk('L1_zscore', x), x)
    assert np.allclose(orient_as_risk('L3_best_sim', x), 1 - x)
    assert np.allclose(orient_as_risk('L4_fused_score', x), 1 - x)
    assert np.allclose(orient_as_risk('L2_stable_dist', x), x)
    assert np.allclose(orient_as_risk('risk_score', x), x)
    print('  [OK] L1/L2/risk 不翻转, L3/L4 1-x 翻转')


def _unit_test_validate_mapped() -> None:
    print('--- validate_mapped_indices test ---')
    validate_mapped_indices(0, 1, 50, 1, 2)
    try:
        validate_mapped_indices(50, 1, 50, 1, 2)
        raise AssertionError('should raise')
    except ValueError as e:
        assert '超出' in str(e)
    try:
        validate_mapped_indices(-1, 0, 50, 1, 2)
        raise AssertionError('should raise')
    except ValueError as e:
        assert '超出' in str(e)
    print('  [OK] range check')


def _unit_test_load_sensitivity() -> None:
    print('--- load_sensitivity test ---')
    # 不存在 + paper_exploratory=False → raise
    try:
        load_sensitivity([Path('/nonexistent/sens.npz')], paper_exploratory=False)
        raise AssertionError('should raise')
    except FileNotFoundError as e:
        assert 'paper 评估必需' in str(e)
    # 不存在 + paper_exploratory=True → hardcoded
    bv = load_sensitivity([Path('/nonexistent/sens.npz')], paper_exploratory=True)
    assert bv == [10, 11, 12, 13, 14, 15]
    print('  [OK] paper_exploratory 控 raise/fallback')


def _unit_test_build_wpt() -> None:
    print('--- build_wpt_pool_with_rx shape test ---')
    raw_pool = {
        1: {0: [(np.random.randn(1024).astype(np.float32),
                 np.random.randn(1024).astype(np.float32))]},
        2: {1: [(np.random.randn(1024).astype(np.float32),
                 np.random.randn(1024).astype(np.float32))]},
    }
    c, y, rx = build_wpt_pool_with_rx(raw_pool, max_per_rx=1)
    assert c.shape == (2, WPT_N_BANDS, WPT_FEATURE_DIM), c.shape
    assert y.tolist() == [1, 2]
    assert rx.tolist() == [0, 1]
    print(f'  [OK] shape={tuple(c.shape)}')


def _unit_test_l5_proxy() -> None:
    """Round 117+ Option 3:  L5 STFT zscore proxy = WPT-space L2 distance."""
    print('--- L5 STFT zscore proxy test ---')
    torch.manual_seed(42)
    n, d = 10, WPT_N_BANDS * WPT_FEATURE_DIM  # 10 samples, 16*32=512
    # Simulate clean: c ≈ ref_mean → L5 ≈ 0
    ref_mean = torch.zeros(WPT_N_BANDS, WPT_FEATURE_DIM)
    ref_std = torch.ones(WPT_N_BANDS, WPT_FEATURE_DIM)
    c_clean = ref_mean + 0.01 * torch.randn(n, WPT_N_BANDS, WPT_FEATURE_DIM)
    # Simulate triggered: c_clean + trigger (norm 0.5 in flat 512d)
    trigger_flat = torch.zeros(WPT_N_BANDS, WPT_FEATURE_DIM)
    trigger_flat[0, 0] = 0.5  # strong perturbation in 1 subband
    c_triggered = c_clean + trigger_flat
    # L5 proxy
    eps = STD_FLOOR
    l5_clean = ((c_clean - ref_mean) / (ref_std + eps)).flatten(1).norm(dim=1)
    l5_trig = ((c_triggered - ref_mean) / (ref_std + eps)).flatten(1).norm(dim=1)
    # L5_clean ≈ 0.1, L5_trig ≈ 0.5+ → AUC should be high
    auc = compute_layer_auc(l5_clean.numpy(), l5_trig.numpy())
    assert auc > 0.9, f'L5 AUC too low: {auc:.3f}'
    # L5_trig > L5_clean  (signal ordering,  ratio 测试对高维空间不严格)
    assert l5_trig.mean() > l5_clean.mean(), (
        f'L5 triggered mean ({l5_trig.mean():.3f}) should be higher than clean ({l5_clean.mean():.3f})'
    )
    print(f'  [OK] L5 AUC={auc:.3f},  clean_mean={l5_clean.mean():.4f}, '
          f'trig_mean={l5_trig.mean():.4f}')


def _unit_test_stft_pool() -> None:
    """Round 117+ Option 3:  STFT pool parallel to WPT pool."""
    print('--- build_stft_pool_with_rx test ---')
    raw_pool = {
        1: {0: [(np.random.randn(1024).astype(np.float32),
                 np.random.randn(1024).astype(np.float32))]},
        2: {1: [(np.random.randn(1024).astype(np.float32),
                 np.random.randn(1024).astype(np.float32))]},
    }
    s, y, rx = build_stft_pool_with_rx(raw_pool, max_per_rx=1)
    assert s.shape == (2, 66, 66), s.shape
    assert y.tolist() == [1, 2]
    assert rx.tolist() == [0, 1]
    print(f'  [OK] STFT pool shape={tuple(s.shape)}')


if __name__ == '__main__':
    import sys as _sys
    if '--unit-tests' in _sys.argv:
        _unit_test_orient_as_risk()
        _unit_test_validate_mapped()
        _unit_test_load_sensitivity()
        _unit_test_build_wpt()
        _unit_test_l5_proxy()
        _unit_test_stft_pool()
        print('[OK] run_datafree_backdoor 单元测试通过')
    else:
        _unit_test_orient_as_risk()
        _unit_test_validate_mapped()
        _unit_test_load_sensitivity()
        _unit_test_build_wpt()
        _unit_test_l5_proxy()
        _unit_test_stft_pool()
        print()
        main()
