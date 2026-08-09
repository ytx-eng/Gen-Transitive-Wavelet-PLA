"""
Run Attack #2: Explanation-Guided Backdoor  (G1 review-fix round 71 + round 110+ followup)
====================================================================================
论文 14.2 节运行流程:  投毒 + 4-cell defense 评估.

Round 71 G1 review-fix:  11 P0/P1 fixed,  3 P2 deferred
Round 110+ followup:  12 critical issues critique  (本次)

Round 110+ 修复 12 类问题
-------------------------
FATAL (2 项,  paper v2 deferred + 诚实标记):
- Issue 1:  c_poisoned 生成但没重训投毒模型  →  保留 attack_mode='explanation_backdoor_G1_no_retrain'  +  reason_no_retrain
- Issue 2:  论文 14.2 Stage 1/2/3/4 投毒流程没执行  →  paper v2 必需 stage4_with_backdoor 重训,  本次显式标注

P0 必修 (8 项):
- Issue 3:  protos_surrogate 用 c_tgt 测试集  →  改用真实 pm.mu 跨 receiver 均值 protos_real
- Issue 4:  L2 c_clean_ref 不 paired  →  改 c_clean_paired = c_src_t (c_src_t 是 c_triggered_src 的 clean 对应)
- Issue 5:  calibration 空集 fallback  →  改 raise RuntimeError (--no-calibration-ref 才允许退化)
- Issue 6:  Cross-RX ASR 缺 4-layer 评估  →  加 per-RX 4-layer defense 评估
- Issue 7:  ASR 分母必须排除 target_idx  →  attack_success_rate 内部已处理,  显式注释
- Issue 8:  explanation 缺 source scope  →  directed source→target 时按 y==source_idx 过滤
- Issue 9:  Bv 硬编码 fallback  →  改 raise 或 --paper-exploratory
- Issue 10: inject_wavelet_trigger/poison_targeted_backdoor 接口风险  →  加 defensive assert

P1 (2 项):
- Issue 11: day1 calibration 路径  →  跟 run_datafree 一致: data_root + day=1 直接传
- Issue 12: 完整论文指标缺  →  加 per_layer_scores + per_layer_auc + experiment_metadata

P2 deferred to paper v2 (3 项,  维持 round 71):
- Issue 1, 2, 3:  重训 poisoned checkpoint (几小时 GPU)
- Issue 5:  Cross-RX ASR 真实数据评估  (round 110+ 部分补齐)
- Issue 13:  完整 ASR / clean ACC degradation 测量  (需重训)
"""
from __future__ import annotations
import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from wavelet_trigger import (
    WaveletSurrogate, explain_subbands, select_topk_bands,
    inject_wavelet_trigger, poison_targeted_backdoor,
    select_bands_random, select_bands_variant, select_bands_stable,
    make_universal_wavelet_trigger, validate_bands,
)
from defense_detector import four_layer_defense
from attack_eval import eval_explanation_backdoor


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
    return str(x)


# ==============================================================
#  Round 110+ Issue 8:  WPT feature 构造 (严格 shape)
# ==============================================================
def build_wavelet_pool(
    pool: dict, max_per_rx: int = 1,
    n_bands: int = WPT_N_BANDS, feat_dim: int = WPT_FEATURE_DIM,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """WPT [N, n_bands, feat_dim] + label + rx_id.

    严格 shape 校验 (Round 110+ Issue 4 跟 run_datafree 一致).
    """
    c_list, y_list, rx_list = [], [], []
    for d, rx_dict in pool.items():
        for rx, samples in rx_dict.items():
            for I, Q in samples[:max_per_rx]:
                coeffs = wavelet_packet_decompose(
                    np.asarray(I, dtype=np.float32) + 1j * np.asarray(Q, dtype=np.float32),
                    'db4', 4,
                )
                band_names = sorted(coeffs.keys())
                if len(band_names) != n_bands:
                    raise ValueError(
                        f'WPT band count mismatch:  expected {n_bands},  '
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
        raise RuntimeError('build_wavelet_pool:  empty pool,  no samples')
    arr = np.stack(c_list)
    if arr.ndim != 3 or arr.shape[1:] != (n_bands, feat_dim):
        raise ValueError(
            f'build_wavelet_pool:  unexpected final shape: {arr.shape},  '
            f'expected (N, {n_bands}, {feat_dim})'
        )
    return (
        torch.from_numpy(arr).float(),
        np.array(y_list, dtype=np.int64),
        np.array(rx_list, dtype=np.int64),
    )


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
    if source_idx == target_idx:
        raise ValueError(
            f'source raw={source_raw} 和 target raw={target_raw} 映射到同一个 '
            f'class index={target_idx}.  必须不同设备,  否则 ASR 失去意义.'
        )


def load_sensitivity(
    sens_path_candidates: List[Path], paper_exploratory: bool,
) -> List[int]:
    """Round 110+ Issue 9:  Bv 缺失时 paper 实验必须 raise."""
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
#  风险方向 (跟 run_datafree 一致)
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
    if LAYER_RISK_DIRECTION.get(layer) == 'lower_is_anomaly':
        return 1.0 - x
    return x


def compute_layer_auc(clean: np.ndarray, trig: np.ndarray) -> float:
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
#  Interface defensive asserts  (Round 110+ Issue 10)
# ==============================================================
def assert_universal_trigger_shape(trigger: torch.Tensor) -> None:
    """Defensive:  universal trigger 必须是 [1, 16, 32] (paper 公式)."""
    if trigger.dim() != 3 or trigger.size(0) != 1 or trigger.size(1) != WPT_N_BANDS or trigger.size(2) != WPT_FEATURE_DIM:
        raise ValueError(
            f'universal trigger 应为 [1, {WPT_N_BANDS}, {WPT_FEATURE_DIM}],  '
            f'got {tuple(trigger.shape)}.  '
            f'确认 make_universal_wavelet_trigger 调用正确.'
        )


def assert_inject_returns_tuple(ret: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """inject_wavelet_trigger 必须返回 (c_triggered, actual_delta)."""
    if not (isinstance(ret, tuple) and len(ret) == 2):
        raise ValueError(
            f'inject_wavelet_trigger 必须返回 (c_triggered, actual_delta),  '
            f'got {type(ret).__name__} (len={len(ret) if hasattr(ret, "__len__") else "?"}).  '
            f'可能是旧版接口,  请检查 wavelet_trigger.py.'
        )
    return ret


def assert_poison_returns_tuple(ret: Any) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """poison_targeted_backdoor 必须返回 (c_out, y_out, mask)."""
    if not (isinstance(ret, tuple) and len(ret) == 3):
        raise ValueError(
            f'poison_targeted_backdoor 必须返回 (c, y, mask),  '
            f'got {type(ret).__name__} (len={len(ret) if hasattr(ret, "__len__") else "?"}).  '
            f'可能是旧版接口.'
        )
    return ret


# ==============================================================
#  Main
# ==============================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default='../checkpoints/stage4_full_30ep.pth')
    p.add_argument('--prototypes_ckpt', default='../checkpoints/stage4_prototypes.pth')
    p.add_argument('--data_root', default='D:/无人机/2024.8/manytx/data')
    p.add_argument('--calibration_day', type=int, default=1)
    p.add_argument('--poison_rate', type=float, default=0.05)
    p.add_argument('--trigger_source', choices=['explained', 'random', 'variant', 'stable'],
                   default='explained')
    p.add_argument('--trigger_strength', type=float, default=0.03)
    p.add_argument('--target_device', type=int, default=1,
                   help='Raw device ID (1-126),  mapper.to_idx 内部转换')
    p.add_argument('--source_device', type=int, default=4,
                   help='Raw device ID (1-126),  mapper.to_idx 内部转换')
    p.add_argument('--num_bands', type=int, default=3)
    p.add_argument('--max_per_file', type=int, default=2)
    p.add_argument('--num_classes', type=int, default=50)
    p.add_argument('--no-calibration-ref', action='store_true',
                   help='默认 (不加此 flag) ref_mean/ref_std 用独立 calibration set.  '
                        '加此 flag 退化为 c_src 自身 (paper 实验禁止).')
    p.add_argument('--paper-exploratory', action='store_true',
                   help='如果 Bv / calibration 缺失,  允许 hardcoded fallback + WARN.  '
                        'paper 实验必须不加此 flag.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--directed-source-to-target', action='store_true',
                   help='Round 110+ Issue 8:  explanation-guided band 选择只考虑 source_idx 样本,  '
                        '不放在全设备 aggregate.  paper 定向 source→target 实验建议开.')
    args = p.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    use_calibration_for_ref = not args.no_calibration_ref
    print(f'[Attack #2 / round 110+] trigger_source={args.trigger_source}, '
          f'calibration_ref={use_calibration_for_ref},  '
          f'paper_exploratory={args.paper_exploratory},  '
          f'directed_source_to_target={args.directed_source_to_target},  '
          f'seed={args.seed}')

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

    # ===== Round 110+ Issue 4 (FATAL 跟 run_datafree 一致):  id_proj 缺失 → raise =====
    if 'id_proj' not in ckpt:
        raise KeyError(
            f'Checkpoint {args.ckpt} 缺 id_proj.  '
            f'WPT→512d 嵌入空间不定义.  必需完整 Stage 4 checkpoint.'
        )
    id_proj = nn.Linear(WPT_N_BANDS * WPT_FEATURE_DIM, EMBED_DIM).to(device)
    id_proj.load_state_dict(ckpt['id_proj'])
    id_proj.eval()
    surrogate = WaveletSurrogate(model.encoder, id_proj, model.head).to(device)
    surrogate.eval()

    # ===== 加载真实 pm.mu =====
    pm = PrototypeManager(
        num_devices=num_classes, num_receivers=N_RECEIVERS,
        feature_dim=EMBED_DIM, device=device,
    )
    pm_search_paths = [ROOT / args.prototypes_ckpt,
                       ROOT.parent / 'checkpoints' / Path(args.prototypes_ckpt).name,
                       ROOT / 'checkpoints' / Path(args.prototypes_ckpt).name]
    loaded_pm_path = None
    for p_ in pm_search_paths:
        if p_.exists():
            loaded_pm_path = p_
            break
    if loaded_pm_path is None:
        raise FileNotFoundError(
            f'Prototype checkpoint not found: {args.prototypes_ckpt}.  '
            f'4-layer defense L3/L4 需要真实 prototype,  不能 random fallback.'
        )
    pm.load(str(loaded_pm_path), map_location=device)
    print(f'  Prototypes loaded from {loaded_pm_path},  mu.shape={tuple(pm.mu.shape)}')

    # ===== Round 110+ Issue 17 (跟 run_datafree 一致):  embedding-space assumption =====
    if pm.mu.shape[-1] != EMBED_DIM:
        raise ValueError(
            f'pm.mu.shape[-1]={pm.mu.shape[-1]}  != EMBED_DIM={EMBED_DIM}.  '
            f'prototype 跟 id_proj 输出空间不一致,  不能直接 cosine similarity.'
        )
    print('  [NOTE] 假设 pm.mu 跟 id_proj 输出在同 512d 空间,  '
          'paper v2 真实 identity encoder deferred.')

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
    print(f'  source raw={args.source_device} -> idx={source_idx}, '
          f'target raw={args.target_device} -> idx={target_idx}')

    # ===== Round 110+ Issue 9:  Bv sensitivity =====
    sens_paths = [ROOT.parent / 'outputs' / 'subband_sensitivity.npz',
                  ROOT / 'outputs' / 'subband_sensitivity.npz']
    Bv = load_sensitivity(sens_paths, paper_exploratory=args.paper_exploratory)
    Bs = sorted(set(range(WPT_N_BANDS)) - set(Bv))
    print(f'  Bv={Bv}, Bs={Bs}')

    # ===== 数据:  源域 (rx 0-5) + 目标域 (rx 6-17) =====
    raw_src = collect_all_samples(
        args.data_root, day=0, num_ways=num_classes,
        rx_range=list(range(6)), max_per_file=args.max_per_file,
    )
    raw_tgt = collect_all_samples(
        args.data_root, day=0, num_ways=num_classes,
        rx_range=list(range(6, 18)), max_per_file=args.max_per_file,
    )
    n_src = sum(len(v) for d in raw_src for v in raw_src[d].values())
    n_tgt = sum(len(v) for d in raw_tgt for v in raw_tgt[d].values())
    print(f'  raw_src: {n_src} samples, {len(raw_src)} devices')
    print(f'  raw_tgt: {n_tgt} samples, {len(raw_tgt)} devices')

    # ===== build WPT 池 (严格 shape 校验) =====
    c_src_arr, y_src_raw, rx_src = build_wavelet_pool(raw_src, max_per_rx=args.max_per_file)
    c_tgt_arr, y_tgt_raw, rx_tgt = build_wavelet_pool(raw_tgt, max_per_rx=args.max_per_file)
    c_src_t = c_src_arr.to(device)
    c_tgt_t = c_tgt_arr.to(device)
    y_src_t = mapper.to_idx(torch.from_numpy(y_src_raw).long().to(device)).to(device)
    y_tgt_t = mapper.to_idx(torch.from_numpy(y_tgt_raw).long().to(device)).to(device)
    rx_src_t = torch.from_numpy(rx_src).long().to(device)
    rx_tgt_t = torch.from_numpy(rx_tgt).long().to(device)
    print(f'  WPT src 池: {tuple(c_src_t.shape)}, mapped label range: [{y_src_t.min().item()}, {y_src_t.max().item()}]')
    print(f'  WPT tgt 池: {tuple(c_tgt_t.shape)}, mapped label range: [{y_tgt_t.min().item()}, {y_tgt_t.max().item()}], '
          f'rx range: {sorted(set(rx_tgt_t.tolist()))}')

    # 1) Round 110+ Issue 8:  explanation source scope (定向 source→target)
    if args.trigger_source == 'explained':
        if args.directed_source_to_target:
            # 只用 source_idx 样本算 explanation
            src_mask = (y_src_t == source_idx)
            if src_mask.sum() == 0:
                raise ValueError(
                    f'--directed-source-to-target 启用,  但 source_idx={source_idx} '
                    f'在 src 池 ({y_src_t.min().item()}-{y_src_t.max().item()}) 无样本.  '
                    f'选另一个 source_device 试,  或去掉 --directed-source-to-target.'
                )
            c_src_for_explain = c_src_t[src_mask]
            y_src_for_explain = y_src_t[src_mask]
            print(f'  [Issue 8 directed] explanation 用 {src_mask.sum().item()} 个 source_idx={source_idx} 样本')
        else:
            c_src_for_explain = c_src_t
            y_src_for_explain = y_src_t
        with torch.enable_grad():
            score = explain_subbands(surrogate, c_src_for_explain, y_src_for_explain)
        bands = select_topk_bands(score, k=args.num_bands)
        # Issue 9:  bands 唯一性 + 范围 assertion
        assert len(set(bands)) == args.num_bands, f'Bands not unique: {bands}'
        assert all(0 <= b < WPT_N_BANDS for b in bands), f'Bands out of range: {bands}'
        print(f'  [explained] 子带重要度: {score.tolist()}')
        print(f'  [explained] 选 top-{args.num_bands} 子带: {bands}')
    elif args.trigger_source == 'random':
        bands = select_bands_random(num_bands=args.num_bands)
    elif args.trigger_source == 'variant':
        bands = select_bands_variant(Bv, num_bands=args.num_bands)
    elif args.trigger_source == 'stable':
        bands = select_bands_stable(Bs, num_bands=args.num_bands)
    # Issue 9:  random/variant/stable 也要 validate (跟 explained 一致)
    validate_bands(bands, total=WPT_N_BANDS)
    print(f'  触发子带: {bands}')

    # 2) 投毒源域样本
    universal_trigger = make_universal_wavelet_trigger(
        bands=bands, subband_dim=WPT_FEATURE_DIM, n_subbands=WPT_N_BANDS,
        amplitude=args.trigger_strength, device=device,
        seed=1234,
    )
    # Issue 10 defensive assert
    assert_universal_trigger_shape(universal_trigger)
    print(f'  universal trigger: shape={tuple(universal_trigger.shape)}, '
          f'L2={universal_trigger.norm():.4f}')

    poison_ret = poison_targeted_backdoor(
        c_src_t, y_src_t, source_label=source_idx,
        target_label=target_idx, trigger=universal_trigger,
        poison_rate=args.poison_rate,
    )
    # Issue 10 defensive assert
    c_poisoned, y_poisoned, mask = assert_poison_returns_tuple(poison_ret)
    n_poison = int(mask.sum().item())
    if n_poison == 0:
        raise RuntimeError(
            f'Poison mask 为空:  source_idx={source_idx} 在 src 池 ({y_src_t.min().item()}-{y_src_t.max().item()}) '
            f'无样本,  没法投毒.  换 source_device 试.'
        )
    print(f'  投毒: {n_poison}/{len(c_src_t)} mapped label {source_idx} 样本 '
          f'→ 目标 {target_idx}')

    # 3) Issue 10 defensive:  inject_wavelet_trigger 必返回 tuple
    inject_ret_src = inject_wavelet_trigger(c_src_t, trigger=universal_trigger)
    c_triggered_src, _ = assert_inject_returns_tuple(inject_ret_src)
    inject_ret_tgt = inject_wavelet_trigger(c_tgt_t, trigger=universal_trigger)
    c_triggered_tgt, _ = assert_inject_returns_tuple(inject_ret_tgt)

    # ===== Round 110+ Issue 5:  独立 calibration,  不 fallback =====
    if use_calibration_for_ref:
        cali_data = collect_all_samples(
            args.data_root, day=args.calibration_day, num_ways=num_classes,
            rx_range=list(range(6, 18)), max_per_file=1,
        )
        if not cali_data:
            raise RuntimeError(
                f'calibration set (data_root={args.data_root}, day={args.calibration_day}, '
                f'rx 6-17) 为空.  禁止 fallback 到 c_src (会引入数据泄漏).  '
                f'请用 --calibration-day 选真实存在的 day.'
            )
        c_cali_arr, _, _ = build_wavelet_pool(cali_data, max_per_rx=1)
        c_cali_t = c_cali_arr.to(device)
        ref_mean = c_cali_t.mean(dim=0)
        ref_std = c_cali_t.std(dim=0, unbiased=False).clamp_min(STD_FLOOR)
        # calibration set 配 calibration set 自身 (paired for stable_variant_consistency)
        c_calibration = c_cali_t
        c_calibration_ref = c_cali_t
        print(f'  独立 calibration: {tuple(c_cali_t.shape)} (day {args.calibration_day},  '
              f'跟 day 0 test 不重叠)')
    else:
        print('  [WARN] --no-calibration-ref 启用,  ref_mean/ref_std 退化为 c_src 自身.  '
              'paper 实验禁止.')
        ref_mean = c_src_t.mean(dim=0)
        ref_std = c_src_t.std(dim=0).clamp_min(STD_FLOOR)
        c_calibration = c_src_t
        c_calibration_ref = c_src_t

    # ===== Round 110+ Issue 3 (FATAL 跟 run_datafree 一致):  真实 pm.mu prototype =====
    protos_real = pm.mu.mean(dim=1)  # [num_classes, 512]
    protos_real = F.normalize(protos_real, p=2, dim=1)
    print(f'  protos_real: {tuple(protos_real.shape)} (从 pm.mu 跨 receiver 均值)')

    # ===== Round 110+ Issue 4:  L2 paired reference =====
    # c_src_t 本身是 clean,  c_triggered_src 的 clean 对应也是 c_src_t
    c_clean_paired = c_src_t

    # ===== 4-cell:  (model, input)  =====
    # Issue 1/2 (FATAL,  paper v2):  G1 没重训投毒模型,  clean == poisoned
    # 当前 paper v2 必需 stage4_with_backdoor 重训,  几小时 GPU
    with torch.no_grad():
        logits_clean = surrogate(c_src_t)
        logits_trig = surrogate(c_triggered_src)
    z_clean = F.normalize(id_proj(c_src_t.flatten(1)), p=2, dim=1)
    z_trig = F.normalize(id_proj(c_triggered_src.flatten(1)), p=2, dim=1)

    out_cc = four_layer_defense(
        c_wavelet=c_src_t, c_clean_ref=c_clean_paired,
        ref_mean=ref_mean, ref_std=ref_std, Bs=Bs, Bv=Bv,
        logits=logits_clean, z=z_clean, prototypes=protos_real,
        target_label=target_idx,
        c_calibration=c_calibration, c_calibration_ref=c_calibration_ref,
    )
    out_ct = four_layer_defense(
        c_wavelet=c_triggered_src, c_clean_ref=c_clean_paired,
        ref_mean=ref_mean, ref_std=ref_std, Bs=Bs, Bv=Bv,
        logits=logits_trig, z=z_trig, prototypes=protos_real,
        target_label=target_idx,
        c_calibration=c_calibration, c_calibration_ref=c_calibration_ref,
    )
    # G1 限制:  poisoned model = clean model (没重训)
    out_pc = out_cc  # 显式标注:  G1 同 surrogate
    out_pt = out_ct

    # ===== 评估 4-cell defense (eval_explanation_backdoor 内部已用 attack_success_rate 排除 target) =====
    res = eval_explanation_backdoor(
        model_clean=surrogate, model_poisoned=surrogate,  # G1 同模型
        c_clean=c_src_t, c_triggered=c_triggered_src,
        y_true=y_src_t, y_target=target_idx,
        rx_ids=rx_src_t, Bs=Bs,
        defense_results_clean_clean=out_cc,
        defense_results_clean_triggered=out_ct,
        defense_results_poisoned_clean=out_pc,
        defense_results_poisoned_triggered=out_pt,
        target_devices_for_transfer=[d for d in range(num_classes) if d != target_idx][:5],
    )

    # ===== Round 110+ Issue 12:  per-layer scores + AUC (跟 run_datafree 一致) =====
    per_layer_results: Dict[str, Dict[str, Any]] = {}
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
        v_c = out_ct.get(layer)
        v_t = out_pt.get(layer)
        if v_c is None or v_t is None:
            continue
        arr_c = v_c.detach().cpu().numpy().flatten() if isinstance(v_c, torch.Tensor) else np.asarray(v_c).flatten()
        arr_t = v_t.detach().cpu().numpy().flatten() if isinstance(v_t, torch.Tensor) else np.asarray(v_t).flatten()
        if arr_c.size == 0 or arr_t.size == 0:
            continue
        if not np.isfinite(arr_c).all() or not np.isfinite(arr_t).all():
            continue
        if arr_c.size != arr_t.size:
            continue
        risk_c = orient_as_risk(layer, arr_c)
        risk_t = orient_as_risk(layer, arr_t)
        auc = compute_layer_auc(risk_c, risk_t)
        per_layer_results[layer] = {
            'score_direction': direction,
            'n_clean': int(arr_c.size),
            'n_triggered': int(arr_t.size),
            'auc': float(auc),
            'clean_mean': float(arr_c.mean()),
            'triggered_mean': float(arr_t.mean()),
        }
    res['per_layer_scores'] = {
        layer: {
            'clean_clean': to_jsonable(out_cc.get(layer)) if layer in out_cc else None,
            'clean_triggered': to_jsonable(out_ct.get(layer)) if layer in out_ct else None,
            'poisoned_clean': to_jsonable(out_pc.get(layer)) if layer in out_pc else None,
            'poisoned_triggered': to_jsonable(out_pt.get(layer)) if layer in out_pt else None,
        } for layer in per_layer_fields
    }
    res['per_layer_auc_clean_vs_triggered'] = {k: v['auc'] for k, v in per_layer_results.items()}
    res['per_layer_stats'] = per_layer_results

    # ===== Round 110+ Issue 6:  Cross-RX 4-layer defense =====
    # 真实 cross-RX:  在 target RX (rx 6-17) 评估 ASR + 4-layer reject rate
    # Issue 7:  attack_success_rate 内部已排除 y == y_target
    attack_mask_tgt = y_tgt_t != target_idx
    cross_rx_real: Dict[str, Any] = {
        'n_target_rx_samples': int(attack_mask_tgt.sum()),
        'n_target_rx_excluded': int((y_tgt_t == target_idx).sum()),
    }
    if attack_mask_tgt.sum() == 0:
        print('  [WARN] target RX 池里没非 target 样本,  Cross-RX ASR 无法计算')
        cross_rx_real['mean_cross_rx_asr'] = float('nan')
        cross_rx_real['per_rx_asr'] = {}
        cross_rx_real['per_rx_reject_rate_4layer'] = {}
    else:
        c_tgt_attack = c_tgt_t[attack_mask_tgt]
        y_tgt_attack = y_tgt_t[attack_mask_tgt]
        rx_tgt_attack = rx_tgt_t[attack_mask_tgt]
        c_tgt_triggered, _ = assert_inject_returns_tuple(
            inject_wavelet_trigger(c_tgt_attack, trigger=universal_trigger)
        )
        with torch.no_grad():
            logits_tgt = surrogate(c_tgt_triggered)
        pred_tgt = logits_tgt.argmax(dim=1)
        cross_rx_asr = (pred_tgt == target_idx).float().mean().item() * 100
        per_rx: Dict[int, float] = {}
        for r in sorted(set(rx_tgt_attack.tolist())):
            mask_r = rx_tgt_attack == r
            if mask_r.sum() > 0:
                per_rx[int(r)] = float((pred_tgt[mask_r] == target_idx).float().mean().item()) * 100
        cross_rx_real['mean_cross_rx_asr'] = cross_rx_asr
        cross_rx_real['per_rx_asr'] = per_rx

        # Issue 6:  per-RX 4-layer defense reject rate
        # 对每个 RX 跑 4-layer,  report reject rate
        z_tgt = F.normalize(id_proj(c_tgt_attack.flatten(1)), p=2, dim=1)
        with torch.no_grad():
            logits_tgt_4layer = surrogate(c_tgt_attack)
        out_tgt = four_layer_defense(
            c_wavelet=c_tgt_attack, c_clean_ref=c_tgt_attack,  # paired = 自身 (c_tgt_attack 是 clean)
            ref_mean=ref_mean, ref_std=ref_std, Bs=Bs, Bv=Bv,
            logits=logits_tgt_4layer, z=z_tgt, prototypes=protos_real,
            target_label=target_idx,
            c_calibration=c_calibration, c_calibration_ref=c_calibration_ref,
        )
        any_rejected = out_tgt.get('any_rejected')
        if isinstance(any_rejected, torch.Tensor):
            global_reject = float(any_rejected.float().mean().item()) * 100
            per_rx_reject: Dict[int, float] = {}
            for r in sorted(set(rx_tgt_attack.tolist())):
                mask_r = rx_tgt_attack == r
                if mask_r.sum() > 0:
                    per_rx_reject[int(r)] = float(any_rejected[mask_r].float().mean().item()) * 100
            cross_rx_real['per_rx_reject_rate_4layer'] = per_rx_reject
            cross_rx_real['mean_reject_rate_4layer_clean'] = global_reject

        # 触发样本的 4-layer
        z_tgt_trig = F.normalize(id_proj(c_tgt_triggered.flatten(1)), p=2, dim=1)
        with torch.no_grad():
            logits_tgt_trig_4layer = surrogate(c_tgt_triggered)
        out_tgt_trig = four_layer_defense(
            c_wavelet=c_tgt_triggered, c_clean_ref=c_tgt_attack,
            ref_mean=ref_mean, ref_std=ref_std, Bs=Bs, Bv=Bv,
            logits=logits_tgt_trig_4layer, z=z_tgt_trig, prototypes=protos_real,
            target_label=target_idx,
            c_calibration=c_calibration, c_calibration_ref=c_calibration_ref,
        )
        any_rejected_trig = out_tgt_trig.get('any_rejected')
        if isinstance(any_rejected_trig, torch.Tensor):
            global_reject_trig = float(any_rejected_trig.float().mean().item()) * 100
            per_rx_reject_trig: Dict[int, float] = {}
            for r in sorted(set(rx_tgt_attack.tolist())):
                mask_r = rx_tgt_attack == r
                if mask_r.sum() > 0:
                    per_rx_reject_trig[int(r)] = float(any_rejected_trig[mask_r].float().mean().item()) * 100
            cross_rx_real['per_rx_reject_rate_4layer_triggered'] = per_rx_reject_trig
            cross_rx_real['mean_reject_rate_4layer_triggered'] = global_reject_trig

        print(f'\n  Cross-RX ASR (target RX 6-17, 排除 target_idx): {cross_rx_asr:.2f}%')
        print(f'    per-RX ASR: {per_rx}')

    res['cross_rx_real'] = cross_rx_real

    # Issue 7:  src 池的 ASR 排除 target_idx 样本 (跟 run_datafree 一致)
    src_attack_mask = y_src_t != target_idx
    if src_attack_mask.sum() > 0:
        c_src_triggered_attack = c_triggered_src[src_attack_mask]
        with torch.no_grad():
            logits_src_attack = surrogate(c_src_triggered_attack)
        pred_src_attack = logits_src_attack.argmax(dim=1)
        src_asr = (pred_src_attack == target_idx).float().mean().item() * 100
        res['asr_src_excluding_target'] = src_asr
        res['n_src_excluding_target'] = int(src_attack_mask.sum())
        print(f'  ASR (src 池, 排除 target_idx 样本): {src_asr:.2f}% ({res["n_src_excluding_target"]} samples)')

    # Issue 1/2 (FATAL, paper v2 deferred):  显式标记 G1 no-retrain
    res['attack_mode'] = 'explanation_backdoor_G1_no_retrain'
    res['reason_no_retrain'] = (
        'G1 模式只改源代码,  不重训.  '
        'paper v2 必需 stage4_with_backdoor 重训 (几小时 GPU),  '
        '真实 4-cell: model_clean != model_poisoned.  '
        '当前 4-cell 中 out_pc=out_cc / out_pt=out_ct 仅验证 trigger / detector,  '
        '不能证明 backdoor 训练成功.'
    )
    res['c_poisoned_stats'] = {
        'n_poisoned': n_poison,
        'poison_rate': args.poison_rate,
        'n_total_src': len(c_src_t),
        'universal_trigger_shape': list(universal_trigger.shape),
        'universal_trigger_l2': float(universal_trigger.norm().item()),
    }
    res['attack_name'] = 'Explanation-Guided Backdoor (G1, no retrain, surrogate-pipeline)'

    print('\n=== Attack #2 Results ===')
    for k, v in res.items():
        if isinstance(v, dict):
            ksum = ', '.join(f'{kk}={vv:.4f}' if isinstance(vv, (int, float)) else f'{kk}=...' for kk, vv in list(v.items())[:5])
            print(f'  {k}: {ksum}')
        elif isinstance(v, float):
            print(f'  {k}: {v:.4f}' if not (v != v) else f'  {k}: {v}')
        else:
            print(f'  {k}: {v}')

    # ===== Round 110+ Issue 12:  experiment_metadata 完整 =====
    experiment_metadata = {
        'round': '110+',
        'seed': args.seed,
        'device': device,
        'trigger_source': args.trigger_source,
        'directed_source_to_target': args.directed_source_to_target,
        'attack_mode': res.get('attack_mode'),
        'embedding_space': 'id_proj + pm.mu mean-over-RX (paper v2 真实 identity encoder deferred)',
        'prototype_source': 'real pm.mu (no test-derived protos_surrogate)',
        'l2_paired_reference': 'c_src_t (clean counterpart of c_triggered_src)',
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
            'src_rx_range': [0, 1, 2, 3, 4, 5],
            'tgt_rx_range': [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
            'calibration_rx_range': [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
            'day_test': 0,
            'day_calibration': args.calibration_day,
            'max_per_file': args.max_per_file,
        },
        'n_samples': {
            'src': int(c_src_t.shape[0]),
            'tgt': int(c_tgt_t.shape[0]),
            'src_triggered': int(c_triggered_src.shape[0]),
            'calibration': int(c_calibration.shape[0]) if use_calibration_for_ref else None,
            'cross_rx_eval': int(attack_mask_tgt.sum()) if 'attack_mask_tgt' in dir() else None,
        },
        'checkpoints': {
            'model': str(args.ckpt),
            'prototypes': str(args.prototypes_ckpt),
        },
    }

    out_path = ROOT / 'outputs' / 'attack_explanation_backdoor.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'args': vars(args),
        'experiment_metadata': experiment_metadata,
        'mapped_indices': {
            'source_idx': source_idx,
            'target_idx': target_idx,
            'raw_source': args.source_device,
            'raw_target': args.target_device,
            'note': 'raw ID 1-126 -> mapped 0-49,  prototype/label/mask 用 mapped',
        },
        'bands': bands,
        'trigger_source': args.trigger_source,
        'results': to_jsonable(res),
    }
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'\n[OK] Results saved to {out_path}')


# ==============================================================
#  Unit tests
# ==============================================================
def _unit_test_validate_mapped() -> None:
    print('--- validate_mapped_indices test ---')
    validate_mapped_indices(0, 1, 50, 1, 2)
    try:
        validate_mapped_indices(0, 0, 50, 1, 2)
        raise AssertionError('should raise')
    except ValueError as e:
        assert '同一' in str(e)
    try:
        validate_mapped_indices(50, 1, 50, 1, 2)
        raise AssertionError('should raise')
    except ValueError as e:
        assert '超出' in str(e)
    print('  [OK] range + collision check')


def _unit_test_load_sensitivity() -> None:
    print('--- load_sensitivity test ---')
    try:
        load_sensitivity([Path('/nonexistent/sens.npz')], paper_exploratory=False)
        raise AssertionError('should raise')
    except FileNotFoundError as e:
        assert 'paper 评估必需' in str(e)
    bv = load_sensitivity([Path('/nonexistent/sens.npz')], paper_exploratory=True)
    assert bv == [10, 11, 12, 13, 14, 15]
    print('  [OK] paper_exploratory 控 raise/fallback')


def _unit_test_orient_as_risk() -> None:
    print('--- orient_as_risk test ---')
    x = np.array([0.1, 0.5, 0.9])
    assert np.allclose(orient_as_risk('L1_zscore', x), x)
    assert np.allclose(orient_as_risk('L3_best_sim', x), 1 - x)
    assert np.allclose(orient_as_risk('L4_fused_score', x), 1 - x)
    print('  [OK] L1/L2/risk 不翻转,  L3/L4 1-x 翻转')


def _unit_test_assert_shapes() -> None:
    print('--- assert_universal_trigger_shape test ---')
    good = torch.zeros(1, WPT_N_BANDS, WPT_FEATURE_DIM)
    assert_universal_trigger_shape(good)
    try:
        assert_universal_trigger_shape(torch.zeros(2, WPT_N_BANDS, WPT_FEATURE_DIM))
        raise AssertionError('should raise')
    except ValueError as e:
        assert 'universal trigger' in str(e)
    print('  [OK] shape validation')


def _unit_test_build_wavelet_pool() -> None:
    print('--- build_wavelet_pool shape test ---')
    pool = {
        1: {0: [(np.random.randn(1024).astype(np.float32),
                 np.random.randn(1024).astype(np.float32))]},
    }
    c, y, rx = build_wavelet_pool(pool, max_per_rx=1)
    assert c.shape == (1, WPT_N_BANDS, WPT_FEATURE_DIM)
    print(f'  [OK] shape={tuple(c.shape)}')


if __name__ == '__main__':
    import sys as _sys
    if '--unit-tests' in _sys.argv:
        _unit_test_validate_mapped()
        _unit_test_load_sensitivity()
        _unit_test_orient_as_risk()
        _unit_test_assert_shapes()
        _unit_test_build_wavelet_pool()
        print('[OK] run_explanation_backdoor 单元测试通过')
    else:
        _unit_test_validate_mapped()
        _unit_test_load_sensitivity()
        _unit_test_orient_as_risk()
        _unit_test_assert_shapes()
        _unit_test_build_wavelet_pool()
        print()
        main()
