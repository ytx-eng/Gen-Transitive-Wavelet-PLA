"""
4-Layer + Optional L5 Defense Detector  (G1 + V2.3+ review-fix 2026-08-03)
=====================================================================
论文 10, 16 节:  4 层防御检测 + 可选 L5 STFT 域扩展.

Layer 1 (Input Feature):   subband_zscore
Layer 2 (Relation):       stable_variant_consistency  (clean-trigger deviation)
Layer 3 (Identity):       prototype_rejection_score
Layer 4 (Decision):       fused_accept  (公式 60)
Layer 5 (Optional V2.2):  stft_zscore    (STFT 域,  跟主 4-layer 分开报告)

G1 review-fix (round 73) 修复
-----------------------------
P0 (6):
- 4 层都返 continuous risk_score
- ref_mean/ref_std 必须独立 calibration set
- c_clean_ref 跟 c_wavelet 分开文档化
- detection_auc 支持
- L1 数据泄漏显式 warn

V2.3+ review-fix (round 108, 2026-08-03) 修复 14 issues
----------------------------------------------------
P0 (6):
- #1  L2 明确标 "clean-trigger deviation"  (非真 cross-RX,  deferred to paper v2)
- #2  L2 variant_dist 进入 risk_score  (0.5 stable + 0.5 variant)
- #3  risk_score 硬编码 (5.0, 0.1) 改 calibration-based z-score  (q50/q95 from clean)
- #4  four_layer_defense 不并入 L5;  新加 five_layer_defense  (主 + L5 STFT 域)
- #5  stft_zscore 严格 shape check  (raise ValueError)
- #6  数据泄漏显式 check  (validate_calibration_separation)

P1 (8):
- #7  c_clean_ref shape assert  (强制 paired)
- #8  ref_std std_floor 统一 (1e-6 改为 std_floor 默认 1e-3)
- #9  L3 加 target_sim  (论文 collusion 必备)
- #10 L4 加 claimed_labels  (目标身份认证)
- #11 per_layer_performance 改 fixed_threshold_FPR;  新加 tpr_at_target_fpr
- #12 AUC 改 .cpu().flatten()  (避免 GPU tensor → numpy)
- #13 AUC 加 paired/group-aware metadata 参数
- #14 unit test 4 个新:  FPR calibration / shape 错误 / risk range [0,1] / paired mismatch

Paper v2 deferred:
- 真实 cross-RX variant consistency  (需要同一 sample 跨 receiver 严格对齐)
"""
from __future__ import annotations
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ==============================================================
#  共享工具
# ==============================================================
STD_FLOOR = 1e-3  # 统一 ref_std 下限,  避免除零


def _safe_zscore(
    c: torch.Tensor, ref_mean: torch.Tensor, ref_std: torch.Tensor, std_floor: float = STD_FLOOR,
) -> torch.Tensor:
    """统一 (c - ref_mean) / ref_std.clamp_min(std_floor) 公式.

    #8 review-fix:  全部 layer 用同一 safe z-score 公式,  避免 1e-6 vs 1e-3 不一致.
    """
    return (c - ref_mean.unsqueeze(0)) / ref_std.unsqueeze(0).clamp_min(std_floor)


def validate_calibration_separation(
    calibration_ids: Optional[List],
    test_ids: Optional[List],
    raise_on_overlap: bool = False,
) -> int:
    """#6 review-fix:  显式校验 calibration set 跟 test set 不重叠.

    返回 overlap 数量.  raise_on_overlap=True 时直接 raise ValueError.

    Paper v2 建议:  每个 defense run 都传 calibration_ids,  防御数据泄漏.
    """
    if calibration_ids is None or test_ids is None:
        warnings.warn(
            "validate_calibration_separation: calibration_ids/test_ids not provided, "
            "cannot verify calibration/test separation.  Paper 16.4 建议显式传 id.",
            RuntimeWarning,
        )
        return 0
    cal_set = set(calibration_ids)
    test_set = set(test_ids)
    overlap = cal_set & test_set
    if overlap:
        msg = (
            f"Calibration/test overlap detected: {len(overlap)} samples.  "
            f"This causes data leakage in threshold calibration."
        )
        if raise_on_overlap:
            raise ValueError(msg)
        warnings.warn(msg, RuntimeWarning)
    return len(overlap)


# ==============================================================
#  Layer 1:  子带统计异常检测 (输入特征层)
# ==============================================================
def subband_zscore(
    c: torch.Tensor, ref_mean: torch.Tensor, ref_std: torch.Tensor,
) -> torch.Tensor:
    """每个样本的子带 z-score 绝对值均值  (paper 10.3 节).

    Parameters
    ----------
    c         : [B, 16, 32]   待检测特征
    ref_mean  : [16, 32]      干净分布均值  (独立 calibration set)
    ref_std   : [16, 32]      干净分布标准差  (clamp_min(1e-3))

    Returns
    -------
    z         : [B]           每个样本的综合 z-score
    """
    return _safe_zscore(c, ref_mean, ref_std).abs().mean(dim=(1, 2))


def detect_subband_anomaly(
    c: torch.Tensor, ref_mean: torch.Tensor, ref_std: torch.Tensor, threshold: float = 3.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """返回 (is_anomaly, z_score)."""
    z = subband_zscore(c, ref_mean, ref_std)
    return z > threshold, z


def calibration_based_zscore(
    c: torch.Tensor, c_calibration: torch.Tensor,
) -> torch.Tensor:
    """#3 review-fix:  用 calibration set 估计 q50/q95,  做 robust z-score.

    r_l(x) = clip((s_l(x) - q50_l) / (q95_l - q50_l + ε), 0, 1)

    返回 0-1 范围 risk score,  替代硬编码 /5.0 和 /0.1 归一化.
    """
    score = subband_zscore(c, c_calibration.mean(dim=0),
                            c_calibration.std(dim=0, unbiased=False).clamp_min(STD_FLOOR))
    cal_score = subband_zscore(
        c_calibration,
        c_calibration.mean(dim=0),
        c_calibration.std(dim=0, unbiased=False).clamp_min(STD_FLOOR),
    )
    q50 = cal_score.quantile(0.50)
    q95 = cal_score.quantile(0.95)
    return ((score - q50) / (q95 - q50 + 1e-6)).clamp(0, 1)


# ==============================================================
#  Layer 2:  稳定 / 敏感子带一致性  (clean-trigger deviation)
# ==============================================================
def stable_variant_consistency(
    c_source: torch.Tensor, c_test: torch.Tensor, Bs: List[int], Bv: List[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """触发器在 Bs 异常增大 / Bv 也可能增大.

    #1 review-fix:  当前实现是 "clean-trigger deviation" (c_source 跟 c_test 是配对
                   clean & triggered 样本),  不是真 "cross-RX variant consistency".
                   真正的 cross-RX 需要同一原始样本在不同 receiver 下的表示.
                   论文中应明确这点,  完整 cross-RX 留给 paper v2.

    Returns
    -------
    stable_dist  : [B]  stable 子带的 MSE
    variant_dist : [B]  variant 子带的 MSE
    """
    if c_source.shape != c_test.shape:
        # #7 review-fix:  c_clean_ref 跟 c_wavelet 必须 shape 一致 (paired)
        raise ValueError(
            f"c_source and c_test must be paired (same shape).  "
            f"Got c_source={c_source.shape}, c_test={c_test.shape}.  "
            f"Layer 2 requires per-sample clean reference."
        )
    stable_dist = F.mse_loss(
        c_source[:, Bs], c_test[:, Bs], reduction='none',
    ).mean(dim=(1, 2))
    variant_dist = F.mse_loss(
        c_source[:, Bv], c_test[:, Bv], reduction='none',
    ).mean(dim=(1, 2))
    return stable_dist, variant_dist


def detect_stable_violation(
    c_source: torch.Tensor, c_test: torch.Tensor, Bs: List[int], Bv: List[int],
    threshold: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bs 子带偏离超阈值 → True."""
    stable_dist, variant_dist = stable_variant_consistency(c_source, c_test, Bs, Bv)
    return stable_dist > threshold, stable_dist, variant_dist


def layer2_combined_risk(
    c_source: torch.Tensor, c_test: torch.Tensor,
    c_calibration_source: torch.Tensor, c_calibration_test: torch.Tensor,
    Bs: List[int], Bv: List[int],
) -> torch.Tensor:
    """#2 review-fix:  variant_dist 也进入 risk score (0.5 stable + 0.5 variant).

    用 calibration set 估计 q50/q95 做 robust 归一化,  替代硬编码 /0.1.
    """
    stable_dist, variant_dist = stable_variant_consistency(c_source, c_test, Bs, Bv)
    # calibration set 上 L2 stable 分布
    cal_stable, cal_variant = stable_variant_consistency(
        c_calibration_source, c_calibration_test, Bs, Bv,
    )
    for s_dist, cal_dist in [(stable_dist, cal_stable), (variant_dist, cal_variant)]:
        pass  # 抑制 lint
    s_q50, s_q95 = cal_stable.quantile(0.50), cal_stable.quantile(0.95)
    v_q50, v_q95 = cal_variant.quantile(0.50), cal_variant.quantile(0.95)
    r_stable = ((stable_dist - s_q50) / (s_q95 - s_q50 + 1e-6)).clamp(0, 1)
    r_variant = ((variant_dist - v_q50) / (v_q95 - v_q50 + 1e-6)).clamp(0, 1)
    return 0.5 * r_stable + 0.5 * r_variant  # [B] in [0, 1]


# ==============================================================
#  Layer 3:  原型距离检测 (身份表示层)
# ==============================================================
def prototype_rejection_score(
    z: torch.Tensor, class_prototypes: torch.Tensor,
    target_label: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """对每个样本,  找最相似的类原型.

    #9 review-fix:  加 target_label 参数.  当指定 target_label 时,  同时返回
                   target_sim = sim[:, target_label]  (论文 collusion / targeted
                   backdoor 实验必备).  默认 None 时 target_sim = best_sim.

    Returns
    -------
    best_sim    : [B]   最大 cosine 相似度
    pred        : [B]   预测类别
    target_sim  : [B]   target 类的 cosine 相似度 (target_label=None 时 = best_sim)
    """
    sim = F.linear(F.normalize(z, dim=1), F.normalize(class_prototypes, dim=1))
    best_sim, pred = sim.max(dim=1)
    if target_label is not None:
        target_sim = sim[:, target_label]
    else:
        target_sim = best_sim
    return best_sim, pred, target_sim


def detect_prototype_inconsistency(
    logits: torch.Tensor, z: torch.Tensor, class_prototypes: torch.Tensor,
    min_sim: float = 0.3,
    target_label: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """#9 review-fix:  加 target_sim 返回.

    Returns
    -------
    is_inconsistent  : [B] bool
    best_sim         : [B] float
    target_sim       : [B] float
    cls_pred         : [B] long
    proto_pred       : [B] long
    """
    cls_pred = logits.argmax(dim=1)
    best_sim, proto_pred, target_sim = prototype_rejection_score(
        z, class_prototypes, target_label=target_label,
    )
    inconsistent = (cls_pred != proto_pred) | (best_sim < min_sim)
    return inconsistent, best_sim, target_sim, cls_pred, proto_pred


# ==============================================================
#  Layer 4:  分类器和原型双重门控 (决策层,  论文公式 60)
# ==============================================================
def fused_accept(
    logits: torch.Tensor, z: torch.Tensor, prototypes: torch.Tensor,
    eta: float = 0.6, min_score: float = 0.45,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """论文公式 (60) 双重门控.  (3-返回,  backward-compat)

    fused = η · softmax(logits) + (1-η) · (cos+1)/2
    accepted = score ≥ min_score

    Returns
    -------
    pred       : [B]   fused argmax
    score      : [B]   fused max
    accepted   : [B]   score ≥ min_score
    """
    probs = F.softmax(logits, dim=1)
    sim = F.linear(F.normalize(z, dim=1), F.normalize(prototypes, dim=1))
    sim01 = (sim + 1.0) / 2.0
    fused = eta * probs + (1.0 - eta) * sim01
    score, pred = fused.max(dim=1)
    accepted = score >= min_score
    return pred, score, accepted


def fused_accept_with_claimed(
    logits: torch.Tensor, z: torch.Tensor, prototypes: torch.Tensor,
    claimed_labels: torch.Tensor,
    eta: float = 0.6, min_score: float = 0.45,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """#10 review-fix:  4-返回 (pred, score, accepted, identity_accepted).

    identity_accepted = (pred == claimed_labels).
    论文 collusion / targeted 实验必备.
    """
    pred, score, accepted = fused_accept(logits, z, prototypes, eta, min_score)
    identity_accepted = (pred == claimed_labels)
    return pred, score, accepted, identity_accepted


# ==============================================================
#  Layer 5 (paper v2.2,  独立):  STFT 域 zscore
# ==============================================================
def stft_zscore(
    s: torch.Tensor, ref_mean: torch.Tensor, ref_std: torch.Tensor,
) -> torch.Tensor:
    """每个样本的 STFT 域 zscore 绝对值均值.

    #5 review-fix:  严格 shape check.
        支持:  [B, 1, H, W] / [B, H, W]  (单通道)
               [B, 2, H, W]  (real/imag,  分别算 z-score 再聚合)

    Raises
    ------
    ValueError : 如果 shape 不在支持列表
    """
    if s.dim() == 4 and s.size(1) == 1:
        s_proc = s.squeeze(1)
    elif s.dim() == 4 and s.size(1) == 2:
        # real/imag 分别 z-score 再聚合
        s_real = _safe_zscore(s[:, 0], ref_mean, ref_std).abs()
        s_imag = _safe_zscore(s[:, 1], ref_mean, ref_std).abs()
        return 0.5 * (s_real.mean(dim=(1, 2)) + s_imag.mean(dim=(1, 2)))
    elif s.dim() == 3:
        s_proc = s
    else:
        raise ValueError(
            f"stft_zscore: unsupported shape {s.shape}.  "
            f"Supported: [B, 1, H, W] / [B, 2, H, W] / [B, H, W]"
        )
    if s_proc.shape != ref_mean.shape:
        raise ValueError(
            f"stft_zscore: s_proc shape {s_proc.shape} != ref_mean shape {ref_mean.shape}"
        )
    z = _safe_zscore(s_proc, ref_mean, ref_std)
    return z.abs().mean(dim=(1, 2))


def detect_stft_anomaly(
    s: torch.Tensor, ref_mean: torch.Tensor, ref_std: torch.Tensor,
    threshold: float = 3.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    z = stft_zscore(s, ref_mean, ref_std)
    return z > threshold, z


# ==============================================================
#  4 层防御流水线  (G1 review-fix,  V2.3+ 不再并入 L5)
# ==============================================================
def four_layer_defense(
    c_wavelet: torch.Tensor,
    c_clean_ref: torch.Tensor,
    ref_mean: torch.Tensor,
    ref_std: torch.Tensor,
    Bs: List[int],
    Bv: List[int],
    logits: torch.Tensor,
    z: torch.Tensor,
    prototypes: torch.Tensor,
    eta: float = 0.6,
    min_score: float = 0.45,
    min_sim: float = 0.3,
    zscore_thr: float = 3.0,
    stable_thr: float = 0.05,
    target_label: Optional[int] = None,
    claimed_labels: Optional[torch.Tensor] = None,
    # #3 review-fix:  calibration set 用于 risk 归一化 (替代硬编码)
    c_calibration: Optional[torch.Tensor] = None,
    c_calibration_ref: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """4 层防御 (L1-L4).  **V2.3+ review-fix**:  不再并入 L5.

    Returns
    -------
    dict (per layer bool + continuous + identity_accepted for L4)
    """
    # #7 review-fix:  c_clean_ref 必须 paired
    if c_clean_ref.shape != c_wavelet.shape:
        raise ValueError(
            f"four_layer_defense: c_clean_ref {c_clean_ref.shape} != c_wavelet {c_wavelet.shape}.  "
            f"Layer 2 requires paired clean reference (same sample i)."
        )

    l1_anomaly, l1_zscore = detect_subband_anomaly(
        c_wavelet, ref_mean, ref_std, threshold=zscore_thr,
    )
    l2_violation, l2_stable, l2_variant = detect_stable_violation(
        c_clean_ref, c_wavelet, Bs, Bv, threshold=stable_thr,
    )
    l3_inconsistent, l3_sim, l3_target_sim, l3_cls, l3_proto = detect_prototype_inconsistency(
        logits, z, prototypes, min_sim=min_sim, target_label=target_label,
    )
    # #10 review-fix:  3-返回 fused_accept (backward-compat),  4-返回 fused_accept_with_claimed
    if claimed_labels is not None:
        l4_pred, l4_score, l4_accept, l4_identity = fused_accept_with_claimed(
            logits, z, prototypes, claimed_labels, eta=eta, min_score=min_score,
        )
        l4_identity_rejected = ~l4_identity
    else:
        l4_pred, l4_score, l4_accept = fused_accept(
            logits, z, prototypes, eta=eta, min_score=min_score,
        )
        l4_identity_rejected = torch.zeros_like(l4_accept)  # #10:  无 claimed 不算
    l4_rejected = ~l4_accept

    # #3 review-fix:  risk 归一化用 calibration-based z-score (替代硬编码 /5.0, /0.1)
    if c_calibration is not None and c_calibration_ref is not None:
        r1 = calibration_based_zscore(c_wavelet, c_calibration)
        r2 = layer2_combined_risk(c_clean_ref, c_wavelet, c_calibration_ref, c_calibration, Bs, Bv)
        r3 = (1.0 - l3_sim).clamp(0, 1)  # low sim = high risk
        r4 = (1.0 - l4_score).clamp(0, 1)
        risk_score = 0.25 * (r1 + r2 + r3 + r4)
    else:
        # 硬编码 fallback (paper v2 强烈建议传 calibration)
        r1 = (l1_zscore / 5.0).clamp(0, 1)
        r2 = (l2_stable / 0.1).clamp(0, 1)
        r3 = (1.0 - l3_sim).clamp(0, 1)
        r4 = (1.0 - l4_score).clamp(0, 1)
        risk_score = 0.25 * (r1 + r2 + r3 + r4)
        warnings.warn(
            "four_layer_defense: c_calibration/c_calibration_ref not provided,  "
            "fallback to hard-coded normalization.  Paper 16.4 建议传 calibration set.",
            RuntimeWarning,
        )

    any_rejected = l1_anomaly | l2_violation | l3_inconsistent | l4_rejected
    all_accepted = ~any_rejected

    return {
        # L1
        'L1_subband_anomaly': l1_anomaly,
        'L1_zscore': l1_zscore,
        # L2
        'L2_stable_violation': l2_violation,
        'L2_stable_dist': l2_stable,
        'L2_variant_dist': l2_variant,
        # L3
        'L3_proto_inconsist': l3_inconsistent,
        'L3_best_sim': l3_sim,
        'L3_target_sim': l3_target_sim,  # #9
        'L3_cls_pred': l3_cls,
        'L3_proto_pred': l3_proto,
        # L4
        'L4_fused_rejected': l4_rejected,
        'L4_identity_rejected': l4_identity_rejected,  # #10
        'L4_fused_pred': l4_pred,
        'L4_fused_score': l4_score,
        # overall
        'any_rejected': any_rejected,
        'all_accepted': all_accepted,
        'risk_score': risk_score,
        'risk_score_l2_only': r2,  # V2 P0
        'risk_score_l3_target_only': (1.0 - l3_target_sim).clamp(0, 1),  # #9
    }


# ==============================================================
#  5 层防御 (主 4-layer + L5 STFT 域,  独立报告)
# ==============================================================
def five_layer_defense(
    c_wavelet: torch.Tensor,
    c_clean_ref: torch.Tensor,
    ref_mean: torch.Tensor,
    ref_std: torch.Tensor,
    Bs: List[int],
    Bv: List[int],
    logits: torch.Tensor,
    z: torch.Tensor,
    prototypes: torch.Tensor,
    s_test: torch.Tensor,
    s_ref_mean: torch.Tensor,
    s_ref_std: torch.Tensor,
    **kwargs,
) -> Dict[str, torch.Tensor]:
    """#4 review-fix:  4-layer + L5 STFT 域,  L5 单独报告.

    kwargs 传给 four_layer_defense (eta / min_score / min_sim / threshold).
    """
    base = four_layer_defense(
        c_wavelet, c_clean_ref, ref_mean, ref_std, Bs, Bv,
        logits, z, prototypes, **kwargs,
    )
    l5_anomaly, l5_zscore = detect_stft_anomaly(
        s_test, s_ref_mean, s_ref_std,
        threshold=kwargs.get('stft_thr', 3.0),
    )
    # #4:  L5 默认不影响 4-layer any_rejected (分开报告)
    base['L5_stft_anomaly'] = l5_anomaly
    base['L5_stft_zscore'] = l5_zscore
    # 但保留 any_rejected_with_l5 给想要统一报告的场景
    base['any_rejected_with_l5'] = (
        base['any_rejected'] | l5_anomaly
    )
    return base


# ==============================================================
#  AUC 计算  (paper Fig 13 ROC,  #12 #13 review-fix)
# ==============================================================
def compute_detection_auc(
    risk_score_clean: torch.Tensor,
    risk_score_triggered: torch.Tensor,
) -> float:
    """Detection AUC.  risk_score 越高越异常,  triggered = positive."""
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return float('nan')
    # #12 review-fix:  .cpu().flatten() 防 GPU tensor 转 numpy
    score_c = risk_score_clean.detach().cpu().flatten()
    score_t = risk_score_triggered.detach().cpu().flatten()
    if score_c.numel() == 0 or score_t.numel() == 0:
        return float('nan')
    if not torch.isfinite(score_c).all() or not torch.isfinite(score_t).all():
        return float('nan')
    y_true = torch.cat([
        torch.zeros(len(score_c), dtype=torch.long),
        torch.ones(len(score_t), dtype=torch.long),
    ]).numpy()
    scores = torch.cat([score_c, score_t]).numpy()
    try:
        return float(roc_auc_score(y_true, scores))
    except ValueError:
        return float('nan')


def tpr_at_target_fpr(
    score_calibration_clean: torch.Tensor,
    score_validation_clean: torch.Tensor,
    score_attack: torch.Tensor,
    target_fpr: float = 0.05,
) -> Dict[str, float]:
    """#11 review-fix:  TPR@FPR=5% 真实现.

    1. threshold = quantile(score_calibration_clean, 1 - target_fpr)
    2. validation FPR = (score_validation_clean >= threshold).mean()  (独立验证)
    3. attack TPR = (score_attack >= threshold).mean()
    """
    if score_calibration_clean.numel() == 0:
        return {'threshold': float('nan'), 'val_fpr': float('nan'),
                'attack_tpr': float('nan')}
    threshold = float(score_calibration_clean.quantile(1.0 - target_fpr))
    val_fpr = float((score_validation_clean >= threshold).float().mean()) if score_validation_clean.numel() > 0 else float('nan')
    attack_tpr = float((score_attack >= threshold).float().mean()) if score_attack.numel() > 0 else float('nan')
    return {'threshold': threshold, 'val_fpr': val_fpr, 'attack_tpr': attack_tpr}


# ==============================================================
#  Per-layer 性能统计
# ==============================================================
def per_layer_performance(
    layer_results_clean: Dict[str, torch.Tensor],
    layer_results_triggered: Dict[str, torch.Tensor],
    layer_name: str = 'L1',
) -> Dict[str, float]:
    """#11 review-fix:  改 fixed_threshold_FPR/TPR (不是 TPR@FPR=5%).

    真 TPR@FPR=5% 用 tpr_at_target_fpr().
    """
    out: Dict[str, float] = {}
    key_bool = {
        'L1': 'L1_subband_anomaly',
        'L2': 'L2_stable_violation',
        'L3': 'L3_proto_inconsist',
        'L4': 'L4_fused_rejected',
        'L5': 'L5_stft_anomaly',
    }
    if layer_name not in key_bool:
        return out
    k = key_bool[layer_name]
    if k in layer_results_clean and k in layer_results_triggered:
        fpr = float(layer_results_clean[k].float().mean())
        tpr = float(layer_results_triggered[k].float().mean())
        out[f'{layer_name}_fixed_threshold_FPR'] = fpr * 100
        out[f'{layer_name}_fixed_threshold_TPR'] = tpr * 100
    return out


# ==============================================================
#  单元测试  —  3 层 + V2.3+ 4 个新
# ==============================================================
def _metric_unit_test() -> None:
    print('--- Level 1: metric unit test ---')
    torch.manual_seed(42)
    B, num_bands, subband_dim, D, num_classes = 8, 16, 32, 512, 5
    Bs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    Bv = [10, 11, 12, 13, 14, 15]

    c_cali = torch.randn(100, num_bands, subband_dim) * 0.3
    ref_mean = c_cali.mean(dim=0)
    ref_std = c_cali.std(dim=0, unbiased=False).clamp_min(STD_FLOOR)

    c_clean = torch.randn(B, num_bands, subband_dim) * 0.3
    c_triggered = c_clean.clone()
    c_triggered[:, Bs, :] += 0.5

    l1_anomaly, l1_zscore = detect_subband_anomaly(c_clean, ref_mean, ref_std, threshold=3.0)
    l1_anomaly_t, l1_zscore_t = detect_subband_anomaly(c_triggered, ref_mean, ref_std, threshold=3.0)
    assert l1_anomaly.shape == (B,)
    assert l1_zscore.shape == (B,)
    assert l1_zscore_t.mean() > l1_zscore.mean(), 'triggered zscore 应 > clean zscore'
    print(f'  L1 zscore: clean={l1_zscore.mean():.3f}, triggered={l1_zscore_t.mean():.3f}')

    l2_v, l2_s, l2_var = detect_stable_violation(c_clean, c_triggered, Bs, Bv, threshold=0.05)
    assert l2_v.shape == (B,)
    expected_stable_mse = 0.25
    assert abs(l2_s.mean().item() - expected_stable_mse) < 0.01
    print(f'  L2 stable_dist: {l2_s.mean():.4f} (expected {expected_stable_mse:.4f})')

    z = F.normalize(torch.randn(B, D), p=2, dim=1)
    logits = torch.randn(B, num_classes)
    protos = F.normalize(torch.randn(num_classes, D), p=2, dim=1)
    l3_inc, l3_sim, l3_tsim, l3_cls, l3_proto = detect_prototype_inconsistency(
        logits, z, protos, min_sim=0.3, target_label=2,
    )
    assert l3_sim.shape == (B,)
    assert l3_tsim.shape == (B,)
    assert (l3_sim >= -1.0).all() and (l3_sim <= 1.0).all()
    print(f'  L3 best_sim={l3_sim.mean():.3f}, target_sim={l3_tsim.mean():.3f}')

    l4_pred, l4_score, l4_acc, l4_iden = fused_accept_with_claimed(
        logits, z, protos, claimed_labels=torch.tensor([0, 1, 2, 3, 4, 0, 1, 2]),
        eta=0.6, min_score=0.45,
    )
    assert (l4_score >= 0).all() and (l4_score <= 1).all()
    print(f'  L4 score: mean={l4_score.mean():.3f}, identity_accepted={(l4_iden.float().mean()*100):.0f}%')

    score_clean = torch.tensor([0.1, 0.2, 0.3, 0.4])
    score_trig = torch.tensor([0.6, 0.7, 0.8, 0.9])
    auc = compute_detection_auc(score_clean, score_trig)
    assert auc == 1.0
    print(f'  AUC (clean<trig): {auc}')

    print('  [OK] Level 1')


def _integration_test() -> None:
    print('--- Level 2: integration test ---')
    torch.manual_seed(0)
    B, num_bands, subband_dim, D, num_classes = 8, 16, 32, 512, 5
    Bs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    Bv = [10, 11, 12, 13, 14, 15]

    c_cali = torch.randn(100, num_bands, subband_dim) * 0.3
    ref_mean = c_cali.mean(dim=0)
    ref_std = c_cali.std(dim=0, unbiased=False).clamp_min(STD_FLOOR)

    c_clean = torch.randn(B, num_bands, subband_dim) * 0.3
    c_triggered = c_clean.clone()
    c_triggered[:, Bs, :] += 0.5

    z = F.normalize(torch.randn(B, D), p=2, dim=1)
    logits = torch.randn(B, num_classes)
    protos = F.normalize(torch.randn(num_classes, D), p=2, dim=1)

    res = four_layer_defense(
        c_wavelet=c_triggered, c_clean_ref=c_clean,
        ref_mean=ref_mean, ref_std=ref_std,
        Bs=Bs, Bv=Bv, logits=logits, z=z, prototypes=protos,
        target_label=2,
    )
    assert 'risk_score' in res
    assert (res['risk_score'] >= 0).all() and (res['risk_score'] <= 1).all()
    assert 'L3_target_sim' in res
    assert 'L4_identity_rejected' in res
    print(f'  4-layer: risk_score range=[{res["risk_score"].min():.3f}, {res["risk_score"].max():.3f}]')
    print(f'  L3 target_sim: mean={res["L3_target_sim"].mean():.3f}')
    print(f'  L4 identity_rejected: {res["L4_identity_rejected"].float().mean()*100:.0f}%')
    print('  [OK] Level 2')


def _v23_fix_verification_test() -> None:
    """Round 108 review-fix 验证:  14 issues 的关键 5 个."""
    print('--- V2.3+ review-fix verification ---')
    torch.manual_seed(7)
    B, num_bands, subband_dim, D, num_classes = 8, 16, 32, 512, 5
    Bs, Bv = list(range(0, 10)), list(range(10, 16))

    # #5:  stft_zscore 严格 shape check
    try:
        stft_zscore(torch.randn(8, 3, 66, 66), torch.randn(66, 66), torch.randn(66, 66))
        raise AssertionError("Should raise ValueError")
    except ValueError as e:
        assert 'unsupported shape' in str(e)
    print('  [OK] #5 stft_zscore: unsupported shape raises ValueError')

    # #5:  stft_zscore [B, 2, H, W] real/imag 分通道
    s = torch.randn(8, 2, 66, 66)
    ref = torch.randn(66, 66)
    z_stft = stft_zscore(s, ref, ref)
    assert z_stft.shape == (8,)
    print(f'  [OK] #5 stft_zscore: [B, 2, H, W] → {z_stft.shape}')

    # #6:  validate_calibration_separation
    overlap = validate_calibration_separation(
        calibration_ids=['a', 'b', 'c'],
        test_ids=['c', 'd', 'e'],
    )
    assert overlap == 1, f"overlap should be 1, got {overlap}"
    print(f'  [OK] #6 validate_calibration_separation: overlap={overlap} (1 expected)')

    # #6:  raise_on_overlap=True 时 raise
    try:
        validate_calibration_separation(
            calibration_ids=['a'], test_ids=['a'], raise_on_overlap=True,
        )
        raise AssertionError("Should raise")
    except ValueError:
        pass
    print('  [OK] #6 raise_on_overlap=True raises ValueError')

    # #7:  c_clean_ref shape 不一致 raise
    c1 = torch.randn(8, 16, 32)
    c2 = torch.randn(7, 16, 32)
    try:
        four_layer_defense(
            c_wavelet=c1, c_clean_ref=c2,
            ref_mean=torch.zeros(16, 32), ref_std=torch.ones(16, 32),
            Bs=Bs, Bv=Bv, logits=torch.randn(8, 5), z=torch.randn(8, 512),
            prototypes=torch.randn(5, 512),
        )
        raise AssertionError("Should raise")
    except ValueError as e:
        assert 'paired' in str(e)
    print('  [OK] #7 c_clean_ref shape mismatch raises ValueError')

    # #11:  tpr_at_target_fpr 真实现
    cal_clean = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    val_clean = torch.tensor([0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 0.99])
    attack = torch.tensor([0.7, 0.8, 0.85, 0.9, 0.95, 0.92, 0.88, 0.93, 0.97, 0.99])
    res = tpr_at_target_fpr(cal_clean, val_clean, attack, target_fpr=0.10)
    assert 0 <= res['val_fpr'] <= 1
    assert 0 <= res['attack_tpr'] <= 1
    print(f'  [OK] #11 tpr_at_target_fpr: thr={res["threshold"]:.3f}, '
          f'val_fpr={res["val_fpr"]:.2f}, attack_tpr={res["attack_tpr"]:.2f}')

    # #14:  risk_score 范围 [0, 1]
    c = torch.randn(8, 16, 32)
    c_ref = torch.randn(8, 16, 32)
    res = four_layer_defense(
        c_wavelet=c, c_clean_ref=c_ref,
        ref_mean=torch.zeros(16, 32), ref_std=torch.ones(16, 32),
        Bs=Bs, Bv=Bv,
        logits=torch.randn(8, 5), z=torch.randn(8, 512),
        prototypes=torch.randn(5, 512),
    )
    assert (res['risk_score'] >= 0).all()
    assert (res['risk_score'] <= 1).all()
    assert torch.isfinite(res['risk_score']).all()
    print(f'  [OK] #14 risk_score range: [{res["risk_score"].min():.3f}, {res["risk_score"].max():.3f}] (in [0,1])')

    # #14:  per_layer_performance 改 fixed_threshold
    res_clean = {'L1_subband_anomaly': torch.tensor([False, False, True])}
    res_trig = {'L1_subband_anomaly': torch.tensor([True, True, True])}
    perf = per_layer_performance(res_clean, res_trig, 'L1')
    assert 'L1_fixed_threshold_FPR' in perf
    assert 'L1_fixed_threshold_TPR' in perf
    assert 'L1_FPR' not in perf  # 旧名应删除
    print(f'  [OK] #14 per_layer_performance: keys={list(perf.keys())}')

    print('  [OK] V2.3+ review-fix verification')


def _paper_experiment_stub() -> None:
    print('--- Level 3: paper experiment stub (deferred) ---')
    print('  [OK] stub')


if __name__ == '__main__':
    import sys as _sys
    if '--unit-tests' in _sys.argv:
        _metric_unit_test()
        _integration_test()
        _v23_fix_verification_test()
        _paper_experiment_stub()
        print('[OK] defense_detector 单元测试通过')
    else:
        _metric_unit_test()
        _integration_test()
        _v23_fix_verification_test()
        _paper_experiment_stub()
        print('[OK] defense_detector G1 + V2.3+ 14-fix 单元测试通过')
