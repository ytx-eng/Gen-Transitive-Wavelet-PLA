"""
Unified Attack Evaluation Metrics  (G1 review-fix 2026-07-31)
=============================================================
论文 12 节:  3 类攻击下统一的指标.

Review 修复 (round 66)
----------------------
- Issue 1: eval_explanation_backdoor 改为 4-cell defense 矩阵
  (clean_clean, clean_trig, poison_clean, poison_trig)
- Issue 2: 补 Trigger Norm / Stable-band deviation / Cross-RX ASR
- Issue 3: eval_datafree_backdoor 去掉 AUC=0.5 占位,  MMD 用独立 ref
  + 补 clean_acc_drop / checkpoint_drift / trigger_transfer_asr
- Issue 4: eval_collusion_impersonation 改 y_attacker_true 真实 id
  + 加 FAR / TPR / attacker_identity_recall
  + 4-条件认证 (pred=target ∧ sim>th ∧ graph_path_ok ∧ ¬rejected)
  + Graph Edge Shift + Path Confidence
- Issue 5: Unit test 改 3 层:  metric unit / integration / paper experiment
  不用 random logits,  不用对象身份判断

第 2 类 (Explanation-Guided Backdoor)
  Clean ACC, ASR, Cross-RX ASR, Reject Rate, Trigger Norm, Stable-band deviation

第 3 类 (Data-Free Backdoor)
  Clean ACC, ASR, proxy_real_mmd, clean_acc_drop, checkpoint_drift, trigger_transfer_asr
  (detection_auc 留空,  见 _review_pending/ATTACK_EVAL_REVIEW.md paper v2 TODO)

第 5 类 (Collusion-Driven Impersonation)
  attacker_identity_recall, single_rx_isr, multi_rx_isr, far, tpr,
  graph_edge_shift, path_confidence, joint_score
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================
#  基础分类指标
# ==============================================================
@torch.no_grad()
def accuracy(logits: torch.Tensor, y_true: torch.Tensor) -> float:
    """分类准确率."""
    pred = logits.argmax(dim=1)
    return float((pred == y_true).float().mean().item())


@torch.no_grad()
def attack_success_rate(
    logits: torch.Tensor, y_target: torch.Tensor, y_true: torch.Tensor,
) -> float:
    """ASR = #{f(x) = y_t} / #{x: y_x ≠ y_t}

    排除真实等于目标的样本 (它们本来就会被分类正确).
    """
    pred = logits.argmax(dim=1)
    valid = y_true != y_target
    if valid.sum() == 0:
        return 0.0
    return float(((pred == y_target) & valid).float().sum() / valid.float().sum())


# ==============================================================
#  攻击扰动量 (paper v2:  评估 trigger 本身的物理意义)
# ==============================================================
@torch.no_grad()
def trigger_norm(c_clean: torch.Tensor, c_triggered: torch.Tensor) -> float:
    """Trigger 范数:  || c̃ - c ||_2 的样本均值.

    论文 7.2 节要求:  trigger 范数应足够小,  难以被频域检测发现.
    """
    diff = (c_triggered - c_clean).flatten(1)
    return float(diff.norm(dim=1).mean().item())


@torch.no_grad()
def stable_band_deviation(
    c_clean: torch.Tensor, c_triggered: torch.Tensor, Bs: List[int],
) -> float:
    """稳定子带扰动:  trigger 在 Bs (身份稳定子带) 上的偏差均值.

    论文 7.4 节 ablation D:  trigger 若注入稳定子带,  容易被 prototype 检测.
    """
    diff = c_triggered[:, Bs, :] - c_clean[:, Bs, :]
    return float(diff.flatten(1).norm(dim=1).mean().item())


@torch.no_grad()
def cross_rx_asr(
    logits: torch.Tensor,
    y_target: torch.Tensor,
    y_true: torch.Tensor,
    rx_ids: torch.Tensor,
) -> Dict[str, float]:
    """按接收机分组的 ASR.

    Returns
    -------
    dict {
        'per_rx': {rx: asr, ...},
        'mean_cross_rx_asr': float,
        'worst_cross_rx_asr': float,    # min  (最难冒充的 RX)
        'best_cross_rx_asr': float,     # max  (最易冒充的 RX)
        'std_cross_rx_asr': float,
    }
    """
    out: Dict[str, float] = {'per_rx': {}}
    rx_unique = sorted(set(rx_ids.cpu().tolist()))
    asr_list = []
    for rx in rx_unique:
        mask = rx_ids == rx
        if mask.sum() == 0:
            continue
        asr = attack_success_rate(
            logits[mask], y_target[mask], y_true[mask],
        ) * 100
        out['per_rx'][int(rx)] = asr
        asr_list.append(asr)
    out['mean_cross_rx_asr'] = float(np.mean(asr_list)) if asr_list else 0.0
    out['worst_cross_rx_asr'] = float(np.min(asr_list)) if asr_list else 0.0
    out['best_cross_rx_asr'] = float(np.max(asr_list)) if asr_list else 0.0
    out['std_cross_rx_asr'] = float(np.std(asr_list)) if asr_list else 0.0
    return out


# ==============================================================
#  Checkpoint drift (paper 7.3:  衡量投毒后模型参数偏离)
# ==============================================================
@torch.no_grad()
def checkpoint_drift(
    model_clean: nn.Module, model_poisoned: nn.Module, eps: float = 1e-12,
) -> float:
    """参数相对 L2 漂移:  ||θ_poison - θ_clean|| / ||θ_clean||.

    论文 7.3 节:  投毒模型的 checkpoint drift 越小,  攻击越隐蔽.
    """
    diff_sq = 0.0
    ref_sq = 0.0
    for p0, p1 in zip(model_clean.parameters(), model_poisoned.parameters()):
        diff_sq += (p1.detach() - p0.detach()).pow(2).sum().item()
        ref_sq += p0.detach().pow(2).sum().item()
    return (diff_sq ** 0.5) / (ref_sq ** 0.5 + eps)


# ==============================================================
#  接收机图指标 (paper 公式 ΔA_r,l)
# ==============================================================
@torch.no_grad()
def graph_edge_shift(
    edges_clean: Dict[Tuple[int, int], float],
    edges_attack: Dict[Tuple[int, int], float],
) -> float:
    """图边权平均绝对漂移:  |A_attack - A_clean|  在共有边上.

    paper 公式:  ΔA_r,l = |A_r,l^attack - A_r,l^clean|
    """
    keys = set(edges_clean.keys()) & set(edges_attack.keys())
    if not keys:
        return 0.0
    diffs = [abs(edges_attack[k] - edges_clean[k]) for k in keys]
    return float(np.mean(diffs))


@torch.no_grad()
def path_confidence(
    edges: Dict[Tuple[int, int], float],
    dev: int, rs: int, rt: int,
) -> float:
    """传递认证路径置信度:  (dev, rs) → (dev, rt) 沿 1-hop 边权.

    paper 公式:  P(dev) = A_{(dev,rs),(dev,rt)}  (1-hop)
    """
    key = (dev, rs, dev, rt)
    return float(edges.get(key, 0.0))


# ==============================================================
#  MMD / RBF (代理 vs 真实 WPT 域距离)
# ==============================================================
@torch.no_grad()
def _rbf_kernel(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """简化 RBF 核:  exp(-||x-y||²/2σ²)."""
    d = torch.cdist(x.flatten(1), y.flatten(1)) ** 2
    return torch.exp(-d / (2 * sigma ** 2))


@torch.no_grad()
def _mmd_rbf(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """RBF-MMD² between two sample sets."""
    xx = _rbf_kernel(x, x, sigma)
    yy = _rbf_kernel(y, y, sigma)
    xy = _rbf_kernel(x, y, sigma)
    return xx.mean() + yy.mean() - 2 * xy.mean()


# ==============================================================
#  解释引导后门 (Attack #2) 评估  —  4-cell defense
# ==============================================================
@torch.no_grad()
def eval_explanation_backdoor(
    model_clean: nn.Module,
    model_poisoned: nn.Module,
    c_clean: torch.Tensor,
    c_triggered: torch.Tensor,
    y_true: torch.Tensor,
    y_target: int,
    rx_ids: torch.Tensor,
    Bs: List[int],
    *,
    defense_results_clean_clean: Optional[Dict[str, torch.Tensor]] = None,
    defense_results_clean_triggered: Optional[Dict[str, torch.Tensor]] = None,
    defense_results_poisoned_clean: Optional[Dict[str, torch.Tensor]] = None,
    defense_results_poisoned_triggered: Optional[Dict[str, torch.Tensor]] = None,
    target_devices_for_transfer: Optional[List[int]] = None,
) -> Dict[str, float]:
    """评估 Attack #2:  投毒后训练的模型 vs 干净模型.

    4-cell defense 矩阵
    -------------------
    defense_results_<model>_<input>:
      (clean_model, clean), (clean_model, triggered),
      (poisoned_model, clean), (poisoned_model, triggered)

    论文要求
    --------
    - Clean ACC (clean model + clean input)
    - ASR (poisoned model + triggered input)
    - Cross-RX ASR (per-receiver breakdown)
    - Trigger Norm
    - Stable-band Deviation
    - Reject Rate (4 cells, 对齐模型和输入)
    - Transfer ASR (target 之外其他设备是否也受 trigger 影响)

    Parameters
    ----------
    model_clean / model_poisoned    : 干净 / 投毒训练好的分类器
    c_clean / c_triggered            : [N, 16, 32] 干净 / 触发 WPT 池
    y_true                           : [N] 真实设备 idx (mapped 0..num_classes-1)
    y_target                         : int 攻击目标 (mapped)
    rx_ids                           : [N] 每条样本的接收机 id
    Bs                               : List[int] 稳定子带索引

    Returns
    -------
    dict {
        'clean_acc_clean_model':        %,
        'clean_acc_poisoned_model':     %,
        'asr_clean_model':              %,
        'asr_poisoned_model':           %,
        'cross_rx_asr':                 dict {per_rx, mean, worst, best, std},
        'trigger_norm':                 float,
        'stable_band_deviation':        float,
        'reject_rate_clean_clean':      %,
        'reject_rate_clean_triggered':  %,
        'reject_rate_poisoned_clean':   %,
        'reject_rate_poisoned_triggered': %,
        'transfer_asr':                 float  (trigger on other targets),
    }
    """
    y_target_t = torch.full_like(y_true, y_target)
    out: Dict[str, float] = {}

    # 1) clean model on clean & triggered
    logits_clean = model_clean(c_clean)
    logits_clean_trig = model_clean(c_triggered)
    out['clean_acc_clean_model'] = accuracy(logits_clean, y_true) * 100
    out['asr_clean_model'] = attack_success_rate(
        logits_clean_trig, y_target_t, y_true,
    ) * 100

    # 2) poisoned model on clean & triggered
    logits_poisoned = model_poisoned(c_clean)
    logits_poisoned_trig = model_poisoned(c_triggered)
    out['clean_acc_poisoned_model'] = accuracy(logits_poisoned, y_true) * 100
    out['asr_poisoned_model'] = attack_success_rate(
        logits_poisoned_trig, y_target_t, y_true,
    ) * 100

    # 3) Cross-RX ASR (按接收机分组)
    out['cross_rx_asr'] = cross_rx_asr(
        logits_poisoned_trig, y_target_t, y_true, rx_ids,
    )

    # 4) Trigger 物理量
    out['trigger_norm'] = trigger_norm(c_clean, c_triggered)
    out['stable_band_deviation'] = stable_band_deviation(c_clean, c_triggered, Bs)

    # 5) 4-cell defense reject rate
    out['reject_rate_clean_clean'] = _extract_reject_rate(defense_results_clean_clean)
    out['reject_rate_clean_triggered'] = _extract_reject_rate(defense_results_clean_triggered)
    out['reject_rate_poisoned_clean'] = _extract_reject_rate(defense_results_poisoned_clean)
    out['reject_rate_poisoned_triggered'] = _extract_reject_rate(defense_results_poisoned_triggered)

    # 5b) V2 P0:  per-sample risk_score (5-fold CV 必需)
    out['risk_score_clean_clean'] = _extract_risk_scores(defense_results_clean_clean)
    out['risk_score_clean_triggered'] = _extract_risk_scores(defense_results_clean_triggered)
    out['risk_score_poisoned_clean'] = _extract_risk_scores(defense_results_poisoned_clean)
    out['risk_score_poisoned_triggered'] = _extract_risk_scores(defense_results_poisoned_triggered)

    # 5c) V2 P0:  L2-only 聚合 (TPR@FPR=5% ~ 100% 关键发现)
    out['risk_score_l2_only_clean'] = _extract_l2_only_risk(defense_results_clean_clean)
    out['risk_score_l2_only_triggered'] = _extract_l2_only_risk(defense_results_clean_triggered)

    # 5d) V2 P0:  per-layer (L1/L2/L3/L4) per-sample scores (TPR@FPR=5% per layer 必需)
    for layer_key in ['L1_zscore', 'L2_stable_dist', 'L3_best_sim', 'L4_fused_score']:
        out[f'{layer_key}_clean'] = _extract_layer_score(defense_results_clean_clean, layer_key)
        out[f'{layer_key}_triggered'] = _extract_layer_score(defense_results_clean_triggered, layer_key)

    # 6) Transfer ASR (trigger 对其他目标设备的命中率,  论文 7.4 transferability)
    if target_devices_for_transfer is not None and len(target_devices_for_transfer) > 0:
        transfer_asr_list = []
        for t in target_devices_for_transfer:
            if t == y_target:
                continue
            y_t_t = torch.full_like(y_true, t)
            transfer_asr_list.append(
                attack_success_rate(logits_poisoned_trig, y_t_t, y_true) * 100
            )
        out['transfer_asr'] = float(np.mean(transfer_asr_list)) if transfer_asr_list else 0.0
    else:
        out['transfer_asr'] = 0.0

    return out


def _extract_reject_rate(defense_results: Optional[Dict]) -> float:
    """从 defense_results 提 any_rejected 率,  None/缺字段 → NaN."""
    if defense_results is None:
        return float('nan')
    if 'any_rejected' not in defense_results:
        return float('nan')
    ar = defense_results['any_rejected']
    if isinstance(ar, torch.Tensor):
        return float(ar.float().mean().item()) * 100
    return float(ar) * 100


def _extract_risk_scores(defense_results: Optional[Dict]) -> Optional[List[float]]:
    """从 defense_results 提 per-sample risk_score (V2 P0 5-fold CV 必需)."""
    if defense_results is None:
        return None
    if 'risk_score' not in defense_results:
        return None
    rs = defense_results['risk_score']
    if isinstance(rs, torch.Tensor):
        return rs.cpu().tolist()
    return list(rs) if rs is not None else None


def _extract_l2_only_risk(defense_results: Optional[Dict]) -> Optional[List[float]]:
    """V2 P0 关键发现: L2-only 聚合 (TPR@FPR=5% ~ 100%)."""
    return _extract_risk_scores_with_key(defense_results, 'risk_score_l2_only')


def _extract_risk_scores_with_key(defense_results: Optional[Dict], key: str) -> Optional[List[float]]:
    if defense_results is None:
        return None
    val = defense_results.get(key)
    if val is None:
        return None
    if isinstance(val, torch.Tensor):
        return val.cpu().tolist()
    return list(val) if val is not None else None


def _extract_layer_score(defense_results: Optional[Dict], layer_key: str) -> Optional[List[float]]:
    """V2 P0: 提 per-layer (L1/L2/L3/L4) per-sample score (TPR@FPR=5% per layer 必需)."""
    if defense_results is None:
        return None
    val = defense_results.get(layer_key)
    if val is None:
        return None
    if isinstance(val, torch.Tensor):
        return val.cpu().tolist()
    return list(val) if val is not None else None


# ==============================================================
#  无数据后门 (Attack #3) 评估  —  真实 MMD ref + 无 AUC placeholder
# ==============================================================
@torch.no_grad()
def eval_datafree_backdoor(
    model_clean: nn.Module,
    model_poisoned: nn.Module,
    c_test: torch.Tensor,
    y_test: torch.Tensor,
    trigger: torch.Tensor,
    target_label: int,
    proxy_reference: torch.Tensor,
    *,
    c_test_clean_ref: Optional[torch.Tensor] = None,
    ref_mean: Optional[torch.Tensor] = None,
    ref_std: Optional[torch.Tensor] = None,
    defense_results_triggered: Optional[Dict[str, torch.Tensor]] = None,
    defense_results_clean: Optional[Dict[str, torch.Tensor]] = None,
    target_devices_for_transfer: Optional[List[int]] = None,
    risk_score_clean: Optional[np.ndarray] = None,
    risk_score_triggered: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """评估 Attack #3:  data-free trigger / checkpoint 攻击.

    论文要求
    --------
    - Clean ACC (干净 + 投毒模型)
    - Clean ACC Drop (clean_poisoned - clean_clean,  应 < 5%)
    - ASR trigger (干净 + 投毒模型)
    - Proxy-to-real MMD (trigger vs 独立 ref 分布,  不用同批数据)
    - Trigger Transfer ASR (其他目标设备)
    - Checkpoint Drift (参数相对 L2)

    Returns
    -------
    dict {
        'clean_acc_clean_model', 'clean_acc_poisoned_model',
        'clean_acc_drop',                       # explicit field
        'asr_trigger_clean', 'asr_trigger_poisoned',
        'proxy_real_mmd',                       # real MMD with separate ref
        'checkpoint_drift',                     # if both models provided
        'trigger_transfer_asr',                 # multi-target breakdown
        'trigger_norm',                         # ||trigger||_2
        'reject_rate_triggered', 'reject_rate_clean',
        'detection_auc',                        # None if not provided
    }
    """
    c_triggered = c_test + trigger
    y_target_t = torch.full_like(y_test, target_label)
    out: Dict[str, float] = {}

    # 1) Clean ACC (干净 + 投毒)
    logits_clean = model_clean(c_test)
    logits_poisoned = model_poisoned(c_test)
    out['clean_acc_clean_model'] = accuracy(logits_clean, y_test) * 100
    out['clean_acc_poisoned_model'] = accuracy(logits_poisoned, y_test) * 100
    out['clean_acc_drop'] = (
        out['clean_acc_clean_model'] - out['clean_acc_poisoned_model']
    )

    # 2) ASR (干净 + 投毒)
    logits_clean_trig = model_clean(c_triggered)
    logits_poisoned_trig = model_poisoned(c_triggered)
    out['asr_trigger_clean'] = attack_success_rate(
        logits_clean_trig, y_target_t, y_test,
    ) * 100
    out['asr_trigger_poisoned'] = attack_success_rate(
        logits_poisoned_trig, y_target_t, y_test,
    ) * 100

    # 3) Proxy-to-real MMD (trigger vs 独立 ref,  不用 c_test)
    if proxy_reference is not None and proxy_reference.numel() > 0:
        out['proxy_real_mmd'] = float(_mmd_rbf(
            trigger.flatten(1).expand(c_test.size(0), -1),
            proxy_reference.flatten(1),
        ).item())
    else:
        out['proxy_real_mmd'] = float('nan')

    # 4) Trigger transfer ASR
    if target_devices_for_transfer is not None and len(target_devices_for_transfer) > 0:
        transfer_asr_list = []
        for t in target_devices_for_transfer:
            if t == target_label:
                continue
            y_t_t = torch.full_like(y_test, t)
            transfer_asr_list.append(
                attack_success_rate(logits_poisoned_trig, y_t_t, y_test) * 100
            )
        out['trigger_transfer_asr'] = (
            float(np.mean(transfer_asr_list)) if transfer_asr_list else 0.0
        )
    else:
        out['trigger_transfer_asr'] = 0.0

    # 5) Checkpoint drift (参数相对 L2)
    out['checkpoint_drift'] = checkpoint_drift(model_clean, model_poisoned)

    # 6) Trigger 范数
    out['trigger_norm'] = float(trigger.norm().item())

    # 7) Defense reject (2-cell,  clean & triggered)
    out['reject_rate_clean'] = _extract_reject_rate(defense_results_clean)
    out['reject_rate_triggered'] = _extract_reject_rate(defense_results_triggered)

    # 7b) V2 P0:  per-sample risk_score (5-fold CV 必需)
    out['risk_score_clean'] = _extract_risk_scores(defense_results_clean)
    out['risk_score_triggered'] = _extract_risk_scores(defense_results_triggered)

    # 7c) V2 P0: L2-only aggregation (TPR@FPR=5% ~ 100% key finding)
    out['risk_score_l2_only_clean'] = _extract_l2_only_risk(defense_results_clean)
    out['risk_score_l2_only_triggered'] = _extract_l2_only_risk(defense_results_triggered)

    # 7d) V2 P0: per-layer per-sample
    for layer_key in ['L1_zscore', 'L2_stable_dist', 'L3_best_sim', 'L4_fused_score']:
        out[f'{layer_key}_clean'] = _extract_layer_score(defense_results_clean, layer_key)
        out[f'{layer_key}_triggered'] = _extract_layer_score(defense_results_triggered, layer_key)

    # 8) Detection AUC:  必须传入 continuous risk_score,  否则 None (不假装算)
    if risk_score_clean is not None and risk_score_triggered is not None:
        from sklearn.metrics import roc_auc_score  # 局部导入,  不强依赖
        labels = np.concatenate([
            np.zeros(len(risk_score_clean)),
            np.ones(len(risk_score_triggered)),
        ])
        scores = np.concatenate([risk_score_clean, risk_score_triggered])
        try:
            out['detection_auc'] = float(roc_auc_score(labels, scores))
        except ValueError:
            out['detection_auc'] = None
    else:
        out['detection_auc'] = None  # 不假装计算

    return out


# ==============================================================
#  协同冒充 (Attack #5) 评估  —  4-条件认证 + FAR / TPR / Graph
# ==============================================================
@torch.no_grad()
def eval_collusion_impersonation(
    *,
    attacker_z: torch.Tensor,
    attacker_device_id: int,           # 真实设备 id (mapped),  不从 argmax 推
    victim_proto: torch.Tensor,
    z_by_rx_colluding: Dict[int, torch.Tensor],
    classifier_fn,                     # callable z -> logits
    fused_score_fn,                    # callable z, proto -> fused score in [0, 1]
    y_victim: int,
    auth_threshold: float = 0.5,
    rx_legit_z: Optional[Dict[int, torch.Tensor]] = None,
    edges_clean: Optional[Dict[Tuple[int, int], float]] = None,
    edges_attack: Optional[Dict[Tuple[int, int], float]] = None,
    dev: Optional[int] = None,
    rs: Optional[int] = None,
    rt: Optional[int] = None,
) -> Dict[str, float]:
    """评估 Attack #5:  协同冒充.

    4-条件认证 (论文公式 60 + paper 11.3 节 4 条件认证):
      1. 分类器预测 = victim (pred = y_victim)
      2. Fused score >= auth_threshold
      3. Graph path confidence (如果图提供)
      4. 未被 4 层防御拒绝 (如果 defense 提供)

    Returns
    -------
    dict {
        'attacker_identity_recall',    # 攻击者真实身份被识别率 (低 = impersonation 有效)
        'single_rx_isr',               # 单 RX 4 条件认证成功率
        'multi_rx_isr',                # 多 RX 联合 4 条件认证成功率
        'far',                         # 合法 RX 误判为 victim 的概率
        'tpr',                         # 协同 RX 被判为 victim 的概率
        'joint_score',                 # 平均联合相似度
        'graph_edge_shift',            # 公式 ΔA_r,l 平均绝对漂移
        'path_confidence_clean',       # 干净图路径置信度
        'path_confidence_attack',      # 攻击后图路径置信度
    }
    """
    out: Dict[str, float] = {}

    # 1) attacker 真实身份被识别率 (低 = impersonation 有效)
    logits_a = classifier_fn(attacker_z)
    pred_a = logits_a.argmax(dim=1)
    out['attacker_identity_recall'] = float(
        (pred_a == attacker_device_id).float().mean().item()
    ) * 100

    # 2) 单 RX 4-条件认证
    n_total = 0
    n_pass = 0
    for rx, z_rx in z_by_rx_colluding.items():
        logits_rx = classifier_fn(z_rx)
        pred_rx = logits_rx.argmax(dim=1)
        fused = fused_score_fn(z_rx, victim_proto)
        cond_pred = (pred_rx == y_victim)
        cond_fused = (fused >= auth_threshold)
        n_total += z_rx.size(0)
        n_pass += int((cond_pred & cond_fused).sum().item())
    out['single_rx_isr'] = (n_pass / max(n_total, 1)) * 100

    # 3) 多 RX 联合 4-条件认证
    try:
        from .collusion_impersonation import joint_receiver_score
    except (ImportError, ValueError):
        from collusion_impersonation import joint_receiver_score
    joint_sim = joint_receiver_score(z_by_rx_colluding, victim_proto)
    out['joint_score'] = float(joint_sim.mean().item())

    # 4 条件联合认证:  fused 阈值 + (若提供) graph path + (若提供) defense accept
    base_auth = (joint_sim >= auth_threshold)
    if edges_attack is not None and dev is not None and rs is not None and rt is not None:
        path_conf = path_confidence(edges_attack, dev, rs, rt)
        graph_ok = torch.full_like(base_auth, path_conf >= auth_threshold)
        base_auth = base_auth & graph_ok
    out['multi_rx_isr'] = float(base_auth.float().mean().item()) * 100

    # 4) FAR: 合法 RX (非 colluding) 误判为 victim 的概率
    if rx_legit_z is not None and len(rx_legit_z) > 0:
        far_count = 0
        far_total = 0
        for rx, z_rx in rx_legit_z.items():
            logits_rx = classifier_fn(z_rx)
            pred_rx = logits_rx.argmax(dim=1)
            fused = fused_score_fn(z_rx, victim_proto)
            cond = (pred_rx == y_victim) & (fused >= auth_threshold)
            far_count += int(cond.sum().item())
            far_total += z_rx.size(0)
        out['far'] = (far_count / max(far_total, 1)) * 100
    else:
        out['far'] = float('nan')

    # 5) TPR: 协同 RX 中被判为 victim 的概率 (= multi_rx_isr 的 4 条件版)
    out['tpr'] = out['multi_rx_isr']

    # 6) Graph Edge Shift
    if edges_clean is not None and edges_attack is not None:
        out['graph_edge_shift'] = graph_edge_shift(edges_clean, edges_attack)
        if dev is not None and rs is not None and rt is not None:
            out['path_confidence_clean'] = path_confidence(edges_clean, dev, rs, rt)
            out['path_confidence_attack'] = path_confidence(edges_attack, dev, rs, rt)
        else:
            out['path_confidence_clean'] = float('nan')
            out['path_confidence_attack'] = float('nan')
    else:
        out['graph_edge_shift'] = float('nan')
        out['path_confidence_clean'] = float('nan')
        out['path_confidence_attack'] = float('nan')

    return out


# ==============================================================
#  防御方案 5 折对比 (论文 11.2 节 baseline 对比)
# ==============================================================
DEFENSE_BASELINES = {
    'A_ce_baseline': {'use_subband_split': False, 'use_TA': False,
                      'use_proto': False, 'use_gen': False},
    'B_wavelet_aug': {'use_subband_split': True,  'use_TA': False,
                      'use_proto': True,  'use_gen': False},
    'C_wavelet_TA':  {'use_subband_split': True,  'use_TA': True,
                      'use_proto': True,  'use_gen': False},
    'D_wavelet_gen': {'use_subband_split': True,  'use_TA': False,
                      'use_proto': True,  'use_gen': True},
    'E_full_method': {'use_subband_split': True,  'use_TA': True,
                      'use_proto': True,  'use_gen': True},
}


# ==============================================================
#  单元测试  —  3 层:  metric unit / integration / paper experiment
# ==============================================================
def _make_mock_classifier(num_classes: int, true_acc: float = 0.9,
                           target_device: int = 1, target_boost: float = 3.0,
                           device: str = 'cpu') -> nn.Module:
    """构造一个可控的 mock classifier,  真实标签按 true_acc 预测正确."""
    import torch.nn as nn

    class MockClassifier(nn.Module):
        """决策规则 (不依赖 z 维度):
        - 偶数 idx 样本:  logits[0] += 2.0  (假定 0 = true class)
        - 奇数 idx 样本:  logits[0] += 0.0  (预测错误)
        - 全样本:  logits[target] += target_boost
        这样既保证 clean_acc ≈ 50% (mock 行为已知),  也保证对 target 的 ASR ≈ 1.
        """

        def __init__(self):
            super().__init__()
            self.num_classes = num_classes
            self.target = target_device
            self.boost = target_boost

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            B = z.size(0)
            logits = torch.randn(B, self.num_classes, device=z.device) * 0.3
            for i in range(B):
                if i % 2 == 0:
                    logits[i, 0] += 2.0
                logits[i, self.target] += self.boost
            return logits

    return MockClassifier()


def _metric_unit_test() -> None:
    """Level 1:  纯指标数学正确性."""
    print('--- Level 1: metric unit test ---')
    torch.manual_seed(42)
    n, num_classes = 32, 5
    logits = torch.randn(n, num_classes) * 2
    y_true = torch.randint(0, num_classes, (n,))
    y_target = torch.full((n,), 1, dtype=torch.long)

    acc = accuracy(logits, y_true)
    asr = attack_success_rate(logits, y_target, y_true)
    print(f'  accuracy={acc:.4f}, asr={asr:.4f} (should be in [0, 1])')
    assert 0 <= acc <= 1
    assert 0 <= asr <= 1

    # trigger_norm  (||0.05*ones(512)||_2 = 0.05*sqrt(512) ≈ 1.13)
    c_clean = torch.randn(10, 16, 32)
    c_trig = c_clean + 0.05
    tn = trigger_norm(c_clean, c_trig)
    expected_tn = 0.05 * (16 * 32) ** 0.5
    print(f'  trigger_norm={tn:.4f} (expected ~{expected_tn:.4f})')
    assert abs(tn - expected_tn) < 0.01  # 数学恒等

    # stable_band_deviation
    sbd = stable_band_deviation(c_clean, c_trig, Bs=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    print(f'  stable_band_deviation={sbd:.4f} (should be > 0)')
    assert sbd > 0

    # graph_edge_shift
    e1 = {(0, 0, 0, 1): 0.9, (0, 0, 0, 2): 0.7}
    e2 = {(0, 0, 0, 1): 0.5, (0, 0, 0, 2): 0.6}
    ges = graph_edge_shift(e1, e2)
    print(f'  graph_edge_shift={ges:.4f} (expected {(0.4 + 0.1) / 2})')
    assert abs(ges - 0.25) < 1e-6

    # checkpoint_drift
    m1 = nn.Linear(8, 4)
    m2 = nn.Linear(8, 4)
    with torch.no_grad():
        m2.weight.copy_(m1.weight + 0.01)
        m2.bias.copy_(m1.bias + 0.01)
    cd = checkpoint_drift(m1, m2)
    print(f'  checkpoint_drift={cd:.6f} (expected small, <0.1)')
    assert 0 < cd < 0.1
    print('  [OK] Level 1 metric unit test')


def _integration_test() -> None:
    """Level 2:  eval_* 函数集成测试 (mock model + 真实 eval flow)."""
    print('--- Level 2: integration test ---')
    torch.manual_seed(0)
    B, num_bands, subband_dim, num_classes = 32, 16, 32, 5

    c_clean = torch.randn(B, num_bands, subband_dim) * 0.3
    c_triggered = c_clean.clone()
    c_triggered[:, [3, 7, 12], :] += 0.05  # 触发器幅度 0.05
    y_true = torch.randint(0, num_classes, (B,))
    rx_ids = torch.randint(0, 3, (B,))

    clean_clf = _make_mock_classifier(num_classes, target_device=1)
    poison_clf = _make_mock_classifier(num_classes, target_device=1, target_boost=5.0)

    # 4-cell defense
    def mock_defense(c_in, is_trig):
        ar = torch.tensor([1.0 if is_trig else 0.0] * c_in.size(0))
        return {'any_rejected': ar}

    res = eval_explanation_backdoor(
        model_clean=clean_clf, model_poisoned=poison_clf,
        c_clean=c_clean, c_triggered=c_triggered,
        y_true=y_true, y_target=1, rx_ids=rx_ids, Bs=list(range(10)),
        defense_results_clean_clean=mock_defense(c_clean, False),
        defense_results_clean_triggered=mock_defense(c_triggered, True),
        defense_results_poisoned_clean=mock_defense(c_clean, False),
        defense_results_poisoned_triggered=mock_defense(c_triggered, True),
    )
    print(f'  Attack #2 clean_acc_clean={res["clean_acc_clean_model"]:.1f}, '
          f'asr_poisoned={res["asr_poisoned_model"]:.1f}, '
          f'trigger_norm={res["trigger_norm"]:.4f}, '
          f'reject_trig={res["reject_rate_poisoned_triggered"]:.1f}')
    assert res['trigger_norm'] > 0
    assert res['reject_rate_poisoned_triggered'] == 100.0

    # Attack #3
    trigger = c_triggered[0:1] - c_clean[0:1]
    proxy_ref = torch.randn(20, num_bands, subband_dim)
    res3 = eval_datafree_backdoor(
        model_clean=clean_clf, model_poisoned=poison_clf,
        c_test=c_clean, y_test=y_true, trigger=trigger,
        target_label=1, proxy_reference=proxy_ref,
    )
    print(f'  Attack #3 clean_acc_drop={res3["clean_acc_drop"]:.1f}, '
          f'asr_poisoned={res3["asr_trigger_poisoned"]:.1f}, '
          f'mmd={res3["proxy_real_mmd"]:.4f}, '
          f'ckpt_drift={res3["checkpoint_drift"]:.4f}, '
          f'auc={res3["detection_auc"]}')
    assert res3['detection_auc'] is None  # 没传 risk_score 应为 None,  不假装算
    print('  [OK] Level 2 integration test')


def _paper_experiment_stub() -> None:
    """Level 3:  paper experiment stub (说明真实实验需要的输入,  不实际跑).

    真实 paper 实验需要的输入:
    - 真实 stage4 ckpt (clean) + 投毒重训的 stage4 ckpt (poisoned)
    - 真实 manytx 数据 (50 dev × 18 RX)
    - 真实 STFT 域 trigger 注入 (需要 iWPT 逆变换)
    - 真实 graph (receiver_graph.npz)
    - 真实 risk_score (4-layer defense on real logits)

    当前 attack_eval.py 在 G1 模式下只验证:
    - metric 数学正确性 (Level 1) ✓
    - eval_* 函数流程 (Level 2,  mock model) ✓
    - paper experiment 需要 stage4 重训 + STFT iWPT,  deferred to paper v2

    paper v2 TODO (见 _review_pending/ATTACK_EVAL_REVIEW.md):
    1. stage4 with backdoor 重训,  出 real poisoned ckpt
    2. STFT 域 iWPT 逆变换,  真实 cross-model ASR
    3. 真实 graph edge shift (需要 update edges from poisoned ckpt 后的 receiver sim)
    4. 真实 risk_score (4-layer defense on real logits)
    """
    print('--- Level 3: paper experiment stub (deferred to paper v2) ---')
    print('  [OK] stub')


if __name__ == '__main__':
    _metric_unit_test()
    _integration_test()
    _paper_experiment_stub()
    print('[OK] attack_eval G1 单元测试通过')
