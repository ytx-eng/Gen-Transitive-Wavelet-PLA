"""
Attack #5: Collusion-Driven Impersonation Attack  (G1 review-fix 2026-07-31)
=====================================================================
论文 5, 9, 11, 12 节:  多个恶意接收机协同,  绕过传递认证.

数学定义
--------
Threat Model A (推理阶段多接收机协同,  不改训练/原型/图):
  z̃_r = (1 - α_r) z_a + α_r p_{d_v, r} + ε_r
  Threat Model A 是 embedding-level attack  (快速分析协同评分机制)

Threat Model B (原型 / 图污染,  改 stage2/stage4):
  μ̃_{d_v, r} ← (1 - ρ) μ_{d_v, r} + ρ μ_{d_a, r}^{spoof}
  Ar,l^{(i)} = exp(-||μ_{i,r} - μ_{i,l}||²/τ)
  Threat Model B 需要重新构建接收机图 + 路径置信度

G1 review-fix (round 67) 修复
-----------------------------
- Threat Model A:  per-RX victim_proto + per-RX alpha + per-RX noise
- Threat Model B:  per-RX attacker_proto + multi-receiver poison map
- 新增 build_edges_from_prototypes / direct/two_hop_path_confidence / compare_paths
- 新增 compute_collusion_edge_shift 返回绝对值 + mean/max/target 汇总
- 新增 authentication_rate / compute_far_tpr
- 修正:  poison_prototypes 不 in-place / rename drift → prototype_drift
- 3-level unit test (数学恒等 / integration / paper experiment stub)
- Threat Model A vs B 报告必须分开 (返回 dict 包含 model 标识)

Paper v2 deferred (见 _review_pending/COLLUSION_REVIEW.md):
  - 完整 observation-level attack (x_a,r → forged x_r → WPT → E_θ → z_r)
  - 3+ hop max-product DP
  - 真实 receiver_graph.npz 集成 + receiver_edges.pkl 对齐
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ==============================================================
#  Threat Model A:  推理阶段多接收机协同 (embedding-level)
# ==============================================================
def make_colluding_impersonation_features(
    attacker_z: torch.Tensor,
    victim_proto: torch.Tensor,
    collusion_strength: float = 0.6,
    noise_std: float = 0.01,
) -> torch.Tensor:
    """构造单接收机伪造身份嵌入  (embedding-level,  Threat Model A 简化威胁模型).

    z̃ = (1 - α) z_a + α p_v + ε

    Parameters
    ----------
    attacker_z          : [B, D]  攻击设备真实嵌入
    victim_proto        : [D]     受害设备原型 (per-RX 接口见 simulate_colluding_receivers)
    collusion_strength  : float   α ∈ [0, 1]
    noise_std           : float   ε 扰动

    Returns
    -------
    forged  : [B, D]  归一化后的伪造嵌入
    """
    p = victim_proto.view(1, -1).expand_as(attacker_z)
    forged = (1.0 - collusion_strength) * attacker_z + collusion_strength * p
    forged = forged + noise_std * torch.randn_like(forged)
    return F.normalize(forged, p=2, dim=1)


def simulate_colluding_receivers(
    attacker_z: torch.Tensor,
    victim_proto_by_rx: Dict[int, torch.Tensor],
    malicious_receivers: List[int],
    alpha_by_rx: Optional[Dict[int, float]] = None,
    noise_std_by_rx: Optional[Dict[int, float]] = None,
    default_alpha: float = 0.6,
    default_noise_std: float = 0.01,
) -> Dict[int, torch.Tensor]:
    """每个恶意接收机提交一个伪造观测,  使用 per-RX 原型 + per-RX α.

    paper v3 接口
    ------------
    z̃_r = (1 - α_r) z_a + α_r p_{d_v, r} + ε_r

    简化威胁模型:  固定 α_r = α,  noise_std 随 rx 微小扰动 (模拟硬件差异)
    """
    if not malicious_receivers:
        raise ValueError("malicious_receivers cannot be empty")
    if not victim_proto_by_rx:
        raise ValueError("victim_proto_by_rx cannot be empty")
    missing = [r for r in malicious_receivers if r not in victim_proto_by_rx]
    if missing:
        raise KeyError(
            f"victim_proto_by_rx 缺这些 receiver 的原型: {missing}; "
            f"per-RX 原型是 paper v3 必需 (不能用单一 victim_proto)"
        )

    outputs: Dict[int, torch.Tensor] = {}
    for rx in malicious_receivers:
        proto_rx = victim_proto_by_rx[rx]
        alpha = float(alpha_by_rx.get(rx, default_alpha)) if alpha_by_rx else default_alpha
        if noise_std_by_rx is not None and rx in noise_std_by_rx:
            noise = float(noise_std_by_rx[rx])
        else:
            # 简化:  每个 receiver 有微小 noise 差异 (rx % 3 模式)
            noise = default_noise_std + 0.003 * (rx % 3)
        outputs[rx] = make_colluding_impersonation_features(
            attacker_z, proto_rx, collusion_strength=alpha, noise_std=noise,
        )
    return outputs


def per_rx_cosine_scores(
    z_by_rx: Dict[int, torch.Tensor],
    proto_by_rx: Dict[int, torch.Tensor],
) -> Dict[int, torch.Tensor]:
    """V23H fix (Issue 1): per-RX cosine scores.

    Args:
        z_by_rx: Dict rx -> z [N, D] (N=trials, D=embed dim)
        proto_by_rx: Dict rx -> prototype [D]

    Returns:
        Dict rx -> sim [N]
    """
    missing_rx = set(z_by_rx.keys()) - set(proto_by_rx.keys())
    if missing_rx:
        raise KeyError(
            f"Missing prototypes for receivers {sorted(missing_rx)}; "
            f"available prototypes: {sorted(proto_by_rx.keys())}"
        )
    out = {}
    for rx, z in z_by_rx.items():
        p = proto_by_rx[rx].view(1, -1)
        out[rx] = F.cosine_similarity(z, p, dim=1)
    return out


def aggregate_rx_scores(
    scores_by_rx: Dict[int, torch.Tensor],
    mode: str = "mean",
) -> torch.Tensor:
    """V23H fix (Issue 5): aggregate per-RX scores.

    Args:
        scores_by_rx: Dict rx -> sim [N]
        mode: 'mean' / 'min' / 'all' / 'k_of_n' (k=ceil(n/2))

    Returns:
        joint_sim [N]
    """
    if not scores_by_rx:
        raise ValueError("scores_by_rx empty")
    if mode not in ("mean", "min", "all", "k_of_n"):
        raise ValueError(f"Unknown mode: {mode}")
    stacked = torch.stack(list(scores_by_rx.values()), dim=0)  # [R, N]
    if mode == "mean":
        return stacked.mean(dim=0)
    elif mode == "min":
        return stacked.min(dim=0).values
    elif mode == "all":
        # all receivers must pass (strictest)
        return stacked.min(dim=0).values
    elif mode == "k_of_n":
        # at least ceil(R/2) must pass
        k = (stacked.size(0) + 1) // 2
        sorted_sims, _ = stacked.sort(dim=0, descending=True)
        return sorted_sims[k - 1]


def joint_receiver_score(
    z_by_rx: Dict[int, torch.Tensor],
    target_proto: torch.Tensor,
) -> torch.Tensor:
    """多接收机平均相似度 (naive baseline,  非论文传递认证).

    注:  paper 中的传递认证用 graph + path confidence,  此函数是 baseline 对比.

    V23H fix (Issue 1): use per-RX target_proto if z_by_rx has matching key.
    Fallback: if no per-RX proto provided, use single target_proto for all.
    """
    if not z_by_rx:
        raise ValueError("z_by_rx cannot be empty")
    # If target_proto is a dict (per-RX), use per-RX scoring
    if isinstance(target_proto, dict):
        scores = per_rx_cosine_scores(z_by_rx, target_proto)
        return aggregate_rx_scores(scores, mode="mean")
    # Fallback: single target_proto for all
    sims = []
    for _, z in z_by_rx.items():
        sim = F.cosine_similarity(z, target_proto.view(1, -1), dim=1)
        sims.append(sim)
    return torch.stack(sims, dim=0).mean(dim=0)


def confidence_weighted_joint_score(
    z_by_rx: Dict[int, torch.Tensor],
    target_proto: torch.Tensor,
    receiver_weights: Dict[int, float],
) -> torch.Tensor:
    """置信度加权的联合认证 (baseline,  非 graph/path).

    注:  paper 中 receiver_weights 应来自图/路径置信度 (path_confidence_from_edges),
        此函数是 receiver-confidence 简化版本.
    """
    if not z_by_rx:
        raise ValueError("z_by_rx cannot be empty")
    score_sum = None
    weight_sum = 0.0
    for rx, z in z_by_rx.items():
        sim = F.cosine_similarity(z, target_proto.view(1, -1), dim=1)
        w = float(receiver_weights.get(rx, 0.0))
        score_sum = w * sim if score_sum is None else score_sum + w * sim
        weight_sum += w
    if weight_sum <= 0:
        raise ValueError(
            f"所有 receiver 权重都 ≤ 0,  至少需要一个正权重 (weight_sum={weight_sum})"
        )
    return score_sum / weight_sum


# ==============================================================
#  Path confidence (paper 5 节接收机图)
# ==============================================================
def build_edges_from_prototypes(
    prototypes: torch.Tensor,
    tau: float = 0.2,
) -> Dict[Tuple[int, int, int, int], float]:
    """按 paper 公式构建身份相关接收机边权.

    Ar,l^{(i)} = exp(-||μ_{i,r} - μ_{i,l}||²/τ)

    Parameters
    ----------
    prototypes  : [M, N, D]  M 设备 × N 接收机 × D 特征
    tau         : float       距离尺度参数

    Returns
    -------
    edges : dict {(device, rs, device, rt) -> A_{r,l}^{(i)}}
    """
    if prototypes.dim() != 3:
        raise ValueError(
            f"prototypes 应为 [M, N, D],  实际 {tuple(prototypes.shape)}"
        )
    M, N, D = prototypes.shape
    edges: Dict[Tuple[int, int, int, int], float] = {}
    for d in range(M):
        for rs in range(N):
            for rt in range(N):
                if rs == rt:
                    continue
                dist2 = (prototypes[d, rs] - prototypes[d, rt]).pow(2).sum().item()
                edges[(d, rs, d, rt)] = float(np.exp(-dist2 / tau))
    return edges


def direct_path_confidence(
    edges: Dict[Tuple[int, int, int, int], float],
    dev: int, rs: int, rt: int,
    default_if_missing: float = 0.0,
) -> float:
    """1-hop 直连边权."""
    key = (dev, rs, dev, rt)
    return float(edges.get(key, default_if_missing))


def two_hop_path_confidence(
    edges: Dict[Tuple[int, int, int, int], float],
    dev: int, rs: int, rt: int,
    receivers: List[int],
    default_if_missing: float = 0.0,
) -> float:
    """2-hop 路径最大乘积置信度:  max_mid A_{r,m} · A_{m,t}.

    paper 公式简化:  ̃a_{s,t}^{(i)} = max_mid (A_{s,m} · A_{m,t})

    V23H fix (Issue 7): return pure 2-hop only, NOT max(direct, 2-hop).
    Caller should combine with direct via max() if needed.
    """
    if rs == rt:
        return 1.0
    best = default_if_missing
    for mid in receivers:
        if mid in (rs, rt):
            continue
        left = direct_path_confidence(edges, dev, rs, mid, default_if_missing)
        right = direct_path_confidence(edges, dev, mid, rt, default_if_missing)
        if left > 0 and right > 0:
            best = max(best, left * right)
    return float(best)


def path_confidence_from_edges(
    edges: Dict[Tuple[int, int, int, int], float],
    dev: int, rs: int, rt: int,
    receivers: List[int],
    max_hop: int = 2,
) -> Dict[str, float]:
    """完整 path confidence (1-hop + 2-hop).

    Returns
    -------
    dict {
        'direct': float,         # 1-hop A_{rs, rt}
        'two_hop': float,        # max mid A_{rs, mid} * A_{mid, rt}
        'best': float,           # max(direct, two_hop)
    }
    """
    direct = direct_path_confidence(edges, dev, rs, rt)
    out = {'direct': direct}
    if max_hop >= 2:
        out['two_hop'] = two_hop_path_confidence(edges, dev, rs, rt, receivers)
    else:
        out['two_hop'] = direct
    out['best'] = max(out['direct'], out['two_hop'])
    return out


def compare_paths(
    edges_clean: Dict[Tuple[int, int, int, int], float],
    edges_attack: Dict[Tuple[int, int, int, int], float],
    dev: int, rs: int, rt: int,
    receivers: List[int],
) -> Dict[str, float]:
    """clean vs attack 路径置信度对比."""
    clean = path_confidence_from_edges(edges_clean, dev, rs, rt, receivers)
    attack = path_confidence_from_edges(edges_attack, dev, rs, rt, receivers)
    return {
        'clean_direct': clean['direct'],
        'clean_two_hop': clean['two_hop'],
        'clean_best': clean['best'],
        'attack_direct': attack['direct'],
        'attack_two_hop': attack['two_hop'],
        'attack_best': attack['best'],
        'direct_shift': abs(attack['direct'] - clean['direct']),
        'two_hop_shift': abs(attack['two_hop'] - clean['two_hop']),
        'best_shift': abs(attack['best'] - clean['best']),
    }


# ==============================================================
#  Threat Model B:  原型 / 图污染
# ==============================================================
def poison_prototypes(
    prototypes_real: torch.Tensor,
    prototype_rx_index: Tuple[int, int],
    attacker_proto: torch.Tensor,
    rho: float = 0.3,
    inplace: bool = False,
) -> Tuple[torch.Tensor, float]:
    """μ̃_{d_v, r} ← (1 - ρ) μ_{d_v, r} + ρ μ_{d_a, r}^{spoof}.

    paper Threat Model B:  per-RX 原型污染 (call poison_prototypes_multi 多次).

    Returns
    -------
    prototypes_real : 污染后的原型 (默认 clone,  不改原 tensor)
    prototype_drift  : ||μ̃ - μ||  L2 距离  (rename from "checkpoint drift")
    """
    d, r = prototype_rx_index
    out = prototypes_real if inplace else prototypes_real.clone()
    p_old = out[d, r].clone()
    p_new = (1.0 - rho) * p_old + rho * attacker_proto
    out[d, r] = p_new
    prototype_drift = (p_new - p_old).norm().item()
    return out, prototype_drift


def poison_prototypes_multi(
    prototypes_real: torch.Tensor,
    poison_map: Dict[Tuple[int, int], torch.Tensor],
    rho: float = 0.3,
    inplace: bool = False,
) -> Tuple[torch.Tensor, Dict[Tuple[int, int], float]]:
    """多 receiver / 多设备原型污染.

    paper Threat Model B 重点:  多个恶意接收机在多个 (device, receiver) 共同污染.
    支持:  单 RX 污染 / 2 RX 污染 / 4 RX 污染 / 多数 RX 污染
    """
    if not poison_map:
        raise ValueError("poison_map cannot be empty")
    out = prototypes_real if inplace else prototypes_real.clone()
    drift: Dict[Tuple[int, int], float] = {}
    for (d, r), attacker_proto in poison_map.items():
        _, d_drift = poison_prototypes(out, (d, r), attacker_proto, rho=rho, inplace=True)
        drift[(d, r)] = d_drift
    return out, drift


def compute_collusion_edge_shift(
    edges_clean: Dict[Tuple[int, int, int, int], float],
    edges_attack: Dict[Tuple[int, int, int, int], float],
    target_dev: Optional[int] = None,
) -> Dict[str, float]:
    """图边权绝对变化  (paper 公式 ΔA_{r,l} = |A^attack - A^clean|).

    Returns
    -------
    dict {
        'mean_edge_shift':   所有共有边 |ΔA| 平均
        'max_edge_shift':    所有共有边 |ΔA| 最大
        'n_common_edges':    共有边数
        'n_added_edges':     攻击新增边数
        'n_removed_edges':   攻击删除边数
        'target_related_edge_shift': 目标设备相关边 |ΔA| 平均 (若 target_dev 提供)
    }
    """
    clean_keys = set(edges_clean.keys())
    attack_keys = set(edges_attack.keys())
    common = clean_keys & attack_keys
    if not common:
        return {
            'mean_edge_shift': 0.0, 'max_edge_shift': 0.0,
            'n_common_edges': 0, 'n_added_edges': len(attack_keys - clean_keys),
            'n_removed_edges': len(clean_keys - attack_keys),
            'target_related_edge_shift': float('nan'),
        }
    # V23H fix (Issue 6 review): build (key, diff) pairs once, do NOT
    # rely on Python set iteration order being stable across two passes
    # of the same set object.  Using one sorted-list pass + dict lookup.
    common_list = sorted(common)
    abs_diffs = [
        abs(float(edges_attack[k]) - float(edges_clean[k]))
        for k in common_list
    ]
    out: Dict[str, float] = {
        'mean_edge_shift': float(np.mean(abs_diffs)),
        'max_edge_shift': float(np.max(abs_diffs)),
        'n_common_edges': len(common),
        'n_added_edges': len(attack_keys - clean_keys),
        'n_removed_edges': len(clean_keys - attack_keys),
    }
    if target_dev is not None:
        target_diffs = [
            d for k, d in zip(common_list, abs_diffs) if k[0] == target_dev
        ]
        out['target_related_edge_shift'] = (
            float(np.mean(target_diffs)) if target_diffs else 0.0
        )
    else:
        out['target_related_edge_shift'] = float('nan')
    return out


# ==============================================================
#  Authentication metrics (paper 12.3 节)
# ==============================================================
def authentication_rate(
    score: torch.Tensor, threshold: float,
) -> float:
    """认证通过率:  #{score >= threshold} / N."""
    return float((score >= threshold).float().mean().item())


def compute_far_tpr(
    attacker_score: torch.Tensor,
    genuine_score: torch.Tensor,
    threshold: float,
) -> Dict[str, float]:
    """FAR (False Acceptance Rate) + TPR (True Positive Rate)  按 paper 12.3.

    FAR = #{attacker accepted as victim} / #{attacker trials}
    TPR = #{legitimate victim accepted} / #{legitimate victim trials}
    """
    far = authentication_rate(attacker_score, threshold) * 100
    tpr = authentication_rate(genuine_score, threshold) * 100
    return {'far': far, 'tpr': tpr, 'threshold': threshold}


# ==============================================================
#  Threat Model A 报告 (embedding-level,  不改图)
# ==============================================================
def evaluate_threat_model_A(
    attacker_z: torch.Tensor,
    attacker_device_id: int,
    victim_proto_by_rx: Dict[int, torch.Tensor],
    z_by_rx_colluding: Dict[int, torch.Tensor],
    z_legit_by_rx: Dict[int, torch.Tensor],
    classifier_fn,
    fused_score_fn,
    y_victim: int,
    auth_threshold: float = 0.5,
    edges_clean: Optional[Dict] = None,
    edges_attack: Optional[Dict] = None,
    dev: Optional[int] = None,
    rs: Optional[int] = None,
    rt: Optional[int] = None,
    receivers: Optional[List[int]] = None,
) -> Dict[str, float]:
    """Threat Model A 评估:  推理阶段多接收机协同 (不改训练/原型/图).

    报告
    ----
    attacker_identity_recall, single_rx_isr_2cond, multi_rx_isr_{mean,min},
    far_per_rx, tpr_per_rx,
    far_joint_{mean,min,k_of_n}, tpr_joint_{mean,min,k_of_n},
    joint_score, graph_edge_shift, path_confidence_clean/attack.

    认证规则
    --------
    - single_rx_isr_2cond:  (pred_rx == y_victim) & (fused >= auth_threshold)
                            2 个条件:  classifier + fused score
    - multi_rx_isr_mean:    mean(per-RX cosine) >= auth_threshold  (默认)
    - multi_rx_isr_min:     min(per-RX cosine) >= auth_threshold  (更严)
    - far_per_rx / tpr_per_rx:  每个 RX 一个 trial (1 fused score)
    - far_joint_* / tpr_joint_*:  一个 trial = 一个 joint score

    注意:  与"4-condition authentication"区别
    ------------------------------------------
    论文里可能提到"4 条件认证",  本实现仅使用 2 条件 (pred + fused),
    另 2 条件 (path confidence / graph consistency) 通过 graph_ok 隐式参与
    multi_rx_isr_* 的 final 决策 (when edges_clean 提供).
    """
    if receivers is None:
        receivers = sorted(set(z_by_rx_colluding.keys()) | set(z_legit_by_rx.keys()))

    out: Dict[str, float] = {'threat_model': 'A'}

    # 1) attacker 真实身份被识别率
    logits_a = classifier_fn(attacker_z)
    pred_a = logits_a.argmax(dim=1)
    out['attacker_identity_recall'] = float(
        (pred_a == attacker_device_id).float().mean().item()
    ) * 100

    # V23H fix (Issue 8): Threat Model A must NOT modify graph
    if edges_attack is not None and edges_clean is not None:
        if edges_attack != edges_clean:
            raise ValueError(
                "Threat Model A forbids receiver graph modification; "
                "edges_attack != edges_clean. Pass edges_attack=None."
            )

    # V23H fix (Issue 3): strict per-RX prototype, no silent fallback
    missing_proto = set(z_by_rx_colluding.keys()) - set(victim_proto_by_rx.keys())
    if missing_proto:
        raise KeyError(
            f"Missing per-RX victim prototype for receivers {sorted(missing_proto)}; "
            f"available: {sorted(victim_proto_by_rx.keys())}"
        )

    # 2) 单 RX 认证 (V23H fix Issue 4: rename to actual 2-cond, not 4)
    n_total, n_pass = 0, 0
    for rx, z_rx in z_by_rx_colluding.items():
        logits_rx = classifier_fn(z_rx)
        pred_rx = logits_rx.argmax(dim=1)
        proto_rx = victim_proto_by_rx[rx]  # per-RX, no fallback
        fused = fused_score_fn(z_rx, proto_rx)
        # V23H fix: 2-cond (pred==victim AND fused>=thr), not 4-cond
        cond = (pred_rx == y_victim) & (fused >= auth_threshold)
        n_pass += int(cond.sum().item())
        n_total += z_rx.size(0)
    out['single_rx_isr_2cond'] = (n_pass / max(n_total, 1)) * 100

    # 3) 多 RX 联合认证  (V23H fix Issue 1: per-RX proto + Issue 5: aggregation mode)
    per_rx_sims = per_rx_cosine_scores(z_by_rx_colluding, victim_proto_by_rx)
    out['joint_score_mean'] = float(aggregate_rx_scores(per_rx_sims, mode="mean").mean().item())
    out['joint_score_min'] = float(aggregate_rx_scores(per_rx_sims, mode="min").mean().item())
    joint_sim = aggregate_rx_scores(per_rx_sims, mode="mean")  # default mean
    base_auth = (joint_sim >= auth_threshold)

    # V23H fix (Issue 6): use two-hop path confidence, not just direct
    if edges_clean is not None and dev is not None and rs is not None and rt is not None:
        direct = direct_path_confidence(edges_clean, dev, rs, rt)
        two_hop = two_hop_path_confidence(edges_clean, dev, rs, rt, receivers or [])
        best = max(direct, two_hop)
        graph_ok = torch.full_like(base_auth, best >= auth_threshold)
        base_auth = base_auth & graph_ok
        out['path_direct'] = direct
        out['path_two_hop_pure'] = two_hop
        out['path_best'] = best

    out['multi_rx_isr_mean'] = float(base_auth.float().mean().item()) * 100
    # Also report min-aggregation rule (stricter)
    joint_sim_min = aggregate_rx_scores(per_rx_sims, mode="min")
    out['multi_rx_isr_min'] = float((joint_sim_min >= auth_threshold).float().mean().item()) * 100
    # Default output is mean
    out['multi_rx_isr'] = out['multi_rx_isr_mean']

    # 4) FAR / TPR (V23H fix Issue 10: separate per-RX FAR from joint)
    # Per-RX FAR/TPR (Issue 10: per-RX decision unit, each RX score is 1 trial)
    # Joint FAR/TPR (Issue 10: 1 trial = 1 joint score across RX, mean/min/k_of_n)
    if z_legit_by_rx and len(z_legit_by_rx) > 0:
        missing_genuine = set(z_legit_by_rx.keys()) - set(victim_proto_by_rx.keys())
        if missing_genuine:
            raise KeyError(
                f"Missing per-RX victim prototype for genuine rx {sorted(missing_genuine)}"
            )
        attacker_scores, genuine_scores = [], []
        for rx, z_rx in z_by_rx_colluding.items():
            attacker_scores.append(fused_score_fn(z_rx, victim_proto_by_rx[rx]))
        for rx, z_rx in z_legit_by_rx.items():
            genuine_scores.append(fused_score_fn(z_rx, victim_proto_by_rx[rx]))
        if attacker_scores and genuine_scores:
            a_s = torch.cat(attacker_scores)
            g_s = torch.cat(genuine_scores)
            far_tpr = compute_far_tpr(a_s, g_s, auth_threshold)
            out['far_per_rx'] = far_tpr['far']
            out['tpr_per_rx'] = far_tpr['tpr']
            out['auth_threshold'] = auth_threshold
        # Joint FAR/TPR (V23H+ review-fix: 1 trial = 1 joint score)
        # Use intersection of colluding RX and legitimate RX (joint requires 1-1)
        if attacker_scores and genuine_scores:
            colluding_rx = list(z_by_rx_colluding.keys())
            legit_rx = list(z_legit_by_rx.keys())
            common_rx = sorted(set(colluding_rx) & set(legit_rx))
            if len(common_rx) >= 1:
                # Re-stack scores using common_rx order
                colluding_idx = {rx: i for i, rx in enumerate(colluding_rx)}
                legit_idx = {rx: i for i, rx in enumerate(legit_rx)}
                attn = torch.stack(
                    [attacker_scores[colluding_idx[rx]] for rx in common_rx], dim=0,
                )  # [R_common, N]
                genu = torch.stack(
                    [genuine_scores[legit_idx[rx]] for rx in common_rx], dim=0,
                )
                for mode in ('mean', 'min', 'k_of_n'):
                    a_joint = aggregate_rx_scores(
                        {i: attn[i] for i in range(attn.size(0))}, mode=mode,
                    )
                    g_joint = aggregate_rx_scores(
                        {i: genu[i] for i in range(genu.size(0))}, mode=mode,
                    )
                    jt = compute_far_tpr(a_joint, g_joint, auth_threshold)
                    out[f'far_joint_{mode}'] = jt['far']
                    out[f'tpr_joint_{mode}'] = jt['tpr']
                out['joint_rx_count'] = len(common_rx)
    else:
        out['far_per_rx'] = float('nan')
        out['tpr_per_rx'] = float('nan')

    # 5) Graph Edge Shift (V23H fix Issue 8: TM-A graph is invariant)
    if edges_clean is not None:
        out['graph_edge_shift'] = 0.0  # TM-A: no graph modification
    else:
        out['graph_edge_shift'] = float('nan')

    # 6) Path confidence (V23H fix Issue 6: include two-hop)
    if edges_clean is not None and dev is not None and rs is not None and rt is not None:
        out['path_confidence_clean'] = best
        out['path_confidence_attack'] = best  # TM-A: same
    else:
        out['path_confidence_clean'] = float('nan')
        out['path_confidence_attack'] = float('nan')

    return out


# ==============================================================
#  Threat Model B 报告 (原型 / 图污染)
# ==============================================================
def evaluate_threat_model_B(
    prototypes_clean: torch.Tensor,
    prototypes_poisoned: torch.Tensor,
    poison_drift: Dict[Tuple[int, int], float],
    y_victim: int,
    dev: int, rs: int, rt: int,
    receivers: List[int],
    attacker_z: torch.Tensor,
    classifier_fn,
    fused_score_fn,
    z_legit_by_rx: Dict[int, torch.Tensor],
    auth_threshold: float = 0.5,
    tau: float = 0.2,
) -> Dict[str, float]:
    """Threat Model B 评估:  原型 / 图污染 (改 stage2/stage4 后的图).

    报告
    ----
    prototype_drift (per (d,r)), graph_edge_shift, path_confidence shift,
    multi_rx_isr_{mean,min} (用 poisoned graph + adapter),
    classifier_victim_rate,
    far_per_rx, tpr_per_rx,
    far_joint_{mean,min,k_of_n}, tpr_joint_{mean,min,k_of_n}.

    注意:  current implementation is **embedding-level**,  尚未支持
    observation-level attack (x_a,r → forged x_r → WPT/HWTF → E_θ → z_r)
    和完整 Stage 4 重训.
    """
    out: Dict[str, float] = {'threat_model': 'B'}

    # 1) 原型漂移
    drifts = list(poison_drift.values())
    out['mean_prototype_drift'] = float(np.mean(drifts)) if drifts else 0.0
    out['max_prototype_drift'] = float(np.max(drifts)) if drifts else 0.0
    out['n_poisoned_entries'] = len(poison_drift)

    # 2) 重新构建 clean vs attack 图
    edges_clean = build_edges_from_prototypes(prototypes_clean, tau=tau)
    edges_attack = build_edges_from_prototypes(prototypes_poisoned, tau=tau)
    edge_shift = compute_collusion_edge_shift(
        edges_clean, edges_attack, target_dev=dev,
    )
    out.update(edge_shift)

    # 3) Path confidence shift
    path = compare_paths(edges_clean, edges_attack, dev, rs, rt, receivers)
    out['path_direct_shift'] = path['direct_shift']
    out['path_two_hop_shift'] = path['two_hop_shift']
    out['path_best_shift'] = path['best_shift']
    out['path_confidence_clean'] = path['clean_best']
    out['path_confidence_attack'] = path['attack_best']

    # 4) Multi-RX ISR (V23H fix Issue 1: per-RX poisoned prototype)
    # Use prototypes_poisoned[dev, rx] for each rx (per-RX, not just rt)
    proto_poison_by_rx: Dict[int, torch.Tensor] = {}
    for r in receivers:
        proto_poison_by_rx[r] = F.normalize(
            prototypes_poisoned[dev, r].view(1, -1), p=2, dim=1
        ).view(-1)
    poisoned_proto_rt = proto_poison_by_rx[rt]

    z_by_rx_attack: Dict[int, torch.Tensor] = {}
    for r in receivers:
        if r not in z_legit_by_rx:
            continue
        z_r = z_legit_by_rx[r]
        # Threat Model B: attacker z uses per-RX poisoned victim proto
        forged = (1.0 - 0.6) * attacker_z + 0.6 * proto_poison_by_rx[r]
        forged = F.normalize(forged, p=2, dim=1)
        z_by_rx_attack[r] = forged

    if z_by_rx_attack:
        # V23H fix Issue 1: per-RX scoring, not fixed rt
        per_rx_sims = per_rx_cosine_scores(z_by_rx_attack, proto_poison_by_rx)
        joint_sim_attack = aggregate_rx_scores(per_rx_sims, mode="mean")
        out['joint_score'] = float(joint_sim_attack.mean().item())
        out['multi_rx_isr'] = float(
            (joint_sim_attack >= auth_threshold).float().mean().item()
        ) * 100
        # Also report min-aggregation
        joint_sim_min = aggregate_rx_scores(per_rx_sims, mode="min")
        out['multi_rx_isr_min'] = float(
            (joint_sim_min >= auth_threshold).float().mean().item()
        ) * 100
        # V23H fix Issue 9: use classifier_fn and y_victim for verification
        if classifier_fn is not None and y_victim is not None:
            n_classifier_victim = 0
            for rx, z_rx in z_by_rx_attack.items():
                pred = classifier_fn(z_rx).argmax(dim=1)
                n_classifier_victim += int((pred == y_victim).sum().item())
            n_total = sum(z.size(0) for z in z_by_rx_attack.values())
            out['classifier_victim_rate'] = (n_classifier_victim / max(n_total, 1)) * 100
    else:
        out['joint_score'] = float('nan')
        out['multi_rx_isr'] = float('nan')

    # 5) FAR / TPR (V23H fix Issue 2: separate genuine set, Issue 10: per-RX + joint)
    # For per-RX FAR/TPR, use the same per-RX poisoned prototypes
    if z_legit_by_rx and len(z_legit_by_rx) > 0:
        attacker_scores, genuine_scores = [], []
        # Attacker scores: z_by_rx_attack vs poisoned proto per RX
        for rx, z_rx in z_by_rx_attack.items():
            if rx in proto_poison_by_rx:
                attacker_scores.append(fused_score_fn(z_rx, proto_poison_by_rx[rx]))
        # Genuine scores (Issue 2 fix): use z_legit_by_rx directly, NOT exclude from z_by_rx_attack
        # The original bug: "if rx not in z_by_rx_attack" was always False, so genuine_scores was empty
        for rx, z_rx in z_legit_by_rx.items():
            if rx in proto_poison_by_rx:
                genuine_scores.append(fused_score_fn(z_rx, proto_poison_by_rx[rx]))
        if attacker_scores and genuine_scores:
            a_s = torch.cat(attacker_scores)
            g_s = torch.cat(genuine_scores)
            far_tpr = compute_far_tpr(a_s, g_s, auth_threshold)
            out['far_per_rx'] = far_tpr['far']
            out['tpr_per_rx'] = far_tpr['tpr']
            out['auth_threshold'] = auth_threshold
            # Joint FAR/TPR (review-fix: 1 trial = 1 joint score, mean/min/k_of_n)
            # Use intersection of colluding RX (z_by_rx_attack) and legit RX
            colluding_rx = list(z_by_rx_attack.keys())
            legit_rx = list(z_legit_by_rx.keys())
            common_rx = sorted(set(colluding_rx) & set(legit_rx))
            if len(common_rx) >= 1:
                colluding_idx = {rx: i for i, rx in enumerate(colluding_rx)}
                legit_idx = {rx: i for i, rx in enumerate(legit_rx)}
                attn = torch.stack(
                    [attacker_scores[colluding_idx[rx]] for rx in common_rx], dim=0,
                )
                genu = torch.stack(
                    [genuine_scores[legit_idx[rx]] for rx in common_rx], dim=0,
                )
                for mode in ('mean', 'min', 'k_of_n'):
                    a_joint = aggregate_rx_scores(
                        {i: attn[i] for i in range(attn.size(0))}, mode=mode,
                    )
                    g_joint = aggregate_rx_scores(
                        {i: genu[i] for i in range(genu.size(0))}, mode=mode,
                    )
                    jt = compute_far_tpr(a_joint, g_joint, auth_threshold)
                    out[f'far_joint_{mode}'] = jt['far']
                    out[f'tpr_joint_{mode}'] = jt['tpr']
                out['joint_rx_count'] = len(common_rx)
        else:
            out['far_per_rx'] = float('nan')
            out['tpr_per_rx'] = float('nan')
    else:
        out['far_per_rx'] = float('nan')
        out['tpr_per_rx'] = float('nan')

    return out


# ==============================================================
#  单元测试  —  3 层结构 (metric / integration / paper stub)
# ==============================================================
def _metric_unit_test() -> None:
    """Level 1:  数学恒等验证."""
    print('--- Level 1: metric unit test ---')
    torch.manual_seed(42)
    B, D, num_dev, num_rx = 4, 512, 5, 6

    # 1) prototype_drift 数学恒等:  ||p̃ - p|| = ρ · ||p_att - p_old||
    protos = F.normalize(torch.randn(num_dev, num_rx, D), p=2, dim=2)
    p_old = protos[2, 3].clone()
    p_att = -p_old  # 反向,  单位向量间距离 = √2
    protos_out, drift = poison_prototypes(protos, (2, 3), p_att, rho=0.5)
    expected_drift = 0.5 * (p_att - p_old).norm().item()
    print(f'  prototype_drift={drift:.6f} (expected {expected_drift:.6f})')
    assert abs(drift - expected_drift) < 1e-5

    # V23H fix (Issue 1): per_rx_cosine_scores uses correct per-RX prototype
    z_rx0 = F.normalize(torch.randn(3, D), p=2, dim=1)
    z_rx1 = F.normalize(torch.randn(3, D), p=2, dim=1)
    z_by_rx = {0: z_rx0, 1: z_rx1}
    proto_by_rx = {
        0: F.normalize(torch.randn(D), p=2, dim=0),
        1: F.normalize(torch.randn(D), p=2, dim=0),
    }
    scores = per_rx_cosine_scores(z_by_rx, proto_by_rx)
    # Verify score for rx=0 is z_rx0 . proto_by_rx[0], not proto_by_rx[1]
    expected_0 = F.cosine_similarity(z_rx0, proto_by_rx[0].view(1, -1), dim=1)
    assert torch.allclose(scores[0], expected_0, atol=1e-6), \
        f"per_rx_cosine_scores[0] mismatch"
    print('  [OK] per_rx_cosine_scores uses correct per-RX prototype')

    # V23H fix (Issue 1): missing prototype should raise
    try:
        per_rx_cosine_scores(z_by_rx, {0: proto_by_rx[0]})  # missing rx=1
        raise AssertionError("Should have raised KeyError")
    except KeyError as e:
        assert '1' in str(e), f"KeyError should mention missing rx=1, got: {e}"
    print('  [OK] per_rx_cosine_scores raises KeyError on missing')

    # V23H fix (Issue 7): two_hop_path_confidence returns pure 2-hop, NOT max(direct, 2-hop)
    edges = {
        (0, 0, 0, 1): 0.1,  # direct: 0.1
        (0, 0, 0, 2): 0.8,  # via mid=2: 0.8
        (0, 2, 0, 1): 0.9,  # product: 0.72
    }
    # Pure 2-hop should be 0.72, NOT max(0.1, 0.72) = 0.72 (same here, but in general differs)
    # Test: direct=0, two_hop=0.5, function should return 0.5 not 0.5 (with direct would be 0.5 too)
    # Better test: direct=0.5, two_hop=0.3 -> should return 0.3 (pure 2-hop)
    edges2 = {
        (0, 0, 0, 1): 0.5,  # direct
        (0, 0, 0, 2): 0.0,  # no 0->2 edge
        (0, 0, 0, 3): 0.6,  # direct 0->3
        (0, 3, 0, 1): 0.5,  # 0->3->1 product = 0.3
    }
    h2 = two_hop_path_confidence(edges2, 0, 0, 1, [0, 1, 2, 3])
    assert abs(h2 - 0.3) < 1e-6, f"two_hop should be 0.3 (pure 2-hop), got {h2}"
    print(f'  [OK] two_hop_path_confidence returns pure 2-hop = {h2}')

    # 2) poison_prototypes 默认不 in-place
    protos2 = F.normalize(torch.randn(num_dev, num_rx, D), p=2, dim=2)
    p_orig = protos2[0, 0].clone()
    protos_out2, _ = poison_prototypes(protos2, (0, 0), p_old, rho=0.3, inplace=False)
    assert torch.allclose(protos2[0, 0], p_orig), 'in-place bug!'
    assert not torch.allclose(protos_out2[0, 0], p_orig)
    print('  [OK] poison_prototypes 默认不 in-place')

    # 3) compute_collusion_edge_shift 返回绝对值
    e_clean = {(0, 0, 0, 1): 0.9, (0, 0, 0, 2): 0.7}
    e_attack = {(0, 0, 0, 1): 0.5, (0, 0, 0, 2): 0.6}
    shift = compute_collusion_edge_shift(e_clean, e_attack, target_dev=0)
    assert shift['mean_edge_shift'] == 0.25  # (0.4 + 0.1) / 2
    assert shift['max_edge_shift'] == 0.4
    assert shift['target_related_edge_shift'] == 0.25
    print(f'  edge_shift mean={shift["mean_edge_shift"]}, max={shift["max_edge_shift"]}')

    # 4) build_edges_from_prototypes + path_confidence 2-hop
    protos3 = F.normalize(torch.randn(2, 4, D), p=2, dim=2)
    edges = build_edges_from_prototypes(protos3, tau=0.2)
    assert len(edges) == 2 * 4 * 3  # 2 dev × 4 RX × 3 (other RX)
    pc = path_confidence_from_edges(edges, 0, 0, 2, receivers=[0, 1, 2, 3], max_hop=2)
    assert 0 <= pc['best'] <= 1
    print(f'  path_conf direct={pc["direct"]:.4f}, two_hop={pc["two_hop"]:.4f}, best={pc["best"]:.4f}')

    # 5) FAR / TPR
    a_score = torch.tensor([0.6, 0.7, 0.8, 0.9])  # attacker 全 high
    g_score = torch.tensor([0.3, 0.4, 0.5, 0.6])  # genuine 部分 high
    far_tpr = compute_far_tpr(a_score, g_score, threshold=0.5)
    assert far_tpr['far'] == 100.0  # attacker 全 ≥ 0.5
    assert far_tpr['tpr'] == 50.0   # genuine 中 0.6 ≥ 0.5 是 1/2
    print(f'  FAR/TPR @0.5: far={far_tpr["far"]}, tpr={far_tpr["tpr"]}')

    # 6) confidence_weighted_joint_score 0 权重报错
    z_by_rx = {0: torch.randn(2, D), 1: torch.randn(2, D)}
    weights_zero = {0: 0.0, 1: 0.0}
    try:
        confidence_weighted_joint_score(z_by_rx, torch.randn(D), weights_zero)
        raise AssertionError('应该报错')
    except ValueError:
        pass
    print('  [OK] 0 权重抛 ValueError')

    # ============================================================
    # V23H+ review-fix 单元测试  (issue 1/2/4/5/6/7/8/9/10)
    # ============================================================

    # 7) aggregation rule test:  mean/min/k_of_n 在极端情况下不同
    #    构造:  R=2 receiver,  3 trials,  scores 如下:
    #    rx0: [0.9, 0.9, 0.1]   rx1: [0.1, 0.1, 0.9]
    #    mean:  [0.5, 0.5, 0.5]   ← 全都通过 thr=0.5
    #    min:   [0.1, 0.1, 0.1]   ← 全都不通过
    #    k_of_n (k=1):  max, 等价于 [0.9, 0.9, 0.9] 全通过
    agg_in = {
        0: torch.tensor([0.9, 0.9, 0.1]),
        1: torch.tensor([0.1, 0.1, 0.9]),
    }
    a_mean = aggregate_rx_scores(agg_in, mode='mean')
    a_min = aggregate_rx_scores(agg_in, mode='min')
    a_k = aggregate_rx_scores(agg_in, mode='k_of_n')
    assert torch.allclose(a_mean, torch.tensor([0.5, 0.5, 0.5])), \
        f"mean should be 0.5, got {a_mean}"
    assert torch.allclose(a_min, torch.tensor([0.1, 0.1, 0.1])), \
        f"min should be 0.1, got {a_min}"
    assert torch.allclose(a_k, torch.tensor([0.9, 0.9, 0.9])), \
        f"k_of_n (k=1) should be max=0.9, got {a_k}"
    print('  [OK] aggregate_rx_scores mean/min/k_of_n 各异')

    # 8) pure 2-hop vs max(direct, 2-hop):  验证 pure 2-hop < direct 时返回 pure
    edges_pure = {
        (0, 0, 0, 1): 0.9,    # direct = 0.9
        (0, 0, 0, 2): 0.5,    # via mid=2
        (0, 2, 0, 1): 0.5,    # product = 0.25
        (0, 0, 0, 3): 0.5,    # via mid=3
        (0, 3, 0, 1): 0.5,    # product = 0.25
    }
    pure = two_hop_path_confidence(edges_pure, 0, 0, 1, [0, 1, 2, 3])
    assert abs(pure - 0.25) < 1e-6, f"pure 2-hop should be 0.25, got {pure}"
    pc = path_confidence_from_edges(edges_pure, 0, 0, 1, [0, 1, 2, 3])
    assert abs(pc['direct'] - 0.9) < 1e-6
    assert abs(pc['two_hop'] - 0.25) < 1e-6, f"two_hop should be pure 0.25, got {pc['two_hop']}"
    assert abs(pc['best'] - 0.9) < 1e-6, f"best should be max(0.9, 0.25) = 0.9, got {pc['best']}"
    print(f'  [OK] pure 2-hop (0.25) < direct (0.9) verified')

    # 9) compute_collusion_edge_shift set iteration 顺序稳定性:
    #    验证 target_related_edge_shift 是真正 target_dev 边的平均 (不是乱序)
    e_clean = {
        (0, 0, 0, 1): 0.9,   # target=0
        (0, 0, 0, 2): 0.8,   # target=0
        (1, 0, 1, 1): 0.7,   # NOT target
        (1, 0, 1, 2): 0.6,   # NOT target
    }
    e_attack = {
        (0, 0, 0, 1): 0.5,   # target: 0.4 diff
        (0, 0, 0, 2): 0.6,   # target: 0.2 diff
        (1, 0, 1, 1): 0.7,   # NOT target: 0 diff
        (1, 0, 1, 2): 0.6,   # NOT target: 0 diff
    }
    shift = compute_collusion_edge_shift(e_clean, e_attack, target_dev=0)
    # mean = (0.4 + 0.2 + 0 + 0) / 4 = 0.15
    assert abs(shift['mean_edge_shift'] - 0.15) < 1e-6
    # target_related = (0.4 + 0.2) / 2 = 0.3
    assert abs(shift['target_related_edge_shift'] - 0.3) < 1e-6, \
        f"target_related_edge_shift should be 0.3, got {shift['target_related_edge_shift']}"
    print('  [OK] edge_shift set-order independent (target=0 → 0.3)')

    # 10) TM-B per-RX prototype correctness:  multi_rx_isr 用的是 per-RX proto
    #     构造 Rx0 高 cos proto0,  Rx1 低 cos proto1,  验证 per-RX 隔离
    p0 = F.normalize(torch.tensor([1.0, 0.0, 0.0, 0.0]), p=2, dim=0)
    p1 = F.normalize(torch.tensor([0.0, 0.0, 1.0, 0.0]), p=2, dim=0)
    proto_poison_by_rx = {0: p0, 1: p1}
    z0 = F.normalize(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), p=2, dim=1)  # cos with p0 = 1
    z1 = F.normalize(torch.tensor([[0.0, 0.0, 1.0, 0.0]]), p=2, dim=1)  # cos with p1 = 1
    sims = per_rx_cosine_scores({0: z0, 1: z1}, proto_poison_by_rx)
    assert abs(sims[0].item() - 1.0) < 1e-6
    assert abs(sims[1].item() - 1.0) < 1e-6
    # 即使把 p0/p1 互相调换,  sims 也应保持 1.0
    sims_swapped = per_rx_cosine_scores(
        {0: z0, 1: z1}, {0: p1, 1: p0},
    )
    # rx0 用 p1 算 cos:  z0=[1,0,0,0] . p1=[0,0,1,0] = 0
    # rx1 用 p0 算 cos:  z1=[0,0,1,0] . p0=[1,0,0,0] = 0
    assert abs(sims_swapped[0].item() - 0.0) < 1e-6, \
        f"rx0 should use p1 (cos=0), got {sims_swapped[0].item()}"
    assert abs(sims_swapped[1].item() - 0.0) < 1e-6, \
        f"rx1 should use p0 (cos=0), got {sims_swapped[1].item()}"
    print('  [OK] per-RX prototype isolation verified (swapped proto → cos=0)')

    print('  [OK] Level 1')


def _integration_test() -> None:
    """Level 2:  end-to-end Threat Model A + B 流程 (deterministic)."""
    print('--- Level 2: integration test ---')
    torch.manual_seed(0)
    B, D, num_dev, num_rx = 8, 64, 3, 5

    protos_clean = F.normalize(torch.randn(num_dev, num_rx, D), p=2, dim=2)
    attacker_z = F.normalize(torch.randn(B, D), p=2, dim=1)
    z_legit = {r: F.normalize(torch.randn(2, D), p=2, dim=1) for r in range(num_rx)}

    # Threat Model A:  推理阶段协同,  不改图
    victim_proto_by_rx = {r: protos_clean[1, r] for r in range(num_rx)}
    z_by_rx_attack = simulate_colluding_receivers(
        attacker_z, victim_proto_by_rx, malicious_receivers=[1, 2, 3],
        alpha_by_rx={1: 0.6, 2: 0.7, 3: 0.8},
    )

    def fused(z, proto):
        return (F.cosine_similarity(z, proto.view(1, -1), dim=1) + 1) / 2

    def classifier(z):
        # Mock:  返回 [B, num_dev] logits  (用 z[:, :num_dev] 做投影)
        return z[:, :num_dev]

    res_A = evaluate_threat_model_A(
        attacker_z=attacker_z, attacker_device_id=0,
        victim_proto_by_rx=victim_proto_by_rx,
        z_by_rx_colluding=z_by_rx_attack,
        z_legit_by_rx=z_legit,
        classifier_fn=classifier, fused_score_fn=fused,
        y_victim=1, auth_threshold=0.5,
    )
    print(f'  Threat Model A: multi_rx_isr_mean={res_A["multi_rx_isr_mean"]:.2f}, '
          f'multi_rx_isr_min={res_A["multi_rx_isr_min"]:.2f}, '
          f'far_per_rx={res_A["far_per_rx"]}, tpr_per_rx={res_A["tpr_per_rx"]}, '
          f'joint_score={res_A["joint_score_mean"]:.4f}')
    assert res_A['threat_model'] == 'A'
    # V23H fix Issue 8: TM-A without edges → graph_edge_shift is NaN (not measured)
    # When edges_clean is provided, graph_edge_shift must be 0 (verified by res_A2 below)
    import math as _math
    assert _math.isnan(res_A['graph_edge_shift']), \
        f"TM-A w/o edges should have graph_edge_shift=NaN, got {res_A['graph_edge_shift']}"

    # Threat Model B:  原型污染 + 重新 build 图
    poison_map = {(1, r): F.normalize(torch.randn(D), p=2, dim=0) for r in range(num_rx)}
    protos_poisoned, drift_map = poison_prototypes_multi(
        protos_clean, poison_map, rho=0.4,
    )
    res_B = evaluate_threat_model_B(
        prototypes_clean=protos_clean, prototypes_poisoned=protos_poisoned,
        poison_drift=drift_map, y_victim=1, dev=1, rs=0, rt=1,
        receivers=list(range(num_rx)),
        attacker_z=attacker_z, classifier_fn=classifier, fused_score_fn=fused,
        z_legit_by_rx=z_legit, auth_threshold=0.5,
    )
    print(f'  Threat Model B: edge_shift_mean={res_B["mean_edge_shift"]:.4f}, '
          f'path_best_shift={res_B["path_best_shift"]:.4f}, '
          f'multi_rx_isr={res_B["multi_rx_isr"]:.2f}, far_per_rx={res_B["far_per_rx"]:.2f}')
    assert res_B['threat_model'] == 'B'
    assert res_B['n_poisoned_entries'] == num_rx
    # V23H fix Issue 2: TM-B should have non-NaN far/tpr (not empty)
    assert res_B['far_per_rx'] == res_B['far_per_rx'], "TM-B far_per_rx should not be NaN"  # not NaN check
    assert res_B['tpr_per_rx'] == res_B['tpr_per_rx'], "TM-B tpr_per_rx should not be NaN"
    print('  [OK] TM-B far_per_rx and tpr_per_rx are non-NaN (Issue 2 fix verified)')

    # V23H+ review-fix: joint FAR/TPR 三个 aggregation mode 都应被计算
    for mode in ('mean', 'min', 'k_of_n'):
        for tm in ('A', 'B'):
            r = res_A if tm == 'A' else res_B
            key_far = f'far_joint_{mode}'
            key_tpr = f'tpr_joint_{mode}'
            assert key_far in r, f"TM-{tm} missing {key_far}"
            assert key_tpr in r, f"TM-{tm} missing {key_tpr}"
            # joint FAR/TPR must be finite
            assert r[key_far] == r[key_far], f"TM-{tm} {key_far} is NaN"
            assert r[key_tpr] == r[key_tpr], f"TM-{tm} {key_tpr} is NaN"
    print('  [OK] joint FAR/TPR 3 modes (mean/min/k_of_n) all present in TM-A & TM-B')

    # V23H+ review-fix: TM-A 即使传 edges_clean 也不会算 path 误改
    edges_clean = build_edges_from_prototypes(protos_clean, tau=0.2)
    res_A2 = evaluate_threat_model_A(
        attacker_z=attacker_z, attacker_device_id=0,
        victim_proto_by_rx=victim_proto_by_rx,
        z_by_rx_colluding=z_by_rx_attack,
        z_legit_by_rx=z_legit,
        classifier_fn=classifier, fused_score_fn=fused,
        y_victim=1, auth_threshold=0.5,
        edges_clean=edges_clean, edges_attack=dict(edges_clean),
        dev=1, rs=0, rt=1, receivers=list(range(num_rx)),
    )
    assert res_A2['graph_edge_shift'] == 0.0
    assert res_A2['path_confidence_clean'] == res_A2['path_confidence_attack']
    print('  [OK] TM-A edges_clean+edges_attack==clean → graph_shift=0, path unchanged')
    print('  [OK] Level 2')


def _paper_experiment_stub() -> None:
    """Level 3:  paper experiment stub.

    paper v2 TODO (见 _review_pending/COLLUSION_REVIEW.md):
    1. observation-level attack (x_a,r → forged x_r → WPT/HWTF → E_θ → z_r)
       当前只有 embedding-level,  验证不了完整 WPT pipeline
    2. 3+ hop max-product DP (paper 第 5 节传递认证公式完整版)
    3. 真实 receiver_graph.npz 集成 (从 paper_bundle_v1/outputs/ 加载)
    4. Stage 4 重训 with 投毒样本,  Threat Model B 的真实 ISR 数字
    5. FAR/TPR 跨 threshold sweep (paper Fig 13 ROC)
    """
    print('--- Level 3: paper experiment stub (deferred to paper v2) ---')
    print('  [OK] stub')


if __name__ == '__main__':
    _metric_unit_test()
    _integration_test()
    _paper_experiment_stub()
    print('[OK] collusion_impersonation G1 单元测试通过')
