"""
传递认证图 (论文 6 节)
======================
公式 32-39:
  μ_{i,r}    = 设备 i 在接收机 r 下的类中心
  a_{r,l}^i  = exp(-||μ_{i,r} - μ_{i,l}||² / τ)        (公式 33)
  A_{r,l}    = (1/M) Σ_i a_{r,l}^i                       (公式 34)
  G = (R, E, A)                                          (公式 35)
  公式 36: 二跳传递置信度 = max_m a_{s,m} a_{m,t}              (严格二跳, 不含直接边)
  公式 37: 路径置信度   = Π_ℓ a_{r_ℓ, r_ℓ+1}
  公式 38: max_hop 跳内最佳路径 = max(direct, all 2-hop, ..., max_hop-hop)
  公式 39: L_TA = (1/N) Σ_i Σ_{s,t} ã_{s,t}^{(i)} ||μ_{i,s} - μ_{i,t}||²

L_TA 路径选择  (本仓库最终决定, 经用户多轮审查)
=============================================================
原始论文的 max-product 路径存在 "长度惩罚" 性质:
    a_{s,m} · a_{m,t} ≤ min(a_{s,m}, a_{m,t})
导致 公式 36 几乎只能由直接边驱动, 传递路径失效, 图 5 出现 0/30 的假性负向结论.
本仓库最终方案 (替代前述 min-dist 路径选择方案):
  L_TA 沿用 公式 38 作为权重:
      ã_{s,t}^{(d)} = max( a_{s,t}^{(d)},  max_m a_{s,m}^{(d)} · a_{m,t}^{(d)} )
  即: 直接边被作为长度 1 的候选路径, 与所有严格 2-hop 路径一起取最大.
  由此天然保证 ã ≥ a_{s,t}, L_TA 不会比直接边驱动更差, 也不会被乘法衰减拖累.
  当某 (s, t) 存在可靠的桥接中间节点时, ã 自然大于 a_{s,t}, 体现 "传递价值".

L_TA 路径选择模式 (path_selection):
  - "upto_two_hops" (默认) :  ã = max(direct, max-product 2-hop)  公式 38
  - "min_dist"      (消融)  :  ã = a_{s,m*} · a_{m*,t},  m* = argmin 累计原型距离
  - "max_product"   (消融)  :  ã = max_m a_{s,m} · a_{m,t}        公式 36 strict

置信度 .detach() (默认 True): 防止模型通过降低 conf 逃避损失.

实现:  TransitiveAuthGraph
  - build_identity_edges(prototypes) -> {(dev, r, l): edge_weight}
  - two_hop_confidence(edges, dev, rs, rt)                          -> 公式 36 max-product
  - two_hop_confidence_min_dist_path(edges, protos, dev, s, t)       -> 公式 36 + 几何最短
  - confidence_upto_two_hops(edges, dev, rs, rt)                     -> 公式 38 ≤2 跳最佳
  - transitive_confidence(edges, dev, rs, rt)                        -> 严格 公式 36 (修正后)
  - transitive_loss(prototypes, ..., path_selection="upto_two_hops") -> 公式 39
"""
from __future__ import annotations
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransitiveAuthGraph:
    """接收机身份图 + 传递认证置信度.

    Parameters
    ----------
    tau        : 公式 33 温度系数, 越小图越尖锐
    max_hop    : 限制路径长度 (当前固定为 2, 跟论文 6.2 节末段表述一致)
    """

    def __init__(self, tau: float = 0.2, max_hop: int = 2):
        self.tau = tau
        # 注: 当前实现固定 max_hop=2 (公式 36).
        #      3 跳 (公式 38 扩展) 未实现, 论文中按 2 跳定义.
        self.max_hop = max_hop

    # ------------------------------------------------------------------
    #  边权
    # ------------------------------------------------------------------
    def build_identity_edges(
            self,
            prototypes: Dict[Tuple[int, int], torch.Tensor],
            devices: List[int],
            receivers: List[int],
    ) -> Dict[Tuple[int, int, int], torch.Tensor]:
        """公式 33, 34: 构建所有设备所有接收机对的边权.

        Parameters
        ----------
        prototypes : dict[(device_id, rx_id)] -> (D,) L2-normalized
        devices    : list of device ids
        receivers  : list of rx ids

        Returns
        -------
        edges : dict[(device_id, source_rx, target_rx)] -> scalar tensor
                注意: 设备 d 和接收机 r 用下标区分, 不冲突
        """
        edges: Dict[Tuple[int, int, int], torch.Tensor] = {}
        for d in devices:
            for rs in receivers:
                mu_s = prototypes.get((d, rs))
                if mu_s is None:
                    continue   # 缺失该设备-接收机原型, 跳过
                for rt in receivers:
                    if rt == rs:
                        continue
                    mu_t = prototypes.get((d, rt))
                    if mu_t is None:
                        continue
                    dist_sq = torch.sum((mu_s - mu_t) ** 2)
                    edges[(d, rs, rt)] = torch.exp(-dist_sq / self.tau)
        return edges

    def receiver_level_edge_matrix(
            self,
            edges: Dict[Tuple[int, int, int], torch.Tensor],
            devices: List[int],
            receivers: List[int],
    ) -> torch.Tensor:
        """公式 34: 接收机级全局边权 A_{r,l}, 形状 (R, R)."""
        R = len(receivers)
        A = torch.zeros(R, R)
        for i, rs in enumerate(receivers):
            for j, rt in enumerate(receivers):
                if i == j:
                    A[i, j] = 1.0
                    continue
                vals = [edges[(d, rs, rt)] for d in devices
                        if (d, rs, rt) in edges]
                if vals:
                    A[i, j] = torch.stack(vals).mean()
        return A

    # ------------------------------------------------------------------
    #  公式 33-36-38 分离的三个置信度函数
    # ------------------------------------------------------------------
    def direct_confidence(
            self,
            edges: Dict[Tuple[int, int, int], torch.Tensor],
            device: int,
            rs: int,
            rt: int,
    ) -> torch.Tensor:
        """直接边权:  a_{r_s, r_t}^{(i)}   (公式 33 设备级)"""
        v = edges.get((device, rs, rt))
        if v is None:
            return torch.tensor(0.0)
        return v

    def two_hop_confidence(
            self,
            edges: Dict[Tuple[int, int, int], torch.Tensor],
            device: int,
            rs: int,
            rt: int,
            receivers: List[int],
    ) -> torch.Tensor:
        """公式 36 严格定义:  ã_{s,t}^{(i)} = max_m  a_{s,m}^{(i)} * a_{m,t}^{(i)}
        不包含直接边. 返回 0.0 如果无候选中间节点.
        注: max-product 路径在置信度上存在"长度惩罚"性质
              a_{s,m} a_{m,t} ≤ min(a_{s,m}, a_{m,t})
            故 L_TA 训练中建议改用 two_hop_confidence_min_dist_path (见下).
        """
        scores = []
        for rm in receivers:
            if rm in (rs, rt):
                continue
            v1 = edges.get((device, rs, rm))
            v2 = edges.get((device, rm, rt))
            if v1 is None or v2 is None:
                continue
            scores.append(v1 * v2)
        if not scores:
            return torch.tensor(0.0)
        return torch.stack(scores).max()

    def two_hop_confidence_min_dist_path(
            self,
            edges: Dict[Tuple[int, int, int], torch.Tensor],
            prototypes: Dict[Tuple[int, int], torch.Tensor],
            device: int,
            rs: int,
            rt: int,
            receivers: List[int],
    ) -> Tuple[torch.Tensor, Optional[int], float]:
        """公式 36 严格 + 几何最短路径选择  (用户审查后采用).

        路径选择:
            m* = argmin_m [ ||μ_{d,rs} - μ_{d,m}||² + ||μ_{d,m} - μ_{d,rt}||² ]
        置信度:  沿 公式 36 的乘积
            ã_{rs,rt}^{(d)} = a_{rs,m*}^{(d)} · a_{m*,rt}^{(d)}

        Returns
        -------
        (confidence, m*, path_dist)
            confidence : scalar tensor  (公式 36 乘积)
            m*         : 选中的中间节点 (None 表示无候选)
            path_dist  : 该路径的累计原型距离 (float, 用于分析)
        """
        mu_s = prototypes.get((device, rs))
        mu_t = prototypes.get((device, rt))
        if mu_s is None or mu_t is None:
            return torch.tensor(0.0), None, float('inf')
        best_m: Optional[int] = None
        best_path_dist: Optional[float] = None
        best_conf: Optional[torch.Tensor] = None
        for rm in receivers:
            if rm in (rs, rt):
                continue
            v1 = edges.get((device, rs, rm))
            v2 = edges.get((device, rm, rt))
            mu_m = prototypes.get((device, rm))
            if v1 is None or v2 is None or mu_m is None:
                continue
            path_dist = (torch.sum((mu_s - mu_m) ** 2) +
                         torch.sum((mu_m - mu_t) ** 2)).item()
            if best_path_dist is None or path_dist < best_path_dist:
                best_path_dist = path_dist
                best_m = rm
                best_conf = v1 * v2
        if best_m is None:
            return torch.tensor(0.0), None, float('inf')
        return best_conf, best_m, (best_path_dist or float('inf'))

    def confidence_upto_two_hops(
            self,
            edges: Dict[Tuple[int, int, int], torch.Tensor],
            device: int,
            rs: int,
            rt: int,
            receivers: List[int],
    ) -> torch.Tensor:
        """公式 38 (限制 max_hop=2):  长度 ≤ 2 跳的最佳路径置信度
        = max(a_{s,t}^{(i)},  a_{s,m}^{(i)} a_{m,t}^{(i)})  for all m
        """
        direct = self.direct_confidence(edges, device, rs, rt)
        two_hop = self.two_hop_confidence(edges, device, rs, rt, receivers)
        return torch.maximum(direct, two_hop)

    def transitive_confidence(
            self,
            edges: Dict[Tuple[int, int, int], torch.Tensor],
            device: int,
            rs: int,
            rt: int,
            receivers: List[int],
    ) -> torch.Tensor:
        """严格 公式 36:  严格两跳 max-product 置信度, 不含直接边.

        注: 旧实现曾 alias 到 confidence_upto_two_hops (公式 38), 经用户审查
            修正为严格 公式 36.  旧 up-to-2 行为请显式调用 confidence_upto_two_hops.
        """
        return self.two_hop_confidence(edges, device, rs, rt, receivers)

    # ------------------------------------------------------------------
    #  公式 39: 传递认证一致性损失 (经用户最终审查, 采用 max-path 方案)
    # ------------------------------------------------------------------
    def transitive_loss(
            self,
            prototypes: Dict[Tuple[int, int], torch.Tensor],
            devices: List[int],
            receivers: List[int],
            path_selection: str = "upto_two_hops",
            detach_conf: bool = True,
            conf_min: float = 0.0,
    ) -> torch.Tensor:
        """L_TA = (1/N) Σ_i Σ_{s,t} ã_{s,t}^{(i)} ||μ_{i,s} - μ_{i,t}||²   (公式 39)

        语义:  置信度加权的端点一致性损失
               (confidence-weighted endpoint consistency loss)

        路径选择 (path_selection):
            "upto_two_hops" :  公式 38, ã = max(direct, max_m a_{s,m}·a_{m,t})
                               (默认, 推荐. 保证 ã ≥ a_{s,t}, 即 L_TA 不会被
                                乘法路径的 "长度惩罚" 拖累, 也不会退化为只走
                                直接边的隐式模式.)
            "min_dist"      :  公式 36 乘积, 路径取累计原型距离最小者
                               (保留用于消融; 当 2-hop 乘积普遍小于直接边时,
                                这条规则仍能让 L_TA 走非平凡的中间节点)
            "max_product"   :  公式 36 严格两跳 max-product (消融基线)

        detach_conf:  对 ã 停止梯度, 防止模型通过降低 conf 逃避损失 (默认 True)
        conf_min   :  conf 下限, 防止 0 权重拉近远距原型
        """
        if path_selection not in ("upto_two_hops", "min_dist", "max_product"):
            raise ValueError(
                f"path_selection must be 'upto_two_hops', 'min_dist' or "
                f"'max_product', got {path_selection!r}")
        edges = self.build_identity_edges(prototypes, devices, receivers)
        if not edges:
            # 边界: 空 edges (单接收机 / 缺 prototype / devices-receivers 错配)
            # 不能 next(iter(prototypes.values())) 因为 prototypes 也可能空
            if prototypes:
                return next(iter(prototypes.values())).new_zeros(())
            return torch.tensor(0.0)
        ref_tensor = next(iter(edges.values()))
        loss = ref_tensor.new_zeros(())
        n_terms = 0
        for d in devices:
            for rs in receivers:
                mu_s = prototypes.get((d, rs))
                if mu_s is None:
                    continue
                for rt in receivers:
                    if rt == rs:
                        continue
                    mu_t = prototypes.get((d, rt))
                    if mu_t is None:
                        continue
                    if path_selection == "upto_two_hops":
                        conf = self.confidence_upto_two_hops(
                            edges, d, rs, rt, receivers)
                    elif path_selection == "min_dist":
                        conf, _, _ = self.two_hop_confidence_min_dist_path(
                            edges, prototypes, d, rs, rt, receivers)
                    else:  # max_product
                        conf = self.two_hop_confidence(
                            edges, d, rs, rt, receivers)
                    if detach_conf:
                        conf = conf.detach()
                    if conf_min > 0:
                        conf = torch.clamp(conf, min=conf_min)
                    dist_sq = torch.sum((mu_s - mu_t) ** 2)
                    loss = loss + conf * dist_sq
                    n_terms += 1
        if n_terms == 0:
            return loss
        return loss / n_terms

    def transitive_loss_with_edges(
            self,
            prototypes_for_dist: Dict[Tuple[int, int], torch.Tensor],
            edges: Dict[Tuple[int, int, int], torch.Tensor],
            devices: List[int],
            receivers: List[int],
            path_selection: str = "upto_two_hops",
            detach_conf: bool = True,
            conf_min: float = 0.0,
    ) -> torch.Tensor:
        """L_TA 边权与距离解耦版.

        边权 ã_{s,t}^{(i)}  由外部传入 (本仓库方案: STFT 原始特征算的图)
        距离项 ||μ_{i,s} - μ_{i,t}||²  从 prototypes_for_dist 取 (encoder 输出)

        关键:  distances 必须来自可微张量 (encoder 输出) 才能反传梯度.
                边权可来自固定张量 (STFT 几何) → detach() 后作为 L_TA 权重.

        L_TA = (1/N) Σ_i Σ_{s,t} ã_external · ||encoder_{i,s} - encoder_{i,t}||²
        """
        if path_selection not in ("upto_two_hops", "min_dist", "max_product"):
            raise ValueError(
                f"path_selection must be 'upto_two_hops', 'min_dist' or "
                f"'max_product', got {path_selection!r}")
        if not edges:
            # 边界: 空 edges, prototypes_for_dist 也可能空
            if prototypes_for_dist:
                return next(iter(prototypes_for_dist.values())).new_zeros(())
            return torch.tensor(0.0)
        ref_tensor = next(iter(edges.values()))
        loss = ref_tensor.new_zeros(())
        n_terms = 0
        for d in devices:
            for rs in receivers:
                mu_s = prototypes_for_dist.get((d, rs))
                if mu_s is None:
                    continue
                for rt in receivers:
                    if rt == rs:
                        continue
                    mu_t = prototypes_for_dist.get((d, rt))
                    if mu_t is None:
                        continue
                    if path_selection == "upto_two_hops":
                        conf = self.confidence_upto_two_hops(
                            edges, d, rs, rt, receivers)
                    elif path_selection == "min_dist":
                        conf, _, _ = self.two_hop_confidence_min_dist_path(
                            edges, prototypes_for_dist, d, rs, rt, receivers)
                    else:  # max_product
                        conf = self.two_hop_confidence(
                            edges, d, rs, rt, receivers)
                    if detach_conf:
                        conf = conf.detach()
                    if conf_min > 0:
                        conf = torch.clamp(conf, min=conf_min)
                    dist_sq = torch.sum((mu_s - mu_t) ** 2)
                    loss = loss + conf * dist_sq
                    n_terms += 1
        if n_terms == 0:
            return loss
        return loss / n_terms

    # ------------------------------------------------------------------
    #  公式 40: 跨设备间隔损失
    # ------------------------------------------------------------------
    @staticmethod
    def separation_loss(
            global_prototypes: torch.Tensor,
            margin: float = 1.0,
    ) -> torch.Tensor:
        """L_sep = Σ_{i≠j} max(0, γ - ||p_i - p_j||)²   (公式 40)"""
        if global_prototypes.numel() == 0:
            return global_prototypes.new_zeros(())
        dist = torch.cdist(global_prototypes, global_prototypes, p=2)  # (M, M)
        M = dist.size(0)
        # 仅 i != j
        eye = torch.eye(M, device=dist.device, dtype=torch.bool)
        d = dist.masked_fill(eye, float('inf'))
        loss = torch.relu(margin - d) ** 2
        loss = loss.masked_fill(eye, 0.0)
        n = (M * (M - 1))
        return loss.sum() / max(n, 1)


# ------------------------------------------------------------------
#  单元测试
# ------------------------------------------------------------------
if __name__ == '__main__':
    torch.manual_seed(42)
    M, R, D = 5, 4, 8
    devs = list(range(M))
    rxs = list(range(R))
    protos = {}
    for d in devs:
        for r in rxs:
            protos[(d, r)] = F.normalize(torch.randn(D), p=2, dim=0)

    g = TransitiveAuthGraph(tau=0.2, max_hop=2)
    edges = g.build_identity_edges(protos, devs, rxs)
    print(f'边数: {len(edges)} (期望 {M*R*(R-1)}={M*R*(R-1)})')

    A = g.receiver_level_edge_matrix(edges, devs, rxs)
    print('A (接收机级):')
    print(A.round(decimals=3))

    # 三个置信度函数: direct / 严格两跳 / ≤2 跳最佳
    d_conf = g.direct_confidence(edges, 0, 0, 2)
    th_conf = g.two_hop_confidence(edges, 0, 0, 2, rxs)
    conf_min, m_star, pdist = g.two_hop_confidence_min_dist_path(
        edges, protos, 0, 0, 2, rxs)
    upto2_conf = g.confidence_upto_two_hops(edges, 0, 0, 2, rxs)
    strict_36 = g.transitive_confidence(edges, 0, 0, 2, rxs)  # 现在严格 公式 36
    print(f'  direct a_{{0,2}}^{{d=0}}     = {d_conf.item():.4f}')
    print(f'  2-hop max-product (Eq.36)   = {th_conf.item():.4f}')
    print(f'  2-hop min-dist (Eq.36+几何) = {conf_min.item():.4f}  '
          f'm*={m_star}, path_dist={pdist:.4f}')
    print(f'  up-to-2 (Eq.38)             = {upto2_conf.item():.4f}')
    print(f'  transitive_confidence (== Eq.36 strict) = {strict_36.item():.4f}')
    # 严格公式 36 应 == max-product 实现
    assert abs(strict_36.item() - th_conf.item()) < 1e-6, \
        'transitive_confidence() 必须严格等于 公式 36 (max-product)'

    # L_TA 三种路径选择  (经用户最终审查: 默认 = upto_two_hops = 公式 38)
    L_TA_upto = g.transitive_loss(protos, devs, rxs,
                                    path_selection="upto_two_hops")
    L_TA_min = g.transitive_loss(protos, devs, rxs, path_selection="min_dist")
    L_TA_max = g.transitive_loss(protos, devs, rxs, path_selection="max_product")
    print(f'  L_TA (upto_two_hops, Eq.38) = {L_TA_upto.item():.4f}  '
          f'[默认, 推荐]')
    print(f'  L_TA (min_dist path)        = {L_TA_min.item():.4f}  [消融]')
    print(f'  L_TA (max_product path)     = {L_TA_max.item():.4f}  [消融基线]')
    # 公式 38 路径下, ã ≥ direct, 故 L_TA 应 >= direct-weighted 损失
    direct_loss = 0.0
    n = 0
    for d_ in devs:
        for rs_ in rxs:
            mu_s_ = protos[(d_, rs_)]
            for rt_ in rxs:
                if rt_ == rs_:
                    continue
                direct_loss += float(g.direct_confidence(edges, d_, rs_, rt_)) * \
                               float(torch.sum((mu_s_ - protos[(d_, rt_)]) ** 2))
                n += 1
    direct_loss /= n
    print(f'  L_TA 参照 (仅直接边驱动)  = {direct_loss:.4f}')
    assert L_TA_upto.item() >= direct_loss - 1e-6, \
        'upto_two_hops 必须 >= 仅直接边 (max(a_dir, a_2hop) >= a_dir)'
    # detach 应使 .requires_grad == False
    L_TA_upto_check = g.transitive_loss(protos, devs, rxs,
                                          path_selection="upto_two_hops",
                                          detach_conf=True)
    assert not L_TA_upto_check.requires_grad, 'detach_conf=True 时 ã 不应带 grad'

    global_p = torch.stack([protos[(d, 0)] for d in devs])
    L_sep = g.separation_loss(global_p, margin=1.0)
    print(f'  L_sep = {L_sep.item():.4f}')

    # === 边界 case: 不抛异常 ===
    # 空 prototypes / 单 rx / 缺 prototype 都不应让 L_TA 崩
    edge_cases = [
        ('空 prototypes', {}, [], []),
        ('单 rx 配对 (1x1)',
            {(0, 0): F.normalize(torch.randn(D), p=2, dim=0)}, [0], [0]),
        ('devices 空', {}, [], [0, 1]),
        ('receivers 空', {(0, 0): F.normalize(torch.randn(D), p=2, dim=0)}, [0], []),
    ]
    for name, p_, d_, r_ in edge_cases:
        v = g.transitive_loss(p_, d_, r_)
        assert v.item() == 0.0, f'L_TA 边界 {name} 应为 0, got {v.item()}'
        print(f'  L_TA 边界 [{name}] = 0.0  ✓')
    # SeparationLoss 边界
    assert g.separation_loss(torch.zeros(0, D), margin=0.3).item() == 0.0
    assert g.separation_loss(torch.tensor([[0.0, 0.0]]), margin=0.3).item() == 0.0
    # 距离 < margin 应触发 hinge
    close = torch.tensor([[0.0, 0.0], [0.05, 0.0], [0.10, 0.0]])
    assert g.separation_loss(close, margin=0.3).item() > 0
    print(f'  L_sep 边界 [空/单类/近距] = 0/0/>0  ✓')

    print('[OK] TransitiveAuthGraph 单元测试通过')
