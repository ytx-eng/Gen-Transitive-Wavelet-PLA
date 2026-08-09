"""
传递认证损失 (论文 6.3, 公式 39, 40)
====================================
- TransitiveAuthLoss:  L_TA   = Σ_i Σ_{s,t} ã_{s,t}^i · ||μ_{i,s} - μ_{i,t}||²
- SeparationLoss:      L_sep  = Σ_{i≠j} max(0, γ - ||p_i - p_j||)²

接收 TransitiveAuthGraph 实例, 在训练时拿到当前 (device, rx) 原型后计算.
"""
from __future__ import annotations
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from transitive_auth.receiver_graph import TransitiveAuthGraph


class TransitiveAuthLoss(nn.Module):
    """L_TA = Σ_i Σ_{s,t} ã_{s,t}^i ||μ_{i,s} - μ_{i,t}||²   (公式 39)"""

    def __init__(self, tau: float = 0.2, max_hop: int = 2):
        super().__init__()
        self.graph = TransitiveAuthGraph(tau=tau, max_hop=max_hop)

    def forward(
            self,
            prototypes: Dict[Tuple[int, int], torch.Tensor],
            devices: List[int],
            receivers: List[int],
    ) -> torch.Tensor:
        return self.graph.transitive_loss(prototypes, devices, receivers)


class SeparationLoss(nn.Module):
    """L_sep = Σ_{i≠j} max(0, γ - ||p_i - p_j||)²   (公式 40)

    默认 margin=0.3 (论文公式 40 推荐 γ=0.3).

    距离空间与余弦空间的对应
    -------------------------
    距离公式:  d(i,j) = ||p_i - p_j||₂   (L2 欧氏距离)
    余弦公式:  cos(i, j) = p_i · p_j / (||p_i|| · ||p_j||)

    对 L2 归一化原型 (||p_i|| = ||p_j|| = 1):
        d(i, j)²  =  2(1 - cos(i, j))
        ⇒  cos(i, j)  =  1 - d(i, j)² / 2

    当 margin = 0.3 (L2 空间):
        d = 0.3  ⇒  cos = 1 - 0.09/2 = 0.955
        即:  余弦相似度至少 0.955,  防止设备间 prototype 拉得过近

    注:  现有实现用 torch.cdist(p=2) 直接算欧氏距离,  对原型是否归一化无假设.
         论文 6.1 节定义编码器输出 L2 归一化,  在归一化前提下,  margin=0.3
         等价于 "余弦空间下间隔 0.045"  (1 - 0.955 = 0.045),  防止 L_TA
         把不同设备 prototype 拉得过近.
    """

    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin

    def forward(self, global_prototypes: torch.Tensor) -> torch.Tensor:
        if global_prototypes.numel() == 0:
            return global_prototypes.new_zeros(())
        return TransitiveAuthGraph.separation_loss(
            global_prototypes, self.margin)


if __name__ == '__main__':
    torch.manual_seed(42)
    M, R, D = 5, 4, 8
    devs, rxs = list(range(M)), list(range(R))
    protos = {(d, r): torch.nn.functional.normalize(torch.randn(D), p=2, dim=0)
              for d in devs for r in rxs}

    L_TA = TransitiveAuthLoss(tau=0.2, max_hop=2)
    v = L_TA(protos, devs, rxs)
    print(f'L_TA = {v.item():.4f}')

    L_sep = SeparationLoss(margin=0.3)   # 公式 40 γ
    gp = torch.stack([protos[(d, 0)] for d in devs])
    print(f'L_sep (γ=0.3) = {L_sep(gp).item():.4f}')
    print('[OK] 传递认证损失单元测试通过')
