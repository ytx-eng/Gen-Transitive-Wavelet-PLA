"""
生成相关损失 (论文 7.2, 7.3, 公式 48, 49, 50, 51)
=================================================
- DiffusionLoss:           L_diff = E ||ε - ε_η(c_ℓ, ℓ, z_id, e_rx)||²  (公式 48)
- IdentityPreserveGenLoss: L_id-gen = ||E_θ(ĉ_{i,t}) - p_i||²  (公式 49)
- StyleMMDLoss:            L_style = ||E_real - E_gen||²  (公式 50, RBF-MMD)
- TransitiveAuthGenLoss:   L_TA-gen = Σ_i Σ_{s,t} ã_{s,t}^i ||E_θ(ĉ_{i,t}) - μ_{i,t}||²  (公式 51)

注意:  ĉ_{i,t} 在这里是 [M, Bv] 的子带特征张量 (B, num_subbands * feat_dim)
        E_θ 是从子带特征到 identity embedding 的小投影 (即 Part 5 的 id_encoder)
        p_i 是该设备原型, μ_{i,t} 是 (设备, 接收机) 的原型
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# 让 TransitiveAuthGenLoss 能直接 import graphs.* (训练时是 ROOT 在 path 上,
# 但单文件 python losses/generation_loss.py 跑测试时需要显式注入)
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ==============================================================
#  公式 48: 扩散损失
# ==============================================================
class DiffusionLoss(nn.Module):
    """L_diff = E_ℓ,ε [ ||ε - ε_η(c_ℓ, ℓ, z_id, e_rx)||² ]  (公式 48)"""

    def forward(self, predicted_noise: torch.Tensor,
                true_noise: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(predicted_noise, true_noise)


# ==============================================================
#  公式 49: 生成样本身份保持损失
# ==============================================================
class IdentityPreserveGenLoss(nn.Module):
    """L_id-gen = ||E_θ(ĉ_{i,t}) - p_i||²  (公式 49)

    实现为 L2 范数平方的 batch mean, 与 cosine 距离的等价形式:
      ||a - b||² = ||a||² + ||b||² - 2 a·b
    当 a, b 都 L2-normalized 时 (||a||=||b||=1):
      = 2 - 2 cos(a, b) = 2 (1 - cos_sim)
    元素级 MSE 在 0~4 之间且梯度较弱; 改用 L2 范数平方梯度更匹配
    原型/角度损失量级 (论文 7.2 节)
    """

    def forward(self, generated_embedding: torch.Tensor,
                target_prototype: torch.Tensor) -> torch.Tensor:
        # 假设输入已经 L2 归一化, ||a-b||² 即 L2 距离的平方
        return torch.sum((generated_embedding - target_prototype) ** 2,
                          dim=1).mean()


# ==============================================================
#  公式 50: 目标接收机风格匹配 (MMD)
# ==============================================================
class StyleMMDLoss(nn.Module):
    """L_style = || (1/n) Σ φ(c_real) - (1/m) Σ φ(ĉ_gen) ||²

    简化为多核 RBF-MMD.
    """

    def __init__(self, kernel_mul: float = 2.0,
                 kernel_num: int = 5, fix_sigma: float = 1.0):
        super().__init__()
        self.kernel_mul = kernel_mul
        self.kernel_num = kernel_num
        self.fix_sigma = fix_sigma

    @staticmethod
    def _rbf_kernel(x: torch.Tensor, y: torch.Tensor,
                    kernel_mul: float = 2.0, kernel_num: int = 5,
                    fix_sigma: float = None) -> torch.Tensor:
        """RBF 多核 (single multi-kernel), 返回 K(x,x) + K(y,y) - 2 K(x,y)."""
        n, m = x.size(0), y.size(0)
        total = torch.cat([x, y], dim=0)
        total0 = total.unsqueeze(0).expand(total.size(0), total.size(0), total.size(1))
        total1 = total.unsqueeze(1).expand(total.size(0), total.size(0), total.size(1))
        L2 = ((total0 - total1) ** 2).sum(2)
        if fix_sigma:
            bandwidth = float(fix_sigma)
        else:
            # max(..., 1) 防除零:  n=1 或 m=1 时分母退化为 0 → NaN
            # 极端样本重合 (所有 L2=0) 也走 max(0, 1) = 1
            bandwidth = L2.detach().sum() / max(n * m - (n + m), 1)
        bandwidth = max(float(bandwidth), 1e-8)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        kernels = [torch.exp(-L2 / (bandwidth * (kernel_mul ** i)))
                   for i in range(kernel_num)]
        return sum(kernels)

    def forward(self, real: torch.Tensor, gen: torch.Tensor) -> torch.Tensor:
        if real.size(0) < 2 or gen.size(0) < 2:
            return real.new_zeros(())
        xx = self._rbf_kernel(real, real, self.kernel_mul, self.kernel_num, self.fix_sigma)
        yy = self._rbf_kernel(gen, gen, self.kernel_mul, self.kernel_num, self.fix_sigma)
        xy = self._rbf_kernel(real, gen, self.kernel_mul, self.kernel_num, self.fix_sigma)
        return (xx.mean() + yy.mean() - 2 * xy.mean()).clamp(min=0)


# ==============================================================
#  公式 51: 生成样本的传递认证损失
# ==============================================================
class TransitiveAuthGenLoss(nn.Module):
    """L_TA-gen = (1/N) Σ_i Σ_{s,t} ã_{s,t}^i ||E_θ(ĉ_{i,t}) - μ_{i,t}||²   (公式 51)

    路径选择:  与 L_TA 一致, 采用 公式 38 max(direct, 2-hop product)
              (见 graphs.transitive_auth_graph.transitive_loss 的 path_selection 说明)
    置信度:    .detach(), 防止生成器通过降低 conf 逃避损失
    """

    def __init__(self, tau: float = 0.2, max_hop: int = 2):
        super().__init__()
        from transitive_auth.receiver_graph import TransitiveAuthGraph
        self.graph = TransitiveAuthGraph(tau=tau, max_hop=max_hop)

    def forward(
            self,
            generated_embeddings: torch.Tensor,
            device_ids: torch.Tensor,
            rx_target: int,
            prototypes_real: Dict[Tuple[int, int], torch.Tensor],
            devices: List[int],
            receivers: List[int],
    ) -> torch.Tensor:
        if generated_embeddings.numel() == 0:
            return generated_embeddings.new_zeros(())
        edges = self.graph.build_identity_edges(prototypes_real, devices, receivers)
        loss = generated_embeddings.new_zeros(())
        n_terms = 0
        for i, d in enumerate(device_ids.tolist()):
            mu_t = prototypes_real.get((d, rx_target))
            if mu_t is None:
                continue
            for s in receivers:
                if s == rx_target:
                    continue
                conf = self.graph.confidence_upto_two_hops(
                    edges, d, s, rx_target, receivers)
                if conf.item() == 0:
                    continue
                conf = conf.detach()
                dist_sq = torch.sum((generated_embeddings[i] - mu_t) ** 2)
                loss = loss + conf * dist_sq
                n_terms += 1
        if n_terms == 0:
            return loss
        return loss / n_terms


# ==============================================================
#  单元测试
# ==============================================================
if __name__ == '__main__':
    torch.manual_seed(42)
    B, D = 16, 32

    pred = torch.randn(B, D)
    true = torch.randn(B, D)
    L_d = DiffusionLoss()
    print(f'L_diff = {L_d(pred, true).item():.4f}')

    gen = F.normalize(torch.randn(B, D), p=2, dim=1)
    p = F.normalize(torch.randn(B, D), p=2, dim=1)
    L_id = IdentityPreserveGenLoss()
    print(f'L_id-gen = {L_id(gen, p).item():.4f}')

    real = F.normalize(torch.randn(B, D), p=2, dim=1)
    gen2 = F.normalize(torch.randn(B, D), p=2, dim=1)
    L_style = StyleMMDLoss()
    same = L_style(real, real).item()
    diff = L_style(real, gen2).item()
    print(f'L_style(real, real) = {same:.4f}  L_style(real, gen) = {diff:.4f}')
    assert same < diff, '同分布 MMD 应小于异分布'

    # 传递认证生成损失
    devs, rxs = [0, 1, 2], [0, 1, 2]
    protos = {(d, r): F.normalize(torch.randn(16), p=2, dim=0)
              for d in devs for r in rxs}
    L_tag = TransitiveAuthGenLoss(tau=0.2, max_hop=2)
    dev_ids = torch.tensor([0, 1, 2])
    gen_emb = F.normalize(torch.randn(3, 16), p=2, dim=1)
    v = L_tag(gen_emb, dev_ids, 0, protos, devs, rxs)
    print(f'L_TA-gen = {v.item():.4f}')
    print('[OK] 生成损失单元测试通过')
