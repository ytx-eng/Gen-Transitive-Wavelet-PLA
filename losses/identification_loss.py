"""
识别损失 (论文 8.1, 公式 54, 55, 56)
====================================
- CrossEntropyLoss: 公式 54
- CosFaceAngularLoss: 公式 56
- PrototypeSimilarityLoss: 公式 55

归一化约定
----------
所有识别损失都假设 (并内部强制) 输入 features / prototypes / weight 是 L2 归一化,
以保证所有损失共享同一余弦度量空间 (与 SeparationLoss 公式 40 一致).

L_proto 内部对 features 和 prototypes 都做 F.normalize,
L_ang 内部对 features 和 weight 都做 F.normalize,
即便上游忘了归一化, 损失也只在余弦空间计算.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyLoss(nn.Module):
    """公式 54: 标准交叉熵, 可选 label smoothing."""

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # 边界保护:  空 batch / 空 logits 时返回 0,  但保留 grad_fn (让 backward
        # 不会因为 loss 没梯度源报错,  实际梯度 = 0)
        if logits.numel() == 0 or labels.numel() == 0:
            return logits.sum() * 0.0
        return F.cross_entropy(logits, labels,
                               label_smoothing=self.label_smoothing)


class CosFaceAngularLoss(nn.Module):
    """公式 56: CosFace 角度间隔损失.

    接口
    ----
    forward(features, weight, labels)
      - 内部对 features / weight 做 F.normalize 后算 cos = feat · w
      - 减去 margin (one-hot 选择性)
      - scale 缩放后送 cross_entropy

    注:  本类 self-contained,  不依赖外部 CosFaceHead 预先计算 logits.
         旧 docstring 误写 "期望 logits 已经过 cos - δ 计算", 实际是直接接
         features + weight,  内部完成 normalize / margin / scale 全流程.
    """

    def __init__(self, scale: float = 30.0, margin: float = 0.35):
        super().__init__()
        self.scale = scale
        self.margin = margin

    def forward(self, features: torch.Tensor, weight: torch.Tensor,
                labels: torch.Tensor) -> torch.Tensor:
        # 边界保护:  空 batch,  保留 grad_fn (sum() * 0.0)
        if features.numel() == 0 or labels.numel() == 0:
            return features.sum() * 0.0
        feat = F.normalize(features, p=2, dim=1)
        w = F.normalize(weight, p=2, dim=1)
        cos = F.linear(feat, w)
        one_hot = torch.zeros_like(cos)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        cos = cos - one_hot * self.margin
        # 数值稳定性:  cos - margin 可能落到 [-1, 1] 之外,  clamp 防 CE 爆炸
        cos = torch.clamp(cos, min=-1.0, max=1.0)
        return F.cross_entropy(self.scale * cos, labels)


class PrototypeSimilarityLoss(nn.Module):
    """公式 55: L_proto = (1/B) Σ (1 - cos(z_n, p_{y_n}))"""

    def __init__(self):
        super().__init__()

    def forward(self, features: torch.Tensor, prototypes: torch.Tensor,
                labels: torch.Tensor) -> torch.Tensor:
        # 边界保护:  空 batch,  保留 grad_fn
        if features.numel() == 0 or labels.numel() == 0:
            return features.sum() * 0.0
        # 防御性归一化:  上游即使忘记归一化,  损失仍在余弦空间计算
        feat = F.normalize(features, p=2, dim=1)
        proto = F.normalize(prototypes, p=2, dim=1)
        sim = F.cosine_similarity(feat, proto[labels], dim=1)
        return (1 - sim).mean()


if __name__ == '__main__':
    torch.manual_seed(42)
    B, D, C = 4, 512, 50
    z = F.normalize(torch.randn(B, D), p=2, dim=1)
    y = torch.tensor([0, 1, 2, 3])
    w = F.normalize(torch.randn(C, D), p=2, dim=1)
    p = F.normalize(torch.randn(C, D), p=2, dim=1)

    L_ce = CrossEntropyLoss()
    print(f'L_CE: {L_ce(torch.randn(B, C), y).item():.4f}')

    L_ang = CosFaceAngularLoss()
    print(f'L_ang: {L_ang(z, w, y).item():.4f}')

    L_proto = PrototypeSimilarityLoss()
    print(f'L_proto: {L_proto(z, p, y).item():.4f}')

    # === 边界测试:  空 batch ===
    print()
    print('--- 边界: 空 batch ---')
    print(f'L_CE(空):    {L_ce(torch.zeros(0, C), torch.zeros(0, dtype=torch.long)).item()}')
    print(f'L_ang(空):   {L_ang(torch.zeros(0, D), w, torch.zeros(0, dtype=torch.long)).item()}')
    print(f'L_proto(空): {L_proto(torch.zeros(0, D), p, torch.zeros(0, dtype=torch.long)).item()}')
    # 验证梯度可回传
    z2 = F.normalize(torch.randn(0, D), p=2, dim=1).requires_grad_(True)
    loss = L_ang(z2, w, torch.zeros(0, dtype=torch.long))
    loss.backward()
    print(f'L_ang(空) 梯度回传: OK  ✓')

    print('[OK] 三个识别损失单元测试通过 (含空 batch 边界)')
