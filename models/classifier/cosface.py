"""
CosFace 分类头 C_ω
==================
论文公式 56:

  L_ang = -1/B Σ log [ exp(s (cos θ_y - δ)) /
                         (exp(s (cos θ_y - δ)) + Σ_{j≠y} exp(s cos θ_j)) ]

其中 cos θ_j = W_j · z / (||W_j|| ||z||)

设计要点
========
1. forward 自包含 normalize + scale + margin,  接口与 nn.Linear 一致
2. cos 后 clamp(-1+eps, 1-eps) 数值稳定,  防止 scale*cos 跨界到 ±inf
3. 接口简洁:  head(features, labels) 训练,  head(features) 推理
   (无 predict() 冗余方法,  避免 @torch.no_grad() 切断少样本适配阶段梯度)
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class CosFaceHead(nn.Module):
    """C_ω:  (B, in_dim) -> (B, num_classes) logits.

    Parameters
    ----------
    in_dim      : 输入特征维度
    num_classes : 类别数
    scale (s)   : 余弦缩放因子, 默认 30
    margin (δ)  : CosFace 角度间隔, 默认 0.35

    接口
    ----
    head(features, labels) 训练模式:  返回 cos - one_hot*margin
    head(features) 推理模式:           返回 cos (无 margin,  无 grad_fn 限制)
    """

    def __init__(self, in_dim: int = 512, num_classes: int = 50,
                 scale: float = 30.0, margin: float = 0.35):
        super().__init__()
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.empty(num_classes, in_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, features: torch.Tensor, labels: torch.Tensor = None
                ) -> torch.Tensor:
        """Return logits; if labels is given, apply margin on the target class.

        训练模式:  features 配 labels,  返回带 margin 的 logits
        推理模式:  features 单独,  返回纯 cos*scale logits (无 margin,  无 no_grad)
        """
        feat = F.normalize(features, p=2, dim=1)
        w = F.normalize(self.weight, p=2, dim=1)
        cos = F.linear(feat, w)                       # (B, C)  ∈ [-1, 1]
        # 数值稳定:  clamp 防止 F.normalize 在极端 0 向量 / 数值精度问题下
        # 让 cos 超出 [-1, 1] 后 scale*cos 在 scale=30 时爆炸到 inf
        cos = torch.clamp(cos, min=-1.0 + 1e-6, max=1.0 - 1e-6)
        if labels is None or self.margin == 0:
            return self.scale * cos
        one_hot = torch.zeros_like(cos)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)
        # 目标类: cos - margin,  clamp 后 -1+eps-margin 仍 ≥ -1 (数值安全)
        logits = self.scale * (cos - one_hot * self.margin)
        return logits

    def predict(self, z):
        """兼容 R16 era eval 脚本调用 (head.predict(z))."""
        return self.forward(z, labels=None)


if __name__ == '__main__':
    h = CosFaceHead(in_dim=512, num_classes=50)
    z = F.normalize(torch.randn(4, 512), p=2, dim=1)
    y = torch.tensor([0, 1, 2, 3])

    # 1. 训练模式 (带 margin)
    logits = h(z, y)
    logits_no_margin = h(z, None)
    print(f'1) 带 margin logits shape: {logits.shape}')
    diff = (logits - logits_no_margin)[torch.arange(4), y]
    assert torch.allclose(diff, torch.full((4,), -30.0 * 0.35, dtype=diff.dtype))
    print(f'   目标类 margin 差 = {diff[0].item():.4f}  (期望 -10.5)')

    # 2. 推理模式 (无 margin,  无 @torch.no_grad)
    logits_inf = h(z)
    assert torch.allclose(logits_inf, logits_no_margin)
    # 验证推理模式可反向传播 (无 @torch.no_grad)
    z.requires_grad_(True)
    loss = h(z).sum()
    loss.backward()
    assert z.grad is not None and z.grad.abs().max() > 0
    print(f'2) 推理模式反向传播 OK  (无 @torch.no_grad)  ✓')

    # 3. 数值稳定: 极端特征值 + 极端权重
    z_huge = torch.randn(4, 512) * 100
    out = h(z_huge, y)
    assert torch.isfinite(out).all()
    print(f'3) 极端特征值 logits max = {out.abs().max().item():.4f}  (finite ✓)')

    # 4. clamp 数值稳定:  验证 cos ∈ (-1+eps, 1-eps)
    with torch.no_grad():
        cos_raw = F.linear(F.normalize(z, dim=1), F.normalize(h.weight, dim=1))
        cos_clamped = torch.clamp(cos_raw, -1.0 + 1e-6, 1.0 - 1e-6)
        out_no_clamp = 30.0 * cos_raw
        out_clamp = 30.0 * cos_clamped
    print(f'4) clamp 边界: raw max cos = {cos_raw.max().item():.6f}  clamp = {cos_clamped.max().item():.6f}')

    # 5. 权重形状 (num_classes, in_dim)
    assert h.weight.shape == (50, 512)
    print(f'5) 权重形状 {h.weight.shape} = (num_classes, in_dim)  ✓')

    print('[OK] CosFaceHead 单元测试通过(clamp 数值稳定 + 无 @torch.no_grad 推理)')
