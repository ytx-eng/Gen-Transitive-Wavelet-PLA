"""
完整模型:  E_θ (ResNet18) + C_ω (CosFace) + A_ν (Adapter)

统一前向:
  - encode(x)             -> z (B, 512)  L2 归一化
  - classify(z, labels=)  -> logits (B, C)
  - adapt(z)              -> z' (B, 512)  L2 归一化 (单位球)
  - forward(x, labels)    -> (z, logits) 或 (z', logits')
  - get_fewshot_adapt_params()  阶段 5 少样本适配参数组 (encoder 冻结)

设计要点
========
1. adapt 输出严格归一化 (单位球):  下游原型 / 传递认证 / CosFace 都依赖单位球特征
2. predict_fused 用双 softmax:  公式 60 加权和需要值域对齐,  softmax 让两者都 [0, 1]
3. get_fewshot_adapt_params:  阶段 5 自动冻结 encoder,  避免漏冻结破坏预训练
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from .rf_encoder import RFEncoder
from ..classifier.cosface import CosFaceHead
from ..adapter.fewshot_adapter import Adapter


class RFModel(nn.Module):
    def __init__(self, num_classes: int = 50, in_channel: int = 1,
                 feature_dim: int = 512, pretrained: bool = True,
                 cosface_scale: float = 30.0, cosface_margin: float = 0.35,
                 adapter_hidden: int = 256, adapter_dropout: float = 0.1,
                 use_adapter: bool = False):
        super().__init__()
        self.encoder = RFEncoder(in_channel, feature_dim, pretrained)
        self.head = CosFaceHead(feature_dim, num_classes,
                                 scale=cosface_scale, margin=cosface_margin)
        self.adapter = Adapter(feature_dim, adapter_hidden, adapter_dropout)
        self.use_adapter = use_adapter
        self.num_classes = num_classes
        self.feature_dim = feature_dim

    # ---- 编码 ----
    def encode(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        return self.encoder(x, normalize=normalize)

    # ---- 分类 ----
    def classify(self, z: torch.Tensor, labels: torch.Tensor = None
                 ) -> torch.Tensor:
        return self.head(z, labels)

    # ---- 适配 ----
    def adapt(self, z: torch.Tensor) -> torch.Tensor:
        """A_ν(z):  LN(z + W2 σ(W1 z)) 后跟 L2 归一化,  保证输出在单位球上.

        单位球约束
        ----------
        Adapter 的 LayerNorm 输出 L2 范数 ≈ 22 (不归一化),
        但下游所有模块 (原型相似度 / 传递认证边权 / CosFace 余弦打分)
        都假设特征严格在单位球面上.  这里追加 L2 normalize 兼容.
        """
        z_out = self.adapter(z)
        return F.normalize(z_out, p=2, dim=1, eps=1e-12)

    # ---- 联合前向 ----
    def forward(self, x: torch.Tensor, labels: torch.Tensor = None,
                adapt: bool = False):
        z = self.encode(x)
        if adapt and self.use_adapter:
            z = self.adapter(z)   # 训练时不需要 L2 归一化 (兼容 CosFace margin 内部归一化)
        logits = self.head(z, labels)
        return z, logits

    # ---- 推理 (公式 60 融合) ----
    @torch.no_grad()
    def predict_fused(self, x: torch.Tensor, prototypes: torch.Tensor,
                      eta: float = 0.6, adapt: bool = False):
        """论文公式 60:
        g_m(x) = η · C_ω,m(A_ν(E_θ(Φ(x))))  +  (1-η) · cos(A_ν(E_θ(...)), p_T_m)

        实现:  双 softmax 让 logits 和 proto_logits 值域都 ∈ [0, 1] (和为 1),
        加权和保持概率分布语义,  避免值域不对齐导致 (1-η) 项失效.
        """
        z = self.encode(x)
        if adapt and self.use_adapter:
            z = self.adapter(z)
        # logits (B, C):  scale*cos ∈ [-scale, scale],  softmax 后 ∈ [0, 1]
        logits = self.head(z, labels=None)
        sm_logits = F.softmax(logits, dim=1)
        # proto_logits (B, C):  cos ∈ [-1, 1],  softmax 后 ∈ [0, 1]
        proto_logits = F.linear(F.normalize(z, p=2, dim=1),
                                 F.normalize(prototypes, p=2, dim=1))
        sm_proto = F.softmax(self.head.scale * proto_logits, dim=1)
        return eta * sm_logits + (1 - eta) * sm_proto

    # ---- 阶段 5 少样本适配参数组 ----
    def get_fewshot_adapt_params(self, lr_head: float = 1e-3,
                                  lr_adapter: float = 1e-3):
        """阶段 5 少样本适配专用参数组 (论文公式 58:  θ frozen, {ω, ν} ← arg min).

        自动冻结 encoder,  返回仅 head + adapter 的可训练参数组.
        避免漏冻结编码器导致前 4 阶段预训练特征被破坏.

        Parameters
        ----------
        lr_head    :  CosFaceHead 学习率 (默认 1e-3)
        lr_adapter :  Adapter 学习率 (默认 1e-3)

        Returns
        -------
        list[dict]  喂给 torch.optim.Adam/AdamW
        """
        for p in self.encoder.parameters():
            p.requires_grad = False
        return [
            {'params': self.head.parameters(), 'lr': lr_head},
            {'params': self.adapter.parameters(), 'lr': lr_adapter},
        ]


# ==============================================================
#  单元测试
# ==============================================================
if __name__ == '__main__':
    m = RFModel(num_classes=50, pretrained=False, use_adapter=True)
    x = torch.randn(4, 1, 66, 66)
    y = torch.tensor([0, 1, 2, 3])

    # 1) 编码
    z = m.encode(x)
    print(f'1) encode: {x.shape} -> {z.shape}  norm={z.norm(dim=1).tolist()}')

    # 2) 分类
    logits = m.classify(z, y)
    logits_no = m.classify(z, None)
    print(f'2) classify (with margin): {logits.shape}')

    # 3) forward
    z2, logits2 = m(x, y)
    z3, logits3 = m(x, y, adapt=True)
    print(f'3) forward+adapt: z3 norm={z3.norm(dim=1).tolist()}')

    # 4) adapt L2 归一化 (单位球)
    z_adapt = m.adapt(z)
    print(f'4) adapt norm: {z_adapt.norm(dim=1).tolist()}  (应 1.0)')
    assert torch.allclose(z_adapt.norm(dim=1), torch.ones(4), atol=1e-3)
    print('   [OK] adapt 输出严格归一化到单位球')

    # 5) 公式 60 融合推理 (双 softmax 值域对齐)
    protos = F.normalize(torch.randn(50, 512), p=2, dim=1)
    out = m.predict_fused(x, protos, eta=0.6, adapt=True)
    print(f'5) predict_fused: {out.shape}  range=[{out.min().item():.4f}, {out.max().item():.4f}]  sum~1')
    # 验证 fused 行和 ≈ 1 (双 softmax 加权和)
    row_sums = out.sum(dim=1)
    print(f'   行和: {row_sums.tolist()}  (应 ~1)')
    assert torch.allclose(row_sums, torch.ones(4), atol=1e-3)

    # 6) 少样本适配参数组 (阶段 5)
    param_groups = m.get_fewshot_adapt_params(lr_head=1e-3, lr_adapter=1e-3)
    n_encoder_trainable = sum(p.numel() for p in m.encoder.parameters() if p.requires_grad)
    n_head_trainable = sum(p.numel() for p in m.head.parameters() if p.requires_grad)
    n_adapter_trainable = sum(p.numel() for p in m.adapter.parameters() if p.requires_grad)
    print(f'6) get_fewshot_adapt_params:')
    print(f'   encoder 可训练参数: {n_encoder_trainable/1e6:.2f}M  (应 0, 冻结)')
    print(f'   head 可训练参数:    {n_head_trainable/1e6:.2f}M  (应 ~0.026M)')
    print(f'   adapter 可训练参数: {n_adapter_trainable/1e6:.2f}M  (应 ~0.26M)')
    assert n_encoder_trainable == 0, 'encoder 应被冻结'
    assert n_head_trainable > 0
    assert n_adapter_trainable > 0
    print('   [OK] encoder 冻结 + head/adapter 可训练')

    # 7) 参数统计
    n_params = sum(p.numel() for p in m.parameters())
    n_trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f'7) 总参数量: {n_params/1e6:.2f}M  可训练: {n_trainable/1e6:.2f}M')

    print('\n[OK] RFModel 端到端单元测试通过 (adapt 单位球 + 双 softmax 融合 + 少样本参数组)')

