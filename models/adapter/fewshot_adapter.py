"""
少量目标域适配层 A_ν (论文公式 59)
==================================
    z_T = A_ν(z) = LN(z + W_2 σ(W_1 z))

训练时 (阶段 5 few-shot adapt), 编码器 E_θ 冻结, 仅微调 A_ν 与 C_ω

设计要点
========
1. 零初始化 fc2:  初始时 A_ν(z) = LN(z),  完全保留预训练编码器输出
2. Dropout=0.0 (少样本阶段默认):  少样本正则收益低,  且会引入 train/eval
   分布偏移 (虽然零初始化数学上 fc2 全 0 抵消,  但训练微调时仍建议 0)
3. 公式没有 Dropout:  论文公式 59 严格为 LN(z + W2 σ(W1 z)),  当前实现的
   Dropout=0.0 等价于公式,  若需要 Dropout>0 加正则,  工程上可接受但偏离公式
4. bfloat16 兼容:  z 自动转 float32 避免 LayerNorm 类型不匹配报错
   (混合精度训练时,  编码器输出可能是 bfloat16,  Adapter 内部统一为 float32)
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class Adapter(nn.Module):
    """z -> LN(z + fc2(drop(act(fc1(z))))),  零初始化 fc2.

    论文公式 59 严格版:  LN(z + W2 σ(W1 z))  (无 Dropout)
    工程变体 (Dropout=0.0 时等价):  LN(z + W2 Dropout(σ(W1 z)))
    """

    def __init__(self, dim: int = 512, hidden_dim: int = 256, dropout: float = 0.0):
        super().__init__()
        # 默认 dropout=0.0:  少样本阶段正则收益低,  且避免 train/eval 分布偏移
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.ln = nn.LayerNorm(dim)
        # 零初始化:  初始时 adapter 输出 = 0,  模型行为不退化
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # 混合精度训练兼容:  bfloat16/float16 输入转 float32
        # 避免 LayerNorm 与 Linear 的 dtype 不匹配
        if z.dtype != torch.float32:
            z = z.float()
        residual = self.fc2(self.drop(self.act(self.fc1(z))))
        return self.ln(z + residual)


if __name__ == '__main__':
    a = Adapter(dim=512, hidden_dim=256)
    z = torch.randn(4, 512)

    # 1. 零初始化校验 (默认 train 模式,  dropout=0.0)
    a.train()
    z_out = a(z)
    expected = a.ln(z)
    diff_train = (z_out - expected).abs().max().item()
    print(f'1) train 模式零初始化: |out - LN(z)| = {diff_train:.2e}  (应 0)')
    assert diff_train < 1e-5

    # 2. eval 模式 + 多次前向一致性
    a.eval()
    z1 = a(z)
    z2 = a(z)
    print(f'2) eval 模式多次前向一致性: {(z1 - z2).abs().max().item():.2e}  (应 0)')
    assert (z1 - z2).abs().max().item() < 1e-7

    # 3. bfloat16 兼容
    z_bf16 = torch.randn(4, 512, dtype=torch.bfloat16)
    out = a(z_bf16)
    print(f'3) bfloat16 输入: in dtype={z_bf16.dtype}  out dtype={out.dtype}  (应 float32)')

    # 4. 公式 59 严格版 (dropout=0.0)
    a_strict = Adapter(dim=512, hidden_dim=256, dropout=0.0)
    z_strict = a_strict(z)
    z_formula = a_strict.ln(z + a_strict.fc2(a_strict.act(a_strict.fc1(z))))
    print(f'4) 公式 59 严格版对齐: |out - LN(z+W2 σ(W1 z))| = {(z_strict - z_formula).abs().max().item():.2e}')

    # 5. 训练模式 fc2 零权重 + Dropout(0.0) 仍输出 0
    a2 = Adapter(dim=512, hidden_dim=256, dropout=0.0)
    a2.train()
    torch.manual_seed(42)
    z_train = a2(z)
    print(f'5) train 模式 dropout=0.0: |out - LN(z)| = {(z_train - a2.ln(z)).abs().max().item():.2e}  (应 0)')

    print('[OK] Adapter 单元测试通过(零初始化 + train/eval + bfloat16 兼容)')
