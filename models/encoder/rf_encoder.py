"""
RF 编码器 E_θ
=============
论文 3.2 节 (公式 11):  ̂y = C_ω(E_θ(Φ(x)))

实现:  ResNet18 backbone, 单通道 (1, 66, 66) 输入, 输出 512 维 L2-归一化特征

设计要点
========
1. 输入 (1, 66, 66):  论文 STFT 输出形状,  ResNet18 内部 AdaptiveAvgPool 抹平空间差异
   选 64x64 需重训 stage1,  当前保持 66x66 (兼容现有 13 ckpt)
2. F.normalize(eps=1e-12):  PyTorch 默认,  全 0 输入 norm=0.0 不 NaN
3. pretrained 失败 logging.warning:  防止训练完才发现主干是随机初始化的
"""
from __future__ import annotations
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


def _build_resnet18(in_channel: int = 1, pretrained: bool = True) -> nn.Module:
    """构造单通道 ResNet18, 复用 ImageNet 三通道权重的均值.

    失败时显式 logging.warning,  避免训练完才发现主干是随机初始化
    """
    if pretrained:
        try:
            base = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        except Exception as e:
            # 显式日志警告:  训练完才发现主干是随机初始化的,  性能虚低难排查
            logging.warning(
                f"ResNet18 预训练权重加载失败: {type(e).__name__}: {e}. "
                f"将使用随机初始化,  后续实验性能可能虚低,  请检查网络/本地权重.")
            base = resnet18(weights=None)
            pretrained = False
    else:
        base = resnet18(weights=None)

    # 替换 conv1: 单通道
    new_conv1 = nn.Conv2d(in_channel, 64, kernel_size=7, stride=2, padding=3, bias=False)
    if pretrained:
        with torch.no_grad():
            new_conv1.weight.copy_(base.conv1.weight.mean(dim=1, keepdim=True))
    base.conv1 = new_conv1
    # 去掉原 fc, 我们只取特征
    base.fc = nn.Identity()
    return base


class RFEncoder(nn.Module):
    """E_θ:  (B, 1, 66, 66) -> (B, 512)  L2-normalized."""

    def __init__(self, in_channel: int = 1, feature_dim: int = 512,
                 pretrained: bool = True):
        super().__init__()
        self.backbone = _build_resnet18(in_channel, pretrained)
        self.feature_dim = feature_dim
        self.in_channel = in_channel

    def forward(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        feat = self.backbone(x)              # (B, 512)
        if normalize:
            # eps=1e-12 是 PyTorch 默认,  防止全 0 输入 NaN
            feat = F.normalize(feat, p=2, dim=1, eps=1e-12)
        return feat

    def get_param_groups(self, lr: float = 1e-3, weight_decay: float = 5e-5):
        """按惯例, backbone 与 head 不同 lr (这里 backbone 即全部)."""
        return [{'params': self.parameters(), 'lr': lr,
                 'weight_decay': weight_decay}]


if __name__ == '__main__':
    # 单元测试
    m = RFEncoder(in_channel=1, feature_dim=512, pretrained=False)
    x = torch.randn(8, 1, 66, 66)
    y = m(x)
    print(f'输入: {x.shape} -> 输出: {y.shape}  norm: {y.norm(dim=1)[:3].tolist()}')
    assert y.shape == (8, 512)
    assert torch.allclose(y.norm(dim=1), torch.ones(8), atol=1e-4)
    print('[OK] RFEncoder 单元测试通过')
