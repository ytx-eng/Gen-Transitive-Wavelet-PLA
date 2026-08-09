"""
设备 × 接收机 原型管理器
========================
论文 6.1, 公式 32:   μ_{i,r} = (1/|I_{i,r}|) Σ z^{(n)}_{i,r}

移动平均更新 (类似 MoCo):
  μ_{i,r} <- α μ_{i,r} + (1 - α) z̄_{new}

支持:
- update(features, labels, rx_ids)    # 增量更新
- get(devices, receivers)             # 取一组原型
- get_global_prototypes(devices)      # 全局原型 p_i (跨接收机平均)
- save / load
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple, Iterable

import torch
import torch.nn.functional as F


class PrototypeManager:
    """维护一个稀疏的 (device, rx) -> embedding 表."""

    def __init__(self, num_devices: int = 50, num_receivers: int = 18,
                 feature_dim: int = 512, momentum: float = 0.9,
                 device: str = 'cpu'):
        self.num_devices = num_devices
        self.num_receivers = num_receivers
        self.feature_dim = feature_dim
        self.momentum = momentum
        self.device = device
        # mu: (D, R, F)  L2 归一化
        self.mu = torch.zeros(num_devices, num_receivers, feature_dim, device=device)
        self.counts = torch.zeros(num_devices, num_receivers, device=device)
        self.initialized = torch.zeros(num_devices, num_receivers, dtype=torch.bool, device=device)

    @torch.no_grad()
    def update(self, features: torch.Tensor, labels: torch.Tensor, rx_ids: torch.Tensor):
        """增量移动平均更新."""
        features = F.normalize(features, p=2, dim=1)
        for i in range(features.size(0)):
            d = int(labels[i].item())
            r = int(rx_ids[i].item())
            if d >= self.num_devices or r >= self.num_receivers:
                continue
            if not self.initialized[d, r]:
                self.mu[d, r] = features[i].detach()
                self.initialized[d, r] = True
            else:
                self.mu[d, r] = self.momentum * self.mu[d, r] + \
                                (1 - self.momentum) * features[i].detach()
                # 重新归一化
                self.mu[d, r] = F.normalize(self.mu[d, r].unsqueeze(0), p=2, dim=1).squeeze(0)
            self.counts[d, r] += 1

    def get(self, devices: Iterable[int], receivers: Iterable[int]
            ) -> Dict[Tuple[int, int], torch.Tensor]:
        """取一组 (dev, rx) 的原型, 缺失项被跳过."""
        out = {}
        for d in devices:
            for r in receivers:
                if self.initialized[d, r]:
                    out[(d, r)] = self.mu[d, r]
        return out

    def get_global_prototypes(self, devices: Iterable[int]) -> torch.Tensor:
        """跨接收机平均得到全局原型 p_i (公式 40 用)."""
        devs = list(devices)
        out = torch.zeros(len(devs), self.feature_dim, device=self.device)
        for i, d in enumerate(devs):
            mask = self.initialized[d]
            if mask.any():
                out[i] = F.normalize(self.mu[d][mask].mean(0), p=2, dim=0)
        return out

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'mu': self.mu.cpu(),
            'counts': self.counts.cpu(),
            'initialized': self.initialized.cpu(),
        }, path)

    def load(self, path: str, map_location: str = 'cpu'):
        data = torch.load(path, map_location=map_location)
        self.mu = data['mu'].to(self.device)
        self.counts = data['counts'].to(self.device)
        self.initialized = data['initialized'].to(self.device)


if __name__ == '__main__':
    import torch.nn.functional as F
    torch.manual_seed(42)
    pm = PrototypeManager(num_devices=5, num_receivers=4, feature_dim=16, device='cpu')
    z = F.normalize(torch.randn(20, 16), p=2, dim=1)
    y = torch.tensor([0, 1, 2, 3, 4] * 4)
    rx = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 0, 1,
                       2, 3, 0, 1, 2, 3, 0, 1, 2, 3])
    pm.update(z, y, rx)
    print(f'  initialized: {pm.initialized.sum().item()}/{5*4}')

    g = pm.get([0, 1, 2, 3, 4], [0, 1, 2, 3])
    print(f'  get(devices, receivers): {len(g)} entries')
    gp = pm.get_global_prototypes([0, 1, 2, 3, 4])
    print(f'  global_prototypes: {gp.shape}')
    print('  [OK] PrototypeManager 单元测试通过')
