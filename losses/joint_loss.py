"""
联合损失 (论文 8.2, 公式 57)
===========================
L_total = λ_CE·L_CE
        + λ_proto·L_proto
        + λ_ang·L_ang
        + λ_TA·L_TA
        + λ_sep·L_sep
        + λ_diff·L_diff
        + λ_id·L_id-gen
        + λ_style·L_style
        + λ_TA-gen·L_TA-gen

支持 ablation: 通过 set_active({...}) 控制哪些项参与
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Set

import torch
import torch.nn as nn
import torch.nn.functional as F

from .identification_loss import (
    CrossEntropyLoss, CosFaceAngularLoss, PrototypeSimilarityLoss,
)
from .transitive_loss import TransitiveAuthLoss, SeparationLoss
from .generation_loss import (
    DiffusionLoss, IdentityPreserveGenLoss,
    StyleMMDLoss, TransitiveAuthGenLoss,
)


@dataclass
class JointLossWeights:
    """联合损失权重 (论文公式 57).

    默认值经验校准 (与 stage1-4 30 epoch 训练对齐):
        lambda_CE      = 1.0  分类基准
        lambda_proto   = 0.5  原型聚集
        lambda_ang     = 0.5  角度间隔
        lambda_TA      = 0.3  传递认证
        lambda_sep     = 0.1  跨设备间隔 (公式 40 γ=0.3)
        lambda_diff    = 0.2  DDPM 扩散 (公式 48, 量级本身 1.0 量级)
        lambda_id      = 0.5  生成样本身份保持 (公式 49)
        lambda_style   = 0.3  ⚠️ StyleMMD 数值量级警告
        lambda_TA_gen  = 0.2  生成样本传递认证 (公式 51)

    StyleMMD 数值量级警告
    --------------------
    StyleMMDLoss.forward 直接返回  RBF-MMD 多尺度 kernel 期望 (无均值归一化),
    数值量级在 batch_size 较大 / 高维特征时可能到 1e2 ~ 1e4 量级.
    默认 lambda_style=0.3 是配合 8 类 × 16 样本 / batch 校准的.
    如果换成大数据集 / 高维特征, 建议:
      - 调小 lambda_style 到 0.001 ~ 0.01,  或
      - 在 StyleMMDLoss 内部除以 batch_size,  或
      - 加 log(1 + MMD) 数值压缩

    DDP 跨卡同步
    ------------
    当前 forward 返回 comp['total'] = loss.item() / comp[<key>'] = v.item(),
    在单卡场景完全 OK.
    在 DDP 多卡场景,  v.item() 只返回当前 rank 的本地值,  不会自动 all_reduce 同步.
    如果需要跨卡统计,  请用 dist.all_reduce() 包装,  或用 torch.distributed 的
    metric 工具 (torchmetrics.MeanMetric 等).
    """
    lambda_CE: float = 1.0
    lambda_proto: float = 0.5
    lambda_ang: float = 0.5
    lambda_TA: float = 0.3
    lambda_sep: float = 0.1
    lambda_diff: float = 0.2
    lambda_id: float = 0.5
    lambda_style: float = 0.3
    lambda_TA_gen: float = 0.2
    lambda_auth: float = 0.2   # 认证 margin loss (公式 2.6 S_i(x) 中的 -γ·risk)


class AuthMarginLoss(nn.Module):
    """[review-fix 2026-08-09] 认证 margin loss: max(0, margin - cos(z, p_d) + max_{j!=d} cos(z, p_j)).

    让 z 跟真实 device prototype 接近, 跟其他 device 有 margin.
    对应 paper 2.6 公式 S_i(x) = alpha*classifier + beta*proto_sim - gamma*risk 中的 -gamma*risk 项.
    """
    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin

    def forward(self, features, prototypes, labels):
        sim = features @ prototypes.T  # (B, num_classes)
        pos = sim.gather(1, labels.unsqueeze(1)).squeeze(1)  # (B,)
        mask = torch.zeros_like(sim).scatter_(1, labels.unsqueeze(1), float('-inf'))
        neg = (sim + mask).max(1).values  # (B,)
        return F.relu(self.margin - pos + neg).mean()


class JointLoss(nn.Module):
    """公式 57 总损失 + ablation 开关."""

    ALL_KEYS = {'CE', 'proto', 'ang', 'TA', 'sep', 'diff', 'id', 'style', 'TA_gen', 'auth'}

    def __init__(self, weights: JointLossWeights = None,
                 tau: float = 0.2, max_hop: int = 2,
                 margin_sep: float = 0.3,   # 公式 40 γ (跨设备间隔阈值)
                 cosface_scale: float = 30.0, cosface_margin: float = 0.35,
                 active: Set[str] = None):
        super().__init__()
        self.w = weights or JointLossWeights()
        self.active = active if active is not None else self.ALL_KEYS.copy()
        # active key 合法性校验:  防止拼写错误 (e.g. 'TA_' 写成 'ta') 导致
        # 损失项永远静默关闭,  最后测精度才发现少了关键约束
        assert self.active.issubset(self.ALL_KEYS), (
            f'存在不合法的损失 key: {self.active - self.ALL_KEYS}, '
            f'合法 keys: {sorted(self.ALL_KEYS)}')

        self.L_CE = CrossEntropyLoss()
        self.L_proto = PrototypeSimilarityLoss()
        self.L_ang = CosFaceAngularLoss(scale=cosface_scale, margin=cosface_margin)
        self.L_TA = TransitiveAuthLoss(tau=tau, max_hop=max_hop)
        self.L_sep = SeparationLoss(margin=margin_sep)
        self.L_diff = DiffusionLoss()
        self.L_id = IdentityPreserveGenLoss()
        self.L_style = StyleMMDLoss()
        self.L_TA_gen = TransitiveAuthGenLoss(tau=tau, max_hop=max_hop)
        self.L_auth = AuthMarginLoss()

    def set_active(self, active: Set[str]):
        self.active = set(active)

    # --------------------------------------------------------------
    def forward(
            self,
            # 真实样本识别
            logits: torch.Tensor,
            labels: torch.Tensor,
            features: torch.Tensor,
            head_weight: torch.Tensor,
            # 原型
            prototypes: torch.Tensor = None,
            # 跨接收机一致性
            ta_prototypes: Dict[Tuple[int, int], torch.Tensor] = None,
            ta_devices: List[int] = None,
            ta_receivers: List[int] = None,
            # 生成 (可选)
            diff_pred_noise: torch.Tensor = None,
            diff_true_noise: torch.Tensor = None,
            gen_embedding: torch.Tensor = None,
            target_prototype: torch.Tensor = None,
            real_style: torch.Tensor = None,
            gen_style: torch.Tensor = None,
            ta_gen_emb: torch.Tensor = None,
            ta_gen_dev: torch.Tensor = None,
            ta_gen_rx: int = None,
            # 全局原型 (公式 40)
            global_prototypes: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:

        loss = features.new_zeros(())
        comp: Dict[str, float] = {}

        if 'CE' in self.active:
            v = self.L_CE(logits, labels)
            loss = loss + self.w.lambda_CE * v
            comp['CE'] = v.item()

        if 'proto' in self.active and prototypes is not None:
            v = self.L_proto(features, prototypes, labels)
            loss = loss + self.w.lambda_proto * v
            comp['proto'] = v.item()

        if 'ang' in self.active:
            v = self.L_ang(features, head_weight, labels)
            loss = loss + self.w.lambda_ang * v
            comp['ang'] = v.item()

        if 'TA' in self.active and ta_prototypes is not None and ta_devices and ta_receivers:
            v = self.L_TA(ta_prototypes, ta_devices, ta_receivers)
            loss = loss + self.w.lambda_TA * v
            comp['TA'] = v.item()

        if 'sep' in self.active and global_prototypes is not None:
            v = self.L_sep(global_prototypes)
            loss = loss + self.w.lambda_sep * v
            comp['sep'] = v.item()

        if 'diff' in self.active and diff_pred_noise is not None and diff_true_noise is not None:
            v = self.L_diff(diff_pred_noise, diff_true_noise)
            loss = loss + self.w.lambda_diff * v
            comp['diff'] = v.item()

        if 'id' in self.active and gen_embedding is not None and target_prototype is not None:
            v = self.L_id(gen_embedding, target_prototype)
            loss = loss + self.w.lambda_id * v
            comp['id'] = v.item()

        if 'style' in self.active and real_style is not None and gen_style is not None:
            v = self.L_style(real_style, gen_style)
            loss = loss + self.w.lambda_style * v
            comp['style'] = v.item()

        if ('TA_gen' in self.active
                and ta_gen_emb is not None
                and ta_gen_dev is not None
                and ta_gen_rx is not None
                and ta_prototypes is not None):
            v = self.L_TA_gen(ta_gen_emb, ta_gen_dev, ta_gen_rx,
                              ta_prototypes, ta_devices, ta_receivers)
            loss = loss + self.w.lambda_TA_gen * v
            comp['TA_gen'] = v.item()

        if 'auth' in self.active and global_prototypes is not None and labels is not None:
            v = self.L_auth(features, global_prototypes, labels)
            loss = loss + self.w.lambda_auth * v
            comp['auth'] = v.item()

        comp['total'] = loss.item()
        return loss, comp


# ==============================================================
#  单元测试
# ==============================================================
if __name__ == '__main__':
    torch.manual_seed(42)
    B, D, C = 8, 32, 5
    z = F.normalize(torch.randn(B, D), p=2, dim=1)
    y = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    w = F.normalize(torch.randn(C, D), p=2, dim=1)
    p = F.normalize(torch.randn(C, D), p=2, dim=1)
    logits = torch.randn(B, C)

    M, R = 5, 3
    devs, rxs = list(range(M)), list(range(R))
    ta_p = {(d, r): F.normalize(torch.randn(D), p=2, dim=0)
            for d in devs for r in rxs}
    gp = torch.stack([ta_p[(d, 0)] for d in devs])

    jl = JointLoss()

    # 1) 全开
    loss, comp = jl(
        logits=logits, labels=y, features=z, head_weight=w,
        prototypes=p, ta_prototypes=ta_p, ta_devices=devs, ta_receivers=rxs,
        global_prototypes=gp,
    )
    print('1) 全损失:', comp)
    assert 'total' in comp and 'CE' in comp and 'TA' in comp

    # 2) 关闭 TA
    jl.set_active({'CE', 'proto', 'ang', 'sep'})
    loss, comp = jl(
        logits=logits, labels=y, features=z, head_weight=w,
        prototypes=p, ta_prototypes=ta_p, ta_devices=devs, ta_receivers=rxs,
        global_prototypes=gp,
    )
    print('2) 消融(去TA):', comp)
    assert 'TA' not in comp

    # 3) 开启生成相关
    jl.set_active({'CE', 'diff', 'id', 'style', 'TA_gen'})
    diff_p = torch.randn(B, D)
    diff_t = torch.randn(B, D)
    real_s = F.normalize(torch.randn(16, D), p=2, dim=1)
    gen_s = F.normalize(torch.randn(16, D), p=2, dim=1)
    gen_emb = F.normalize(torch.randn(3, D), p=2, dim=1)
    tgt_proto = F.normalize(torch.randn(3, D), p=2, dim=1)
    dev_ids = torch.tensor([0, 1, 2])
    loss, comp = jl(
        logits=logits, labels=y, features=z, head_weight=w,
        ta_prototypes=ta_p, ta_devices=devs, ta_receivers=rxs,
        diff_pred_noise=diff_p, diff_true_noise=diff_t,
        gen_embedding=gen_emb, target_prototype=tgt_proto,
        real_style=real_s, gen_style=gen_s,
        ta_gen_emb=gen_emb, ta_gen_dev=dev_ids, ta_gen_rx=0,
    )
    print('3) 生成相关:', comp)
    assert 'diff' in comp and 'id' in comp and 'style' in comp and 'TA_gen' in comp

    print('[OK] JointLoss 单元测试通过')
