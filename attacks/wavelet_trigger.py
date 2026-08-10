"""
Attack #2: Explanation-Guided Backdoor Attack  (G1 review-fix round 72 + round 110+ followup)
=================================================================================
论文 7.2-7.4 节:  解释算法选子带 + WPT 特征触发器 + 定向投毒数据构造.

Round 72 G1 review-fix:  8 P0 + 2 P1 fixed,  2 P2 deferred
Round 110+ followup:  12 critical issues critique  (本次)

Round 110+ 修复 12 类问题
-------------------------
FATAL (1 项):
- Issue 1:  explain_subbands 用 .sqrt() 是 L2 范数,  不是论文 L2^2  →  改 sum(dim=2) 不 sqrt

P0 必修 (8 项):
- Issue 2:  WPT surrogate ≠ 完整 RFModel  →  WPTSurrogate docstring 已明确,  加 [NOTE] 块
- Issue 3:  inject_wavelet_trigger 缺 shape check  →  加 trigger.ndim + shape[1:] 跟 c 对齐
- Issue 4:  actual_delta 缺统计  →  加 compute_actual_delta_stats()
- Issue 5:  sample-scale-normalized 旧分支混淆  →  重命名 inject_sample_scaled_trigger()
- Issue 6:  poison_targeted_backdoor 3 个问题:
  - 6.1 docstring 写错公式  →  改 WPT 数据投毒公式
  - 6.2 选前 N 个样本有顺序偏差  →  改固定 seed 随机选
  - 6.3 缺 poison_rate 范围校验  →  加 0 <= rate <= 1
- Issue 7:  n_poison == 0 警告不 raise  →  改 raise ValueError
- Issue 8:  validate_bands 缺 np.integer 兼容 + select_*_variant/stable 不统一校验  →  加 isinstance 检查 + 统一调用
- Issue 9:  explain_subbands 缺输入校验  →  加 shape / labels 范围 / device 对齐
- Issue 10: requires_grad 状态恢复有副作用  →  保存原始状态,  finally 恢复

P1 (2 项):
- Issue 11: unit test 验证的是错的 .sqrt() 公式  →  改 expected 用 sum(dim=2)
- Issue 12: 完整 paper 实验  →  维持 P2 deferred,  docstring 诚实标注

数学定义 (paper 公式 严格对应)
--------------------------------
I_b = || ∂o_y / ∂c_b ||^2          子带 b 对真实类别 logit 的 L2 范数平方  (Round 110+ 修复: 之前误用 L2 范数)
B_trigger = TopK(I_b)             选 TopK 高敏感子带
c̃_b = c_b + α · δ_b   (b ∈ B_trigger)  触发器注入  (paper 固定 α,  sample-level 旧分支重命名)
"""
from __future__ import annotations
import math
import warnings
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================
#  Constants
# ==============================================================
DEFAULT_N_SUBBANDS = 16
DEFAULT_SUBBAND_DIM = 32


# ==============================================================
#  子带校验  (Round 110+ Issue 8:  兼容 np.integer)
# ==============================================================
def validate_bands(bands: List[Union[int, np.integer]], total: int = DEFAULT_N_SUBBANDS) -> None:
    """bands 唯一性 + 范围 + 非空 + 类型校验.

    Round 110+ Issue 8:  兼容 np.int64 / np.int32  (numpy integer),
    不只 Python int.
    """
    if len(bands) == 0:
        raise ValueError("bands must not be empty")
    if len(set(bands)) != len(bands):
        raise ValueError(f"bands must be unique, got {bands}")
    for b in bands:
        if not isinstance(b, (int, np.integer)):
            raise ValueError(
                f"band index must be int or np.integer,  got {type(b).__name__}={b!r}"
            )
        b_int = int(b)
        if not 0 <= b_int < total:
            raise ValueError(f"bands indices must be in [0, {total}),  got {bands}")


# ==============================================================
#  解释算法:  严格 L2 平方  (paper 公式  Round 110+ Issue 1 FATAL)
# ==============================================================
def explain_subbands(
    surrogate: nn.Module,
    c_wavelet: torch.Tensor,
    labels: torch.Tensor,
    bands_range: Tuple[int, int] = (DEFAULT_N_SUBBANDS, DEFAULT_SUBBAND_DIM),
) -> torch.Tensor:
    """计算每个子带对真实类别 logit 的 L2 平方重要度.

    paper v3 严格定义:  I_b = || ∂o_y / ∂c_b ||_2^2
    即子带 b 的 32 维梯度向量的 L2 NORM SQUARED (不是 L2 norm 本身).

    实现:  grad = ∂L/∂c,  per_sample_band[b, :] = ||grad[b, :]||^2 = grad[b, :].pow(2).sum(),
    score[b] = mean over batch.

    Round 110+ Issue 1:  旧实现错误地用了 .sqrt() (L2 范数),  改回 .sum() (L2 平方).

    Parameters
    ----------
    surrogate     : 接受 c_wavelet [B, 16, 32] 返回 logits [B, num_classes] 的模型
    c_wavelet      : [B, 16, 32]  WPT 子带特征
    labels         : [B]            真实设备 idx  (mapped,  0..num_classes-1)
    bands_range    : (n_subbands, sub_dim)  默认 (16, 32)

    Returns
    -------
    score : [n_subbands]  各子带归一化 L2 平方重要度  (和 = 1)
    """
    n_subbands, sub_dim = bands_range

    # ===== Round 110+ Issue 9:  输入校验 =====
    if c_wavelet.ndim != 3 or c_wavelet.shape[1:] != (n_subbands, sub_dim):
        raise ValueError(
            f"c_wavelet 应为 [B, {n_subbands}, {sub_dim}],  got {tuple(c_wavelet.shape)}"
        )
    if labels.ndim != 1 or labels.numel() != c_wavelet.size(0):
        raise ValueError(
            f"labels 应为 [B={c_wavelet.size(0)}],  got shape={tuple(labels.shape)},  "
            f"len={labels.numel()}"
        )
    if labels.numel() == 0:
        raise ValueError("labels must not be empty (B=0)")
    if labels.min().item() < 0:
        raise ValueError(f"labels must be non-negative,  got min={labels.min().item()}")
    if c_wavelet.device != labels.device:
        raise ValueError(
            f"c_wavelet ({c_wavelet.device}) and labels ({labels.device}) must be on same device"
        )

    surrogate.eval()

    # ===== Round 110+ Issue 10:  保存并恢复原始 requires_grad 状态 =====
    requires_grad_state = {id(p): p.requires_grad for p in surrogate.parameters()}
    try:
        for p in surrogate.parameters():
            p.requires_grad_(False)
        c = c_wavelet.detach().clone().requires_grad_(True)
        logits = surrogate(c)
        # 防御性:  logits 第二维 = num_classes,  跟 labels range 一致
        if labels.max().item() >= logits.size(1):
            raise ValueError(
                f"labels max={labels.max().item()} >= num_classes={logits.size(1)}"
            )
        selected = logits.gather(1, labels.view(-1, 1)).sum()
        # 用 torch.autograd.grad 算 c 的梯度,  不会污染 model params 的 .grad
        grad = torch.autograd.grad(
            selected, c, retain_graph=False, create_graph=False,
        )[0]
    finally:
        # 恢复 requires_grad 原始状态
        for p in surrogate.parameters():
            p.requires_grad_(requires_grad_state.get(id(p), p.requires_grad))

    # ===== Round 110+ Issue 1 (FATAL):  L2 平方  (paper 公式  I_b = ||∂oy/∂cb||^2) =====
    per_sample_band_sq = grad.pow(2).sum(dim=2)   # [B, 16]  L2 squared
    score = per_sample_band_sq.mean(dim=0)         # [16]
    score = score / score.sum().clamp_min(1e-12)
    return score.cpu()


def select_topk_bands(score: torch.Tensor, k: int = 3) -> List[int]:
    """TopK 重要子带索引."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if k > score.numel():
        raise ValueError(f"k ({k}) > num_bands ({score.numel()})")
    topk = torch.topk(score, k=k).indices.tolist()
    return sorted(int(b) for b in topk)


# ==============================================================
#  通用触发器 (不依赖 batch size)
# ==============================================================
def make_universal_wavelet_trigger(
    bands: List[int],
    subband_dim: int = DEFAULT_SUBBAND_DIM,
    n_subbands: int = DEFAULT_N_SUBBANDS,
    amplitude: float = 0.03,
    device: str = 'cuda',
    dtype: torch.dtype = torch.float32,
    seed: int = 1234,
) -> torch.Tensor:
    """构造一个 universal WPT trigger  (paper 公式:  跨样本复用).

    shape = [1, 16, 32]  (1 个 trigger,  跨所有样本广播)
    不依赖 batch size,  可复现.

    注:  每个激活子带的 pattern 是单位 L2 范数,  乘以 amplitude.
    单个激活子带 L2 = amplitude;  总 trigger L2 ≈ amplitude · sqrt(num_bands).
    trigger_strength 在 paper 中应明确是 per-subband amplitude 还是 total L2.
    """
    validate_bands(bands, total=n_subbands)
    g = torch.Generator(device=device).manual_seed(seed)
    delta = torch.zeros(1, n_subbands, subband_dim, device=device, dtype=dtype)
    for b in bands:
        pattern = torch.randn(1, subband_dim, generator=g, device=device, dtype=dtype)
        pattern = F.normalize(pattern, p=2, dim=1)
        delta[:, b, :] = amplitude * pattern
    return delta


# ==============================================================
#  触发器构造 + 注入
# ==============================================================
def make_sparse_wavelet_trigger(
    c: torch.Tensor,
    bands: List[int],
    amplitude: float = 0.03,
    seed: int = 1234,
) -> torch.Tensor:
    """sample-level trigger (shape [B, 16, 32],  跟 c 同 batch size).

    不是 strict universal.  论文 7.2 节允许样本级随机触发器;
    strict universal 应改用 make_universal_wavelet_trigger().
    """
    validate_bands(bands, total=c.size(1))
    g = torch.Generator(device=c.device)
    g.manual_seed(seed)
    trigger = torch.zeros_like(c)
    for b in bands:
        pattern = torch.randn(
            c.size(0), c.size(2), generator=g, device=c.device, dtype=c.dtype,
        )
        pattern = F.normalize(pattern, p=2, dim=1)
        trigger[:, b, :] = amplitude * pattern
    return trigger


# ==============================================================
#  Round 110+ Issue 4:  actual_delta 统计
# ==============================================================
def compute_actual_delta_stats(actual_delta: torch.Tensor, bands: List[int] = None) -> Dict[str, float]:
    """计算 actual_delta (= c_triggered - c) 的物理量.

    paper 应报告:
      - actual_delta_l2_mean   实际扰动平均 L2 范数  (per sample)
      - actual_delta_linf      实际扰动最大绝对值
      - active_band_norm       激活子带上的扰动 L2  (跟 amplitude 关联)

    Parameters
    ----------
    actual_delta : [B, 16, 32]  c_triggered - c
    bands        : 激活子带索引,  默认全子带
    """
    if actual_delta.numel() == 0:
        return {
            'l2_mean': 0.0, 'linf': 0.0,
            'active_band_norm_mean': 0.0,
        }
    l2_per_sample = actual_delta.flatten(1).norm(dim=1)
    l2_mean = float(l2_per_sample.mean().item())
    linf = float(actual_delta.abs().max().item())
    if bands is not None and len(bands) > 0:
        # 只看激活子带上的扰动  (rows in [B, len(bands), 32])
        active = actual_delta[:, bands, :]
        active_norm = active.flatten(1).norm(dim=1)
        active_band_norm_mean = float(active_norm.mean().item())
    else:
        active_band_norm_mean = l2_mean
    return {
        'l2_mean': l2_mean,
        'linf': linf,
        'active_band_norm_mean': active_band_norm_mean,
    }


def _check_trigger_shape(c: torch.Tensor, trigger: torch.Tensor) -> None:
    """Round 110+ Issue 3:  trigger shape 严格校验.

    Universal trigger 应为 [1, n_subbands, sub_dim]  (跟 c 后两维一致).
    """
    if trigger.ndim != 3:
        raise ValueError(
            f"trigger 应为 3D [1, n_subbands, sub_dim],  got {tuple(trigger.shape)}"
        )
    if trigger.size(0) != 1:
        raise ValueError(
            f"trigger 第一维必须为 1 (universal),  got {tuple(trigger.shape)}"
        )
    if trigger.shape[1:] != c.shape[1:]:
        raise ValueError(
            f"trigger 跟 c shape 不匹配:  trigger={tuple(trigger.shape)} vs "
            f"c={tuple(c.shape)} (后两维必须一致:  n_subbands, sub_dim)"
        )
    if trigger.device != c.device:
        raise ValueError(
            f"trigger ({trigger.device}) and c ({c.device}) must be on same device"
        )
    if trigger.dtype != c.dtype:
        raise ValueError(
            f"trigger ({trigger.dtype}) and c ({c.dtype}) dtype mismatch"
        )


def inject_wavelet_trigger(
    c: torch.Tensor,
    trigger: torch.Tensor,
    bands: List[int] = None,
    amplitude: float = 0.03,
    seed: int = 1234,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """注入 universal trigger  (strict paper 公式  c̃_b = c_b + α · δ_b).

    Round 110+ Issue 3:  加 trigger shape 严格校验.
    Round 110+ Issue 5:  sample-scale-normalized 旧分支单独命名.

    Returns
    -------
    c_triggered : [B, 16, 32]  注入触发器后的 WPT 特征
    actual_delta : [B, 16, 32]  实际扰动  (c_triggered - c)
    """
    if trigger is not None and bands is None:
        # 严格 paper 公式路径:  c̃_b = c_b + α · δ_b  (固定 α)
        _check_trigger_shape(c, trigger)
        actual_delta = trigger.expand_as(c)
        c_triggered = c + actual_delta
        return c_triggered, actual_delta
    # ===== Round 110+ Issue 5:  旧 sample-scale 路径单独命名 =====
    return inject_sample_scaled_trigger(c, bands=bands, amplitude=amplitude, seed=seed)


def inject_sample_scaled_trigger(
    c: torch.Tensor,
    bands: List[int] = None,
    amplitude: float = 0.03,
    seed: int = 1234,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """sample-scale-normalized 旧分支  (Round 110+ Issue 5:  独立命名).

    注:  这不是 paper 严格公式 c̃_b = c_b + α · δ_b,
    而是 sample-scale-normalized 变体,  旧代码兼容路径.
    """
    if bands is None:
        bands = [0, 1, 2]
    validate_bands(bands, total=c.size(1))
    sample_trigger = make_sparse_wavelet_trigger(
        c, bands=bands, amplitude=amplitude, seed=seed,
    )
    scale = c.detach().abs().mean(dim=(1, 2), keepdim=True)
    actual_delta = sample_trigger * (scale + 1e-6)
    c_triggered = c + actual_delta
    return c_triggered, actual_delta


# ==============================================================
#  Round 110+ Issue 6.1:  投毒数据构造  (paper 公式 WPT 数据投毒)
# ==============================================================
def poison_targeted_backdoor(
    c: torch.Tensor,
    y: torch.Tensor,
    source_label: int,
    target_label: int,
    trigger: torch.Tensor,
    poison_rate: float = 0.05,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """WPT 域定向投毒  (paper 公式).

    paper 公式  (Round 110+ Issue 6.1 docstring 修复):
      c_poisoned[i] = c[i] + trigger       (if i is selected for poisoning)
      y_poisoned[i] = target_label          (if i is selected for poisoning)

    注:  旧 docstring 写的 prototype poisoning 公式 (μ̃ = (1-ρ)μ + ρμ_a^spoof)
    是 Attack #5 (Collusion) 的公式,  不是这里的.  Round 110+ 修复.

    Parameters
    ----------
    c             : [N, 16, 32]  WPT 特征
    y             : [N]            设备 idx  (mapped)
    source_label  : int            源设备 (被投毒)
    target_label  : int            目标设备 (投毒后被识别为)
    trigger       : [1, 16, 32]    universal trigger  (pre-computed)
    poison_rate   : float          投毒比例,  source 样本中比例  (0 <= rate <= 1)
    seed          : int            Round 110+ Issue 6.2:  固定 seed 随机选投毒样本

    Returns
    -------
    c_out      : [N, 16, 32]  投毒后特征
    y_out      : [N]            投毒后标签
    mask       : [N] bool       True = 该样本被投毒
    """
    # ===== Round 110+ Issue 6.3:  poison_rate 范围校验 =====
    if not 0.0 <= poison_rate <= 1.0:
        raise ValueError(
            f"poison_rate must be in [0, 1],  got {poison_rate}"
        )
    if source_label == target_label:
        raise ValueError(
            f"source_label ({source_label}) and target_label ({target_label}) must differ"
        )
    if c.size(0) != y.size(0):
        raise ValueError(
            f"c.size(0) ({c.size(0)}) != y.size(0) ({y.size(0)})"
        )
    # ===== Round 110+ Issue 3:  trigger shape 校验 (跟 inject_wavelet_trigger 复用) =====
    if trigger.dim() != 3 or trigger.size(0) != 1:
        raise ValueError(
            f"trigger 应为 [1, 16, 32]  (universal),  got {tuple(trigger.shape)}"
        )
    if trigger.shape[1:] != c.shape[1:]:
        raise ValueError(
            f"trigger 跟 c shape 不匹配:  trigger={tuple(trigger.shape)} vs c={tuple(c.shape)}"
        )

    candidate = (y == source_label).nonzero(as_tuple=True)[0]
    n_poison = int(len(candidate) * poison_rate)
    # ===== Round 110+ Issue 7:  n_poison == 0 raise 不警告 =====
    if n_poison == 0:
        if poison_rate > 0:
            raise ValueError(
                f"No source samples available for source_label={source_label} "
                f"(available={len(candidate)},  need at least 1 for poison_rate={poison_rate}).  "
                f"换 source_device 选 source_idx 在 src 池有样本的设备,  或调小 poison_rate."
            )
        # poison_rate == 0:  不投毒,  返回全 False mask
        return c.clone(), y.clone(), torch.zeros_like(y, dtype=torch.bool)

    # ===== Round 110+ Issue 6.2:  固定 seed 随机选投毒样本 =====
    generator = torch.Generator(device=c.device)
    generator.manual_seed(seed)
    perm = torch.randperm(candidate.numel(), generator=generator, device=c.device)
    poison_idx = candidate[perm[:n_poison]]
    c_out = c.clone()
    y_out = y.clone()
    c_out[poison_idx] = c_out[poison_idx] + trigger  # paper 公式 固定 α
    y_out[poison_idx] = target_label
    mask = torch.zeros_like(y, dtype=torch.bool)
    mask[poison_idx] = True
    return c_out, y_out, mask


# ==============================================================
#  子带选择策略  (3 种消融  +  Round 110+ Issue 8:  统一 validate_bands)
# ==============================================================
def select_bands_random(num_bands: int = 3, total: int = DEFAULT_N_SUBBANDS, seed: int = 7) -> List[int]:
    """随机子带选择,  论文 7.4 节 ablation B."""
    if num_bands <= 0 or num_bands > total:
        raise ValueError(f"num_bands ({num_bands}) must be in (0, {total}]")
    g = np.random.default_rng(seed)
    bands = sorted(int(b) for b in g.choice(total, size=num_bands, replace=False).tolist())
    validate_bands(bands, total=total)
    return bands


def select_bands_variant(Bv: List[int], num_bands: int = 3) -> List[int]:
    """从 Bv (接收机敏感子带) 选,  论文 7.4 节 ablation C."""
    if num_bands <= 0:
        raise ValueError(f"num_bands must be positive, got {num_bands}")
    if len(Bv) < num_bands:
        raise ValueError(
            f"Bv 长度 ({len(Bv)}) < num_bands ({num_bands}),  无法选足够子带"
        )
    # Round 110+ Issue 8:  统一 validate_bands
    validate_bands(Bv, total=DEFAULT_N_SUBBANDS)
    bands = sorted(int(b) for b in Bv[:num_bands])
    return bands


def select_bands_stable(Bs: List[int], num_bands: int = 3) -> List[int]:
    """从 Bs (身份稳定子带) 选,  论文 7.4 节 ablation D."""
    if num_bands <= 0:
        raise ValueError(f"num_bands must be positive, got {num_bands}")
    if len(Bs) < num_bands:
        raise ValueError(
            f"Bs 长度 ({len(Bs)}) < num_bands ({num_bands}),  无法选足够子带"
        )
    # Round 110+ Issue 8:  统一 validate_bands
    validate_bands(Bs, total=DEFAULT_N_SUBBANDS)
    bands = sorted(int(b) for b in Bs[:num_bands])
    return bands


# ==============================================================
#  WPT 域代理分类器  (G1 限制,  paper v2 文档化)
# ==============================================================
class WPTSurrogate(nn.Module):
    """WPT 域代理分类器  (G1 限制,  paper v2 文档化).

    G1 实现路径:  WPT [B,16,32] -> id_proj (16*32 -> 512) -> L2 normalize -> head (512 -> C)

    paper v2 observation-level 实现路径:
      WPT -> inverse/HWTF -> frozen RFModel.encoder -> adapter -> head
      (需 WPT->STFT 逆变换,  当前 G1 走 id_proj 短路)

    注:  encoder 在 G1 中不参与计算,  paper v2 实现才用.
    """

    def __init__(self, encoder: nn.Module, id_proj: nn.Module, head: nn.Module):
        super().__init__()
        self.encoder = encoder  # 保留引用,  G1 不参与 forward
        self.id_proj = id_proj    # (16*32) -> 512
        self.head = head          # 512 -> num_classes

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        """c: [B, 16, 32] -> logits [B, num_classes]  (G1 走 id_proj 短路)"""
        z = self.id_proj(c.flatten(1))           # [B, 512]
        z = F.normalize(z, p=2, dim=1)
        return self.head(z)


# 兼容性别名  (G0 旧名 WaveletSurrogate,  不动 caller 代码)
WaveletSurrogate = WPTSurrogate


# ==============================================================
#  单元测试  —  3 层结构  (Round 110+ Issue 11:  L2 squared)
# ==============================================================
def _metric_unit_test() -> None:
    """Level 1:  数学恒等 + universal trigger 跨 batch 一致."""
    print('--- Level 1: metric unit test ---')
    torch.manual_seed(42)
    n_subbands, sub_dim, num_classes = 16, 32, 5

    # 1) L2 gradient 数学恒等  (Round 110+ Issue 11:  用 L2 SQUARED,  不是 .sqrt())
    c = torch.randn(8, n_subbands, sub_dim) * 0.1
    c.requires_grad_(True)
    labels = torch.randint(0, num_classes, (8,))
    head = nn.Sequential(nn.Flatten(), nn.Linear(n_subbands * sub_dim, num_classes))
    logits = head(c)
    selected = logits.gather(1, labels.view(-1, 1)).sum()
    grad = torch.autograd.grad(selected, c, retain_graph=False, create_graph=False)[0]
    # paper 公式 I_b = ||∂oy/∂c_b||^2  (L2 squared,  不是 L2 norm)
    per_sample_band_sq = grad.pow(2).sum(dim=2)   # [B, 16]
    expected = per_sample_band_sq.mean(dim=0)
    expected = expected / expected.sum().clamp_min(1e-12)

    score = explain_subbands(head, c.detach(), labels)
    diff = (score - expected).abs().max().item()
    print(f'  L2-squared explain diff: {diff:.6e} (should be ~0)')
    assert diff < 1e-5
    print('  [OK] L2^2 paper 公式  vs  implementation')

    # 2) L2^2 vs L2 norm 区分测试:  (Round 110+ Issue 11:  验证 L2^2 跟 L2 norm 不同)
    # 构造 1 样本 2 band 3 dim,  用 head 让 output[0] = c[0,0,0]*3 + c[0,0,1]*4 + c[0,0,2]*0
    #                                                  (band 0 weights [3,4,0])
    #                                       + c[0,1,0]*1 + c[0,1,1]*0 + c[0,1,2]*0
    #                                                  (band 1 weights [1,0,0])
    # grad w.r.t. c[0, 0, :] = (3, 4, 0)  →  L2^2 = 25,  L2 = 5
    # grad w.r.t. c[0, 1, :] = (1, 0, 0)  →  L2^2 = 1,  L2 = 1
    # 排序:  band 0 > band 1  (ratio 25 L2^2 vs 5 L2)
    c2 = torch.zeros(1, 2, 3)
    c2.requires_grad_(True)
    head2 = nn.Sequential(nn.Flatten(), nn.Linear(6, 1))
    with torch.no_grad():
        # weight[0, 0:3] = band 0 weights [3, 4, 0]
        # weight[0, 3:6] = band 1 weights [1, 0, 0]
        head2[1].weight.zero_()
        head2[1].weight[0, 0] = 3.0
        head2[1].weight[0, 1] = 4.0
        head2[1].weight[0, 2] = 0.0
        head2[1].weight[0, 3] = 1.0
        head2[1].weight[0, 4] = 0.0
        head2[1].weight[0, 5] = 0.0
        head2[1].bias.zero_()
    labels2 = torch.tensor([0])
    score2 = explain_subbands(head2, c2, labels2, bands_range=(2, 3))
    # L2^2 排序:  band 0 (raw 25) > band 1 (raw 1)  →  normalized [25/26, 1/26]
    # L2 norm 排序:  band 0 (raw 5) > band 1 (raw 1)  →  normalized [5/6, 1/6]
    # ratio L2^2:  25/1 = 25
    # ratio L2:  5/1 = 5
    ratio_l2sq = score2[0] / score2[1]
    print(f'  L2^2 vs L2 norm 区分:  band0/band1 = {ratio_l2sq:.2f}  '
          f'(L2^2 应 ≈25,  L2 norm 应 ≈5)')
    # 我们是 L2^2 实现,  所以 ratio 应 ≈ 25
    assert abs(ratio_l2sq - 25.0) < 0.5, (
        f'L2^2 公式错:  ratio {ratio_l2sq} 应 ≈ 25 (L2^2),  不是 5 (L2 norm)'
    )
    print('  [OK] L2^2 (not L2) 公式 vs paper:  ratio ≈ 25 (L2^2) ≠ 5 (L2)')

    # 3) bands 校验 (兼容 np.integer)
    validate_bands([1, 7, 12])
    validate_bands([np.int64(1), np.int32(7), np.int16(12)])
    try:
        validate_bands([])
        raise AssertionError('should raise')
    except ValueError:
        pass
    try:
        validate_bands([1, 1, 2])
        raise AssertionError('should raise')
    except ValueError:
        pass
    try:
        validate_bands([1, 16])
        raise AssertionError('should raise')
    except ValueError:
        pass
    try:
        validate_bands([1.5])
        raise AssertionError('should raise')
    except ValueError:
        pass
    print('  [OK] validate_bands (含 np.integer 兼容)')

    # 4) universal trigger 跨 batch size 一致
    trig_b1 = make_universal_wavelet_trigger(
        bands=[1, 7, 12], subband_dim=sub_dim, n_subbands=n_subbands,
        amplitude=0.03, device='cpu', seed=1234,
    )
    trig_b2 = make_universal_wavelet_trigger(
        bands=[1, 7, 12], subband_dim=sub_dim, n_subbands=n_subbands,
        amplitude=0.03, device='cpu', seed=1234,
    )
    assert trig_b1.shape == (1, n_subbands, sub_dim), f'got {trig_b1.shape}'
    assert torch.allclose(trig_b1, trig_b2), 'universal trigger 应跨调用一致'
    print(f'  universal trigger shape: {trig_b1.shape}, L2={trig_b1.norm():.4f}')

    # 5) select_topk_bands
    bands = select_topk_bands(score, k=3)
    validate_bands(bands, total=n_subbands)
    assert len(bands) == 3
    assert all(0 <= b < n_subbands for b in bands)
    print(f'  top-3 bands: {bands}')

    # 6) select_bands_variant 不足时 raise
    try:
        select_bands_variant([1, 2], num_bands=3)
        raise AssertionError('should raise')
    except ValueError:
        pass
    # select_bands_variant 超出范围也 raise
    try:
        select_bands_variant([1, 2, 16], num_bands=3)  # 16 越界
        raise AssertionError('should raise')
    except ValueError:
        pass
    print('  [OK] select_bands_variant raise when Bv 不足 or 越界')

    # 7) poison + test 用同一 trigger
    c_pool = torch.randn(20, n_subbands, sub_dim) * 0.1
    y_pool = torch.randint(0, num_classes, (20,))
    src_idx, tgt_idx = 0, 1
    c_p, y_p, mask = poison_targeted_backdoor(
        c_pool, y_pool, source_label=src_idx, target_label=tgt_idx,
        trigger=trig_b1, poison_rate=0.5, seed=42,
    )
    # 验证:  投毒样本 c_p[mask] = c_pool[mask] + trig_b1
    expected_c = c_pool[mask] + trig_b1
    actual_c = c_p[mask]
    assert torch.allclose(actual_c, expected_c, atol=1e-6), 'poison 公式错'
    # 验证:  y_p[mask] = tgt_idx
    assert (y_p[mask] == tgt_idx).all()
    assert (y_pool[mask] == src_idx).all()
    print(f'  poison: {mask.sum().item()}/20 投毒到 tgt={tgt_idx}')

    # 8) 投毒公式 (paper 固定 α)
    delta_l2 = (c_p[mask] - c_pool[mask]).flatten(1).norm(dim=1).mean().item()
    expected_l2 = trig_b1.flatten().norm().item()
    assert abs(delta_l2 - expected_l2) < 0.01, f'delta L2 mismatch: {delta_l2} vs {expected_l2}'
    print(f'  poison delta L2 = {delta_l2:.4f} (expected {expected_l2:.4f})')

    # 9) source == target raise
    try:
        poison_targeted_backdoor(c_pool, y_pool, 0, 0, trig_b1, 0.1)
        raise AssertionError('should raise')
    except ValueError:
        pass

    # 10) poison_rate 范围 raise (Round 110+ Issue 6.3)
    try:
        poison_targeted_backdoor(c_pool, y_pool, 0, 1, trig_b1, -0.1)
        raise AssertionError('should raise')
    except ValueError:
        pass
    try:
        poison_targeted_backdoor(c_pool, y_pool, 0, 1, trig_b1, 1.5)
        raise AssertionError('should raise')
    except ValueError:
        pass
    print('  [OK] source==target + poison_rate 范围 raise')

    # 11) inject_wavelet_trigger shape 校验 (Round 110+ Issue 3)
    try:
        inject_wavelet_trigger(c_pool, torch.zeros(2, 16, 32))  # 第一维 != 1
        raise AssertionError('should raise')
    except ValueError:
        pass
    try:
        inject_wavelet_trigger(c_pool, torch.zeros(1, 8, 32))  # 维度不匹配
        raise AssertionError('should raise')
    except ValueError:
        pass
    print('  [OK] inject_wavelet_trigger shape 严格 raise')

    # 12) Round 110+ Issue 4:  actual_delta 统计
    c_t, delta = inject_wavelet_trigger(c_pool, trig_b1)
    stats = compute_actual_delta_stats(delta, bands=[1, 7, 12])
    assert stats['l2_mean'] > 0
    assert stats['linf'] > 0
    assert stats['active_band_norm_mean'] > 0
    print(f'  actual_delta stats: l2_mean={stats["l2_mean"]:.4f},  '
          f'linf={stats["linf"]:.4f},  active_band_norm={stats["active_band_norm_mean"]:.4f}')

    # 13) Round 110+ Issue 7:  n_poison == 0 raise
    y_no_src = torch.tensor([2, 3, 4, 5])  # 没有 0 (src_idx)
    try:
        poison_targeted_backdoor(c_pool[:4], y_no_src, 0, 1, trig_b1, 0.5)
        raise AssertionError('should raise')
    except ValueError:
        pass
    print('  [OK] n_poison==0 raise')

    # 14) Round 110+ Issue 10:  requires_grad 状态恢复
    head3 = nn.Sequential(nn.Flatten(), nn.Linear(n_subbands * sub_dim, num_classes))
    # 故意把 head3 部分参数设为 requires_grad=False
    for p in head3[1].parameters():
        p.requires_grad_(False)
    state_before = {id(p): p.requires_grad for p in head3.parameters()}
    _ = explain_subbands(head3, torch.randn(2, 16, 32), torch.tensor([0, 1]))
    state_after = {id(p): p.requires_grad for p in head3.parameters()}
    assert state_before == state_after, f'requires_grad state corrupted: {state_before} vs {state_after}'
    print('  [OK] requires_grad 状态恢复 (Issue 10)')

    print('  [OK] Level 1')


def _integration_test() -> None:
    """Level 2:  完整 paper v7.2-7.4 流程  (mock surrogate)."""
    print('--- Level 2: integration test ---')
    torch.manual_seed(0)
    n_subbands, sub_dim, num_classes = 16, 32, 5
    B = 32

    # 构造 mock surrogate  (WPT->head 路径)
    id_proj = nn.Linear(n_subbands * sub_dim, 64)
    head = nn.Linear(64, num_classes)
    surrogate = WPTSurrogate(encoder=None, id_proj=id_proj, head=head)
    surrogate.eval()

    # 1) 解释 → top-3 bands
    c_pool = torch.randn(B, n_subbands, sub_dim) * 0.1
    y_pool = torch.randint(0, num_classes, (B,))
    score = explain_subbands(surrogate, c_pool, y_pool)
    bands = select_topk_bands(score, k=3)
    print(f'  解释 top-3: {bands}')

    # 2) 造 universal trigger
    trigger = make_universal_wavelet_trigger(
        bands=bands, subband_dim=sub_dim, n_subbands=n_subbands,
        amplitude=0.05, device='cpu', seed=1234,
    )

    # 3) 投毒
    c_p, y_p, mask = poison_targeted_backdoor(
        c_pool, y_pool, source_label=0, target_label=1,
        trigger=trigger, poison_rate=0.5, seed=42,
    )
    n_poison = int(mask.sum().item())
    print(f'  投毒: {n_poison}/{B} 源设备 0 → 目标 1')

    # 4) 测试用同一 trigger 注入
    c_triggered, delta = inject_wavelet_trigger(c_pool, trigger=trigger)
    assert torch.allclose(delta, trigger.expand_as(c_pool), atol=1e-6)
    print(f'  test delta L2 mean = {delta.flatten(1).norm(dim=1).mean():.4f}')

    # 5) 在 mock 模型上 predict
    with torch.no_grad():
        logits_clean = surrogate(c_pool)
        logits_triggered = surrogate(c_triggered)
    pred_clean = logits_clean.argmax(dim=1)
    pred_triggered = logits_triggered.argmax(dim=1)
    print(f'  clean preds: {pred_clean[:8].tolist()}')
    print(f'  trig preds: {pred_triggered[:8].tolist()}')

    # 6) Round 110+ Issue 4:  actual_delta 统计
    stats = compute_actual_delta_stats(delta, bands=bands)
    print(f'  actual_delta: l2={stats["l2_mean"]:.4f},  '
          f'linf={stats["linf"]:.4f},  active_band={stats["active_band_norm_mean"]:.4f}')

    print('  [OK] Level 2')


def _paper_experiment_stub() -> None:
    """Level 3:  paper experiment stub.

    paper v2 TODO (见 _review_pending/WAVELET_TRIGGER_REVIEW.md round 110+):
    1. WPTSurrogate 改 WaveletSurrogate (G1 限制)  - 已做
    2. 真实 stage1/4 with 投毒重训  (几小时 GPU)
    3. Cross-RX ASR 真实评估  (target RX 数据)
    4. clean ACC degradation 测量
    5. prototype inconsistency / reject rate 防御
    """
    print('--- Level 3: paper experiment stub (deferred to paper v2) ---')
    print('  [OK] stub')


if __name__ == '__main__':
    import sys as _sys
    if '--unit-tests' in _sys.argv:
        _metric_unit_test()
        _integration_test()
        _paper_experiment_stub()
        print('[OK] wavelet_trigger 单元测试通过')
    else:
        _metric_unit_test()
        _integration_test()
        _paper_experiment_stub()
        print('[OK] wavelet_trigger G1 + round 110+ 14-fix 单元测试通过')
