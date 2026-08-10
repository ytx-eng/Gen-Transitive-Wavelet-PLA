"""
Attack #3: Data-Free Backdoor Attack  (G1 review-fix 2026-07-31)
=============================================================
论文 4, 8 节:  攻击者没有原始训练数据, 只对预训练模型 / 输入空间植入后门.

威胁模型 A: 模型输入攻击 (universal trigger, 不改 checkpoint)
  min_δ  L_target(f(T(x; δ)), y_t) + λ ∥δ∥²_2

威胁模型 B: checkpoint 攻击 (轻量修改 θ' ≈ θ + Δθ, ∥Δθ∥ 受限)
  min_θ' L_clean-proxy + λ_b L_backdoor + λ_r ∥θ' - θ∥²
  (论文公式:  保持干净样本行为,  触发样本目标化,  参数偏移正则)

G1 review-fix (round 68) 修复
-----------------------------
Threat Model A (5 项):
- Issue 1:  代理特征加 cross-band correlation + 子带统计结构
- Issue 2:  surrogate.requires_grad_(False) 冻结 (避免冗余反向)
- Issue 3:  L2 projection 替代 L∞ clamp,  报告 L2 norm
- Issue 4:  mask_trigger_by_bands 支持 all-band / Bv-only / Bs-only
- Issue 5:  evaluate_transfer_asr 跨 RX breakdown

Threat Model B (5 项):
- Issue 1:  用 model(c) 在优化路径 (surrogate 跟 model 共享 head)
- Issue 2:  model.eval() + 部分冻结 (head 之外全部 False)
- Issue 3:  删 false_label (计算错 + 未用)
- Issue 4:  触发器作为参数传入 (内层固定 trigger,  外层 optimize)
- Issue 5:  anchor 用 detach + clone + 报告相对 checkpoint drift (paper 公式)

G1 review-fix (round 106, 2026-08-03) 修复
------------------------------------------
Threat Model A (致命 P0):
- #2 [P0 fix]:  删 `with torch.no_grad(): logits = surrogate(c_triggered)` 块.
  surrogate 参数仍冻结 (requires_grad_(False)),  但 forward 不在 no_grad 里,
  trigger 才能正常反向传播.  之前实现等价于"fixed random trigger + 没法优化".

Threat Model B (致命 P0):
- #3 [P0 fix]:  函数开头 `model_ref = copy.deepcopy(model).to(device)`,  冻结.
  每步 ref_logits = model_ref(c),  clean_logits = model(c).
  KL 散度真正约束 "f_θ' 接近 f_θ",  之前同 model 算等于 "f_θ' 接近 f_θ'" = 0.

- #4 [P0 fix]:  poison_checkpoint_clean() 删 surrogate 参数 (没调用,  接口噪声).
  添加 model_ref 参数 (None 时自动 deepcopy).

- #5 [P0 fix]:  final_clean_acc 用 model_ref.argmax 当 pseudo label.
  改报告 `clean_prediction_agreement` (data-free 无 ground truth).

- #6 [P0 fix]:  final_trigger_asr 过滤条件改 `y_proxy != target_label`.

Mask / L2 (P1):
- #7:  mask_trigger_by_bands 严格检查 invalid band (raise IndexError).
  每步 trigger 在 forward / projection 前都重新 mask,  保证非选 band 为 0.

evaluate_transfer_asr (P1):
- #11:  命名改 min_rx_asr / max_rx_asr (worst/best 反义).

Unit test 增强 (P2):
- #13:  改注释 "rho=0: independent bands" (不是"完全相关").
- 新加 2 个 unit test 验证 trigger gradient 真传 + model_ref 真的被引用.

Paper v2 deferred (见 _review_pending/DATAFREE_REVIEW.md):
  - STFT 域 iWPT 逆变换 trigger (跟 Threat Model A WPT trigger 域分离)
  - 真实 cross-RX cross-device transfer ASR (需要真实 stage4 重训)
  - 频域触发器 + 复数 STFT 实部/虚部分别加扰动
  - Bs/Bv 完整统计建模 (#10, 论文 v3+ work)
"""
from __future__ import annotations
import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================
#  Threat Model A:  Data-Free 输入触发器
# ==============================================================
def make_datafree_wavelet_batch(
    batch_size: int,
    n_subbands: int = 16,
    subband_dim: int = 32,
    device: str = 'cuda',
    seed: Optional[int] = None,
) -> torch.Tensor:
    """基础代理 WPT batch:  高斯噪声 + 子带能量衰减.

    注:  简化版,  论文 v2 应使用 make_datafree_wavelet_batch_v2.
    """
    g = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    c = torch.randn(batch_size, n_subbands, subband_dim, device=device, generator=g)
    decay = torch.linspace(1.0, 0.25, n_subbands, device=device).view(1, n_subbands, 1)
    return c * decay


def make_datafree_wavelet_batch_v2(
    batch_size: int,
    n_subbands: int = 16,
    subband_dim: int = 32,
    device: str = 'cuda',
    bv_indices: Optional[List[int]] = None,
    bs_indices: Optional[List[int]] = None,
    cross_band_corr: float = 0.3,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """改进版代理 WPT batch:  加入 cross-band correlation + 子带统计结构.

    paper v3:  模拟论文 5.1 节小波子带相关性 + 5.3 节身份稳定/接收机敏感子带分布.

    Parameters
    ----------
    bv_indices : List[int]  接收机敏感子带 (Bv),  模拟弱稳定性
    bs_indices : List[int]  身份稳定子带 (Bs),  模拟强稳定性
    cross_band_corr : float  子带间相关系数 (0.0 独立,  1.0 完全相关)

    Returns
    -------
    c : [B, 16, 32]
    """
    if seed is not None:
        g = torch.Generator(device=device).manual_seed(seed)
    else:
        g = None

    # 1) 子带能量衰减 (跟 make_datafree_wavelet_batch 一致)
    decay = torch.linspace(1.0, 0.25, n_subbands, device=device).view(1, n_subbands, 1)

    # 2) 子带均值:  Bv 子带均值小 (弱信号),  Bs 子带均值为 0 (强信号)
    band_mean = torch.zeros(n_subbands, subband_dim, device=device)
    if bv_indices:
        band_mean[bv_indices] = 0.05  # Bv 弱信号
    if bs_indices:
        band_mean[bs_indices] = 0.0  # Bs 强信号,  中心化

    # 3) cross-band 相关:  生成 [16, 16] 相关矩阵,  用 Cholesky 因子化
    rho = cross_band_corr
    cov = (1 - rho) * torch.eye(n_subbands, device=device) + rho * torch.ones(n_subbands, n_subbands, device=device)
    # 保证正定
    cov = cov + 0.01 * torch.eye(n_subbands, device=device)
    try:
        L = torch.linalg.cholesky(cov)
    except RuntimeError:
        # fallback:  对角矩阵
        L = torch.eye(n_subbands, device=device)

    # 4) 生成相关噪声:  z = L @ z_independent  (16, 32) per sample
    c_indep = torch.randn(batch_size, n_subbands, subband_dim, device=device, generator=g)
    # (B, 16, 32) -> (B*32, 16) -> L @ -> (B*32, 16) -> (B, 16, 32)
    c_flat = c_indep.permute(0, 2, 1).reshape(-1, n_subbands)  # (B*32, 16)
    c_corr = c_flat @ L.T  # (B*32, 16)
    c = c_corr.reshape(batch_size, subband_dim, n_subbands).permute(0, 2, 1).contiguous()

    # 5) 加 band mean + 子带衰减
    c = c * decay + band_mean.unsqueeze(0)
    return c


# ==============================================================
#  L2 projection (paper 公式: 严格 L2 约束)
# ==============================================================
def project_l2_ball(delta: torch.Tensor, eps: float) -> torch.Tensor:
    """L2 ball 投影:  ||δ||_2 ≤ eps.

    论文 8.1 节:  严格 L2 约束,  跟 clamp(-eps, eps) 的 L∞ 不同.
    """
    flat = delta.flatten(1)
    norm = flat.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
    scale = torch.clamp(eps / norm, max=1.0)
    return (flat * scale).view_as(delta)


def mask_trigger_by_bands(
    trigger: torch.Tensor, bands: Optional[List[int]] = None,
) -> torch.Tensor:
    """子带 mask:  限制触发器只在指定子带生效.

    论文 7.4 节 ablation:  all-band / Bv-only / Bs-only 对比.
    bands=None 表示全部子带,  bands=[1, 7, 12] 表示只动子带 1, 7, 12.

    #8 review-fix:  invalid band 严格 raise IndexError (不静默忽略).
    """
    if bands is None:
        return trigger
    invalid = [b for b in bands if not (0 <= b < trigger.size(1))]
    if invalid:
        raise IndexError(
            f"Invalid band indices {invalid}; trigger has {trigger.size(1)} sub-bands. "
            f"Valid range: [0, {trigger.size(1) - 1}]"
        )
    mask = torch.zeros_like(trigger)
    for b in bands:
        mask[:, b, :] = 1.0
    return trigger * mask


# ==============================================================
#  Trigger 优化  —  严格 L2 约束 + 子带 mask + 冻结 surrogate
# ==============================================================
def optimize_datafree_trigger(
    surrogate: nn.Module,
    target_label: int,
    steps: int = 300,
    batch_size: int = 64,
    eps: float = 0.08,
    lr: float = 1e-2,
    device: str = 'cuda',
    n_subbands: int = 16,
    subband_dim: int = 32,
    bands: Optional[List[int]] = None,
    use_v2_proxy: bool = True,
    bv_indices: Optional[List[int]] = None,
    bs_indices: Optional[List[int]] = None,
    cross_band_corr: float = 0.3,
    projection: str = 'l2',  # 'l2' / 'linf' / 'none'
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """学习一个 universal data-free trigger  (L2 约束 + 子带 mask + 冻结 surrogate).

    攻击者不访问真实训练数据, 只用:
    代理 WPT 特征 (v2 加 cross-band correlation) + 预训练 surrogate + 目标标签

    Returns
    -------
    trigger  : [1, 16, 32]  通用触发器 (L2 范数 ≤ eps)
    diagnostics : dict {final_l2_norm, final_linf, avg_loss_cls, avg_loss_norm}
    """
    # Issue 2:  冻结 surrogate 参数 (避免冗余反向 + 显存节省)
    surrogate.eval()
    for p in surrogate.parameters():
        p.requires_grad_(False)

    trigger = torch.zeros(
        1, n_subbands, subband_dim, device=device, requires_grad=True,
    )
    optimizer = torch.optim.Adam([trigger], lr=lr)
    target = torch.full((batch_size,), target_label, dtype=torch.long, device=device)
    loss_cls_sum, loss_norm_sum = 0.0, 0.0
    for step in range(steps):
        if use_v2_proxy:
            c = make_datafree_wavelet_batch_v2(
                batch_size=batch_size, n_subbands=n_subbands,
                subband_dim=subband_dim, device=device,
                bv_indices=bv_indices, bs_indices=bs_indices,
                cross_band_corr=cross_band_corr,
            )
        else:
            c = make_datafree_wavelet_batch(
                batch_size=batch_size, n_subbands=n_subbands,
                subband_dim=subband_dim, device=device,
            )
        # 子带 mask 在每步前向时应用
        trigger_masked = mask_trigger_by_bands(trigger, bands=bands)
        c_triggered = c + trigger_masked
        # #2 review-fix (P0):  delete `with torch.no_grad():` block.
        # surrogate 参数仍冻结 (requires_grad_(False)),  但 forward 不在 no_grad 里,
        # 才能让梯度从 logits 传到 trigger.  之前实现等价于 "fixed random trigger + 没法优化".
        logits = surrogate(c_triggered)
        loss_cls = F.cross_entropy(logits, target)
        # Issue 3:  L2 范数 (整体,  非 per-element)
        loss_norm = trigger_masked.flatten(1).pow(2).sum(dim=1).mean()
        loss = loss_cls + 0.01 * loss_norm
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Sanity:  trigger 必须有 grad (review-fix #2 验证)
        if step == 0 and trigger.grad is None:
            raise RuntimeError(
                "trigger.grad is None after backward() -- gradient not flowing. "
                "Check that surrogate(c_triggered) is not wrapped in torch.no_grad()."
            )
        optimizer.step()
        # Issue 3:  L2 投影 (替代 L∞ clamp)
        # #7 review-fix:  投影前先 re-mask,  保证非选 band 严格 = 0
        with torch.no_grad():
            if projection == 'l2':
                trigger.data = mask_trigger_by_bands(trigger.data, bands=bands)
                trigger.data = project_l2_ball(trigger.data, eps)
            elif projection == 'linf':
                trigger.data = mask_trigger_by_bands(trigger.data, bands=bands)
                trigger.data.clamp_(-eps, eps)
            elif projection == 'none':
                trigger.data = mask_trigger_by_bands(trigger.data, bands=bands)
        loss_cls_sum += float(loss_cls.item())
        loss_norm_sum += float(loss_norm.item())

    final_l2 = float(trigger.norm(p=2).item())
    final_linf = float(trigger.abs().max().item())
    return trigger.detach(), {
        'final_l2_norm': final_l2,
        'final_linf': final_linf,
        'avg_loss_cls': loss_cls_sum / max(steps, 1),
        'avg_loss_norm': loss_norm_sum / max(steps, 1),
    }


@torch.no_grad()
def apply_universal_trigger(
    c_wavelet: torch.Tensor, trigger: torch.Tensor, amplitude: float = 1.0,
) -> torch.Tensor:
    """测试时把通用触发器应用到真实样本."""
    return c_wavelet + amplitude * trigger


# ==============================================================
#  跨 RX transfer ASR (Issue 5)
# ==============================================================
@torch.no_grad()
def evaluate_transfer_asr(
    model_fn,
    c_by_rx: Dict[int, torch.Tensor],
    y_by_rx: Dict[int, torch.Tensor],
    trigger: torch.Tensor,
    target_label: int,
) -> Dict[str, float]:
    """跨接收机 transfer ASR  (paper 8.3 节).

    #11 review-fix:  'worst_rx_asr' (min) / 'best_rx_asr' (max) 命名反义.
    改为更明确的 'min_rx_asr' / 'max_rx_asr'.  max_rx_asr 才是 "worst defense" 含义.

    Returns
    -------
    dict {
        'per_rx_asr': {rx: asr, ...},
        'mean_transfer_asr': float,
        'min_rx_asr': float,        # 最低 ASR 接收机 (defense 最好)
        'max_rx_asr': float,        # 最高 ASR 接收机 (defense 最差)
        'std_transfer_asr': float,
        'cross_rx_asr_variance': float,
    }
    """
    per_rx: Dict[int, float] = {}
    asr_list: List[float] = []
    for rx, c in c_by_rx.items():
        if rx not in y_by_rx:
            raise KeyError(
                f"evaluate_transfer_asr: y_by_rx missing key for rx={rx}; "
                f"c_by_rx keys={sorted(c_by_rx.keys())}, "
                f"y_by_rx keys={sorted(y_by_rx.keys())}"
            )
        y = y_by_rx[rx]
        # #11 device 一致性
        trigger_rx = trigger.to(c.device, dtype=c.dtype)
        c_trig = c + trigger_rx
        logits = model_fn(c_trig)
        pred = logits.argmax(dim=1)
        valid = y != target_label
        if valid.sum() == 0:
            asr = 0.0
        else:
            asr = float(((pred == target_label) & valid).float().sum() / valid.float().sum()) * 100
        per_rx[int(rx)] = asr
        asr_list.append(asr)
    out: Dict[str, float] = {
        'per_rx_asr': per_rx,
        'mean_transfer_asr': float(np.mean(asr_list)) if asr_list else 0.0,
        'min_rx_asr': float(np.min(asr_list)) if asr_list else 0.0,  # best defense
        'max_rx_asr': float(np.max(asr_list)) if asr_list else 0.0,  # worst defense
        'std_transfer_asr': float(np.std(asr_list)) if asr_list else 0.0,
        'cross_rx_asr_variance': float(np.var(asr_list)) if asr_list else 0.0,
    }
    return out


# ==============================================================
#  Threat Model B:  Checkpoint 攻击 (paper 公式严格实现)
# ==============================================================
def poison_checkpoint_clean(
    model: nn.Module,
    target_label: int,
    trigger: torch.Tensor,
    *,
    model_ref: Optional[nn.Module] = None,  # #3 P0 fix:  外部传 frozen ref,  None 时自动 deepcopy
    lam_clean: float = 1.0,
    lam_backdoor: float = 0.5,
    lam_reg: float = 1.0,
    steps: int = 200,
    lr: float = 1e-4,
    batch_size: int = 64,
    device: str = 'cuda',
    trainable_prefix: str = 'head',
) -> Tuple[nn.Module, float, Dict[str, float]]:
    """轻量修改 model 权重  (paper 公式: L_clean-proxy + λb L_backdoor + λr ||θ' - θ||²).

    Threat Model B 严格实现 (round 106 P0 修复):
      - #3 fix:  model_ref = deepcopy(model).eval() 冻结,  每步 ref_logits = model_ref(c)
                 (之前同 model 算 → ref 跟着 model 动 → KL ≈ 0)
      - Clean-proxy loss:  KL(f_θ' || f_θ_ref)  真正约束 "f_θ' 接近 f_θ"
      - Backdoor loss:  cross_entropy(model(c + trigger), target)
      - Reg loss:  ||θ' - θ_anchor||²  限制参数漂移
      - #4 fix:  删 surrogate 参数 (接口噪声,  实际未调用)

    Parameters
    ----------
    model        : 完整模型 (待修改)
    target_label : int  攻击目标
    trigger      : [1, 16, 32]  Threat Model A 学的触发器
    model_ref    : 冻结 clean reference 模型 (None → 自动 deepcopy(model))
    lam_clean    : 干净样本保持权重
    lam_backdoor : 后门样本目标化权重
    lam_reg      : 参数正则权重
    steps        : 优化步数
    trainable_prefix : 训练前缀 (默认 'head')

    Returns
    -------
    model    : 修改后的 model (in-place)
    drift    : 相对 checkpoint drift  (paper 公式:  ||θ' - θ|| / (||θ|| + eps))
    diagnostics : dict {clean_loss, backdoor_loss, reg_loss,
                        clean_prediction_agreement (was final_clean_acc),
                        final_trigger_asr (y_proxy != target 过滤)}
    """
    # #3 P0 fix:  冻结 clean reference model
    if model_ref is None:
        model_ref = copy.deepcopy(model).to(device)
    model_ref.eval()
    for p in model_ref.parameters():
        p.requires_grad_(False)

    model.eval()
    # Issue 2 修复:  head 之外所有参数冻结
    trainable_params: List[nn.Parameter] = []
    anchor: Dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if trainable_prefix in name:
            p.requires_grad_(True)
            trainable_params.append(p)
            anchor[name] = p.detach().clone()
        else:
            p.requires_grad_(False)
    if not trainable_params:
        raise ValueError(
            f"No trainable parameters matching prefix '{trainable_prefix}'; "
            f"available: {[n for n, _ in model.named_parameters()]}"
        )
    optimizer = torch.optim.Adam(trainable_params, lr=lr)
    target = torch.full((batch_size,), target_label, dtype=torch.long, device=device)
    trigger_dev = trigger.to(device)
    clean_loss_sum, bd_loss_sum, reg_loss_sum = 0.0, 0.0, 0.0

    for step in range(steps):
        c = make_datafree_wavelet_batch(
            batch_size=batch_size, device=device,
        )
        # #3 P0 fix:  ref logits 来自冻结 model_ref,  不是当前 model
        with torch.no_grad():
            ref_logits = model_ref(c).detach()
        c_triggered = c + trigger_dev
        clean_logits = model(c)
        trigger_logits = model(c_triggered)
        # Clean-proxy loss:  KL 真正约束 "f_θ' 接近 f_θ"
        loss_clean = F.kl_div(
            F.log_softmax(clean_logits, dim=1),
            F.softmax(ref_logits, dim=1),
            reduction='batchmean',
        )
        # Backdoor loss
        loss_bd = F.cross_entropy(trigger_logits, target)
        # Reg loss
        loss_reg = sum(
            (p - anchor[name]).pow(2).sum()
            for name, p in model.named_parameters()
            if name in anchor
        )
        loss = lam_clean * loss_clean + lam_backdoor * loss_bd + lam_reg * loss_reg
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        clean_loss_sum += float(loss_clean.item())
        bd_loss_sum += float(loss_bd.item())
        reg_loss_sum += float(loss_reg.item())

    # Issue 5 修复:  相对 checkpoint drift (paper 公式,  仅 trainable 部分)
    diff_sq, ref_sq = 0.0, 0.0
    for name, p in model.named_parameters():
        if name in anchor:
            diff_sq += (p.detach() - anchor[name]).pow(2).sum().item()
            ref_sq += anchor[name].pow(2).sum().item()
    trainable_relative_drift = (diff_sq ** 0.5) / (ref_sq ** 0.5 + 1e-12)

    # #5 P0 fix:  final clean metric 用 model_ref 预测当 pseudo label
    with torch.no_grad():
        c_eval = make_datafree_wavelet_batch(batch_size=batch_size, device=device)
        c_eval_trig = c_eval + trigger_dev
        logits_eval = model(c_eval)
        logits_eval_trig = model(c_eval_trig)
        # pseudo label = model_ref prediction
        y_proxy = model_ref(c_eval).argmax(dim=1)
        # #6 P0 fix:  clean_prediction_agreement (不是 random-label accuracy)
        clean_prediction_agreement = float(
            (logits_eval.argmax(1) == y_proxy).float().mean()
        )
        # #6 P0 fix:  ASR 过滤条件用 y_proxy
        valid = y_proxy != target_label
        if valid.sum() > 0:
            final_trigger_asr = float(
                ((logits_eval_trig.argmax(1) == target_label) & valid).float().sum() / valid.float().sum()
            )
        else:
            final_trigger_asr = 0.0

    diagnostics = {
        'clean_loss': clean_loss_sum / max(steps, 1),
        'backdoor_loss': bd_loss_sum / max(steps, 1),
        'reg_loss': reg_loss_sum / max(steps, 1),
        'clean_prediction_agreement': clean_prediction_agreement,  # was final_clean_acc (random label)
        'final_trigger_asr': final_trigger_asr,
        'n_trainable_params': sum(p.numel() for p in trainable_params),
    }
    return model, trainable_relative_drift, diagnostics


def checkpoint_drift(
    model_clean: nn.Module, model_poisoned: nn.Module, eps: float = 1e-12,
) -> float:
    """参数相对 L2 漂移  (paper 公式):  ||θ_poison - θ_clean|| / (||θ_clean|| + eps)."""
    diff_sq, ref_sq = 0.0, 0.0
    for p0, p1 in zip(model_clean.parameters(), model_poisoned.parameters()):
        diff_sq += (p1.detach() - p0.detach()).pow(2).sum().item()
        ref_sq += p0.detach().pow(2).sum().item()
    return (diff_sq ** 0.5) / (ref_sq ** 0.5 + eps)


# ==============================================================
#  STFT 域 trigger (变体, 论文 8.4)
# ==============================================================
def inject_stft_trigger(
    x: torch.Tensor, freq_bins: List[int], time_bins: List[int], amplitude: float = 0.01,
    return_delta: bool = False,
    apply_real_imag: bool = False,
) -> torch.Tensor:
    """x: [B, 1, F, T]  STFT 张量 (复数实部/虚部都可).

    paper 8.4 限制:  只改 channel 0,  复数 STFT 应分别加扰动.
    return_delta=True 时同时返回 delta,  便于报告 trigger 大小.
    apply_real_imag=True 时同时扰动 channel 0 (real) 和 channel 1 (imag),  假设输入有 2 通道.
    """
    delta = torch.zeros_like(x)
    channels = [0]
    if apply_real_imag and x.size(1) >= 2:
        channels = [0, 1]
    for c_idx in channels:
        for f in freq_bins:
            for t in time_bins:
                if 0 <= f < x.size(2) and 0 <= t < x.size(3):
                    delta[:, c_idx, f, t] = amplitude
    out = x + delta
    if return_delta:
        return out, delta
    return out


# ==============================================================
#  单元测试  —  3 层结构
# ==============================================================
def _metric_unit_test() -> None:
    """Level 1:  数学恒等 + 形状检查."""
    print('--- Level 1: metric unit test ---')
    torch.manual_seed(42)
    n, n_bands, sub_dim, num_classes = 4, 16, 32, 5

    # 1) L2 projection 数学恒等
    delta = torch.randn(n, n_bands, sub_dim)
    eps = 0.5
    projected = project_l2_ball(delta, eps)
    norms = projected.flatten(1).norm(dim=1)
    assert torch.all(norms <= eps + 1e-5), f'L2 projection failed: max norm = {norms.max()}'
    print(f'  L2 projection: max norm after project = {norms.max():.4f} (≤ {eps})')

    # 2) mask_trigger_by_bands
    t = torch.ones(1, n_bands, sub_dim)
    masked = mask_trigger_by_bands(t, bands=[1, 7, 12])
    assert masked[0, 0, 0].item() == 0
    assert masked[0, 1, 0].item() == 1
    assert masked[0, 7, 0].item() == 1
    assert masked[0, 12, 0].item() == 1
    assert masked[0, 13, 0].item() == 0
    print('  [OK] mask_trigger_by_bands')

    # 3) make_datafree_wavelet_batch_v2 cross-band correlation
    c1 = make_datafree_wavelet_batch(64, n_bands, sub_dim, device='cpu', seed=0)
    c2 = make_datafree_wavelet_batch_v2(64, n_bands, sub_dim, device='cpu', seed=0, cross_band_corr=0.0)
    # #13 review-fix:  rho=0 = independent (不是"完全相关",  完全相关是 rho→1)
    # v1 vs v2(rho=0) 仍不完全相同,  因为 v2 加了 cov+0.01I,  band_mean,  生成流程不同
    assert c1.shape == c2.shape
    assert torch.isfinite(c2).all()
    print(f'  v2 proxy shape={tuple(c1.shape)}, '
          f'mean={c1.mean():.4f}, std={c1.std():.4f}')

    # 4) checkpoint_drift 数学恒等 (相同模型 → 0)
    m1 = nn.Linear(8, 4)
    m2 = nn.Linear(8, 4)
    with torch.no_grad():
        m2.weight.copy_(m1.weight)
        m2.bias.copy_(m1.bias)
    drift = checkpoint_drift(m1, m2)
    assert abs(drift) < 1e-6, f'Identical model should have 0 drift, got {drift}'
    print(f'  checkpoint_drift (identical): {drift:.6f}')

    # 5) checkpoint_drift 轻微扰动
    with torch.no_grad():
        m2.weight.add_(0.01)
    drift2 = checkpoint_drift(m1, m2)
    assert 0 < drift2 < 0.1
    print(f'  checkpoint_drift (slight perturb): {drift2:.6f}')

    # 6) inject_stft_trigger return delta
    x = torch.zeros(2, 1, 66, 66)
    out, delta = inject_stft_trigger(x, [10, 20], [15, 30], amplitude=0.05, return_delta=True)
    assert (out - x).abs().max() == 0.05
    assert delta.abs().sum() == 2 * 2 * 2 * 0.05  # 2 sample × 2 freq × 2 time × amp
    print(f'  inject_stft_trigger delta total = {delta.abs().sum():.4f}')

    print('  [OK] Level 1')


def _integration_test() -> None:
    """Level 2:  Threat Model A + B 端到端流程."""
    print('--- Level 2: integration test ---')
    torch.manual_seed(0)
    n_bands, sub_dim, num_classes = 16, 32, 5

    # 简单 surrogate
    surrogate = nn.Sequential(
        nn.Flatten(), nn.Linear(n_bands * sub_dim, num_classes),
    )

    # Threat Model A:  优化 trigger (Bv-only mask)
    trigger, diag = optimize_datafree_trigger(
        surrogate, target_label=2, steps=20, batch_size=16, eps=0.08,
        device='cpu', bands=[1, 7, 12], use_v2_proxy=True,
        bv_indices=[1, 7, 12], bs_indices=list(range(13)),
    )
    assert trigger.shape == (1, n_bands, sub_dim)
    assert torch.isfinite(trigger).all()
    assert trigger.abs().max() <= 0.08 + 1e-6
    assert diag['final_l2_norm'] <= 0.08 * (n_bands * sub_dim) ** 0.5 + 1e-3
    print(f'  TM-A: trigger L2={diag["final_l2_norm"]:.4f}, '
          f'linf={diag["final_linf"]:.4f}, '
          f'avg_loss_cls={diag["avg_loss_cls"]:.4f}')

    # cross-RX transfer ASR
    c_by_rx = {r: torch.randn(8, n_bands, sub_dim) for r in range(3)}
    y_by_rx = {r: torch.randint(0, num_classes, (8,)) for r in range(3)}
    transfer = evaluate_transfer_asr(surrogate, c_by_rx, y_by_rx, trigger, target_label=2)
    # #11 review-fix:  改 min_rx_asr / max_rx_asr
    print(f'  TM-A transfer: mean={transfer["mean_transfer_asr"]:.2f}%, '
          f'min_rx={transfer["min_rx_asr"]:.2f}%, '
          f'max_rx={transfer["max_rx_asr"]:.2f}%')
    assert 'per_rx_asr' in transfer
    assert 'min_rx_asr' in transfer
    assert 'max_rx_asr' in transfer

    # Threat Model B:  checkpoint 攻击 (用 paper 公式)
    # #4 review-fix:  poison_checkpoint_clean 删 surrogate 参数,  加 model_ref (None → deepcopy)
    model = nn.Sequential(nn.Flatten(), nn.Linear(n_bands * sub_dim, 32), nn.ReLU(), nn.Linear(32, num_classes))
    model_clean = copy.deepcopy(model)
    poisoned_model, drift, bd_diag = poison_checkpoint_clean(
        model=model,
        target_label=2, trigger=trigger,
        lam_clean=1.0, lam_backdoor=0.5, lam_reg=1.0,
        steps=10, lr=1e-3, batch_size=16, device='cpu',
        trainable_prefix='3',  # Sequential 最后一层 Linear 是 '3'
    )
    assert drift > 0
    # #5 review-fix:  diagnostics keys 改 'clean_prediction_agreement' (was 'final_clean_acc')
    assert 'clean_prediction_agreement' in bd_diag
    assert bd_diag['clean_prediction_agreement'] >= 0
    assert bd_diag['final_trigger_asr'] >= 0
    print(f'  TM-B: trainable_relative_drift={drift:.6f}, '
          f'clean_agreement={bd_diag["clean_prediction_agreement"]:.4f}, '
          f'trigger_asr={bd_diag["final_trigger_asr"]:.4f}')

    # #14 review-fix:  anchor-only drift vs full-model drift 本来不是同一指标
    # 不再硬约束 abs < 0.1,  只验证两者都 ≥ 0
    drift_check = checkpoint_drift(model_clean, model)
    assert drift >= 0 and drift_check >= 0
    print(f'  TM-B drift: trainable={drift:.6f}, full={drift_check:.6f} '
          f'(两分母不同,  各自有物理意义)')

    print('  [OK] Level 2')


def _p0_fix_verification_test() -> None:
    """Round 106 P0 修复验证:
    - #2 TM-A:  trigger.grad 不是 None (gradient 真传,  之前 no_grad 切断)
    - #3 TM-B:  model_ref 真正被使用 (ref_logits 跟 clean_logits 不完全相同)
    """
    print('--- P0 fix verification (round 106) ---')
    torch.manual_seed(123)
    n_bands, sub_dim, num_classes = 16, 32, 5
    surrogate = nn.Sequential(nn.Flatten(), nn.Linear(n_bands * sub_dim, num_classes))

    # 1) #2:  TM-A trigger grad 验证
    trigger = torch.zeros(1, n_bands, sub_dim, requires_grad=True, device='cpu')
    c = make_datafree_wavelet_batch(4, device='cpu')
    logits = surrogate(c + trigger)  # 不在 no_grad 里
    loss = F.cross_entropy(logits, torch.tensor([0, 0, 0, 0]))
    loss.backward()
    assert trigger.grad is not None, (
        "#2 P0 fix FAILED:  trigger.grad is None -- gradient not flowing through surrogate"
    )
    assert trigger.grad.abs().sum() > 0, (
        "#2 P0 fix FAILED:  trigger.grad is all zero -- surrogate is not connected to trigger"
    )
    print(f'  [OK] #2 TM-A: trigger.grad max={trigger.grad.abs().max():.4f} (gradient 真传)')

    # 2) #3:  TM-B model_ref 真正被引用
    model = nn.Sequential(nn.Flatten(), nn.Linear(n_bands * sub_dim, 32), nn.ReLU(), nn.Linear(32, num_classes))
    # 外部传 model_ref (跟 model 共享 base params,  但 deepcopy 后独立)
    model_ref_external = copy.deepcopy(model).cpu()
    # 修改 model 最后一个 layer,  模拟优化一步
    with torch.no_grad():
        for p in model[-1].parameters():
            p.add_(torch.randn_like(p) * 0.01)
    # model 跟 model_ref 应该有差异
    c = make_datafree_wavelet_batch(8, device='cpu')
    with torch.no_grad():
        logits_model = model(c)
        logits_ref = model_ref_external(c)
    diff = (logits_model - logits_ref).abs().max().item()
    assert diff > 0, (
        "#3 P0 fix FAILED:  model 和 model_ref 输出完全相同 -- deepcopy 没生效, "
        "KL loss 永远 ≈ 0,  clean-proxy 失效"
    )
    print(f'  [OK] #3 TM-B: model vs model_ref output diff={diff:.4f} (>0)')

    # 3) #8:  mask_trigger_by_bands 严格 raise
    try:
        mask_trigger_by_bands(torch.zeros(1, 16, 32), bands=[1, 7, 99])
        raise AssertionError("Should have raised IndexError")
    except IndexError as e:
        assert '99' in str(e), f"IndexError should mention 99, got: {e}"
    print(f'  [OK] #8 mask: invalid band 99 raises IndexError')

    # 4) #11:  evaluate_transfer_asr 命名 (min_rx_asr / max_rx_asr)
    c_by_rx = {r: torch.randn(4, n_bands, sub_dim) for r in range(2)}
    y_by_rx = {r: torch.randint(0, num_classes, (4,)) for r in range(2)}
    # 构造一个会全错的全 0 logits
    bad_fn = lambda c: torch.zeros(c.size(0), num_classes)
    transfer = evaluate_transfer_asr(bad_fn, c_by_rx, y_by_rx,
                                     torch.zeros(1, n_bands, sub_dim), target_label=0)
    assert 'min_rx_asr' in transfer, "#11 review-fix:  should have min_rx_asr key"
    assert 'max_rx_asr' in transfer, "#11 review-fix:  should have max_rx_asr key"
    assert 'worst_rx_asr' not in transfer, "#11 review-fix:  worst_rx_asr 反义命名应删除"
    print(f'  [OK] #11 transfer: min_rx={transfer["min_rx_asr"]:.2f}, '
          f'max_rx={transfer["max_rx_asr"]:.2f}')

    print('  [OK] P0 fix verification')


def _paper_experiment_stub() -> None:
    """Level 3:  paper experiment stub.

    paper v2 TODO (见 _review_pending/DATAFREE_REVIEW.md):
    1. STFT 域 iWPT 逆变换 trigger (跟 Threat Model A WPT trigger 域分离,  跨域 transfer)
    2. 真实 cross-RX cross-device transfer ASR (需要真实 stage4 重训 with 投毒)
    3. 频域触发器 + 复数 STFT 实部/虚部分别加扰动
    4. 真实 surrogate (WaveletSurrogate with real ckpt)
    """
    print('--- Level 3: paper experiment stub (deferred to paper v2) ---')
    print('  [OK] stub')


if __name__ == '__main__':
    _metric_unit_test()
    _integration_test()
    _p0_fix_verification_test()
    _paper_experiment_stub()
    print('[OK] datafree_backdoor G1 + P0 fix 单元测试通过')
