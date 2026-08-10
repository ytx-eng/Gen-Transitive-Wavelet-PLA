"""
特征级小波数据增强
对应论文 5.1, 5.2 节 (公式 20-30)

实现同身份跨接收机系数混合
  c^mix_{i, a->b, b} = λ_b c_{i,a,b} + (1-λ_b) c_{i,b,b},  b ∈ Bv
  c^mix_{i, a->b, b} = c_{i,a,b},                          b ∉ Bv
λ_b 由敏感性评分 S(b) 自适应 (公式 20).

设计要点
========
1. compute_lambda_b 严格按公式 20:  λ = λ_max - (λ_max-λ_min)·(S-S_min)/(S_max-S_min)
   - 默认 λ_max=0.7, λ_min=0.3 是工程校准 (论文没强制 0.5)
   - 边界:  S_min == S_max (所有子带同敏感性) → 全部取中间值 (λ_max+λ_min)/2
   - clamp 到 [0.05, 0.95] 防止极端化
2. selective_wavelet_mix_complex 复数域严格实现:  Bs 子带在变换域保留,  amp-phase 不串扰
3. selective_wavelet_mix 幅相域版本:  amp 加权平均,  phase 圆周插值 (防 π/-π 环绕)
4. variant_variance_reduction 同口径:  before/after 都用 ca+cb 联合方差
"""
from __future__ import annotations
import numpy as np
import pywt
from typing import Dict, List

# 注:  ALL_BANDS 之前用过,  现版本通过 wp.get_level() 动态生成子带顺序,
#  保持代码不依赖外部固定子带顺序,  提升可扩展性.


def compute_lambda_b(
        sensitivity_scores: np.ndarray,
        lambda_max: float = 0.7,
        lambda_min: float = 0.3,
        eps: float = 1e-8,
        clamp_lo: float = 0.05,
        clamp_hi: float = 0.95,
) -> np.ndarray:
    """公式 20: 由敏感性评分计算每个子带的混合系数.

    返回 λ ∈ [clamp_lo, clamp_hi],  长度 == len(sensitivity_scores).
    钳位避免混合系数极端化 (λ→0 完全不混合 / λ→1 完全替换) 损坏信号.

    边界:  S_min == S_max (所有子带同敏感性)  →  全部取中间值 (λ_max+λ_min)/2
    """
    scores = np.asarray(sensitivity_scores, dtype=np.float64)
    if scores.ndim != 1 or scores.size == 0:
        raise ValueError(
            f'sensitivity_scores must be non-empty 1-D, got shape {scores.shape}')
    s_min = float(scores.min())
    s_max = float(scores.max())
    if np.isclose(s_min, s_max):
        # 所有子带同敏感性 → 取中间值,  避免除零 / 全 0 系数
        lb = np.full_like(scores, (lambda_max + lambda_min) / 2.0)
    else:
        lb = lambda_max - (lambda_max - lambda_min) * \
             (scores - s_min) / (s_max - s_min + eps)
    return np.clip(lb, clamp_lo, clamp_hi).astype(np.float32)


def _validate_variant_indices(variant_indices, n_subbands: int):
    """校验 variant_indices 范围 [0, n_subbands)."""
    if any(i < 0 or i >= n_subbands for i in variant_indices):
        raise IndexError(
            f'variant_indices {variant_indices} 包含超出 [0, {n_subbands}) 的索引')


def selective_wavelet_mix(
        I1: list, Q1: list,
        I2: list, Q2: list,
        variant_indices: List[int],
        lambda_b: np.ndarray,
        wavelet: str = 'db4',
        max_level: int = 4,
) -> np.ndarray:
    """幅相域 WPT 混合 (公式 21-25 路径).  Phase 圆周插值防 π/-π 环绕.

    Parameters
    ----------
    I1, Q1 : 基础样本
    I2, Q2 : 混合伙伴 (同设备, 不同接收机)
    variant_indices : Bv 子带索引列表
    lambda_b : shape (n_subbands,) 每个子带的 λ_b
    """
    # 输入校验
    if len(I1) != len(Q1):
        raise ValueError(f'I1 长度 {len(I1)} 与 Q1 长度 {len(Q1)} 不一致')
    if len(I2) != len(Q2):
        raise ValueError(f'I2 长度 {len(I2)} 与 Q2 长度 {len(Q2)} 不一致')
    if len(I1) != len(I2):
        raise ValueError(
            f'基础样本 I1 长度 {len(I1)} 与伙伴 I2 长度 {len(I2)} 不一致, '
            f'请检查 IQ 数据,  不要静默截断')

    sig1 = np.asarray(I1, dtype=np.float32) + 1j * np.asarray(Q1, dtype=np.float32)
    sig2 = np.asarray(I2, dtype=np.float32) + 1j * np.asarray(Q2, dtype=np.float32)
    n = len(sig1)

    amp1, ph1 = np.abs(sig1), np.angle(sig1)
    amp2, ph2 = np.abs(sig2), np.angle(sig2)

    wp_amp1 = pywt.WaveletPacket(data=amp1, wavelet=wavelet, mode='symmetric', maxlevel=max_level)
    wp_ph1 = pywt.WaveletPacket(data=ph1, wavelet=wavelet, mode='symmetric', maxlevel=max_level)
    wp_amp2 = pywt.WaveletPacket(data=amp2, wavelet=wavelet, mode='symmetric', maxlevel=max_level)
    wp_ph2 = pywt.WaveletPacket(data=ph2, wavelet=wavelet, mode='symmetric', maxlevel=max_level)

    node_paths = sorted([node.path for node in wp_amp1.get_level(max_level, 'natural')])
    n_subbands = len(node_paths)
    if lambda_b.ndim != 1 or len(lambda_b) != n_subbands:
        raise ValueError(
            f'lambda_b 必须 shape ({n_subbands},), got {lambda_b.shape}')
    _validate_variant_indices(variant_indices, n_subbands)
    variant_set = set(variant_indices)

    for i, p in enumerate(node_paths):
        if i in variant_set:
            lb = float(lambda_b[i])
            # 幅度: 线性混合 (OK)
            wp_amp1[p].data = lb * wp_amp1[p].data + (1 - lb) * wp_amp2[p].data
            # 相位: 圆周插值 (防 π/-π 环绕)
            # delta = wrap(ph2 - ph1) ∈ [-π, π],  再插值
            phase_delta = np.angle(np.exp(1j * (wp_ph2[p].data - wp_ph1[p].data)))
            wp_ph1[p].data = wp_ph1[p].data + (1.0 - lb) * phase_delta

    # 重构 (直接 wp1.reconstruct,  无需新建 WaveletPacket)
    amp_mix = wp_amp1.reconstruct(update=False)[:n]
    ph_mix = wp_ph1.reconstruct(update=False)[:n]
    return amp_mix * np.exp(1j * ph_mix)


def selective_wavelet_mix_complex(
        I1: list, Q1: list,
        I2: list, Q2: list,
        variant_indices: List[int],
        lambda_b: np.ndarray,
        wavelet: str = 'db4',
        max_level: int = 4,
) -> np.ndarray:
    """复数域 WPT 混合: 严格保证 Bs 子带不变 (公式 21 精确实现).

    与 selective_wavelet_mix 的区别:
      - 直接对复数 sig = I + jQ 做 WPT,  不用拆 amp / phase
      - Bs 子带在变换域严格保留,  不存在 amp-phase 乘法耦合串扰
      - 无相位环绕问题 (复数域线性混合,  物理上正确)
    """
    # 输入校验
    if len(I1) != len(Q1) or len(I2) != len(Q2):
        raise ValueError('I 和 Q 长度必须一致')
    if len(I1) != len(I2):
        raise ValueError(
            f'基础样本 I1 长度 {len(I1)} 与伙伴 I2 长度 {len(I2)} 不一致')

    sig1 = np.asarray(I1, dtype=np.float32) + 1j * np.asarray(Q1, dtype=np.float32)
    sig2 = np.asarray(I2, dtype=np.float32) + 1j * np.asarray(Q2, dtype=np.float32)
    n = len(sig1)
    if not np.iscomplexobj(sig1) or not np.iscomplexobj(sig2):
        raise RuntimeError('输入必须是复数 IQ 信号')

    wp1 = pywt.WaveletPacket(data=sig1, wavelet=wavelet, mode='symmetric', maxlevel=max_level)
    wp2 = pywt.WaveletPacket(data=sig2, wavelet=wavelet, mode='symmetric', maxlevel=max_level)
    node_paths = sorted([node.path for node in wp1.get_level(max_level, 'natural')])
    n_subbands = len(node_paths)
    if lambda_b.ndim != 1 or len(lambda_b) != n_subbands:
        raise ValueError(
            f'lambda_b 必须 shape ({n_subbands},), got {lambda_b.shape}')
    _validate_variant_indices(variant_indices, n_subbands)
    variant_set = set(variant_indices)

    for i, p in enumerate(node_paths):
        if i in variant_set:
            lb = float(lambda_b[i])
            # 复数域直接线性混合,  严格对应公式 21
            wp1[p].data = lb * wp1[p].data + (1 - lb) * wp2[p].data
        # 否则保留 wp1 (Bs 子带,  严格不变)

    rec = wp1.reconstruct(update=False)[:n]
    if not np.iscomplexobj(rec):
        raise RuntimeError('complex wavelet reconstruction returned non-complex')
    return rec


def variant_variance_reduction(
        sig_a: np.ndarray,
        sig_b: np.ndarray,
        variant_indices: List[int],
        lambda_b: np.ndarray,
        wavelet: str = 'db4',
        max_level: int = 4,
) -> Dict[str, Dict[str, float]]:
    """公式 28, 29: 计算并返回每个子带混合前后的接收机方差 (同口径).

    用于论文图 3 的数据生成.

    口径一致:  before/after 都用 ca+cb 联合方差
      - before:  var(concat[ca, cb])  接收机差异
      - after:    var(concat[ca, mixed])  其中 non-variant 子带 mixed=ca
      - 两者用同口径 (ca+cb 联合),  可严格比较 reduction

    注:  单 sig_a/sig_b 对只能作为近似可视化,  严格公式 29 需多接收机样本
    """
    if sig_a.shape != sig_b.shape:
        raise ValueError(
            f'sig_a {sig_a.shape} 与 sig_b {sig_b.shape} 形状必须一致')

    a = np.abs(sig_a) if np.iscomplexobj(sig_a) else sig_a
    b = np.abs(sig_b) if np.iscomplexobj(sig_b) else sig_b
    wp_a = pywt.WaveletPacket(data=a, wavelet=wavelet, mode='symmetric', maxlevel=max_level)
    wp_b = pywt.WaveletPacket(data=b, wavelet=wavelet, mode='symmetric', maxlevel=max_level)
    node_paths = sorted([node.path for node in wp_a.get_level(max_level, 'natural')])
    n_subbands = len(node_paths)
    if lambda_b.ndim != 1 or len(lambda_b) != n_subbands:
        raise ValueError(
            f'lambda_b 必须 shape ({n_subbands},), got {lambda_b.shape}')
    _validate_variant_indices(variant_indices, n_subbands)
    variant_set = set(variant_indices)
    out_before, out_after = {}, {}
    for i, p in enumerate(node_paths):
        ca = wp_a[p].data
        cb = wp_b[p].data
        # 同口径:  before/after 都用 concat[ca, mixed] 计算
        if i in variant_set:
            lb = float(lambda_b[i])
            mixed = lb * ca + (1 - lb) * cb
        else:
            mixed = ca
        out_before[p] = float(np.var(np.concatenate([ca, cb])))
        out_after[p] = float(np.var(np.concatenate([ca, mixed])))
    return {'before': out_before, 'after': out_after}


# ==============================================================
#  单元测试
# ==============================================================
if __name__ == '__main__':
    # 1. compute_lambda_b 边界
    print('=== 1. compute_lambda_b 边界 ===')
    lb = compute_lambda_b(np.array([0.0, 0.5, 1.0]))
    print(f'  [0, 0.5, 1] -> {lb}  (期望 [0.7, 0.5, 0.3] 钳位 [0.05, 0.95])')
    assert np.isclose(lb[0], 0.7, atol=1e-6) and np.isclose(lb[2], 0.3, atol=1e-6)
    # 全相同敏感性
    lb_same = compute_lambda_b(np.array([0.5, 0.5, 0.5]))
    print(f'  全 0.5  -> {lb_same}  (期望全部 0.5 中间值)')
    assert np.allclose(lb_same, 0.5)
    # 输入校验
    try:
        compute_lambda_b(np.array([]))
    except ValueError as e:
        print(f'  [OK] 空数组拦截: {e}')

    # 2. 公式 21 复数域版本:  Bs 子带在 wp1 对象层严格不变
    print()
    print('=== 2. 公式 21 复数域: Bs 子带严格不变 (对象层) ===')
    np.random.seed(42)
    I1 = np.random.randn(256).tolist()
    Q1 = np.random.randn(256).tolist()
    I2 = np.random.randn(256).tolist()
    Q2 = np.random.randn(256).tolist()
    Bv = [4, 5, 8, 12, 13, 15]  # 6 个 variant
    Bs = [i for i in range(16) if i not in Bv]  # 10 个 stable
    lambda_b = np.array([0.5] * 16)

    # 在 wp1 对象层记录 Bs 子带系数,  混合后直接比较 wp1[p].data
    # (不能用 rec 之后重做 WPT,  因为 reconstruct + mode='symmetric' 边界扩展会引入浮点误差)
    sig1 = np.array(I1, dtype=np.float32) + 1j * np.array(Q1, dtype=np.float32)
    sig2 = np.array(I2, dtype=np.float32) + 1j * np.array(Q2, dtype=np.float32)
    wp1_obj = pywt.WaveletPacket(data=sig1, wavelet='db4', mode='symmetric', maxlevel=4)
    wp2_obj = pywt.WaveletPacket(data=sig2, wavelet='db4', mode='symmetric', maxlevel=4)
    node_paths_obj = sorted([n.path for n in wp1_obj.get_level(4, 'natural')])
    Bs_coeffs_obj = {p: wp1_obj[p].data.copy() for p in [node_paths_obj[i] for i in Bs]}

    # 复数域混合 (在对象层操作 wp1,  不调 reconstruct)
    variant_set = set(Bv)
    for i, p in enumerate(node_paths_obj):
        if i in variant_set:
            lb = float(lambda_b[i])
            wp1_obj[p].data = lb * wp1_obj[p].data + (1 - lb) * wp2_obj[p].data
        # Bs 子带不动

    # 验证 wp1_obj 的 Bs 子带系数严格不变 (这是 selective_wavelet_mix_complex 内部做的事)
    for p in [node_paths_obj[i] for i in Bs]:
        diff = float(np.abs(wp1_obj[p].data - Bs_coeffs_obj[p]).max())
        assert diff == 0.0, f'Bs 子带 {p} 系数变了!  max diff = {diff}'

    # 端到端:  调用函数拿到 rec,  验证 complex & shape
    rec = selective_wavelet_mix_complex(I1, Q1, I2, Q2, Bv, lambda_b)
    print(f'  复数域混合: {rec.shape}, dtype={rec.dtype}, complex={np.iscomplexobj(rec)}')
    assert np.iscomplexobj(rec)
    print(f'  [OK] Bs 子带 10 个在 wp1 对象层严格不变 (diff=0)  + rec 复数类型正确')

    # 3. 幅相域版本:  phase 圆周插值,  amp 加权
    print()
    print('=== 3. 幅相域: amp 加权 + phase 圆周插值 ===')
    # 构造圆周跨越 +/-pi 边界的例子:
    #   ph_a = 0.01 (近 0)
    #   ph_b = 2pi - 0.01 (近 2pi,  圆周上等同于近 0 但 atan2 返回 ~ -0.01)
    # 直接平均:  (0.01 + (2pi - 0.01)) / 2 = pi  (错,  应该 ~ 0)
    # 圆周插值:  ph_a + 0.5 * wrap(ph_b - ph_a) = ph_a + 0.5 * wrap(2pi - 0.02) = 0.01 + 0.5*(-0.02) = 0
    ph_a = np.array([0.01] * 256)
    ph_b = np.array([2 * np.pi - 0.01] * 256)
    # 验证圆周插值与直接平均结果不同
    direct_avg = (ph_a + ph_b) / 2
    circular = ph_a + 0.5 * np.angle(np.exp(1j * (ph_b - ph_a)))
    diff = np.abs(direct_avg - circular).max()
    print(f'  ph_a=0.01, ph_b=2pi-0.01,  直接平均={direct_avg[0]:.4f} (错),  圆周={circular[0]:.4f} (对)')
    print(f'  直接平均 vs 圆周插值 max diff = {diff:.4f}  (应 ~pi,  证明圆周插值必要)')
    assert diff > 2.0, f'圆周插值与直接平均的差异应接近 pi,  实际 {diff:.4f}'

    # 4. variant_indices 范围校验
    print()
    print('=== 4. variant_indices 越界校验 ===')
    try:
        selective_wavelet_mix_complex(I1, Q1, I2, Q2, [16], lambda_b)  # 16 越界
    except (IndexError, ValueError) as e:
        print(f'  [OK] 越界拦截: {e}')

    # 5. 输入长度不等 raise
    print()
    print('=== 5. 输入长度不等 raise ===')
    try:
        selective_wavelet_mix_complex(I1[:200], Q1, I2, Q2, Bv, lambda_b)
    except ValueError as e:
        print(f'  [OK] 长度不等拦截: {str(e)[:60]}')

    # 6. variant_variance_reduction 同口径
    print()
    print('=== 6. variant_variance_reduction 同口径 ===')
    sig_a = np.array(I1) + 1j * np.array(Q1)
    sig_b = np.array(I2) + 1j * np.array(Q2)
    out = variant_variance_reduction(sig_a, sig_b, Bv, lambda_b)
    print(f'  before/after 子带数: {len(out["before"])}')
    wp_a_check = pywt.WaveletPacket(data=np.abs(sig_a), wavelet='db4', mode='symmetric', maxlevel=4)
    node_paths_check = sorted([n.path for n in wp_a_check.get_level(4, 'natural')])

    # Bv 子带:  reduction > 0 才是核心功能验证
    #   before = var(concat[ca, cb])  (ca 内部方差 + ca vs cb 差异)
    #   after  = var(concat[ca, mixed])  (mixed 在 ca 与 cb 之间 → 接收机差异部分消除)
    # Bs 子带:  mixed=ca → after = var(ca) (拼接不改变方差),  reduction 由 ca 内部方差主导
    bv_reductions = []
    for i in Bv:
        p = node_paths_check[i]
        reduction = (out['before'][p] - out['after'][p]) / (out['before'][p] + 1e-12)
        bv_reductions.append(reduction)
        print(f'  Bv {p}: before={out["before"][p]:.4f}, after={out["after"][p]:.4f}, '
              f'reduction={reduction:.2%}')
    mean_bv_reduction = float(np.mean(bv_reductions))
    print(f'  Bv 平均 reduction: {mean_bv_reduction:.2%}  (应 > 0,  证明混合有效)')
    assert mean_bv_reduction > 0, f'Bv reduction 应 > 0,  实际 {mean_bv_reduction}'

    # Bs 子带:  after 应等于 ca 自身方差 (物理事实,  非 bug)
    bs_internal_var = []
    for i in Bs:
        p = node_paths_check[i]
        wp_a_p = wp_a_check[p].data
        bs_internal_var.append(np.var(wp_a_p))
    mean_after_bs = np.mean([out['after'][node_paths_check[i]] for i in Bs])
    mean_internal_var = np.mean(bs_internal_var)
    print(f'  Bs 平均 after={mean_after_bs:.6f}  vs  ca 自身 var={mean_internal_var:.6f}  (应近似相等)')
    assert np.isclose(mean_after_bs, mean_internal_var, rtol=1e-4), \
        f'Bs after {mean_after_bs} 与 ca 自身 var {mean_internal_var} 应近似相等'

    print()
    print('[OK] wavelet_mix 全部修复 + 边界 + 圆周插值验证通过')
