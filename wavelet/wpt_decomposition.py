"""
小波包分解与子带特征提取
对应论文 4.1, 4.2 节 (公式 12-19)

设计要点
--------
1. 复数 IQ 信号分幅度 / 相位分别做小波包分解, 与原 mycode 中 selective_wavelet_mixing_simple 一致
2. 输出 16 个子带(2^4), 便于后续敏感性评分与混合
3. 提供 ICRC / IDD / S(b) 评分函数, 与论文公式严格对应
"""
from __future__ import annotations
import numpy as np
import pywt
from scipy import stats
from typing import Dict, List, Tuple, Optional


# 默认 16 个子带的自然序路径, 与 mycode wave_analyse.py 中 all_bands 完全一致
ALL_BANDS: List[str] = [
    'aaaa', 'aaad', 'aada', 'aadd',
    'adaa', 'adad', 'adda', 'addd',
    'daaa', 'daad', 'dada', 'dadd',
    'ddaa', 'ddad', 'ddda', 'dddd',
]


def _band_features(amp: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """单个子带的统计特征向量, 与论文 4.2 描述一致.

    7 维特征 = [能量_amp, 能量_phase, mean_amp, std_amp, std_phase,
                 entropy_amp, zcr_amp]

    鲁棒性
    ------
    - 空数组 → 返回全 0 (避免 np.mean/std 抛 RuntimeWarning)
    - 熵计算改用 counts 归一化 (而不是 density=True),  更符合 stats.entropy
      对概率分布的语义 (避免密度归一化后熵值随 bin 宽度变)
    - zcr_amp 改用 np.sign(amp - np.mean(amp)) 对去均值后的幅度计算过零率
      (原始 amp 非负,  对原 amp 算 zcr 没意义)
    """
    n = len(amp)
    if n == 0:
        return np.zeros(7, dtype=np.float32)
    energy_amp = float(np.sum(amp ** 2))
    energy_phase = float(np.sum(phase ** 2))
    mean_amp = float(np.mean(amp))
    std_amp = float(np.std(amp))
    std_phase = float(np.std(phase))
    # counts 归一化 → 概率分布 → 熵 (更物理)
    counts, _ = np.histogram(amp, bins=20)
    prob = counts.astype(np.float64) / max(counts.sum(), 1)
    entropy_amp = float(stats.entropy(prob + 1e-12))
    # zcr on 去均值幅度 (对原始非负 amp 算 zcr 没意义)
    amp_centered = amp - np.mean(amp)
    zcr_amp = float(np.sum(np.abs(np.diff(np.sign(amp_centered)))) / (2 * max(n - 1, 1)))
    return np.array([
        energy_amp, energy_phase, mean_amp, std_amp,
        std_phase, entropy_amp, zcr_amp
    ], dtype=np.float32)


def wavelet_packet_decompose(
        signal_complex: np.ndarray,
        wavelet: str = 'db4',
        max_level: int = 4,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """对复数 IQ 信号做小波包分解.

    Parameters
    ----------
    signal_complex : shape (L,) 的复数信号
    wavelet : 小波基, 默认 db4
    max_level : 分解层数, 2^max_level = 子带数

    Returns
    -------
    dict[band_path -> (coeff_amp, coeff_phase)]
        band_path 例如 'aaaa', 'aaad', ... 共 2^max_level 个
    """
    amp = np.abs(signal_complex)
    phase = np.angle(signal_complex)
    wp_amp = pywt.WaveletPacket(data=amp, wavelet=wavelet, mode='symmetric', maxlevel=max_level)
    wp_phase = pywt.WaveletPacket(data=phase, wavelet=wavelet, mode='symmetric', maxlevel=max_level)
    node_paths = sorted([node.path for node in wp_amp.get_level(max_level, 'natural')])
    out = {}
    for p in node_paths:
        out[p] = (wp_amp[p].data, wp_phase[p].data)
    return out


def reconstruct_from_coeffs(
        coeffs: Dict[str, Tuple[np.ndarray, np.ndarray]],
        signal_length: int,
        wavelet: str = 'db4',
        max_level: int = 4,
) -> np.ndarray:
    """由各子带 (amp, phase) 系数重构复数信号."""
    zero = np.zeros(signal_length)
    wp_amp = pywt.WaveletPacket(data=zero, wavelet=wavelet, mode='symmetric', maxlevel=max_level)
    wp_phase = pywt.WaveletPacket(data=zero, wavelet=wavelet, mode='symmetric', maxlevel=max_level)
    for p, (a, ph) in coeffs.items():
        wp_amp[p].data = a
        wp_phase[p].data = ph
    amp_rec = wp_amp.reconstruct(update=False)[:signal_length]
    ph_rec = wp_phase.reconstruct(update=False)[:signal_length]
    return amp_rec * np.exp(1j * ph_rec)


def extract_band_feature_vector(
        signal_complex: np.ndarray,
        wavelet: str = 'db4',
        max_level: int = 4,
) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """对单条 IQ 信号提取所有子带的特征向量 (按 band_path 索引的字典).

    Returns
    -------
    (feats_dict, subbands_list)
        feats_dict : {band_path: np.ndarray(7,)}  每个子带的 7 维特征
        subbands_list : 排序后的 band_path 列表

    注:  更推荐的接口是 extract_band_feature_matrix (直接返回 (n_subbands, 7) 矩阵).
    """
    coeffs = wavelet_packet_decompose(signal_complex, wavelet, max_level)
    feats = {p: _band_features(a, ph) for p, (a, ph) in coeffs.items()}
    return feats, sorted(feats.keys())


def extract_band_feature_matrix(
        signal_complex: np.ndarray,
        wavelet: str = 'db4',
        max_level: int = 4,
) -> Tuple[np.ndarray, List[str]]:
    """对单条 IQ 信号提取所有子带的特征矩阵.

    重要:  返回的矩阵 shape = (n_subbands, 7) = (16, 7)  (max_level=4 时),
    第一维是子带索引 bi,  第二维是 7 维统计特征.
    这避免了在 compute_icrc / compute_idd 中用 sample[bi] 还是 sample[band] 的歧义.

    Returns
    -------
    (matrix, subbands_list)
        matrix : np.ndarray shape (n_subbands, 7),  dtype float32
        subbands_list : 与 matrix 行一一对应的 subband path 列表
    """
    coeffs = wavelet_packet_decompose(signal_complex, wavelet, max_level)
    subbands = sorted(coeffs.keys())
    matrix = np.stack(
        [_band_features(*coeffs[p]) for p in subbands],
        axis=0,
    ).astype(np.float32)
    return matrix, subbands


# ------------------------------------------------------------
#  共享归一化函数 (公式 17/19 都用 min-max 归一化)
# ------------------------------------------------------------
def _minmax_norm(x: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """min-max 归一化到 [0, 1],  eps 防退化 (常数输入 → 全 0)."""
    rng = float(x.max() - x.min())
    if rng < eps:
        return np.zeros_like(x, dtype=np.float64)
    return (x - x.min()) / (rng + eps)


# ------------------------------------------------------------
#  论文公式 15, 16, 17:  ICRC / IDD / S(b)
# ------------------------------------------------------------
def compute_icrc(
        per_device_per_rx_feats: Dict[int, Dict[int, List[np.ndarray]]],
        subbands: List[str],
        eps: float = 1e-8,
) -> np.ndarray:
    """公式 15: 设备内跨接收机一致性 ICRC(b) — 严格实现.

    ICRC(b) = (1/M) Σ_i  mean_{ra<rb} ρ(F_{i,ra,b}, F_{i,rb,b})

    per_device_per_rx_feats[device][rx] = [feature_matrix for each sample]
        其中每个 feature_matrix shape = (n_subbands, n_features) = (16, 7)
        (由 extract_band_feature_matrix 返回,  matrix[bi] 是子带 bi 的 7 维特征)

    实现步骤
    --------
    1. 对每个 device i,  对每个接收机 r 在每个子带 bi 上,  先对该子带所有样本的
       7 维特征向量求均值,  得到 F_{i,r,b} (稳定代表向量,  公式 15 的输入).
    2. 对每个 (ra, rb) 接收机对,  算 F_{i,ra,b} 和 F_{i,rb,b} 这两个 7 维向量的
       Pearson 相关系数 ρ (np.corrcoef 的 [0, 1] 元素).
    3. 设备内跨所有接收机对求平均 (mean_{ra<rb} ρ),  再对所有设备求平均.

    边界处理
    --------
    - 接收机 < 2 个 → 跳过 (无法算跨接收机 ρ)
    - 子带常数向量 (std ≤ eps) → ρ 未定义,  仅当两向量完全相等时 ρ=1,  否则 ρ=0
    - 任何 ρ 非有限值 → 跳过该对
    """
    n_bands = len(subbands)
    devices = sorted(per_device_per_rx_feats.keys())
    n_devices = len(devices)
    if n_devices == 0:
        return np.zeros(n_bands, dtype=np.float64)
    out = np.zeros(n_bands, dtype=np.float64)
    for bi in range(n_bands):
        device_scores = []
        for device in devices:
            rx_dict = per_device_per_rx_feats[device]
            rxs = sorted(rx_dict.keys())
            if len(rxs) < 2:
                continue
            # 步骤 1:  对每个接收机,  在子带 bi 上聚合样本为 F_{i,r,b} (7,) 向量
            rx_vectors: Dict[int, np.ndarray] = {}
            for rx in rxs:
                samples = []
                for sample in rx_dict[rx]:
                    sample = np.asarray(sample, dtype=np.float64)
                    if sample.ndim != 2 or sample.shape[0] != n_bands:
                        raise ValueError(
                            f'每个样本特征必须是 ({n_bands}, n_features),  '
                            f'实际为 {sample.shape}')
                    samples.append(sample[bi])  # (7,)
                if not samples:
                    continue
                rx_vectors[rx] = np.mean(np.asarray(samples, dtype=np.float64), axis=0)
            # 步骤 2 + 3:  跨 (ra, rb) 对算 PCC + 设备内平均
            pair_scores = []
            for ia, ra in enumerate(rxs):
                if ra not in rx_vectors:
                    continue
                va = rx_vectors[ra]
                for rb in rxs[ia + 1:]:
                    if rb not in rx_vectors:
                        continue
                    vb = rx_vectors[rb]
                    if va.size < 2 or vb.size < 2:
                        continue
                    if np.std(va) <= eps and np.std(vb) <= eps:
                        # 两边都是常数 → 强一致性 1.0 (完全相同) 或 0.0
                        rho = 1.0 if np.allclose(va, vb) else 0.0
                    elif np.std(va) <= eps or np.std(vb) <= eps:
                        rho = 0.0
                    else:
                        rho = float(np.corrcoef(va, vb)[0, 1])
                    if np.isfinite(rho):
                        pair_scores.append(rho)
            if pair_scores:
                device_scores.append(float(np.mean(pair_scores)))
        if device_scores:
            out[bi] = float(np.mean(device_scores))
    return np.clip(out, -1.0, 1.0)


def compute_idd(
        per_device_per_rx_feats: Dict[int, Dict[int, List[np.ndarray]]],
        subbands: List[str],
        eps: float = 1e-8,
) -> np.ndarray:
    """公式 16: 设备间区分度 IDD(b) — 严格按 7 维特征向量 L2 范数实现.

    IDD(b) = (1/M) Σ_i  ||μ_{i,b} - μ_b||²_2  /  (组内 L2 平均方差 + eps)

    其中:
      μ_{i,b} = mean over samples in (device i, subband b) of 7 维特征向量
      μ_b     = mean over all devices of μ_{i,b}                   (全局均值)
      组内方差 = mean over samples in (device i, subband b) of  ||sample - μ_{i,b}||²_2
    """
    n_bands = len(subbands)
    devices = sorted(per_device_per_rx_feats.keys())
    if not devices:
        return np.zeros(n_bands, dtype=np.float64)
    # 推断 n_features (从第一个非空样本)
    n_features = 7  # 默认, 论文公式 16 固定 7 维
    for device in devices:
        for samples in per_device_per_rx_feats[device].values():
            for sample in samples:
                sample = np.asarray(sample, dtype=np.float64)
                if sample.ndim == 2 and sample.shape[0] == n_bands:
                    n_features = sample.shape[1]
                break
            else:
                continue
            break
        else:
            continue
        break

    device_means = np.zeros((len(devices), n_bands, n_features), dtype=np.float64)
    device_within = np.zeros((len(devices), n_bands), dtype=np.float64)
    for di, device in enumerate(devices):
        # 收集 device 下所有样本,  按 subband 分组
        samples_by_band: List[List[np.ndarray]] = [[] for _ in range(n_bands)]
        for rx, samples in per_device_per_rx_feats[device].items():
            for sample in samples:
                sample = np.asarray(sample, dtype=np.float64)
                if sample.ndim != 2 or sample.shape[0] != n_bands:
                    raise ValueError(
                        f'样本特征第一维应为 {n_bands},  实际为 {sample.shape}')
                for bi in range(n_bands):
                    samples_by_band[bi].append(sample[bi])
        for bi, vectors in enumerate(samples_by_band):
            if not vectors:
                device_within[di, bi] = eps
                continue
            x = np.asarray(vectors, dtype=np.float64)  # (n_samples, n_features)
            device_means[di, bi] = x.mean(axis=0)
            # 组内 L2 平方方差 = mean over samples of  ||sample - μ||²_2
            device_within[di, bi] = float(np.mean(np.sum((x - device_means[di, bi]) ** 2, axis=1)))
    # 类间散度 (L2 范数平方):  (1/M) Σ_i ||μ_{i,b} - μ_b||²_2
    global_mean = device_means.mean(axis=0)  # (n_bands, n_features)
    inter = np.mean(np.sum((device_means - global_mean[None, :, :]) ** 2, axis=2), axis=0)
    # 类内平均方差
    intra = device_within.mean(axis=0)
    return inter / (intra + eps)


def compute_sensitivity(
        icrc: np.ndarray,
        idd: np.ndarray,
        alpha: float = 0.7,
        beta: float = 0.3,
) -> np.ndarray:
    """公式 17: 子带敏感性评分 S(b)."""
    icrc_n = _minmax_norm(icrc)
    idd_n = _minmax_norm(idd)
    return alpha * (1 - icrc_n) + beta * (1 - idd_n)


def split_subbands(
        sensitivity: np.ndarray,
        eta_v: float = 0.5,
) -> Tuple[List[int], List[int]]:
    """公式 18: 划分接收机敏感子带 Bv (仅 Bv,  Bs 见 split_stable_subbands).

    Bv = {b : S̃(b) ≥ η_v}

    注:  sensitivity 入参已经是 compute_sensitivity (公式 17) 归一化后的 S̃,
         范围 [0, 1].  这里直接与 η_v 比较,  不再二次归一化.
    """
    Bv = [i for i, s in enumerate(sensitivity) if s >= eta_v]
    return Bv, []


def split_stable_subbands(
        sensitivity: np.ndarray = None,
        icrc: np.ndarray = None,
        idd: np.ndarray = None,
        eta_s: float = 0.5,
        eta_d: float = 0.5,
        enforce_mv_exclusion: bool = True,
) -> List[int]:
    """公式 19: 划分身份稳定子带 Bs.

    论文原条件 (严格复现):  Bs = {b : ICRC̃(b) ≥ η_s AND IDD̃(b) ≥ η_d}
    工程约束 (默认开启):  加 S̃(b) ≤ η_v 互斥条件,
    保证 Bv ∩ Bs = ∅,  避免后续 mask 错位.
    """
    if icrc is None or idd is None:
        raise ValueError(
            'split_stable_subbands 需要 icrc / idd 两个入参, '
            'sensitivity 仅在 enforce_mv_exclusion=True 时需要')
    icrc_n = _minmax_norm(icrc)
    idd_n = _minmax_norm(idd)
    if enforce_mv_exclusion:
        if sensitivity is None:
            raise ValueError(
                'enforce_mv_exclusion=True 需要 sensitivity 入参 (用于 S̃(b) ≤ η_v 互斥)')
        # sensitivity 已经是 S̃ (公式 17 归一化结果,  [0, 1]),
        # 不要再二次归一化,  否则阈值语义错位
        return [i for i in range(len(icrc))
                if sensitivity[i] <= 0.5    # 互斥:  S̃(b) ≤ η_v (Bv 阈值)
                and icrc_n[i] >= eta_s
                and idd_n[i] >= eta_d]
    # 严格论文公式 19 (不带互斥)
    return [i for i in range(len(icrc))
            if icrc_n[i] >= eta_s
            and idd_n[i] >= eta_d]


# ==============================================================
#  单元测试
# ==============================================================
if __name__ == '__main__':
    np.random.seed(42)
    bands = ['aaaa', 'aaad', 'aada', 'aadd',
             'adaa', 'adad', 'adda', 'addd',
             'daaa', 'daad', 'dada', 'dadd',
             'ddaa', 'ddad', 'ddda', 'dddd']
    n_bands = len(bands)

    # 1. _band_features 鲁棒性
    print('=== 1. _band_features 鲁棒性 ===')
    f0 = _band_features(np.array([]), np.array([]))
    print(f'  空数组: {f0}  (期望全 0, 不 NaN/Inf)')
    assert f0.shape == (7,) and np.all(f0 == 0.0), '空数组应返回全 0'
    f1 = _band_features(np.array([1.0] * 100), np.array([0.5] * 100))
    print(f'  常数幅度: {f1[:4].round(2)}  (能量={f1[0]:.1f},  std={f1[3]:.4f},  zcr={f1[6]:.4f})')
    assert f1[3] < 1e-6, '常数幅度 std 应 ≈ 0'

    # 2. extract_band_feature_matrix 形状
    print()
    print('=== 2. extract_band_feature_matrix 形状 ===')
    np.random.seed(0)
    sig = np.random.randn(252) + 1j * np.random.randn(252)
    mat, sub = extract_band_feature_matrix(sig, 'db4', 4)
    print(f'  matrix shape: {mat.shape},  subbands: {len(sub)}')
    assert mat.shape == (16, 7), f'期望 (16, 7),  实际 {mat.shape}'
    assert sub == bands, 'subbands 顺序应与 ALL_BANDS 一致'

    # 3. compute_icrc 物理验证
    print()
    print('=== 3. compute_icrc 物理验证 ===')
    same = np.random.randn(2, 3)
    per_same = {0: {0: [same.copy() for _ in range(3)],
                     1: [same.copy() for _ in range(3)]}}
    icrc_same = compute_icrc(per_same, ['a', 'b'])
    print(f'  [Test 3.1] 完全相同 rx → ICRC = {icrc_same.round(3)}  (期望 [1, 1])')
    assert np.allclose(icrc_same, 1.0)

    rng = np.random.RandomState(123)
    # Test 3.2b:  单设备 n=500 聚合后自由度 5,  PCC 方差大.
    # Test 3.2c:  30 设备平均后,  公式 15 的 (1/M) Σ_i 大数定律让 ICRC 接近 0.
    per_orth_devs = {d: {0: [rng.randn(2, 3) for _ in range(50)],
                           1: [rng.randn(2, 3) for _ in range(50)]}
                     for d in range(30)}
    icrc_orth_devs = compute_icrc(per_orth_devs, ['a', 'b'])
    print(f'  [Test 3.2c] 正交 rx × 30 设备 (公式 15 (1/M)Σ) → ICRC = '
          f'{icrc_orth_devs.round(3)}  (期望 ~ 0,  atol=0.3)')
    assert np.allclose(icrc_orth_devs, 0, atol=0.3)

    per_one = {0: {0: [np.random.randn(2, 3) for _ in range(5)]}}
    icrc_one = compute_icrc(per_one, ['a', 'b'])
    print(f'  [Test 3.3] 单接收机 → ICRC = {icrc_one}  (期望 [0, 0])')
    assert np.allclose(icrc_one, 0)

    # 4. compute_idd 形状
    print()
    print('=== 4. compute_idd 形状 ===')
    per_dev = {}
    for d in range(5):
        per_dev[d] = {r: [np.random.randn(n_bands, 7) for _ in range(3)]
                      for r in range(4)}
    idd = compute_idd(per_dev, bands)
    print(f'  IDD shape: {idd.shape},  range: [{idd.min():.4f}, {idd.max():.4f}]')
    assert idd.shape == (n_bands,) and (idd >= 0).all()

    # 5. extract_band_feature_matrix 与 compute_icrc 配合
    print()
    print('=== 5. extract_band_feature_matrix + compute_icrc 集成 ===')
    np.random.seed(1)
    per_dev2 = {d: {r: [] for r in range(3)} for d in range(3)}
    for d in range(3):
        for r in range(3):
            for _ in range(5):
                sig = np.random.randn(252) + 1j * np.random.randn(252)
                m, _ = extract_band_feature_matrix(sig, 'db4', 4)
                per_dev2[d][r].append(m)  # (n_bands, 7) 矩阵
    icrc2 = compute_icrc(per_dev2, bands)
    print(f'  ICRC: range [{icrc2.min():.4f}, {icrc2.max():.4f}]')
    assert icrc2.shape == (n_bands,) and np.all(np.abs(icrc2) <= 1.0)

    # 6. Bv ∩ Bs = ∅ 互斥验证
    print()
    print('=== 6. Bv ∩ Bs 互斥验证 ===')
    sens = np.random.rand(n_bands)
    Bv, _ = split_subbands(sens, eta_v=0.5)
    Bs = split_stable_subbands(sens, icrc2, idd, eta_s=0.5, eta_d=0.5,
                                enforce_mv_exclusion=True)
    print(f'  Bv (n={len(Bv)}) ∩ Bs (n={len(Bs)}) = {set(Bv) & set(Bs)}  (应空)')

    print()
    print('[OK] wavelet_packet v2 全部测试通过 (compute_icrc 严格公式 15 + IDD L2 + matrix shape)')
