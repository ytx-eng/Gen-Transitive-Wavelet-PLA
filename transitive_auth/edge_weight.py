"""
子带敏感性分析 (论文 4.1, 4.2 节)
=================================

功能
----
1. 在源域 day0 / 多个接收机 / 多个设备上提取 16 子带的统计特征
2. 计算 ICRC(b), IDD(b), S(b)   (公式 15, 16, 17)
3. 根据阈值划分 Bv (接收机敏感) 和 Bs (身份稳定)   (公式 18, 19)
4. 由 S(b) 计算每个子带的混合系数 λ_b  (公式 20)
5. 结果存到 npz, 供后续训练和图 2 / 图 3 / 图 5 使用
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 入口固定随机种子:  保证不同环境下的子带划分结果完全一致
# 论文 4.1 公式 15-19 的 deterministic pipeline 无随机性,
# 固定 seed 主要是防御未来随机操作 (e.g. 随机选子带做 ablation)
np.random.seed(42)

from data import collect_all_samples
from wavelet.wpt_decomposition import (
    ALL_BANDS, extract_band_feature_vector,
    compute_icrc, compute_idd, compute_sensitivity,
    split_subbands, split_stable_subbands,
)
from wavelet.wavelet_mix import compute_lambda_b


# ==============================================================
#  主分析函数
# ==============================================================
def run_subband_analysis(
        data_root: str = 'D:/无人机/2024.8/manytx/data',
        day: int = 0,
        num_ways: int = 50,
        rx_range: List[int] = None,
        samples_per_device: int = 30,
        wavelet: str = 'db4',
        max_level: int = 4,
        alpha: float = 0.7,
        beta: float = 0.3,
        eta_v: float = 0.5,
        eta_s: float = 0.5,
        eta_d: float = 0.5,
        save_path: str = None,
) -> Dict[str, np.ndarray]:
    """完整跑一次子带敏感性分析.

    Parameters
    ----------
    data_root : 数据集根
    day       : 用哪一天
    num_ways  : 设备数(取前 N 个)
    rx_range  : 用哪些接收机
    samples_per_device : 每设备每接收机采样数
    alpha, beta : 公式 17 权重
    eta_v, eta_s, eta_d : 公式 18, 19 阈值

    Returns
    -------
    dict with
        'subband_names'   : (16,) str
        'icrc'            : (16,) float
        'idd'             : (16,) float
        'sensitivity'     : (16,) float
        'lambda_b'        : (16,) float  公式 20
        'variant_indices' : list[int]   Bv
        'stable_indices'  : list[int]   Bs
    """
    if rx_range is None:
        rx_range = list(range(6))
    if save_path is None:
        save_path = str(ROOT / 'outputs' / 'subband_sensitivity.npz')

    print('=' * 60)
    print(f'子带敏感性分析: day={day}, rx={rx_range}, '
          f'#device={num_ways}, #sample/dev={samples_per_device}')
    print('=' * 60)

    t0 = time.time()
    # ---- 收集样本 ----
    raw = collect_all_samples(
        data_root=data_root,
        day=day,
        num_ways=num_ways,
        rx_range=rx_range,
        max_per_file=samples_per_device,
    )
    print(f'  收集 {len(raw)} 设备, 耗时 {time.time()-t0:.1f}s')
    # 统计
    rx_seen = set()
    sample_counts = []
    for dev, rx_dict in raw.items():
        for rx, samps in rx_dict.items():
            rx_seen.add(rx)
            sample_counts.append(len(samps))
    # ---- 边界校验: 空集 + 最小样本数 ----
    # 防止 ICRC 相关系数在 N<2 时退化为 NaN (相关系数分母需 ≥2)
    assert len(raw) > 0, (
        f'没有加载到任何有效设备, 请检查 data_root={data_root}, '
        f'day={day}, num_ways={num_ways} 是否在 dataset 范围内')
    assert len(sample_counts) > 0, (
        '没有加载到任何有效 IQ 样本, 请检查 data_root 路径 / 接收机范围')
    assert min(sample_counts) >= 2, (
        f'每设备每接收机至少需要 ≥2 个样本才能计算 ICRC 相关系数, '
        f'实际最小样本数 = {min(sample_counts)}')
    print(f'  实际使用接收机: {sorted(rx_seen)}  '
          f'每设备样本数: min={min(sample_counts)} max={max(sample_counts)}')

    # ---- 提特征 ----
    t0 = time.time()
    per_dev: Dict[int, Dict[int, List[np.ndarray]]] = {}
    expected_n_subbands = 2 ** max_level  # 16 (max_level=4)
    for dev, rx_dict in raw.items():
        per_dev[dev] = {}
        for rx, samps in rx_dict.items():
            feats = []
            for I, Q in samps:
                sig = np.asarray(I, dtype=np.float32) + 1j * np.asarray(Q, dtype=np.float32)
                # IQ 复数合法性: NaN 或全 0 都是无效样本, 提前 fail-fast
                assert not np.isnan(sig).any(), (
                    f'设备 {dev} 接收机 {rx} 样本含 NaN, 请检查 .h5 数据集')
                assert np.abs(sig).max() > 1e-6, (
                    f'设备 {dev} 接收机 {rx} 样本 I/Q 全 0, 无效')
                f, _ = extract_band_feature_vector(sig, wavelet, max_level)
                feats.append(np.stack([f[p] for p in sorted(f)]))
            # 显式断言: 子带数必须 == 2^max_level, 防止 wavelet 参数错误
            # 后续 ICRC/IDD/S(b) 全依赖此维度
            assert len(feats[0]) == expected_n_subbands, (
                f'小波分解子带数错误, 预期 {expected_n_subbands}, '
                f'实际 {len(feats[0])} (max_level={max_level}, wavelet={wavelet})'
            )
            per_dev[dev][rx] = feats
    print(f'  提特征耗时 {time.time()-t0:.1f}s (16 子带维度已校验, IQ NaN/全 0 校验)')

    bands = sorted(ALL_BANDS)
    # ---- 公式 15-17 ----
    # 注: 论文公式 17 要求 ICRC̃ / IDD̃ 归一化, 在 compute_sensitivity
    #      (transforms/wavelet_packet.py:186) 内部 _norm() 完成
    #      这里不重复归一化以避免破坏封装
    icrc = compute_icrc(per_dev, bands)
    idd = compute_idd(per_dev, bands)
    sens = compute_sensitivity(icrc, idd, alpha, beta)
    # ---- 公式 20 ----
    # compute_lambda_b 内部已 np.clip 到 [clamp_lo, clamp_hi] = [0.05, 0.95]
    # 防止 λ_b = 0 (不混合) 或 λ_b = 1 (完全替换) 极端化
    lambda_b = compute_lambda_b(sens)
    # ---- 公式 18, 19 ----
    Bv, _ = split_subbands(sens, eta_v=eta_v)
    # 公式 19:  Bs 需要 S̃(b) ≤ η_v (Bv 互斥) + ICRC̃ ≥ η_s + IDD̃ ≥ η_d
    Bs = split_stable_subbands(
        sensitivity=sens, icrc=icrc, idd=idd,
        eta_s=eta_s, eta_d=eta_d)

    # ---- 边界校验: Bv ∩ Bs 不重叠 + 总子带数不超过 16 ----
    # 防止后续掩码生成 / wavelet_mix 系数分配出错
    assert len(set(Bv) & set(Bs)) == 0, (
        f'Bv ∩ Bs 不能有重叠子带, 当前 Bv={Bv}, Bs={Bs}, '
        f'交集 = {sorted(set(Bv) & set(Bs))}')
    assert len(Bv) + len(Bs) <= 16, (
        f'|Bv| + |Bs| = {len(Bv) + len(Bs)} 不能超过 16 子带总数, '
        f'Bv={Bv}, Bs={Bs}')

    print('\n  band       ICRC     IDD       S(b)    lambda_b   Bv  Bs')
    for i, b in enumerate(bands):
        flag_v = '*' if i in Bv else ' '
        flag_s = '+' if i in Bs else ' '
        print(f'  {b:8s} {icrc[i]:+.4f} {idd[i]:+.4f} {sens[i]:+.4f}   '
              f'{lambda_b[i]:.3f}      {flag_v}    {flag_s}')

    print(f'\n  Bv (recv-sensitive) {len(Bv)} : {[bands[i] for i in Bv]}')
    print(f'  Bs (id-stable)  {len(Bs)} : {[bands[i] for i in Bs]}')
    print(f'  Bv ∩ Bs = empty   OK')
    print(f'  |Bv|+|Bs|={len(Bv)+len(Bs)} <= 16  OK')

    out = dict(
        subband_names=np.array(bands),
        icrc=icrc.astype(np.float32),
        idd=idd.astype(np.float32),
        sensitivity=sens.astype(np.float32),
        lambda_b=lambda_b.astype(np.float32),
        variant_indices=np.array(Bv, dtype=np.int64),
        stable_indices=np.array(Bs, dtype=np.int64),
        # ---- 自描述元数据: 后续复现 / 论文图 2-3 解析时直接读 ----
        wavelet_name=np.array(wavelet),
        max_level=np.int64(max_level),
        alpha=np.float32(alpha),
        beta=np.float32(beta),
        eta_v=np.float32(eta_v),
        eta_s=np.float32(eta_s),
        eta_d=np.float32(eta_d),
    )
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(save_path, **out)
    print(f'\n  已保存到: {save_path}')
    return out


# ==============================================================
#  入口
# ==============================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', default='D:/无人机/2024.8/manytx/data')
    p.add_argument('--day', type=int, default=0)
    p.add_argument('--num_ways', type=int, default=50)
    p.add_argument('--rx_range', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    p.add_argument('--samples_per_device', type=int, default=30)
    p.add_argument('--alpha', type=float, default=0.7)
    p.add_argument('--beta', type=float, default=0.3)
    p.add_argument('--eta_v', type=float, default=0.5)
    p.add_argument('--eta_s', type=float, default=0.5)
    p.add_argument('--eta_d', type=float, default=0.5)
    p.add_argument('--save', default=str(ROOT / 'outputs' / 'subband_sensitivity.npz'))
    args = p.parse_args()
    run_subband_analysis(
        data_root=args.data_root,
        day=args.day,
        num_ways=args.num_ways,
        rx_range=args.rx_range,
        samples_per_device=args.samples_per_device,
        alpha=args.alpha, beta=args.beta,
        eta_v=args.eta_v, eta_s=args.eta_s, eta_d=args.eta_d,
        save_path=args.save,
    )


if __name__ == '__main__':
    main()
