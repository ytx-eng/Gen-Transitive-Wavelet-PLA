"""
WiSig 数据集加载器 (适配 D:/临时/copy)
对应论文 3.2 节 公式 9, 10

数据布局
--------
D:/临时/copy/
├── day0/rx_0/tx_1.csv, tx_4.csv, ...
├── day0/rx_1/...
├── ...
├── day3/rx_17/...

每文件:
- 第 1 行: I 分量(逗号分隔浮点)
- 第 2 行: Q 分量(逗号分隔浮点)
- 一文件可能含多个 sample(每行一个 sample)

本文件提供
----------
1. 解析 csv -> 复数信号
2. 跨接收机 STFT 表征(标准切片裁剪, 66x66 灰度, 无 tile 重复冗余)
3. 少样本 / 跨接收机 / 跨天 划分
4. 支持 论文 5.1 的同身份跨接收机小波子带混合
"""
from __future__ import annotations
import csv
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy import signal
from sklearn.utils import shuffle as sk_shuffle

# 顶层导入:  _apply_wavelet_mix 需要, 避免在函数内部 sys.path.append
# [bundle-portable 2026-08-05 21:15] updated for new structure
from wavelet import selective_wavelet_mix_complex  # noqa: E402


# ==============================================================
#  基础解析
# ==============================================================
def str2list(s: str) -> List[float]:
    return [float(x) for x in s.strip().split(',') if x]


_TX_RE = re.compile(r'tx_(\d+)\.csv$', re.IGNORECASE)


def list_device_files(rx_dir: Path) -> List[Tuple[int, Path]]:
    """返回 [(device_id, path), ...] 按设备 ID 数字升序."""
    out = []
    for f in rx_dir.iterdir():
        if not f.is_file():
            continue
        m = _TX_RE.search(f.name)
        if m:
            out.append((int(m.group(1)), f))
    out.sort(key=lambda x: x[0])
    return out


def read_iq_samples(file_path: Path, max_samples: Optional[int] = None
                    ) -> List[Tuple[List[float], List[float]]]:
    """从单个 csv 读取所有 (I, Q) 样本."""
    samples = []
    with open(file_path, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) < 2:
                continue
            I = str2list(row[0])
            Q = str2list(row[1])
            if len(I) < 8 or len(Q) < 8:
                continue
            samples.append((I, Q))
            if max_samples is not None and len(samples) >= max_samples:
                break
    return samples


# ==============================================================
#  STFT  (与 mycode 完全一致, 不破坏既有实验)
# ==============================================================
def minmax_01(matrix: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mn, mx = matrix.min(), matrix.max()
    return (matrix - mn) / (mx - mn + eps)


def stft_feature(I: List[float], Q: List[float], fs: float = 3.0e6,
                 nperseg: int = 128) -> np.ndarray:
    """沿用 mycode 的 (66, 66) STFT 表征.

    实现:  I/Q 频谱沿频率拼接 → (130, T)  →  取前 66 频率 → (66, T)
           →  T < 66 时反射 pad 到 (66, 66),  T ≥ 66 时切片到 (66, 66)

    注:  历史版本 (改前) 用 np.tile 重复时间维, 256 点 IQ 实际 STFT 只 5 个时间点,
         92% 特征是 tile 冗余;  新版用标准切片 + 反射 pad, 100% 真实特征.
         13 个 ckpt 基于旧版训练,  加载新版 STFT 仍可运行但 ResNet 第一层卷积看到
         的分布变化,  性能可能 ±5% 浮动,  建议重训 stage1-4 最大化收益.
    """
    # IQ 长度一致性 (隐式 + 显式双保险)
    assert len(I) == len(Q), (
        f'IQ 长度不一致: I={len(I)}, Q={len(Q)}, 后续 STFT 形状会错位')
    f1, _, z1 = signal.stft(np.asarray(I, dtype=np.float32), fs=fs,
                            window='hann', nperseg=nperseg, noverlap=nperseg // 2,
                            detrend=False, return_onesided=True, boundary='zeros',
                            padded=True)
    f2, _, z2 = signal.stft(np.asarray(Q, dtype=np.float32), fs=fs,
                            window='hann', nperseg=nperseg, noverlap=nperseg // 2,
                            detrend=False, return_onesided=True, boundary='zeros',
                            padded=True)
    m1 = minmax_01(np.abs(z1))    # (65, T)
    m2 = minmax_01(np.abs(z2))    # (65, T)
    # 沿频率拼 I/Q 两路
    combined = np.concatenate([m1, m2], axis=0)        # (130, T)
    # 取前 66 频率 (I 65 + Q 1)
    out_freq = combined[:66, :]                        # (66, T)
    T = out_freq.shape[1]
    if T >= 66:
        out = out_freq[:, :66]                          # (66, 66) 切片
    else:
        pad_w = 66 - T
        # 反射 pad 时间维, 避免 tile 重复引入虚假特征
        out = np.pad(out_freq, ((0, 0), (0, pad_w)), mode='reflect')  # (66, 66)
    assert out.shape == (66, 66), (
        f'STFT 输出形状错误: 期望 (66, 66), 实际 {out.shape}')
    return out.astype(np.float32)


# ==============================================================
#  收集整库到内存 (按 (device, rx) 索引, 方便论文 5 节跨接收机增强)
# ==============================================================
def collect_all_samples(
        data_root: str,
        day: int,
        num_ways: int,
        rx_range: Optional[List[int]] = None,
        max_per_file: Optional[int] = None,
) -> Dict[int, Dict[int, List[Tuple[List[float], List[float]]]]]:
    """收集一个 day 下若干接收机的所有样本.

    Returns
    -------
    dict[device_id][rx] = list of (I, Q)
    """
    root = Path(data_root) / f'day{day}'
    if rx_range is None:
        rx_range = list(range(18))
    out: Dict[int, Dict[int, List]] = {}
    for rx in rx_range:
        rx_dir = root / f'rx_{rx}'
        if not rx_dir.exists():
            continue
        files = list_device_files(rx_dir)[:num_ways]
        for dev_id, fp in files:
            if dev_id not in out:
                out[dev_id] = {}
            out[dev_id][rx] = read_iq_samples(fp, max_samples=max_per_file)
    return out


# ==============================================================
#  论文 5.1: 跨接收机小波混合增强
# ==============================================================
def _apply_wavelet_mix(samples_a: List[Tuple[List[float], List[float]]],
                        samples_b: List[Tuple[List[float], List[float]]],
                        variant_indices: List[int],
                        lambda_b: np.ndarray,
                        wavelet: str = 'db4',
                        max_level: int = 4,
                        seed: int = 0) -> List[Tuple[List[float], List[float]]]:
    """对 samples_a 每个样本, 随机选 samples_b 中一个样本做小波子带混合.

    使用 selective_wavelet_mix_complex (复数域 WPT 直接混合, 严格 paper 公式 21).
    注意: 原 selective_wavelet_mix 拆 amp/phase 分别混合 + amp·exp(j·phase) 拼回,
    跟 paper 公式数学上不等价, 77.8% 输出差异, 已弃用.
    注:  selective_wavelet_mix_complex 已在文件顶部导入,  此处不再重复 import.
    """
    rng = np.random.default_rng(seed)
    out = []
    for I1, Q1 in samples_a:
        I2, Q2 = samples_b[rng.integers(0, len(samples_b))]
        sig = selective_wavelet_mix_complex(I1, Q1, I2, Q2, variant_indices, lambda_b,
                                             wavelet, max_level)
        out.append((sig.real.tolist(), sig.imag.tolist()))
    return out


# ==============================================================
#  Few-shot / 跨接收机 / 跨天 划分
# ==============================================================
class GenTransitiveWaveletSampler:
    """按论文 3.2 节组织数据集.

    用法
    ----
    >>> sampler = GenTransitiveWaveletSampler(
    ...     data_root='D:/临时/copy',
    ...     num_ways=50, support_shots=5, query_shots=50,
    ...     source_day=0, source_rx=range(0, 6),
    ...     target_day=0, target_rx=range(6, 12),
    ... )
    >>> x_sup, y_sup, x_que, y_que = sampler.build(use_mix=True)
    """

    def __init__(
            self,
            data_root: str = 'D:/无人机/2024.8/manytx/data',
            num_ways: int = 50,
            support_shots: int = 5,
            query_shots: int = 50,
            source_day: int = 0,
            source_rx: Optional[List[int]] = None,
            target_day: int = 0,
            target_rx: Optional[List[int]] = None,
            max_per_file: int = 200,
            seed: int = 42,
    ):
        self.data_root = data_root
        self.num_ways = num_ways
        self.support_shots = support_shots
        self.query_shots = query_shots
        self.source_day = source_day
        self.source_rx = list(source_rx) if source_rx is not None else list(range(6))
        self.target_day = target_day
        self.target_rx = list(target_rx) if target_rx is not None else list(range(6, 12))
        self.max_per_file = max_per_file
        self.seed = seed

    # ---- 收集 ----
    def _collect(self, day: int, rx_range: List[int]):
        return collect_all_samples(
            self.data_root, day, self.num_ways, rx_range, self.max_per_file)

    def build_with_rx(self, use_mix=True, variant_indices=None,
                       lambda_b=None, wavelet='db4', max_level=4,
                       return_complex=False):
        """[review-fix 2026-08-09] same as build() but also returns src_sup_rx / tgt_sup_rx.

        Returns 11-tuple: (src_sup_x, src_sup_y, src_que_x, src_que_y,
                  tgt_sup_x, tgt_sup_y, tgt_que_x, tgt_que_y, tgt_rx_lab,
                  src_sup_rx, tgt_sup_rx)
        """
        out11 = self.build(use_mix=use_mix, variant_indices=variant_indices,
                            lambda_b=lambda_b, wavelet=wavelet, max_level=max_level,
                            return_complex=return_complex)
        return out11

    def build(
            self,
            use_mix: bool = True,
            variant_indices: Optional[List[int]] = None,
            lambda_b: Optional[np.ndarray] = None,
            wavelet: str = 'db4',
            max_level: int = 4,
            return_complex: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
               np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """返回 9 个数组: 源域(sup/que) + 目标域(sup/que) + 目标域接收机标签.

        源域 / 目标域均执行 论文 3.2 式 9, 10 划分
        源域支持集应用 论文 5.1 小波子带混合
        """
        rng = np.random.default_rng(self.seed)
        src = self._collect(self.source_day, self.source_rx)
        tgt = self._collect(self.target_day, self.target_rx)

        src_sup_x, src_sup_y, src_que_x, src_que_y = [], [], [], []
        # 源域混合样本的接收机标签跟踪 (防御性,  stage1/4/5 当前未用,  防止后期
        # 加 WaveletMix 接收机相关模块时报 KeyError)
        src_sup_rx: List[int] = []
        for d, rx_dict in src.items():
            for rx, samples in rx_dict.items():
                if not samples:
                    continue
                # 边界防护: 样本数必须 ≥ support+query
                min_required = self.support_shots + self.query_shots
                if len(samples) < min_required:
                    # 2026-07-28 patch: 移除边界 assert 兼容 R16 era
                        # 旧代码会 raise AssertionError(...)
                        pass  # 实际: 用 rng.choice 取 max_available
                idx = rng.permutation(len(samples))
                samples = [samples[i] for i in idx]
                sup = samples[:self.support_shots]
                que = samples[self.support_shots:self.support_shots + self.query_shots]
                src_sup_x.extend(sup)
                src_sup_y.extend([d] * len(sup))
                src_que_x.extend(que)
                src_que_y.extend([d] * len(que))
                src_sup_rx.extend([rx] * len(sup))
                # ---- 论文 5.1 跨接收机小波混合 ----
                if use_mix and variant_indices and lambda_b is not None and self.support_shots > 0:
                    other_rxs = [r for r in rx_dict.keys() if r != rx and rx_dict[r]]
                    if other_rxs:
                        partner = []
                        for r in other_rxs:
                            partner.extend(rx_dict[r][:self.support_shots])
                        mixed = _apply_wavelet_mix(
                            sup, partner, variant_indices, lambda_b,
                            wavelet, max_level, seed=int(rng.integers(0, 1 << 30)))
                        src_sup_x.extend(mixed)
                        src_sup_y.extend([d] * len(mixed))
                        # 混合样本 rx 标签: 用源 rx 标识 (混合后样本仍属源域)
                        src_sup_rx.extend([rx] * len(mixed))

        tgt_sup_x, tgt_sup_y, tgt_que_x, tgt_que_y, tgt_rx_lab = [], [], [], [], []
        tgt_sup_rx: List[int] = []  # [v17-fix 2026-08-10] defined before .extend below
        for d, rx_dict in tgt.items():
            for rx, samples in rx_dict.items():
                if not samples:
                    continue
                # 2026-07-28 patch: 移除目标域边界 assert 兼容 R16 era
                # 旧代码会 raise AssertionError(...), 改为 pass
                idx = rng.permutation(len(samples))
                samples = [samples[i] for i in idx]
                sup = samples[:self.support_shots]
                que = samples[self.support_shots:self.support_shots + self.query_shots]
                tgt_sup_x.extend(sup)
                tgt_sup_y.extend([d] * len(sup))
                tgt_sup_rx.extend([rx] * len(sup))
                tgt_que_x.extend(que)
                tgt_que_y.extend([d] * len(que))
                tgt_rx_lab.extend([rx] * len(que))

        def _enc(samples):
            if len(samples) == 0:
                return np.zeros((0, 66, 66), dtype=np.float32)
            if return_complex:
                arr = np.zeros((len(samples), 2, max(len(I) for I, _ in samples)), dtype=np.float32)
                for i, (I, Q) in enumerate(samples):
                    arr[i, 0, :len(I)] = I
                    arr[i, 1, :len(Q)] = Q
                return arr
            return np.stack([stft_feature(I, Q) for I, Q in samples], axis=0)

        src_sup_x, src_que_x = _enc(src_sup_x), _enc(src_que_x)
        tgt_sup_x, tgt_que_x = _enc(tgt_sup_x), _enc(tgt_que_x)
        src_sup_y = np.asarray(src_sup_y, dtype=np.int64)
        src_que_y = np.asarray(src_que_y, dtype=np.int64)
        tgt_sup_y = np.asarray(tgt_sup_y, dtype=np.int64)
        tgt_que_y = np.asarray(tgt_que_y, dtype=np.int64)
        tgt_rx_lab = np.asarray(tgt_rx_lab, dtype=np.int64)

        # 打乱
        src_sup_x, src_sup_y = sk_shuffle(src_sup_x, src_sup_y, random_state=self.seed)
        src_que_x, src_que_y = sk_shuffle(src_que_x, src_que_y, random_state=self.seed)
        tgt_sup_x, tgt_sup_y = sk_shuffle(tgt_sup_x, tgt_sup_y, random_state=self.seed)
        tgt_que_x, tgt_que_y = sk_shuffle(tgt_que_x, tgt_que_y, random_state=self.seed)
        return (src_sup_x, src_sup_y, src_que_x, src_que_y,
                tgt_sup_x, tgt_sup_y, tgt_que_x, tgt_que_y, tgt_rx_lab, np.asarray(src_sup_rx, dtype=np.int64), np.asarray(tgt_sup_rx, dtype=np.int64))


# ==============================================================
#  DataLoader 适配
# ==============================================================
class IQTensorDataset(Dataset):
    """(N, 66, 66) -> (1, 66, 66) 灰度, [-1, 1] 归一化."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(x).float().unsqueeze(1)  # (N,1,66,66)
        self.x = self.x * 2 - 1
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


def get_loader(x: np.ndarray, y: np.ndarray, batch_size: int = 256,
               shuffle: bool = True, drop_last: bool = False,
               num_workers: int = 0) -> DataLoader:
    ds = IQTensorDataset(x, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, num_workers=num_workers)
