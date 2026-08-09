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
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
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
                 nperseg: int = 128, version: str = 'new') -> np.ndarray:
    """沿用 mycode 的 (66, 66) STFT 表征.

    2026-07-29 review 1: 显式定义频率截断约定, 避免后续开发者调试特征分布时产生歧义.

    约定 (FREQUENCY_TRUNCATION = 'I_65_PLUS_Q_1'):
        - I/Q 频谱各自 STFT  ->  65 频率点
        - 沿频率拼接  ->  combined (130, T)
        - 截取前 66 频率点  ->  out_freq (66, T)
                          =  I 通道全 65 频率 +  Q 通道第 1 个频率 (作为 I 通道的"直流锚点")
        - 改用 130 -> 66 下采样 (对称) 会改变所有 ckpt 特征分布, 破坏现有实验
        - 显式记录这个截断约定, 后续若改 IQ 通道对称方案需要重训 stage1-4

    实现:  I/Q 频谱沿频率拼接 → (130, T)  →  取前 66 频率 → (66, T)
           →  T < 66 时反射 pad 到 (66, 66),  T ≥ 66 时切片到 (66, 66)

    注:  历史版本 (改前) 用 np.tile 重复时间维, 256 点 IQ 实际 STFT 只 5 个时间点,
         92% 特征是 tile 冗余;  新版用标准切片 + 反射 pad, 100% 真实特征.
         13 个 ckpt 基于旧版训练,  加载新版 STFT 仍可运行但 ResNet 第一层卷积看到
         的分布变化,  性能可能 ±5% 浮动,  建议重训 stage1-4 最大化收益.

    2026-07-30 R16 canonical fig 9 复现: 加 version 参数
        - version='new' (默认): 上面讲的 reflect pad + 标准切片
        - version='old': 7/23 训 5 ablation 15-epoch + Full 15-epoch 用的版本
                         256 点 IQ STFT 后 np.tile 重复到 66 维时间
                         92% 是 tile 重复的"假特征",  但 ckpt 在这个特征分布上训的
                         必须用旧版 STFT 加载,  否则 K-shot 评估 ±14pp
        - ckpt 训时用哪个版本: 看 ckpt mtime (7/23 训用 old, 7/29+ 训用 new)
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
    # 显式截断: I 全 65 + Q 第 1 个频率 (IQ 通道不对称, 详见 docstring)
    out_freq = combined[:66, :]                        # (66, T) = I[0:65] + Q[0:1]
    T = out_freq.shape[1]
    if version == 'old':
        # 7/23 训 15-epoch ckpt 用的版本: tile 重复到 66 维时间
        if T >= 66:
            out = out_freq[:, :66]                          # (66, 66) 切片
        else:
            pad_w = 66 - T
            out = np.tile(out_freq, (1, (66 + T - 1) // T))[:, :66]  # tile 重复
    else:
        # 新版 (7/29+): 反射 pad / 标准切片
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
            stft_version: str = 'new',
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
        # 2026-07-30: STFT version flag for canonical R16 fig 9 reproduction
        # 'old' = 7/23 训 5 ablation 15-epoch + Full 15-epoch 用的版本 (np.tile 重复)
        # 'new' = 7/29+ 训 30-epoch v3 用的版本 (reflect pad)
        self.stft_version = stft_version

    # ---- 收集 ----
    def _collect(self, day: int, rx_range: List[int]):
        return collect_all_samples(
            self.data_root, day, self.num_ways, rx_range, self.max_per_file)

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
                    raise AssertionError(
                        f'设备 {d} 接收机 {rx} 样本数 {len(samples)} < '
                        f'support+query={min_required},  请减少 query_shots 或换数据集')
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
                        # 2026-07-29 review 2: 防 query 泄露
                        # 必须先对 partner_rxs 做同一种 permutation + sup-only 切片,
                        # 不能用 rx_dict[r][:support_shots] (会混进 query 样本)
                        # 违反少样本实验公平性约束
                        partner = []
                        for r in other_rxs:
                            r_samples = rx_dict[r]
                            if len(r_samples) < min_required:
                                continue  # 该 rx 样本不足, 跳过 (不混入 query)
                            r_idx = rng.permutation(len(r_samples))
                            r_samples_shuf = [r_samples[i] for i in r_idx]
                            r_sup = r_samples_shuf[:self.support_shots]
                            partner.extend(r_sup)
                        if partner:
                            mixed = _apply_wavelet_mix(
                                sup, partner, variant_indices, lambda_b,
                                wavelet, max_level, seed=int(rng.integers(0, 1 << 30)))
                            src_sup_x.extend(mixed)
                            src_sup_y.extend([d] * len(mixed))
                            # 混合样本 rx 标签: 用源 rx 标识 (混合后样本仍属源域)
                            src_sup_rx.extend([rx] * len(mixed))

        tgt_sup_x, tgt_sup_y, tgt_que_x, tgt_que_y, tgt_rx_lab = [], [], [], [], []
        # 2026-07-31 review-fix:  目标域 support 接收机标签 (跟 src_sup_rx 对称)
        # 之前 sampler 内部只维护 src_sup_rx,  目标域 support 接收机未跟踪
        # 现在需要 stage4 把 target_sup_rx 也拼到 train_rx 用来做真实 L_TA (rx=0 占位问题)
        tgt_sup_rx: List[int] = []
        for d, rx_dict in tgt.items():
            for rx, samples in rx_dict.items():
                if not samples:
                    continue
                # 目标域同样校验
                min_required = self.support_shots + self.query_shots
                if len(samples) < min_required:
                    raise AssertionError(
                        f'目标域 设备 {d} 接收机 {rx} 样本数 {len(samples)} < '
                        f'support+query={min_required}')
                idx = rng.permutation(len(samples))
                samples = [samples[i] for i in idx]
                sup = samples[:self.support_shots]
                que = samples[self.support_shots:self.support_shots + self.query_shots]
                tgt_sup_x.extend(sup)
                tgt_sup_y.extend([d] * len(sup))
                tgt_que_x.extend(que)
                tgt_que_y.extend([d] * len(que))
                tgt_rx_lab.extend([rx] * len(que))
                # 2026-07-31 review-fix:  target sup 接收机标签维护
                tgt_sup_rx.extend([rx] * len(sup))

        def _enc(samples):
            if len(samples) == 0:
                if return_complex:
                    return np.zeros((0, 2, 252), dtype=np.float32)  # 默认 IQ 长度 252
                return np.zeros((0, 66, 66), dtype=np.float32)
            if return_complex:
                # 2026-07-29 review 3: 复数 IQ 分支 (走 wavelet_generator 链路)
                # 不和 STFT 灰度 (走 RFEncoder 链路) 复用同一个 get_loader
                # 形状: (N, 2, max_len)  float32  (跟 src_sup_y int64 类型不冲突, 因为 y 是 label)
                arr = np.zeros((len(samples), 2, max(len(I) for I, _ in samples)), dtype=np.float32)
                for i, (I, Q) in enumerate(samples):
                    arr[i, 0, :len(I)] = I
                    arr[i, 1, :len(Q)] = Q
                return arr
            # STFT 灰度分支: (N, 66, 66)  ->  后续 IQTensorDataset -> (N, 1, 66, 66)
            return np.stack([stft_feature(I, Q, version=self.stft_version) for I, Q in samples], axis=0)

        src_sup_x, src_que_x = _enc(src_sup_x), _enc(src_que_x)
        tgt_sup_x, tgt_que_x = _enc(tgt_sup_x), _enc(tgt_que_x)
        src_sup_y = np.asarray(src_sup_y, dtype=np.int64)
        src_que_y = np.asarray(src_que_y, dtype=np.int64)
        tgt_sup_y = np.asarray(tgt_sup_y, dtype=np.int64)
        tgt_que_y = np.asarray(tgt_que_y, dtype=np.int64)
        tgt_rx_lab = np.asarray(tgt_rx_lab, dtype=np.int64)
        # 2026-07-31 review-fix:  暴露 src_sup_rx 供 stage1 等需要 (d, r) 原型维护的调用者使用
        # 之前 sampler 内部已维护 src_sup_rx (line 295 起 extend), 但没暴露
        src_sup_rx = np.asarray(src_sup_rx, dtype=np.int64)

        # 打乱
        src_sup_x, src_sup_y = sk_shuffle(src_sup_x, src_sup_y, random_state=self.seed)
        src_que_x, src_que_y = sk_shuffle(src_que_x, src_que_y, random_state=self.seed)
        tgt_sup_x, tgt_sup_y = sk_shuffle(tgt_sup_x, tgt_sup_y, random_state=self.seed)
        tgt_que_x, tgt_que_y = sk_shuffle(tgt_que_x, tgt_que_y, random_state=self.seed)
        # 关键 (review-fix):  src_sup_rx 用 same seed shuffle, 跟 src_sup_x/y 顺序对齐
        src_sup_rx = sk_shuffle(src_sup_rx, random_state=self.seed)
        # 2026-07-31 review-fix:  tgt_sup_rx 也用 same seed shuffle, 跟 tgt_sup_x/y 顺序对齐
        tgt_sup_rx = sk_shuffle(np.asarray(tgt_sup_rx, dtype=np.int64), random_state=self.seed)
        # 2026-07-31 review-fix:  也存到 instance 属性,  供 stage1 通过 sampler.src_sup_rx 访问
        # 不改 build() 9-tuple 返回签名,  避免影响 stage4/5 等其他 caller
        self.src_sup_rx = src_sup_rx
        # 2026-07-31 review-fix:  target sup rx 也暴露,  供 stage4 拼接 train_rx
        self.tgt_sup_rx = tgt_sup_rx
        return (src_sup_x, src_sup_y, src_que_x, src_que_y,
                tgt_sup_x, tgt_sup_y, tgt_que_x, tgt_que_y, tgt_rx_lab)


# ==============================================================
#  DataLoader 适配
# ==============================================================
class IQTensorDataset(Dataset):
    """(N, 66, 66) -> (1, 66, 66) 灰度, [-1, 1] 归一化.

    2026-07-31 review-fix:  可选 rx 参数,  供 stage1 等需要 (d, r) 原型维护的 caller 使用.
    向后兼容:  不传 rx 时仍返回 2-tuple (x, y).
    """

    def __init__(self, x: np.ndarray, y: np.ndarray, rx: np.ndarray = None):
        self.x = torch.from_numpy(x).float().unsqueeze(1)  # (N,1,66,66)
        self.x = self.x * 2 - 1
        self.y = torch.from_numpy(y).long()
        # 2026-07-31 review-fix:  rx 可选,  传了就返回 3-tuple
        self.rx = torch.from_numpy(rx).long() if rx is not None else None

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        if self.rx is not None:
            return self.x[idx], self.y[idx], self.rx[idx]
        return self.x[idx], self.y[idx]


def get_loader(x: np.ndarray, y: np.ndarray, batch_size: int = 256,
               shuffle: bool = True, drop_last: bool = False,
               num_workers: int = 0,
               rx: np.ndarray = None) -> DataLoader:
    """2026-07-31 review-fix:  rx 可选,  传了就返回 (x, y, rx) 3-tuple per batch."""
    ds = IQTensorDataset(x, y, rx=rx)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, num_workers=num_workers)
