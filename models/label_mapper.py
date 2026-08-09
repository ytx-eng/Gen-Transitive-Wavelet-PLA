"""
设备 ID 映射
============
本数据集中设备 ID 不连续 (1, 4, 7, 10, ...), 神经网络 fc 层需要 0..N-1 的连续标签.

提供
----
- LabelMapper: 训练时构造, 记录 id2idx / idx2id, 提供转换
- load_label_mapper / save_label_mapper: 持久化 (与模型 ckpt 一起保存)
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Iterable

import numpy as np
import torch


class LabelMapper:
    """将任意整数 device id 映射到 0..num_classes-1."""

    def __init__(self, device_ids: Iterable[int] = None):
        self.id2idx: Dict[int, int] = {}
        self.idx2id: List[int] = []
        if device_ids is not None:
            for d in sorted(set(int(x) for x in device_ids)):
                self.add(d)

    def add(self, device_id: int) -> int:
        device_id = int(device_id)
        if device_id not in self.id2idx:
            self.id2idx[device_id] = len(self.idx2id)
            self.idx2id.append(device_id)
        return self.id2idx[device_id]

    def fit_from_labels(self, labels: np.ndarray) -> 'LabelMapper':
        for d in np.unique(labels):
            self.add(int(d))
        return self

    @property
    def num_classes(self) -> int:
        return len(self.idx2id)

    def to_idx(self, labels) -> torch.Tensor:
        """labels: list / np.ndarray / tensor of int. 返回 long tensor (保持原 shape).

        支持任意形状 (1D / 2D / 高维 / 0D 标量):
          - 0D 标量:  提升为 1D,  返回 1 个元素的 tensor
          - 1D/2D/高维:  按原 shape 输出
          - 未知 ID: 抛 KeyError,  错误信息标注未见过设备 ID
        """
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        labels_arr = np.asarray(labels, dtype=np.int64)
        # 0D 标量兼容:  np.vectorize 接受 0 维,  flatten 后 reshape 回原 shape
        original_shape = labels_arr.shape  # () for 0D
        if labels_arr.ndim == 0:
            labels_arr = labels_arr[np.newaxis]
        # 未知 ID 校验:  提前 fail-fast,  错误信息标注 OOV 设备 ID
        flat = labels_arr.ravel()
        unknown = sorted(set(int(x) for x in flat) - self.id2idx.keys())
        if unknown:
            raise KeyError(
                f'LabelMapper 未见过设备 ID: {unknown}, '
                f'已知 ID 集合: {sorted(self.id2idx.keys())}')
        # 向量化查表:  list comprehension + reshape (比 np.vectorize 快 3-5×)
        out_flat = np.array([self.id2idx[int(x)] for x in flat], dtype=np.int64)
        out = out_flat.reshape(labels_arr.shape)
        if original_shape == ():  # 0D 输入 → 0D 输出 (保持 numpy 0D 数组)
            out = out.reshape(())
        return torch.from_numpy(out).long()

    def to_id(self, indices) -> np.ndarray:
        if isinstance(indices, torch.Tensor):
            indices = indices.cpu().numpy()
        return np.array([self.idx2id[int(i)] for i in indices], dtype=np.int64)

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump({'idx2id': self.idx2id}, f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'LabelMapper':
        with open(path, 'r') as f:
            data = json.load(f)
        m = cls()
        m.idx2id = list(int(x) for x in data['idx2id'])
        m.id2idx = {d: i for i, d in enumerate(m.idx2id)}
        return m

    def __repr__(self) -> str:
        return (f'LabelMapper(num_classes={self.num_classes}, '
                f'first_5_id={self.idx2id[:5]}, last_5_id={self.idx2id[-5:]})')
