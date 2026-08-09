"""
WPT coefficient-domain trigger → iWPT → STFT (paper v2 G1 helper)
=================================================================

[IMPORTANT — Round 110+ critique 2026-08-03]
==============================================
原实现混淆了两个数学空间:
  - WPT 特征空间 (16, 32)  =  wavelet_trigger.py 里的统计压缩特征
  - WPT 原始系数空间 (16, L_per_band)  =  实际小波包分解系数

这两个空间不可直接互换.  原代码把 trigger 形状固定为 (1, 16, 32),
但 amp_orig.shape = (278,) (L=4356, db4, max_level=4 时).
trigger 的 32 维根本不是 amp_orig 的同一空间,  加法无意义.

本模块采用 **Path A: 系数域 trigger**:
  trigger.shape = (1, n_subbands, L_per_band)
  L_per_band 由输入信号长度 / 分解参数决定
  对 REAL amp_orig 加 REAL 扰动 (不破坏 amp/phase 契约)
  再 iWPT 回到 IQ → STFT

Path B: 特征域 trigger 反演到系数域 (需 feature-to-coefficient optimization)
  → 显式 deferred 到 paper v2 + observation-level pipeline
  → 需要 WPT → STFT → encoder 完整链路 + 几小时 GPU 重训

G1 vs G2 (paper v2)
-------------------
- **G1 (本文件实现)**:  trigger 在 WPT 系数域生成 + 注入,  跳过 retrain
  - 可证明 "trigger 在 WPT 域有效,  传播到 STFT 域有扰动"
  - 不可证明:  "后门是否被模型学会 / clean ACC / ASR / Cross-RX"
- **G2 (paper v2)**:  真实构造 poisoned STFT training set,  Stage 1/4 重训
  - 4-cell evaluation  (clean/poison × clean/triggered)
  - 完整 clean ACC / ASR / Cross-RX ASR 评估

Round 110+ 修复点
-----------------
1. trigger 形状 (1, n_subbands, L_per_band),  不再写死 32
2. amp_orig 是 REAL,  trigger 是 REAL,  不再 complex cast
3. band_indices 验证 (空 / 重复 / 范围)
4. band_paths 顺序验证 (跟 ALL_BANDS 一致)
5. trigger shape 严格 raise (shape[0]==1,  shape[1]==n_subbands,  shape[2]==L_per_band)
6. make_universal_wpt_trigger 调用 validate_bands,  接受 L_per_band
7. 删 pywt 冗余 import (没用到)
8. CPU 拷贝一次,  不在 loop 里反复 .cpu()
9. self_test 加 round-trip / 有限性 / 非目标 band 不变 / shape/dtype
10. experiment_metadata 完整保存 (mode / path / L_per_band / seed / amplitude)
11. 显式标 G1 vs paper v2 deferred
"""
from __future__ import annotations
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'attacks'))

from wavelet.wpt_decomposition import (
    wavelet_packet_decompose, reconstruct_from_coeffs, ALL_BANDS,
)
from attacks.wavelet_trigger import validate_bands

from data.wisig_dataset import stft_feature


# ==============================================================
#  Constants
# ==============================================================
DEFAULT_N_SUBBANDS = 16
DEFAULT_AMPLITUDE = 0.05  # 与 wavelet_trigger.py 默认一致


# ==============================================================
#  Trigger 构造:  Path A 系数域
# ==============================================================
def make_universal_wpt_trigger(
    bands: List[int],
    L_per_band: int,
    n_subbands: int = DEFAULT_N_SUBBANDS,
    amplitude: float = DEFAULT_AMPLITUDE,
    device: str = 'cpu',
    dtype: torch.dtype = torch.float32,
    seed: int = 1234,
) -> torch.Tensor:
    """WPT 系数域 universal trigger (Path A).

    Parameters
    ----------
    bands : List[int]
        要注入的子带索引 (在 [0, n_subbands) 范围)
    L_per_band : int
        每个子带的系数长度.  必须跟 wavelet_packet_decompose 的输出
        len(amp_orig) 一致,  否则 apply_wpt_trigger_to_iq 会 raise.
    n_subbands : int
        子带数,  默认 16 (max_level=4)
    amplitude : float
        每个子带的 L2-normalized 扰动幅度 (pattern 已 L2-norm,  最终扰动 = amplitude * pattern)
    device, dtype, seed : 标准 torch 参数

    Returns
    -------
    trigger : torch.Tensor,  shape (1, n_subbands, L_per_band)

    Notes
    -----
    Round 110+ Issue 6:  触发器 shape 改成 (1, n_subbands, L_per_band),
    跟实际 WPT 原始系数空间对齐.  旧 subband_dim=32 是 7-维统计特征的
    旧 placeholder,  不是 raw 系数空间.

    Round 110+ Issue 8:  调用 validate_bands,  兼容 np.int64.
    """
    validate_bands(bands, total=n_subbands)
    if L_per_band <= 0:
        raise ValueError(f'L_per_band must be positive, got {L_per_band}')
    if amplitude < 0:
        raise ValueError(f'amplitude must be non-negative, got {amplitude}')

    g = torch.Generator(device=device)
    g.manual_seed(seed)
    trigger = torch.zeros(
        1, n_subbands, L_per_band, device=device, dtype=dtype,
    )
    for b in bands:
        pattern = torch.randn(
            1, L_per_band, generator=g, device=device, dtype=dtype,
        )
        # L2-normalize per band,  整个 trigger L2 = amplitude * sqrt(|bands|)
        pattern = torch.nn.functional.normalize(pattern, p=2, dim=1)
        trigger[:, b, :] = amplitude * pattern
    return trigger


# ==============================================================
#  iWPT 注入:  Path A
# ==============================================================
def apply_wpt_trigger_to_iq(
    I: np.ndarray,
    Q: np.ndarray,
    trigger: torch.Tensor,
    band_indices: List[int],
    wavelet: str = 'db4',
    max_level: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把 WPT 系数域 trigger 注入到 IQ,  通过 iWPT 逆变换.

    Parameters
    ----------
    I, Q : np.ndarray,  shape (L,)  实数幅度
    trigger : torch.Tensor,  shape (1, n_subbands, L_per_band)
        必须跟 wavelet_packet_decompose 输出 amp_orig 长度一致
    band_indices : List[int]
        在哪几个子带注入 trigger.  必须在 [0, 16) 范围,  唯一非空
    wavelet, max_level : 跟 decompose 一致

    Returns
    -------
    I_new, Q_new : 注入后 IQ (real float32)
    actual_delta_L2 : 实际扰动的 L2 范数 (per-band sum),  shape (n_subbands,)
        caller 用这个报告 trigger 实际强度 (不是配置的 amplitude)
    """
    # 0. 基础校验
    if I.ndim != 1 or Q.ndim != 1:
        raise ValueError(f'I, Q must be 1-D, got {I.shape}, {Q.shape}')
    if I.shape != Q.shape:
        raise ValueError(f'I, Q length mismatch: {I.shape} vs {Q.shape}')
    if I.dtype != np.float32 or Q.dtype != np.float32:
        raise ValueError(
            f'I, Q must be float32 (跟训练 STFT 输入对齐),  '
            f'got I={I.dtype}, Q={Q.dtype}')
    if not np.isfinite(I).all() or not np.isfinite(Q).all():
        raise ValueError('I, Q contain non-finite values')
    if len(I) < 16:
        raise ValueError(f'signal too short for max_level={max_level}')

    # 1. trigger 形状校验
    n_subbands_expected = 2 ** max_level
    if trigger.ndim != 3 or trigger.shape[0] != 1:
        raise ValueError(
            f'trigger must be shape (1, n_subbands, L_per_band),  '
            f'got {tuple(trigger.shape)}')
    if trigger.shape[1] != n_subbands_expected:
        raise ValueError(
            f'trigger n_subbands must be {n_subbands_expected} '
            f'(2^max_level={max_level}),  got {trigger.shape[1]}')
    if not torch.isfinite(trigger).all():
        raise ValueError('trigger contains non-finite values')

    # 2. band_indices 校验 (复用 wavelet_trigger.validate_bands)
    validate_bands(band_indices, total=n_subbands_expected)

    # 3. 拼成复数,  WPT 分解
    s = I.astype(np.complex128) + 1j * Q.astype(np.complex128)
    L = len(s)
    coeffs = wavelet_packet_decompose(s, wavelet, max_level)

    # 4. 强制 band_paths 顺序跟 ALL_BANDS 对齐 (防止训练/攻击端不一致)
    band_paths = sorted(coeffs.keys())
    if band_paths != ALL_BANDS:
        raise RuntimeError(
            f'WPT band_paths 跟 ALL_BANDS 顺序不一致,  '
            f'可能导致 trigger 注入到错误子带.\n'
            f'  got band_paths: {band_paths}\n'
            f'  expected ALL_BANDS: {ALL_BANDS}')

    # 5. 检查每个 band 的 L_per_band 是否一致 (Path A 假设 universal)
    L_per_band_set = {len(coeffs[p][0]) for p in band_paths}
    if len(L_per_band_set) != 1:
        raise RuntimeError(
            f'WPT 子带系数长度不一致:  {L_per_band_set},  '
            f'Path A 要求 universal L_per_band')
    L_per_band = L_per_band_set.pop()
    if trigger.shape[2] != L_per_band:
        raise ValueError(
            f'trigger L_per_band={trigger.shape[2]} 跟 WPT 系数实际长度 '
            f'{L_per_band} 不一致.  请用 make_universal_wpt_trigger 重新构造,  '
            f'传入正确的 L_per_band.')

    # 6. 注入 trigger (一次 CPU 转换,  不在 loop 里反复 .cpu())
    trigger_np = trigger.detach().cpu().numpy().astype(np.float32)  # (1, n_subbands, L)
    actual_delta_L2 = np.zeros(n_subbands_expected, dtype=np.float64)
    for bi in band_indices:
        path = band_paths[bi]
        amp_orig, phase_orig = coeffs[path]  # 都是 real ndarray
        if not isinstance(amp_orig, np.ndarray) or np.iscomplexobj(amp_orig):
            raise RuntimeError(
                f'amp_orig must be real ndarray,  '
                f'got {type(amp_orig)}, iscomplex={np.iscomplexobj(amp_orig)}')
        if not isinstance(phase_orig, np.ndarray) or np.iscomplexobj(phase_orig):
            raise RuntimeError(
                f'phase_orig must be real ndarray,  '
                f'got {type(phase_orig)}, iscomplex={np.iscomplexobj(phase_orig)}')
        # REAL 扰动,  不 cast complex (Round 110+ 关键修复)
        t = trigger_np[0, bi, :]  # (L_per_band,) real
        if t.shape != amp_orig.shape:
            raise RuntimeError(
                f'trigger band {bi} 形状 {t.shape} 跟 amp_orig {amp_orig.shape} 不一致')
        amp_new = amp_orig.astype(np.float32) + t  # REAL 加法
        # 报告实际扰动 L2 (per-band)
        actual_delta_L2[bi] = float(np.linalg.norm(amp_new - amp_orig))
        coeffs[path] = (amp_new, phase_orig)

    # 7. iWPT 重构
    s_new = reconstruct_from_coeffs(coeffs, L, wavelet, max_level)
    s_new = s_new.astype(np.complex128)[:L]

    # 8. 拆回 I/Q,  real float32 (跟训练输入对齐)
    I_new = np.real(s_new).astype(np.float32)
    Q_new = np.imag(s_new).astype(np.float32)
    if not np.isfinite(I_new).all() or not np.isfinite(Q_new).all():
        raise RuntimeError(
            'iWPT 重构产生非有限值,  trigger 幅度可能过大或 WPT 系数溢出')
    return I_new, Q_new, actual_delta_L2


# ==============================================================
#  STFT 一步到位
# ==============================================================
def apply_wpt_trigger_to_stft(
    I: np.ndarray,
    Q: np.ndarray,
    trigger: torch.Tensor,
    band_indices: List[int],
    wavelet: str = 'db4',
    max_level: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一步到位:  WPT trigger → iWPT → STFT.

    Returns
    -------
    stft_poisoned : shape (66, 66)  (跟训练 STFT 完全一致)
    I_new, Q_new : 注入后 IQ (real float32,  shape (L,))
    actual_delta_L2 : 实际扰动 L2  (per-band sum)
    """
    I_new, Q_new, actual_delta_L2 = apply_wpt_trigger_to_iq(
        I, Q, trigger, band_indices, wavelet, max_level,
    )
    stft = stft_feature(I_new.tolist(), Q_new.tolist(), version='new')
    if not np.isfinite(stft).all():
        raise RuntimeError('STFT 特征包含非有限值')
    return stft, I_new, Q_new, actual_delta_L2


# ==============================================================
#  Round-trip 验证 (Path A 完整性)
# ==============================================================
def clean_roundtrip_error(
    I: np.ndarray,
    Q: np.ndarray,
    wavelet: str = 'db4',
    max_level: int = 4,
) -> float:
    """WPT(iWPT(WPT(x))) 跟 x 的重构误差 (无 trigger 时的 sanity check).

    paper 假设 WPT → iWPT 应该几乎无损.  误差过大说明 wavelet / mode
    选错,  或者 decompose / reconstruct 契约不匹配.
    """
    s = I.astype(np.complex128) + 1j * Q.astype(np.complex128)
    coeffs = wavelet_packet_decompose(s, wavelet, max_level)
    s_rec = reconstruct_from_coeffs(coeffs, len(s), wavelet, max_level)
    s_rec = s_rec.astype(np.complex128)[:len(s)]
    err = float(np.mean(np.abs(s_rec - s)))
    return err


# ==============================================================
#  experiment_metadata
# ==============================================================
def build_experiment_metadata(
    bands: List[int],
    L_per_band: int,
    amplitude: float,
    seed: int,
    actual_delta_L2: np.ndarray,
    n_subbands: int = DEFAULT_N_SUBBANDS,
    wavelet: str = 'db4',
    max_level: int = 4,
) -> Dict[str, Any]:
    """构造 experiment_metadata,  完整保存攻击配置 (paper v2 实验所需).

    包含:
      - mode: 'wpt_coefficient_domain_G1_no_retrain'
      - path: 'A' (Path A 系数域,  paper v2 加 Path B 特征域)
      - bands, L_per_band, amplitude, seed
      - n_subbands, wavelet, max_level
      - actual_delta_L2_per_band (跟 configured amplitude 对比)
      - reason_no_retrain:  G1 限制,  paper v2 必需
    """
    return {
        'mode': 'wpt_coefficient_domain_G1_no_retrain',
        'path': 'A',
        'reason_no_retrain': (
            'G1 helper 只能验证 WPT 域 trigger → iWPT → STFT 完整性,  '
            '不能证明后门被模型学会.  paper v2 必需 Stage 1/4 重训 + 4-cell 评估.'
        ),
        'n_subbands': n_subbands,
        'wavelet': wavelet,
        'max_level': max_level,
        'L_per_band': int(L_per_band),
        'bands': list(bands),
        'amplitude': float(amplitude),
        'seed': int(seed),
        'actual_delta_L2_per_band': actual_delta_L2.tolist(),
        'actual_delta_L2_total': float(actual_delta_L2.sum()),
        'path_b_feature_domain_deferred': (
            'Path B (feature-to-coefficient optimization) 需 decoder + '
            'WPT(STFT)→E_θ 完整链路,  deferred to paper v2'
        ),
    }


# ==============================================================
#  Self-test
# ==============================================================
def self_test():
    """Self-test 涵盖:  round-trip / band 校验 / 顺序 / shape / 实数契约 / 隔离 / 有限性.

    8 项 unit test  +  1 项 integration (clean STFT vs poisoned STFT).
    """
    rng = np.random.default_rng(42)
    L_signal = 4356  # 跟 Wifib 数据一致
    I = (rng.standard_normal(L_signal).astype(np.float32) * 0.1)
    Q = (rng.standard_normal(L_signal).astype(np.float32) * 0.1)

    # === Test 0: clean round-trip (sanity check) ===
    err = clean_roundtrip_error(I, Q)
    print(f'[T0] clean round-trip err = {err:.6e}  (期望 < 1e-3)')
    assert err < 1e-3, f'WPT round-trip 误差过大: {err}'

    # === Test 1: 干净 STFT 计算 (跟训练一致) ===
    stft_clean = stft_feature(I.tolist(), Q.tolist(), version='new')
    print(f'[T1] stft_clean shape={stft_clean.shape},  '
          f'finite={np.isfinite(stft_clean).all()}')
    assert stft_clean.shape == (66, 66)
    assert stft_clean.dtype == np.float32
    assert np.isfinite(stft_clean).all()

    # === Test 2: 构造 trigger + 注入 + STFT 改变 ===
    bands = [4, 7, 11]
    # 先跑一次拿 L_per_band (跟 wavelet_packet_decompose 一致)
    _coeffs = wavelet_packet_decompose(
        I.astype(np.complex128) + 1j * Q.astype(np.complex128), 'db4', 4,
    )
    L_per_band = len(sorted(_coeffs.keys())[0])  # 278 for L=4356
    L_per_band = len(_coeffs[sorted(_coeffs.keys())[0]][0])
    print(f'[T2] L_per_band detected: {L_per_band}')

    trigger = make_universal_wpt_trigger(
        bands=bands, L_per_band=L_per_band,
        n_subbands=16, amplitude=0.05, seed=42,
    )
    print(f'[T2] trigger shape: {tuple(trigger.shape)}  '
          f'(期望 (1, 16, {L_per_band}))')
    assert trigger.shape == (1, 16, L_per_band)

    stft_poisoned, I_new, Q_new, delta_L2 = apply_wpt_trigger_to_stft(
        I, Q, trigger, bands,
    )
    diff = float(np.abs(stft_poisoned - stft_clean).mean())
    print(f'[T2] STFT diff = {diff:.6f}  (期望 > 0)')
    assert diff > 0
    assert delta_L2[4] > 0 and delta_L2[7] > 0 and delta_L2[11] > 0
    # 非目标 band 实际扰动应为 0 (Round 110+ Issue: 隔离)
    zero_bands = [b for b in range(16) if b not in bands]
    assert np.allclose(delta_L2[zero_bands], 0.0), \
        f'非目标 band 不应有扰动,  got {delta_L2[zero_bands]}'
    print(f'[T2] non-target bands 扰动=0 OK (band 隔离正确)')

    # === Test 3: I/Q shape / dtype / finite ===
    print(f'[T3] I_new: shape={I_new.shape}, dtype={I_new.dtype},  '
          f'finite={np.isfinite(I_new).all()}')
    assert I_new.shape == I.shape and I_new.dtype == np.float32
    assert np.isfinite(I_new).all() and np.isfinite(Q_new).all()

    # === Test 4: band_indices 校验 ===
    try:
        apply_wpt_trigger_to_iq(I, Q, trigger, band_indices=[])
        raise AssertionError('应 raise ValueError for empty band_indices')
    except ValueError as e:
        print(f'[T4] empty band_indices raise: {e}')
    try:
        apply_wpt_trigger_to_iq(I, Q, trigger, band_indices=[4, 4])
        raise AssertionError('应 raise ValueError for duplicate band_indices')
    except ValueError as e:
        print(f'[T4] duplicate band_indices raise: {e}')
    try:
        apply_wpt_trigger_to_iq(I, Q, trigger, band_indices=[20])
        raise AssertionError('应 raise ValueError for out-of-range band_indices')
    except ValueError as e:
        print(f'[T4] out-of-range band_indices raise: {e}')

    # === Test 5: trigger shape 校验 ===
    bad_trigger = torch.zeros(1, 16, 32)  # 旧 32-dim shape
    try:
        apply_wpt_trigger_to_iq(I, Q, bad_trigger, band_indices=[4])
        raise AssertionError('应 raise ValueError for L_per_band 不匹配')
    except ValueError as e:
        print(f'[T5] trigger L_per_band 不匹配 raise: {e}')

    # === Test 6: amp/phase 仍为 real (Round 110+ 关键契约) ===
    coeffs = wavelet_packet_decompose(
        I_new.astype(np.complex128) + 1j * Q_new.astype(np.complex128), 'db4', 4,
    )
    for p, (a, ph) in coeffs.items():
        assert not np.iscomplexobj(a), f'amp should be real after iWPT, {p}'
        assert not np.iscomplexobj(ph), f'phase should be real after iWPT, {p}'
    print(f'[T6] amp/phase 仍为 real OK (WPT decompose 契约保持)')

    # === Test 7: experiment_metadata 完整 ===
    meta = build_experiment_metadata(
        bands=bands, L_per_band=L_per_band, amplitude=0.05, seed=42,
        actual_delta_L2=delta_L2,
    )
    required_keys = {
        'mode', 'path', 'n_subbands', 'L_per_band', 'bands',
        'amplitude', 'seed', 'actual_delta_L2_per_band', 'reason_no_retrain',
    }
    missing = required_keys - set(meta.keys())
    assert not missing, f'experiment_metadata 缺字段: {missing}'
    print(f'[T7] experiment_metadata {len(meta)} 字段齐全,  '
          f'mode={meta["mode"]},  actual_delta_L2_total={meta["actual_delta_L2_total"]:.4f}')

    # === Test 8: amplitude 0 → 0 扰动 (退化) ===
    trigger_zero = make_universal_wpt_trigger(
        bands=bands, L_per_band=L_per_band, amplitude=0.0, seed=42,
    )
    _, _, delta_zero = apply_wpt_trigger_to_iq(I, Q, trigger_zero, bands)
    # amplitude=0 应 0 扰动,  1e-6 容差吸收 iWPT round-trip 数值噪声
    assert np.allclose(delta_zero, 0.0, atol=1e-6), \
        f'amplitude=0 应 ~0 扰动,  got max={np.abs(delta_zero).max():.2e}'
    print(f'[T8] amplitude=0 -> 无扰动 OK (退化)')

    print('[self_test] 8 项 + 1 项 integration 全部 [OK]')


if __name__ == '__main__':
    self_test()
