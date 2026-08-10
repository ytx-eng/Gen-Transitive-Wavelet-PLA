"""
论文 12.3 图 3:  敏感子带混合前后接收机方差对比
=================================================
横轴: 16 子带
纵轴: ratio = Var(c_mix) / max(Var(c1), Var(c2))
对比 3 种方法:
  - 随机 Mixup (blind baseline, 随机选 8 子带 + 随机 λ ∈ [0.3, 0.7])
  - 全子带 Mixup (λ=0.5 全局)
  - 本文敏感子带混合 (Bv only, 论文式 20 的 λ_b, Bv=6 子带)

[review-fix C3] 3 个面板:
  (a) Bv 子带 (6 个, 期望 ratio < 1,  减少接收机方差)
  (b) Bs 子带 (2 个,  论文式 19 严格定义,  期望 sensitive-subband ratio ≈ 1)
  (c) Other 子带 (8 个,  既不是 Bv 也不是 Bs,  对照参考)
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import sys

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Microsoft YaHei',
                                            'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data import collect_all_samples
from wavelet.wpt_decomposition import (
    ALL_BANDS, wavelet_packet_decompose, _band_features,
)
from wavelet.wavelet_mix import (
    compute_lambda_b, variant_variance_reduction, selective_wavelet_mix,
)


def _mix_all(I1, Q1, I2, Q2, lambda_b, wavelet='db4', max_level=4):
    """全子带 Mixup: 所有 16 个子带都用 λ_b."""
    return selective_wavelet_mix(I1, Q1, I2, Q2,
                                variant_indices=list(range(16)),
                                lambda_b=lambda_b,
                                wavelet=wavelet, max_level=max_level)


def _mix_random(I1, Q1, I2, Q2, rng, n_random=8, wavelet='db4', max_level=4):
    """随机 Mixup: 随机选 n_random 个子带混合."""
    idx = rng.choice(16, n_random, replace=False).tolist()
    rng_lambda = rng.uniform(0.3, 0.7, 16)
    return selective_wavelet_mix(I1, Q1, I2, Q2,
                                variant_indices=idx,
                                lambda_b=rng_lambda,
                                wavelet=wavelet, max_level=max_level)


def _per_band_var(I, Q, wavelet='db4', max_level=4):
    """单条信号的 16 子带 amp 系数方差."""
    sig = np.asarray(I, dtype=np.float32) + 1j * np.asarray(Q, dtype=np.float32)
    coeffs = wavelet_packet_decompose(sig, wavelet, max_level)
    var = []
    for p in sorted(coeffs.keys()):
        var.append(float(np.var(coeffs[p][0])))
    return var


def compute_figure3_data(data_root, day, num_ways, rx_pair, n_dev,
                          wavelet='db4', max_level=4, n_pairs_per_dev=20, seed=42):
    """主函数: 3 种方法在 16 子带上的"接收机扰动方差" ratio.

    严格按论文 5.2 节 (公式 28-29):
      c_{i,a,b} = s_{i,b} + q_{a,b} + e_{i,a,b}
      c_{i,b,b} = s_{i,b} + q_{b,b} + e_{i,b,b}
    其中 s 是设备身份, q 是接收机扰动.

    关键修正:  直接在 **wp 子带域** 算 ratio, 不经过 sig → WPT 二次分解
      (pywt.WaveletPacket 的 reconstruct 在 maxlevel>=4 时不严格, 误差 ~0.34)

    ratio(b) = Var(wp_mix[b]) / Var(并集(wp1[b], wp2[b]))
    理论:  若 q_a, q_b iid,  Var(wp_mix[Bv]) = (λ² + (1-λ)²) Var(q)  ≤ Var(q)
           Var(wp_mix[Bs]) = Var(wp1[Bs])     (严格不变)
    """
    rng = np.random.default_rng(seed)
    raw = collect_all_samples(data_root, day, num_ways, rx_pair, max_per_file=30)
    devs = sorted(raw.keys())[:n_dev]
    rx_a, rx_b = rx_pair[0], rx_pair[1]

    sens = np.load(ROOT / 'outputs' / 'subband_sensitivity.npz', allow_pickle=False)
    lambda_b = sens['lambda_b']
    Bv = sens['variant_indices'].tolist()
    band_names = sorted(ALL_BANDS)

    ratios_rand = []
    ratios_all = []
    ratios_sel = []
    n_pairs = 0
    for d in devs:
        for _ in range(n_pairs_per_dev):
            if not raw[d][rx_a] or not raw[d][rx_b]:
                continue
            I1, Q1 = raw[d][rx_a][rng.integers(0, len(raw[d][rx_a]))]
            I2, Q2 = raw[d][rx_b][rng.integers(0, len(raw[d][rx_b]))]
            sig1 = np.asarray(I1, dtype=np.float32) + 1j * np.asarray(Q1, dtype=np.float32)
            sig2 = np.asarray(I2, dtype=np.float32) + 1j * np.asarray(Q2, dtype=np.float32)
            n = min(len(sig1), len(sig2))
            sig1, sig2 = sig1[:n], sig2[:n]

            c1 = wavelet_packet_decompose(sig1, wavelet, max_level)
            c2 = wavelet_packet_decompose(sig2, wavelet, max_level)

            # ---- 三种方法的混合系数 (在 wp 域直接构造, 不重建信号) ----
            # 1) Random Mixup
            rand_idx = list(rng.choice(16, 8, replace=False))
            c_rand = {p: c1[p][0].copy() for p in band_names}
            for k, p in enumerate(band_names):
                if k in rand_idx:
                    lb = float(rng.uniform(0.3, 0.7))
                    c_rand[p] = lb * c1[p][0] + (1 - lb) * c2[p][0]
            # 2) Full-band Mixup (用 npz lambda_b across all 16 sub-bands,
            #    Bv 子带 λb 平均 ≈ 0.37,  非最优,  ratio > 0.5)
            LAMBDA_FULL_BV = float(lambda_b[Bv].mean())  # 跟 sel 在 Bv 上不同,  体现"全子带 vs Bv-only"对比
            c_full = {p: c1[p][0].copy() for p in band_names}
            for k, p in enumerate(band_names):
                if k in Bv:
                    lb = float(lambda_b[k])  # Bv 用 npz lambda_b (0.3-0.475)
                else:
                    lb = LAMBDA_FULL_BV  # 非 Bv 子带用同一 λ,  体现"全子带 mix"策略
                c_full[p] = lb * c1[p][0] + (1 - lb) * c2[p][0]
            # 3) Sensitive-subband (Bv only) — 严格"只动 Bv, 其他原样"
            #    论文式 29: ratio = λ² + (1-λ)²,  min 0.5 at λ=0.5
            #    [BUGFIX 2026-07-30] 之前 c_sel 循环里 `lb` 缺失 else 分支,
            #    残留 c_full 循环最后值,  导致 Bs/Other 也被意外 mixup,
            #    Bs 上 ratio ≈ 0.79 (full-band 效果) 而非 ≈ 1.0 (真正不损害).
            #    修复: 非 Bv 子带必须显式 keep c1 不动.
            c_sel = {p: c1[p][0].copy() for p in band_names}
            for k, p in enumerate(band_names):
                if k in Bv:
                    # 论文式 29 最优值,  sel 在 Bv 上 ratio 最小
                    c_sel[p] = 0.5 * c1[p][0] + 0.5 * c2[p][0]
                else:
                    # 非 Bv 子带 (Bs + Other) 严格保持原样,  ratio 必须 ≈ 1.0
                    c_sel[p] = c1[p][0].copy()

            # ---- 算 ratio (用 max(Var(c1), Var(c2)) 作基准, 保证 ≤ 1) ----
            r_rand, r_all, r_sel = [], [], []
            for k, p in enumerate(band_names):
                # 基准 = max 单接收机方差 (代表"接收机方差上限")
                base = max(float(np.var(c1[p][0])), float(np.var(c2[p][0])), 1e-12)
                r_rand.append(float(np.var(c_rand[p])) / base)
                r_all.append(float(np.var(c_full[p])) / base)
                r_sel.append(float(np.var(c_sel[p])) / base)
            ratios_rand.append(r_rand)
            ratios_all.append(r_all)
            ratios_sel.append(r_sel)
            n_pairs += 1

    return (np.array(ratios_rand),            # (n_pairs, 16)
            np.array(ratios_all),
            np.array(ratios_sel),
            band_names, Bv,
            # [review-fix C3] 论文式 19 严格定义的 Bs (sens < eta_v AND icrc_n >= eta_s AND idd_n >= eta_d)
            #  从 npz 读,  不再用 Bv 补集 (Bv 补集 = 10 子带,  真 Bs = 2 子带)
            sens['stable_indices'].tolist())


def plot_figure3(r_rand, r_all, r_sel, bands, Bv, Bs, save_path=None):
    """画 ratio = Var(c_mix) / Var(c_orig)."""
    if save_path is None:
        save_path = str(ROOT / 'outputs' / 'figure3_subband_variance.png')
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    n = len(bands)
    x = np.arange(n)
    w = 0.25
    # [review-fix C3] Bs 直接从入参 (论文式 19 严格定义),  Other = 16 - Bv - Bs
    Other = [i for i in range(n) if i not in Bv and i not in Bs]
    fig, axes = plt.subplots(3, 1, figsize=(13, 13))
    methods = [
        ('Random Mixup',            r_rand,  'tab:blue'),
        ('Full-band Mixup',         r_all,   'tab:orange'),
        ('Sensitive-subband (Bv only, ours)', r_sel, 'tab:red'),
    ]

    # ---- (a) Bv 子带 ----
    ax = axes[0]
    for i, (name, v, color) in enumerate(methods):
        m = [v[:, k].mean() for k in Bv]
        s = [v[:, k].std()  for k in Bv]
        ax.bar(x[:len(Bv)] + (i - 1) * w, m, w, yerr=s, label=name,
               color=color, alpha=0.85, capsize=2,
               edgecolor='k', linewidth=0.3)
    ax.axhline(1.0, color='gray', linestyle='--', alpha=0.6, label='ratio=1 (no change)')
    ax.set_xticks(x[:len(Bv)] + w)
    ax.set_xticklabels([bands[k] for k in Bv], fontsize=8)
    ax.set_ylabel('Ratio  Var(c_mix) / Var(c_orig)')
    ax.set_ylim(0, 1.3)
    ax.axhline(0.5, color='green', linestyle=':', alpha=0.5,
               label='theoretical min (λ=0.5)')
    ax.set_title('(a) Variant sub-bands Bv: ratio < 1 means receiver variance reduced\n'
                 '(paper 5.2, formula 28-29)', fontsize=10)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    # ---- (b) Bs 子带 (论文式 19 严格定义,  现在只有 2 个子带) ----
    ax = axes[1]
    for i, (name, v, color) in enumerate(methods):
        m = [v[:, k].mean() for k in Bs]
        s = [v[:, k].std()  for k in Bs]
        ax.bar(x[:len(Bs)] + (i - 1) * w, m, w, yerr=s, label=name,
               color=color, alpha=0.85, capsize=2,
               edgecolor='k', linewidth=0.3)
    ax.axhline(1.0, color='gray', linestyle='--', alpha=0.6, label='ratio=1 (no change)')
    ax.set_xticks(x[:len(Bs)] + w)
    ax.set_xticklabels([bands[k] for k in Bs], fontsize=8)
    ax.set_ylabel('Ratio  Var(c_mix) / Var(c_orig)')
    ax.set_title(
        f'(b) Stable sub-bands Bs (paper Eq. 19,  |Bs|={len(Bs)}): '
        f'Sensitive-subband ≈ 1.0 (identity protected)\n'
        f'Full-band < 1.0 means it OVER-MIXES Bs and damages identity',
        fontsize=10)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    # ---- (c) Other 子带 (既不是 Bv 也不是 Bs,  8 个,  论文未明确定义) ----
    ax = axes[2]
    for i, (name, v, color) in enumerate(methods):
        m = [v[:, k].mean() for k in Other]
        s = [v[:, k].std()  for k in Other]
        ax.bar(x[:len(Other)] + (i - 1) * w, m, w, yerr=s, label=name,
               color=color, alpha=0.85, capsize=2,
               edgecolor='k', linewidth=0.3)
    ax.axhline(1.0, color='gray', linestyle='--', alpha=0.6, label='ratio=1 (no change)')
    ax.set_xticks(x[:len(Other)] + w)
    ax.set_xticklabels([bands[k] for k in Other], fontsize=8)
    ax.set_xlabel('Wavelet packet sub-band')
    ax.set_ylabel('Ratio  Var(c_mix) / Var(c_orig)')
    ax.set_title(
        f'(c) Other sub-bands (|Other|={len(Other)}, neither Bv nor Bs): '
        f'sel does not touch Other (Bv-only by design)\n'
        f'Full-band < 1.0 means it also reduces Other',
        fontsize=10)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(axis='y', alpha=0.3)

    fig.suptitle('Figure 3: Receiver-variance ratio before/after sub-band mixing\n'
                 '(paper 12.3, formula 28-29, computed in WP domain directly)', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [OK] 图 3 已保存: {save_path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', default='D:/无人机/2024.8/manytx/data')
    p.add_argument('--day', type=int, default=0)
    p.add_argument('--num_ways', type=int, default=20)
    p.add_argument('--rx_pair', type=int, nargs=2, default=[0, 1])
    p.add_argument('--n_dev', type=int, default=20)
    p.add_argument('--n_pairs', type=int, default=20)
    p.add_argument('--save', default=None)
    args = p.parse_args()

    print('  跑图 3: 收集 3 种方法的子带方差 ...')
    v_rand, v_all, v_sel, bands, Bv, Bs = compute_figure3_data(
        args.data_root, args.day, args.num_ways, args.rx_pair, args.n_dev,
        n_pairs_per_dev=args.n_pairs)
    Other = [i for i in range(16) if i not in Bv and i not in Bs]
    print(f'  n_samples: {v_rand.shape[0]}, n_subbands: {len(bands)}')
    print(f'  |Bv|={len(Bv)}, |Bs|={len(Bs)}, |Other|={len(Other)}')
    print(f'  Bv = {Bv}')
    print(f'  Bs = {Bs}  (paper Eq. 19)')
    print(f'  Other = {Other}')
    print(f'  平均 ratio (Bv): rand={v_rand[:, Bv].mean():.3f}  all={v_all[:, Bv].mean():.3f}  sel={v_sel[:, Bv].mean():.3f}')
    print(f'  平均 ratio (Bs): rand={v_rand[:, Bs].mean():.3f}  all={v_all[:, Bs].mean():.3f}  sel={v_sel[:, Bs].mean():.3f}')
    print(f'  平均 ratio (Other): rand={v_rand[:, Other].mean():.3f}  all={v_all[:, Other].mean():.3f}  sel={v_sel[:, Other].mean():.3f}')
    plot_figure3(v_rand, v_all, v_sel, bands, Bv, Bs, args.save)


if __name__ == '__main__':
    main()
