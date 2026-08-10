"""
论文 12.2 图 2:  子带 ICRC / IDD / S(b) 三联柱状图

输入
----
outputs/subband_sensitivity.npz   (由 graphs/subband_analysis.py 生成)

输出
----
outputs/figure2_subband_scores.png
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Microsoft YaHei',
                                            'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent.parent


def plot_subband_scores(npz_path: str, save_path: str = None,
                         eta_v: float = 0.6,
                         show: bool = True) -> str:
    d = np.load(npz_path, allow_pickle=False)
    bands = list(d['subband_names'])
    icrc_raw = d['icrc']
    idd_raw = d['idd']
    sens = d['sensitivity']  # 已在 [0,1] 归一化空间
    Bv = set(d['variant_indices'].tolist())
    # [review-fix B] 读取 Bs (npz 中已存,  之前 plot 未读)
    Bs = set(d['stable_indices'].tolist())

    # [review-fix B] ICRC/IDD min-max 归一化到 [0,1],  与 sens 同空间可比
    icrc = (icrc_raw - icrc_raw.min()) / (icrc_raw.max() - icrc_raw.min() + 1e-10)
    idd = (idd_raw - idd_raw.min()) / (idd_raw.max() - idd_raw.min() + 1e-10)

    # [review-fix B] 三色:  Bv=tomato, Bs=steelblue,  其他=lightgray
    def _color(i):
        if i in Bv:
            return 'tomato'
        if i in Bs:
            return 'steelblue'
        return 'lightgray'

    n = len(bands)
    x = np.arange(n)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9))
    colors = [_color(i) for i in range(n)]

    # ---- 图 1: ICRC (归一化) ----
    ax = axes[0]
    ax.bar(x, icrc, color=colors, alpha=0.85, edgecolor='k', linewidth=0.5)
    ax.set_title('(a) ICRC(b): Intra-device Cross-Receiver Consistency\n'
                 '(higher = more identity-stable across receivers, normalized)',
                 fontsize=11)
    ax.set_ylabel('ICRC (norm)')
    ax.set_xticks(x)
    ax.set_xticklabels(bands, rotation=0, fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(np.mean(icrc), color='k', linestyle='--', alpha=0.4,
               label=f'mean={np.mean(icrc):.3f}')
    ax.legend(loc='upper right', fontsize=9)

    # ---- 图 2: IDD (归一化) ----
    ax = axes[1]
    ax.bar(x, idd, color=colors, alpha=0.85, edgecolor='k', linewidth=0.5)
    ax.set_title('(b) IDD(b): Inter-Device Discriminability\n'
                 '(higher = better device discrimination, normalized)',
                 fontsize=11)
    ax.set_ylabel('IDD (norm)')
    ax.set_xticks(x)
    ax.set_xticklabels(bands, rotation=0, fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    ax.axhline(np.mean(idd), color='k', linestyle='--', alpha=0.4,
               label=f'mean={np.mean(idd):.4f}')
    ax.legend(loc='upper right', fontsize=9)

    # ---- 图 3: S(b) + Bv 标记 (sens 已在 [0,1],  不再二次归一化) ----
    ax = axes[2]
    bars = ax.bar(x, sens, color=colors, alpha=0.85, edgecolor='k', linewidth=0.5)
    # [review-fix B] 移除错误的 sens_norm 二次归一化,  threshold=eta_v 直接画在 sens 真实 [0,1] 空间
    ax.axhline(eta_v, color='red', linestyle='--', alpha=0.6,
               label=f'η_v={eta_v}')
    # Bv 标记
    for i in Bv:
        ax.text(i, sens[i] + 0.01, '*', ha='center', va='bottom',
                color='red', fontsize=14, fontweight='bold')
    ax.set_title('(c) Receiver Sensitivity S(b) = α(1-ICRC) + β(1-IDD)\n'
                 '(* marks variant sub-bands  Bv, S(b) ≥ η_v)',
                 fontsize=11)
    ax.set_ylabel('S(b)')
    ax.set_xlabel('Wavelet packet sub-band (level 4, 16 bands)')
    ax.set_xticks(x)
    ax.set_xticklabels(bands, rotation=0, fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)

    # [review-fix C1] 底部图例:  改用真实色块 (mpatches.Patch) 替代 Unicode ■+gray
    #  之前问题:  ■ 字符颜色统一 gray,  导致 'steelblue' 和 'tomato' 在图例里看不出区别
    import matplotlib.patches as _mp
    _legend_handles = [
        _mp.Patch(facecolor='tomato', edgecolor='k',
                  label=r'$B_v$ (receiver-variant)'),
        _mp.Patch(facecolor='steelblue', edgecolor='k',
                  label=r'$B_s$ (identity-stable)'),
        _mp.Patch(facecolor='lightgray', edgecolor='k',
                  label='other'),
    ]
    fig.legend(handles=_legend_handles, loc='lower center',
               ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.005))

    plt.tight_layout(rect=[0, 0.03, 1, 1])

    if save_path is None:
        save_path = str(ROOT / 'outputs' / 'figure2_subband_scores.png')
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f'[OK] 图 2 已保存: {save_path}')

    if show:
        plt.show()
    plt.close(fig)
    return save_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--npz', default=str(ROOT / 'outputs' / 'subband_sensitivity.npz'))
    p.add_argument('--save', default=str(ROOT / 'outputs' / 'figure2_subband_scores.png'))
    p.add_argument('--eta_v', type=float, default=0.6)
    p.add_argument('--no_show', action='store_true')
    args = p.parse_args()
    plot_subband_scores(args.npz, args.save, args.eta_v, show=not args.no_show)


if __name__ == '__main__':
    main()
