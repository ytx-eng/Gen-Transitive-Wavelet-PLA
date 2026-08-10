"""
论文 12.1 图 1:  整体框架图
============================
展示数据流 + 约束流:
  数据流:  真实样本 → 小波增强 → 生成目标接收机样本
  约束流:  接收机身份图 → 传递认证损失 → 生成样本身份约束

用 matplotlib boxes + arrows 画, 不依赖 graphviz
"""
from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Microsoft YaHei',
                                            'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent.parent


def plot_figure1(save_path: str = None):
    if save_path is None:
        save_path = str(ROOT / 'outputs' / 'figure1_framework.png')
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(15, 9))
    ax.set_xlim(0, 15); ax.set_ylim(0, 10)
    ax.axis('off')

    # ---- 颜色 ----
    color_data = '#E3F2FD'    # 蓝
    color_constraint = '#FFF3E0'  # 橙
    color_module = '#F3E5F5'   # 紫
    color_loss = '#FFEBEE'     # 红
    color_pred = '#E8F5E9'     # 绿

    def box(x, y, w, h, text, fc, ec='black', fontsize=9, bold=False):
        r = mpatches.FancyBboxPatch((x, y), w, h,
                                     boxstyle='round,pad=0.05',
                                     fc=fc, ec=ec, linewidth=1.3)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
                fontsize=fontsize, fontweight='bold' if bold else 'normal',
                wrap=True)

    def arrow(x1, y1, x2, y2, color='black', lw=1.4, style='-', label=None):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=color,
                                    lw=lw, linestyle=style))
        if label:
            ax.text((x1 + x2) / 2 + 0.15, (y1 + y2) / 2, label,
                    fontsize=8, color=color, ha='left', va='center')

    # ===== 数据流 (上半部分, 蓝) =====
    box(0.3, 8.0, 2.2, 1.2, 'Source IQ\n(multi-receiver)', color_data, ec='#1976D2', fontsize=10, bold=True)
    box(3.0, 8.0, 2.2, 1.2, 'Wavelet Packet\nDecomposition', color_module, ec='#7B1FA2', fontsize=9)
    box(5.7, 8.0, 2.2, 1.2, 'Sub-band\nSensitivity (S(b))', color_module, ec='#7B1FA2', fontsize=9)
    box(8.4, 8.0, 2.2, 1.2, 'Wavelet Sub-band\nMix Augmentation\n(5.1, formula 20-21)', color_data, ec='#1976D2', fontsize=8, bold=True)
    box(11.0, 8.0, 2.0, 1.2, 'Augmented\nTraining Set', color_data, ec='#1976D2', fontsize=9, bold=True)

    arrow(2.5, 8.6, 3.0, 8.6, color='#1976D2', lw=2)
    arrow(5.2, 8.6, 5.7, 8.6, color='#1976D2', lw=2)
    arrow(7.9, 8.6, 8.4, 8.6, color='#1976D2', lw=2)
    arrow(10.6, 8.6, 11.0, 8.6, color='#1976D2', lw=2)

    # ===== 中部: 编码器 + 分类器 =====
    box(11.0, 5.5, 2.0, 1.2, 'Encoder E_θ\n(ResNet18)', color_module, ec='#7B1FA2', fontsize=9, bold=True)
    box(11.0, 3.8, 2.0, 1.2, 'CosFace\nC_ω', color_module, ec='#7B1FA2', fontsize=9)
    box(11.0, 2.1, 2.0, 1.2, 'Adapter A_ν', color_module, ec='#7B1FA2', fontsize=9)
    box(11.0, 0.4, 2.0, 1.2, 'Prediction\nŷ', color_pred, ec='#2E7D32', fontsize=10, bold=True)
    arrow(12.0, 5.5, 12.0, 4.95, color='black', lw=1.4)
    arrow(12.0, 3.8, 12.0, 3.25, color='black', lw=1.4)
    arrow(12.0, 2.1, 12.0, 1.55, color='black', lw=1.4)

    # ===== 下半部: 约束流 (橙) =====
    # 接收机身份图
    box(0.3, 5.5, 2.5, 1.5, 'Receiver Identity\nGraph G = (R, E, A)\n(formula 32-35)', color_constraint, ec='#F57C00', fontsize=9, bold=True)
    box(3.2, 5.5, 2.5, 1.5, 'Transitive Path\nConfidence\n(formula 36-38)', color_constraint, ec='#F57C00', fontsize=9)
    box(6.0, 5.5, 2.5, 1.5, 'Transitive\nConsistency Loss L_TA\n(formula 39)', color_loss, ec='#C62828', fontsize=9, bold=True)
    box(8.8, 5.5, 2.0, 1.5, 'Identity &\nStyle Losses\n(L_id-gen, L_style)', color_loss, ec='#C62828', fontsize=9)

    arrow(2.8, 6.25, 3.2, 6.25, color='#F57C00', lw=2)
    arrow(5.7, 6.25, 6.0, 6.25, color='#F57C00', lw=2)
    arrow(8.5, 6.25, 8.8, 6.25, color='#C62828', lw=2)

    # ===== 生成器分支 =====
    box(0.3, 3.0, 2.5, 1.2, 'Conditional\nWavelet Generator G_η\n(VAE / Diffusion)', color_module, ec='#7B1FA2', fontsize=8, bold=True)
    box(3.2, 3.0, 2.5, 1.2, 'Compose\n(formula 45:\nM_s⊙c_real + M_v⊙ĉ)', color_data, ec='#1976D2', fontsize=8)
    box(6.0, 3.0, 2.5, 1.2, 'Generated\nTarget Sample', color_data, ec='#1976D2', fontsize=9, bold=True)
    arrow(2.8, 3.6, 3.2, 3.6, color='#7B1FA2', lw=1.6)
    arrow(5.7, 3.6, 6.0, 3.6, color='#1976D2', lw=2)

    # ===== 损失汇总 =====
    box(3.5, 0.4, 5.5, 1.2,
        'Joint Loss (formula 57):\n'
        'L_CE + L_proto + L_ang + L_TA + L_sep + L_diff + L_id-gen + L_style + L_TA-gen',
        color_loss, ec='#C62828', fontsize=8, bold=True)

    # ===== 跨分支箭头 =====
    # 数据: 增强样本 → 编码器
    arrow(12.0, 8.0, 12.0, 6.7, color='#1976D2', lw=1.6)
    # 生成样本 → 编码器
    arrow(7.25, 3.0, 12.0, 6.7, color='#1976D2', lw=1.6, style='--')
    # 编码器 → 分类器(已画)
    # 损失回流
    arrow(7.25, 5.5, 7.25, 1.6, color='#C62828', lw=1.4, style=':',
          label='backprop')
    arrow(9.8, 5.5, 9.8, 1.6, color='#C62828', lw=1.4, style=':')
    # 图边权 → 传递损失
    arrow(1.55, 5.5, 1.55, 4.2, color='#F57C00', lw=1.4, style='--',
          label='graph\nfor L_TA-gen')

    # ===== 图例 =====
    legend_elems = [
        mpatches.Patch(facecolor=color_data, edgecolor='#1976D2',
                       label='Data flow (samples)'),
        mpatches.Patch(facecolor=color_constraint, edgecolor='#F57C00',
                       label='Constraint flow (graph / paths)'),
        mpatches.Patch(facecolor=color_module, edgecolor='#7B1FA2',
                       label='Model / Generator module'),
        mpatches.Patch(facecolor=color_loss, edgecolor='#C62828',
                       label='Loss / objective'),
        mpatches.Patch(facecolor=color_pred, edgecolor='#2E7D32',
                       label='Output'),
    ]
    ax.legend(handles=legend_elems, loc='upper left', fontsize=9, framealpha=0.9)

    ax.set_title('Figure 1: Gen-Transitive Wavelet PLA — overall framework\n'
                 '(paper 12.1, data flow + constraint flow)',
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [OK] 图 1 已保存: {save_path}')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--save', default=None, help='output PNG path')
    args = p.parse_args()
    plot_figure1(args.save)
