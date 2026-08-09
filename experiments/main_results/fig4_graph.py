"""
论文 12.4 图 4 v5: 严格按 6.1/6.2 节公式 (33)(34)(35)(36) + 公式 38 区分
=====================================================================

[review-fix 2026-07-30 23:18]

(a) 热力图 = A_{r,l} = (1/M) sum_i a^{(i)}_{r,l}         (公式 34)

(b) 网络图:
    红线  = max-product 2-hop path (公式 36, 严格 2-hop, 不含 direct):
            max_m  a^{(i)}_{r_s, r_m} * a^{(i)}_{r_m, r_t}
    灰虚线 = direct path a^{(i)}_{r_s, r_t}            (公式 33 单边)

    选 device i* 满足:
        i* = argmax_i  [ max_m a^{(i)}_{r_s,r_m} * a^{(i)}_{r_m,r_t}
                         - a^{(i)}_{r_s,r_t} ]
    (即: 2-hop 比 direct 增益最大的那个设备, 体现 paper 传递认证的设备级价值)

注: 公式 36 (max-product) 与公式 38 (max path confidence) 不同:
    公式 36 限定 2-hop (m in R\{r_s, r_t})
    公式 38 允许任意长度 path (含 direct)
    本图红线严格按公式 36, 灰虚线为 direct 单独画, 不再混入比较.

L_TA 训练时为避免 max-product 路径的 "长度惩罚" 问题 (短路径天然乘积小),
改用累计原型距离最小的几何路径, 详见 transitive_loss(path_selection="min_dist").
两者均沿公式 36 计算乘积置信度, 仅中间节点 m* 的选择规则不同.
论文中需明确写出这一工程实现差异, 否则读者会认为训练和图 4 用同一规则.

工程检查:
  - a_device 自动双向填充 (a_{i,j} = a_{j,i}, 欧氏距离保证对称性)
  - A == a_device.mean(axis=0) 一致性 assert
  - expected_edges vs actual_edges 缺失边数 print
  - 缺失边 = 0 (默认), 不会把热力图拉成 0
  - 普通网络边 = 无向 (ax.plot, 无箭头), 因 a_{r,l} = a_{l,r} 严格对称
  - main() 强制要求 --use_real (否则 A=None 报错)
"""
from __future__ import annotations
import argparse
import pickle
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


def load_a_device(edges_pkl: str, num_classes: int, rxs: list):
    """从 edges_pkl 加载 (d, rs, rt) -> weight, 构 a_device[num_classes, R, R].

    [review-fix] 双向填充:  a[d, i, j] = a[d, j, i] = v
      (因 a_{r,l} = exp(-||mu_r - mu_l||^2 / tau) 严格对称, pkl 可能只存了单向)
    [review-fix] expected/actual edge count print
    """
    with open(edges_pkl, 'rb') as f:
        edges = pickle.load(f)
    R = len(rxs)
    a_device = np.zeros((num_classes, R, R), dtype=np.float32)
    for (d, rs, rt), v in edges.items():
        i = rxs.index(rs); j = rxs.index(rt)
        a_device[d, i, j] = float(v)
        a_device[d, j, i] = float(v)  # 双向填充 (review-fix)
    for i in range(R):
        a_device[:, i, i] = 1.0
    # [review-fix] 检查边数 (按单向无向边计算: a_{r,l} 对称, pkl 可能只存单向)
    expected = num_classes * R * (R - 1)  # 单向 (无向, 不重复)
    actual = len(edges)  # pkl 原始边数 (假设无向)
    print(f'  [edges] expected(undirected)={expected}  '
          f'pkl_edges={actual}  '
          f'fill={actual / expected * 100:.1f}%  '
          f'missing={expected - actual}')
    return a_device


def direct_path_score(a_device: np.ndarray, device_id: int,
                       src: int, tgt: int) -> float:
    """直接路径置信度 (公式 33 单边)."""
    return float(a_device[device_id, src, tgt])


def best_two_hop_path(a_device: np.ndarray, device_id: int,
                       src: int, tgt: int):
    """严格 2-hop max-product (公式 36), 不混入 direct.

    Returns: (best_path, best_score)
        best_path: (src, m*, tgt) 长度 3 的 tuple
        best_score: a[src, m*] * a[m*, tgt]
    """
    R = a_device.shape[1]
    candidates = []
    for m in range(R):
        if m in (src, tgt):
            continue
        s = float(a_device[device_id, src, m] *
                  a_device[device_id, m, tgt])
        candidates.append(((src, m, tgt), s))
    if not candidates:
        # R<=2 退化情况: 没有合法中间节点
        return (src, tgt), 0.0
    return max(candidates, key=lambda x: x[1])


def two_hop_candidates(a_device: np.ndarray, device_id: int,
                        src: int, tgt: int):
    """所有 2-hop 候选路径 + 分数, 按分数降序."""
    R = a_device.shape[1]
    cands = []
    for m in range(R):
        if m in (src, tgt):
            continue
        s = float(a_device[device_id, src, m] *
                  a_device[device_id, m, tgt])
        cands.append(((src, m, tgt), s))
    cands.sort(key=lambda x: -x[1])
    return cands


def select_showcase_device(a_device, src, tgt):
    """挑一个 device 让 2-hop 比 direct 增益最大 (Δ_2hop = best_2hop - direct)."""
    R = a_device.shape[1]
    M = a_device.shape[0]
    best_dev = 0
    best_gain = -np.inf
    for d in range(M):
        direct = float(a_device[d, src, tgt])
        if direct <= 0:
            continue
        _, best_2hop = best_two_hop_path(a_device, d, src, tgt)
        gain = best_2hop - direct
        if gain > best_gain:
            best_gain = gain
            best_dev = d
    return best_dev, best_gain


def plot_figure4_v4(A, a_device, rx_labels, src, tgt, device_id=None,
                      save_path=None):
    """[review-fix 2026-07-30] 严格分离 2-hop (红线) 与 direct (灰虚线)."""
    if save_path is None:
        save_path = str(ROOT / 'outputs' / 'figure4_receiver_graph.png')
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    R = A.shape[0]

    # ---- (a) 热力图: A_{r,l} (公式 34) ----
    ax = axes[0]
    im = ax.imshow(A, cmap='RdYlGn', vmin=0, vmax=1, aspect='auto')
    for i in range(R):
        for j in range(R):
            color = 'white' if A[i, j] < 0.5 else 'black'
            ax.text(j, i, f'{A[i, j]:.2f}', ha='center', va='center',
                    color=color, fontsize=9)
    ax.set_xticks(range(R)); ax.set_xticklabels(rx_labels)
    ax.set_yticks(range(R)); ax.set_yticklabels(rx_labels)
    ax.set_xlabel('Target receiver $l$')
    ax.set_ylabel('Source receiver $r$')
    ax.set_title('(a) Receiver-level edge weight $A_{r,l}$\n'
                 '(Eq. 34, paper 12.4)', fontsize=11)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='$A_{r,l}$')

    # ---- (b) 网络图 ----
    ax = axes[1]
    theta = np.linspace(0, 2 * np.pi, R, endpoint=False)
    pos = {i: (np.cos(t), np.sin(t)) for i, t in enumerate(theta)}
    # 普通边 (a_{r,l} 严格对称, 用无向 plot)
    for i in range(R):
        for j in range(i + 1, R):  # 只画上三角, 避免重复
            w = A[i, j]
            ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]],
                    color=plt.cm.RdYlGn(w), alpha=0.4 + 0.4 * w,
                    linewidth=0.5 + 3 * w, zorder=1)
    for i in range(R):
        ax.scatter(*pos[i], s=600, c='white', edgecolors='k',
                   linewidth=1.5, zorder=3)
        ax.text(*pos[i], rx_labels[i], ha='center', va='center',
                fontsize=9, fontweight='bold', zorder=4)

    # 选 showcase device
    if device_id is None:
        device_id, gain = select_showcase_device(a_device, src, tgt)
    else:
        _, best_2hop_check = best_two_hop_path(a_device, device_id, src, tgt)
        direct_check = direct_path_score(a_device, device_id, src, tgt)
        gain = best_2hop_check - direct_check

    # [review-fix] 红线严格 = 2-hop, 灰虚线严格 = direct, 不再混合
    best_path, best_score = best_two_hop_path(a_device, device_id, src, tgt)
    direct = direct_path_score(a_device, device_id, src, tgt)
    cands_2hop = two_hop_candidates(a_device, device_id, src, tgt)

    # 红线: max-2hop 路径
    edges_red = [(best_path[i], best_path[i + 1]) for i in range(len(best_path) - 1)]
    for a, b in edges_red:
        ax.annotate('', xy=pos[b], xytext=pos[a],
                    arrowprops=dict(arrowstyle='->', color='tab:red', lw=3.5,
                                    connectionstyle='arc3,rad=0.2'))
    # 灰虚线: direct
    ax.annotate('', xy=pos[tgt], xytext=pos[src],
                arrowprops=dict(arrowstyle='->', color='tab:gray', lw=1.6,
                                alpha=0.55, linestyle=':'))

    # info-box: 严格区分 2-hop 和 direct
    # 第 1 行: best 2-hop (带 *)
    # 第 2 行: direct
    # 第 3 行: second-best 2-hop
    info_lines = [
        f'Device $i^\\star = {device_id}$  '
        f'($M = {a_device.shape[0]}$ devices,  '
        f'$\\Delta_{{2hop}} = {gain:+.3f}$)',
        r'Path scores:  best 2-hop (Eq. 36)  vs  direct (Eq. 33):',
    ]
    # best 2-hop (红线)
    mid = best_path[1]
    info_lines.append(
        r'$\ast\;\; a^{(' + str(device_id) + r')}_{R_s, R_{' + str(mid) + r'}}'
        r' \cdot a^{(' + str(device_id) + r')}_{R_{' + str(mid) + r'}, R_t}'
        f' = {best_score:.3f}$  (red, 2-hop)')
    # direct (灰虚线)
    info_lines.append(
        r'$\;\;\;\;\; a^{(' + str(device_id) + r')}_{R_s, R_t}'
        f' = {direct:.3f}$  (gray, direct)')
    # second-best 2-hop (如有)
    if len(cands_2hop) >= 2:
        sb_path, sb_score = cands_2hop[1]
        sb_mid = sb_path[1]
        info_lines.append(
            r'$\;\;\;\;\; a^{(' + str(device_id) + r')}_{R_s, R_{' + str(sb_mid) + r'}}'
            r' \cdot a^{(' + str(device_id) + r')}_{R_{' + str(sb_mid) + r'}, R_t}'
            f' = {sb_score:.3f}$  (2-hop, runner-up)')

    ax.text(0.02, -0.36, '\n'.join(info_lines), fontsize=8.5,
            transform=ax.transAxes, va='top', ha='left',
            bbox=dict(boxstyle='round', facecolor='lightyellow',
                      edgecolor='gray', alpha=0.92))

    # legend 放图下方右侧
    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], color='tab:red', lw=3.5,
               label=r'$\max_m a^{(i)}_{R_s, R_m} \cdot a^{(i)}_{R_m, R_t}$  '
                     r'(Eq. 36, red)'),
        Line2D([0], [0], color='tab:gray', lw=1.6, linestyle=':',
               label=r'$a^{(i)}_{R_s, R_t}$  (direct, gray dashed)'),
    ]
    ax.legend(handles=legend_elems, loc='lower right', fontsize=8.5,
              bbox_to_anchor=(1.0, -0.36), framealpha=0.92, ncol=1)

    ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4)
    ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('(b) Receiver identity graph $\\mathcal{G} = (\\mathcal{R}, '
                 '\\mathcal{E}, A)$\n'
                 '(red: max-2-hop path Eq. (36);  gray dashed: direct Eq. (33))',
                 fontsize=11)
    fig.suptitle(
        f'Figure 4: Receiver identity graph  '
        f'($R_s = R_{{{src}}}$, $R_t = R_{{{tgt}}}$,  '
        f'$i^\\star = {device_id}$)\n'
        f'(paper 12.4, Eqs. 33/34/35/36;  '
        f'L_TA training uses min-cum-dist selection,  see '
        f'transitive_loss(path_selection="min_dist"))',
        fontsize=11)
    plt.tight_layout(rect=[0, 0.08, 1, 0.96])
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [OK] 图 4 v5 已保存: {save_path}')
    print(f'  [诊断] device {device_id}, best 2-hop path: {best_path}, '
          f'score={best_score:.3f}')
    print(f'  [诊断] direct score: {direct:.3f}')
    print(f'  [诊断] 2-hop - direct = {gain:+.4f}')


def _assert_A_consistent(A, a_device, atol=1e-5):
    """[review-fix] A 必须等于 a_device.mean(axis=0), 否则图 4 自相矛盾."""
    A_check = a_device.mean(axis=0)
    if not np.allclose(A, A_check, atol=atol):
        diff = np.abs(A - A_check).max()
        raise ValueError(
            f'A (loaded from npz) inconsistent with a_device.mean(axis=0). '
            f'max|diff|={diff:.6f} > atol={atol}.  '
            f'Recompute A = a_device.mean(axis=0) before plotting.'
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--use_real', action='store_true',
                   help='[review-fix] 必须显式 --use_real, 否则报错 (避免 A=None)')
    p.add_argument('--npz', default='receiver_graph_v2_stft.npz',
                   help='默认 STFT 图 (proto_source=stft); --npz receiver_graph.npz 用 default 路径')
    p.add_argument('--pkl', default='receiver_edges_v2_stft.pkl')
    p.add_argument('--src', type=int, default=2)
    p.add_argument('--tgt', type=int, default=4)
    p.add_argument('--device_id', type=int, default=None)
    p.add_argument('--save', default=None)
    args = p.parse_args()

    # [review-fix] 强制 --use_real
    if not args.use_real:
        raise ValueError(
            'plot_figure4.py requires --use_real to load receiver graph data.  '
            'No synthetic fallback (A=None would crash at R = A.shape[0]).'
        )

    A = None; a_device = None; rx_labels = None
    npz_path = ROOT / 'outputs' / args.npz
    pkl_path = ROOT / 'outputs' / args.pkl
    if not npz_path.exists() or not pkl_path.exists():
        print(f'  [warn] {args.npz} 不存在, fallback 到 default 路径')
        npz_path = ROOT / 'outputs' / 'receiver_graph.npz'
        pkl_path = ROOT / 'outputs' / 'receiver_edges.pkl'
    if npz_path.exists() and pkl_path.exists():
        d = np.load(npz_path, allow_pickle=False)
        A = d['A']
        rxs = d['rxs'].tolist()
        num_classes = int(d['num_classes'])
        rx_labels = [f'$R_{{{r}}}$' for r in rxs]
        a_device = load_a_device(str(pkl_path), num_classes, rxs)
        proto = d['proto_source'] if 'proto_source' in d.files else 'unknown'
        print(f'  加载: A shape={A.shape}, a_device shape={a_device.shape}, '
              f'proto_source={proto}')
        # [review-fix] A vs a_device.mean 一致性 check
        _assert_A_consistent(A, a_device)
        print('  [OK] A == a_device.mean(axis=0) 一致性校验通过')
    plot_figure4_v4(A, a_device, rx_labels, args.src, args.tgt,
                     args.device_id, args.save)


if __name__ == '__main__':
    main()
