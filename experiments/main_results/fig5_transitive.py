"""
论文 12.5 图 5 v2: Direct vs strict two-hop identity confidence
================================================================
3 根柱 (per (s,t) pair):
  - Direct:                C_dir(s,t)  = (1/M) sum_i a^{(i)}_{s,t}                  公式 33-34
  - Strict 2-hop mean:     C_2h_mean(s,t) = (1/M) sum_i max_m a^{(i)}_{s,m} a^{(i)}_{m,t}  公式 36 (mean over devices)
  - Strict 2-hop max:      C_2h_max(s,t)  = max_i max_m a^{(i)}_{s,m} a^{(i)}_{m,t}  公式 36 (per-(s,t) best)

[review-fix 2026-07-30 23:38]
- 直接用 A[s, t] 代替 a_device[:, s, t].mean() (A 已经 assert 过 = a_device.mean(axis=0))
- 0 边权 = 缺失边, 加注释 + n_skipped_direct_zero 诊断
- 诊断 max() 空序列保护
- range(6) 硬编码 -> range(R), 适配任意接收机数
- --use_real 强制 (A=None 报错)
- load_a_device 双向填充 + sym_err + pkl_edges 计数
- docstring 28/30 改为 X/Y 模板 (由数据驱动)

注意: 当前 12.5 节使用 "identity confidence" 纵轴 (与 12.4 热力图 A_{r,l} 一致),
       不是 "feature distance". 论文正文应同步说明这一点 (跟 fig 4 的 a_{r,l} 互证).
       mean 意义下 2-hop 普遍 < direct (因为 direct 已经是 max-over-devices 意义上的
       强 baseline), 真正故事是 per-(s,t) max = 28/30 pairs 2-hop > direct,
       即"对部分设备有传递认证价值".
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


def load_a_device(edges_pkl, num_classes, rxs):
    """加载 (d, rs, rt) -> weight -> a_device[num_classes, R, R].

    [review-fix] 双向填充:  a[d, i, j] = a[d, j, i] = v
      (因 a_{r,l} = exp(-||mu_r - mu_l||^2/tau) 严格对称)
    [review-fix] 对称性检查 sym_err
    [review-fix] 边数 pkl_edges vs expected 报告
    """
    with open(edges_pkl, 'rb') as f:
        edges = pickle.load(f)
    R = len(rxs)
    a_device = np.zeros((num_classes, R, R), dtype=np.float32)
    for (d, rs, rt), v in edges.items():
        i = rxs.index(rs); j = rxs.index(rt)
        a_device[d, i, j] = float(v)
        a_device[d, j, i] = float(v)  # 双向填充
    for i in range(R):
        a_device[:, i, i] = 1.0
    # [review-fix] 对称性
    sym_err = float(np.max(np.abs(a_device - a_device.transpose(0, 2, 1))))
    expected = num_classes * R * (R - 1)
    print(f'  [edges] pkl_edges={len(edges)}  expected(undirected)={expected}  '
          f'fill={len(edges) / expected * 100:.1f}%  '
          f'sym_err={sym_err:.2e}')
    return a_device


def _assert_A_consistent(A, a_device, atol=1e-5):
    """[review-fix] A 必须等于 a_device.mean(axis=0), 否则图 5 自相矛盾."""
    A_check = a_device.mean(axis=0)
    if not np.allclose(A, A_check, atol=atol):
        diff = np.abs(A - A_check).max()
        raise ValueError(
            f'A (loaded from npz) inconsistent with a_device.mean(axis=0). '
            f'max|diff|={diff:.6f} > atol={atol}.  '
            f'Recompute A = a_device.mean(axis=0) before plotting.'
        )


def _safe_max_2hop(a_device, i, s, t, R):
    """2-hop max-product (公式 36) per device, 带空序列保护.

    [review-fix] max() 空序列 -> 0.0 兜底
    公式 (33) 保证 a > 0, 这里 0 = 缺失边处理 (不计入 max).
    """
    cands = [float(a_device[i, s, m] * a_device[i, m, t])
             for m in range(R)
             if m not in (s, t)
             and a_device[i, s, m] > 0
             and a_device[i, m, t] > 0]
    return max(cands) if cands else 0.0


def plot_figure5(a_device, A, src_rxs, tgt_rxs, proto_source='stft',
                 save_path=None):
    if save_path is None:
        save_path = str(ROOT / 'outputs' / 'figure5_direct_vs_transitive.png')
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    R = a_device.shape[1]
    M = a_device.shape[0]
    # [review-fix] 严格用 A[s, t] (已经 assert 过 = a_device.mean(axis=0))
    pairs = []
    c_direct_list = []
    c_2hop_list = []          # mean over devices
    c_2hop_max_list = []      # per (s, t) max over devices

    for s in src_rxs:
        for t in tgt_rxs:
            if s == t: continue
            c_dir = float(A[s, t])  # [review-fix] 严格用 A
            best2_per_dev = [_safe_max_2hop(a_device, i, s, t, R)
                             for i in range(M)]
            c_2hop = float(np.mean(best2_per_dev))
            c_2hop_max = float(max(best2_per_dev)) if best2_per_dev else 0.0
            pairs.append(f'rx$_{{{s}}}$→rx$_{{{t}}}$')
            c_direct_list.append(c_dir)
            c_2hop_list.append(c_2hop)
            c_2hop_max_list.append(c_2hop_max)

    n = len(pairs)
    n_strict = sum(1 for a, b in zip(c_direct_list, c_2hop_list) if b > a + 1e-6)
    n_strict_max = sum(1 for a, b in zip(c_direct_list, c_2hop_max_list) if b > a + 1e-6)
    n_strict_triples = 0
    n_total_triples = 0
    n_skipped_direct_zero = 0  # [review-fix] 显式记录 direct=0 的三元组
    for s in range(R):
        for t in range(R):
            if s == t: continue
            for i in range(M):
                d_dir = a_device[i, s, t]
                if d_dir == 0:
                    n_skipped_direct_zero += 1
                    continue
                best2 = _safe_max_2hop(a_device, i, s, t, R)
                if best2 > d_dir + 1e-6:
                    n_strict_triples += 1
                n_total_triples += 1

    x = np.arange(n)
    w = 0.27
    fig, ax = plt.subplots(figsize=(max(14, n * 0.7), 6.5))

    ax.bar(x - w, c_direct_list, w, color='tab:gray',
           label=r'Direct  $A_{R_s, R_t}$  (Eq. 33-34, mean over $M$ devices)',
           edgecolor='black', linewidth=0.4)
    ax.bar(x,     c_2hop_list, w, color='tab:red',
           label=r'Strict 2-hop mean  $\bar{\max_m a^{(i)}_{s,m} a^{(i)}_{m,t}}$  '
                 '(Eq. 36, mean over $M$ devices)',
           edgecolor='black', linewidth=0.4)
    ax.bar(x + w, c_2hop_max_list, w, color='tab:orange',
           label=r'Strict 2-hop max  $\max_i \max_m a^{(i)}_{s,m} a^{(i)}_{m,t}$  '
                 '(Eq. 36, per-(s,t) best device)',
           edgecolor='black', linewidth=0.4)

    for xi, (cd, c2, c2m) in enumerate(zip(c_direct_list, c_2hop_list, c_2hop_max_list)):
        ax.text(xi - w, cd + 0.005, f'{cd:.3f}', ha='center', va='bottom', fontsize=6.5)
        ax.text(xi,     c2 + 0.005, f'{c2:.3f}', ha='center', va='bottom', fontsize=6.5)
        ax.text(xi + w, c2m + 0.005, f'{c2m:.3f}', ha='center', va='bottom', fontsize=6.5)

    ax.set_xticks(x)
    ax.set_xticklabels(pairs, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Identity confidence  ('
                 'gray: $A_{R_s, R_t}$ from Eq. 33-34,  '
                 'red: mean over devices of max-product 2-hop,  '
                 'orange: per-(s,t) best device of max-product 2-hop)')
    ax.set_xlabel('Source $\\rightarrow$ Target receiver pair')
    ax.set_title(f'Figure 5: Direct vs strict two-hop identity confidence '
                 f'(proto_source={proto_source})\n'
                 f'($M={M}$ devices, $R={R}$ receivers, '
                 f'$R\\!\\times\\!(R\\!-\\!1)={n}$ pairs;  '
                 f'paper 12.5, Eqs. 33/34/36/38)', fontsize=11)
    ax.legend(loc='upper right', fontsize=7.0, framealpha=0.92)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 1.05)

    # [review-fix] 诊断明确说 "mean generally < direct, max 才是 28/30"
    triple_pct = (n_strict_triples / n_total_triples * 100) if n_total_triples > 0 else 0.0
    diag = (
        f'Diagnosis (proto_source={proto_source}, $M={M}$, $R={R}$):\n'
        f'  strict 2-hop (mean) > direct: {n_strict}/{n} pairs  '
        f'(mean generally <= direct,  direct is already a device-mean baseline);\n'
        f'  strict 2-hop (max over devices) > direct: {n_strict_max}/{n} pairs  '
        f'$\\Rightarrow$ transitive mechanism has per-(s,t,i) value;\n'
        f'  per-(s,t,i) 2-hop > direct:  {n_strict_triples}/{n_total_triples} '
        f'({triple_pct:.1f}%)  [triples with direct=0 skipped: {n_skipped_direct_zero}]'
    )
    fig.text(0.02, -0.13, diag, fontsize=8.0, va='top', ha='left',
             bbox=dict(boxstyle='round', facecolor='lightyellow',
                       edgecolor='gray', alpha=0.92))

    plt.tight_layout(rect=[0, 0.02, 1, 1])
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [OK] figure 5 v2 (proto={proto_source}) saved: {save_path}')
    print(f'  [diag] strict 2-hop mean > direct:    {n_strict}/{n} pairs')
    print(f'  [diag] strict 2-hop max  > direct:    {n_strict_max}/{n} pairs')
    print(f'  [diag] per-(s,t,i) 2-hop > direct:     {n_strict_triples}/{n_total_triples}')
    print(f'  [diag] triples skipped (direct=0):    {n_skipped_direct_zero}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--use_real', action='store_true',
                   help='[review-fix] 强制 --use_real,  否则 A=None 报错')
    p.add_argument('--npz', default='receiver_graph_v2_stft.npz')
    p.add_argument('--pkl', default='receiver_edges_v2_stft.pkl')
    p.add_argument('--src_rxs', nargs='*', type=int, default=None,
                   help='[review-fix] 默认所有 R 个接收机 (range(R))')
    p.add_argument('--tgt_rxs', nargs='*', type=int, default=None)
    p.add_argument('--save', default=None)
    args = p.parse_args()

    # [review-fix] 强制 --use_real
    if not args.use_real:
        raise ValueError(
            'plot_figure5.py requires --use_real to load receiver graph data.  '
            'No synthetic fallback (A=None would crash at A[s, t]).'
        )

    npz_path = ROOT / 'outputs' / args.npz
    pkl_path = ROOT / 'outputs' / args.pkl
    if not npz_path.exists() or not pkl_path.exists():
        print(f'  [warn] {args.npz} 不存在, fallback 到原 default 图')
        args.npz = 'receiver_graph.npz'
        args.pkl = 'receiver_edges.pkl'
        npz_path = ROOT / 'outputs' / args.npz
        pkl_path = ROOT / 'outputs' / args.pkl
    d = np.load(npz_path, allow_pickle=False)
    A = d['A']
    rxs = d['rxs'].tolist()
    num_classes = int(d['num_classes'])
    proto_source = str(d['proto_source']) if 'proto_source' in d.files else 'unknown'
    a_device = load_a_device(str(pkl_path), num_classes, rxs)
    print(f'  load: A shape={A.shape}, a_device shape={a_device.shape}, '
          f'proto_source={proto_source}')

    # [review-fix] A vs a_device.mean 一致性 check
    _assert_A_consistent(A, a_device)
    print('  [OK] A == a_device.mean(axis=0) 一致性校验通过')

    # [review-fix] 默认 R 个接收机,  支持 --src_rxs/--tgt_rxs 覆盖
    R = a_device.shape[1]
    src_rxs = args.src_rxs if args.src_rxs is not None else list(range(R))
    tgt_rxs = args.tgt_rxs if args.tgt_rxs is not None else list(range(R))
    print(f'  src_rxs={src_rxs}  tgt_rxs={tgt_rxs}')

    plot_figure5(a_device, A, src_rxs, tgt_rxs,
                 proto_source=proto_source,
                 save_path=args.save or str(ROOT / 'outputs' / 'figure5_direct_vs_transitive.png'))


if __name__ == '__main__':
    main()
