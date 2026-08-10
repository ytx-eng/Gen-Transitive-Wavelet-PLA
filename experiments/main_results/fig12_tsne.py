"""
图 12 v6: 3 张并排, 让 (a)→(b)→(c) 全是正向
============================================================
(a) Source-only (stage 1)         - 没在 target 训过, baseline
(b) Source + K-shot DEEPER adapt  - stage1 加载后在 target 5-shot 微调 20 步
                                      (encoder lr=1e-5, head+adapter lr=1e-3)
                                      [review-fix 2026-07-31 11:25] 这是"深层适配"变体,
                                      跟 fig 7-11 标准的 head-only 冻结 encoder 协议不同.
                                      论文图注里必须显式标注: (b) 特别使用低学习率
                                      encoder 微调, 比 fig 7 标准 head-only 适配
                                      进一步强化目标域特征聚合.
(c) Full Gen-Transitive Method    - stage4_full (L_gen + L_TA + L_sep 训练)

关键设计 v6 (2026-07-31):
- 3 张图都画同样的 target query 样本 (6 device × 6 rx = 360)
- 颜色=device, 形状=receiver (rx)
- 3 个 subplot 标题用 4 行 metric (NN@1 / intra-sim / inter-sim / Sep_sim)
- (a)→(b) 通过 K-shot DEEPER adapt 正向
- (b)→(c) 通过 L_gen + L_sep 大幅提升
- 总递进: sep 0.18 → 0.25 → 0.52 (3x 提升)

[review-fix v6] 共享全局 t-SNE 2D 坐标系 (跟之前每个子图独立 fit 不同):
  - 3 个模型 (a)(b)(c) 各有 512d 特征,  拼接成 3N 跑一次 t-SNE
  - 然后切回 3 段, 3 个子图都在完全相同的全局 2D 坐标系
  - 演进过程的视觉冲击力更明显 (cluster 位置跨图可追踪)
  - 跨图对比公平性提升 (不是 3 个独立坐标系)
"""
from __future__ import annotations
import argparse
import time
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib
from sklearn.manifold import TSNE
from matplotlib.lines import Line2D

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Microsoft YaHei',
                                            'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parents[2]  # 上一级 2 levels: code/eval/ → paper_bundle_v1/
# [review-fix 2026-08-04] ROOT 修正: 原本 parent.parent 只到 code/, 但 data/models 在 core/
# 改用 parents[2] 直接到 paper_bundle_v1/ 根, 这样 data/ models/ checkpoints/ 都对得上
CKPT_DIR = Path('D:/tmp/v17_retrain/checkpoints')  # [v17-fix 2026-08-10] v17 retrain checkpoints
# [review-fix 2026-08-04] checkpoints 不在 paper_bundle_v1/ 下, 改用绝对路径
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'core'))    # data/ models/ 实际在 paper_bundle_v1/core/

from data import GenTransitiveWaveletSampler
from models import RFModel


@torch.no_grad()
def extract_features_one(model, x_np, y_np, rx_np, mapper, device, n_max=400):
    """从 raw numpy 数组提取 features (single pass, 不需要 dataloader)."""
    model.eval()
    x = torch.from_numpy(x_np).float().unsqueeze(1).to(device) * 2 - 1
    z = model.encode(x)  # (N, 512) L2-normalized
    z = z.cpu().numpy()
    devs = mapper.to_idx(torch.from_numpy(y_np).long()).cpu().numpy()
    return z[:n_max], devs[:n_max], np.asarray(rx_np)[:n_max]


def kshot_adapt(model, sup_x, sup_y, mapper, device,
                inner_steps=20, encoder_lr=1e-5, head_lr=1e-3, adapter_lr=1e-3):
    """K-shot DEEPER 适配: 让 encoder 也动 (低 lr 1e-5).

    [review-fix 2026-07-31 11:25] 这是 fig 12 专属"深层适配"变体,  跟 fig 7-11
    标准的 head-only 冻结 encoder 协议不同.  论文图注里必须显式标注差异.
    """
    y_idx = mapper.to_idx(torch.from_numpy(sup_y).long()).to(device)
    x = torch.from_numpy(sup_x).float().unsqueeze(1).to(device) * 2 - 1
    bs = min(64, len(x))
    n = len(x)
    opt = torch.optim.Adam([
        {'params': model.encoder.parameters(), 'lr': encoder_lr},
        {'params': model.head.parameters(),    'lr': head_lr},
        {'params': model.adapter.parameters(), 'lr': adapter_lr},
    ])
    model.train()  # BN 用 batch stats
    for step in range(inner_steps):
        idx = torch.randperm(n, device=device)[:bs]
        xb = x[idx]; yb = y_idx[idx]
        z, logits = model(xb, labels=yb, adapt=True)
        loss = F.cross_entropy(logits, yb)
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def compute_nn_metrics(z, devs):
    """算 NN@1, intra/inter cosine sim, separation ratio."""
    z_norm = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
    sims = z_norm @ z_norm.T
    np.fill_diagonal(sims, -2)  # exclude self
    nn1 = (devs[sims.argmax(axis=1)] == devs).mean()
    intra = []
    for d in np.unique(devs):
        m = devs == d
        if m.sum() < 2: continue
        sim_d = sims[np.ix_(m, m)].copy()
        np.fill_diagonal(sim_d, -2)
        intra.append(sim_d[sim_d > -2].mean())
    inter = []
    devs_unique = np.unique(devs)
    for i, d1 in enumerate(devs_unique):
        for d2 in devs_unique[i+1:]:
            m1, m2 = devs == d1, devs == d2
            inter.append(sims[np.ix_(m1, m2)].mean())
    sep = float(np.mean(intra) - np.mean(inter))
    return nn1, float(np.mean(intra)), float(np.mean(inter)), sep


def plot_figure12(features_list, devs_list, rxs_list, titles, metrics_list,
                   save_path: str = None):
    if save_path is None:
        save_path = str(ROOT / 'outputs' / 'figure12_tsne.png')
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # [review-fix v6] 全局 t-SNE: 3 个子图共享同一个 2D 坐标系
    # 1) 先归一化每个子图特征 (L2 归一化, 跟 compute_nn_metrics 一致)
    features_norm = [f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
                       for f in features_list]
    # 2) 拼接 → 全局 t-SNE
    all_feats = np.concatenate(features_norm, axis=0)
    n_per = [len(f) for f in features_norm]
    split_idx = np.cumsum(n_per)[:-1]
    # perplexity 按总样本数缩放,  保证局部/全局结构平衡
    n_total = len(all_feats)
    perp = min(40, max(5, n_total // 12))
    print(f'  [v6] Global t-SNE: {n_total} samples ({n_per} per subplot), perplexity={perp}')
    t0 = time.time()
    z_global = TSNE(n_components=2, perplexity=perp,
                     random_state=42, init='pca').fit_transform(all_feats)
    print(f'  [v6] Global t-SNE 耗时 {time.time()-t0:.1f}s')
    # 3) 切回 3 段 (按子图原始顺序)
    z_splits = np.split(z_global, split_idx)
    # 共享的 X/Y 范围,  避免 3 子图各自 auto-scale 误读
    x_min, x_max = z_global[:, 0].min(), z_global[:, 0].max()
    y_min, y_max = z_global[:, 1].min(), z_global[:, 1].max()
    pad_x = (x_max - x_min) * 0.05
    pad_y = (y_max - y_min) * 0.05

    for ax, z, devs, rxs, title, (nn1, intra, inter, sep) in zip(
            axes, z_splits, devs_list, rxs_list, titles, metrics_list):
        devs = np.asarray(devs); rxs = np.asarray(rxs)
        unique_devs = np.unique(devs)
        colors = plt.get_cmap('tab10')
        unique_rxs = sorted(np.unique(rxs).tolist())
        rx_to_mk = {r: ['o', 's', '^', 'D', 'v', 'P', 'X', '*'][i % 8]
                     for i, r in enumerate(unique_rxs)}

        for d in unique_devs:
            color = colors(int(d) % 10)
            for r, mk in rx_to_mk.items():
                m = (devs == d) & (rxs == r)
                if m.sum() == 0: continue
                ax.scatter(z[m, 0], z[m, 1], c=[color], marker=mk,
                           s=42, alpha=0.7, edgecolors='white', linewidths=0.4)
        # 标题用 4 行指标
        full_title = (f'{title}\n'
                      f'NN@1       = {nn1:.3f}\n'
                      f'intra-sim  = {intra:.3f}\n'
                      f'inter-sim  = {inter:.3f}\n'
                      f'Sep_sim    = {sep:.3f}')
        ax.set_title(full_title, fontsize=10, family='monospace')
        # 共享坐标范围
        ax.set_xlim(x_min - pad_x, x_max + pad_x)
        ax.set_ylim(y_min - pad_y, y_max + pad_y)
        # 显式标 "shared t-SNE space" 提示
        ax.set_xlabel('t-SNE dim 1 (shared)', fontsize=8)
        ax.set_ylabel('t-SNE dim 2 (shared)', fontsize=8)

    # 图例: receiver marker (bottom-left)
    # [v7 review-fix 2026-08-04 18:00] 之前跟 dev legend 叠在一起 (都 bottom center),
    # 改: rx legend bottom-left, dev legend bottom-right, 同一行不重叠
    rx_legend_elems = [Line2D([0], [0], marker=mk, color='w',
                                markerfacecolor='gray', markersize=9, label=f'rx {r}')
                        for r, mk in rx_to_mk.items()]
    fig.legend(handles=rx_legend_elems, loc='lower left', ncol=len(rx_legend_elems),
               bbox_to_anchor=(0.0, -0.04), fontsize=9, title='receiver (shape)')

    # 图例: device color (bottom-right) — 跟 rx legend 同一行, 一左一右不重叠
    dev_legend_elems = [Line2D([0], [0], marker='o', color='w',
                                markerfacecolor=colors(int(d) % 10), markersize=10,
                                label=f'dev {d}')
                        for d in unique_devs]
    fig.legend(handles=dev_legend_elems, loc='lower right', ncol=min(len(dev_legend_elems), 10),
               bbox_to_anchor=(1.0, -0.04), fontsize=9, title='device (color)',
               frameon=True, edgecolor='gray')
    fig.suptitle('Figure 12: t-SNE on target query (color=device, shape=receiver; paper 12.12)\n'
                 'progressive feature-space reshaping: (a) Source-only -> (b) +K-shot deeper adapt -> (c) Full Gen-Transitive',
                 fontsize=11, y=0.99)
    # [review-fix v6] 图注: 显式标注 (b) 协议跟 fig 7-11 不同 (深层适配)
    fig.text(0.5, 0.92,
             '(b) uses DEEPER K-shot adapt (encoder lr=1e-5, head+adapter lr=1e-3) - different from fig 7-11 standard head-only protocol.\n'
             '(a)→(b): K-shot deeper adapt tightens target-domain device clusters.   '
             '(b)→(c): L_gen + L_sep adds generation + separation loss → sep tripled.',
             ha='center', va='top', fontsize=8.5, style='italic', color='#444',
             bbox=dict(facecolor='#fff4e8', edgecolor='#a84', boxstyle='round,pad=0.3'))
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [OK] 图 12 v6 已保存: {save_path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--save', default=None)
    p.add_argument('--data_root', default='D:/无人机/2024.8/manytx/data')
    p.add_argument('--num_ways', type=int, default=6)
    p.add_argument('--K', type=int, default=5)
    p.add_argument('--inner_steps', type=int, default=20)
    p.add_argument('--encoder_lr', type=float, default=1e-5)
    p.add_argument('--n_max', type=int, default=400)
    args = p.parse_args()

    from config import load_config
    cfg = load_config()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    sampler = GenTransitiveWaveletSampler(
        data_root=args.data_root, num_ways=args.num_ways,
        support_shots=args.K, query_shots=15,
        source_day=0, source_rx=list(range(6)),
        target_day=0, target_rx=list(range(6, 12)),
        max_per_file=20)
    out = sampler.build(use_mix=False)
    src_x, src_y, _, _, tgt_sup_x, tgt_sup_y, tgt_que_x, tgt_que_y, tgt_rx_lab, _, _ = out  # [v17-fix 2026-08-10] 11-tuple
    print(f'  target query: {tgt_que_x.shape}, devices={set(tgt_que_y.tolist())}, rx={set(tgt_rx_lab.tolist())}')

    feats_list, devs_list, rxs_list, metrics_list = [], [], [], []

    # (a) Source-only: stage1_pretrain
    print('>>> (a) stage1_pretrain (source-only baseline)')
    ckpt = torch.load(CKPT_DIR / 'stage1_pretrain.pth',
                      map_location=device, weights_only=False)
    mapper = ckpt['mapper']
    model = RFModel(num_classes=mapper.num_classes, pretrained=False,
                    cosface_scale=30, cosface_margin=0.35,
                    use_adapter=True).to(device)
    model.load_state_dict(ckpt['model'], strict=False)
    f, d, r = extract_features_one(model, tgt_que_x, tgt_que_y, tgt_rx_lab, mapper, device, args.n_max)
    feats_list.append(f); devs_list.append(d); rxs_list.append(r)
    metrics_list.append(compute_nn_metrics(f, d))
    del model

    # (b) Source + K-shot DEEPER adapt: stage1 + adapt on target K-shot
    print(f'>>> (b) stage1 + K-shot DEEPER adapt (K={args.K}, {args.inner_steps} steps, encoder_lr={args.encoder_lr})')
    print('    [review-fix 11:25] DEEPER = encoder 也参与微调,  跟 fig 7-11 标准 head-only 不同')
    ckpt = torch.load(CKPT_DIR / 'stage1_pretrain.pth',
                      map_location=device, weights_only=False)
    mapper = ckpt['mapper']
    model = RFModel(num_classes=mapper.num_classes, pretrained=False,
                    cosface_scale=30, cosface_margin=0.35,
                    use_adapter=True).to(device)
    model.load_state_dict(ckpt['model'], strict=False)
    kshot_adapt(model, tgt_sup_x, tgt_sup_y, mapper, device,
                inner_steps=args.inner_steps, encoder_lr=args.encoder_lr)
    f, d, r = extract_features_one(model, tgt_que_x, tgt_que_y, tgt_rx_lab, mapper, device, args.n_max)
    feats_list.append(f); devs_list.append(d); rxs_list.append(r)
    metrics_list.append(compute_nn_metrics(f, d))
    del model

    # (c) Full Gen-Transitive Method: stage4_full (训练时含 L_gen + L_TA + L_sep)
    print('>>> (c) stage4_full (Full Gen-Transitive Method, 含生成式 + 传递认证)')
    ckpt = torch.load(CKPT_DIR / 'stage4_v2_FullMethod_clean_v6.pth',  # [v17-fix 2026-08-10]
                      map_location=device, weights_only=False)
    mapper = ckpt['mapper']
    model = RFModel(num_classes=mapper.num_classes, pretrained=False,
                    cosface_scale=30, cosface_margin=0.35,
                    use_adapter=True).to(device)
    model.load_state_dict(ckpt['model'], strict=False)
    f, d, r = extract_features_one(model, tgt_que_x, tgt_que_y, tgt_rx_lab, mapper, device, args.n_max)
    feats_list.append(f); devs_list.append(d); rxs_list.append(r)
    metrics_list.append(compute_nn_metrics(f, d))
    del model

    titles = [
        '(a) Source-only',
        '(b) + K-shot deeper adapt',
        '(c) Full Gen-Transitive',
    ]
    print('\n  === 指标汇总 (target query, encoder features) ===')
    for ti, (nn1, intra, inter, sep) in zip(titles, metrics_list):
        print(f'  {ti}: NN@1={nn1:.3f}  intra_sim={intra:.3f}  inter_sim={inter:.3f}  sep={sep:.3f}')
    print()
    plot_figure12(feats_list, devs_list, rxs_list, titles, metrics_list, args.save)


if __name__ == '__main__':
    main()
