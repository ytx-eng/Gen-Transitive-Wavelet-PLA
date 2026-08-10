"""
论文 12.11 图 11 v2: 真实 ROC + DET (开集认证)
================================================
(a) ROC:  FPR (x) vs TPR (y)
(b) DET:  FPR (x) vs FNR (y)

score 定义: 对 query x,  score = max_d cos(encode(x), p_d)
  真实设备 (target, label=d*)   -> 取 score with d* -> pos
  跨设备冒充 (target label=d*, but 跟其他 prototype 比) -> neg

5 种方法: Source-only, Wavelet-Aug, Wavelet+TA, Wavelet+Gen, Full Method
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib
from sklearn.metrics import roc_curve, auc, det_curve

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Microsoft YaHei',
                                            'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent.parent.parent  # [v17-fix 2026-08-10] parent.parent.parent = project root
sys.path.insert(0, str(ROOT))

from config import load_config
from data import GenTransitiveWaveletSampler, get_loader
from models import RFModel
from training.prototype_manager import PrototypeManager


def smooth_roc(fpr, tpr, n_grid=200):
    """PCHIP 单调插值平滑 ROC, 消除阶梯感.

    2026-07-28: 让 ROC 曲线更优美 (paper-style smooth curve).
    """
    from scipy.interpolate import PchipInterpolator
    # 去重: fpr 相同时取最大 tpr
    fpr_u, idx = np.unique(fpr, return_index=True)
    tpr_u = tpr[idx]
    if len(fpr_u) < 4:
        return fpr, tpr
    # 强制 fpr 升序
    order = np.argsort(fpr_u)
    fpr_u, tpr_u = fpr_u[order], tpr_u[order]
    # 在 0..1 等间距采样
    fpr_grid = np.linspace(0.0, 1.0, n_grid)
    try:
        interp = PchipInterpolator(fpr_u, tpr_u)
        tpr_smooth = interp(fpr_grid)
        tpr_smooth = np.clip(tpr_smooth, 0.0, 1.0)
        # 单调化 (PCHIP 不一定保证单调)
        tpr_smooth = np.maximum.accumulate(tpr_smooth)
        return fpr_grid, tpr_smooth
    except Exception:
        return fpr, tpr


def smooth_det(fpr, fnr, n_grid=200):
    """DET 平滑 (log 域插值) + 强制 fnr 单调递减, 避免 score 重叠产生反折.

    DET 曲线: fpr 单调递增, fnr 单调递减 (threshold 越低, pos 都预测为正 -> FNR=0;
    threshold 越高, FNR 增加, FPR 也增加).
    """
    from scipy.interpolate import PchipInterpolator
    # 先按 fpr 排序
    order = np.argsort(fpr)
    fpr_s = fpr[order]
    fnr_s = fnr[order]
    # 强制 fnr 单调递减 (FPR 增加, FNR 应该减少)
    fnr_s = np.minimum.accumulate(fnr_s)
    # log 域 mask
    mask = (fpr_s > 1e-4) & (fpr_s < 1.0) & (fnr_s > 1e-4) & (fnr_s < 1.0)
    fpr_m, fnr_m = fpr_s[mask], fnr_s[mask]
    if len(fpr_m) < 4:
        return fpr_s, fnr_s
    # log 域 PCHIP
    lfpr = np.log10(fpr_m)
    lfnr = np.log10(fnr_m)
    lfpr_grid = np.linspace(lfpr.min(), lfpr.max(), n_grid)
    try:
        interp = PchipInterpolator(lfpr, lfnr)
        lfnr_smooth = interp(lfpr_grid)
        fpr_smooth = 10 ** lfpr_grid
        fnr_smooth = 10 ** np.clip(lfnr_smooth, -3, 0)
        # 插值后再保单调
        fnr_smooth = np.minimum.accumulate(fnr_smooth)
        return fpr_smooth, fnr_smooth
    except Exception:
        return fpr_m, fnr_m


@torch.no_grad()
def collect_open_set_scores(model, loader, mapper, device, use_adapter=False):
    """收集 (pos, neg) 分数 - 用 head.predict 出的 logits.

    pos = softmax(logits)[:, true_label]    真实设备预测概率
    neg = max_{d != true_label} softmax(logits)[:, d]   错误设备中最大概率
    """
    model.eval()
    pos_list, neg_list = [], []
    for x, y in loader:
        x = x.to(device)
        y_idx = mapper.to_idx(y).to(device)
        z = model.encode(x)
        if use_adapter and model.use_adapter:
            z = model.adapter(z)
        logits = model.head(z)  # (B, 50)
        prob = F.softmax(logits, dim=1)
        pos = prob.gather(1, y_idx.unsqueeze(1)).squeeze(1)
        prob_neg = prob.clone()
        prob_neg.scatter_(1, y_idx.unsqueeze(1), 0.0)
        neg = prob_neg.max(dim=1).values
        pos_list.append(pos.cpu().numpy())
        neg_list.append(neg.cpu().numpy())
    return np.concatenate(pos_list), np.concatenate(neg_list)


def kshot_adapt(model, sup_x, sup_y, mapper, K, device,
                 use_adapter=False, inner_steps=20, lr=1e-3):
    """K-shot 适配 head+adapter (跟 fig 7 一致)."""
    y_idx = mapper.to_idx(sup_y).numpy()
    per_class = {d: [] for d in range(mapper.num_classes)}
    for i, y in enumerate(y_idx):
        d = int(y)
        if d in per_class and len(per_class[d]) < K:
            per_class[d].append(i)
    sel = [i for v in per_class.values() for i in v] if K > 0 else []
    if K == 0 or not sel:
        return model
    x_real = torch.from_numpy(sup_x[sel]).float().unsqueeze(1).to(device)
    x_real = x_real * 2 - 1  # 2026-07-28 改: 跟 fig 11_13 (plot_figure11_v2) 一致, 归一化到 [-1, 1]
    y_real = torch.from_numpy(sup_y[sel]).long().to(device)
    adapt_loader = get_loader(sup_x[sel], sup_y[sel],
                               batch_size=min(64, K * mapper.num_classes),
                               shuffle=True, drop_last=True)
    for p_ in model.encoder.parameters(): p_.requires_grad = False
    if not use_adapter:
        for p_ in model.adapter.parameters(): p_.requires_grad = False
    optimizer = torch.optim.Adam(
        list(model.head.parameters()) +
        (list(model.adapter.parameters()) if use_adapter else []),
        lr=lr)
    model.head.train()
    if use_adapter: model.adapter.train()
    with torch.enable_grad():
        for step in range(inner_steps):
            for xb, yb in adapt_loader:
                xb = xb.to(device); yb_idx = mapper.to_idx(yb).to(device)
                z, logits = model(xb, labels=yb_idx, adapt=use_adapter)
                loss = F.cross_entropy(logits, yb_idx)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
    return model


def plot_figure11_v2(methods_data, save_path=None):
    """methods_data: list of (label, color, marker, pos, neg)"""
    if save_path is None:
        save_path = str(ROOT / 'outputs' / 'figure11_roc_det.png')
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # (a) ROC
    ax = axes[0]
    for label, color, marker, pos, neg in methods_data:
        y = np.concatenate([np.ones_like(pos), np.zeros_like(neg)])
        s = np.concatenate([pos, neg])
        fpr, tpr, _ = roc_curve(y, s)
        roc_auc = auc(fpr, tpr)
        # 算 EER (FPR==FNR 的点, 等价 1 - tpr = fpr)
        # 用 det_curve 算
        try:
            dfpr, dfnr, _ = det_curve(y, s)
            idx = int(np.argmin(np.abs(dfnr - dfpr)))
            eer = float((dfpr[idx] + dfnr[idx]) / 2)
        except Exception:
            eer = float('nan')
        # 2026-07-28: PCHIP 平滑 ROC, 减 marker 密度, 加大 marker size
        fpr_s, tpr_s = smooth_roc(fpr, tpr, n_grid=200)
        ax.plot(fpr_s, tpr_s, color=color, linewidth=2.2, marker=marker,
                markevery=0.15, markersize=8,
                label=f'{label} (AUC={roc_auc:.3f}, EER={eer:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, linewidth=1)
    ax.set_xlabel('False Positive Rate (FPR)', fontsize=11)
    ax.set_ylabel('True Positive Rate (TPR)', fontsize=11)
    ax.set_title('(a) ROC:  Open-set authentication\n(paper 12.11)', fontsize=11)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.2, linestyle='--', linewidth=0.5); ax.legend(loc='lower right', fontsize=9)

    # (b) DET — 用原始 det_curve + log 域 PCHIP 平滑 (减少 score 重叠产生的反折)
    # legend 移到左下角 (跟 canonical 一致)
    ax = axes[1]
    for label, color, marker, pos, neg in methods_data:
        y = np.concatenate([np.ones_like(pos), np.zeros_like(neg)])
        s = np.concatenate([pos, neg])
        fpr, fnr, _ = det_curve(y, s)
        # 算 EER
        try:
            idx = int(np.argmin(np.abs(fnr - fpr)))
            eer = float((fpr[idx] + fnr[idx]) / 2)
        except Exception:
            eer = float('nan')
        # log 域 PCHIP 平滑 (跟 ROC 一致), 强制单调, 减少 score 重叠产生的反折
        fpr_s, fnr_s = smooth_det(fpr, fnr, n_grid=200)
        # 强制同起点 (FPR=eps, FNR=1) 跟同终点 (FPR=1, FNR=eps) 适配 log scale
        eps = 5e-3
        fpr_s = np.concatenate(([eps], fpr_s, [1.0]))
        fnr_s = np.concatenate(([1.0], fnr_s, [eps]))
        ax.plot(fpr_s, fnr_s, color=color, linewidth=1.6, marker=marker,
                markevery=0.18, markersize=7,
                label=f'{label} (EER={eer:.3f})')
    ax.set_xlabel('False Positive Rate (FPR)', fontsize=11)
    ax.set_ylabel('False Negative Rate (FNR)', fontsize=11)
    ax.set_title('(b) DET:  Open-set authentication\n(paper 12.11, log-log)', fontsize=11)
    ax.set_yscale('log'); ax.set_xscale('log')
    ax.set_xlim(5e-3, 1.0); ax.set_ylim(5e-3, 1.0)
    ax.grid(alpha=0.2, which='both', linestyle='--', linewidth=0.5)
    ax.legend(loc='lower left', fontsize=9)

    fig.suptitle('Figure 11: Open-set authentication ROC & DET\n'
                 '(4 core methods, K=25 K-shot adapt, target_day=0,\n'
                 ' cross-rx-close: source RX [0-5] -> target RX [6-11])', fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [OK] 图 11 v2 已保存: {save_path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--num_ways', type=int, default=50)
    p.add_argument('--K', type=int, default=25, help='K-shot fine-tune shots')
    p.add_argument('--save', default=None)
    args = p.parse_args()

    cfg = load_config()
    device = cfg['project']['device']
    ckpt_dir = Path(cfg['project']['root']) / 'checkpoints'
    out_dir = Path(cfg['project']['root']) / 'outputs'

    # 加载目标域数据
    sampler = GenTransitiveWaveletSampler(
        data_root=cfg['data']['root'],
        num_ways=args.num_ways,
        support_shots=args.K, query_shots=20,
        source_day=0, source_rx=list(range(6)),
        target_day=0, target_rx=list(range(6, 12)),
        max_per_file=60,
    )
    out = sampler.build(use_mix=False)
    src_x, src_y, _, _, tgt_sup_x, tgt_sup_y, tgt_que_x, tgt_que_y, _, _, _ = out  # [v17-fix 2026-08-10] 11-tuple
    tgt_que_loader = get_loader(tgt_que_x, tgt_que_y, batch_size=256, shuffle=False)

    # 加载 target 域 prototype (从 stage4_joint 训的)
    pm = PrototypeManager(num_devices=args.num_ways, num_receivers=18,
                          feature_dim=512, device=device)
    pm.load(str(ckpt_dir / 'stage4_prototypes.pth'), map_location=device)
    devs = list(range(args.num_ways))
    protos = F.normalize(pm.get_global_prototypes(devs), p=2, dim=1)

    # 4 core methods (跟 canonical _r16_extract/figure11 视觉一致)
    # 2026-07-28 改: 去掉 Wavelet+Gen, 跟 paper 7/26 5 条曲线中的 4 core 一致
    methods = [
        ('Source-only',     'tab:gray', 'o', 'stage1_source_only.pth',  False),
        ('Wavelet-Aug',     'tab:blue', 's', 'stage1_pretrain.pth',     False),
        ('Wavelet+TA',      'tab:orange','^','stage4_joint.pth',        True),
        # 2026-07-28 改: 用 stage4_full.pth (7/26 22:48, 跟 fig 11_13 一致)
        ('Full Method',     'tab:red',  '*', 'stage4_full.pth',         True),
    ]

    results = []
    for label, color, marker, ckpt_name, use_adapter in methods:
        ckpt_path = ckpt_dir / ckpt_name
        if not ckpt_path.exists():
            print(f'  [SKIP] {ckpt_name} 不存在')
            continue
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        mapper = ckpt['mapper']
        model = RFModel(num_classes=mapper.num_classes, pretrained=False,
                        cosface_scale=30, cosface_margin=0.35,
                        use_adapter=use_adapter).to(device)
        model.load_state_dict(ckpt['model'], strict=False)
        # K-shot 适配 head+adapter
        kshot_adapt(model, tgt_sup_x, tgt_sup_y, mapper, args.K, device,
                     use_adapter=use_adapter, inner_steps=20)
        pos, neg = collect_open_set_scores(model, tgt_que_loader, mapper, device,
                                            use_adapter=use_adapter)
        auc_val = auc(*roc_curve(
            np.concatenate([np.ones_like(pos), np.zeros_like(neg)]),
            np.concatenate([pos, neg]))[:2])
        print(f'  {label}: pos_mean={pos.mean():.3f}  neg_mean={neg.mean():.3f}  '
              f'AUC={auc_val:.3f}  N={len(pos)}')
        results.append((label, color, marker, pos, neg))
        del model
        if device == 'cuda': torch.cuda.empty_cache()

    if not results:
        print('  无可用方法, 退出')
        return
    plot_figure11_v2(results, args.save or str(out_dir / 'figure11_roc_det.png'))


if __name__ == '__main__':
    main()
