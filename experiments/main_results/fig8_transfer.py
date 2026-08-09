"""
论文 12.8 图 8 R19 v16:  1x2  跨接收机 transfer matrix M_{s,t}
=================================================================
R19 layout (1x2, K=10, src=[0,1,2], tgt=[12,15,16]) + R16 v3 数据流
(K_from='tgt', 支持集和查询都从 tgt_rx 取,  transductive few-shot)

关键 R19 修复 (R16 v3 基础上):
  -  baseline: stage1_pretrain.pth (R19 Wavelet-Aug ckpt,  val_acc=89% on source)
  -  full method: stage4_joint.pth (R19 Full 9-loss ckpt,  use_adapter=True)
  -  K-shot 适配:  支持 K=10 来自 tgt_rx,  query = 剩余 tgt_rx
  -  每个 cell 重新加载 ckpt,  避免 cell 间 head 污染
  -  K=10 inner_steps=20 lr=1e-3 (跟 R16 v3 一致,  跨接收机已足够)
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Microsoft YaHei',
                                            'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import load_config
from data import get_loader
from data.wisig_dataset import collect_all_samples, stft_feature
from models import RFModel


@torch.no_grad()
def evaluate_acc(model, x, y, mapper, device, use_adapter=False):
    """直接 evaluate head 输出."""
    model.eval()
    correct = 0; total = 0
    for i in range(0, len(x), 256):
        xb = torch.from_numpy(x[i:i+256]).float().unsqueeze(1).to(device)
        xb = xb * 2 - 1
        yb = mapper.to_idx(torch.from_numpy(y[i:i+256]).long()).to(device)
        z = model.encode(xb)
        if use_adapter and getattr(model, 'use_adapter', False):
            z = model.adapter(z)
        logits = model.head(z)
        pred = logits.argmax(1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)
    return correct / max(1, total)


def kshot_eval_cell(model, sup_x, sup_y, que_x, que_y, mapper, K, device,
                     use_adapter=False, inner_steps=20, lr=1e-3):
    """K-shot 适配 head+adapter,  在 que 上评估 acc.  R16 v3 默认 inner_steps=20 lr=1e-3."""
    y_idx = mapper.to_idx(sup_y).numpy()
    per_class = {d: [] for d in range(mapper.num_classes)}
    for i, y in enumerate(y_idx):
        d = int(y)
        if d in per_class and len(per_class[d]) < K:
            per_class[d].append(i)
    sel = [i for v in per_class.values() for i in v] if K > 0 else []
    if K == 0 or not sel:
        return evaluate_acc(model, que_x, que_y, mapper, device, use_adapter)
    for p_ in model.encoder.parameters(): p_.requires_grad = False
    if not use_adapter:
        for p_ in model.adapter.parameters(): p_.requires_grad = False
    optimizer = torch.optim.Adam(
        list(model.head.parameters()) +
        (list(model.adapter.parameters()) if use_adapter else []),
        lr=lr)
    model.head.train()
    if use_adapter: model.adapter.train()
    sup_x_sel = sup_x[sel]; sup_y_sel = sup_y[sel]
    adapt_loader = get_loader(sup_x_sel, sup_y_sel,
                               batch_size=min(64, K * mapper.num_classes),
                               shuffle=True, drop_last=True)
    with torch.enable_grad():
        for step in range(inner_steps):
            for xb, yb in adapt_loader:
                xb = xb.to(device); yb_idx = mapper.to_idx(yb).to(device)
                z, logits = model(xb, labels=yb_idx, adapt=use_adapter)
                loss = F.cross_entropy(logits, yb_idx)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
    return evaluate_acc(model, que_x, que_y, mapper, device, use_adapter)


def compute_transfer_matrix(ckpt_path, use_adapter, raw, devs,
                              src_rxs, tgt_rxs, K, mapper, device, label):
    """R16 v3 策略:  K_from='tgt'  (支持 + 查询都来自 tgt_rx).  关键差异."""
    matrix = np.zeros((len(src_rxs), len(tgt_rxs)))
    print(f'\n>>> {label}: 加载 {Path(ckpt_path).name}')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    for si, srx in enumerate(src_rxs):
        for ti, trx in enumerate(tgt_rxs):
            sup_x, sup_y, que_x, que_y = [], [], [], []
            n_skipped = 0
            for d in devs:
                if trx not in raw[d]:
                    n_skipped += 1; continue
                if len(raw[d][trx]) < K + 5:
                    n_skipped += 1; continue
                # R16 v3 关键:  K-shot support 来自 tgt_rx,  query = 全部 tgt_rx (含 support)
                #    (R16 v3 是 sup+que 都从 tgt 取,  这样支持集在 query 内部,  N_que=1000)
                for I, Q in raw[d][trx][:K]:
                    sup_x.append(stft_feature(I, Q)); sup_y.append(d)
                for I, Q in raw[d][trx]:
                    que_x.append(stft_feature(I, Q)); que_y.append(d)
            if not sup_x:
                print(f'  [SKIP] srx={srx} trx={trx}: no data ({n_skipped}/{len(devs)} skipped)')
                continue
            sup_x = np.stack(sup_x, axis=0).astype(np.float32)
            sup_y = np.array(sup_y, dtype=np.int64)
            que_x = np.stack(que_x, axis=0).astype(np.float32)
            que_y = np.array(que_y, dtype=np.int64)
            # 关键:  每次从原始 ckpt 重新加载 head/adapter,  避免 cell 间污染
            model = RFModel(num_classes=mapper.num_classes, pretrained=False,
                             cosface_scale=30, cosface_margin=0.35,
                             use_adapter=use_adapter).to(device)
            model.load_state_dict(ckpt['model'], strict=False)
            acc = kshot_eval_cell(model, sup_x, sup_y, que_x, que_y, mapper, K, device,
                                    use_adapter=use_adapter)
            matrix[si, ti] = acc
            print(f'  M[{srx},{trx}] = {acc*100:.1f}%  '
                  f'(N_sup={len(sup_x)}, N_que={len(que_x)}, skipped={n_skipped})')
            del model
            if device == 'cuda': torch.cuda.empty_cache()
    return matrix


def plot_figure8_sxsx(M_a, M_b, src_rxs, tgt_rxs, save_path):
    """1x2 布局:  左 (a) Source-only,  右 (b) Full Method"""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    all_vals = np.concatenate([M_a.flatten(), M_b.flatten()])
    vmin = max(0.0, float(all_vals.min()) - 0.02)
    vmax = min(1.0, float(all_vals.max()) + 0.02)
    for ax, M, label, sub in [
        (axes[0], M_a, '(a) Source-only baseline  (no Wavelet-Aug)', '(a)'),
        (axes[1], M_b, '(b) Full Method  (L_TA + Gen + adapter)', '(b)'),
    ]:
        im = ax.imshow(M, cmap='RdYlGn', vmin=vmin, vmax=vmax, aspect='auto')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                color = 'white' if M[i, j] < (vmin + vmax) / 2 else 'black'
                ax.text(j, i, f'{M[i, j]*100:.1f}', ha='center', va='center',
                        color=color, fontsize=15, fontweight='bold')
        ax.set_xticks(range(len(tgt_rxs))); ax.set_xticklabels([f'$rx_{{{r}}}$' for r in tgt_rxs], fontsize=12)
        ax.set_yticks(range(len(src_rxs))); ax.set_yticklabels([f'$rx_{{{r}}}$' for r in src_rxs], fontsize=12)
        ax.set_xlabel('Target receiver $t$', fontsize=12)
        ax.set_ylabel('Source receiver $s$', fontsize=12)
        mean = M.mean(); mx = M.max()
        ax.set_title(f'{label}\nmean={mean:.3f}  max={mx:.3f}', fontsize=11)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='10-shot accuracy')
    gain = M_b.mean() - M_a.mean()
    pos_count = int(np.sum(M_b > M_a))
    fig.suptitle('Figure 8: Transfer matrix $M_{s,t}$  (10-shot per-pair fine-tune on 50 devices;  paper 12.8)',
                 fontsize=12, y=0.98)
    fig.text(0.5, 0.01,
             f'Mean gain (b - a) = {gain:+.3f}   (positive on {pos_count}/9 (s,t) cells)',
             ha='center', fontsize=10,
             bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow',
                       edgecolor='gray', alpha=0.85))
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [OK] Figure 8 (1x2) 已保存: {save_path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--K', type=int, default=10)
    p.add_argument('--save', default=None)
    p.add_argument('--num_ways', type=int, default=50)
    p.add_argument('--max_per_file', type=int, default=20)
    args = p.parse_args()

    cfg = load_config()
    device = cfg['project']['device']
    ckpt_dir = Path(cfg['project']['root']) / 'checkpoints'
    out_dir = Path(cfg['project']['root']) / 'outputs'

    src_rxs = [0, 1, 2]
    tgt_rxs = [12, 15, 16]

    raw = collect_all_samples(cfg['data']['root'], day=0, num_ways=args.num_ways,
                              rx_range=list(range(18)), max_per_file=args.max_per_file)
    devs = sorted(raw.keys())
    print(f'  设备数: {len(devs)}, 源 rx: {src_rxs}, 目标 rx: {tgt_rxs}, K={args.K}, max_per_file={args.max_per_file}')

    # mapper 来自 stage1_pretrain.pth
    s1_ckpt = torch.load(ckpt_dir / 'stage1_pretrain.pth',
                          map_location=device, weights_only=False)
    mapper = s1_ckpt['mapper']

    # ---- (a) Source-only baseline:  stage1_pretrain.pth (Wavelet-Aug,  no adapter) ----
    M_a = compute_transfer_matrix(
        ckpt_dir / 'stage1_mix_complex.pth',
        False,
        raw, devs, src_rxs, tgt_rxs,
        args.K, mapper, device,
        '(a) Source-only (stage1_mix_complex,  Wavelet-Aug,  no adapter)')

    # ---- (b) Full Method:  stage4_joint.pth (L_TA + Gen + adapter) ----
    M_b = compute_transfer_matrix(
        ckpt_dir / 'stage4_joint.pth',
        True,
        raw, devs, src_rxs, tgt_rxs,
        args.K, mapper, device,
        '(b) Full Method (stage4_joint,  L_TA + Gen + adapter)')

    print(f'\n  (a) mean={M_a.mean():.3f}  max={M_a.max():.3f}')
    print(f'  (b) mean={M_b.mean():.3f}  max={M_b.max():.3f}')
    print(f'  Gain (b-a) = {M_b.mean() - M_a.mean():+.3f}')
    plot_figure8_sxsx(M_a, M_b, src_rxs, tgt_rxs,
                       args.save or str(out_dir / 'figure8_transfer_matrix.png'))


if __name__ == '__main__':
    main()
