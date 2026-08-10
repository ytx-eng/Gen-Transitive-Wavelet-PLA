"""
复现 R16 canonical fig 9 (论文 12.9, 50.1% Full Method)
========================================================
设置 (跟 outputs/_r16_extract/figure9_loss_ablation.png 一致):
  - 5 消融用 15-epoch ckpt (7/23 9:53-9:59 训的, OLD STFT)
  - Full Method 用 stage4_full_15ep.pth (7/23 10:10 训的, OLD STFT)
  - K=10, inner_steps=5, 1 seed
  - eval: head only (model.eval() + logits.argmax, 不加 prototype)

用法:
  python code/eval/rerun_fig9_canonical.py --seeds 0
  python code/eval/rerun_fig9_canonical.py --seeds 0 1 2   # multi-seed

输出:
  - aux_data/kshot_fig9_canonical.json
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import load_config
from data import GenTransitiveWaveletSampler, get_loader
from models import RFModel

CKPT = ROOT / 'checkpoints'

# 5 消融 15-epoch ckpt (7/23 9:53-9:59 训, OLD STFT 训)
# Full Method 15-epoch ckpt (7/23 10:10 训, OLD STFT 训)
ablations = [
    ('w/o L_TA',     CKPT / 'stage4_no_L_TA.pth.15ep',     True),
    ('w/o L_TA-gen', CKPT / 'stage4_no_L_TA_gen.pth.15ep', True),
    ('w/o L_id',     CKPT / 'stage4_no_L_id.pth.15ep',     True),
    ('w/o L_style',  CKPT / 'stage4_no_L_style.pth.15ep',  True),
    ('w/o Angular',  CKPT / 'stage4_no_ang.pth.15ep',      True),
    ('Full Method',  CKPT / 'stage4_full_15ep.pth',        True),
]


def kshot_adapt_head_only(model, sup_x, sup_y, mapper, K, device, use_adapter,
                          inner_steps=5, lr=1e-3):
    """R16 era:  冻 encoder + adapter,  只训 head 5 inner_steps."""
    if K == 0 or len(sup_x) == 0:
        return
    for p_ in model.encoder.parameters(): p_.requires_grad = False
    for p_ in model.adapter.parameters(): p_.requires_grad = False
    optimizer = torch.optim.Adam(model.head.parameters(), lr=lr)
    model.head.train()
    adapt_loader = get_loader(sup_x, sup_y,
                               batch_size=min(64, K * mapper.num_classes),
                               shuffle=True, drop_last=True)
    with torch.enable_grad():
        for step in range(inner_steps):
            for xb, yb in adapt_loader:
                xb = xb.to(device); yb_idx = mapper.to_idx(yb).to(device)
                z, logits = model(xb, labels=yb_idx, adapt=use_adapter)
                loss = F.cross_entropy(logits, yb_idx)
                optimizer.zero_grad(); loss.backward(); optimizer.step()


@torch.no_grad()
def eval_acc(model, que_x, que_y, mapper, device, use_adapter):
    """R16 era:  model.eval() + logits.argmax (no prototype)."""
    model.eval()
    correct, total = 0, 0
    for xb, yb in get_loader(que_x, que_y, batch_size=256, shuffle=False):
        xb = xb.to(device); yb_idx = mapper.to_idx(yb).to(device)
        _, logits = model(xb, labels=None, adapt=use_adapter)
        correct += (logits.argmax(1) == yb_idx).sum().item()
        total += yb.size(0)
    return correct / max(1, total)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--K', type=int, default=10)
    p.add_argument('--inner_steps', type=int, default=5)
    p.add_argument('--seeds', type=int, nargs='+', default=[0])
    p.add_argument('--out_json', default='kshot_fig9_canonical.json')
    args = p.parse_args()

    cfg = load_config()
    device = cfg['project']['device']
    out_dir = ROOT.parent / 'aux_data'
    out_dir.mkdir(parents=True, exist_ok=True)

    K = args.K
    inner = args.inner_steps
    print(f'  K={K}, inner_steps={inner}, seeds={args.seeds}')
    print(f'  6 ckpt 全 15-epoch (OLD STFT 训),  R16 era eval (head only, no proto)')

    sampler = GenTransitiveWaveletSampler(
        data_root=cfg['data']['root'], num_ways=50,
        support_shots=K + 5, query_shots=20,
        source_day=0, source_rx=list(range(6)),
        target_day=0, target_rx=list(range(6, 12)),
        max_per_file=40,
        stft_version='old',  # 关键: 15-epoch ckpt 用 OLD STFT 训的
    )
    out = sampler.build(use_mix=False)
    _, _, _, _, tgt_sup_x, tgt_sup_y, tgt_que_x, tgt_que_y, _ = out
    print(f'  目标域 sup={len(tgt_sup_x)}, que={len(tgt_que_x)}')

    results = {n: [] for n, _, _ in ablations}
    for name, ckpt_path, use_adapter in ablations:
        if not ckpt_path.exists():
            print(f'  [SKIP] {name}: {ckpt_path.name} not found')
            continue
        print(f'\n  >> {name} ({ckpt_path.name})')
        for seed in args.seeds:
            torch.manual_seed(seed); np.random.seed(seed)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            mapper = ckpt['mapper']
            model = RFModel(num_classes=mapper.num_classes, pretrained=False,
                            cosface_scale=30, cosface_margin=0.35,
                            use_adapter=use_adapter).to(device)
            model.load_state_dict(ckpt['model'], strict=False)
            kshot_adapt_head_only(model, tgt_sup_x, tgt_sup_y, mapper,
                                   K, device, use_adapter, inner_steps=inner)
            acc = eval_acc(model, tgt_que_x, tgt_que_y, mapper, device, use_adapter)
            results[name].append(acc)
            print(f'    seed={seed}  acc={acc*100:.2f}%')
            del model
            if device == 'cuda': torch.cuda.empty_cache()

    # 保存
    payload = {
        'K': K,
        'inner_steps': inner,
        'seeds': args.seeds,
        'protocol': 'R16 era eval_acc (head only, no proto)',
        'training': '15-epoch stage4 short training, OLD STFT (np.tile repeat)',
        'results': results,
    }
    out_path = out_dir / args.out_json
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f'\n  [saved] {out_path}')
    print(f'\n  K={K} 总结:')
    for name in results:
        vs = results[name]
        if vs:
            m = sum(vs) / len(vs) * 100
            s = np.std(vs) * 100 if len(vs) > 1 else 0.0
            marker = ' ★' if name == 'Full Method' else ''
            print(f'    {name:18s}  {m:6.2f}% ± {s:.2f}%{marker}')


if __name__ == '__main__':
    main()
