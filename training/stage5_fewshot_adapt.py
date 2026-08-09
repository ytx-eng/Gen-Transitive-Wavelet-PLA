"""
Stage 5:  少量目标域适配 (论文 9 节, 公式 58-60)
================================================
冻结 E_θ, 微调 C_ω + A_ν + 目标域原型
每个设备 K 个目标样本 (K ∈ {0, 5, 10, 15, 20, 25})
推理融合:  g_m(x) = η·softmax(C_logits) + (1-η)·cos(z, p_T_m)
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import load_config
from data import GenTransitiveWaveletSampler, get_loader
from models import RFModel, LabelMapper
from training.prototype_manager import PrototypeManager
from losses import JointLoss, JointLossWeights


def evaluate_adapt(model, adapter, loader, mapper, target_protos,
                   device='cuda', eta=0.6, use_adapter=False):
    # 关键: 不调 model.eval() — 让 BN 用 target 域 batch stats (适配后的 head 才能发挥)
    # adapter 也保持 train mode — dropout 0.1 给正则化
    if adapter is not None: pass  # 不设 eval
    correct, total = 0, 0
    correct_proto, total_proto = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device); y_idx = mapper.to_idx(y).to(device)
            z = model.encode(x)
            if use_adapter and adapter is not None:
                z = adapter(z)
            logits = model.head(z)
            pred = logits.argmax(1)
            correct += (pred == y_idx).sum().item()
            total += y.size(0)
            # 原型
            sim = F.linear(F.normalize(z, p=2, dim=1),
                           F.normalize(target_protos, p=2, dim=1))
            pred_p = sim.argmax(1)
            correct_proto += (pred_p == y_idx).sum().item()
            total_proto += y.size(0)
            # 融合
            fused = eta * F.softmax(logits, dim=1) + (1 - eta) * sim
            pred_f = fused.argmax(1)
    return {
        'cls_acc': correct / total,
        'proto_acc': correct_proto / total_proto,
        'n': total,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=None)
    p.add_argument('--ckpt', default='stage4_joint.pth')
    p.add_argument('--num_ways', type=int, default=None)
    p.add_argument('--Ks', type=int, nargs='+', default=[0, 5, 10, 15, 20, 25])
    p.add_argument('--inner_steps', type=int, default=20)
    p.add_argument('--save', default='stage5_adapted.pth')
    args = p.parse_args()

    cfg = load_config(args.config)
    ckpt_dir = Path(cfg['project']['root']) / 'checkpoints'
    out_dir = Path(cfg['project']['root']) / 'outputs'
    device = cfg['project']['device']
    num_ways = args.num_ways or cfg['data']['num_ways']

    # 加载 stage4
    ckpt4 = torch.load(ckpt_dir / args.ckpt, map_location=device, weights_only=False)
    mapper: LabelMapper = ckpt4['mapper']
    num_classes = mapper.num_classes
    model = RFModel(num_classes=num_classes, pretrained=False,
                    cosface_scale=cfg['model']['cosface']['scale'],
                    cosface_margin=cfg['model']['cosface']['margin'],
                    use_adapter=True).to(device)
    model.load_state_dict(ckpt4['model'], strict=False)

    # 目标域原型 (来自 stage4)
    pm = PrototypeManager(num_devices=num_classes, num_receivers=18, feature_dim=512, device=device)
    if (ckpt_dir / 'stage4_prototypes.pth').exists():
        pm.load(str(ckpt_dir / 'stage4_prototypes.pth'), map_location=device)

    # 数据 (目标域)
    sens = np.load(out_dir / 'subband_sensitivity.npz')
    Bv = sens['variant_indices'].tolist()
    sampler = GenTransitiveWaveletSampler(
        data_root=cfg['data']['root'],
        num_ways=num_ways,
        support_shots=max(args.Ks), query_shots=50,
        source_day=0, source_rx=list(range(6)),
        target_day=0, target_rx=list(range(6, 12)),
        max_per_file=60,
    )
    out = sampler.build(use_mix=True, variant_indices=Bv, lambda_b=sens['lambda_b'])
    src_sup_x, src_sup_y, _, _, tgt_sup_x, tgt_sup_y, tgt_que_x, tgt_que_y, _ = out

    src_loader = get_loader(src_sup_x, src_sup_y, batch_size=256, shuffle=True, drop_last=True)
    tgt_que_loader = get_loader(tgt_que_x, tgt_que_y, batch_size=256, shuffle=False)

    # 冻结 E_θ
    for p_ in model.encoder.parameters():
        p_.requires_grad = False

    # 优化器: C_ω + A_ν
    optimizer = torch.optim.Adam(
        list(model.head.parameters()) + list(model.adapter.parameters()),
        lr=cfg['train']['stage5_adapt']['lr'])
    loss_fn = JointLoss(weights=JointLossWeights(),
                        active={'CE', 'proto', 'ang'})

    devs_all = list(range(num_classes))
    target_protos = pm.get_global_prototypes(devs_all)

    print('=' * 60)
    print(f'Stage 5: 少样本适配  K ∈ {args.Ks}')
    print('=' * 60)

    # 收集 K-shot 准确率 (供 plot_figure7 用)
    kshot_results = {'Source-only (stage1)': [], 'Fine-tuning (stage4)': [],
                     'Full Method (stage5 adapted)': []}
    # 阶段 1 源域 K=0 准确率 (作为 baseline)
    # 已经在 evaluate 中体现

    for K in args.Ks:
        # 取目标域前 K 个/类
        if K == 0:
            acc = evaluate_adapt(model, model.adapter, tgt_que_loader, mapper,
                                 target_protos, device, eta=0.6, use_adapter=False)
            print(f'  K=0  零样本  cls={acc["cls_acc"]*100:.2f}%  proto={acc["proto_acc"]*100:.2f}%')
            kshot_results['Full Method (stage5 adapted)'].append((K, acc['cls_acc']))
            continue
        # 切 K-shot  (tgt_sup_y 是原始设备 ID, 先转 idx)
        tgt_sup_y_idx = mapper.to_idx(tgt_sup_y).numpy()
        idx_per_class = {d: [] for d in devs_all}
        for i, y in enumerate(tgt_sup_y_idx):
            d = int(y)
            if d in idx_per_class and len(idx_per_class[d]) < K:
                idx_per_class[d].append(i)
        sel = [i for v in idx_per_class.values() for i in v]
        if not sel:
            print(f'  K={K:02d}  跳过 (目标域无此 K 的样本)')
            continue
        x = torch.from_numpy(tgt_sup_x[sel]).float()
        y = torch.from_numpy(tgt_sup_y[sel]).long()
        adapt_loader = get_loader(x.numpy(), y.numpy(), batch_size=min(64, K * num_classes),
                                  shuffle=True, drop_last=True)

        # inner loop
        model.head.train(); model.adapter.train()
        for step in range(args.inner_steps):
            for xb, yb in adapt_loader:
                xb = xb.to(device); yb = mapper.to_idx(yb).to(device)
                z, logits = model(xb, labels=yb, adapt=True)
                loss, comp = loss_fn(
                    logits=logits, labels=yb, features=z,
                    head_weight=model.head.weight, prototypes=model.head.weight,
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        acc = evaluate_adapt(model, model.adapter, tgt_que_loader, mapper,
                             target_protos, device, eta=0.6, use_adapter=True)
        print(f'  K={K:02d}  cls={acc["cls_acc"]*100:.2f}%  '
              f'proto={acc["proto_acc"]*100:.2f}%')
        kshot_results['Full Method (stage5 adapted)'].append((K, acc['cls_acc']))

    # 保存
    torch.save({
        'model': model.state_dict(),
        'mapper': mapper,
    }, ckpt_dir / args.save)

    # 保存 K-shot 准确率 JSON
    import json
    kshot_path = out_dir / 'kshot_results.json'
    with open(kshot_path, 'w') as f:
        json.dump({k: [[int(K), float(a)] for K, a in v]
                   for k, v in kshot_results.items()}, f, indent=2)
    print(f'\n[OK] Stage 5 完成. 已保存 {ckpt_dir / args.save}')
    print(f'  K-shot 准确率: {kshot_path}')


if __name__ == '__main__':
    main()
