"""
Stage 1:  小波预训练
=====================
训练 E_θ (ResNet18) + C_ω (CosFace)
损失:  L_CE + L_proto + L_ang
输入:  源域 + 同身份跨接收机小波混合样本 (论文 5.1)
输出:  checkpoints/stage1_pretrain.pth
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import logging

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import load_config
from data import GenTransitiveWaveletSampler, get_loader
from models import RFModel, LabelMapper
from losses import JointLoss, JointLossWeights
from training.prototype_manager import PrototypeManager
from wavelet.wavelet_mix import compute_lambda_b


def get_logger(log_path: str) -> logging.Logger:
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger('stage1')
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(log_path, mode='a')
    fh.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(sh)
    return logger


def evaluate(model: RFModel, loader: DataLoader, mapper: LabelMapper,
             device: str = 'cuda') -> Dict[str, float]:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y_idx = mapper.to_idx(y).to(device)
            z, logits = model(x, labels=None)
            pred = logits.argmax(1)
            correct += (pred == y_idx).sum().item()
            total += y.size(0)
    return {'acc': correct / total}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=None)
    p.add_argument('--num_ways', type=int, default=None)
    p.add_argument('--support_shots', type=int, default=None)
    p.add_argument('--query_shots', type=int, default=None)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--batch_size', type=int, default=None)
    p.add_argument('--use_mix', type=int, default=1,
                   help='1=小波子带混合 (Wavelet-Aug), 0=纯源域 (Source-only)')
    p.add_argument('--save', default='stage1_pretrain.pth')
    p.add_argument('--lambda_max', type=float, default=0.7,
                   help='Bv 中最敏感子带的混合系数上界 (公式 20), 默认 0.7')
    p.add_argument('--lambda_min', type=float, default=0.3,
                   help='Bv 中最不敏感子带的混合系数下界 (公式 20), 默认 0.3')
    p.add_argument('--bv_topk', type=int, default=0,
                   help='Bv 数量上限 (0=用全部, k=只取 top-k 最敏感的子带)')
    p.add_argument('--bv_indices', type=int, nargs='+', default=None,
                   help='直接指定 Bv 索引列表 (覆盖 sens 中的 variant_indices)')
    args = p.parse_args()

    cfg = load_config(args.config)
    log_dir = Path(cfg['project']['log_dir'])
    ckpt_dir = Path(cfg['project']['root']) / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger(str(log_dir / 'stage1.txt'))

    device = cfg['project']['device']
    num_ways = args.num_ways or cfg['data']['num_ways']
    source_shots = args.support_shots or cfg['data']['source_shots']
    query_shots = args.query_shots or cfg['data']['target_query_shots']
    epochs = args.epochs or cfg['train']['stage1_pretrain']['epochs']
    bs = args.batch_size or cfg['train']['stage1_pretrain']['batch_size']
    lr = cfg['train']['stage1_pretrain']['lr']

    logger.info('=' * 60)
    logger.info(f'Stage 1: 小波预训练  num_ways={num_ways}, shots={source_shots}/{query_shots}, '
                f'epochs={epochs}, bs={bs}, use_mix={args.use_mix}')
    logger.info('=' * 60)

    # 1) 加载 npz 子带敏感性, 用于小波混合
    sens_path = Path(cfg['project']['root']) / 'outputs' / 'subband_sensitivity.npz'
    if args.use_mix and not sens_path.exists():
        logger.warning(f'未找到 {sens_path}, 自动跳过小波混合')
        args.use_mix = 0
    if args.use_mix:
        sens = np.load(sens_path)
        # 可选: 直接指定 Bv 索引 (用于 device_sens 诊断实验)
        if args.bv_indices is not None:
            Bv_all = sorted(args.bv_indices)
            sens_full = sens['sensitivity']
            logger.info(f'  Bv 直接指定 (--bv_indices): {Bv_all}')
        else:
            Bv_all = sens['variant_indices'].tolist()
            sens_full = sens['sensitivity']
        # 取 Bv 对应位置的 sensitivity score
        sens_bv = np.asarray([sens_full[i] for i in Bv_all], dtype=np.float32)
        # 可选: 限制 Bv 数量, 只取 top-k 最敏感的子带
        if args.bv_topk > 0 and args.bv_topk < len(Bv_all):
            order = np.argsort(sens_bv)[::-1]  # 降序
            keep = sorted(order[:args.bv_topk].tolist())
            Bv = [Bv_all[i] for i in keep]
            sens_bv = sens_bv[keep]
            logger.info(f'  Bv 截断: {Bv_all} -> {Bv}')
        else:
            Bv = Bv_all
        # 重新计算 λ_b 在 Bv 内的值 (允许 lambda_max/min 覆盖)
        lambda_b_bv = compute_lambda_b(sens_bv,
                                         lambda_max=args.lambda_max,
                                         lambda_min=args.lambda_min)
        # 拼成 16 长度数组, Bv 位置用新值, 其他位置 0.5 (不会被 mix 代码用到)
        lambda_b_full = np.full(len(sens_full), 0.5, dtype=np.float32)
        for k, b in enumerate(Bv):
            lambda_b_full[b] = float(lambda_b_bv[k])
        lambda_b = lambda_b_full
        logger.info(f'  Bv={Bv} (n={len(Bv)}), '
                    f'Bv 上 λ_b={[round(float(lambda_b[b]),3) for b in Bv]}, '
                    f'λ_max={args.lambda_max}, λ_min={args.lambda_min}')
    else:
        Bv, lambda_b = [], None

    # 2) 源域 / 目标域
    sampler = GenTransitiveWaveletSampler(
        data_root=cfg['data']['root'],
        num_ways=num_ways,
        support_shots=source_shots,
        query_shots=query_shots,
        source_day=0, source_rx=list(range(6)),
        target_day=0, target_rx=list(range(6, 12)),
        max_per_file=cfg['data'].get('max_per_file', 60),
    )
    out = sampler.build(use_mix=bool(args.use_mix), variant_indices=Bv, lambda_b=lambda_b)
    # [v17-fix 2026-08-10] sampler.build now returns 11-tuple (with src_sup_rx, tgt_sup_rx)
    src_sup_x, src_sup_y, src_que_x, src_que_y, _, _, _, _, _, _, _ = out

    # 3) LabelMapper
    mapper = LabelMapper().fit_from_labels(np.concatenate([src_sup_y, src_que_y]))
    num_classes = mapper.num_classes
    logger.info(f'  num_classes={num_classes}  src_sup={src_sup_x.shape}  src_que={src_que_x.shape}')

    train_loader = get_loader(src_sup_x, src_sup_y, batch_size=bs, shuffle=True, drop_last=True)
    val_loader = get_loader(src_que_x, src_que_y, batch_size=bs, shuffle=False)

    # 4) 模型 / 优化器
    model = RFModel(num_classes=num_classes, pretrained=True,
                    cosface_scale=cfg['model']['cosface']['scale'],
                    cosface_margin=cfg['model']['cosface']['margin']).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr,
                                momentum=cfg['train']['stage1_pretrain']['momentum'],
                                weight_decay=cfg['train']['stage1_pretrain']['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = JointLoss(weights=JointLossWeights(), active={'CE', 'proto', 'ang'})
    pm = PrototypeManager(num_devices=num_classes, num_receivers=18,
                          feature_dim=512, device=device)

    best_acc = 0.0
    for epoch in range(epochs):
        model.train(); pm.counts.zero_(); pm.initialized.zero_(); pm.mu.zero_()
        t0 = time.time()
        running = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y_idx = mapper.to_idx(y).to(device)
            z, logits = model(x, labels=y_idx)
            # 累计原型(无 rx 信息, 用 rx=0 占位更新)
            # [review-fix 2026-08-09 21:50] stage1 不需累积 prototype (D bug 残留)
            # 之前用 torch.zeros_like(y_idx) 让所有 rx 跑到 cell 0, 污染 stage1_prototypes.pth
            # stage2 会用 stage1 ckpt 重新算 prototype (带真实 rx)
            # 这里直接 skip pm.update, stage1 干净训 E_θ
            pass
            loss, comp = loss_fn(
                logits=logits, labels=y_idx, features=z,
                head_weight=model.head.weight, prototypes=model.head.weight,
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()
        scheduler.step()
        train_loss = running / max(1, len(train_loader))
        val = evaluate(model, val_loader, mapper, device)
        logger.info(f'  ep{epoch+1:02d}/{epochs}  '
                    f'loss={train_loss:.4f}  '
                    f'val_acc={val["acc"]*100:.2f}%  '
                    f'time={time.time()-t0:.1f}s')
        if val['acc'] > best_acc:
            best_acc = val['acc']
            torch.save({
                'model': model.state_dict(),
                'mapper': mapper,
                'cfg': cfg,
            }, ckpt_dir / args.save)
            logger.info(f'    [BEST] saved to {ckpt_dir / args.save}')

    # 保存原型
    pm.save(str(ckpt_dir / 'stage1_prototypes.pth'))
    logger.info(f'\n[OK] Stage 1 完成. best_acc={best_acc*100:.2f}%')


if __name__ == '__main__':
    main()
