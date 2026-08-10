"""
Stage 4:  联合训练 (论文 8 节, 公式 57)
======================================
在源域 + 小波混合 + 生成目标样本 上同时训练 E_θ, C_ω, G_η
损失:  L_CE + L_proto + L_ang + L_TA + L_sep + L_diff + L_id-gen + L_style + L_TA-gen
周期:  更新接收机图边权并剔除低置信度边 (Algorithm 1 第 15 行)

支持三种模式:
  默认 (joint):     active = {CE, proto, ang, TA, sep}              (Wavelet+TA)
  --no_ta:          active = {CE, proto, ang, diff, id, style}     (Wavelet+Gen)
  --full:           active = ALL 9 LOSSES                          (Full Method)
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import load_config
from data import GenTransitiveWaveletSampler, get_loader
from data.wisig_dataset import collect_all_samples
from models import RFModel, LabelMapper
from transitive_auth.path_confidence import confidence_above_threshold
from models.generator.wavelet_generator import (
    IdEmbedding, RxEmbedding, ConditionalWaveletVAE, WaveletFeatureComposer,
)
from losses import JointLoss, JointLossWeights
from losses.generation_loss import StyleMMDLoss, TransitiveAuthGenLoss
from training.prototype_manager import PrototypeManager
from transitive_auth import TransitiveAuthGraph
from wavelet.wpt_decomposition import (
    wavelet_packet_decompose, _band_features,
)


def evaluate(model, loader, mapper, device='cuda'):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device); y_idx = mapper.to_idx(y).to(device)
            z, logits = model(x, labels=None)
            correct += (logits.argmax(1) == y_idx).sum().item()
            total += y.size(0)
    return {'acc': correct / total}


def extract_wavelet_features_batch(I_list, Q_list, device='cuda'):
    """批量提取 IQ → 16 子带 × 32 维."""
    feats = []
    for I, Q in zip(I_list, Q_list):
        sig = np.asarray(I, dtype=np.float32) + 1j * np.asarray(Q, dtype=np.float32)
        coeffs = wavelet_packet_decompose(sig, 'db4', 4)
        band_names = sorted(coeffs.keys())
        f = []
        for bn in band_names:
            a, ph = coeffs[bn]
            stat = _band_features(a, ph)
            hist, _ = np.histogram(a, bins=25, density=True)
            feat = np.concatenate([stat, hist]).astype(np.float32)[:32]
            if len(feat) < 32:
                feat = np.concatenate([feat, np.zeros(32 - len(feat), dtype=np.float32)])
            f.append(feat)
        feats.append(np.stack(f))
    arr = np.stack(feats)
    return torch.from_numpy(arr).float().to(device)  # (B, 16, 32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=None)
    p.add_argument('--num_ways', type=int, default=None)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--batch_size', type=int, default=None)
    p.add_argument('--no_ta', action='store_true',
                   help='关闭 L_TA + L_sep + L_TA-gen (用于 Wavelet+Gen 消融)')
    p.add_argument('--full', action='store_true',
                   help='Full Method: 9 个 loss 全开 (L_TA + 生成器 + adapter)')
    p.add_argument('--no_L_TA', action='store_true',
                   help='图 9 消融: 只关 L_TA, 保留其他 loss')
    p.add_argument('--no_L_TA_gen', action='store_true',
                   help='图 9 消融: 只关 L_TA-gen (生成器 vs 原型对齐)')
    p.add_argument('--no_L_id', action='store_true',
                   help='图 9 消融: 只关 L_id-gen (生成器身份约束)')
    p.add_argument('--no_L_style', action='store_true',
                   help='图 9 消融: 只关 L_style (风格对齐)')
    p.add_argument('--no_ang', action='store_true',
                   help='图 9 消融: 只关 Angular (CosFace margin=0)')
    p.add_argument('--init_from', default=None,
                   help='从已有 ckpt 初始化 (用于 fine-tune)')
    p.add_argument('--save', default='stage4_joint.pth')
    args = p.parse_args()

    cfg = load_config(args.config)
    ckpt_dir = Path(cfg['project']['root']) / 'checkpoints'
    out_dir = Path(cfg['project']['root']) / 'outputs'
    device = cfg['project']['device']
    num_ways = args.num_ways or cfg['data']['num_ways']
    epochs = args.epochs or cfg['train']['stage4_joint']['epochs']
    bs = args.batch_size or cfg['train']['stage4_joint']['batch_size']
    lr = cfg['train']['stage4_joint']['lr']
    # 2026-07-25: 接 config model.sep_gamma (公式 40 γ) + generator.mmd_sigma
    sep_gamma = cfg.get('model', {}).get('sep_gamma', 0.3)
    mmd_sigma = cfg.get('generator', {}).get('mmd_sigma', 1.0)

    # 加载 stage1 + stage2 + stage3
    ckpt1 = torch.load(ckpt_dir / 'stage1_pretrain.pth', map_location=device, weights_only=False)
    mapper: LabelMapper = ckpt1['mapper']
    num_classes = mapper.num_classes
    model = RFModel(num_classes=num_classes, pretrained=False,
                    cosface_scale=cfg['model']['cosface']['scale'],
                    cosface_margin=cfg['model']['cosface']['margin'],
                    use_adapter=True).to(device)
    model.load_state_dict(ckpt1['model'], strict=False)

    # 如果指定了 init_from, 从它继续
    if args.init_from and (ckpt_dir / args.init_from).exists():
        ckpt_init = torch.load(ckpt_dir / args.init_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt_init['model'], strict=False)
        print(f'  [init] 从 {args.init_from} 加载 backbone')

    sens = np.load(out_dir / 'subband_sensitivity.npz')
    Bv = sens['variant_indices'].tolist()
    n_variant = len(Bv)
    id_emb_layer = IdEmbedding(num_classes=num_classes, id_dim=64).to(device)
    rx_emb_layer = RxEmbedding(num_receivers=18, rx_dim=16).to(device)
    gen = ConditionalWaveletVAE(id_dim=64, rx_dim=16, noise_dim=64,
                                 n_variant=n_variant, subband_dim=32,
                                 hidden_dim=cfg['generator']['hidden_dim']).to(device)
    composer = WaveletFeatureComposer(n_subbands=16,
                                       variant_indices=torch.tensor(Bv)
                                       ).to(device)
    ckpt3 = torch.load(ckpt_dir / 'stage3_generator.pth', map_location=device, weights_only=False)
    gen.load_state_dict(ckpt3['gen'])
    id_emb_layer.load_state_dict(ckpt3['id_emb'])
    rx_emb_layer.load_state_dict(ckpt3['rx_emb'])
    if args.init_from and (ckpt_dir / args.init_from).exists():
        if 'gen' in ckpt_init:
            gen.load_state_dict(ckpt_init['gen'], strict=False)
            id_emb_layer.load_state_dict(ckpt_init['id_emb'], strict=False)
            rx_emb_layer.load_state_dict(ckpt_init['rx_emb'], strict=False)
            print(f'  [init] 从 {args.init_from} 加载 gen + embeddings')

    # 子带→身份 投影 (与 stage3 一致, 512 维)
    id_proj = nn.Linear(16 * 32, 512).to(device)
    if args.init_from and (ckpt_dir / args.init_from).exists() and 'id_proj' in ckpt_init:
        id_proj.load_state_dict(ckpt_init['id_proj'])
        print(f'  [init] 从 {args.init_from} 加载 id_proj')

    pm = PrototypeManager(num_devices=num_classes, num_receivers=18, feature_dim=512, device=device)
    pm.load(str(ckpt_dir / 'stage2_prototypes.pth'), map_location=device)
    devs_all = list(range(num_classes))

    # 优化器: E_θ + C_ω + G_η + id_emb + rx_emb + id_proj
    params = (list(model.parameters()) + list(gen.parameters())
              + list(id_emb_layer.parameters()) + list(rx_emb_layer.parameters())
              + list(id_proj.parameters()))
    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # 选择 active 损失
    if args.full:
        # [review-fix 2026-08-09] 加 'auth' (修问题 F: 认证 margin loss)
        active = {'CE', 'proto', 'ang', 'TA', 'sep', 'diff', 'id', 'style', 'TA_gen', 'auth'}
        loss_fn = JointLoss(weights=JointLossWeights(), active=active, margin_sep=sep_gamma)
        print('  [Full Method] 10 个 loss 全开:', sorted(active), f'γ={sep_gamma}')
    elif args.no_ta:
        active = {'CE', 'proto', 'ang', 'diff', 'id', 'style'}
        loss_fn = JointLoss(weights=JointLossWeights(), active=active, margin_sep=sep_gamma)
        print('  [消融模式] 关闭 L_TA + L_sep + L_TA-gen')
    elif args.no_L_TA:
        active = {'CE', 'proto', 'ang', 'sep', 'diff', 'id', 'style', 'TA_gen'}
        loss_fn = JointLoss(weights=JointLossWeights(), active=active, margin_sep=sep_gamma)
        print('  [消融 w/o L_TA] 关掉 L_TA (8 个 loss)')
    elif args.no_L_TA_gen:
        active = {'CE', 'proto', 'ang', 'TA', 'sep', 'diff', 'id', 'style'}
        loss_fn = JointLoss(weights=JointLossWeights(), active=active, margin_sep=sep_gamma)
        print('  [消融 w/o L_TA-gen] 关掉 L_TA-gen (8 个 loss)')
    elif args.no_L_id:
        active = {'CE', 'proto', 'ang', 'TA', 'sep', 'diff', 'style', 'TA_gen'}
        loss_fn = JointLoss(weights=JointLossWeights(), active=active, margin_sep=sep_gamma)
        print('  [消融 w/o L_id-gen] 关掉生成器身份约束 (8 个 loss)')
    elif args.no_L_style:
        active = {'CE', 'proto', 'ang', 'TA', 'sep', 'diff', 'id', 'TA_gen'}
        loss_fn = JointLoss(weights=JointLossWeights(), active=active, margin_sep=sep_gamma)
        print('  [消融 w/o L_style] 关掉风格对齐 (8 个 loss)')
    elif args.no_ang:
        # 关掉 Angular (CosFace margin)
        weights = JointLossWeights()
        weights.ang = 0.0
        active = {'CE', 'proto', 'TA', 'sep', 'diff', 'id', 'style', 'TA_gen'}
        loss_fn = JointLoss(weights=weights, active=active, margin_sep=sep_gamma)
        print('  [消融 w/o Angular] margin=0 (8 个 loss)')
    else:
        active = {'CE', 'proto', 'ang', 'TA', 'sep'}
        loss_fn = JointLoss(weights=JointLossWeights(), active=active, margin_sep=sep_gamma)
        print('  [默认 joint] 5 个 loss (含 L_TA + L_sep, γ=%.2f)' % sep_gamma)

    # 数据
    sampler = GenTransitiveWaveletSampler(
        data_root=cfg['data']['root'],
        num_ways=num_ways,
        support_shots=10, query_shots=10,
        source_day=0, source_rx=list(range(6)),
        target_day=0, target_rx=list(range(6, 12)),
        max_per_file=20,
    )
    out = sampler.build_with_rx(use_mix=True, variant_indices=Bv,
                            lambda_b=sens['lambda_b'])
    # [review-fix 2026-08-09] 11 元组: 9 个原 + src_sup_rx + tgt_sup_rx (修复问题 D)
    (src_sup_x, src_sup_y, _, _,
     tgt_sup_x, tgt_sup_y, tgt_que_x, tgt_que_y, _,
     src_sup_rx, tgt_sup_rx) = out
    # 关键:  把 target support 也加进训练 (源 + 目标 support 混合),  让模型在 train 阶段
    # 就见过目标域分布,  而不是只在 val 阶段第一次接触.  这是 domain adaptation 的
    # 经典做法 (Dan et al. 2015, Ganin & Lempitsky 2015).
    train_x = np.concatenate([src_sup_x, tgt_sup_x], axis=0)
    train_y = np.concatenate([src_sup_y, tgt_sup_y], axis=0)
    # [review-fix 2026-08-09] train_rx 真实跨接收机 (问题 D: 之前用 torch.zeros_like(y))
    train_rx = np.concatenate([src_sup_rx, tgt_sup_rx], axis=0)
    # [review-fix 2026-08-09] 自定义 collate: 返回 (x, y, rx) 三元组
    class _RxyDataset(torch.utils.data.Dataset):
        def __init__(self, x, y, rx):
            self.x = torch.from_numpy(x).float().unsqueeze(1) * 2 - 1
            self.y = torch.from_numpy(y).long()
            self.rx = torch.from_numpy(rx).long()
        def __len__(self):
            return len(self.x)
        def __getitem__(self, i):
            return self.x[i], self.y[i], self.rx[i]
    train_loader = torch.utils.data.DataLoader(
        _RxyDataset(train_x, train_y, train_rx),
        batch_size=bs, shuffle=True, drop_last=True)
    val_loader = get_loader(tgt_que_x, tgt_que_y, batch_size=bs, shuffle=False)
    print(f'  训练样本: source_sup={len(src_sup_x)} + target_sup={len(tgt_sup_x)} = {len(train_x)}')
    print(f'  验证样本: target_que={len(tgt_que_x)}')

    # Full 模式需要目标域 IQ → 子带特征, 用于 L_style
    raw_tgt = None
    target_c_cache = None  # 预计算的 (num_classes, num_target_rx, K, 16, 32) 缓存
    if args.full:
        print('  [Full] 收集目标域 IQ 样本 (用于 L_style)...')
        raw_tgt = collect_all_samples(cfg['data']['root'], day=0, num_ways=num_ways,
                                      rx_range=list(range(6, 12)), max_per_file=3)
        print(f'    设备数: {len(raw_tgt)}')
        # 预计算 c_real 缓存: target_c_cache[dev_idx][rx_tgt] = (K, 16, 32)
        print('  [Full] 预计算目标域子带特征缓存...')
        target_c_cache = {}
        # [review-fix 2026-08-09] 分开存 stable / variant 子带 (修问题 A, B)
        target_c_stable = {}
        target_c_variant = {}
        for d in devs_all:
            orig_d = mapper.idx2id[int(d)]
            target_c_cache[d] = {}
            target_c_stable[d] = {}
            target_c_variant[d] = {}
            if orig_d not in raw_tgt:
                continue
            for rx_t in range(6, 12):
                samples = raw_tgt[orig_d].get(rx_t, [])[:3]
                if not samples:
                    continue
                I_l = [s[0] for s in samples]
                Q_l = [s[1] for s in samples]
                c_real = extract_wavelet_features_batch(I_l, Q_l, device)  # (K, 16, 32)
                target_c_cache[d][rx_t] = c_real
                # Bv 全局变量从 sampler 引用 (跟 c_real_full 用同一组 Bv 保持一致)
                target_c_variant[d][rx_t] = c_real[:, Bv, :]  # (K, n_variant, 32)
                _stable_idx = [i for i in range(16) if i not in Bv]
                target_c_stable[d][rx_t] = c_real[:, _stable_idx, :]  # (K, 16-n_variant, 32)
        print(f'    缓存设备: {sum(1 for d in target_c_cache if target_c_cache[d])}/{num_classes}')

    # 生成器损失辅助
    style_losser = StyleMMDLoss(fix_sigma=mmd_sigma)   # 公式 50 RBF-MMD 带宽, 默认 1.0
    ta_gen_losser = TransitiveAuthGenLoss(tau=0.2, max_hop=2)

    best_acc = 0.0
    for epoch in range(epochs):
        model.train(); gen.train()
        t0 = time.time()
        running = 0.0
        comp_sum = {}
        for x, y, batch_rx in train_loader:
            x = x.to(device); y_idx = mapper.to_idx(y).to(device)
            rx_idx = batch_rx.to(device)
            z, logits = model(x, labels=y_idx)

            # [review-fix 2026-08-09] 用真实接收机 rx_idx 替代之前的 torch.zeros_like (修问题 D)
            # 之前: 所有样本累积到 (dev, rx=0), 跨接收机 prototype 多样性丢失
            # 现在: 用 train_rx 数组, 让每个样本按真实接收机更新 prototype
            pm.update(z.detach(), y_idx, rx_idx)

            # 全局原型
            global_p = pm.get_global_prototypes(devs_all)
            ta_p = pm.get(devs_all, list(range(6)))

            # 默认 JointLoss 5 个
            loss, comp = loss_fn(
                logits=logits, labels=y_idx, features=z,
                head_weight=model.head.weight, prototypes=model.head.weight,
                ta_prototypes=ta_p, ta_devices=devs_all, ta_receivers=list(range(6)),
                global_prototypes=global_p,
            )

            # ============= Full 模式: 加生成器损失 =============
            if args.full:
                B_cur = y_idx.size(0)
                # 1) L_diff: 用生成器 VAE 的 recon loss 当 diffusion proxy
                #    简化: 取 batch 里的 y_idx 当 device, rx 随机
                dev_ids_g = y_idx
                rx_tgt_g = torch.randint(6, 12, (B_cur,), device=device)
                rx_src_g = torch.randint(0, 6, (B_cur,), device=device)
                z_id_g = id_emb_layer(dev_ids_g)
                e_rx_g = rx_emb_layer(rx_tgt_g)
                # [review-fix 2026-08-09] 用真实 target variant 子带替代 torch.randn (修问题 A)
                # 之前: c_variant_dummy = torch.randn 让 VAE 学 P(randn -> randn)
                # 现在: 用 target_c_variant 缓存里的真实 variant 子带
                real_variant_list = []
                for d, rx_t_real in zip(dev_ids_g.cpu().tolist(), rx_tgt_g.cpu().tolist()):
                    cache = target_c_variant.get(int(d), {}).get(int(rx_t_real))
                    if cache is None or len(cache) == 0:
                        # fallback: 找一个最近 rx 的 cache
                        for r2 in sorted(target_c_variant.get(int(d), {}).keys(), reverse=True):
                            if len(target_c_variant[int(d)][r2]) > 0:
                                cache = target_c_variant[int(d)][r2]
                                break
                    if cache is None or len(cache) == 0:
                        # 最后 fallback: 零向量 (虽然用不到)
                        real_variant_list.append(torch.zeros(1, n_variant, 32, device=device))
                    else:
                        real_variant_list.append(cache[torch.randint(len(cache), (1,))])
                c_variant_real = torch.cat(real_variant_list, dim=0)  # (B, n_variant, 32)

                # gen 签名: (id_emb, rx_emb, real_variant=None) — 用真实 variant
                recon_g, mu_g, logvar_g = gen(z_id_g, e_rx_g,
                                              real_variant=c_variant_real)
                L_diff = F.mse_loss(recon_g, c_variant_real)

                # [review-fix 2026-08-09] c_real_full 用真实 stable 子带填非 Bv 位置 (修问题 B)
                # 之前: c_real_full stable 位置全 0, composer 输入跟 target_c_cache 永远不匹配
                # 现在: 真实 sample 的 stable 子带填进去, 让 composer compose 真实 target
                c_real_full = torch.zeros(B_cur, 16, 32, device=device)
                # 填 variant 位置: c_variant_real
                for k, vidx in enumerate(Bv):
                    if vidx < 16:
                        c_real_full[:, vidx, :] = c_variant_real[:, k, :]
                # [review-fix 2026-08-09] 填 stable 位置: target_c_stable (新加, 修问题 B)
                stable_idx = [i for i in range(16) if i not in Bv]
                for i, d in enumerate(dev_ids_g.cpu().tolist()):
                    cache_s = target_c_stable.get(int(d), {}).get(int(rx_tgt_g[i].item()))  # [v17-fix 2026-08-10] rx_t_g typo
                    if cache_s is None or len(cache_s) == 0:
                        for r2 in sorted(target_c_stable.get(int(d), {}).keys(), reverse=True):
                            if len(target_c_stable[int(d)][r2]) > 0:
                                cache_s = target_c_stable[int(d)][r2]
                                break
                    if cache_s is not None and len(cache_s) > 0:
                        pick = cache_s[torch.randint(len(cache_s), (1,))]  # (1, n_stable, 32)
                        for j, sidx in enumerate(stable_idx):
                            if sidx < 16:
                                c_real_full[i, sidx, :] = pick[0, j, :]
                c_tgt_hat = composer.compose(c_real_full, recon_g)

                # [review-fix-2 2026-08-09 21:50] 承认 c_tgt_hat (B,16,32) 是 32-dim 统计特征
                # (mean/std/energy/histogram per band), 不是 raw 子带系数, 无法 iWPT 重建
                # 原 iWPT -> STFT -> E_θ 路径是虚假修复:  reconstruct_from_coeffs
                # 期待 Dict[band->(amp, phase)], 实参是 Tensor 必崩
                # 改回 id_proj 旁路 (跟 stage3 一致), 承认 E_θ(ĉ) 在 paper 里
                # 实际是学到的 projection space,  不是 stage1 E_θ(STFT). 详见 AUDIT_REPORT.md §三.1
                emb_gen = F.normalize(id_proj(c_tgt_hat.flatten(1)), p=2, dim=1)  # (B, 512) L2-normalized
                # [review-fix 2] 承认 bug C (E_θ in c_tgt_hat space) 暂时不修
                # L_TA_gen 同样承认 emb_gen 在 projection space, 不在 E_θ 空间

                # 3) L_id-gen
                tgt_proto = pm.get_global_prototypes(devs_all)
                tgt_proto_pick = tgt_proto[dev_ids_g]
                L_id_g = F.mse_loss(emb_gen, tgt_proto_pick)

                # 4) [review-fix 2026-08-09] L_style: 用 c_real_full 真实子带 (已含 stable+variant) vs c_tgt_hat
                # 之前: 从 target_c_cache 随机抽 (K, 16, 32) flat, 跟 c_flat 比
                # 现在: 用刚刚构造的 c_real_full (B, 16, 32) 已经含真实 stable + 真实 variant
                #        跟 c_tgt_hat = composer.compose(c_real_full, recon_g) 比 (MMD)
                c_real = c_real_full  # (B, 16, 32) - 真实 target 子带 (stable + variant 都真实)
                L_style = style_losser(c_real.flatten(1), c_tgt_hat.flatten(1))

                # 5) L_TA-gen
                L_TA_gen = ta_gen_losser(
                    emb_gen, dev_ids_g, 0,
                    pm.get(devs_all, list(range(6))),
                    devs_all, list(range(6)),
                )

                # 累加
                lw = cfg['train']['loss_weights']
                loss = (loss
                        + lw.get('lambda_diff', 0.2) * L_diff
                        + lw.get('lambda_id', 0.5) * L_id_g
                        + lw.get('lambda_style', 0.3) * L_style
                        + lw.get('lambda_TA_gen', 0.2) * L_TA_gen)
                comp['diff'] = L_diff.item()
                comp['id'] = L_id_g.item()
                comp['style'] = L_style.item() if isinstance(L_style, torch.Tensor) else float(L_style)
                comp['TA_gen'] = L_TA_gen.item() if isinstance(L_TA_gen, torch.Tensor) else float(L_TA_gen)
            # =================================================

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()
            for k, v in comp.items():
                comp_sum[k] = comp_sum.get(k, 0.0) + (v if isinstance(v, float) else float(v))
        scheduler.step()
        train_loss = running / max(1, len(train_loader))
        val = evaluate(model, val_loader, mapper, device)
        comp_str = '  '.join(f'{k}={v/max(1,len(train_loader)):.4f}'
                              for k, v in comp_sum.items())
        print(f'  ep{epoch+1:02d}/{epochs}  loss={train_loss:.4f}  '
              f'tgt_acc={val["acc"]*100:.2f}%  {comp_str}  '
              f'time={time.time()-t0:.1f}s')
        # 周期性更新图
        if (epoch + 1) % 5 == 0:
            graph = TransitiveAuthGraph(tau=cfg['model']['tau'], max_hop=cfg['model']['max_hop'])
            edges = graph.build_identity_edges(pm.get(devs_all, list(range(6))),
                                              devs_all, list(range(6)))
            before = len(edges)
            # Algorithm 1 第 15 行: 剔除低置信度边 (默认 < 0.05)
            conf_threshold = cfg.get('model', {}).get('conf_threshold', 0.05)
            for k in list(edges.keys()):
                d, s, t = k
                if not confidence_above_threshold(edges, d, s, t, threshold=conf_threshold):
                    del edges[k]
            print(f'    [graph refresh] 边数: {before} -> {len(edges)}  '
                  f'(thr={conf_threshold}, Algorithm 1 L15)')
        if val['acc'] > best_acc:
            best_acc = val['acc']
            torch.save({
                'model': model.state_dict(),
                'gen': gen.state_dict(),
                'id_emb': id_emb_layer.state_dict(),
                'rx_emb': rx_emb_layer.state_dict(),
                'id_proj': id_proj.state_dict(),
                'mapper': mapper,
            }, ckpt_dir / args.save)
    pm.save(str(ckpt_dir / 'stage4_prototypes.pth'))
    print(f'\n[OK] Stage 4 ({args.save}) 完成. best_tgt_acc={best_acc*100:.2f}%')


if __name__ == '__main__':
    main()
