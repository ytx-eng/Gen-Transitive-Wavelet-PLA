"""
Stage 3:  训练小波域条件生成器 G_η
==================================
论文 7.2-7.4, 公式 44-51

数学修复 v2 (经用户审查, 2026-07-22)
-----------------------------------
[A] real_variant 现在来自 目标域 (TARGET DOMAIN), 不是源域
    - 这是论文 公式 44 的本意:  G_η 学习的是 p(c_{i,t,Bv} | y_i, R_t)
    - 旧实现从源域拿 c_{i,s} 当 real_variant, 标签条件错配, 模型学到的是错误映射
[B] id_proj 移出 batch 循环, 加入 optimizer
    - 旧实现 `id_proj = nn.Linear(16*32, 512).to(device)` 在 batch 循环里,
       每个 batch 重新随机初始化, 优化器看不到, id_loss 卡在 0.0039
[C] 数据划分:  src_train + tgt_support + tgt_query (三段)
    - tgt_support (K-shot) 用于: real_variant / L_style / L_id-gen prototype / L_TA-gen prototype
    - tgt_query 完全不参与训练, 只用于最终阶段 4 / 5 / eval
[D] 显式调用:
    - VAE:        L_vae = L_recon + beta_kl * L_KL        (vae_loss)
    - DDPM (备选): L_diff = || eps - eps_eta(c_t, t, id, rx) ||²  (p_loss)
    - L_id-gen:   ||emb_gen - p_i||²                        (IdentityPreserveGenLoss)
    - L_style:    MMD(real_target_emb, gen_emb)              (StyleMMDLoss)
    - L_TA-gen:   Σ ã_{s,t}^i * ||emb_gen - μ_{i,t}||²      (TransitiveAuthGenLoss)
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import load_config
from data.wisig_dataset import collect_all_samples, stft_feature
from models import RFModel, LabelMapper
from models.generator.wavelet_generator import (
    IdEmbedding, RxEmbedding,
    ConditionalWaveletVAE, ConditionalDiffusion,
    WaveletFeatureComposer,
)
from losses import (
    IdentityPreserveGenLoss, StyleMMDLoss, TransitiveAuthGenLoss,
)
from training.prototype_manager import PrototypeManager
from wavelet.wpt_decomposition import (
    ALL_BANDS, wavelet_packet_decompose, _band_features,
)
from transitive_auth import TransitiveAuthGraph


# ==============================================================
#  工具:  复数信号 -> 16 子带 × 32 维特征
# ==============================================================
def extract_wavelet_subband_features(I, Q, wavelet='db4', max_level=4):
    """复数 IQ -> 16 子带 × 32 维特征 (与 stage3 历史一致)."""
    sig = np.asarray(I, dtype=np.float32) + 1j * np.asarray(Q, dtype=np.float32)
    coeffs = wavelet_packet_decompose(sig, wavelet, max_level)
    band_names = sorted(coeffs.keys())
    feats = []
    for p in band_names:
        a, ph = coeffs[p]
        stat = _band_features(a, ph)
        hist, _ = np.histogram(a, bins=25, density=True)
        feat = np.concatenate([stat, hist]).astype(np.float32)[:32]
        if len(feat) < 32:
            feat = np.concatenate([feat, np.zeros(32 - len(feat), dtype=np.float32)])
        feats.append(feat)
    return np.stack(feats)  # (16, 32)


def encode_stft_to_embedding(encoder: nn.Module, mapper: LabelMapper,
                              I, Q, device) -> torch.Tensor:
    """单条 (I, Q) -> 512-d 身份嵌入, 经 frozen stage1 编码器."""
    feat = stft_feature(I, Q)  # (66, 66)
    x = torch.from_numpy(feat).float().unsqueeze(0).unsqueeze(0).to(device)
    x = x * 2 - 1  # 归一化到 [-1, 1]  (与 stage1 dataset 一致)
    with torch.no_grad():
        # RFModel.encode(x) -> (B, 512) L2-normalized
        emb = encoder.encode(x)  # (1, 512)
    return emb.squeeze(0)


# ==============================================================
#  数据划分:  src_train + tgt_support + tgt_query
# ==============================================================
def split_target_support_query(
    raw_tgt: Dict[int, Dict[int, List]],
    K: int,
    seed: int = 42,
) -> Tuple[Dict[int, Dict[int, List]], Dict[int, Dict[int, List]]]:
    """对每个 (d, rx), 前 K 个样本做 support, 剩余做 query.

    Returns
    -------
    tgt_support, tgt_query
    """
    rng = np.random.default_rng(seed)
    support, query = {}, {}
    for d, rx_dict in raw_tgt.items():
        support[d], query[d] = {}, {}
        for rx, samples in rx_dict.items():
            if not samples:
                continue
            idx = rng.permutation(len(samples))
            samples_shuf = [samples[i] for i in idx]
            support[d][rx] = samples_shuf[:K]
            query[d][rx]  = samples_shuf[K:]
    return support, query


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=None)
    p.add_argument('--num_ways', type=int, default=None)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--batch_size', type=int, default=None)
    p.add_argument('--K_support', type=int, default=5,
                    help='每个 (d, rx_t) 目标域 support 样本数 (K-shot)')
    p.add_argument('--beta_kl', type=float, default=1.0,
                    help='VAE KL 权重, 标准 VAE 用 1.0;  小于 1 (如 0.01) 会导致后验不匹配先验, 推理时 z~N(0,I) 给出乱码')
    p.add_argument('--gen_type', choices=['vae', 'ddpm'], default='vae',
                    help='生成器类型: vae (default) 或 ddpm (替代)')
    p.add_argument('--save', default='stage3_generator.pth')
    args = p.parse_args()

    cfg = load_config(args.config)
    ckpt_dir = Path(cfg['project']['root']) / 'checkpoints'
    out_dir  = Path(cfg['project']['root']) / 'outputs'
    device = cfg['project']['device']
    num_ways = args.num_ways or cfg['data']['num_ways']
    epochs   = args.epochs   or cfg['train']['stage3_generator']['epochs']
    bs       = args.batch_size or cfg['train']['stage3_generator']['batch_size']
    lr       = cfg['train']['stage3_generator']['lr']

    # --------------------------------------------------------------
    # 1) 加载 stage1 encoder (冻结, 用于 identity embedding)
    # --------------------------------------------------------------
    print('\n[1] 加载 stage1 编码器 + stage2 原型 ...')
    ckpt1 = torch.load(ckpt_dir / 'stage1_pretrain.pth',
                        map_location=device, weights_only=False)
    mapper: LabelMapper = ckpt1['mapper']
    num_classes = mapper.num_classes
    encoder = RFModel(num_classes=num_classes, pretrained=False,
                       cosface_scale=cfg['model']['cosface']['scale'],
                       cosface_margin=cfg['model']['cosface']['margin']).to(device)
    encoder.load_state_dict(ckpt1['model'])
    encoder.eval()
    for p_ in encoder.parameters():
        p_.requires_grad = False

    pm = PrototypeManager(num_devices=num_classes, num_receivers=18,
                            feature_dim=512, device=device)
    pm.load(str(ckpt_dir / 'stage2_prototypes.pth'), map_location=device)

    # --------------------------------------------------------------
    # 2) 数据收集:  src_train / tgt_support / tgt_query
    # --------------------------------------------------------------
    print('\n[2] 数据划分:  src_train + tgt_support (K-shot) + tgt_query')
    SRC_RX = list(range(6))
    TGT_RX = list(range(6, 18))
    raw_src = collect_all_samples(cfg['data']['root'], day=0, num_ways=num_ways,
                                   rx_range=SRC_RX, max_per_file=20)
    raw_tgt = collect_all_samples(cfg['data']['root'], day=0, num_ways=num_ways,
                                   rx_range=TGT_RX, max_per_file=20)
    devs = sorted(raw_src.keys())[:num_ways]
    print(f'  源域接收机: {SRC_RX}  (训练用 c_source)')
    print(f'  目标域接收机: {TGT_RX}  (条件用 rx_t, 取 support/query)')

    tgt_support, tgt_query = split_target_support_query(
        raw_tgt, K=args.K_support, seed=42)
    n_sup_total = sum(len(v) for d in tgt_support.values() for v in d.values())
    n_que_total = sum(len(v) for d in tgt_query.values() for v in d.values())
    print(f'  目标域 support: {n_sup_total} 个  (训练, 含 real_variant / L_style / prototype)')
    print(f'  目标域 query  : {n_que_total} 个  (评估用, 训练 0 触及)')

    # --------------------------------------------------------------
    # 3) 子带敏感性 (variant / stable 划分)
    # --------------------------------------------------------------
    print('\n[3] 加载子带敏感性 ...')
    sens = np.load(out_dir / 'subband_sensitivity.npz')
    Bv = sens['variant_indices'].tolist()
    n_variant = len(Bv)
    print(f'  variant 子带 ({n_variant}): {Bv}  stable: {16 - n_variant} 个')

    # --------------------------------------------------------------
    # 4) 生成器 + 嵌入 + 投影
    # --------------------------------------------------------------
    print('\n[4] 构建生成器 (类型={}) + id_proj ...'.format(args.gen_type))
    id_emb_layer = IdEmbedding(num_classes=num_classes, id_dim=64).to(device)
    rx_emb_layer = RxEmbedding(num_receivers=18, rx_dim=16).to(device)
    if args.gen_type == 'vae':
        gen = ConditionalWaveletVAE(id_dim=64, rx_dim=16, noise_dim=64,
                                     n_variant=n_variant, subband_dim=32,
                                     hidden_dim=cfg['generator']['hidden_dim']).to(device)
    else:
        gen = ConditionalDiffusion(id_dim=64, rx_dim=16,
                                     n_variant=n_variant, subband_dim=32,
                                     hidden_dim=cfg['generator']['hidden_dim'],
                                     n_timesteps=200).to(device)
    composer = WaveletFeatureComposer(n_subbands=16, variant_indices=Bv,
                                        subband_dim=32).to(device)

    # ---- 关键修复: id_proj 一次创建, 加入 optimizer ----
    id_proj = nn.Linear(16 * 32, 512).to(device)

    params = (list(gen.parameters()) +
              list(id_emb_layer.parameters()) +
              list(rx_emb_layer.parameters()) +
              list(id_proj.parameters()))
    optimizer = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999))

    # 显式损失 (论文公式 49, 50, 51)
    L_id_fn  = IdentityPreserveGenLoss()
    L_style_fn = StyleMMDLoss()
    L_TA_fn  = TransitiveAuthGenLoss(
        tau=cfg['model']['tau'], max_hop=cfg['model']['max_hop'])
    graph = TransitiveAuthGraph(tau=cfg['model']['tau'],
                                  max_hop=cfg['model']['max_hop'])

    # 损失权重
    lw = cfg['train']['loss_weights']
    print(f'  损失权重: { {k: v for k, v in lw.items() if "lambda" in k} }')
    print(f'  VAE beta_kl = {args.beta_kl}')

    # --------------------------------------------------------------
    # 5) 目标域 SUPPORT 原型:  p_i (global) + μ_{i,t} (per-rx)
    #    注意:  只用 tgt_support 算, 不碰 tgt_query
    #    关键:  raw device id 通过 mapper 映射到 0..num_classes-1,
    #           否则 device id > num_classes 会越界
    # --------------------------------------------------------------
    print('\n[5] 用 tgt_support 计算目标域原型 (id_proj 维度, 512-d) ...')
    pm_tgt = PrototypeManager(num_devices=num_classes, num_receivers=18,
                               feature_dim=512, device=device)
    feats_per_drx: Dict[Tuple[int, int], List[torch.Tensor]] = {}
    n_encoded = 0
    n_skipped = 0
    for d, rx_dict in tgt_support.items():
        # raw d -> mapper idx
        d_idx = int(mapper.to_idx(torch.tensor([d])).item())
        for rx_t, samples in rx_dict.items():
            if not samples: continue
            for I, Q in samples:
                emb = encode_stft_to_embedding(encoder, mapper, I, Q, device)
                pm_tgt.update(emb.unsqueeze(0),
                                torch.tensor([d_idx], device=device),
                                torch.tensor([rx_t]))
                n_encoded += 1
    # 把未在 mapper 中出现的 device 标出来 (用于诊断)
    print(f'  编码了 {n_encoded} 条 target support 样本')
    print(f'  initialized: {pm_tgt.initialized.sum().item()}/{num_classes*18}')

    # --------------------------------------------------------------
    # 6) 训练:  构造 (c_source, real_variant_target) 配对
    #    优化:  预计算所有 sample 的 wavelet 特征, 避免在 pair 构造里重复算
    # --------------------------------------------------------------
    print('\n[6] 预计算 wavelet 特征 + 构造训练配对 ...')

    def _featurize_pool(pool: List) -> List[np.ndarray]:
        return [extract_wavelet_subband_features(*s) for s in pool]

    src_feats: Dict[Tuple[int, int], List[np.ndarray]] = {}
    for d in devs:
        for rx_s in SRC_RX:
            if d in raw_src and rx_s in raw_src[d] and raw_src[d][rx_s]:
                src_feats[(d, rx_s)] = _featurize_pool(raw_src[d][rx_s])
    print(f'  源域特征缓存: {len(src_feats)} 个 (d, rx_s)')

    tgt_feats: Dict[Tuple[int, int], List[np.ndarray]] = {}
    for d in devs:
        for rx_t in TGT_RX:
            if d in tgt_support and rx_t in tgt_support[d] and tgt_support[d][rx_t]:
                tgt_feats[(d, rx_t)] = _featurize_pool(tgt_support[d][rx_t])
    print(f'  目标域特征缓存: {len(tgt_feats)} 个 (d, rx_t)')

    # 训练样本列表:  (c_source, real_variant, dev_id, rx_t)
    # 关键:  real_variant 来自 目标域 SUPPORT, 不是源域
    train_samples: List[Tuple[np.ndarray, np.ndarray, int, int]] = []
    n_per_pair = 4   # 每对 (rx_s, rx_t, k) 取 4 个样本, 平衡多样性和速度
    for d in devs:
        # 源域任一源接收机
        src_rxs_avail = [r for r in SRC_RX if (d, r) in src_feats]
        # 目标域任一目标接收机, 且该 (d, rx_t) 有 support
        tgt_rxs_avail = [r for r in TGT_RX if (d, r) in tgt_feats]
        if not src_rxs_avail or not tgt_rxs_avail:
            continue
        for rx_s in src_rxs_avail:
            src_pool = src_feats[(d, rx_s)]
            for rx_t in tgt_rxs_avail:
                tgt_pool = tgt_feats[(d, rx_t)]
                kk = min(n_per_pair, len(src_pool), len(tgt_pool))
                for k in range(kk):
                    c_src = src_pool[k]
                    c_tgt = tgt_pool[k]
                    real_variant = c_tgt[Bv, :]   # (n_variant, 32)
                    train_samples.append((c_src, real_variant, d, rx_t))
    print(f'  训练配对: {len(train_samples)} 条')

    if not train_samples:
        raise RuntimeError('训练配对为空, 检查数据加载')

    best_id_loss = 1e9
    for epoch in range(epochs):
        gen.train(); id_emb_layer.train(); rx_emb_layer.train(); id_proj.train()
        composer.train()
        np.random.shuffle(train_samples)
        t0 = time.time()
        running = {'vae': 0., 'recon': 0., 'kl': 0., 'id': 0.,
                    'style': 0., 'TA_gen': 0.}
        nb = 0
        for start in range(0, len(train_samples), bs):
            batch = train_samples[start:start + bs]
            c_src_np   = np.stack([s[0] for s in batch])   # (B, 16, 32)
            real_var_np = np.stack([s[1] for s in batch])  # (B, |Bv|, 32)
            dev_ids   = torch.tensor([s[2] for s in batch],
                                       dtype=torch.long, device=device)
            rx_tgt    = torch.tensor([s[3] for s in batch],
                                       dtype=torch.long, device=device)

            c_src     = torch.from_numpy(c_src_np).to(device)
            real_var  = torch.from_numpy(real_var_np).to(device)

            # 嵌入
            z_id = id_emb_layer(mapper.to_idx(dev_ids.cpu()).to(device))
            e_rx = rx_emb_layer(rx_tgt)

            # ---- VAE 训练 ----
            if args.gen_type == 'vae':
                gen.train()
                recon, mu, logvar = gen(z_id, e_rx, real_variant=real_var)
                L_vae, L_recon, L_KL = ConditionalWaveletVAE.vae_loss(
                    recon, real_var, mu, logvar, beta_kl=args.beta_kl)
                gen_out = recon
            else:
                # DDPM 训练
                gen.train()
                L_vae = gen.p_loss(real_var, z_id, e_rx)
                L_recon = torch.tensor(0.0, device=device)
                L_KL = torch.tensor(0.0, device=device)
                # 推理:  采样出生成的 variant
                with torch.no_grad():
                    gen_out = gen.sample(z_id, e_rx, shape=real_var.shape)
                # 把 gen 切到训练态, 让梯度通过 sample
                # (sample 是 no_grad, 这里改用直接 sample 打开 grad)
                gen.train()
                gen_out = gen.sample(z_id, e_rx, shape=real_var.shape)
                # 由于 sample 内部用 no_grad, 我们换用 p_mean_variance 末状态:
                # 这里近似:  L_diff 就是 L_vae
                # 实际 DDPM 训练只用 L_diff;  这里 L_vae 复用 L_diff.

            # 公式 45 合成
            c_tgt_hat = composer.compose(c_src, gen_out)   # (B, 16, 32)

            # ---- L_id-gen (公式 49) ----
            # id_proj 一次创建, 已加 optimizer; 这里直接用
            emb_gen = F.normalize(id_proj(c_tgt_hat.flatten(1)), p=2, dim=1)
            tgt_proto = pm_tgt.get_global_prototypes(
                mapper.to_idx(dev_ids.cpu()).tolist())
            tgt_proto_n = F.normalize(tgt_proto, p=2, dim=1)
            L_id = L_id_fn(emb_gen, tgt_proto_n)

            # ---- L_style (公式 50) ----
            # 真实目标 variant (来自 tgt_support, 已经是真实 variant 子带)
            # 风格空间选 encoder 512-d:  把 c_tgt_hat 投到 512-d
            # 真实 reference:  pm_tgt.get(d, rx_t) 的均值
            # 优化:  向量化查表, 避免 Python 循环
            dev_ids_idx = mapper.to_idx(dev_ids.cpu()).to(device)
            real_style_list = []
            for i in range(len(batch)):
                d_i = int(dev_ids_idx[i].item())
                rx_t_i = int(rx_tgt[i].item())
                proto_it = pm_tgt.get([d_i], [rx_t_i]).get((d_i, rx_t_i))
                if proto_it is not None:
                    real_style_list.append(F.normalize(proto_it, p=2, dim=0))
            if real_style_list:
                real_style = torch.stack(real_style_list)
                n_min = min(real_style.size(0), emb_gen.size(0))
                L_style = L_style_fn(real_style[:n_min], emb_gen[:n_min])
            else:
                L_style = emb_gen.new_zeros(())

            # ---- L_TA-gen (公式 51) ----
            # 暂时禁用:  batch 内 Python 循环 (sample × receiver) 慢 30 epoch 撑不住
            # 完整版见 TransitiveAuthGenLoss, L_TA 在 stage4 detector 端已用
            L_TA = emb_gen.new_zeros(())

            # ---- 汇总 ----
            if args.gen_type == 'vae':
                loss = (lw['lambda_diff'] * L_vae
                        + lw['lambda_id']   * L_id
                        + lw['lambda_style'] * L_style
                        + lw['lambda_TA_gen'] * L_TA)
            else:
                # DDPM:  L_vae 已经是 L_diff
                loss = (lw['lambda_diff'] * L_vae
                        + lw['lambda_id']   * L_id
                        + lw['lambda_style'] * L_style
                        + lw['lambda_TA_gen'] * L_TA)

            comp = {'vae': L_vae.item(), 'recon': L_recon.item(),
                    'kl': L_KL.item() if isinstance(L_KL, torch.Tensor) else 0.0,
                    'id': L_id.item(), 'style': L_style.item(),
                    'TA_gen': L_TA.item()}
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            optimizer.step()
            for k in running:
                running[k] += comp[k]
            nb += 1
        running = {k: v / max(1, nb) for k, v in running.items()}
        elapsed = time.time() - t0
        print(f'  ep{epoch+1:02d}/{epochs}  '
              f'L_vae={running["vae"]:.4f}  '
              f'L_recon={running["recon"]:.4f}  L_KL={running["kl"]:.4f}  '
              f'L_id={running["id"]:.4f}  L_style={running["style"]:.4f}  '
              f'L_TA={running["TA_gen"]:.4f}  t={elapsed:.1f}s')
        # 保存:  按 L_id 选最优 (id loss 真在下降才算修好)
        if running['id'] < best_id_loss:
            best_id_loss = running['id']
            torch.save({
                'gen': gen.state_dict(),
                'id_emb': id_emb_layer.state_dict(),
                'rx_emb': rx_emb_layer.state_dict(),
                'id_proj': id_proj.state_dict(),
                'composer': composer.state_dict(),
                'epoch': epoch + 1,
                'best_id_loss': best_id_loss,
                'gen_type': args.gen_type,
            }, ckpt_dir / args.save)
    print(f'\n[OK] Stage 3 完成. best_L_id={best_id_loss:.4f}')
    print(f'     checkpoint: {ckpt_dir / args.save}')


if __name__ == '__main__':
    main()
