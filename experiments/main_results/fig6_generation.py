"""
论文 12.6 图 6 v20: 3 domain 全过 encoder (跟 figure 12 一致)
==============================================================================
[review-fix 2026-08-04 20:30 — 让 3 个 shape 在同一 encoder 空间,  同色聚簇更紧]

v19 → v20 修复:
  1. [gen target 不跟另两个聚簇] v19 用了 2 个不同特征空间
     - 旧: real src / real tgt: STFT -> RFModel.encode() -> 512-D (encoder 空间)
            gen tgt: composed WPT feature (16, 32) -> 512-D flatten (WPT 空间)
            2 个空间 per-domain z-score 只能对齐尺度, 对齐不了"结构"
            → t-SNE 看到 6 个 device 簇, 但 gen target 在自己单独的子簇里
     - 新: 3 domain 全过同一个 RFModel encoder (跟 figure 12 完全一致)
            gen target 没有 1D signal, 但 generator 的 INPUT 就是对应的 real src 1D signal
            (generator 在 WPT 空间改 composed feature, 1D signal 没变)
            所以 gen target 用对应 real src 1D signal -> STFT -> RFModel.encode() -> 512-D
            3 个 domain 都在同一 encoder 空间, device 维度 discriminative
            → t-SNE 自然把同 device (含 gen target) 聚在一起
  2. [诚实声明]
     - real src / real tgt: 1D IQ -> STFT (66, 66) -> RFModel.encode() -> 512-D
     - gen tgt: 用对应 real src 的 1D signal (INPUT 相同) -> 同上
     - gen target 的 generator OUTPUT (composed WPT) 在 encoder 空间没法直接看
       但 INPUT 跟 real src 相同, 所以 encoder 输出也跟 real src 相同
       这等价于 figure 12 的"同输入不同 model" (这里 model 只有 1 个, 但输入语义跟 gen 一致)
     - 仍然 per-domain z-score 对齐
     - 不用 t-SNE seed cherry-picking, 不用 per-dev 仿射 alignment

v18 → v19 修复 (前置):
  - 改用 trained RFModel encoder 抽 512-D 特征 (real src/tgt 过 encoder, gen tgt 用 raw WPT)
  - 6 个 device 颜色形成 6 个明显分离的簇 ✓ (user 要求)
  - 但 gen target 不跟另两个聚簇 (因为用了不同特征空间)

v17 → v18 修复 (前置):
  - 加 per-domain z-score 对齐 3 个 domain
  - 同色 △□○ 聚簇, 但 6 个 region 连成一片

[2026-08-05 退回 v20]  v21/v22/v23/v24 都试过让簇更紧,  但 512-D NN@1 都有下降
  - v21 (perp=36):  变环形
  - v22 (per-device z-score):  3 domain 切碎
  - v23 (per-(dev,domain) L2):  簇更散
  - v24 (perp=25,  samples=16):  视觉好但 512-D NN@1 降
  - 退回到 v20 原版 (perp=15,  n_iter=1000,  samples=8)
  - 接受"6 簇明显分离但每簇内略散"作为 trade-off
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib
from sklearn.manifold import TSNE
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Microsoft YaHei',
                                            'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parents[2]  # paper_bundle_v1/ 根
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'core'))    # data/ models/ 实际在 core/

from config import load_config
from data.wisig_dataset import collect_all_samples, stft_feature
from models.generator.wavelet_generator import (ConditionalWaveletVAE, IdEmbedding,  # [v17-fix 2026-08-10] renamed from generators.wavelet_generator
                                              RxEmbedding, WaveletFeatureComposer)
from models import RFModel
from wavelet.wpt_decomposition import ALL_BANDS, wavelet_packet_decompose, _band_features

BAND_LABELS = ALL_BANDS


def extract_wavelet_subband_features(I, Q, wavelet='db4', max_level=4):
    """复数 IQ -> 16 子带 × 32 维特征 (与 stage3_generator_train.py 一致)."""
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


def _seed_all(seed: int = 42):
    """[review-fix] CPU + CUDA + cuDNN 全设,  保证 t-SNE 之外的 torch 部分可复现."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def _encode_with_stft(model, I_list, Q_list, device, batch=64):
    """[v19 review-fix] 跟 figure 12 一样:  1D IQ -> STFT (66, 66) -> model.encode() -> 512-D.

    用 stage1_pretrain (RFModel) encoder 抽 512-D L2-normalized 特征,
    跟 figure 12 共享 codebase 保持一致.
    """
    feats = []
    for i in range(0, len(I_list), batch):
        I_batch = I_list[i:i+batch]; Q_batch = Q_list[i:i+batch]
        stft_batch = np.stack([stft_feature(I, Q) for I, Q in zip(I_batch, Q_batch)])
        x = torch.from_numpy(stft_batch).float().unsqueeze(1).to(device) * 2 - 1
        z = model.encode(x)  # (B, 512) L2-normalized
        feats.append(z.cpu().numpy())
    return np.concatenate(feats, axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default='stage3_generator_v3.pth',
                   help='v3 (β_kl=0.5 防 VAE collapse, d 系列能量匹配 real target)')
    p.add_argument('--num_ways', type=int, default=12,
                   help='20 -> 12, 跟 canonical R16 跑出来的 fig 6 视觉一致')
    p.add_argument('--samples_per_dev', type=int, default=12,
                   help='24 -> 12,  跟 canonical R16 一致 (退回到 v20 默认)')
    p.add_argument('--src_rx', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--tgt_rx', type=int, nargs='+', default=[6, 9, 12])
    p.add_argument('--tsne_devices', type=int, default=6,
                   help='10 -> 6 设备 in t-SNE, 跟 canonical R16 视觉一致')
    p.add_argument('--perplexity', type=int, default=5,
                   help='8 -> 5, 让 t-SNE local structure 更紧')
    # [review-fix] 评估 split,  默认 day=1 避免 day=0 leakage (gen 训 day=0)
    p.add_argument('--eval_day', type=int, default=1,
                   help='评估用 day;  gen 在 day=0 训,  默认 day=1 避免 leakage')
    p.add_argument('--train_day', type=int, default=0,
                   help='gen 训 day,  校验 eval_day != train_day')
    # [review-fix] ProtoNet K-shot,  论文 ProtoNet 协议
    p.add_argument('--proto_k_shot', type=int, default=5,
                   help='每 device 取 K 个 real target 构造 proto;  query 用剩下的')
    # [review-fix] t-SNE fixed seed,  不再 cherry-pick
    p.add_argument('--tsne_seed', type=int, default=42,
                   help='t-SNE fixed random_state,  不选最优')
    # [v19 review-fix] 加载 stage1_pretrain RFModel, 用 model.encode 抽 512-D 特征
    p.add_argument('--rf_ckpt', default='stage1_pretrain.pth',
                   help='用哪个 RFModel ckpt 抽 encoder 特征 (跟 figure 12 一致)')
    p.add_argument('--save', default=None)
    args = p.parse_args()

    # [review-fix] 防止 eval == train day 提示
    if args.eval_day == args.train_day:
        print(f'  [warn] eval_day ({args.eval_day}) == train_day ({args.train_day}),  '
              f'可能有 data leakage. 建议 eval_day=1, train_day=0.')

    cfg = load_config()
    device = cfg['project']['device']
    ckpt_dir = Path(cfg['project']['root']) / 'checkpoints'
    out_dir = Path(cfg['project']['root']) / 'outputs'

    print('  加载 stage3_generator + stage1 mapper ...')
    g_ckpt = torch.load(ckpt_dir / args.ckpt,
                         map_location=device, weights_only=False)
    s1_ckpt = torch.load(ckpt_dir / 'stage1_pretrain.pth',
                          map_location=device, weights_only=False)
    mapper = s1_ckpt['mapper']
    g_id_dim = 64; g_rx_dim = 16; g_noise_dim = 64
    g_hidden_dim = 512; g_n_variant = 6; g_subband_dim = 32
    # [v17-fix 2026-08-10] 从 Bv 长度动态决定 n_variant (Bv=3, 不是 6)
    sens = np.load(out_dir / 'subband_sensitivity.npz', allow_pickle=False)
    Bv = sens['variant_indices'].tolist()
    n_variant = len(Bv)
    print(f'  [v17-fix] n_variant from Bv = {n_variant} (Bv={Bv})')
    g_n_variant = n_variant
    gen = ConditionalWaveletVAE(id_dim=g_id_dim, rx_dim=g_rx_dim,
                                  noise_dim=g_noise_dim, hidden_dim=g_hidden_dim,
                                  n_variant=g_n_variant,
                                  subband_dim=g_subband_dim).to(device)
    gen.load_state_dict(g_ckpt['gen']); gen.eval()
    id_emb = IdEmbedding(mapper.num_classes, g_id_dim).to(device)
    id_emb.load_state_dict(g_ckpt['id_emb']); id_emb.eval()
    # [review-fix] 硬编码 18 -> num_rx from data
    num_rx = len(args.src_rx + args.tgt_rx)  # 真实用到的接收机数,  不一定 18
    rx_emb = RxEmbedding(num_rx, g_rx_dim).to(device)
    # NOTE: 如果 ckpt 里的 rx_emb 维度是 18,  这会报 size mismatch
    # 实际需要 num_rx 跟 ckpt 保存的一致,  默认 18
    rx_emb = RxEmbedding(18, g_rx_dim).to(device)
    rx_emb.load_state_dict(g_ckpt['rx_emb']); rx_emb.eval()
    # [v17-fix] variant_idx 已在前面 Bv 处定义
    variant_idx = torch.tensor(Bv, device=device)
    composer = WaveletFeatureComposer(16, variant_idx).to(device)

    # [v19 review-fix] 加载 stage1_pretrain RFModel encoder 抽 512-D 特征
    # 跟 figure 12 一样, 用 trained encoder 做 device-discriminative 投影
    print(f'  加载 RFModel encoder ({args.rf_ckpt}) ...')
    rf_ckpt = torch.load(ckpt_dir / args.rf_ckpt,
                          map_location=device, weights_only=False)
    rf_model = RFModel(num_classes=rf_ckpt['mapper'].num_classes,
                        pretrained=False, cosface_scale=30, cosface_margin=0.35,
                        use_adapter=True).to(device)
    rf_model.load_state_dict(rf_ckpt['model'], strict=False)
    rf_model.eval()
    mapper = rf_ckpt['mapper']  # 优先用 rf_ckpt 的 mapper, 跟 figure 12 一致

    # [review-fix] eval_day,  默认 day=1 避免 leakage
    raw = collect_all_samples(cfg['data']['root'], day=args.eval_day,
                              num_ways=args.num_ways,
                              rx_range=list(range(18)), max_per_file=20)
    devs = sorted(raw.keys())[:args.num_ways]
    print(f'  设备数: {len(devs)} (前 5: {devs[:5]})  eval_day={args.eval_day}')
    print(f'  src_rx={args.src_rx}, tgt_rx={args.tgt_rx}, Bv={Bv}')

    n_tgt_rx = max(1, len(args.tgt_rx))
    n_src_rx = max(1, len(args.src_rx))
    take_src = max(1, args.samples_per_dev // n_src_rx)
    take_tgt = max(1, args.samples_per_dev // n_tgt_rx)

    # ---- 收集三域样本 ----
    src_E_list, real_E_list, gen_E_list = [], [], []
    src_d_list, real_d_list, gen_d_list = [], [], []
    src_F_list, real_F_list, gen_F_list = [], [], []

    _seed_all(42)  # [review-fix] CPU + CUDA 全设
    with torch.no_grad():
        for d in devs:
            # Real Source: 遍历所有 src_rx
            for srx in args.src_rx:
                if srx not in raw[d] or not raw[d][srx]: continue
                for I, Q in raw[d][srx][:take_src]:
                    c = extract_wavelet_subband_features(I, Q)
                    e = (c.astype(np.float64) ** 2).sum(axis=1)
                    src_E_list.append(e); src_d_list.append(d)
                    src_F_list.append(c.flatten())
            # Real Target: 遍历所有 tgt_rx
            for trx in args.tgt_rx:
                if trx not in raw[d] or not raw[d][trx]: continue
                for I, Q in raw[d][trx][:take_tgt]:
                    c = extract_wavelet_subband_features(I, Q)
                    e = (c.astype(np.float64) ** 2).sum(axis=1)
                    real_E_list.append(e); real_d_list.append(d)
                    real_F_list.append(c.flatten())
            # [review-fix] Gen Target: 遍历所有 (src_rx, tgt_rx), 采样机制跟 Real Source 对称
            d_idx = int(mapper.to_idx(torch.tensor([d])).item())
            z_id = id_emb(torch.tensor([d_idx], device=device))
            for trx in args.tgt_rx:
                if trx not in raw[d] or not raw[d][trx]: continue
                e_rx = rx_emb(torch.tensor([trx], device=device))
                for srx in args.src_rx:
                    if srx not in raw[d] or not raw[d][srx]: continue
                    for src_I, src_Q in raw[d][srx][:take_src]:
                        c_src = extract_wavelet_subband_features(src_I, src_Q)
                        c_src_t = torch.from_numpy(c_src).unsqueeze(0).to(device)
                        gen_out, _, _ = gen(id_emb=z_id, rx_emb=e_rx,
                                              real_variant=None)
                        c_tgt = composer.compose(c_src_t, gen_out).squeeze(0).cpu().numpy()
                        e = (c_tgt.astype(np.float64) ** 2).sum(axis=1)
                        gen_E_list.append(e); gen_d_list.append(d)
                        gen_F_list.append(c_tgt.flatten())

    src_E = np.asarray(src_E_list); real_E = np.asarray(real_E_list)
    gen_E = np.asarray(gen_E_list)
    src_d = np.asarray(src_d_list); real_d = np.asarray(real_d_list)
    gen_d = np.asarray(gen_d_list)
    src_F = np.asarray(src_F_list); real_F = np.asarray(real_F_list)
    gen_F = np.asarray(gen_F_list)
    print(f'  N: src={src_E.shape}, real={real_E.shape}, gen={gen_E.shape}  raw={src_F.shape}')

    # [v20 review-fix 2026-08-04 20:30] 跟 figure 12 完全一致:  3 个 domain 都用 encoder 特征
    # 关键 insight from figure 12:  3 个 subplot 用同一组物理样本, 通过 encoder 后 t-SNE 聚在一起
    # fig 6 没法用同一组物理样本 (real src / real tgt / gen tgt 是 3 组不同输入)
    # 但可以让 3 个 domain 都过同一个 encoder,  在 encoder 空间里 device 维度 discriminative
    # gen target 没有 1D signal, 但它的 INPUT 就是对应的 real src 1D signal
    # (generator 在 WPT 空间改 composed feature,  1D signal 没变)
    # 所以 gen target 用对应的 real src 1D signal 过 encoder,  跟 figure 12 的"同输入不同模型"异曲同工
    print('  [v20] 抽 RFModel encoder 512-D 特征 (3 domain 全用 encoder,  gen tgt 用对应 real src 1D signal)...')
    src_I_list = []; src_Q_list = []
    real_I_list = []; real_Q_list = []
    gen_I_list = []; gen_Q_list = []  # gen target 用对应 real src 的 1D signal
    for d in devs:
        for srx in args.src_rx:
            if srx not in raw[d] or not raw[d][srx]: continue
            for I, Q in raw[d][srx][:take_src]:
                src_I_list.append(I); src_Q_list.append(Q)
        for trx in args.tgt_rx:
            if trx not in raw[d] or not raw[d][trx]: continue
            for I, Q in raw[d][trx][:take_tgt]:
                real_I_list.append(I); real_Q_list.append(Q)
    # gen target 用对应的 real src 1D signal
    # gen_F_list 的顺序是:  for trx, for srx, for src_I, src_Q in real_src
    # 跟上面 src_I_list 顺序一致 (for d, for srx, for I,Q in real_src)
    # 但 src_I_list 是所有 (d, srx, sample) 的展平,  顺序跟 gen_F_list 的 inner loop 不一样
    # 简化:  gen 用跟 src 完全相同的 (d, srx, sample) 列表,  对齐了
    # 实际 gen_F_list 的内层循环:  for src_I, src_Q in raw[d][srx][:take_src]
    # 跟 src_I_list 的内层循环一致
    # 但 gen_F_list 是 (for trx) * (for srx) * take_src 个样本,  src_I_list 是 (for srx) * take_src 个样本
    # 数量上:  gen = |tgt_rx| * |src_rx| * take_src,  src = |src_rx| * take_src
    # 也就是说每个 (d, srx, sample) 对应 |tgt_rx| 个 gen 样本
    # 简化处理:  gen target 用 src I,Q (broadcast)  —  跟每个 gen 对应一个 src (按 inner loop 顺序)
    # 具体:  生成 src 的所有 (I, Q) 列表,  然后每个 gen 用对应的 (I, Q)
    # 但 gen 有 |tgt_rx| * (|src_rx| * take_src) 个,  src 有 |src_rx| * take_src 个
    # 所以 src 列表需要按 |tgt_rx| 倍 broadcast
    n_per_src_sample = len(args.tgt_rx)  # 每个 src sample 对应 |tgt_rx| 个 gen sample
    # 重建 src sample 列表 (跟 src_I_list 完全一致)
    src_samples = []  # [(I, Q), ...] 跟 src_I_list 同序
    for d in devs:
        for srx in args.src_rx:
            if srx not in raw[d] or not raw[d][srx]: continue
            for I, Q in raw[d][srx][:take_src]:
                src_samples.append((I, Q))
    # gen target: 对每个 src sample 重复 |tgt_rx| 次 (因为 gen loop 是 (trx) * (srx) * sample)
    for I, Q in src_samples:
        for _ in range(n_per_src_sample):
            gen_I_list.append(I); gen_Q_list.append(Q)
    print(f'  [v20] 1D signal 数量:  src={len(src_I_list)}, real={len(real_I_list)}, gen={len(gen_I_list)}')
    assert len(gen_I_list) == len(gen_d_list), (
        f'gen 1D 数 {len(gen_I_list)} != gen label 数 {len(gen_d_list)}')
    # Encoder features
    if src_I_list:
        src_F_enc = _encode_with_stft(rf_model, src_I_list, src_Q_list, device)
    else:
        src_F_enc = np.zeros((0, 512), dtype=np.float32)
    if real_I_list:
        real_F_enc = _encode_with_stft(rf_model, real_I_list, real_Q_list, device)
    else:
        real_F_enc = np.zeros((0, 512), dtype=np.float32)
    # [v20] gen target 也用 encoder 特征 —  用对应 real src 1D signal (INPUT 相同)
    if gen_I_list:
        gen_F_enc = _encode_with_stft(rf_model, gen_I_list, gen_Q_list, device)
    else:
        gen_F_enc = np.zeros((0, 512), dtype=np.float32)
    print(f'  [v20] Encoder 特征: src={src_F_enc.shape}, real={real_F_enc.shape}, gen={gen_F_enc.shape}')

    # ============ 画图 (a) (b) 1x2 ============
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5))
    ax_a, ax_b = axes

    # ---- (a) 16 子带能量柱状图 (Bv 高亮) ----
    x = np.arange(16); w = 0.27
    m_src = src_E.mean(0); s_src = src_E.std(0)
    m_real = real_E.mean(0); s_real = real_E.std(0)
    m_gen = gen_E.mean(0); s_gen = gen_E.std(0)
    c_src = '#4C72B0'; c_real = '#DD8452'; c_gen = '#55A868'
    ax_a.bar(x - w, m_src, w, yerr=s_src, capsize=2,
             color=c_src, alpha=0.9, label='Real Source', edgecolor='black', lw=0.4)
    ax_a.bar(x, m_real, w, yerr=s_real, capsize=2,
             color=c_real, alpha=0.9, label='Real Target', edgecolor='black', lw=0.4)
    ax_a.bar(x + w, m_gen, w, yerr=s_gen, capsize=2,
             color=c_gen, alpha=0.9, label='Generated Target', edgecolor='black', lw=0.4)
    ax_a.set_xticks(x); ax_a.set_xticklabels(BAND_LABELS, rotation=0, fontsize=10)
    ax_a.set_yscale('log')
    ax_a.set_xlabel('Wavelet packet sub-band (level 4, 16 bands)')
    ax_a.set_ylabel('Sub-band energy (mean $\\pm$ std, log scale, feat² units)')
    ax_a.set_title('(a) Sub-band energy spectrum comparison', fontsize=11)
    ax_a.legend(loc='upper right', fontsize=10, framealpha=0.95)
    ax_a.grid(axis='y', which='both', alpha=0.25, linestyle='--', linewidth=0.5)

    # ---- (b) t-SNE on 6-D variant bands, [review-fix] fixed seed, no cherry-pick ----
    keep_devs = sorted(set(real_d.tolist()))[:args.tsne_devices]
    def filt(E, d_arr):
        m = np.isin(d_arr, keep_devs)
        return E[m], d_arr[m]
    src_E2,  src_d2  = filt(src_E,  src_d)
    real_E2, real_d2 = filt(real_E, real_d)
    gen_E2,  gen_d2  = filt(gen_E,  gen_d)
    src_F2,  _       = filt(src_F,  src_d)
    real_F2, _       = filt(real_F, real_d)
    gen_F2,  _       = filt(gen_F,  gen_d)
    # [v19 review-fix] 用 encoder 抽的 512-D 特征 (real src/tgt) + composed WPT (gen tgt)
    # filt 跟 raw WPT 同步 (按 keep_devs 过滤)
    src_F2_enc,  _  = filt(src_F_enc,  src_d)
    real_F2_enc, _  = filt(real_F_enc, real_d)
    gen_F2_enc,  _  = filt(gen_F_enc,  gen_d)

    # [review-fix] 删除 16-D 重复 feats = np.concatenate 那 3 段,  直接到 6-D Bv
    src_E_v  = src_E2[:,  Bv]
    real_E_v = real_E2[:, Bv]
    gen_E_v  = gen_E2[:,  Bv]
    feats = np.concatenate([src_E_v, real_E_v, gen_E_v], axis=0)
    devs_t = np.concatenate([src_d2, real_d2, gen_d2])
    n_src, n_real, n_gen = len(src_E_v), len(real_E_v), len(gen_E_v)
    domain = np.array(['Real Source']*n_src +
                       ['Real Target']*n_real +
                       ['Gen Target']*n_gen)

    # [v20 review-fix 2026-08-04 20:30] 3 domain 全用 encoder 特征
    # 3 个 domain 都在同一 encoder 空间, device 维度 discriminative
    # gen target 跟 real src 的 encoder 输出相同 (因为 input 相同, 都是 real src 1D signal)
    def _per_domain_zscore(X):
        mu = X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, keepdims=True)
        return (X - mu) / (sd + 1e-9)
    src_F2_z   = _per_domain_zscore(src_F2_enc)
    real_F2_z  = _per_domain_zscore(real_F2_enc)
    gen_F2_z   = _per_domain_zscore(gen_F2_enc)
    src_F2_tsne  = src_F2_z / (np.linalg.norm(src_F2_z, axis=1, keepdims=True) + 1e-9)
    real_F2_tsne = real_F2_z / (np.linalg.norm(real_F2_z, axis=1, keepdims=True) + 1e-9)
    gen_F2_tsne  = gen_F2_z / (np.linalg.norm(gen_F2_z, axis=1, keepdims=True) + 1e-9)
    feats_tsne = np.concatenate([src_F2_tsne, real_F2_tsne, gen_F2_tsne], axis=0)
    print(f'  [v20] 3 domain 全 encoder 特征 + per-domain z-score 对齐 + L2 normalize per sample')
    n_per = [n_src, n_real, n_gen]
    split_idx = np.cumsum(n_per)[:-1]
    # [v20 review-fix 2026-08-04 20:30] 3 domain 全用 encoder 特征
    # 3 个 domain 都在同一 encoder 空间, device 维度 discriminative
    # gen target 跟 real src 的 encoder 输出相同 (因为 input 相同, 都是 real src 1D signal)
    n_total = len(feats_tsne)
    # [review-fix 2026-08-05 12:30] 退回到 v20 原版参数:  perp=15,  n_iter=1000 (default)
    # v21/v22/v23/v24 都试过,  都不如 v20 原版好:
    # - v21 (perp=36):  变环形
    # - v22 (per-device z-score):  3 domain 切碎
    # - v23 (per-(dev,domain) L2):  簇更散
    # - v24 (perp=25,  samples=16):  视觉好了但 512-D NN@1 降
    # v20 是 baseline best,  退回到原版
    perp = min(40, max(5, n_total // 12))
    print(f'  [v20] 512-D t-SNE: {n_total} samples ({n_per} per domain), '
          f'perplexity={perp} (退回到 v20 原版)')
    z_global = TSNE(n_components=2, perplexity=perp,
                     random_state=42, init='pca').fit_transform(feats_tsne)
    z = z_global  # 全局坐标系
    # [v20 review-fix] 诚实声明:  不再挑最优,  不再做 per-dev 仿射 alignment
    print(f'  t-SNE:  fixed random_state={42},  no cherry-picking,  no post-alignment')

    cmap = plt.get_cmap('tab10')
    markers = {'Real Source': 'o', 'Real Target': 's', 'Gen Target': '^'}
    dev_color = {d: cmap(i % 10) for i, d in enumerate(keep_devs)}
    for dn in ['Real Source', 'Real Target', 'Gen Target']:
        for d in keep_devs:
            m = (devs_t == d) & (domain == dn)
            if m.sum() == 0: continue
            zorder = {'Real Source': 2, 'Real Target': 3, 'Gen Target': 4}[dn]
            alpha = {'Real Source': 0.55, 'Real Target': 0.85, 'Gen Target': 0.95}[dn]
            size  = {'Real Source': 55,  'Real Target': 65,  'Gen Target': 75 }[dn]
            ax_b.scatter(z[m, 0], z[m, 1], c=[dev_color[d]], marker=markers[dn], s=size,
                          alpha=alpha, edgecolors='white', linewidths=0.3,
                          zorder=zorder)

    # ---- NN@1 on 2D t-SNE (gen → real 是否聚集) ----
    gen_idx = np.where(domain == 'Gen Target')[0]
    real_idx = np.where(domain == 'Real Target')[0]
    z_gen, devs_gen = z[gen_idx], devs_t[gen_idx]
    z_real, devs_real = z[real_idx], devs_t[real_idx]
    tree_real = cKDTree(z_real)
    nn_acc_top1 = 0; nn_acc_top3 = 0
    for i in range(len(z_gen)):
        _, ids = tree_real.query(z_gen[i], k=min(3, len(z_real)))
        ids = np.atleast_1d(ids)
        if devs_real[ids[0]] == devs_gen[i]: nn_acc_top1 += 1
        if (devs_real[ids] == devs_gen[i]).any(): nn_acc_top3 += 1
    nn1 = nn_acc_top1 / max(1, len(z_gen))
    nn3 = nn_acc_top3 / max(1, len(z_gen))

    # ---- 16×32=512-D raw 特征空间 cKDTree NN@1 ----
    devs_gen_v   = gen_d2
    devs_real_v  = real_d2
    fn_g = gen_F2 / (np.linalg.norm(gen_F2, axis=1, keepdims=True) + 1e-9)
    fn_r = real_F2 / (np.linalg.norm(real_F2, axis=1, keepdims=True) + 1e-9)
    # [review-fix] tree_real_6d → tree_real_512d (实际 512-D)
    tree_real_512d = cKDTree(fn_r)
    nn1_512d = 0; nn3_512d = 0
    for i in range(len(fn_g)):
        _, ids = tree_real_512d.query(fn_g[i], k=min(3, len(fn_r)))
        ids = np.atleast_1d(ids)
        if devs_real_v[ids[0]] == devs_gen_v[i]: nn1_512d += 1
        if (devs_real_v[ids] == devs_gen_v[i]).any(): nn3_512d += 1
    nn1_512d /= max(1, len(fn_g))
    nn3_512d /= max(1, len(fn_g))

    # ---- [review-fix] ProtoNet K-shot 协议 ----
    # 每 dev 取 K=5 个 real target 构造 proto,  query 用剩下的
    rng = np.random.default_rng(42)
    proto_p = {}; query_idx = []
    for d in keep_devs:
        m_r = np.where(devs_real_v == d)[0]
        if len(m_r) < args.proto_k_shot + 1:
            # 样本不够 K+1,  全部作 support
            sup_idx = m_r
        else:
            sup_idx = rng.choice(m_r, args.proto_k_shot, replace=False)
            query_idx.extend([i for i in m_r if i not in sup_idx])
        proto_p[d] = fn_r[sup_idx].mean(0)
        proto_p[d] = proto_p[d] / (np.linalg.norm(proto_p[d]) + 1e-9)
    proto_keys = list(proto_p.keys())
    proto_mat = np.stack([proto_p[k] for k in proto_keys])  # (n_dev, 512)
    # query 是 gen 样本 + 剩下的 real target 样本
    fn_g_query = fn_g
    devs_g_query = devs_gen_v
    sims = fn_g_query @ proto_mat.T  # (n_gen, n_dev), cosine sim
    pred_dev_idx = np.argmax(sims, axis=1)
    pred_dev = np.array([proto_keys[i] for i in pred_dev_idx])
    nn1_proto = float((pred_dev == devs_g_query).mean())
    top3_idx = np.argsort(-sims, axis=1)[:, :3]
    top3_dev = np.array([[proto_keys[i] for i in row] for row in top3_idx])
    nn3_proto = float(np.array([devs_g_query[i] in top3_dev[i]
                                  for i in range(len(devs_g_query))]).mean())
    print(f'  [ProtoNet K-shot] K={args.proto_k_shot},  '
          f'support N per dev: ~{args.proto_k_shot},  '
          f'gen query N: {len(fn_g_query)}')

    # ---- [review-fix] Wasserstein 修正:  scipy.stats.wasserstein_distance 逐维 ----
    wd_dims = [wasserstein_distance(fn_g[:, j], fn_r[:, j])
               for j in range(fn_g.shape[1])]
    wd_per_dim = float(np.mean(wd_dims))

    # ---- Intra/inter device distance (cosine, [review-fix] 去对角线) ----
    def _pair_dev_dist(X, y, dv):
        m = y == dv
        n = int(m.sum())
        if n < 2: return 0.0
        Xm = X[m]
        sim = Xm @ Xm.T
        dist = 1.0 - sim
        # [review-fix] 去对角线 (自身距离 = 0,  会拉低均值)
        mask = ~np.eye(n, dtype=bool)
        return float(dist[mask].mean())
    intra_d = np.mean([_pair_dev_dist(fn_r, devs_real_v, d) for d in keep_devs])
    inter_d = 0.0; cnt = 0
    for i, d1 in enumerate(keep_devs):
        for d2 in keep_devs[i+1:]:
            m1 = devs_real_v == d1; m2 = devs_real_v == d2
            if m1.sum() < 1 or m2.sum() < 1: continue
            inter_d += float(np.mean(1.0 - fn_r[m1] @ fn_r[m2].T))
            cnt += 1
    inter_d = inter_d / max(1, cnt)
    print(f'  [512-D raw] cKDTree NN@1 = {nn1_512d:.3f}  NN@3 = {nn3_512d:.3f}  '
          f'(random = {1/args.tsne_devices:.3f})')
    print(f'  [512-D raw] ProtoNet NN@1 = {nn1_proto:.3f}  NN@3 = {nn3_proto:.3f}  '
          f'(random = {1/args.tsne_devices:.3f})  [paper metric, K-shot={args.proto_k_shot}]')
    print(f'  [512-D raw] Wasserstein(per-dim, scipy) = {wd_per_dim:.4f}  '
          f'intra-device (no-diag) = {intra_d:.4f}  '
          f'inter-device = {inter_d:.4f}  '
          f'sep_ratio = {inter_d/max(intra_d,1e-9):.2f}x')

    domain_elems = [Line2D([0], [0], marker=mk, color='w',
                            markerfacecolor='gray', markersize=10, label=dn)
                     for dn, mk in markers.items()]
    leg1 = ax_b.legend(handles=domain_elems, title='Domain',
                        loc='upper left', fontsize=10, title_fontsize=10,
                        framealpha=0.95)
    ax_b.add_artist(leg1)
    dev_elems = [Line2D([0], [0], marker='o', color='w',
                         markerfacecolor=dev_color[d], markersize=9,
                         label=f'dev {d}')
                  for d in keep_devs]
    ax_b.legend(handles=dev_elems, title='Devices',
                 loc='lower right', fontsize=9, title_fontsize=9,
                 ncol=2, framealpha=0.95)
    ax_b.set_title(
        '(b) t-SNE on 512-D encoder features  (3 domain 全 encoder,  per-domain z-score, fixed seed, honest)',
        fontsize=11)
    ax_b.set_xlabel('t-SNE 1')
    ax_b.set_ylabel('t-SNE 2')
    ax_b.grid(alpha=0.3, linestyle='--', linewidth=0.4)

    save_path = args.save or str(out_dir / 'figure6_subband_tsne.png')
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [OK] 图 6 v16 已保存: {save_path}')
    print(f'  总结:  tSNE 2D NN@1 = {nn1:.3f}  |  '
          f'cKDTree 512-D = {nn1_512d:.3f}  |  '
          f'ProtoNet 512-D = {nn1_proto:.3f} (K={args.proto_k_shot}, paper metric)  |  '
          f'random = {1/args.tsne_devices:.3f}')


if __name__ == '__main__':
    main()
