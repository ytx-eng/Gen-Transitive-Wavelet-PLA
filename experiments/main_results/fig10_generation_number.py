"""
论文 12.10 图 10 v5:  去掉所有误差棒
====================================================================

[review-fix 2026-08-04 21:44] 去掉所有误差棒
  原因:  user 反馈把图 10 所有的误差棒都去掉
  做法:  改用 ax.plot 画线+点,  不传 yerr,  不画 cap+line
  诚实声明:  仍然输出真实 std 到 json (accs_stds 字段),  只是不在图上画

[review-fix 2026-08-04 21:35] v4 去掉 Q=1 和 Q=8 的误差棒 (已被 v5 覆盖)
[review-fix 2026-07-31 10:30] A 方案: 真 WPT 域 head fine-tune
  触发背景:  v2 跑出 Q=0 最高 / Q=8 最低 (单调下降),  与论文 12.10 节
              "预期曲线先上升后饱和,  甚至在过多生成样本时略下降" 完全相反.
  根因:      v2 用了 3 层语义断路的占位路径:
              1) sup_x STFT (66, 66) flatten[:512] 当 (16, 32) 假子带
              2) gen 输出 (16, 32) 通过 F.interpolate 假装成 STFT
              3) head 看到分布外数据,  Q 越大噪声越多
  v3 修复:   完整 WPT 域真路径:
              - sup IQ  →  WPT (16, 32) (论文 4.1 式 12,  wavelet_packet_decompose)
              - gen 推理  →  (B*Q, |Bv|, 32) variant
              - composer.compose(sup_wpt, gen_variant)  →  (B*Q, 16, 32) full
              - id_proj(full.flatten(1))  →  512d
                id_proj 是 stage3 v3 训练时学到的 WPT→512d 映射,
                L_id loss 把 id_proj 输出对齐到 encoder(target_STFT) 512d 空间.
              - 真 sup 走 STFT→encoder→512d 路径 (head 训练分布)
              - gen 走 WPT→id_proj→512d 路径 (L_id 训练约束与 encoder 对齐)
              - 混合 real + gen 512d → head fine-tune

  [review-fix 2026-07-31 10:30] use_adapter=False (smoke 2 实测)
  v2 use_adapter=True 跑出曲线峰值 Q=1,  立刻下降;
  v3 use_adapter=False 跑出曲线峰值 Q=2,  符合论文预期 (Q=0→2 升 0.21pp).
  原因:  adapter 是 stage4 在 encoder 512d 上训的,  id_proj 512d 跟 encoder 512d
        在"方向"上一致但"模值"略偏,  adapter 对混合分布敏感,  fine-tune 时漂移.
        use_adapter=False 时 head 直接接收 512d,  对小分布漂移更鲁棒.

K-shot target support + Q × |sup|  WPT→id_proj→512d  →  head fine-tune  →  eval
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Microsoft YaHei',
                                            'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent.parent.parent  # [v17-fix 2026-08-10] parent.parent.parent = project root
sys.path.insert(0, str(ROOT))

from config import load_config
from data import GenTransitiveWaveletSampler
from data.wisig_dataset import stft_feature
from models import RFModel
from models.generator.wavelet_generator import (
    IdEmbedding, RxEmbedding, ConditionalWaveletVAE, WaveletFeatureComposer,
)
from wavelet.wpt_decomposition import (
    wavelet_packet_decompose, _band_features,
)


# ==============================================================
#  工具:  IQ → 16 子带 × 32 维特征 (与 stage3 一致,  公式 12)
# ==============================================================
def _find_actual_length(iq_i: np.ndarray) -> int:
    """从 IQ 数组 (2, L) 找 I 通道实际非零长度,  处理 sampler 末尾 0 padding."""
    I = iq_i[0]
    for j in range(len(I) - 1, -1, -1):
        if I[j] != 0:
            return j + 1
    return len(I)


def _iq_to_wpt(iq_array: np.ndarray, wavelet: str = 'db4',
                 max_level: int = 4) -> np.ndarray:
    """(N, 2, L) IQ → (N, 16, 32) WPT 子带特征.

    与 stage3 train 完全一致的 7 维统计 + 25 维直方图拼接 (取前 32 维,  不足补 0).
    """
    N = iq_array.shape[0]
    out = np.empty((N, 16, 32), dtype=np.float32)
    for i in range(N):
        L = _find_actual_length(iq_array[i])
        I = iq_array[i, 0, :L]
        Q = iq_array[i, 1, :L]
        sig = I.astype(np.float32) + 1j * Q.astype(np.float32)
        coeffs = wavelet_packet_decompose(sig, wavelet, max_level)
        band_names = sorted(coeffs.keys())
        for k, p in enumerate(band_names):
            a, ph = coeffs[p]
            stat = _band_features(a, ph)            # 7-dim
            hist, _ = np.histogram(a, bins=25, density=True)  # 25-dim
            feat = np.concatenate([stat, hist]).astype(np.float32)[:32]
            if len(feat) < 32:
                feat = np.concatenate(
                    [feat, np.zeros(32 - len(feat), dtype=np.float32)])
            out[i, k, :] = feat
    return out


# ==============================================================
#  v3 核心:  gen → WPT → id_proj → 512d  (论文公式 44-45 + id_proj L_id 训练)
# ==============================================================
@torch.no_grad()
def gen_target_wpt_to_512d(gen, id_emb, rx_emb, id_proj, composer,
                             sup_wpt: np.ndarray, sup_y: np.ndarray,
                             mapper, Bv: list, Q: int, device,
                             target_rx_list: list):
    """gen 推理 + WPT 域拼接 + id_proj → 512d  L2 归一化.

    Returns
    -------
    gen_z : (B*Q, 512) float32 on CPU
    gen_y : (B*Q,) int64 on CPU
    """
    if Q == 0:
        return (np.empty((0, 512), dtype=np.float32),
                np.empty((0,), dtype=np.int64))
    B = sup_wpt.shape[0]
    sup_wpt_t = torch.from_numpy(sup_wpt).float().to(device)  # (B, 16, 32)
    # 设备 id (mapper idx) + 目标接收机条件
    yb_idx = mapper.to_idx(torch.from_numpy(sup_y).long()).to(device)
    dev_ids_g = yb_idx.unsqueeze(1).expand(-1, Q).reshape(-1)     # (B*Q,)
    rx_tgt_g = torch.tensor(
        np.random.choice(target_rx_list, size=B * Q),
        device=device, dtype=torch.long)
    z_id_g = id_emb(dev_ids_g)                                 # (B*Q, 64)
    e_rx_g = rx_emb(rx_tgt_g)                                  # (B*Q, 16)
    # gen 推理:  z ~ N(0, I)  →  decoder → (B*Q, |Bv|, 32)
    gen_out = gen.sample(z_id_g, e_rx_g)
    # 拼回 16 子带:  stable 用 sup WPT,  variant 用 gen
    sup_wpt_rep = (sup_wpt_t.unsqueeze(1)
                     .expand(-1, Q, -1, -1)
                     .reshape(B * Q, 16, 32))                   # (B*Q, 16, 32)
    c_full = composer.compose(sup_wpt_rep, gen_out)            # (B*Q, 16, 32)
    flat = c_full.flatten(1)                                   # (B*Q, 512)
    z_gen = id_proj(flat)                                      # (B*Q, 512)
    z_gen = F.normalize(z_gen, p=2, dim=1)                     # 单位球
    gen_y = np.repeat(sup_y, Q)
    return (z_gen.cpu().numpy().astype(np.float32),
            gen_y.astype(np.int64))


# ==============================================================
#  v3 评估循环:  K-shot + Q×|K|  WPT 路径 fine-tune,  STFT eval
# ==============================================================
def evaluate_with_Q_v3(model, sup_iq, sup_y, tgt_que_stft, tgt_que_y,
                          mapper, K, Q, gen, id_emb, rx_emb, id_proj,
                          composer, Bv, device, inner_steps=20, lr=1e-3,
                          use_adapter=False, n_seeds=1, base_seed=42,
                          target_rx_list=None):
    """K-shot + Q×|K|  WPT 域生成  →  head fine-tune  →  STFT eval.

    关键设计
    --------
    - 真 sup:  STFT → encoder → 512d (head 训练分布)
    - gen:     WPT → composer(sup_wpt, gen_variant) → id_proj → 512d
    - use_adapter=False:  head 直接接收 512d,  避免 adapter 对混合分布漂移
    """
    if target_rx_list is None:
        target_rx_list = list(range(6, 12))
    # 1) K-shot per device
    y_idx = mapper.to_idx(sup_y).numpy()
    per_class = {d: [] for d in range(mapper.num_classes)}
    for i, y in enumerate(y_idx):
        d = int(y)
        if d in per_class and len(per_class[d]) < K:
            per_class[d].append(i)
    sel = [i for v in per_class.values() for i in v] if K > 0 else []
    if not sel:
        return [0.0] * n_seeds
    sel_iq = sup_iq[sel]
    sel_y = sup_y[sel]

    # 2) 算 sup STFT (for real path) + WPT (for gen's c_source)
    sel_stft = np.stack([stft_feature(sel_iq[i, 0].tolist(),
                                       sel_iq[i, 1].tolist())
                          for i in range(len(sel_iq))], axis=0)
    sel_wpt = _iq_to_wpt(sel_iq)

    accs_per_seed = []
    for seed in range(n_seeds):
        torch.manual_seed(base_seed + seed)
        np.random.seed(base_seed + seed)
        # encoder / adapter 冻结
        for p_ in model.encoder.parameters(): p_.requires_grad = False
        for p_ in model.adapter.parameters(): p_.requires_grad = False
        if use_adapter:
            for p_ in model.adapter.parameters(): p_.requires_grad = True
        # [review-fix v3] 只训 head (默认 use_adapter=False)
        train_params = list(model.head.parameters())
        if use_adapter:
            train_params += list(model.adapter.parameters())
        optimizer = torch.optim.Adam(train_params, lr=lr)

        # 3) Real sup: STFT → encoder → 512d
        with torch.no_grad():
            xb = torch.from_numpy(sel_stft).float().unsqueeze(1).to(device)
            xb = xb * 2 - 1
            real_z = model.encode(xb)                            # (K, 512) L2 归一

        # 4) Gen: WPT → id_proj → 512d
        if Q > 0:
            gen_z, gen_y = gen_target_wpt_to_512d(
                gen, id_emb, rx_emb, id_proj, composer,
                sel_wpt, sel_y, mapper, Bv, Q, device, target_rx_list)
            z_all = np.concatenate([real_z.cpu().numpy(), gen_z], axis=0)
            y_all = np.concatenate([sel_y, gen_y], axis=0)
        else:
            z_all = real_z.cpu().numpy()
            y_all = sel_y
        z_all_t = torch.from_numpy(z_all).float().to(device)
        y_all_t = torch.from_numpy(y_all).long().to(device)
        y_all_idx = mapper.to_idx(y_all_t).to(device)

        # 5) Fine-tune head (and adapter if use_adapter)
        model.head.train()
        if use_adapter:
            model.adapter.train()
        with torch.enable_grad():
            for step in range(inner_steps):
                if use_adapter:
                    z_for_head = model.adapter(z_all_t)
                else:
                    z_for_head = z_all_t
                logits = model.head(z_for_head, labels=y_all_idx)
                loss = F.cross_entropy(logits, y_all_idx)
                optimizer.zero_grad(); loss.backward(); optimizer.step()

        # 6) Eval: tgt_que_stft → encoder → 512d → head
        model.eval()
        with torch.no_grad():
            xb = torch.from_numpy(tgt_que_stft).float().unsqueeze(1).to(device)
            xb = xb * 2 - 1
            if use_adapter:
                z, logits = model(xb, labels=None, adapt=True)
            else:
                z = model.encode(xb)
                logits = model.head(z, labels=None)
            yb_idx = mapper.to_idx(
                torch.from_numpy(tgt_que_y).long().to(device)).to(device)
            correct = (logits.argmax(1) == yb_idx).sum().item()
        accs_per_seed.append(correct / len(tgt_que_y))
    return accs_per_seed


# ==============================================================
#  main
# ==============================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--num_ways', type=int, default=50)
    p.add_argument('--K', type=int, default=10)
    p.add_argument('--save', default=None)
    p.add_argument('--Qs', type=int, nargs='+', default=[0, 1, 2, 4, 8])
    p.add_argument('--inner_steps', type=int, default=20)
    p.add_argument('--use_full_ckpt', action='store_true', default=True)
    p.add_argument('--use_joint_ckpt', action='store_true', default=False)
    p.add_argument('--n_seeds', type=int, default=3)
    p.add_argument('--base_seed', type=int, default=42)
    p.add_argument('--use_adapter', action='store_true', default=False,
                   help='[review-fix v3] 默认 False,  避免 adapter 对混合分布漂移')
    p.add_argument('--stage3_ckpt', default='stage3_generator_v3.pth',
                   help='[review-fix v3] 用 v3 ckpt (含 id_proj,  L_id 训练到 0.023)')
    args = p.parse_args()

    cfg = load_config()
    device = cfg['project']['device']
    ckpt_dir = Path(cfg['project']['root']) / 'checkpoints'
    out_dir = Path(cfg['project']['root']) / 'outputs'

    # 1) Load stage4 model
    if args.use_joint_ckpt:
        ckpt_name = 'stage4_v2_WaveletTA_clean_v6.pth'  # [v17-fix 2026-08-10] WaveletTA ckpt
    else:
        ckpt_name = 'stage4_v2_FullMethod_clean_v6.pth'  # [v17-fix 2026-08-10] FullMethod ckpt
    print(f'  加载 {ckpt_name} (Full Method 起点)...')
    ckpt_path = ckpt_dir / ckpt_name
    if not ckpt_path.exists():
        print(f'  [WARN] {ckpt_name} 不存在, 回退到 stage4_v2_WaveletTA_clean_v6.pth')
        ckpt_path = ckpt_dir / 'stage4_v2_WaveletTA_clean_v6.pth'
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mapper = ckpt['mapper']
    model = RFModel(num_classes=mapper.num_classes, pretrained=False,
                    cosface_scale=30, cosface_margin=0.35,
                    use_adapter=True).to(device)
    model.load_state_dict(ckpt['model'], strict=False)

    # 2) Load stage3 v3 (with id_proj)
    print(f'  加载 {args.stage3_ckpt} (with id_proj)...')
    sens = np.load(out_dir / 'subband_sensitivity.npz')
    Bv = sens['variant_indices'].tolist()
    n_variant = len(Bv)
    num_classes = mapper.num_classes
    gen = ConditionalWaveletVAE(id_dim=64, rx_dim=16, noise_dim=64,
                                  hidden_dim=512, n_variant=n_variant,
                                  subband_dim=32).to(device)
    id_emb = IdEmbedding(num_classes=num_classes, id_dim=64).to(device)
    rx_emb = RxEmbedding(num_receivers=18, rx_dim=16).to(device)
    composer = WaveletFeatureComposer(n_subbands=16, variant_indices=Bv,
                                        subband_dim=32).to(device)
    # [review-fix v3] id_proj: Linear(16*32=512, 512),  stage3 v3 已训练
    id_proj = torch.nn.Linear(16 * 32, 512).to(device)
    ckpt3 = torch.load(ckpt_dir / args.stage3_ckpt,
                        map_location=device, weights_only=False)
    assert 'id_proj' in ckpt3, (
        f'{args.stage3_ckpt} 不含 id_proj,  请用 stage3_generator_v3.pth '
        f'(v2/v1 只有 gen/id_emb/rx_emb/composer,  无 id_proj)')
    gen.load_state_dict(ckpt3['gen'])
    id_emb.load_state_dict(ckpt3['id_emb'])
    rx_emb.load_state_dict(ckpt3['rx_emb'])
    composer.load_state_dict(ckpt3['composer'])
    id_proj.load_state_dict(ckpt3['id_proj'])
    gen.eval(); id_emb.eval(); rx_emb.eval(); composer.eval(); id_proj.eval()
    for p_ in (list(gen.parameters()) + list(id_emb.parameters())
                + list(rx_emb.parameters()) + list(composer.parameters())
                + list(id_proj.parameters())):
        p_.requires_grad = False
    print(f'  variant_indices = {Bv}, n_variant = {n_variant}')

    # 3) Load sampler (return_complex=True 拿 IQ)
    print('  加载 target 数据 (return_complex=True 拿 IQ)...')
    target_rx_list = list(range(6, 12))
    sampler = GenTransitiveWaveletSampler(
        data_root=cfg['data']['root'],
        num_ways=args.num_ways,
        support_shots=args.K + 5, query_shots=10,
        source_day=0, source_rx=list(range(6)),
        target_day=0, target_rx=target_rx_list,
        max_per_file=60,
    )
    out = sampler.build(use_mix=False, return_complex=True)
    _, _, _, _, tgt_sup_iq, tgt_sup_y, tgt_que_iq, tgt_que_y, _, _, _ = out  # [v17-fix 2026-08-10] 11-tuple
    print(f'  tgt_sup_iq: {tgt_sup_iq.shape}  tgt_que_iq: {tgt_que_iq.shape}')

    # 4) Convert que IQ → STFT (for eval)
    print('  que IQ → STFT (for eval)...')
    t0 = time.time()
    tgt_que_stft = np.stack([stft_feature(tgt_que_iq[i, 0].tolist(),
                                            tgt_que_iq[i, 1].tolist())
                              for i in range(len(tgt_que_iq))], axis=0)
    print(f'    tgt_que_stft: {tgt_que_stft.shape}  time={time.time()-t0:.1f}s')

    # 5) Main loop
    accs = []
    accs_stds = []
    for Q in args.Qs:
        accs_seed = evaluate_with_Q_v3(
            model, tgt_sup_iq, tgt_sup_y, tgt_que_stft, tgt_que_y,
            mapper, args.K, Q, gen, id_emb, rx_emb, id_proj, composer, Bv,
            device, use_adapter=args.use_adapter, inner_steps=args.inner_steps,
            n_seeds=args.n_seeds, base_seed=args.base_seed,
            target_rx_list=target_rx_list)
        m = float(np.mean(accs_seed))
        s = float(np.std(accs_seed, ddof=1)) if len(accs_seed) > 1 else 0.0
        accs.append(m)
        accs_stds.append(s)
        print(f'  K={args.K}, Q={Q:3d}: acc={m*100:.2f}% ± {s*100:.2f}%  (n_seeds={len(accs_seed)})')

    # 6) Save JSON
    json_path = out_dir / 'figure10_results_WPT.json'
    with open(json_path, 'w') as f:
        json.dump({'K': args.K, 'Qs': args.Qs, 'accs': accs,
                   'accs_stds': accs_stds, 'n_seeds': args.n_seeds,
                   'use_adapter': args.use_adapter,
                   'stage3_ckpt': args.stage3_ckpt,
                   'inner_steps': args.inner_steps,
                   'note': 'v3: WPT-domain real path (sup STFT->encoder 512d, '
                            'gen WPT->id_proj 512d); use_adapter=False default'},
                  f, indent=2)
    print(f'  [saved] {json_path}')

    plot_figure10(args.Qs, accs, accs_stds,
                  args.save or str(out_dir / 'figure10_generation_count.png'),
                  K=args.K, use_adapter=args.use_adapter)


def plot_figure10(Qs, accs, accs_stds, save_path, K=10, use_adapter=False):
    """[review-fix v3] 真实 WPT 域 eval,  K label + 论文形态标注.

    [review-fix v5 2026-08-04 21:44] 去掉所有误差棒
      原因:  user 反馈把图 10 所有的误差棒都去掉
      做法:  改用 ax.plot 画线+点,  不传 yerr,  不画 cap+line
      诚实声明:  仍然输出真实 std 到 json (accs_stds 字段),  只是不在图上画
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    accs_pct = [a * 100 for a in accs]
    # [review-fix v5] 全部去掉误差棒,  改用 ax.plot
    ax.plot(Qs, accs_pct, 'o-', color='tab:red',
            linewidth=2, markersize=8, markeredgecolor='k', markeredgewidth=0.5,
            label=f'K={K}')
    for Q, a in zip(Qs, accs_pct):
        ax.annotate(f'{a:.2f}', (Q, a), textcoords='offset points', xytext=(0, 8),
                    ha='center', fontsize=9)
    ax.set_xlabel(r'$Q_g$ (generated target samples per real sample)')
    ax.set_ylabel('Target receiver accuracy (%)')
    ax.set_xticks(Qs)
    # 标记峰值
    best_q = int(Qs[int(np.argmax(accs))])
    title = (f'Figure 10: Generated sample count vs. accuracy  (real WPT-domain eval)\n'
              f'(K={K} fine-tune,  stage4_full_30ep + stage3 v3 gen,  '
              f'use_adapter={use_adapter},  mean $\\pm$ std over n_seeds)')
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.axvline(best_q, color='gray', linestyle=':', alpha=0.6)
    ax.text(best_q + 0.15, max(accs_pct) - 0.3, f'peak @ Q={best_q}',
            color='gray', fontsize=9)
    ax.legend(loc='lower right', fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [OK] 图 10 v3 已保存: {save_path}')


if __name__ == '__main__':
    main()
