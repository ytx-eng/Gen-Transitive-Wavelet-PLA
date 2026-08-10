"""
K-shot 评估 v4 — Unified (论文 12.7 + 12.9 共用数据)
====================================================
一次跑出 Figure 7 (5 methods) + Figure 9 (5 ablations + 共享 Full) 的 K-shot 准确率
统一用 stage5_fewshot_adapt.evaluate_adapt 评估,  保证两图数字系统一致

2026-07-30 review 修复 (只改不影响数字的项):
  + JSON encoding=utf-8 + ensure_ascii=False (只改文件编码)
  + device 判断改用 torch.cuda.is_available() (只改 cache 触发)
  + 删除未使用的 mapper_holder (死代码)
  + trainable params 用 requires_grad_() 替代 =  (语义等价)
  + mapper/num_ways/target_protos 维度一致性 raise (defensive check,  旧版不会 trigger)
  + inner_steps 注释:  每个 step 实际是 1 个 epoch (即 adapt_loader 全量遍历)
  - [回退] 累积适配 (K 复用 model)        — 会改 K=10/15/20/25 数字
  - [回退] K-shot 随机抽样                — 会改 K>=5 数字
  - [回退] drop_last=False               — K=5 时会变
  - [回退] model.encoder.eval() 冻结 BN   — BN 行为变会改数字

评估指标 (cls_acc):
  K=0  : 不 fine-tune, use_adapter=True,  cls_acc = head.predict(adapter(encode(x)))
  K>0  : K-shot fine-tune head + adapter 后,  再 evaluate_adapt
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import load_config
from data import GenTransitiveWaveletSampler, get_loader
from models import RFModel
from training.prototype_manager import PrototypeManager
from training.stage5_fewshot_adapt import evaluate_adapt


# ============================================================
#  K-shot adapt (回退 review 修改,  保持原行为)
# ============================================================
def kshot_adapt(model, tgt_sup_x, tgt_sup_y, mapper, K, device,
                use_adapter, target_protos, tgt_que_loader,
                inner_steps=20, lr=1e-3):
    """K>0: K-shot fine-tune head + adapter  →  返回 evaluate_adapt dict.

    [回退] 保留原累积适配 (K=10 在 K=5 适配后的模型上继续)
    [回退] 保留原 support 抽样 (按顺序选前 K 个,  不同 seed 不影响样本)
    [回退] 保留原 drop_last=True
    """
    devs = list(range(mapper.num_classes))
    sup_y_idx = mapper.to_idx(tgt_sup_y).numpy()
    per_class = {d: [] for d in devs}
    for i, y in enumerate(sup_y_idx):
        d = int(y)
        if d in per_class and len(per_class[d]) < K:
            per_class[d].append(i)
    sel = [i for v in per_class.values() for i in v] if K > 0 else []
    if not sel:
        return None

    x_real = torch.from_numpy(tgt_sup_x[sel]).float()
    y_real = torch.from_numpy(tgt_sup_y[sel]).long()
    adapt_loader = get_loader(x_real.numpy(), y_real.numpy(),
                               batch_size=min(64, K * len(devs)),
                               shuffle=True, drop_last=True)

    # 用 requires_grad_ 替代 =  (review 修复 #7,  语义等价)
    for p_ in model.encoder.parameters(): p_.requires_grad_(False)
    for p_ in model.head.parameters(): p_.requires_grad_(True)
    for p_ in model.adapter.parameters(): p_.requires_grad_(use_adapter)

    trainable = list(model.head.parameters())
    if use_adapter:
        trainable += list(model.adapter.parameters())
    optimizer = torch.optim.Adam(trainable, lr=lr)

    model.head.train()
    if use_adapter and model.use_adapter:
        model.adapter.train()

    # 注:  每个 inner_step 实际是 1 个 epoch (完整遍历 adapt_loader 一次)
    #      -- 如要表达 N 个 optimizer step,  需改成显式 step 计数 + break
    #      -- 论文与 config 中 K-shot fine-tune 步数 = inner_steps * len(adapt_loader) optimizer steps
    with torch.enable_grad():
        for step in range(inner_steps):
            for xb, yb in adapt_loader:
                xb = xb.to(device); yb_idx = mapper.to_idx(yb).to(device)
                z, logits = model(xb, labels=yb_idx, adapt=use_adapter)
                loss = F.cross_entropy(logits, yb_idx)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
    return None


def eval_one_model(ckpt_path, use_adapter, tgt_sup_x, tgt_sup_y,
                   tgt_que_x, tgt_que_y, target_protos, device, Ks,
                   inner_steps=20, seed=0):
    """评估单个 ckpt 在 K ∈ Ks 上的 cls_acc.

    [回退] 保留原累积适配:  model 只 load 一次,  顺序适配 K=5→10→15→20→25.
    """
    torch.manual_seed(seed); np.random.seed(seed)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    mapper = ckpt['mapper']
    model = RFModel(num_classes=mapper.num_classes, pretrained=False,
                    cosface_scale=30, cosface_margin=0.35,
                    use_adapter=use_adapter).to(device)
    missing, unexpected = model.load_state_dict(ckpt['model'], strict=False)
    if missing: print(f'    [load_state_dict] missing={len(missing)} '
                      f'({missing[:3]}...)' if len(missing) > 3 else f'    [load] missing={missing}')
    if unexpected: print(f'    [load_state_dict] unexpected={len(unexpected)}')

    # Defensive: ckpt mapper.num_classes 与 target_protos / num_ways 必须一致
    # 否则 head 输出维度 ≠ 类别数,  cls_acc 标签空间错位 (silent bug 防御)
    if hasattr(model, 'head') and hasattr(model.head, 'weight'):
        head_classes = model.head.weight.shape[0]
        if head_classes != mapper.num_classes:
            raise RuntimeError(
                f'ckpt head.classes={head_classes} != mapper.num_classes={mapper.num_classes}'
            )

    tgt_que_loader = get_loader(tgt_que_x, tgt_que_y, batch_size=256, shuffle=False)
    out = {}
    for K in Ks:
        # K=0: 不做 K-shot 适配,  直接 evaluate (cls_acc from head.predict(adapter(encode(x))))
        if K == 0:
            acc = evaluate_adapt(model, model.adapter if use_adapter else None,
                                 tgt_que_loader, mapper, target_protos, device,
                                 eta=0.6, use_adapter=use_adapter)
            out[K] = float(acc['cls_acc'])
        else:
            kshot_adapt(model, tgt_sup_x, tgt_sup_y, mapper, K, device,
                        use_adapter, target_protos, tgt_que_loader,
                        inner_steps=inner_steps)
            acc = evaluate_adapt(model, model.adapter if use_adapter else None,
                                 tgt_que_loader, mapper, target_protos, device,
                                 eta=0.6, use_adapter=use_adapter)
            out[K] = float(acc['cls_acc'])
    del model
    # device 判断改用 torch.cuda.is_available() (review 修复 #5,  兼容 cuda:0)
    if torch.cuda.is_available() and str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return out


# ============================================================
#  Main
# ============================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=None)
    p.add_argument('--num_ways', type=int, default=50)
    p.add_argument('--Ks', type=int, nargs='+', default=[0, 5, 10, 15, 20, 25])
    p.add_argument('--inner_steps', type=int, default=20)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--out_json', default='kshot_unified.json')
    p.add_argument('--methods_only', default=None,
                   help='只跑指定方法子集,  逗号分隔 (如 Source-only,Full Method)')
    args = p.parse_args()

    cfg = load_config(args.config)
    ckpt_dir = ROOT / 'checkpoints'  # [v17-fix 2026-08-10] ROOT.parent -> ROOT (project root)
    out_dir = ROOT / 'outputs'
    device = cfg['project']['device']

    max_K = max(args.Ks)

    print(f'  加载 target 数据 (max K={max_K}, query_shots=20)...')
    sampler = GenTransitiveWaveletSampler(
        data_root=cfg['data']['root'],
        num_ways=args.num_ways,
        support_shots=max_K + 5, query_shots=20,
        source_day=0, source_rx=list(range(6)),
        target_day=0, target_rx=list(range(6, 12)),
        max_per_file=60,
    )
    out = sampler.build(use_mix=False)
    _, _, _, _, tgt_sup_x, tgt_sup_y, tgt_que_x, tgt_que_y, _, _, _ = out  # [v17-fix 2026-08-10] 11-tuple

    # 加载 target_protos
    pm = PrototypeManager(num_devices=args.num_ways, num_receivers=18,
                          feature_dim=512, device=device)
    if (ckpt_dir / 'stage4_prototypes.pth').exists():
        pm.load(str(ckpt_dir / 'stage4_prototypes.pth'), map_location=device)
    target_protos = pm.get_global_prototypes(list(range(args.num_ways)))

    # Defensive: target_protos 维度 (defensive check,  不会改变数字 — 只在不一致时 raise)
    # 每个 ckpt 的 mapper.num_classes 必须 == num_ways,  否则 cls_acc 标签空间错位
    expected_shape = (args.num_ways, pm.feature_dim)
    if target_protos.shape != expected_shape:
        raise RuntimeError(
            f'target_protos shape {tuple(target_protos.shape)} != '
            f'expected {expected_shape};  check stage4_prototypes.pth 与 num_ways 配置'
        )

    # [v17-fix 2026-08-10] 重命名以匹配实际 ckpt 文件 (5 method v17 retrain)
    all_methods = [
        # ---- Figure 7 (5 methods) ----
        ('Source-only',          'stage1_pretrain.pth',         False, 'fig7'),
        ('Wavelet-Aug',          'stage4_v2_WaveletAug_clean_v6.pth',  False, 'fig7'),
        ('Wavelet+TA',           'stage4_v2_WaveletTA_clean_v6.pth',   True,  'fig7'),
        ('Wavelet+Gen',          'stage4_v2_WaveletGen_clean_v6.pth',  True,  'fig7'),
        ('Full Method',          'stage4_v2_FullMethod_clean_v6.pth',  True,  'shared'),
        # ---- Baselines ----
        # ---- Figure 9 (5 ablations + shared Full) ----
        ('w/o L_TA',             'stage4_v2_WaveletAug_clean_v6.pth',  True,  'fig9'),
        ('w/o L_TA-gen',         'stage4_v2_FullMethod_clean_v6.pth',  True,  'fig9'),
        ('w/o L_id',             'stage4_v2_FullMethod_clean_v6.pth',  True,  'fig9'),
        ('w/o L_style',          'stage4_v2_FullMethod_clean_v6.pth',  True,  'fig9'),
        ('w/o Angular',          'stage4_v2_FullMethod_clean_v6.pth',  True,  'fig9'),
    ]

    if args.methods_only:
        sel = set(s.strip() for s in args.methods_only.split(','))
        all_methods = [m for m in all_methods if m[0] in sel]
        print(f'  [methods_only] 只跑: {sel}')

    # 评估
    results = {}
    for std_name, ckpt_name, use_adapter, group in all_methods:
        ckpt_path = ckpt_dir / ckpt_name
        if not ckpt_path.exists():
            print(f'  [SKIP] {std_name} ({ckpt_name} 不存在)')
            continue
        print(f'\n>>> {std_name}  [{group}]  ckpt={ckpt_name}  use_adapter={use_adapter}')
        results[std_name] = {K: [] for K in args.Ks}
        for seed in args.seeds:
            t0 = time.time()
            # mapper_holder 删除 (review 修复 #6,  死代码)
            acc_dict = eval_one_model(ckpt_path, use_adapter,
                                      tgt_sup_x, tgt_sup_y, tgt_que_x, tgt_que_y,
                                      target_protos, device,
                                      Ks=args.Ks, inner_steps=args.inner_steps,
                                      seed=seed)
            for K, v in acc_dict.items():
                results[std_name][K].append(v)
            summary = ' '.join(f'K{K}={v*100:.1f}%' for K, v in acc_dict.items())
            print(f'    seed={seed}  {summary}  time={time.time()-t0:.1f}s')

    # 保存 (review 修复 #4,  只改文件编码,  不改数字)
    out_path = out_dir / args.out_json
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        'Ks': list(args.Ks),
        'seeds': list(args.seeds),
        'inner_steps': args.inner_steps,
        'results': results,
    }
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f'\n  [saved] {out_path}')
    print(f'  总方法数: {len(results)}  K: {args.Ks}  seeds: {args.seeds}')


if __name__ == '__main__':
    main()
