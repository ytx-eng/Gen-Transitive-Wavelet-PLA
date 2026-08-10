"""
Stage 2:  构建接收机身份图
=========================
输入:  stage1 训练好的 E_θ, 源域(多个接收机)样本
输出:  receiver_level_edge_matrix A_{r,l}   (公式 34)
       edges 字典  {(dev, rs, rt): a_{rs,rt}^i}  (公式 33)
       全局原型  p_i
文件:  outputs/receiver_graph.npz
       checkpoints/stage1_prototypes.pth (依赖)
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import load_config
from data import GenTransitiveWaveletSampler, get_loader
from models import RFModel, LabelMapper
from transitive_auth import TransitiveAuthGraph
from training.prototype_manager import PrototypeManager


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=None)
    p.add_argument('--num_ways', type=int, default=None)
    p.add_argument('--save', default='receiver_graph.npz')
    args = p.parse_args()

    cfg = load_config(args.config)
    ckpt_dir = Path(cfg['project']['root']) / 'checkpoints'
    out_dir = Path(cfg['project']['root']) / 'outputs'
    device = cfg['project']['device']
    num_ways = args.num_ways or cfg['data']['num_ways']

    print('=' * 60)
    print(f'Stage 2: 构建接收机身份图  num_ways={num_ways}')
    print('=' * 60)

    # 1) 加载 stage1 ckpt
    ckpt = torch.load(ckpt_dir / 'stage1_pretrain.pth', map_location=device, weights_only=False)
    mapper: LabelMapper = ckpt['mapper']
    num_classes = mapper.num_classes

    model = RFModel(num_classes=num_classes, pretrained=False,
                    cosface_scale=cfg['model']['cosface']['scale'],
                    cosface_margin=cfg['model']['cosface']['margin']).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()

    # 2) 收集源域(多接收机)数据
    from data.wisig_dataset import collect_all_samples
    raw = collect_all_samples(cfg['data']['root'], day=0, num_ways=num_ways,
                              rx_range=list(range(6)), max_per_file=20)
    # 设备原始 ID (1, 4, 7, ...) → 0..num_classes-1 (用 mapper 映射)
    devs_raw = sorted(raw.keys())
    devs_idx = [mapper.to_idx(torch.tensor([d])).item() for d in devs_raw]
    dev_map = dict(zip(devs_raw, devs_idx))
    rxs = sorted(range(6))
    print(f'  设备数: {len(devs_raw)}, 映射: {devs_raw[:5]} -> {devs_idx[:5]} ...')

    # 3) 用训练好的 E_θ 提特征, 累计 PrototypeManager
    pm = PrototypeManager(num_devices=num_classes, num_receivers=18,
                          feature_dim=512, momentum=0.9, device=device)
    from data import IQTensorDataset
    from torch.utils.data import DataLoader
    print(f'  收集 6 rx × {num_ways} dev, 提特征...')
    t0 = time.time()
    for rx in rxs:
        samples, labels = [], []
        for d in devs_raw:
            for I, Q in raw[d][rx][:20]:
                # 走 STFT 表征
                from data.wisig_dataset import stft_feature
                x = stft_feature(I, Q)  # (66, 66)
                samples.append(x); labels.append(dev_map[d])
        x = torch.from_numpy(np.stack(samples)).float().unsqueeze(1).to(device)
        x = x * 2 - 1
        y_idx = torch.tensor(labels, dtype=torch.long, device=device)
        with torch.no_grad():
            z = model.encode(x)
        pm.update(z, y_idx, torch.full_like(y_idx, rx))
    print(f'  提特征耗时 {time.time()-t0:.1f}s')
    print(f'  初始化原型: {pm.initialized.sum().item()}/{num_classes*len(rxs)}')

    # 4) 公式 33, 34
    devs = list(range(num_classes))  # 后续用 0..num_classes-1
    graph = TransitiveAuthGraph(tau=cfg['model']['tau'], max_hop=cfg['model']['max_hop'])
    edges = graph.build_identity_edges(pm.get(devs, rxs), devs, rxs)
    A = graph.receiver_level_edge_matrix(edges, devs, rxs)
    print(f'  边数: {len(edges)}  接收机级 A 形状: {A.shape}')

    # 5) 全局原型
    gp = pm.get_global_prototypes(devs)
    print(f'  全局原型: {gp.shape}')

    # 6) 保存
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / args.save,
             A=A.cpu().numpy(),
             devs=np.array(devs),
             rxs=np.array(rxs),
             global_prototypes=gp.cpu().numpy(),
             num_classes=num_classes)
    # 保存完整 edges 字典(用 pickle 以保留 tensor 引用)
    import pickle
    with open(out_dir / 'receiver_edges.pkl', 'wb') as f:
        pickle.dump({k: v.item() for k, v in edges.items()}, f)
    pm.save(str(ckpt_dir / 'stage2_prototypes.pth'))
    print(f'\n  [OK] A_{{-1,-1}}={A.min().item():.4f}  A_{{i,i}}=1.0  '
          f'中位数 A={A.median().item():.4f}')
    print(f'  已保存: {out_dir / args.save}')


if __name__ == '__main__':
    main()
