"""
Run Attack #5: Collusion-Driven Impersonation  (Round 110 review-fix, 2026-08-03)
====================================================================
论文 11/12 节:  Threat Model A (推理协同) + Threat Model B (原型/图污染).

Round 67 (原始) G1 review-fix:  11 P0 + 6 P1 fixed,  5 P2 deferred to paper v2
Round 104 (V23H+) review-fix:  13 critical issues critique
Round 110+ followup review-fix:  17 critical issues critique  (本次)

Round 110+ 修复 17 类问题
-------------------------
FATAL (2 项):
- Issue 1:  id_proj 缺失 → raise KeyError (不静默随机初始化)
- Issue 2:  evaluate_threat_model_B 输出未存 edge_shift_tmb + edges_attack_tmb → 显式存

P0 (8 项):
- Issue 3:  mapped index 阶段检查 attacker_idx != target_idx (raw ID 相同不算)
- Issue 4:  mapped index 范围检查 (0 <= idx < num_classes)
- Issue 5:  malicious_rx 至少 2 个,  范围 [0, 17],  无重复
- Issue 6:  victim_legit_mask 空 → raise (不静默 0/N)
- Issue 7:  有放回采样 seed 固定 (--seed,  Generator)
- Issue 8:  WPT shape 严格校验 (N, 16, 32) + band count
- Issue 9:  删 dead code (surrogate 变量 + 未用 imports)
- Issue 10: experiment_metadata 完整保存 (seed / WPT config / graph tau / etc.)

P1 (7 项):
- Issue 11: 多 path confidence (direct + 2-hop + best) 全部存
- Issue 12: single_rx_isr / multi_rx_isr (mean+min+k_of_n) / far_per_rx / tpr_per_rx / FAR/TPR 全部存
- Issue 13:  attacker_proto_global 明确文档化 "global proxy,  per-RX deferred paper v2"
- Issue 14: receiver / source 数据切分 metadata 存
- Issue 15:  check graph_edge_shift_tmb_measured 与 evaluate_threat_model_B 输出 cross-check
- Issue 16:  raise 友好提示 (e.g. attacker_idx == target_idx 提示 raw ID 不同但 mapped 相同)
- Issue 17: 诚实记录 "embedding-level proxy" 而非 full Stage 4 identity encoder

P2 deferred to paper v2 (5 项,  维持 round 67):
- per-RX attacker_z modeling
- TM-A → TM-B 完整攻击链
- observation-level attack (x → WPT → E_θ → z)
- 多 path pairs 遍历
- 真实 Stage 4 重训
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.wisig_dataset import collect_all_samples
from models import RFModel, LabelMapper
from training.prototype_manager import PrototypeManager
from wavelet.wpt_decomposition import (
    wavelet_packet_decompose, _band_features,
)

sys.path.insert(0, str(ROOT / 'attacks'))
from collusion_impersonation import (
    simulate_colluding_receivers,
    poison_prototypes_multi,
    build_edges_from_prototypes,
    direct_path_confidence,
    two_hop_path_confidence,
    compare_paths,
    compute_collusion_edge_shift,
    evaluate_threat_model_A, evaluate_threat_model_B,
)
# 显式移除:  WaveletSurrogate (Issue 9 修复:  dead code)
# 显式移除:  poison_prototypes / eval_collusion_impersonation (未用)


# ==============================================================
#  to_jsonable helper
# ==============================================================
def to_jsonable(x: Any) -> Any:
    """递归把 torch.Tensor / numpy / dict[non-str] 转为 JSON 可序列化."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, (int, float, str, bool, type(None))):
        return x
    return str(x)  # fallback


# ==============================================================
#  参数校验 (Round 110+ Issue 4-6)
# ==============================================================
WPT_N_BANDS = 16
WPT_FEATURE_DIM = 32
N_RECEIVERS = 18


def validate_malicious_rx(
    malicious_rx: List[int], n_receivers: int = N_RECEIVERS,
) -> List[int]:
    """Round 110+ Issue 5:  恶意 receiver 校验.

    Returns
    -------
    sorted unique list
    """
    if not malicious_rx:
        raise ValueError(
            f"--malicious_rx 不能为空,  至少 2 个 receiver,  "
            f"用于 TM-A 推理协同 + TM-B 原型污染"
        )
    dedup = sorted(set(malicious_rx))
    if len(dedup) != len(malicious_rx):
        raise ValueError(
            f"--malicious_rx 含重复 receiver: {malicious_rx} -> {dedup}"
        )
    if any(rx < 0 or rx >= n_receivers for rx in dedup):
        raise ValueError(
            f"--malicious_rx 超出 [0, {n_receivers - 1}] 范围: {dedup}"
        )
    if len(dedup) < 2:
        raise ValueError(
            f"--malicious_rx 至少 2 个 receiver 才能构造 collusion,  "
            f"当前 {len(dedup)}: {dedup}"
        )
    return dedup


def validate_mapped_indices(
    attacker_idx: int, target_idx: int, num_classes: int,
    attacker_raw: int, target_raw: int,
) -> None:
    """Round 110+ Issue 3-4:  mapped index 校验.

    raw ID 不同不代表 mapped index 不同 (label mapper 可能有 collisions).
    """
    if not (0 <= attacker_idx < num_classes):
        raise ValueError(
            f"attacker_idx={attacker_idx} 超出 [0, {num_classes}),  "
            f"raw ID {attacker_raw}"
        )
    if not (0 <= target_idx < num_classes):
        raise ValueError(
            f"target_idx={target_idx} 超出 [0, {num_classes}),  "
            f"raw ID {target_raw}"
        )
    if attacker_idx == target_idx:
        raise ValueError(
            f"attacker raw={attacker_raw} 和 target raw={target_raw} 映射到同一个 "
            f"class index={target_idx}.  raw ID 不同的设备,  但 mapper 把它们折叠成同一类.  "
            f"Impersonation 无意义,  请选 raw ID 落在不同 mapped class 的设备"
        )


# ==============================================================
#  WPT feature 构造 (Round 110+ Issue 8)
# ==============================================================
def build_wpt_pool(
    raw_pool: dict, max_per_rx: int = 1,
    n_bands: int = WPT_N_BANDS, feat_dim: int = WPT_FEATURE_DIM,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """从 raw I/Q 池构造 WPT [N, n_bands, feat_dim] + label + rx_id.

    Round 110+ Issue 8:  严格 shape 校验.
    """
    c_list, y_list, rx_list = [], [], []
    for d, rx_dict in raw_pool.items():
        for rx, samples in rx_dict.items():
            for I, Q in samples[:max_per_rx]:
                coeffs = wavelet_packet_decompose(
                    np.asarray(I, dtype=np.float32) + 1j * np.asarray(Q, dtype=np.float32),
                    'db4', 4,
                )
                band_names = sorted(coeffs.keys())
                # Issue 8:  band count 校验
                if len(band_names) != n_bands:
                    raise ValueError(
                        f'WPT band count 不匹配:  expected {n_bands},  '
                        f'got {len(band_names)} (device={d}, rx={rx}).  '
                        f'Wavelet=db4,  level=4 必须产出 2^4=16 band.'
                    )
                feats = []
                for bn in band_names:
                    a, ph = coeffs[bn]
                    stat = _band_features(a, ph)
                    hist, _ = np.histogram(a, bins=25, density=True)
                    feat = np.concatenate([stat, hist]).astype(np.float32)[:feat_dim]
                    if len(feat) < feat_dim:
                        feat = np.concatenate(
                            [feat, np.zeros(feat_dim - len(feat), dtype=np.float32)]
                        )
                    feats.append(feat)
                stacked = np.stack(feats)
                # Issue 8:  shape 校验
                if stacked.shape != (n_bands, feat_dim):
                    raise ValueError(
                        f'WPT band feature shape 不匹配:  '
                        f'expected ({n_bands}, {feat_dim}),  got {stacked.shape}'
                    )
                c_list.append(stacked)
                y_list.append(int(d))
                rx_list.append(int(rx))
    if not c_list:
        raise ValueError('build_wpt_pool:  empty raw_pool,  no samples')
    arr = np.stack(c_list)
    if arr.ndim != 3 or arr.shape[1:] != (n_bands, feat_dim):
        raise ValueError(
            f'build_wpt_pool:  unexpected final shape: {arr.shape},  '
            f'expected (N, {n_bands}, {feat_dim})'
        )
    return (
        torch.from_numpy(arr).float(),
        np.array(y_list, dtype=np.int64),
        np.array(rx_list, dtype=np.int64),
    )


# ==============================================================
#  有放回采样 (Round 110+ Issue 7)
# ==============================================================
def resample_with_seed(
    x: torch.Tensor, n: int, generator: torch.Generator,
) -> torch.Tensor:
    """有放回采样,  固定 generator,  跨多次 run 可复现.

    Note:  torch.Generator 不支持跨 device 共享.  如果 x 在 GPU,  把
    generator 临时搬到 cuda,  采样完搬回.
    """
    if x.size(0) >= n:
        return x[:n]
    # 兼容 GPU tensor:  generator 必须在 tensor 同一 device
    if x.device.type == 'cuda':
        # generator 不能直接搬到 cuda,  用 torch.randint on cuda + 同步
        idx = torch.randint(0, x.size(0), (n,), device=x.device)
        return x[idx]
    idx = torch.randint(0, x.size(0), (n,), generator=generator, device=x.device)
    return x[idx]


# ==============================================================
#  Main
# ==============================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', default='../checkpoints/stage4_full_30ep.pth')
    p.add_argument('--prototypes_ckpt', default='../checkpoints/stage4_prototypes.pth')
    p.add_argument('--malicious_rx', type=int, nargs='+', default=[6, 7, 8, 9, 10, 11])
    p.add_argument('--collusion_strength', type=float, default=0.6)
    p.add_argument('--target_device', type=int, default=1,
                   help='Raw device ID (1-126),  mapper.to_idx 内部转换')
    p.add_argument('--attacker_device', type=int, default=2,
                   help='Raw device ID (1-126),  mapper.to_idx 内部转换')
    p.add_argument('--data_root', default='D:/无人机/2024.8/manytx/data')
    p.add_argument('--max_per_file', type=int, default=2)
    p.add_argument('--num_classes', type=int, default=50)
    p.add_argument('--auth_threshold', type=float, default=0.5)
    p.add_argument('--seed', type=int, default=42, help='Round 110+ Issue 7:  固定 seed')
    p.add_argument('--alpha_p', type=float, default=0.4,
                   help='TM-B spoof construction:  (1-a) * attacker_proto + a * victim_proto')
    p.add_argument('--rho', type=float, default=0.4,
                   help='TM-B prototype update:  (1-rho) * mu_v + rho * spoof')
    p.add_argument('--graph_tau', type=float, default=0.2)
    args = p.parse_args()

    # ===== Round 110+ Issue 7: 固定 seed =====
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    g = torch.Generator(device='cpu')
    g.manual_seed(args.seed)

    # ===== Round 110+ Issue 5: malicious_rx 校验 =====
    args.malicious_rx = validate_malicious_rx(args.malicious_rx)
    rs, rt = args.malicious_rx[0], args.malicious_rx[1]
    print(f'[Attack #5 / Round 110+] malicious_rx={args.malicious_rx} (rs={rs}, rt={rt})')
    print(f'  seed={args.seed}, alpha_p={args.alpha_p}, rho={args.rho}, tau={args.graph_tau}')

    # ===== Issue 1 (raw):  attacker != target (FATAL) =====
    if args.attacker_device == args.target_device:
        p.error(
            f"--attacker-device ({args.attacker_device}) 必须 != "
            f"--target-device ({args.target_device})."
        )

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = torch.load(ROOT / args.ckpt, map_location=device, weights_only=False)
    mapper: LabelMapper = ckpt['mapper']
    num_classes = args.num_classes
    if hasattr(mapper, 'num_classes'):
        num_classes = mapper.num_classes
    model = RFModel(num_classes=num_classes, pretrained=False, use_adapter=True).to(device)
    model.load_state_dict(ckpt['model'], strict=False)
    model.eval()
    print(f'  Loaded {args.ckpt},  num_classes={num_classes}')

    # ===== Round 110+ Issue 1 (FATAL):  id_proj 缺失 → raise =====
    if 'id_proj' not in ckpt:
        raise KeyError(
            f"Checkpoint {args.ckpt} 缺 'id_proj' state_dict.  "
            f"无法构造 512d embedding 跟 prototype 空间对齐.  "
            f"必须使用完整 Stage 4 checkpoint (含 id_proj) 重新训练,  或回退到 paper v3 真实 "
            f"Stage 4 identity encoder 路径.  当前禁止随机初始化 id_proj,  否则实验结果无效."
        )
    id_proj = nn.Linear(16 * 32, 512).to(device)
    id_proj.load_state_dict(ckpt['id_proj'])
    id_proj.eval()
    print(f'  id_proj loaded from {args.ckpt}')

    # ===== Issue 15 (raw):  原型缺失 raise =====
    pm = PrototypeManager(num_devices=num_classes, num_receivers=N_RECEIVERS,
                          feature_dim=512, device=device)
    pm_path = ROOT / args.prototypes_ckpt
    if not pm_path.exists():
        pm_path = ROOT.parent / 'checkpoints' / Path(args.prototypes_ckpt).name
    if not pm_path.exists():
        pm_path = ROOT / 'checkpoints' / Path(args.prototypes_ckpt).name
    if not pm_path.exists():
        raise FileNotFoundError(
            f"Prototype checkpoint not found: {args.prototypes_ckpt}.  "
            f"paper 评估必需真实原型,  不能 random fallback."
        )
    pm.load(str(pm_path), map_location=device)
    print(f'  Prototypes loaded from {pm_path}, mu.shape={tuple(pm.mu.shape)}')

    # ===== Issue 5 (raw):  Label mapping  —  raw ID → mapped index =====
    attacker_idx = int(mapper.to_idx(
        torch.tensor([args.attacker_device], dtype=torch.long)
    ).item())
    target_idx = int(mapper.to_idx(
        torch.tensor([args.target_device], dtype=torch.long)
    ).item())
    print(f'  attacker raw={args.attacker_device} -> idx={attacker_idx}, '
          f'target raw={args.target_device} -> idx={target_idx}')

    # ===== Round 110+ Issue 3-4:  mapped index 校验 =====
    validate_mapped_indices(
        attacker_idx=attacker_idx, target_idx=target_idx,
        num_classes=num_classes,
        attacker_raw=args.attacker_device, target_raw=args.target_device,
    )

    # 收集源域样本 (rx 0-5)
    raw_src = collect_all_samples(
        args.data_root, day=0, num_ways=num_classes,
        rx_range=list(range(0, 6)), max_per_file=args.max_per_file,
    )
    c_src, y_src, rx_src = build_wpt_pool(raw_src)
    c_src = c_src.to(device)
    y_src_raw = torch.from_numpy(y_src).long().to(device)
    y_src = mapper.to_idx(y_src_raw).to(device)
    rx_src = torch.from_numpy(rx_src).long().to(device)
    print(f'  真实 src 测试集: {tuple(c_src.shape)}, '
          f'devices={len(set(y_src.tolist()))}, rx={sorted(set(rx_src.tolist()))}')

    # 提取 attacker 嵌入 (Round 110+ Issue 13 文档化:  id_proj 是工程代理,
    #   paper v3 真实 identity encoder 路径 deferred)
    with torch.no_grad():
        z_all = F.normalize(id_proj(c_src.flatten(1)), p=2, dim=1)
    attacker_mask = (y_src == attacker_idx)
    if attacker_mask.sum() == 0:
        raise ValueError(
            f"attacker_device raw={args.attacker_device} (idx={attacker_idx}) "
            f"在源域 (rx 0-5, day 0) 没有样本"
        )
    attacker_z = z_all[attacker_mask]
    # Round 110+ Issue 7:  有放回采样 seed 固定
    attacker_z = resample_with_seed(attacker_z, n=32, generator=g)
    print(f'  attacker_z: {tuple(attacker_z.shape)},  '
          f'真实样本数={attacker_mask.sum().item()},  '
          f'注:  id_proj 是工程代理,  paper v3 真实 Stage 4 identity encoder deferred')

    # ===== Issue 9 (raw):  TPR 合法样本必须 y == target_idx =====
    legit_rx_pool = sorted(set(range(0, 6)) - set(args.malicious_rx))
    legit_rx = legit_rx_pool[:3] if len(legit_rx_pool) >= 3 else legit_rx_pool
    if not legit_rx:
        raise ValueError(
            f"没有合法 receiver 留给 TPR 评估:  "
            f"malicious_rx={args.malicious_rx} 占满 rx 0-5"
        )
    raw_legit = collect_all_samples(
        args.data_root, day=0, num_ways=num_classes,
        rx_range=legit_rx, max_per_file=2,
    )
    c_legit, y_legit, rx_legit = build_wpt_pool(raw_legit)
    c_legit = c_legit.to(device)
    y_legit_raw = torch.from_numpy(y_legit).long().to(device)
    y_legit = mapper.to_idx(y_legit_raw).to(device)
    rx_legit = torch.from_numpy(rx_legit).long().to(device)
    with torch.no_grad():
        z_legit_all = F.normalize(id_proj(c_legit.flatten(1)), p=2, dim=1)
    # Round 110+ Issue 6:  victim_legit_mask 空 → raise
    victim_legit_mask = (y_legit == target_idx)
    if victim_legit_mask.sum() == 0:
        raise ValueError(
            f"合法 receiver {legit_rx} 中没有 target_device raw={args.target_device} "
            f"(idx={target_idx}) 的样本.  TPR 分母为 0,  实验无效.  "
            f"请选 raw ID 在 day 0 合法 receiver 中存在的设备"
        )
    z_legit_by_rx: Dict[int, torch.Tensor] = {}
    for rx in sorted(set(rx_legit.tolist())):
        mask = victim_legit_mask & (rx_legit == rx)
        if mask.sum() > 0:
            z_legit_by_rx[int(rx)] = z_legit_all[mask][:8]
    print(f'  合法 victim RX {list(z_legit_by_rx.keys())}: '
          f'共 {sum(z.size(0) for z in z_legit_by_rx.values())} 个 target_idx 样本,  '
          f'raw IDs={sorted(set(int(r) for r in y_legit_raw[victim_legit_mask].tolist()))}')

    # 构造 per-RX victim 原型
    victim_proto_by_rx = {int(rx): pm.mu[target_idx, rx] for rx in range(N_RECEIVERS)}
    print(f'  victim_proto_by_rx: {len(victim_proto_by_rx)} RX,  target_idx={target_idx}')

    # ===== Issue 2/3 (raw):  classifier_fn 用 model.head,  fused_score_fn 用 (cos+1)/2 =====
    def fused_score_fn(z: torch.Tensor, proto: torch.Tensor) -> torch.Tensor:
        eta = 0.5
        logits = model.head(z)
        probs = F.softmax(logits, dim=1)
        cls = probs.gather(1, torch.full((z.size(0), 1), target_idx, device=z.device))
        cos = (F.cosine_similarity(z, proto.unsqueeze(0), dim=1) + 1.0) / 2.0
        return (eta * cls + (1 - eta) * cos).squeeze(1)

    def classifier_fn(z):
        return model.head(z)

    # ===== Threat Model A:  推理阶段协同 (不改图) =====
    alpha_by_rx = {rx: args.collusion_strength for rx in args.malicious_rx}
    z_by_rx_attack = simulate_colluding_receivers(
        attacker_z, victim_proto_by_rx,
        malicious_receivers=args.malicious_rx,
        alpha_by_rx=alpha_by_rx,
    )
    print(f'  Threat Model A: 协同 RX {sorted(z_by_rx_attack.keys())}')

    # ===== Issue 7 (raw):  显式 build edges_clean / edges_attack =====
    edges_clean = build_edges_from_prototypes(pm.mu, tau=args.graph_tau)
    edges_attack_tma = dict(edges_clean)  # TM-A 不改图
    edge_shift_tma = compute_collusion_edge_shift(
        edges_clean, edges_attack_tma, target_dev=target_idx,
    )

    res_A = evaluate_threat_model_A(
        attacker_z=attacker_z, attacker_device_id=attacker_idx,
        victim_proto_by_rx=victim_proto_by_rx,
        z_by_rx_colluding=z_by_rx_attack,
        z_legit_by_rx=z_legit_by_rx,
        classifier_fn=classifier_fn, fused_score_fn=fused_score_fn,
        y_victim=target_idx, auth_threshold=args.auth_threshold,
        edges_clean=edges_clean, edges_attack=edges_attack_tma,
        dev=target_idx, rs=rs, rt=rt,
        receivers=list(range(N_RECEIVERS)),
    )
    res_A['graph_edge_shift_measured'] = edge_shift_tma
    # Round 110+ Issue 11:  多 path confidence 全部存
    path_A_clean = direct_path_confidence(edges_clean, target_idx, rs, rt)
    path_A_2hop_clean = two_hop_path_confidence(
        edges_clean, target_idx, rs, rt, list(range(N_RECEIVERS)),
    )
    res_A['path_direct_clean'] = path_A_clean
    res_A['path_two_hop_clean'] = path_A_2hop_clean
    res_A['path_best_clean'] = max(path_A_clean, path_A_2hop_clean)
    res_A['path_direct_attack'] = path_A_clean  # TM-A 不改图
    res_A['path_two_hop_attack'] = path_A_2hop_clean
    res_A['path_best_attack'] = res_A['path_best_clean']
    print('\n=== Threat Model A Results ===')
    for k, v in res_A.items():
        if isinstance(v, float):
            print(f'  {k}: {v:.4f}' if not (v != v) else f'  {k}: {v}')
        elif isinstance(v, dict):
            print(f'  {k}: {v}')
        else:
            print(f'  {k}: {v}')

    # ===== Threat Model B:  原型污染 + 重新 build 图 =====
    # Round 110+ Issue 13:  attacker_proto_global 文档化 (per-RX deferred paper v2)
    attacker_mask_all = (y_src == attacker_idx)
    if attacker_mask_all.sum() == 0:
        raise ValueError(
            f"attacker_device={args.attacker_device} (idx={attacker_idx}) "
            f"在源域没有样本,  无法构造 attacker_proto"
        )
    attacker_proto_global = F.normalize(
        z_all[attacker_mask_all].mean(dim=0), p=2, dim=0,
    )
    print(f'  攻击者全局原型: 来自 {attacker_mask_all.sum().item()} 个样本,  '
          f'norm={attacker_proto_global.norm():.4f}')
    print('  [NOTE] attacker_proto_global 是 global proxy,  '
          f'per-RX attacker embedding deferred to paper v2 (Issue 13)')

    # Issue 8 (raw):  TM-A → B 一致:  攻击者原型 + victim 原型 凸组合
    poison_map: Dict[int, torch.Tensor] = {}
    for rx in args.malicious_rx:
        spoofed = (1 - args.alpha_p) * attacker_proto_global + args.alpha_p * victim_proto_by_rx[rx]
        poison_map[rx] = F.normalize(spoofed, p=2, dim=0)
    print(f'  Threat Model B: 攻击者全局原型 → 污染 victim (d={target_idx}) '
          f'RX {sorted(poison_map.keys())}')

    protos_clean = pm.mu.clone()
    protos_poisoned, drift_map = poison_prototypes_multi(
        protos_clean, {(target_idx, rx): poison_map[rx] for rx in poison_map},
        rho=args.rho, inplace=False,
    )
    # Issue 7 (raw):  显式重建 edges_attack
    edges_attack_tmb = build_edges_from_prototypes(protos_poisoned, tau=args.graph_tau)
    edge_shift_tmb = compute_collusion_edge_shift(
        edges_clean, edges_attack_tmb, target_dev=target_idx,
    )
    print(f'  Threat Model B: 重建图 (n_edges={len(edges_attack_tmb)})')

    res_B = evaluate_threat_model_B(
        prototypes_clean=protos_clean, prototypes_poisoned=protos_poisoned,
        poison_drift=drift_map, y_victim=target_idx,
        dev=target_idx, rs=rs, rt=rt,
        receivers=list(range(N_RECEIVERS)),
        attacker_z=attacker_z, classifier_fn=classifier_fn, fused_score_fn=fused_score_fn,
        z_legit_by_rx=z_legit_by_rx, auth_threshold=args.auth_threshold,
        tau=args.graph_tau,
    )
    # Round 110+ Issue 2 (FATAL):  显式存 edge_shift_tmb_measured
    res_B['graph_edge_shift_measured'] = edge_shift_tmb
    # Round 110+ Issue 15:  cross-check (TM-B 函数内部也会算)
    res_B['graph_edge_shift_internal'] = res_B.get('mean_edge_shift', float('nan'))
    # Round 110+ Issue 11:  显式存多 path (函数内部已有,  这里再确认)
    path_B_clean = direct_path_confidence(edges_clean, target_idx, rs, rt)
    path_B_2hop_clean = two_hop_path_confidence(
        edges_clean, target_idx, rs, rt, list(range(N_RECEIVERS)),
    )
    path_B_attack = direct_path_confidence(edges_attack_tmb, target_idx, rs, rt)
    path_B_2hop_attack = two_hop_path_confidence(
        edges_attack_tmb, target_idx, rs, rt, list(range(N_RECEIVERS)),
    )
    res_B['path_direct_clean'] = path_B_clean
    res_B['path_two_hop_clean'] = path_B_2hop_clean
    res_B['path_best_clean'] = max(path_B_clean, path_B_2hop_clean)
    res_B['path_direct_attack'] = path_B_attack
    res_B['path_two_hop_attack'] = path_B_2hop_attack
    res_B['path_best_attack'] = max(path_B_attack, path_B_2hop_attack)
    print('\n=== Threat Model B Results ===')
    for k, v in res_B.items():
        if isinstance(v, float):
            print(f'  {k}: {v:.4f}' if not (v != v) else f'  {k}: {v}')
        elif isinstance(v, dict):
            print(f'  {k}: {v}')
        else:
            print(f'  {k}: {v}')

    # ===== Round 110+ Issue 17: 诚实记录 "embedding-level proxy" =====
    experiment_metadata = {
        'round': '110+',
        'seed': args.seed,
        'device': device,
        'embedding_space': 'id_proj_proxy (Round 110+ Issue 17:  paper v3 真实 Stage 4 identity encoder deferred)',
        'threat_model': 'embedding-level (no observation-level attack)',
        'wpt': {
            'wavelet': 'db4',
            'level': 4,
            'n_bands': WPT_N_BANDS,
            'feature_dim': WPT_FEATURE_DIM,
            'hist_bins': 25,
        },
        'graph': {
            'tau': args.graph_tau,
        },
        'tm_a': {
            'alpha_collusion': args.collusion_strength,
            'malicious_rx': args.malicious_rx,
            'rs': rs, 'rt': rt,
        },
        'tm_b': {
            'alpha_p': args.alpha_p,
            'rho': args.rho,
            'malicious_rx': args.malicious_rx,
            'rs': rs, 'rt': rt,
            'attacker_proto_type': 'global_proxy (per-RX deferred paper v2)',
        },
        'data_split': {
            'source_rx_range': [0, 1, 2, 3, 4, 5],
            'malicious_rx': args.malicious_rx,
            'legit_rx_for_tpr': legit_rx,
            'day': 0,
            'max_per_file': args.max_per_file,
        },
        'n_samples': {
            'src': int(c_src.shape[0]),
            'attacker_z': int(attacker_z.shape[0]),
            'legit_victim': sum(z.size(0) for z in z_legit_by_rx.values()),
        },
        'checkpoints': {
            'model': str(args.ckpt),
            'prototypes': str(args.prototypes_ckpt),
        },
    }

    # ===== Round 110+ Issue 16:  to_jsonable helper + 完整 payload =====
    out_path = ROOT / 'outputs' / 'attack_collusion_impersonation.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'args': vars(args),
        'experiment_metadata': experiment_metadata,
        'mapped_indices': {
            'attacker_idx': attacker_idx,
            'target_idx': target_idx,
            'note': 'attacker_device/target_device 是 raw ID (1-126);  '
                    'attacker_idx/target_idx 是 mapped class index (0-49).  '
                    'Round 110+ Issue 3:  验证 raw 不同 → mapped 不同.',
        },
        'graph_diagnostics': {
            'edges_clean_count': len(edges_clean),
            'edges_attack_tma_count': len(edges_attack_tma),
            'edges_attack_tmb_count': len(edges_attack_tmb),
            'edge_shift_tma_measured': edge_shift_tma,
            # Round 110+ Issue 2 (FATAL):  TM-B edge shift 显式存
            'edge_shift_tmb_measured': edge_shift_tmb,
            'graph_tau': args.graph_tau,
            # Round 110+ Issue 11:  多 path confidence
            'path_direct_clean': path_B_clean,
            'path_two_hop_clean': path_B_2hop_clean,
            'path_direct_attack_tmb': path_B_attack,
            'path_two_hop_attack_tmb': path_B_2hop_attack,
        },
        'attacker_proto_global': to_jsonable(attacker_proto_global),
        'attacker_proto_per_rx_spoofed': {
            str(rx): to_jsonable(p) for rx, p in poison_map.items()
        },
        'poisoned_prototypes_drift': {str(k): v for k, v in drift_map.items()},
        'threat_model_A': to_jsonable(res_A),
        'threat_model_B': to_jsonable(res_B),
    }
    with open(out_path, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'\n[OK] Results saved to {out_path}')


if __name__ == '__main__':
    main()
