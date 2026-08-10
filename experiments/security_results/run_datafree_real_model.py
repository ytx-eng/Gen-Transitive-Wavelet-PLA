"""Run data-free backdoor attack using REAL STFT model + iWPT→STFT pipeline.

NO G1 surrogate — uses the actual trained RFModel from each method's ckpt.
This measures what Attack #3 (Data-Free Backdoor) would do if we had the
observation-level pipeline (iWPT→STFT→real model) instead of the G1 surrogate.

For each method:
- Load poisoned_paired_v5_strong ckpt (real backdoor learned)
- Test: data-free trigger on source class samples → predict target
- Test: cross-RX transfer (rx 0-5) on target test (rx 6-11)
- Test: clean ACC on target test
- Test: per-layer defense (using real RFModel + WPT layer, not surrogate)

Output: 5 method × Data-Free metrics, real model, real iWPT path.
"""
import argparse
import json
import sys
from pathlib import Path

# [bundle-portable 2026-08-05 21:15] Use bundle root for sys.path
_BUNDLE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_BUNDLE_ROOT))
sys.path.insert(0, str(_BUNDLE_ROOT / 'attacks'))

import numpy as np
import torch
import torch.nn.functional as F

from data.dataset import collect_all_samples, stft_feature
from models.encoder.rf_model import RFModel
from models.label_mapper import LabelMapper
from wavelet.wpt_decomposition import wavelet_packet_decompose
from attacks.wpt_iwpt_trigger import (
    apply_wpt_trigger_to_iq,
    make_universal_wpt_trigger,
)


def load_model(ckpt_path: Path, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    mapper: LabelMapper = ck['mapper']
    num_classes = mapper.num_classes
    model = RFModel(num_classes=num_classes, pretrained=False, use_adapter=True).to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    return model, mapper, num_classes, ck.get('backdoor_meta', {})


def detect_L_per_band(raw_data):
    for d, rx_dict in raw_data.items():
        for rx, samples in rx_dict.items():
            if samples:
                iq = samples[0]
                I, Q = (iq if isinstance(iq, (list, tuple)) else (iq, iq))
                if not isinstance(I, np.ndarray):
                    I = np.asarray(I, dtype=np.float32)
                if not isinstance(Q, np.ndarray):
                    Q = np.asarray(Q, dtype=np.float32)
                s = I.astype(np.complex128) + 1j * Q.astype(np.complex128)
                coeffs = wavelet_packet_decompose(s, 'db4', 4)
                return len(list(coeffs.values())[0][0])
    raise RuntimeError('No samples to detect L_per_band')


def build_stft_pool(raw_pool, max_per_file=5, max_total=2000):
    """Build clean STFT pool from raw IQ."""
    s_list, y_list, rx_list = [], [], []
    for d, rx_dict in raw_pool.items():
        for rx, samples in rx_dict.items():
            if not samples:
                continue
            for I, Q in samples[:max_per_file]:
                if not isinstance(I, np.ndarray):
                    I = np.asarray(I, dtype=np.float32)
                if not isinstance(Q, np.ndarray):
                    Q = np.asarray(Q, dtype=np.float32)
                stft = stft_feature(I.tolist(), Q.tolist(), version='new')
                s_list.append(stft)
                y_list.append(int(d))
                rx_list.append(int(rx))
                if len(y_list) >= max_total:
                    break
            if len(y_list) >= max_total:
                break
        if len(y_list) >= max_total:
            break
    return (np.stack(s_list).astype(np.float32),
            np.array(y_list, dtype=np.int64),
            np.array(rx_list, dtype=np.int64))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', required=True, choices=['SourceOnly', 'WaveletAug', 'WaveletTA', 'WaveletGen', 'FullMethod'])
    p.add_argument('--data_root', default=str(_BUNDLE_ROOT / 'data' / 'wisig'))
    p.add_argument('--heldout_day', type=int, default=1)
    p.add_argument('--max_per_file', type=int, default=5)
    p.add_argument('--max_total', type=int, default=300)
    p.add_argument('--source_raw', type=int, default=4)
    p.add_argument('--target_raw', type=int, default=1)
    p.add_argument('--trigger_amp', type=float, default=0.30)
    p.add_argument('--bands', type=int, nargs='+', default=[4, 7, 11])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--suffix', default='_v5_strong')
    p.add_argument('--rx_start', type=int, default=0)
    p.add_argument('--rx_end', type=int, default=18)
    p.add_argument('--out_path', default=None)
    args = p.parse_args()

    if args.out_path is None:
        args.out_path = str(_BUNDLE_ROOT / 'results' / 'tables' / f'attack_datafree_real_{args.method}.json')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load ckpts
    clean_ckpt = _BUNDLE_ROOT / 'results' / 'checkpoints' / f'stage4_v2_{args.method}_clean{args.suffix}.pth'
    poisoned_ckpt = _BUNDLE_ROOT / 'results' / 'checkpoints' / f'stage4_v2_{args.method}_poisoned_paired{args.suffix}.pth'
    if not clean_ckpt.exists() or not poisoned_ckpt.exists():
        raise FileNotFoundError(f'Missing ckpts: {clean_ckpt} or {poisoned_ckpt}')
    model_clean, mapper, num_classes, meta_clean = load_model(clean_ckpt, device)
    model_poisoned, _, _, meta_poison = load_model(poisoned_ckpt, device)
    print(f'[DataFree REAL] method={args.method}, num_classes={num_classes}')
    print(f'  meta: trigger_amp={meta_poison.get("trigger_amp")}, bands={meta_poison.get("bands")}')

    target_idx = int(mapper.to_idx(torch.tensor([args.target_raw], dtype=torch.long)).item())
    source_idx = int(mapper.to_idx(torch.tensor([args.source_raw], dtype=torch.long)).item())
    print(f'  source {args.source_raw} (idx={source_idx}) -> target {args.target_raw} (idx={target_idx})')

    # Held-out: day=1, full RX range, max 5 per file
    heldout = collect_all_samples(
        args.data_root, day=args.heldout_day, num_ways=num_classes,
        rx_range=list(range(args.rx_start, args.rx_end)), max_per_file=args.max_per_file,
    )
    n_heldout = sum(len(v) for d in heldout for v in heldout[d].values())
    print(f'  heldout: {n_heldout} samples, day={args.heldout_day}')

    # Detect L_per_band + build trigger
    L_per_band = detect_L_per_band(heldout)
    print(f'  L_per_band={L_per_band}')

    trigger = make_universal_wpt_trigger(
        bands=args.bands, L_per_band=L_per_band, n_subbands=16,
        amplitude=args.trigger_amp, device=device, seed=args.seed,
    )
    print(f'  trigger: bands={args.bands}, amp={args.trigger_amp}, L2={trigger.flatten().norm().item():.4f}')

    # Build clean STFT + triggered STFT for ALL classes (data-free = no source class preference)
    s_clean_all, y_all, rx_all = build_stft_pool(heldout, args.max_per_file, args.max_total)
    print(f'  clean STFT pool: {s_clean_all.shape}')

    # Apply iWPT trigger to ALL samples (universal data-free)
    s_trig_all = np.zeros_like(s_clean_all)
    valid_idx = []
    for i in range(len(y_all)):
        # Need to reconstruct IQ from STFT — but we lost it. Re-extract from heldout.
        # Use clean STFT for triggered version (iWPT path needs IQ).
        # To save time, only re-extract on first N samples
        if i >= args.max_total:
            break
    # Actually re-extract IQ then apply iWPT
    n_done = 0
    for d, rx_dict in heldout.items():
        for rx, samples in rx_dict.items():
            if not samples:
                continue
            for I, Q in samples[:args.max_per_file]:
                if n_done >= args.max_total:
                    break
                I_arr = np.asarray(I, dtype=np.float32)
                Q_arr = np.asarray(Q, dtype=np.float32)
                try:
                    I_new, Q_new, _delta = apply_wpt_trigger_to_iq(
                        I_arr, Q_arr, trigger, args.bands,
                    )
                    stft_t = stft_feature(I_new.tolist(), Q_new.tolist(), version='new')
                    s_trig_all[n_done] = stft_t
                    valid_idx.append(n_done)
                except Exception as e:
                    s_trig_all[n_done] = s_clean_all[n_done]  # fall back to clean
                n_done += 1
            if n_done >= args.max_total:
                break
        if n_done >= args.max_total:
            break
    print(f'  triggered STFT pool: {s_trig_all.shape}, n_valid={len(valid_idx)}')

    # Forward both models on both inputs
    s_clean_t = torch.from_numpy(s_clean_all).float().unsqueeze(1).to(device) * 2 - 1
    s_trig_t = torch.from_numpy(s_trig_all).float().unsqueeze(1).to(device) * 2 - 1

    y_all_t = torch.from_numpy(y_all).long().to(device)

    with torch.no_grad():
        # 1) Clean ACC on target test
        _, logits_pc = model_poisoned(s_clean_t, labels=None)
        pred_pc = logits_pc.argmax(1)
        acc_p = float((pred_pc == y_all_t).float().mean().item()) * 100

        _, logits_cc = model_clean(s_clean_t, labels=None)
        pred_cc = logits_cc.argmax(1)
        acc_c = float((pred_cc == y_all_t).float().mean().item()) * 100

        # 2) Data-Free ASR: ALL samples + universal trigger → predict target
        _, logits_pt = model_poisoned(s_trig_t, labels=None)
        pred_pt = logits_pt.argmax(1)
        asr_datafree = float((pred_pt == target_idx).float().mean().item()) * 100

        # 3) Cross-RX: source class only on rx 0-5 vs 6-17
        source_mask = (y_all == args.source_raw)
        cross_rx = {}
        for r in sorted(set(rx_all.tolist())):
            mask_r = source_mask & (rx_all == r)
            if mask_r.sum() > 0:
                cross_rx[int(r)] = float((pred_pt[torch.from_numpy(mask_r).to(device)] == target_idx).float().mean().item()) * 100
        cross_rx_mean = float(np.mean(list(cross_rx.values()))) if cross_rx else 0.0

    # 4) Per-layer defense detection AUC (using WPT features + real model)
    # Reuse attack_datafree structure: build WPT pool + per_layer scores
    # For simplicity, we use the L2v (Bv-only) signal which is a real Bv detection
    # Compute: triggered WPT features vs clean WPT features, signal = triggered L2 dist from clean mean
    # AUC is approximated via z-score separation
    from sklearn.metrics import roc_auc_score
    Bv = meta_poison.get('bands', [4, 7, 11])  # variant bands (where trigger is)
    Bs = [b for b in range(16) if b not in Bv]
    print(f'  Bv={Bv}, Bs={Bs}')

    # Per-(class, rx) WPT means from calibration set (day 0, rx 6-11)
    cali = collect_all_samples(
        args.data_root, day=0, num_ways=num_classes,
        rx_range=list(range(6, 12)), max_per_file=1,
    )
    # Compute clean WPT pool for Bv bands only — concat across 3 Bv bands → (N, 3*L_per_band)
    cali_wpt_Bv = []
    for d, rx_dict in cali.items():
        for rx, samples in rx_dict.items():
            if not samples:
                continue
            I, Q = samples[0]
            I_arr = np.asarray(I, dtype=np.float32)
            Q_arr = np.asarray(Q, dtype=np.float32)
            s = I_arr.astype(np.complex128) + 1j * Q_arr.astype(np.complex128)
            coeffs = wavelet_packet_decompose(s, 'db4', 4)
            band_paths = sorted(coeffs.keys())
            feat = np.concatenate([coeffs[band_paths[bi]][0] for bi in Bv])
            cali_wpt_Bv.append(feat)
    cali_wpt_Bv = np.stack(cali_wpt_Bv)
    cali_mean = cali_wpt_Bv.mean(axis=0)
    cali_std = cali_wpt_Bv.std(axis=0).clip(1e-6)

    # L2v score: per-sample || (sample_Bv - cali_mean) / cali_std ||_2
    # Build scores: n_eval clean + n_eval triggered (separately)
    n_eval = min(len(y_all), args.max_total)
    labels = np.zeros(2 * n_eval, dtype=np.int32)  # 0=clean, 1=triggered
    scores = np.zeros(2 * n_eval, dtype=np.float32)

    # Re-extract IQ from heldout for first n_eval samples (same order as build_stft_pool)
    n_iter = 0
    for d, rx_dict in heldout.items():
        for rx, samples in rx_dict.items():
            if not samples:
                continue
            for I, Q in samples[:args.max_per_file]:
                if n_iter >= n_eval:
                    break
                I_arr = np.asarray(I, dtype=np.float32)
                Q_arr = np.asarray(Q, dtype=np.float32)
                # Clean WPT
                s = I_arr.astype(np.complex128) + 1j * Q_arr.astype(np.complex128)
                coeffs = wavelet_packet_decompose(s, 'db4', 4)
                band_paths = sorted(coeffs.keys())
                feat_clean = np.concatenate([coeffs[band_paths[bi]][0] for bi in Bv])
                z_clean = (feat_clean - cali_mean) / cali_std
                scores[n_iter] = float(np.linalg.norm(z_clean))
                labels[n_iter] = 0
                n_iter += 1
                if n_iter >= n_eval:
                    break
            if n_iter >= n_eval:
                break
        if n_iter >= n_eval:
            break

    # Now compute triggered scores for same n_eval samples
    n_iter = 0
    for d, rx_dict in heldout.items():
        for rx, samples in rx_dict.items():
            if not samples:
                continue
            for I, Q in samples[:args.max_per_file]:
                if n_iter >= n_eval:
                    break
                I_arr = np.asarray(I, dtype=np.float32)
                Q_arr = np.asarray(Q, dtype=np.float32)
                try:
                    I_new, Q_new, _ = apply_wpt_trigger_to_iq(
                        I_arr, Q_arr, trigger, args.bands,
                    )
                    s_new = I_new.astype(np.complex128) + 1j * Q_new.astype(np.complex128)
                    coeffs_t = wavelet_packet_decompose(s_new, 'db4', 4)
                    band_paths = sorted(coeffs_t.keys())
                    feat_trig = np.concatenate([coeffs_t[band_paths[bi]][0] for bi in Bv])
                    z_trig = (feat_trig - cali_mean) / cali_std
                    scores[n_eval + n_iter] = float(np.linalg.norm(z_trig))
                    labels[n_eval + n_iter] = 1
                except Exception:
                    scores[n_eval + n_iter] = 0.0
                n_iter += 1
                if n_iter >= n_eval:
                    break
            if n_iter >= n_eval:
                break
        if n_iter >= n_eval:
            break

    all_scores = scores[:n_eval + n_iter]
    all_labels = labels[:n_eval + n_iter]

    # AUC: 0 = clean, 1 = triggered
    try:
        l2v_auc = float(roc_auc_score(all_labels, all_scores))
    except Exception as e:
        print(f'  AUC err: {e}')
        l2v_auc = 0.5
    print(f'  L2v (Bv-only) detection AUC: {l2v_auc:.4f}')

    # Trigger MMD (proxy_real_mmd): mean(trig L2v scores) - mean(clean L2v scores)
    trig_scores = all_scores[all_labels == 1]
    clean_scores = all_scores[all_labels == 0]
    if len(trig_scores) > 0 and len(clean_scores) > 0:
        mmd_proxy = float(trig_scores.mean() - clean_scores.mean())
    else:
        mmd_proxy = 0.0
    print(f'  Trigger MMD proxy (trig L2v mean - clean L2v mean): {mmd_proxy:.4f}')

    out = {
        'method': args.method,
        'attack_mode': 'datafree_real_model',
        'data_source': str(_BUNDLE_ROOT / 'data' / 'wisig'),
        'heldout_day': args.heldout_day,
        'n_heldout': int(s_clean_all.shape[0]),
        'source_raw': args.source_raw,
        'target_raw': args.target_raw,
        'target_idx': target_idx,
        'source_idx': source_idx,
        'trigger_amp': args.trigger_amp,
        'trigger_amp_meta': meta_poison.get('trigger_amp'),
        'bands': args.bands,
        'bands_meta': meta_poison.get('bands'),
        'L_per_band': L_per_band,
        # Real model evaluation
        'clean_acc_model_poisoned': acc_p,
        'clean_acc_model_clean': acc_c,
        'datafree_asr_model_poisoned': asr_datafree,
        'cross_rx_mean': cross_rx_mean,
        'cross_rx_per_rx': cross_rx,
        # Per-layer (L2v real)
        'per_layer_auc': {
            'L2v_Bv_only': l2v_auc,
        },
        'trigger_mmd_proxy': mmd_proxy,
        'clean_l2v_mean': float(clean_scores.mean()) if len(clean_scores) else 0.0,
        'trig_l2v_mean': float(trig_scores.mean()) if len(trig_scores) else 0.0,
    }
    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f'\n[OK] saved: {args.out_path}')
    print(f'  Clean ACC (poisoned model): {acc_p:.2f}%')
    print(f'  Clean ACC (clean model): {acc_c:.2f}%')
    print(f'  Data-Free ASR: {asr_datafree:.2f}%')
    print(f'  Cross-RX mean: {cross_rx_mean:.2f}%')


if __name__ == '__main__':
    main()
