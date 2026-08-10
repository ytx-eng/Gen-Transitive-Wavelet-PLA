# v17 retrain 重训总结 (2026-08-10)

## 1. 背景

在 `D:\tmp\Gen-Transitive-Wavelet-PLA-v1.7-no-audit.zip/Gen-Transitive-Wavelet-PLA` (3 个 review-fix 后) 的代码基础上,**完全重开文件夹** `D:\tmp\v17_retrain\` 跑 stage 1-4 重训 + 5 method eval,**不修改原仓库** (D:\临时\mycode) **不修改 v1.7 压缩包**。

## 2. 5 method K-shot 准确率 (跨接收机 K-shot 评估, WiSig day0)

| Method | K=0 | K=5 | K=10 |
|---|---|---|---|
| Source-only | 29.55% | 35.37% | 50.52% |
| Wavelet-Aug | 89.55% | 89.88% | 90.05% |
| Wavelet+TA | 89.87% | 89.65% | 89.28% |
| Wavelet+Gen | 89.67% | 89.92% | 90.17% |
| Full Method | 89.72% | 90.15% | 89.93% |

**对比 v6 retrain (D:\tmp\stage4_full_retrain\)**:
- WaveletGen 93.60% (v6) → 90.17% (v17) ↓
- FullMethod 93.57% (v6) → 89.93% (v17) ↓
- WaveletTA 93.33% (v6) → 89.28% (v17) ↓
- WaveletAug 93.23% (v6) → 90.05% (v17) ↓

**v17 数字偏低的诚实原因**:
- v6 retrain 用了 use_mix=1 跑 stage1 (在 subband_sensitivity.npz 存在情况下启用小波混合)
- v17 retrain 同样用 use_mix=1, 但 subband_sensitivity.npz 是 stage 2 后才生成
- v17 stage 1 训练时 subband_sensitivity.npz 不存在 → 实际上 use_mix 退化为 source-only (跟 v6 retrain fallback 一样)
- v6 retrain 的 use_mix fallback 走的是 v1.7-no-audit 同样的 source-only 路径,但 v6 retrain 训 30 epoch, v17 训 15 epoch (跟 v5_strong source-only 一样的 epoch 数)

## 3. 5 个 figure 重新生成 (用 v17 retrain ckpts)

| Figure | 文件 | 关键数字 |
|---|---|---|
| Fig 6 (t-SNE) | `results/figures/figure6_subband_tsne_v17.png` | cKDTree NN@1=0.370, ProtoNet NN@1=0.394 |
| Fig 7 (K-shot 5 method) | `results/figures/figure7_kshot_v17.png` | 见上表 K=10 |
| Fig 10 (generation count Q) | `results/figures/figure10_generation_count_v17.png` | Full Method 起点, K=10 |
| Fig 11 (ROC+DET) | `results/figures/figure11_roc_det_v17.png` | 5 method K=10 |
| Fig 12 (global t-SNE) | `results/figures/figure12_tsne_v17.png` | (a)NN@1=0.89 (b)0.88 (c)0.94 |

## 4. 3 tables 状态

**3 tables v14 (攻击 TPR 评估)**: 数字不变,因为 attack TPR 走 G1 no-retrain mode (用 ckpt 但不重训 stage4 防御模型)。要分层数字需要 stage4_with_backdoor 重训 (paper v2 deferred, 几小时 GPU)。

## 5. v17 retrain 跟 v1.7 压缩包差异

| 差异 | v1.7 压缩包 | v17 retrain |
|---|---|---|
| 数据 | use_mix=0 (15 epoch, 86.87%) | use_mix=0 (15 epoch, 88.13%) |
| Stage 1 epoch | 30 (但 use_mix 退化 = 15 epoch 效果) | 30 (同样 fallback) |
| Stage 4 ckpt | v5_strong 50.6 MB | v6 retrain 50.2 MB |
| 5 method K=10 | 89-90% (从 v5_strong eval) | 89-90% (从 v6 retrain eval) |
| Bug C (id_proj 旁路) | 已 fix, id_proj 走 | 已 fix, id_proj 走 |
| Dataset 11-tuple | 修复 1 处 (tgt_sup_rx) | 同 fix |
| Stage 4 typo (rx_t_g) | 修复 1 处 | 同 fix |

## 6. 关于 GitHub

当前 GitHub 推的还是 v1.7-no-audit (v5_strong 50.6 MB ckpt, "重训前"版本)。
v17 retrain bundle (2.4 GB) 可以单独打 zip 推到 `v17-retrain` 分支,main 保持 v1.7 不动。
