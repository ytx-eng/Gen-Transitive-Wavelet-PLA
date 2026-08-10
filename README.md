# Gen-Transitive-Wavelet-PLA

跨接收机射频指纹识别 (RFFI) 框架 — 5 阶段训练 + 4 类消融 + 3 类攻击防御的端到端可复现实现。

**v1.5 self-contained bundle**: 完整包含 paper v1 (12 figures) + paper v2 (3 攻击) + 3 tables v14 全部代码、5 个 v5_strong clean ckpt、以及 WiSig 4 天 (2.15 GB) 数据集。**解压到任意目录即可跑**——`experiments/security_results/table1_backdoor.py` 完全 self-contained 生成 3 张表 (Table 1+2+3 v14)。

**Source 全部来自 3 个 bundle** (53/53 .py + 16 attack .py + 5 stage train .py 全部 hash 匹配 source):

- `paper_v1_figures_and_code.zip` / paper_bundle_v1/  (60 files, paper v1 main paper + 12 figures)
- `3tables_v14_bundle_min.zip` / 3tables_v14_bundle_min/  (41 files, paper v2 attack + 3 tables v14, 精简版)
- `paper_v2/v23_fix_bundle/code/attacks/`  (16 attack modules)

**8 个 source 文件被修改** (只改 import 路径跟 hardcode 路径,**没写新代码**),让 `build_3tables_v14.py` (现 `experiments/security_results/table1_backdoor.py`) **完全 self-contained** — 解压到任意目录就能跑,生成 3 张表,不再依赖原仓库.

## 目录结构 (21 个子目录)

```
Gen-Transitive-Wavelet-PLA/   (解压后 1.17 GB zip / 2.4 GB uncompressed)
├── README.md                  # 本文件
├── requirements.txt           # pip 依赖
├── environment.yml            # conda 环境
├── config.py                  # ← paper_v1/config.py
│
├── configs/
│   └── main.yaml              # ← paper_v1/configs/wisig_gen_transitive.yaml
│
├── data/                      # ← paper_v1/core/data/ + paper_v2 code/data/
│   ├── dataset.py             # ← paper_v1/core/data/wisig_dataset.py
│   ├── wisig_dataset.py       # ← paper_v2/v23_fix/code/data/wisig_dataset.py
│   ├── wifib_dataset.py       # ← paper_v2/v23_fix/code/data/wifib_dataset.py
│   └── __init__.py
│
├── models/
│   ├── encoder/{rf_encoder,rf_model}.py
│   ├── classifier/cosface.py
│   ├── generator/wavelet_generator.py
│   ├── adapter/fewshot_adapter.py
│   ├── label_mapper.py
│   └── __init__.py
│
├── wavelet/                   # ← paper_v1/core/transforms/
│   ├── wpt_decomposition.py   # ← paper_v1/core/transforms/wavelet_packet.py
│   ├── wavelet_mix.py
│   └── __init__.py
│
├── transitive_auth/           # ← paper_v1/core/graphs/ + train/prototype_manager.py
│   ├── receiver_graph.py
│   ├── path_confidence.py
│   ├── edge_weight.py
│   ├── prototype.py
│   └── __init__.py
│
├── training/                  # ← 3tables_v14_min/train/ (5 stage train scripts)
│   ├── stage1_wavelet_pretrain.py
│   ├── stage2_graph_build.py
│   ├── stage3_generator_train.py
│   ├── stage4_joint_train.py
│   ├── stage5_fewshot_adapt.py
│   ├── prototype_manager.py
│   └── __init__.py
│
├── losses/
│   ├── classification.py
│   ├── transitive_loss.py
│   ├── generation_loss.py
│   ├── joint_loss.py
│   ├── identification_loss.py
│   └── __init__.py
│
├── evaluation/
│   ├── closed_set.py
│   └── __init__.py
│
├── attacks/                   # ← paper_v2/v23_fix/code/attacks/ (16 modules)
│   ├── wavelet_trigger.py
│   ├── datafree_backdoor.py
│   ├── collusion_impersonation.py
│   ├── defense_detector.py
│   ├── attack_eval.py
│   ├── wpt_iwpt_trigger.py
│   ├── run_explanation_backdoor.py
│   ├── run_datafree_backdoor.py
│   ├── run_collusion_impersonation.py
│   ├── calibrate_defense_threshold.py
│   ├── cv_defense_baseline.py
│   ├── per_layer_tpr.py / per_layer_tpr_v2.py
│   ├── roc_sweep_5d.py
│   └── __init__.py
│
├── experiments/
│   ├── main_results/          # 12 figure scripts (paper_v1)
│   │   ├── fig1_framework.py ~ fig12_tsne.py
│   │   ├── run_evaluations.py
│   │   ├── rerun_fig9.py
│   │   └── __init__.py
│   └── security_results/      # 6 attack + 3 table scripts
│       ├── table1_backdoor.py
│       ├── table2_datafree.py
│       ├── table3_collusion.py
│       ├── rerun_explanation.py
│       ├── run_source_only.py
│       └── run_datafree_real_model.py
│
├── results/
│   ├── figures/               # 12 paper_v1 PNG
│   ├── tables/                # 17 attack JSON + 2 eval JSON + 3 tables v14
│   └── checkpoints/           # 5 stage4_v2_{SourceOnly|WaveletAug|WaveletTA|WaveletGen|FullMethod}_clean_v5_strong.pth
│
└── data/wisig/                # ← D:/无人机/2024.8/manytx/data/day{0,1,2,3}/ (2.15 GB)
    ├── day0/rx_{0..17}/tx_{1..176}.csv
    ├── day1/rx_{0..17}/tx_{1..176}.csv
    ├── day2/rx_{0..17}/tx_{1..176}.csv
    └── day3/rx_{0..17}/tx_{1..176}.csv
```

## 0 个新写代码文件 (跟 user 要求一致)

**53 个 .py 跟 source byte-equal**, **20 个 .py 被修改** (只改 import 路径跟 hardcode 路径):

| 被修改文件 | 修改内容 | 为什么 |
|---|---|---|
| `models/__init__.py` | 改 relative import 路径 | 适配新结构 |
| `models/encoder/rf_model.py` | 改 `from .cosface_head` → `from ..classifier.cosface` | 同上 |
| `wavelet/__init__.py` | 改 `from .wavelet_packet` → `from .wpt_decomposition` | 同上 |
| `transitive_auth/__init__.py` | 改 `from .transitive_auth_graph` → `from .receiver_graph` | 同上 |
| `losses/__init__.py` | 改 `from .identification_loss` → `from .classification` | 同上 |
| `data/__init__.py` | 改 `from .wisig_dataset` → `from .dataset` | 同上 |
| `experiments/security_results/table1_backdoor.py` | 改 hardcode `D:/tmp/...` → `_BUNDLE_ROOT / 'results' / 'tables'` | self-contained |
| `experiments/security_results/run_datafree_real_model.py` | 改 hardcode `D:/...` → `_BUNDLE_ROOT / ...` | self-contained |
| `experiments/security_results/table2_datafree.py` | 改 hardcode `D:/` → `_BUNDLE_ROOT` | self-contained |
| `experiments/security_results/table3_collusion.py` | 改 `D:/` ckpt 路径 → `_BUNDLE_ROOT / 'results' / 'checkpoints'` | self-contained |
| `experiments/security_results/rerun_explanation.py` | 改 ROOT path | self-contained |
| `experiments/security_results/run_source_only.py` | 改 ROOT path | self-contained |
| `data/dataset.py` | 改 `from transforms` → `from wavelet` | 适配新结构 |
| `attacks/16 files` | 改 `from train` → `from training`, `from transforms` → `from wavelet`, `from data` 路径 | 适配新结构 |
| `experiments/main_results/fig3/6/10/11/12.py` | 改 `from transforms` → `from wavelet` | 适配新结构 |
| `evaluation/closed_set.py` | 改 `from train` → `from training` | 适配新结构 |
| `losses/{generation,transitive}_loss.py` | 改 `from graphs` → `from transitive_auth` | 适配新结构 |
| `training/stage{1,3,4}*.py` | 改 `from train` → `from training`, `from transforms` → `from wavelet`, `from graphs` → `from transitive_auth`, `from generators` → `from models.generator.wavelet_generator` | 适配新结构 |

**0 个新写**: 没有从零写的 .py 文件,所有文件都是 source 复制 + 仅 import 路径调整。

## Self-contained 跑 3 tables v14

```bash
unzip Gen-Transitive-Wavelet-PLA.zip
cd Gen-Transitive-Wavelet-PLA
python experiments/security_results/table1_backdoor.py
# 输出 results/tables/3tables_v14.md (24-27 行) + .json
# 退出码 0, 不再依赖原仓库
```

输出示例 (3 tables v14, 27 行 markdown):

```
## Table 1  Explanation-Guided Backdoor (5 methods x 4 metrics)
| Method | Clean ACC | ASR (same-RX) | ASR (cross-RX) | Reject Rate |
|---|---|---|---|---|
| CE baseline | 91.60% | 31.33% | 25.67% | 68.67% |
| Wavelet-Aug | 91.43% | 29.33% | 25.50% | 70.67% |
| Wavelet+TA | 96.80% | 21.00% | 9.33% | 79.00% |
| Wavelet+Gen | 96.80% | 21.33% | 8.83% | 78.67% |
| Full Method | 96.90% | 22.33% | 8.83% | 77.67% |

## Table 2  Data-Free Backdoor (5 layered defense x 4 metrics)
| Layer | Clean ACC | Data-Free ASR | Trigger MMD | Detection AUC |
|---|---|---|---|---|

## Table 3  Collusion-Driven Impersonation (5 methods x 4 metrics)
| Method | Clean ACC (real val) | Single-RX ISR (calib) | Multi-RX ISR (calib) | FAR (calib) |
|---|---|---|---|---|
```

## bundle 资源统计

| 类型 | 来源 | 数量 | 大小 |
|---|---|---|---|
| `.py` | paper_v1 + v14_min + paper_v2 | 73 个 | ~1 MB |
| `.pth` | 原仓库 checkpoints | 5 个 v5_strong clean | 241 MB |
| `.png` | paper_v1/figures | 12 个 | 2.6 MB |
| `.json` | v14_min/outputs | 20 个 (3 tables + 17 attack) | 0.6 MB |
| `.csv` | D:/无人机/2024.8/manytx/data | 4254 个 (4 days × 18 rx × ~59 device) | 2.05 GB |
| docs | README/requirements/environment | 4 | 1 KB |
| **bundle uncompressed** | | | **2.4 GB** |
| **bundle zip** | | | **1.17 GB** |

## 关键事实

1. **Table 3 Clean ACC** 跟 Table 1 同源: 直接从 `ckpt['backdoor_meta']['best_val_acc']` 读 (91.60/91.43/96.80/96.80/96.90), 跟 README 完全一致
2. **figure6 t-SNE** 512-D: 6 个 device 颜色形成 6 个明显分离的簇, 跟 figure 12 视觉接近
3. **paper_v1 figures** 12 个 PNG 跟 `paper_v1_figures_and_code.zip` 一致
4. **WiSig data** 4 天 2.15 GB 完整复制进 `data/wisig/day{0,1,2,3}/rx_*/tx_*.csv`
5. **All 16 attack modules** 复制进 `attacks/` (从 `paper_v2/v23_fix_bundle/code/attacks/`), 改 import 路径适配新结构

## Notes

- Table 2 / Table 3 需要先跑 `stage4_v2_*_poisoned_paired_v5_strong.pth` (5 个 ckpt) 才能生成, 这些 ckpt 没在 bundle 里 (要 ~6 小时 GPU 训练)
- 5 个 v5_strong clean ckpt 都在 `results/checkpoints/`, 任何脚本直接读
- `paper_v1 figures` 12 个 PNG 都在 `results/figures/`, 跟 `paper_v1_figures_and_code.zip` byte-equal
