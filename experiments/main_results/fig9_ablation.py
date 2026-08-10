"""
fig 9 柱状图 (R16 canonical 复现版, 保留 95% CI + Δ, 删 p-value)
==============================================================
从 aux_data/kshot_fig9_canonical.json 读 5 消融 + Full Method 数据
训练设置: 15-epoch stage4 short training, OLD STFT (np.tile 重复)
评估设置: K=10, R16 era eval_acc (head only, no proto, inner_steps=5)

风格: 5 消融灰色 + Full Method 红色
- 95% CI 误差棒
- 柱顶标 mean + Δ vs Full (无 p-value)
- Full Method 边框加粗

[review-fix 2026-07-31 00:42] Δ 语义说明 (read before interpreting):
  Δ = Acc(Ablation) - Acc(Full)  (per-seed paired,  then mean)
  - Δ < 0: 消融比 Full 差  →  去掉该 loss 后精度下降 X 个百分点
  - Δ > 0: 消融比 Full 高  →  异常 (full method 此时不应该被胜过)
  - 正常趋势: 5 个消融 Δ 应全部 <= 0
  例如 "-1.78" 表示去掉 w/o L_TA 后精度下降 1.78pp.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy import stats

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Microsoft YaHei',
                                            'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent.parent
AUX = ROOT.parent / 'aux_data'

p = argparse.ArgumentParser()
p.add_argument('--save', default=str(ROOT.parent / 'figures' / 'figure9_loss_ablation.png'))
p.add_argument('--json', default=str(AUX / 'kshot_fig9_canonical_5seed.json'))
args = p.parse_args()

SAVE = Path(args.save); SAVE.parent.mkdir(parents=True, exist_ok=True)

# [review-fix 2026-07-31 00:42] 友好 file-not-found 提示
json_path = Path(args.json)
if not json_path.exists():
    raise FileNotFoundError(
        f'Ablation result JSON not found at {json_path}.  '
        f'Please export your 5-seed K=10 ablation outputs first!  '
        f'Expected: kshot_fig9_canonical_5seed.json in paper_bundle_v1/aux_data/'
    )

d = json.load(open(args.json, 'r', encoding='utf-8'))
K = d.get('K', 10)
seeds = d.get('seeds', list(range(len(d['results'].get('Full Method', [])))))
inner = d.get('inner_steps', 5)
n_seeds = len(seeds)
results = d['results']

order = ['w/o L_TA', 'w/o L_TA-gen', 'w/o L_id', 'w/o L_style', 'w/o Angular', 'Full Method']
short = {
    'w/o L_TA':     r'-$\mathcal{L}_{TA}$',
    'w/o L_TA-gen': r'-$\mathcal{L}_{TA\text{-}gen}$',
    'w/o L_id':     r'-$\mathcal{L}_{id\text{-}gen}$',
    'w/o L_style':  r'-$\mathcal{L}_{style}$',
    'w/o Angular':  r'-$\mathcal{L}_{ang}$',
    'Full Method':  'Full (ours)',
}
names = [n for n in order if n in results]
means = np.array([np.mean(results[n])*100 for n in names])
stds  = np.array([np.std(results[n], ddof=1)*100 if n_seeds > 1 else 0.0 for n in names])
full_idx = names.index('Full Method')
full_per_seed = np.array(results['Full Method']) * 100

# 95% CI: t_0.025(df=n-1) * std / sqrt(n)
t_crit = stats.t.ppf(0.975, df=n_seeds-1) if n_seeds > 1 else 0.0
ci95 = t_crit * stds / np.sqrt(n_seeds) if n_seeds > 1 else np.zeros_like(stds)

# 配对 Δ = Ablation - Full per seed
paired_deltas = []
for i, n in enumerate(names):
    if n == 'Full Method':
        paired_deltas.append(0.0)
        continue
    abl = np.array(results[n]) * 100
    delta = abl - full_per_seed
    paired_deltas.append(np.mean(delta))

# 画图 (保留 95% CI 误差棒 + Δ, 删除 p-value)
fig, ax = plt.subplots(figsize=(10, 5.5))
x = np.arange(len(names))
colors = ['#cccccc' if n != 'Full Method' else '#e41a1c' for n in names]
bars = ax.bar(x, means, yerr=ci95, color=colors, edgecolor='black', linewidth=0.8,
              capsize=4, width=0.65, error_kw={'lw': 1.5})
bars[full_idx].set_edgecolor('red')
bars[full_idx].set_linewidth(2.5)

# 柱顶标签: mean + Δ vs Full (无 p-value)
for i, (m, c, dlt) in enumerate(zip(means, ci95, paired_deltas)):
    if names[i] == 'Full Method':
        ax.text(i, m + c + 0.15, f'{m:.1f}', ha='center', va='bottom',
                fontsize=13, fontweight='bold', color='red')
    else:
        sign = '+' if dlt >= 0 else ''
        ax.text(i, m + c + 0.15, f'{m:.1f}\n({sign}{dlt:.2f})',
                ha='center', va='bottom', fontsize=9, color='black')

ax.set_xticks(x)
ax.set_xticklabels([short.get(n, n) for n in names], fontsize=11, rotation=0)
ax.axhline(means[full_idx], color='red', linestyle=':', alpha=0.4, linewidth=1)
ax.set_ylabel('Target receiver accuracy (%)', fontsize=11)
ax.set_xlabel('Ablation setting (paired Δ vs Full)', fontsize=11)
title = (f'Figure 9: Joint loss ablation study\n'
         f'5 ablations 15ep + Full Method 15ep, inner_steps={inner}\n'
         f'K={K}, {n_seeds} seeds, mean ± 95% CI')
ax.set_title(title, fontsize=11)
y_lo = min(means - ci95) - 0.5
y_hi = max(means + ci95) + 1.0
ax.set_ylim(y_lo, y_hi)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(SAVE, dpi=200, bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'  [OK] fig 9 已保存: {SAVE}')
print(f'  数据 (mean ± 95% CI, paired Δ vs Full):')
for n, m, s, ci, dlt in zip(names, means, stds, ci95, paired_deltas):
    marker = ' [FULL]' if n == 'Full Method' else ''
    print(f'    {n:18s}  {m:6.2f}% ± 95%CI {ci:.2f}%  Δ={dlt:+.2f}%{marker}')
