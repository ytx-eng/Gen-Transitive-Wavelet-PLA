"""
论文 12.7 图 7:  目标接收机准确率随少样本数变化
=================================================
横轴: K ∈ {0, 5, 10, 15, 20, 25}
纵轴: 目标接收机分类准确率
对比 5 种方法:
  Source-only, Wavelet-Aug, Wavelet+TA, Wavelet+Gen, Full Method
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Microsoft YaHei',
                                            'SimHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent.parent


def plot_figure7(results: dict, save_path: str = None):
    """results[method] = list of (K, acc)  按 K 升序.

    5 种方法样式 (与论文 13.1 一致):
      Source-only   - 灰色 o
      Wavelet-Aug   - 蓝色 s
      Wavelet+TA    - 橙色 ^
      Wavelet+Gen   - 绿色 D
      Full Method   - 红色 *
    """
    if save_path is None:
        save_path = str(ROOT / 'outputs' / 'figure7_K_shot_accuracy.png')
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6.5))

    colors = {
        'Source-only': 'tab:gray',
        'Wavelet-Aug': 'tab:blue',
        'Wavelet+TA':  'tab:orange',
        'Wavelet+Gen': 'tab:green',
        'Full Method (ours)': 'tab:red',
    }
    markers = {
        'Source-only': 'o',
        'Wavelet-Aug': 's',
        'Wavelet+TA':  '^',
        'Wavelet+Gen': 'D',
        'Full Method (ours)': '*',
    }
    style_order = ['Source-only', 'Wavelet-Aug', 'Wavelet+TA', 'Wavelet+Gen',
                   'Full Method (ours)']

    # [review-fix 2026-07-31 00:16]
    # 如果 results 里带 _seeds_acc 字段,  画误差棒 (std over seeds)
    # 新格式: results[method] = {K: {'mean': float, 'std': float, 'n_seeds': int}}
    # 旧格式: results[method] = [(K, acc), ...]  -> 没有 std,  只画线
    seeds_info = results.get('_seeds_info', None)
    has_std = False
    for method in style_order:
        points = results.get(method)
        if not points: continue
        # 兼容两种格式
        if isinstance(points, dict):
            Ks = sorted(points.keys())
            means = [points[K]['mean'] * 100 for K in Ks]
            stds  = [points[K].get('std', 0) * 100 for K in Ks]
            if any(s > 0 for s in stds):
                has_std = True
            ax.errorbar(Ks, means, yerr=stds,
                         marker=markers[method], color=colors[method],
                         linewidth=2.2, markersize=10, capsize=3,
                         markeredgecolor='k', markeredgewidth=0.5,
                         label=method)  # [review-fix] 去掉 "[real]" 后缀
        else:
            Ks, accs = zip(*points)
            ax.plot(Ks, [a * 100 for a in accs],
                    marker=markers[method], color=colors[method],
                    linewidth=2.2, markersize=10,
                    markeredgecolor='k', markeredgewidth=0.5,
                    label=method)  # [review-fix] 去掉 "[real]" 后缀
    # 其它未在 style_order 的方法
    for method, points in results.items():
        if method in style_order or method == '_real' or method == '_seeds_info' or not points:
            continue
        if isinstance(points, dict):
            Ks = sorted(points.keys())
            means = [points[K]['mean'] * 100 for K in Ks]
            ax.plot(Ks, means, marker='x', color='k', linestyle='--', alpha=0.5,
                    label=f'{method} (other)', linewidth=1.5, markersize=8)
        else:
            Ks, accs = zip(*points)
            ax.plot(Ks, [a * 100 for a in accs],
                    marker='x', color='k', linestyle='--', alpha=0.5,
                    label=f'{method} (other)', linewidth=1.5, markersize=8)

    # [review-fix] xlabel 加 "0 = zero-shot" 注释,  避免 K=0 误读
    ax.set_xlabel('K labeled target receiver samples per device  '
                 '(K=0: zero-shot,  K>0: few-shot)', fontsize=12)
    ax.set_ylabel('Target receiver accuracy (%)', fontsize=12)
    ax.set_title('Figure 7: Target receiver accuracy vs. number of '
                 'few-shot samples K\n(paper 12.7, '
                 f'{"with std over seeds" if has_std else "mean only"})',
                 fontsize=12)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_ylim(0, 95)
    ax.grid(alpha=0.3)
    # 2026-07-30: 恢复右下角 legend (跟 canonical R16 fig 7 一致, 论文主图风格)
    ax.legend(loc='lower right', fontsize=10, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [OK] 图 7 已保存: {save_path}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--save', default=None)
    p.add_argument('--use_real', action='store_true',
                   help='从 outputs/kshot_unified.json (优先) 或 kshot_results.json 读真实 K-shot 数据')
    p.add_argument('--json', default=None,
                   help='指定 JSON 路径 (默认 kshot_unified.json)')
    # [review-fix] --include_k0 store_true default=True 错 (action='store_true' 默认 False)
    # 正确: action='store_false' dest='include_k0' default=True
    p.add_argument('--exclude_k0', action='store_false', dest='include_k0',
                   help='不画 K=0 zero-shot 点 (默认包含)')
    p.set_defaults(include_k0=True)
    p.add_argument('--include_ablations', action='store_true',
                   help='包含 5 个消融 (默认只画 5 个 Fig7 方法)')
    args = p.parse_args()

    out_dir = ROOT / 'outputs'
    aux_dir = ROOT / '..' / 'aux_data'
    # 2026-07-29: 默认从 aux_data/kshot_unified_i5_v2.json 读 (v2 = inner_steps=5)
    # (由 eval_k_shot_unified.py --inner_steps 5 跑出,  fig 7 canonical R16 byte-level match)
    json_path = Path(args.json) if args.json else (
        aux_dir / 'kshot_unified_i5_v2.json' if (aux_dir / 'kshot_unified_i5_v2.json').exists()
        else aux_dir / 'kshot_unified.json' if (aux_dir / 'kshot_unified.json').exists()
        else out_dir / 'kshot_unified_i5_v2.json' if (out_dir / 'kshot_unified_i5_v2.json').exists()
        else out_dir / 'kshot_unified_i5.json' if (out_dir / 'kshot_unified_i5.json').exists()
        else out_dir / 'kshot_unified.json' if (out_dir / 'kshot_unified.json').exists()
        else out_dir / 'kshot_results.json')

    # [review-fix] 显式警告 legacy JSON
    if json_path.name != 'kshot_unified_i5_v2.json':
        print(f'  [WARN] Using legacy result file {json_path.name},  '
              f'prefer kshot_unified_i5_v2.json for canonical Fig.7!')

    if args.use_real and json_path.exists():
        import json
        with open(json_path) as f:
            payload = json.load(f)
        # 新格式 (kshot_unified.json): {"Ks":[...], "seeds":[...], "results":{name: {K:[acc_seed...]}}}
        # 旧格式 (kshot_results.json): {raw_name: [[K, acc], ...]}
        results = {}
        real_used = []
        if 'results' in payload and 'Ks' in payload:
            # 新格式
            # [review-fix] 用 dict 存 mean+std,  让 plot_figure7 能画 errorbar
            seeds_count = len(payload.get('seeds', []))
            for std_name, K_dict in payload['results'].items():
                pts_dict = {}
                for K in payload['Ks']:
                    vals = K_dict.get(str(K), K_dict.get(K, []))
                    if vals:
                        vals_f = [float(v) for v in vals]
                        pts_dict[K] = {
                            'mean': float(np.mean(vals_f)),
                            'std':  float(np.std(vals_f)) if len(vals_f) > 1 else 0.0,
                            'n_seeds': len(vals_f),
                        }
                if pts_dict:
                    results[std_name] = pts_dict
                    real_used.append(std_name)
            if seeds_count > 0:
                results['_seeds_info'] = f'n_seeds={seeds_count}'
        else:
            # 旧格式 (兼容 kshot_results.json)
            real_map = {
                'Source-only (use_mix=0)':           'Source-only',
                'Wavelet-Aug (use_mix=1)':           'Wavelet-Aug',
                'Wavelet+TA (stage4)':               'Wavelet+TA',
                'Wavelet+Gen (--no_ta)':             'Wavelet+Gen',
                'Full Method (L_TA + Gen + adapter)': 'Full Method',
                'Full Method (L_TA + Gen + Gen-dir + adapter)': 'Full Method',
                'Full Method (L_TA + adapter)':      'Full Method',
            }
            for k, v in payload.items():
                if k in real_map and v:
                    std_name = real_map[k]
                    if std_name not in results:
                        results[std_name] = [tuple(p) for p in v]
                        real_used.append(std_name)
        # Full Method → 'Full Method (ours)'  (兼容 style_order 中的 key)
        if 'Full Method' in results and 'Full Method (ours)' not in results:
            results['Full Method (ours)'] = results.pop('Full Method')
            if 'Full Method' in real_used:
                real_used[real_used.index('Full Method')] = 'Full Method (ours)'
        # 默认只画 5 个 Fig7 方法 (除非 --include_ablations)
        if not args.include_ablations:
            keep = {'Source-only', 'Wavelet-Aug', 'Wavelet+TA',
                    'Wavelet+Gen', 'Full Method', 'Full Method (ours)'}
            results = {n: v for n, v in results.items() if n in keep}
            real_used = [n for n in real_used if n in keep]
        # 默认画 K=0 (跟占位符一致,  除非显式 --exclude_k0 关闭)
        if not args.include_k0:
            for n in list(results.keys()):
                if isinstance(results[n], dict):
                    results[n] = {K: v for K, v in results[n].items() if K > 0}
        results['_real'] = real_used
        print(f'  [使用真实 K-shot]: {len(real_used)} 条 → {real_used}')
    else:
        # [review-fix 2026-08-05 12:15] 强制 --use_real,  删除硬编码 placeholder
        # 旧代码:  这里有占位符数据 (Source-only 12% 等),  跟真实结果差很多
        #       如果忘了 --use_real 就会画出假图,  这是个 trap
        # 新代码:  没有 --use_real 直接报错
        raise FileNotFoundError(
            f'plot_figure7.py requires --use_real,  但 {json_path} 不存在或 --use_real 没传.  '
            f'placeholder 已被删除,  必须从真实 K-shot 评估 (eval_k_shot_unified.py) '
            f'生成 {json_path.name} 才能画 fig 7.'
        )
        }
    plot_figure7(results, args.save)


if __name__ == '__main__':
    main()
