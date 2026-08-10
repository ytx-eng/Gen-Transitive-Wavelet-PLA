"""
Part 7 评估主入口
=================
用法:
  python eval/run_evaluations.py                    # 跑全部 6 个图(占位结果)
  python eval/run_evaluations.py --figure 7         # 跑单个图
  python eval/run_evaluations.py --use_ckpt         # 用 stage 1/4 真实模型替换占位
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--figure', type=int, default=None,
                   help='7/8/9/10/11/12 / None=all')
    p.add_argument('--use_ckpt', action='store_true',
                   help='尝试用 stage1/4 真实模型替换占位')
    args = p.parse_args()

    figures = args.figure and [args.figure] or [7, 8, 9, 10, 11, 12]
    if 7 in figures:
        print('\n>>> 图 7: K-shot 准确率曲线')
        from eval.plot_figure7 import main as f7; f7()
    if 8 in figures:
        print('\n>>> 图 8: 跨接收机迁移矩阵')
        from eval.plot_figure8 import main as f8; f8()
    if 9 in figures:
        print('\n>>> 图 9: 联合损失消融')
        from eval.plot_figure9 import main as f9; f9()
    if 10 in figures:
        print('\n>>> 图 10: 生成样本数量 vs 性能')
        from eval.plot_figure10 import main as f10; f10()
    if 11 in figures:
        print('\n>>> 图 11: ROC / DET')
        from eval.plot_figure11 import main as f11; f11()
    if 12 in figures:
        print('\n>>> 图 12: t-SNE')
        from eval.plot_figure12 import main as f12; f12()
    print(f'\n[OK] 图 {figures} 全部完成. 输出在 outputs/')


if __name__ == '__main__':
    main()
