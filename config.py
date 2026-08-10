"""
全局配置加载工具
[review-fix 2026-08-04 23:30] yaml 集中放 paper_bundle_v1/configs/ 根目录
  - 旧:  code/config.py 找 code/configs/,  core/config.py 找 core/configs/
        两个 config.py 各自找不同子目录,  容易丢
  - 新:  都找 paper_bundle_v1/configs/wisig_gen_transitive.yaml (相对 bundle 根)
        单一来源,  不会因为 sys.path 不同而找不到
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Any, Dict
import yaml


def _find_yaml_path() -> str:
    """[review-fix 2026-08-04] 集中找 yaml:  paper_bundle_v1/configs/wisig_gen_transitive.yaml
    从当前 config.py 所在位置往上级找 2 层 (code/config.py -> paper_bundle_v1/,  core/config.py 也类似)
    """
    # 候选路径 (按优先级)
    candidates = [
        # 1) 当前文件 parent.parent/configs/  (无论 code/config.py 还是 core/config.py,
        #    parent.parent 都是 paper_bundle_v1/)
        Path(__file__).resolve().parent.parent / 'configs' / 'wisig_gen_transitive.yaml',
        # 2) 旧路径兼容 (code/configs/,  core/configs/)
        Path(__file__).resolve().parent / 'configs' / 'wisig_gen_transitive.yaml',
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    raise FileNotFoundError(
        f'找不到 wisig_gen_transitive.yaml,  尝试过: '
        f'{[str(c) for c in candidates]}.  '
        f'请把 yaml 放到 paper_bundle_v1/configs/ 下.')


def load_config(config_path: str = None) -> Dict[str, Any]:
    """加载 yaml 配置, 返回 dict.

    2026-07-30: 支持 WISIG_DATA_ROOT 环境变量覆盖 data.root,  方便 main.py
    集中控制数据路径,  不需要改 yaml 文件.

    [review-fix 2026-08-04 23:30] yaml 集中放 paper_bundle_v1/configs/ 根目录
    """
    if config_path is None:
        config_path = _find_yaml_path()
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    # 环境变量覆盖 (优先级: CLI > env > yaml)
    env_root = os.environ.get('WISIG_DATA_ROOT')
    if env_root:
        cfg.setdefault('data', {})['root'] = env_root
    return cfg


def make_ckpt_dir(root: str) -> Path:
    p = Path(root) / 'checkpoints'
    p.mkdir(parents=True, exist_ok=True)
    return p
