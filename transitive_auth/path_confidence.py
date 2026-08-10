"""
路径置信度工具 (论文 6.2)
=========================
提供:
- max_path_confidence(edges, dev, src, tgt, receivers, max_hop) -> tensor
  等价于 TransitiveAuthGraph.transitive_confidence, 但支持 list 输出所有候选路径
- confidence_above_threshold(edges, dev, src, tgt, threshold) -> bool
  用于阶段 4 周期性剔除低置信度边 (Algorithm 1 第 15 行)
- max_path_confidence_dp(...) : DP 版本, O(N² * max_hop) 替代 O(N!) 全路径枚举
"""
from __future__ import annotations
from typing import Dict, List, Tuple, Optional

import torch


def _default_device(edges: Optional[Dict] = None) -> torch.device:
    """取 edges 张量的 device, 没有则默认 CPU."""
    if edges:
        for v in edges.values():
            if torch.is_tensor(v):
                return v.device
    return torch.device('cpu')


def enumerate_paths(receivers: List[int], src: int, tgt: int,
                    max_hop: int = 2) -> List[List[int]]:
    """枚举从 src 到 tgt、长度 ≤ max_hop 的所有简单路径.

    路径节点数 N 与跳数关系: hops = N - 1
    条件 len(path) > max_hop  ⇔  hops >= max_hop
    → 在 cur==tgt 时 已加入 max_hop 跳的合法路径 (如 max_hop=2, path=[s,m,t] len=3)
    → 继续扩展前 拦截 (避免 3 跳路径)
    """
    paths: List[List[int]] = []

    def _dfs(cur, path):
        if cur == tgt and len(path) > 1:
            paths.append(list(path))
            return
        if len(path) > max_hop:
            return
        for nxt in receivers:
            if nxt in path:
                continue
            _dfs(nxt, path + [nxt])

    _dfs(src, [src])
    return paths


def path_confidence(
        edges: Dict[Tuple[int, int, int], torch.Tensor],
        dev: int,
        path: List[int],
) -> torch.Tensor:
    """公式 37: 沿路径的置信度乘积 (device 跟随 edges 第一个张量)."""
    if len(path) < 2:
        return torch.tensor(1.0, device=_default_device(edges))
    device = _default_device(edges)
    prod = torch.tensor(1.0, device=device)
    for s, t in zip(path[:-1], path[1:]):
        v = edges.get((dev, s, t), torch.tensor(0.0, device=device))
        prod = prod * v
    return prod


def max_path_confidence(
        edges: Dict[Tuple[int, int, int], torch.Tensor],
        dev: int,
        src: int,
        tgt: int,
        receivers: List[int],
        max_hop: int = 2,
) -> torch.Tensor:
    """公式 38: 限制长度下, 最大路径置信度 (DFS 枚举, 适合 N<=10 小图)."""
    if src == tgt:
        return torch.tensor(1.0, device=_default_device(edges))
    paths = enumerate_paths(receivers, src, tgt, max_hop)
    if not paths:
        return torch.tensor(0.0, device=_default_device(edges))
    vals = [path_confidence(edges, dev, p) for p in paths]
    return torch.stack(vals).max()


def max_path_confidence_dp(
        edges: Dict[Tuple[int, int, int], torch.Tensor],
        dev: int,
        src: int,
        tgt: int,
        receivers: List[int],
        max_hop: int = 2,
) -> torch.Tensor:
    """公式 38 的 DP 实现, O(R² * max_hop) 替代 O(R!) 全路径枚举.

    状态:  dp[step][r] = 走 step 步到达 r 的最大置信度
    转移:  dp[step+1][t] = max over s in dp[step]: dp[step][s] * edge[s, t]
    结果:  max over step in [1, max_hop]: dp[step][tgt]

    适用:  接收机数 N>=10 时 (e.g. 18 rx) 显著快于 DFS 枚举

    实现:  全张量化, 0 张量表示"未到达", 避免 Python 标量与 tensor 互转.
           不可达掩码: dp[..., r] == 0 且 r 之前未到过 (用 visited 张量隔离)
    """
    if max_hop < 1:
        raise ValueError(
            f"max_hop must be >= 1, got {max_hop!r}. "
            f"传 0 / 负数会跳过整个 DP, 静默返回 0 路径, 训练时路径筛选失效.")
    if src == tgt:
        return torch.tensor(1.0, device=_default_device(edges))
    device = _default_device(edges)
    R = len(receivers)
    rx2idx = {r: i for i, r in enumerate(receivers)}
    src_i, tgt_i = rx2idx[src], rx2idx[tgt]
    # dp[step, r] tensor,  step ∈ [0, max_hop], r ∈ [0, R)
    # init: dp[0, src] = 1.0, 其它位置 0
    dp = torch.zeros(max_hop + 1, R, device=device)
    dp[0, src_i] = 1.0
    for step in range(max_hop):
        # 当前步的所有非零状态
        cur = dp[step]                                 # (R,)
        # edge[cur_r, nxt_r] 矩阵
        edge_mat = torch.zeros(R, R, device=device)
        for i, rs in enumerate(receivers):
            for j, rt in enumerate(receivers):
                if i == j:
                    continue
                v = edges.get((dev, rs, rt))
                if v is not None:
                    edge_mat[i, j] = v
        # 转移:  dp[step+1, nxt] = max over s: dp[step, s] * edge[s, nxt]
        nxt = cur.unsqueeze(1) * edge_mat              # (R, R)
        dp[step + 1] = nxt.max(dim=0).values
    # 取 step ∈ [1, max_hop] 达到 tgt 的最大置信度
    # 排除 step=0 (src 自身 1.0), 排除未到达的 0
    target_col = dp[1:, tgt_i]
    reached = target_col > 0
    if not reached.any():
        return torch.tensor(0.0, device=device)
    return target_col[reached].max()


def confidence_above_threshold(
        edges: Dict[Tuple[int, int, int], torch.Tensor],
        dev: int,
        src: int,
        tgt: int,
        threshold: float,
        max_hop: int = 1,
        receivers: Optional[List[int]] = None,
) -> bool:
    """阶段 4 周期性剔除低置信度边 (Algorithm 1 第 15 行).

    判断设备 dev 在 src → tgt 间的最大传递置信度 (≤ max_hop 跳)
    是否 ≥ threshold. 用于 step 间隔的边权筛选.

    Parameters
    ----------
    max_hop : int, default 1
        1 (默认) = 只看直接边 a_{s,t}
        2 / 3    = 看 max(a_{s,t}, max_m a_{s,m}·a_{m,t}, ...)
        消融实验可验证不同路径长度的边筛选效果, 不需改核心代码.
    receivers : List[int], optional
        max_hop>=2 必传, 给 DP 提供节点集合.
        缺省从 edges 推断: 该 dev 出现过的所有 src ∪ tgt 接收机.

    公式 38:  ã = max over step ≤ max_hop: dp[step, tgt]
    """
    if max_hop < 1:
        raise ValueError(f"max_hop must be >= 1, got {max_hop!r}")
    if (dev, src, tgt) not in edges:
        return False
    # max_hop=1: 直接边 (快路径, 不走 DP)
    if max_hop == 1:
        a_st = edges[(dev, src, tgt)].item()
        return a_st >= threshold
    # max_hop≥2: 走 DP,  需要 receivers 集合
    if receivers is None:
        receivers = sorted({s for (d, s, _) in edges if d == dev}
                           | {t for (d, _, t) in edges if d == dev})
    if not receivers or src not in receivers or tgt not in receivers:
        # src/tgt 不在 receivers 集合内, 退化为直接边
        return edges[(dev, src, tgt)].item() >= threshold
    c = max_path_confidence_dp(edges, dev, src, tgt, receivers, max_hop=max_hop)
    return c.item() >= threshold


if __name__ == '__main__':
    rxs = [0, 1, 2, 3]
    paths = enumerate_paths(rxs, 0, 3, max_hop=2)
    print(f'0->3 路径 (max_hop=2): {paths}')
    paths3 = enumerate_paths(rxs, 0, 3, max_hop=3)
    print(f'0->3 路径 (max_hop=3): {paths3}')

    edges = {
        (0, 0, 1): torch.tensor(0.8),
        (0, 1, 3): torch.tensor(0.6),
        (0, 0, 2): torch.tensor(0.4),
        (0, 2, 3): torch.tensor(0.9),
        (0, 0, 3): torch.tensor(0.3),
    }
    c_dfs = max_path_confidence(edges, 0, 0, 3, rxs, max_hop=2)
    c_dp = max_path_confidence_dp(edges, 0, 0, 3, rxs, max_hop=2)
    print(f'max_path_confidence(0->3, hop<=2) DFS = {c_dfs.item():.4f}')
    print(f'max_path_confidence(0->3, hop<=2) DP  = {c_dp.item():.4f}')
    assert abs(c_dfs.item() - c_dp.item()) < 1e-6, 'DFS 和 DP 结果必须一致'

    # 边界: 不可达 (1->2 在 edges 里没,  因为只定义了 (0,*,*))
    c_unreach = max_path_confidence_dp(edges, 0, 1, 2, rxs, max_hop=2)
    print(f'不可达 (1->2) DP  = {c_unreach.item():.4f}')
    assert c_unreach.item() == 0.0, f'1->2 不可达应返回 0.0, got {c_unreach.item()}'

    # 边界: 1-跳直达 (max_hop=1 退化为直接边)
    c_1hop = max_path_confidence_dp(edges, 0, 0, 3, rxs, max_hop=1)
    print(f'1-跳 (0->3) DP    = {c_1hop.item():.4f}  (应等于直接边 0.3)')
    assert abs(c_1hop.item() - 0.3) < 1e-6

    # Algorithm 1 第 15 行 边权筛选
    keep = confidence_above_threshold(edges, 0, 0, 3, threshold=0.5)
    # (0,0,3) = 0.3 < 0.5,  应 drop
    assert not keep, f'0.3 < 0.5 应被剔除, 实际 keep={keep}'
    must_drop = not confidence_above_threshold(edges, 0, 0, 3, threshold=0.5)
    assert must_drop, f'0.3 < 0.5 必须 drop, 实际 must_drop={must_drop}'
    keep_high = confidence_above_threshold(edges, 0, 0, 1, threshold=0.5)
    # (0,0,1) = 0.8 >= 0.5,  应 keep
    assert keep_high
    print(f'Algorithm 1 边权筛选: a_{{0,1}}=0.8 keep={keep_high},  '
          f'a_{{0,3}}=0.3 drop={not keep}')

    # max_hop 参数验证 (1-跳 / 2-跳 / 3-跳)
    # 1-跳: a_{0,3} = 0.3, 0.3 < 0.4, drop
    # 2-跳: max(0.3, 0.4*0.9, 0.8*0.6) = max(0.3, 0.36, 0.48) = 0.48, 0.48 >= 0.4, keep
    keep_1hop = confidence_above_threshold(edges, 0, 0, 3, threshold=0.4, max_hop=1)
    keep_2hop = confidence_above_threshold(edges, 0, 0, 3, threshold=0.4, max_hop=2)
    keep_3hop = confidence_above_threshold(edges, 0, 0, 3, threshold=0.4, max_hop=3)
    assert not keep_1hop, f'1-跳 a=0.3 < 0.4 应 drop, 实际 keep={keep_1hop}'
    assert keep_2hop, f'2-跳 max=0.48 >= 0.4 应 keep, 实际 keep={keep_2hop}'
    assert keep_3hop, f'3-跳 (同 2 跳) max=0.48 >= 0.4 应 keep, 实际 keep={keep_3hop}'
    print(f'  max_hop=1 drop / max_hop=2 keep / max_hop=3 keep: ✓')

    # max_hop 非法值
    try:
        confidence_above_threshold(edges, 0, 0, 3, threshold=0.0, max_hop=0)
        print('  [FAIL] max_hop=0 应抛 ValueError')
    except ValueError as e:
        print(f'  max_hop=0 拦截: ValueError ✓')

    # DP max_hop 非法值
    try:
        max_path_confidence_dp(edges, 0, 0, 3, rxs, max_hop=0)
        print('  [FAIL] DP max_hop=0 应抛 ValueError')
    except ValueError as e:
        print(f'  DP max_hop=0 拦截: ValueError ✓')

    # 缺边应返回 False
    missing = confidence_above_threshold(edges, 0, 3, 0, threshold=0.0)
    assert not missing
    print('  缺边保护: OK')

    print('[OK] path_confidence 单元测试通过')
