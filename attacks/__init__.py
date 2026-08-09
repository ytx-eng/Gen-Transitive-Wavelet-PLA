"""
Adversarial Robustness Suite for Gen-Transitive Wavelet PLA
==========================================================

Reference: D:\\临时\\攻击模型.pdf
  - 第 2 类: Explanation-Guided Backdoor Attack (WPT trigger)
  - 第 3 类: Data-Free Backdoor Attack (no-data trigger / checkpoint poison)
  - 第 5 类: Collusion-Driven Impersonation Attack (multi-RX collusion)

公共接口
--------
- wavelet_trigger.py        第 2 类触发器 + 投毒
- datafree_backdoor.py      第 3 类无数据触发器
- collusion_impersonation.py 第 5 类协同冒充
- defense_detector.py       4 层防御检测模块
- attack_eval.py            统一指标 (Clean ACC / ASR / Cross-RX ASR / Reject Rate)
- run_explanation_backdoor.py  入口 1
- run_datafree_backdoor.py     入口 2
- run_collusion_impersonation.py 入口 3
"""
