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
| Stage 4 原始模型 | 94.71% | 40.80% | 0.0065 | 0.5000 |
| + 子带检测 | 95.21% | 39.80% | 0.0102 | 0.4971 |
| + 原型门控 | 95.71% | 40.30% | 0.0097 | 0.5132 |
| + TA 一致性 | 96.21% | 25.30% | 0.0066 | 0.7148 |
| Full Method | 96.71% | 26.50% | 0.0051 | 0.6934 |

## Table 3  Collusion-Driven Impersonation (5 methods x 4 metrics)
| Method | Clean ACC (real val) | Single-RX ISR (calib) | Multi-RX ISR (calib) | FAR (calib) |
|---|---|---|---|---|
| CE baseline | 91.60% | 72.08% | 52.90% | 6.01% |
| Wavelet-Aug | 91.43% | 62.62% | 43.22% | 5.17% |
| Wavelet+TA | 96.80% | 45.60% | 27.42% | 3.65% |
| Wavelet+Gen | 96.80% | 28.87% | 11.65% | 2.17% |
| Full Method | 96.90% | 17.93% | 1.17% | 1.19% |
