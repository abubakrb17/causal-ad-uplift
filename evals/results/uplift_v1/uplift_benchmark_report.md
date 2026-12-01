# Causal Uplift Benchmark Report (`uplift_v1`)

- **Dataset:** Hillstrom RCT (`Any E-Mail` vs. `No E-Mail`, 67/33 split)
- **Split:** `44,800` train / `19,200` holdout (jointly stratified on treatment, visit, conversion; `seed=42`)

## 1. Outcome-Density Audit

| Outcome | Density | Model | ATE | Qini Gain | Qini Coef | Uplift@20% | Decile Rho |
|---|---:|---|---:|---:|---:|---:|---:|
| visit | 14.68% | S-Learner | +0.0610 | +34.49 | +0.0215 | +0.0844 | +0.430 |
| visit | 14.68% | T-Learner | +0.0610 | +36.74 | +0.0229 | +0.0712 | +0.515 |
| visit | 14.68% | X-Learner | +0.0610 | +44.77 | +0.0279 | +0.0892 | +0.491 |
| visit | 14.68% | DR-Learner | +0.0610 | +34.53 | +0.0215 | +0.0736 | +0.394 |
| conversion | 0.90% | S-Learner | +0.0051 | +7.36 | +0.0708 | +0.0083 | +0.770 |
| conversion | 0.90% | T-Learner | +0.0051 | +1.87 | +0.0180 | +0.0084 | +0.055 |
| conversion | 0.90% | X-Learner | +0.0051 | +2.88 | +0.0277 | +0.0047 | +0.212 |
| conversion | 0.90% | DR-Learner | +0.0051 | -4.15 | -0.0399 | +0.0068 | -0.159 |
| spend | 0.90% | S-Learner | +0.4114 | +335.07 | n/a | +0.1220 | +0.042 |
| spend | 0.90% | T-Learner | +0.4114 | +315.53 | n/a | +0.3294 | -0.042 |
| spend | 0.90% | X-Learner | +0.4114 | +1443.24 | n/a | +0.7824 | +0.685 |
| spend | 0.90% | DR-Learner | +0.4114 | -734.00 | n/a | -0.0685 | -0.623 |

## 2. Ex-Ante Profit Policy (`visit` holdout)

| Channel | Model | Break-Even | Treat-All $ | Targeted % | Ex-Ante $ | Gain vs All $ | Best Grid $ |
|---|---|---:|---:|---:|---:|---:|---:|
| Email ($0.10) | S-Learner | +0.0359 | $+1,339.73 | 74.2% | $+1,132.00 | $-207.73 | $+1,339.73 (@100%) |
| Email ($0.10) | T-Learner | +0.0359 | $+1,339.73 | 76.4% | $+1,296.43 | $-43.30 | $+1,383.29 (@95%) |
| Email ($0.10) | X-Learner | +0.0359 | $+1,339.73 | 85.7% | $+1,285.21 | $-54.52 | $+1,378.36 (@95%) |
| Email ($0.10) | DR-Learner | +0.0359 | $+1,339.73 | 99.4% | $+1,358.13 | $+18.40 | $+1,350.19 (@95%) |
| Paid Ad / SMS ($0.20) | S-Learner | +0.0718 | $-580.27 | 23.7% | $+37.56 | $+617.83 | $+207.27 (@10%) |
| Paid Ad / SMS ($0.20) | T-Learner | +0.0718 | $-580.27 | 33.7% | $-128.27 | $+452.00 | $+82.32 (@10%) |
| Paid Ad / SMS ($0.20) | X-Learner | +0.0718 | $-580.27 | 40.3% | $+98.73 | $+679.00 | $+203.10 (@15%) |
| Paid Ad / SMS ($0.20) | DR-Learner | +0.0718 | $-580.27 | 10.3% | $+234.11 | $+814.38 | $+234.21 (@10%) |
