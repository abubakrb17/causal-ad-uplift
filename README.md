# Causal Marketing Uplift & Multimodal Ad Creative Analyzer

End-to-end applied ML decision engine combining **Causal Uplift Modeling** (`S`, `T`, `X`, and cross-fitted `DR` meta-learners on the 64,000-row Hillstrom RCT) with a **Multimodal Vision Ad Creative Auditor** (Pillow pixel telemetry + `gemini-3.5-flash-lite` structured extraction + deterministic ad-policy guardrails) and a **fail-closed Campaign Budget Allocator**.

## System Architecture

```text
Hillstrom 64k RCT                     Ad Creative Assets (PNG/JPG/WEBP)
       │                                              │
       ▼                                              ├─► Pillow / NumPy Pixel Telemetry (<15ms, $0)
Randomization Gates (SRM + SMD)                       │   (placements, RMS contrast, Laplacian blur)
       │                                              │
       ▼                                              └─► Gemini Vision (gemini-3.5-flash-lite)
Meta-Learners (S / T / X / Cross-Fitted DR)               Strict Pydantic v2 Schema (extra="forbid")
       │                                                              │
       ▼                                                              ▼
Qini / AUUC + Ex-Ante Profit Policy                  Deterministic Guardrails (APPROVED / REVISION / REJECTED)
       │                                                              │
       └──────────────────────► Unified Budget Allocator ◄────────────┘
                                (Fail-Closed Kill-Switch + Holdout RCT Profit Check)
                                                  │
                                                  ▼
                                  Streamlit Decision Studio (app.py)
```

## Verified Benchmark Highlights

### 1. Experiment Validity Audit (Hillstrom 64k RCT)
- **Sample Ratio Mismatch (SRM):** 3-arm 1/3 split passed ($\chi^2 = 0.2025,\ p = 0.9037,\ \alpha = 0.001$).
- **Covariate Balance:** All 11 numeric + one-hot features balanced ($\max \vert{}\text{SMD}\vert{} = 0.0088 < 0.10$).
- **Global ATE Baseline (`Any E-Mail` vs. `No E-Mail`):** `+6.09 pp` visit (`+57.4%` rel lift), `+0.50 pp` conversion (`+86.5%`), `+$0.60` spend (`+91.4%`). `Mens E-Mail` (`+7.66 pp` visit) nearly doubles `Womens E-Mail` (`+4.52 pp`).

### 2. Outcome-Density & Meta-Learner Audit (`evals/results/uplift_v1/`)
Holdout evaluation on `Any E-Mail` vs. `No E-Mail` (67/33 split; `44,800` train / `19,200` holdout, jointly stratified on `treatment + visit + conversion`, `seed=42`):

| Outcome | Positive Density | Best Learner | Holdout ATE | Qini Gain | Uplift@20% | Decile $\rho$ | Key Finding |
|---|---:|---|---:|---:|---:|---:|---|
| `visit` | 14.68% | **X-Learner** | `+0.0610` | `+44.77` | `+0.0892` | `+0.491` | Propensity-weighted Stage 2 handles 67/33 arm imbalance cleanly |
| `conversion` | 0.90% | **S-Learner** | `+0.0051` | `+7.36` | `+0.0083` | `+0.770` | Pooling rare positives inside one regularized tree beats 2-model variance |
| `spend` | 0.90% | **X-Learner** | `+$0.4114` | `+1,443.24` | `+$0.7824` | `+0.685` | Avoids AIPW inverse-propensity outliers (DR-Learner collapses to `-734.00`) |

### 3. Ex-Ante Profit Policy (`visit` holdout, $N = 19{,}200$)
Decision rule: target customer $i$ iff $\hat{\tau}(x_i) \ge \tau^* = c_{\text{contact}} / V_{\text{visit}}$ (no holdout peeking).

| Channel Economics | Break-Even Lift | Treat-All Net Profit | Best Model (Ex-Ante) | Targeted % | Ex-Ante Net Profit | Gain vs. Treat-All |
|---|---:|---:|---|---:|---:|---:|
| **Email (`$0.10`/contact)** | `+3.59 pp` | `+$1,339.73` | **DR-Learner** | `99.4%` | `+$1,358.13` | `+$18.40` |
| **Paid Ad / SMS (`$0.20`/contact)** | `+7.18 pp` | **`-$580.27`** | **DR-Learner** | `10.3%` | **`+$234.11`** | **`+$814.38`** |

### 4. Multimodal Creative Guardrails & Unified Allocator (`evals/results/creative_v1/`)
- **Hybrid Vision + Pixel Layer (`gemini-3.5-flash-lite`, ~$0.00024/creative):** Pillow catches non-standard aspect ratios (`4:1`) and severe blur (`sharpness = 1.1`) in `<15 ms` at `$0`; Gemini Vision catches semantic ad-policy violations (`prohibited_medical`, `unrealistic_claim`, `misleading_urgency`) on pixel-clean assets.
- **Unified Allocation (`$400` Paid Ad cap, DR-Learner):** Routes 100% of spend (`2,000` top Persuadables, `10.4%`) to `01_clean_mens_offer_1x1.png` (`1.050x`), locks all 3 non-compliant/spec-broken assets at `$0.00`, and delivers **`+$232.27` realized holdout RCT profit** (`+11.35 pp` empirical lift, `+58.1%` ROI).
- **Fail-Closed Kill-Switch:** When zero approved creatives exist, the allocator halts with `HALTED_NO_APPROVED_CREATIVES` and `$0.00` spend.

## Project Structure

```text
causal-ad-uplift/
├── app.py                              # 3-tab Streamlit Decision Studio
├── pyproject.toml                      # Package metadata & dependencies
├── src/causal_uplift/
│   ├── config.py                       # Paths, model IDs & CampaignEconomics schema
│   ├── data.py                         # Reproducible Hillstrom downloader & strict validators
│   ├── experiment.py                   # Chi-Square SRM, SMD covariate balance & Welch ATE
│   ├── learners.py                     # S-Learner, T-Learner, X-Learner & cross-fitted DR-Learner
│   ├── segmentation.py                 # 4-quadrant segmentation (Persuadables / Sure Things / Lost Causes / Sleeping Dogs)
│   ├── metrics.py                      # Qini curve, Radcliffe Qini Coef, Uplift@K & decile calibration
│   ├── policy.py                       # Break-even CATE & ex-ante profit policy evaluator
│   ├── creative_schemas.py             # Strict Pydantic v2 PixelTelemetry & CreativeVisionAudit contracts
│   ├── pixel_telemetry.py              # Local Pillow/NumPy placement, contrast, brightness & blur telemetry
│   ├── creative_analyzer.py            # Gemini Vision structured client + token/latency/cost tracking
│   ├── guardrails.py                   # Deterministic hard-block / soft-warn compliance & readiness engine
│   └── allocator.py                    # Unified Uplift x Creative budget allocator with fail-closed kill-switch
├── scripts/
│   ├── run_uplift_benchmark.py         # Reproduces evals/results/uplift_v1/
│   ├── generate_sample_creatives.py    # Generates 4 diagnostic test creatives in data/creatives/
│   └── run_creative_audit.py           # Reproduces evals/results/creative_v1/
├── evals/results/
│   ├── uplift_v1/                      # Versioned causal uplift JSON & Markdown scorecards
│   └── creative_v1/                    # Versioned multimodal creative audit JSON & Markdown reports
└── tests/                              # 29 offline unit tests (synthetic DGPs + mocked Vision API)
```

## Quickstart

```zsh
# 1. Create virtual environment & install package
python3 -m venv .venv && source .venv/bin/activate
pip install --prefer-binary --only-binary=cryptography -e ".[dev]"

# 2. Configure API key (only needed for live Vision audits)
cp .env.example .env
# Add GEMINI_API_KEY=... to .env

# 3. Run offline test suite (29 tests, $0, <10s)
pytest -v

# 4. Reproduce versioned evaluation artifacts
python scripts/run_uplift_benchmark.py
python scripts/run_creative_audit.py

# 5. Launch interactive Decision Studio
streamlit run app.py
```
