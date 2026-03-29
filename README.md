# CDC x Zerve AI Hackathon — Health Insurance Claim Prediction 🏆

**Runners-Up Solution** | Chennai Data Circle × Zerve AI Hackathon

## Problem Statement

Predict health insurance claims from **476K+ records** with **50 anonymized features**. The dataset exhibits severe class imbalance with only **3.64% positive cases**. Evaluation metric: **PR-AUC** (Precision-Recall Area Under Curve).

## Solution Overview

An iterative, ensemble-based approach combining multi-configuration gradient boosting models with careful feature engineering.

### Key Insights from EDA

- **Missing values carry massive signal** — some features showed 40% claim rate when missing vs. 3.6% baseline (11x lift)
- **Feature interaction synergies** — `feature_12` was a "synergy powerhouse" amplifying every other feature it touched
- **Feature selection > Feature creation** — aggressive V2 with 100+ features scored WORSE than focused V3 with 73 high-signal features

### Final Architecture

```
Level-1 Base Models (6 models × 2 seeds × 5 folds = 60 models)
├── CatBoost Deep & Slow (depth=8)
├── CatBoost Shallow & Fast (depth=6, higher LR)
├── CatBoost Very Deep + Regularization (depth=10)
├── CatBoost Lossguide (leaf-wise, LGB-style)
├── LightGBM with Target Encoding
└── XGBoost with Target Encoding

Level-2 Meta-Learner
└── Logistic Regression on OOF predictions (raw + rank features)
```

### Feature Engineering (73 Features)

| Category | Description |
|----------|-------------|
| **Missingness Indicators** | 6 high-lift missing value flags |
| **Interaction Features** | Missingness × numeric pairs, high-lift combos |
| **Aggregate Signals** | Cross-feature summary statistics |
| **Frequency Encoding** | For LightGBM/XGBoost categorical handling |
| **Target Encoding** | Bayesian smoothed target means |

## Results

| Version | Strategy | OOF PR-AUC |
|---------|----------|------------|
| V1 | Baseline ensemble (LGB + XGB + CatBoost) | 0.066522 |
| V2 | Aggressive feature engineering (100+ features) | Worse than V1 |
| **V3** | **Multi-config CatBoost + focused features** | **0.067129** |
| V4 | Stacking + adversarial validation + focal loss | ~0.067–0.0672 |
| V5 | Production stacking ensemble | Best blend |

**Baseline (Zerve):** 0.066397 → **Best Score: 0.067+**

> On a dataset where the theoretical ceiling is extremely low due to weak individual feature signals (best single feature: 0.048 PR-AUC), every thousandth of a point was a battle.

## Repository Structure

```
├── eda.py                    # Quick baseline exploratory analysis
├── deep_eda.py               # Advanced signal vs. noise analysis
├── pipeline.py               # V1 — Baseline multi-seed ensemble
├── pipeline_v2.py            # V2 — Aggressive feature engineering
├── pipeline_v3.py            # V3 — Multi-config CatBoost (best standalone)
├── pipeline_v4.py            # V4 — Stacking + adversarial validation
├── pipeline_v5_stacking.py   # V5 — Final production stacking ensemble
├── zerve_prompts.md          # Step-by-step guide for running on Zerve.ai
├── linkedin_post.md          # Summary post
├── documentation.html        # Detailed documentation
├── submissions/
│   ├── submission.csv
│   ├── submission_v2.csv
│   ├── submission_v3.csv
│   ├── submission_improved.csv
│   ├── submission_v5_best.csv
│   ├── submission_v5_blend.csv
│   └── submission_v5_stacked.csv
└── all_model_preds.csv       # All model predictions for analysis
```

## Pipeline Evolution

1. **V1 (Baseline):** 3-model ensemble with 73 engineered features, multi-seed CV
2. **V2 (Aggressive):** Added WoE encoding, DART booster, 2-way/3-way interactions — learned that more ≠ better
3. **V3 (Focused):** 4 diverse CatBoost configs + LGB, 50 total models — **best standalone score**
4. **V4 (Stacking):** Added adversarial validation, focal loss, pseudo-labeling — marginal gains
5. **V5 (Final):** Full stacking ensemble with XGBoost added, LogReg meta-learner, dual submissions

## Tech Stack

- **Models:** CatBoost, LightGBM, XGBoost, scikit-learn
- **Platform:** [Zerve.ai](https://zerve.ai) (canvas-based ML workflow)
- **Language:** Python 3
- **Key Libraries:** pandas, numpy, scikit-learn, lightgbm, catboost, xgboost

## How to Run

```bash
# Install dependencies
pip install pandas numpy scikit-learn lightgbm catboost xgboost

# Run EDA
python eda.py
python deep_eda.py

# Run best pipeline (V3)
python pipeline_v3.py

# Run final stacking pipeline (V5)
python pipeline_v5_stacking.py
```

> **Note:** Training data (`training_data.csv`) and test data (`test_data_hackathon.csv`) are not included in this repository due to hackathon data usage policies.

## Acknowledgements

Thanks to **Chennai Data Circle** and **Zerve AI** for organizing this hackathon. The canvas-based workflow on Zerve made iterative ML experimentation seamless.

## Author

**Gunasekaran K** — [GitHub](https://github.com/kgsekaran88)
