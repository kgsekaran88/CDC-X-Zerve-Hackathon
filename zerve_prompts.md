# Zerve.ai Prompts — Complete Guide (V3 Pipeline, PR-AUC ~0.067)

## BEFORE YOU START — Manual Setup Steps

1. **Create a new canvas** in Zerve.ai
2. **Select compute**: Choose **Large** or **XL** compute (you need enough RAM for 476K rows and multiple model training). If Large is available, that's sufficient.
3. **Upload data files**: Click the upload/data button and upload these two files:
   - `training_data.csv`
   - `test_data_hackathon.csv`
4. **Wait for upload to complete** before pasting any prompts.

---

## PROMPT 1: Install Packages + Load Data + Feature Engineering

Paste this EXACTLY into a new code block:

```
Create a single Python code block. Do ALL of the following in ONE block. Do NOT split into multiple blocks.

STEP A — Install packages using subprocess at the very top of the block:
import subprocess
subprocess.check_call(['pip', 'install', 'lightgbm==4.6.0', 'catboost==1.2.7', 'scikit-learn==1.8.0'], stdout=subprocess.DEVNULL)

Do NOT use pip install in terminal. Do NOT search the organisation for packages. Just use subprocess.check_call with pip install directly as shown above.

STEP B — Import libraries:
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import time
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from scipy.stats import rankdata
from catboost import CatBoostClassifier
import lightgbm as lgb

STEP C — Load data. The files are in the current working directory:
train = pd.read_csv('training_data.csv')
test = pd.read_csv('test_data_hackathon.csv')
y = train['target'].values
train_id = train['id'].values
test_id = test['id'].values
n_train = len(train)
n_test = len(test)
Print shapes: train has 476169 rows x 52 cols, test has 119043 rows x 51 cols.

STEP D — Define feature lists:
binary_feats = ['feature_4','feature_5','feature_6','feature_11','feature_14','feature_16','feature_18','feature_19','feature_20','feature_21','feature_22','feature_27','feature_30','feature_32','feature_41','feature_44','feature_46']
cat_feats = ['feature_3','feature_7','feature_8','feature_12','feature_15','feature_23','feature_25','feature_28','feature_31','feature_34','feature_35','feature_39','feature_42','feature_49']
num_feats = ['feature_1','feature_2','feature_9','feature_10','feature_13','feature_17','feature_24','feature_26','feature_29','feature_33','feature_36','feature_37','feature_38','feature_40','feature_43','feature_45','feature_47','feature_48','feature_50']
all_feats = binary_feats + cat_feats + num_feats

STEP E — Feature engineering on combined train+test:
combined = pd.concat([train[all_feats], test[all_feats]], ignore_index=True)

E1. Missing indicators — for each of these features, create a binary column named {feature}_miss that is 1 where the value is null: feature_15, feature_35, feature_34, feature_31, feature_12, feature_28, feature_39, feature_8, feature_45, feature_38, feature_9, feature_42, feature_29. Check isnull().any() first. Collect the created column names in a list called miss_cols.

E2. Create n_miss_highlift = sum of feature_15_miss + feature_35_miss + feature_34_miss + feature_31_miss + feature_12_miss + feature_28_miss (only if those columns exist in combined).

E3. Feature_12 interaction columns for CatBoost — for each partner feature in this list: ['feature_24','feature_29','feature_10','feature_45','feature_7','feature_35','feature_38','feature_25']:
  - If the partner is in num_feats: create column named f12_x_{partner}_bin = pd.qcut(combined[partner].rank(method='first'), q=5, labels=False, duplicates='drop').fillna(-1).astype(str) + '_' + combined['feature_12'].fillna('_M_').astype(str)
  - If the partner is in cat_feats: create column named f12_x_{partner} = combined['feature_12'].fillna('_M_').astype(str) + '_' + combined[partner].fillna('_M_').astype(str)
  Collect all created column names in combo_cols list.

E4. Create sum_binary = sum of all binary_feats columns.

E5. Fill missing values: binary features with their mode, numeric features with their median.

E6. Define feature sets:
  catboost_features = all_feats + miss_cols + ['n_miss_highlift', 'sum_binary'] + combo_cols
  cat_feature_names = cat_feats + combo_cols
  cat_indices_cb = [catboost_features.index(f) for f in cat_feature_names]
  lgb_features = num_feats + binary_feats + miss_cols + ['n_miss_highlift', 'sum_binary']

E7. Split back:
  X_all = combined.iloc[:n_train].reset_index(drop=True)
  X_test_all = combined.iloc[n_train:].reset_index(drop=True)

Print: shapes of X_all, X_test_all, number of catboost_features (should be 73), number of cat_indices_cb (should be 22), number of lgb_features.

Make sure all these variables are accessible to subsequent blocks: train, test, y, train_id, test_id, n_train, n_test, binary_feats, cat_feats, num_feats, all_feats, miss_cols, combo_cols, catboost_features, cat_feature_names, cat_indices_cb, lgb_features, X_all, X_test_all.
```

---

## PROMPT 2: Train CatBoost Models (4 configs × 2 seeds × 5 folds)

**Wait for Prompt 1 to finish completely before pasting this.**

```
Create a single Python code block. Use variables from previous block: X_all, X_test_all, y, test_id, n_train, n_test, catboost_features, cat_feature_names, cat_indices_cb.

Do ALL of the following in ONE block. Do NOT split into multiple blocks.

import numpy as np
import time
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from catboost import CatBoostClassifier

N_FOLDS = 5
N_SEEDS = 2

catboost_configs = [
    {'name': 'CB_deep_slow', 'iterations': 3000, 'learning_rate': 0.02, 'depth': 8, 'l2_leaf_reg': 3.0, 'bagging_temperature': 0.8, 'random_strength': 0.5, 'border_count': 254},
    {'name': 'CB_shallow_fast', 'iterations': 2000, 'learning_rate': 0.05, 'depth': 6, 'l2_leaf_reg': 5.0, 'bagging_temperature': 1.0, 'random_strength': 1.0, 'border_count': 128},
    {'name': 'CB_vdeep_reg', 'iterations': 3000, 'learning_rate': 0.02, 'depth': 10, 'l2_leaf_reg': 10.0, 'bagging_temperature': 0.5, 'random_strength': 0.3, 'border_count': 254},
    {'name': 'CB_lossguide', 'iterations': 2500, 'learning_rate': 0.03, 'depth': 8, 'l2_leaf_reg': 3.0, 'grow_policy': 'Lossguide', 'max_leaves': 127, 'bagging_temperature': 0.8, 'random_strength': 0.5},
]

Create dictionaries: all_oof = {} and all_test = {}

For each config in catboost_configs:
1. Pop the 'name' key from the config dict before passing to CatBoostClassifier.
2. Initialize oof = np.zeros(n_train) and test_preds = np.zeros(n_test).
3. Loop over N_SEEDS (seed = 42 + seed_idx * 17), then N_FOLDS using StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).
4. For each fold:
   - X_tr = X_all.iloc[tr_idx][catboost_features].copy()
   - X_va = X_all.iloc[va_idx][catboost_features].copy()
   - X_te = X_test_all[catboost_features].copy()
   - For each feature in cat_feature_names: fill NaN with '_MISS_' and convert to str in X_tr, X_va, X_te.
   - Create CatBoostClassifier with the config params PLUS these fixed params: auto_class_weights='Balanced', eval_metric='PRAUC', cat_features=cat_indices_cb, random_seed=seed, verbose=0, early_stopping_rounds=200, task_type='CPU', bootstrap_type='Bayesian'.
   - Fit with eval_set=(X_va, y[va_idx]), verbose=0.
   - Get predictions: p_va = m.predict_proba(X_va)[:, 1], p_te = m.predict_proba(X_te)[:, 1].
   - Accumulate: oof[va_idx] += p_va / N_SEEDS, test_preds += p_te / (N_FOLDS * N_SEEDS).
   - Print fold PR-AUC score.
5. After all seeds/folds for this config, compute and print OOF PR-AUC.
6. Store in all_oof[name] and all_test[name].
7. IMPORTANT: Restore the 'name' key back into the config dict after training.

After all 4 configs are done, print a summary of all OOF scores.

Make sure all_oof and all_test are accessible to the next block.
```

---

## PROMPT 3: Train LightGBM with Target Encoding + Ensemble + Submission

**Wait for Prompt 2 to finish completely before pasting this.**

```
Create a single Python code block. Use variables from previous blocks: X_all, X_test_all, y, train_id, test_id, n_train, n_test, cat_feats, lgb_features, all_oof, all_test.

Do ALL of the following in ONE block. Do NOT split.

import numpy as np
import pandas as pd
import time
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from scipy.stats import rankdata
from itertools import product

# ===== PART A: LightGBM with Target Encoding =====

N_FOLDS = 5
N_SEEDS = 2

oof_lgb = np.zeros(n_train)
test_lgb = np.zeros(n_test)

For each seed (seed = 42 + seed_idx * 17) and each fold (StratifiedKFold(5, shuffle=True, random_state=seed)):
1. Copy X_all.iloc[tr_idx], X_all.iloc[va_idx], X_test_all.
2. Compute target encoding on train fold only: for each feature in cat_feats, group by value, compute smoothed mean = (count * mean + 30 * global_mean) / (count + 30) where global_mean = y[tr_idx].mean(). Create a column {feature}_te. Map to train, val, and test. Fill NaN with global_mean. Cast to float32. Collect column names in te_cols.
3. Build feature list: lgb_feat_list = lgb_features + te_cols.
4. Extract as float32 numpy arrays.
5. Create lgb.Dataset for train (with label y[tr_idx]) and val.
6. Train lgb.train with params: objective='binary', metric='average_precision', learning_rate=0.01, num_leaves=127, max_depth=7, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, is_unbalance=True, verbose=-1, n_jobs=-1, seed=seed. Use 5000 rounds with lgb.early_stopping(200, verbose=False) callback.
7. Predict on val and test. Accumulate oof (divide by N_SEEDS) and test (divide by N_FOLDS * N_SEEDS).
8. Print fold PR-AUC.

After all folds: print LGB_with_TE OOF score. Store in all_oof['LGB_with_TE'] and all_test['LGB_with_TE'].

# ===== PART B: Ensemble Optimization =====

Print all individual model OOF scores.

model_names = list(all_oof.keys())

Search for best raw probability blend weights using a grid:
- Loop w over all combinations where each weight is in np.arange(0, 1.05, 0.1) and weights sum to 1.0 (within tolerance 0.01).
- For 5 models, this is expensive, so use nested loops: for w1 in arange(0,1.05,0.1), for w2 in arange(0,1.05-w1,0.1), for w3 in arange(0,1.05-w1-w2,0.1), for w4 in arange(0,1.05-w1-w2-w3,0.1), w5 = round(1-w1-w2-w3-w4, 2). Skip if w5 < -0.01. Blend = w1*all_oof[model_names[0]] + w2*all_oof[model_names[1]] + ... Compute average_precision_score. Track best.

Also search rank blending the same way using rankdata(all_oof[name]) / n_train.

Pick whichever method (raw or rank) gives higher score.

Print: best method, best weights per model, best ensemble OOF PR-AUC, comparison vs 0.067129.

# ===== PART C: Generate Submission =====

Apply the best weights to test predictions (using same method — raw or rank).

Save: sub = pd.DataFrame({'id': test_id, 'target': final_test}). Save to 'submission.csv'. Print shape, min, max, mean of target column, and first 5 rows. Print the final OOF PR-AUC score.
```

---

## TROUBLESHOOTING

- **If package install fails**: Tell the agent: "Run this exact code at the top: `import subprocess; subprocess.check_call(['pip', 'install', 'lightgbm', 'catboost', 'scikit-learn'], stdout=subprocess.DEVNULL)`"
- **If it says variables not found**: Tell the agent: "Use the variables from the previous code block. They should be available in the canvas DAG."
- **If CatBoost is slow**: The 4 configs × 2 seeds × 5 folds = 40 CatBoost models will take time. This is expected on Zerve compute. Be patient.
- **If memory error**: Tell the agent to reduce to N_SEEDS=1 instead of 2.
- **Expected final OOF PR-AUC**: ~0.067 (our local result was 0.067129)
