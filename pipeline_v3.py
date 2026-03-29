"""
V3 Pipeline — CatBoost Multi-Config Ensemble + Smart Feature Engineering
Strategy:
  - 4 different CatBoost configurations (diversity through hyperparams)
  - Key missing indicators + feature_12 interaction features (highest synergy)
  - Multi-seed averaging per config
  - Rank-based blending
"""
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

t0 = time.time()

# ============================================================
# 1. LOAD DATA
# ============================================================
print("LOADING...")
train = pd.read_csv('/Users/gunasekaran/Downloads/training_data.csv')
test = pd.read_csv('/Users/gunasekaran/Downloads/test_data_hackathon.csv')
y = train['target'].values
train_id = train['id'].values
test_id = test['id'].values
n_train = len(train)

binary_feats = ['feature_4','feature_5','feature_6','feature_11','feature_14','feature_16',
                'feature_18','feature_19','feature_20','feature_21','feature_22','feature_27',
                'feature_30','feature_32','feature_41','feature_44','feature_46']
cat_feats = ['feature_3','feature_7','feature_8','feature_12','feature_15','feature_23',
             'feature_25','feature_28','feature_31','feature_34','feature_35','feature_39',
             'feature_42','feature_49']
num_feats = ['feature_1','feature_2','feature_9','feature_10','feature_13','feature_17',
             'feature_24','feature_26','feature_29','feature_33','feature_36','feature_37',
             'feature_38','feature_40','feature_43','feature_45','feature_47','feature_48','feature_50']
all_feats = binary_feats + cat_feats + num_feats

# ============================================================
# 2. FEATURE ENGINEERING
# ============================================================
print("FEATURE ENGINEERING...")
combined = pd.concat([train[all_feats], test[all_feats]], ignore_index=True)

# Missing indicators for high-lift features
miss_feats_to_flag = ['feature_15','feature_35','feature_34','feature_31','feature_12',
                      'feature_28','feature_39','feature_8','feature_45','feature_38',
                      'feature_9','feature_42','feature_29']
miss_cols = []
for f in miss_feats_to_flag:
    if combined[f].isnull().any():
        col = f'{f}_miss'
        combined[col] = combined[f].isnull().astype(np.int8)
        miss_cols.append(col)

# Missingness count
combined['n_miss_highlift'] = 0
for c in ['feature_15_miss','feature_35_miss','feature_34_miss','feature_31_miss','feature_12_miss','feature_28_miss']:
    if c in combined.columns:
        combined['n_miss_highlift'] += combined[c]

# Feature_12 interaction features (highest synergy from EDA)
# feature_12 combined with top features gives +0.005-0.007 PR-AUC synergy
# We'll create a combo column for CatBoost to natively handle
for f in ['feature_24','feature_29','feature_10','feature_45','feature_7','feature_35','feature_38','feature_25']:
    if f in num_feats:
        # Bin the numeric, then combine with feature_12
        col = f'f12_x_{f}_bin'
        combined[col] = pd.qcut(combined[f].rank(method='first'), q=5, labels=False, duplicates='drop').fillna(-1).astype(str) + '_' + combined['feature_12'].fillna('_M_').astype(str)
        cat_feats_extra = cat_feats  # these go as cat features for CatBoost
    elif f in cat_feats:
        col = f'f12_x_{f}'
        combined[col] = combined['feature_12'].fillna('_M_').astype(str) + '_' + combined[f].fillna('_M_').astype(str)

# Simple aggregates
combined['sum_binary'] = combined[binary_feats].sum(axis=1)

# Fill missing for numeric/binary
for f in binary_feats:
    combined[f] = combined[f].fillna(combined[f].mode()[0])
for f in num_feats:
    combined[f] = combined[f].fillna(combined[f].median())

# Identify ALL feature columns for CatBoost
# CatBoost features: all original + miss indicators + n_miss_highlift + interaction combos + sum_binary
combo_cols = [c for c in combined.columns if c.startswith('f12_x_')]
catboost_features = all_feats + miss_cols + ['n_miss_highlift', 'sum_binary'] + combo_cols

# Which features are categorical for CatBoost
cat_feature_names = cat_feats + combo_cols  # original cats + interaction combo strings
cat_indices_cb = [catboost_features.index(f) for f in cat_feature_names]

# For LGB: same but with label encoding for categoricals
lgb_features = num_feats + binary_feats + miss_cols + ['n_miss_highlift', 'sum_binary']
# Will add target-encoded cats per fold

# Split
X_all = combined.iloc[:n_train].reset_index(drop=True)
X_test_all = combined.iloc[n_train:].reset_index(drop=True)

print(f"  CatBoost features: {len(catboost_features)} ({len(cat_indices_cb)} categorical)")
print(f"  Time: {time.time()-t0:.1f}s")

# ============================================================
# 3. CATBOOST CONFIGS (diversity through hyperparams)
# ============================================================
catboost_configs = [
    {  # Config 1: Deep, slow learning
        'name': 'CB_deep_slow',
        'iterations': 3000, 'learning_rate': 0.02, 'depth': 8,
        'l2_leaf_reg': 3.0, 'bagging_temperature': 0.8,
        'random_strength': 0.5, 'border_count': 254,
    },
    {  # Config 2: Shallow, fast learning
        'name': 'CB_shallow_fast',
        'iterations': 2000, 'learning_rate': 0.05, 'depth': 6,
        'l2_leaf_reg': 5.0, 'bagging_temperature': 1.0,
        'random_strength': 1.0, 'border_count': 128,
    },
    {  # Config 3: Very deep with high regularization
        'name': 'CB_vdeep_reg',
        'iterations': 3000, 'learning_rate': 0.02, 'depth': 10,
        'l2_leaf_reg': 10.0, 'bagging_temperature': 0.5,
        'random_strength': 0.3, 'border_count': 254,
    },
    {  # Config 4: Lossguide (leaf-wise like LGB)
        'name': 'CB_lossguide',
        'iterations': 2500, 'learning_rate': 0.03, 'depth': 8,
        'l2_leaf_reg': 3.0, 'grow_policy': 'Lossguide', 'max_leaves': 127,
        'bagging_temperature': 0.8, 'random_strength': 0.5,
    },
]

# ============================================================
# 4. TRAINING
# ============================================================
N_FOLDS = 5
N_SEEDS = 2  # 2 seeds per config = 8 total models

all_oof = {}
all_test = {}

for cfg_idx, cfg in enumerate(catboost_configs):
    name = cfg.pop('name')
    print(f"\n{'='*60}")
    print(f"CONFIG {cfg_idx+1}/4: {name}")
    print(f"{'='*60}")

    oof = np.zeros(n_train)
    test_preds = np.zeros(len(test_id))

    for seed_idx in range(N_SEEDS):
        seed = 42 + seed_idx * 17
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)

        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_all, y)):
            t_fold = time.time()

            X_tr = X_all.iloc[tr_idx][catboost_features].copy()
            X_va = X_all.iloc[va_idx][catboost_features].copy()
            X_te = X_test_all[catboost_features].copy()

            # Fill cat features with string for CatBoost
            for f in cat_feature_names:
                X_tr[f] = X_tr[f].fillna('_MISS_').astype(str)
                X_va[f] = X_va[f].fillna('_MISS_').astype(str)
                X_te[f] = X_te[f].fillna('_MISS_').astype(str)

            m = CatBoostClassifier(
                **cfg,
                auto_class_weights='Balanced',
                eval_metric='PRAUC',
                cat_features=cat_indices_cb,
                random_seed=seed,
                verbose=0,
                early_stopping_rounds=200,
                task_type='CPU',
                bootstrap_type='Bayesian',
            )
            m.fit(X_tr, y[tr_idx], eval_set=(X_va, y[va_idx]), verbose=0)

            p_va = m.predict_proba(X_va)[:, 1]
            p_te = m.predict_proba(X_te)[:, 1]

            oof[va_idx] += p_va / N_SEEDS
            test_preds += p_te / (N_FOLDS * N_SEEDS)

            sc = average_precision_score(y[va_idx], p_va)
            print(f"  s{seed} f{fold+1}: {sc:.6f} ({time.time()-t_fold:.0f}s iter={m.best_iteration_})")

    oof_score = average_precision_score(y, oof)
    print(f"  >> {name} OOF: {oof_score:.6f}")
    all_oof[name] = oof
    all_test[name] = test_preds
    cfg['name'] = name  # restore

# Also run one LightGBM with target encoding for diversity
print(f"\n{'='*60}")
print("CONFIG 5/5: LGB_with_TE")
print(f"{'='*60}")

oof_lgb_te = np.zeros(n_train)
test_lgb_te = np.zeros(len(test_id))

for seed_idx in range(N_SEEDS):
    seed = 42 + seed_idx * 17
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_all, y)):
        t_fold = time.time()
        y_tr = y[tr_idx]

        X_tr = X_all.iloc[tr_idx].copy()
        X_va = X_all.iloc[va_idx].copy()
        X_te = X_test_all.copy()

        # Target encoding
        global_mean = y_tr.mean()
        te_cols = []
        for f in cat_feats:
            stats = pd.DataFrame({'val': X_tr[f], 'target': y_tr})
            agg = stats.groupby('val')['target'].agg(['mean', 'count'])
            agg['te'] = (agg['count'] * agg['mean'] + 30 * global_mean) / (agg['count'] + 30)
            te_map = agg['te'].to_dict()
            col = f'{f}_te'
            X_tr[col] = X_tr[f].map(te_map).fillna(global_mean).astype(np.float32)
            X_va[col] = X_va[f].map(te_map).fillna(global_mean).astype(np.float32)
            X_te[col] = X_te[f].map(te_map).fillna(global_mean).astype(np.float32)
            te_cols.append(col)

        lgb_feat_list = lgb_features + te_cols
        X_tr_lgb = X_tr[lgb_feat_list].values.astype(np.float32)
        X_va_lgb = X_va[lgb_feat_list].values.astype(np.float32)
        X_te_lgb = X_te[lgb_feat_list].values.astype(np.float32)

        dtrain = lgb.Dataset(X_tr_lgb, label=y_tr)
        dval = lgb.Dataset(X_va_lgb, label=y[va_idx], reference=dtrain)

        m = lgb.train({
            'objective': 'binary', 'metric': 'average_precision',
            'learning_rate': 0.01, 'num_leaves': 127, 'max_depth': 7,
            'min_child_samples': 50, 'subsample': 0.8, 'colsample_bytree': 0.8,
            'reg_alpha': 0.1, 'reg_lambda': 1.0, 'is_unbalance': True,
            'verbose': -1, 'n_jobs': -1, 'seed': seed,
        }, dtrain, 5000, valid_sets=[dval],
           callbacks=[lgb.early_stopping(200, verbose=False)])

        p_va = m.predict(X_va_lgb)
        p_te = m.predict(X_te_lgb)

        oof_lgb_te[va_idx] += p_va / N_SEEDS
        test_lgb_te += p_te / (N_FOLDS * N_SEEDS)

        sc = average_precision_score(y[va_idx], p_va)
        print(f"  s{seed} f{fold+1}: {sc:.6f} ({time.time()-t_fold:.0f}s iter={m.best_iteration})")

lgb_score = average_precision_score(y, oof_lgb_te)
print(f"  >> LGB_with_TE OOF: {lgb_score:.6f}")
all_oof['LGB_with_TE'] = oof_lgb_te
all_test['LGB_with_TE'] = test_lgb_te

# ============================================================
# 5. ENSEMBLE OPTIMIZATION
# ============================================================
print(f"\n{'='*60}")
print("ENSEMBLE OPTIMIZATION")
print(f"{'='*60}")

model_names = list(all_oof.keys())
n_models = len(model_names)

print(f"\nIndividual model scores:")
for name in model_names:
    print(f"  {name}: {average_precision_score(y, all_oof[name]):.6f}")

# Convert to ranks for blending
oof_ranks = {name: rankdata(all_oof[name]) / n_train for name in model_names}
test_ranks = {name: rankdata(all_test[name]) / len(test_id) for name in model_names}

# Grid search (5 models, coarse grid)
best_score = -1
best_w = None
best_method = None

# Try rank blending
print("\nSearching rank-blend weights...")
from itertools import product
weight_grid = np.arange(0, 1.05, 0.1)

for weights in product(weight_grid, repeat=n_models):
    if abs(sum(weights) - 1.0) > 0.01:
        continue
    blend = sum(w * oof_ranks[name] for w, name in zip(weights, model_names))
    sc = average_precision_score(y, blend)
    if sc > best_score:
        best_score = sc
        best_w = weights
        best_method = 'rank'

# Also try raw probability blending
print("Searching raw-blend weights...")
best_raw_score = -1
best_raw_w = None

for weights in product(weight_grid, repeat=n_models):
    if abs(sum(weights) - 1.0) > 0.01:
        continue
    blend = sum(w * all_oof[name] for w, name in zip(weights, model_names))
    sc = average_precision_score(y, blend)
    if sc > best_raw_score:
        best_raw_score = sc
        best_raw_w = weights

if best_raw_score > best_score:
    best_score = best_raw_score
    best_w = best_raw_w
    best_method = 'raw'

print(f"\nBest method: {best_method}")
print(f"Best weights:")
for name, w in zip(model_names, best_w):
    print(f"  {name}: {w:.2f}")
print(f"\nENSEMBLE OOF PR-AUC: {best_score:.6f}")
print(f"vs V1 (0.066522): {best_score - 0.066522:+.6f}")
print(f"vs Zerve baseline (0.066397): {best_score - 0.066397:+.6f}")

# ============================================================
# 6. GENERATE SUBMISSION
# ============================================================
if best_method == 'rank':
    final_test = sum(w * test_ranks[name] for w, name in zip(best_w, model_names))
else:
    final_test = sum(w * all_test[name] for w, name in zip(best_w, model_names))

sub = pd.DataFrame({'id': test_id, 'target': final_test})
out = '/Users/gunasekaran/Documents/Workspace/Zerve Hackathon/submission_v3.csv'
sub.to_csv(out, index=False)

print(f"\nSubmission: {out}")
print(f"Stats: min={sub['target'].min():.6f} max={sub['target'].max():.6f} mean={sub['target'].mean():.6f}")
print(sub.head())
print(f"\nTotal time: {time.time()-t0:.1f}s")
print("DONE!")
