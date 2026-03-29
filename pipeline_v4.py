"""
V4 Pipeline — Stacking + Adversarial Validation + Focal Loss + Pseudo-labeling
Builds on V3's proven feature engineering and base models.
Adds:
  1. Adversarial validation → sample weights (train rows similar to test get higher weight)
  2. Focal loss LGB variant (focuses on hard examples)
  3. Level-2 stacking meta-learner on top of base model OOF predictions
  4. Pseudo-labeling round with high-confidence test predictions
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import time

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata
from catboost import CatBoostClassifier
import lightgbm as lgb

t0 = time.time()

# ============================================================
# 1. LOAD DATA
# ============================================================
print("=" * 70)
print("V4 PIPELINE — Stacking + Adversarial Val + Focal Loss")
print("=" * 70)
print("\nLOADING...")
train = pd.read_csv('/Users/gunasekaran/Downloads/training_data.csv')
test = pd.read_csv('/Users/gunasekaran/Downloads/test_data_hackathon.csv')
y = train['target'].values
train_id = train['id'].values
test_id = test['id'].values
n_train = len(train)
n_test = len(test)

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
# 2. FEATURE ENGINEERING (same as V3)
# ============================================================
print("FEATURE ENGINEERING...")
combined = pd.concat([train[all_feats], test[all_feats]], ignore_index=True)

miss_feats_to_flag = ['feature_15','feature_35','feature_34','feature_31','feature_12',
                      'feature_28','feature_39','feature_8','feature_45','feature_38',
                      'feature_9','feature_42','feature_29']
miss_cols = []
for f in miss_feats_to_flag:
    if combined[f].isnull().any():
        col = f'{f}_miss'
        combined[col] = combined[f].isnull().astype(np.int8)
        miss_cols.append(col)

combined['n_miss_highlift'] = 0
for c in ['feature_15_miss','feature_35_miss','feature_34_miss','feature_31_miss','feature_12_miss','feature_28_miss']:
    if c in combined.columns:
        combined['n_miss_highlift'] += combined[c]

for f in ['feature_24','feature_29','feature_10','feature_45','feature_7','feature_35','feature_38','feature_25']:
    if f in num_feats:
        col = f'f12_x_{f}_bin'
        combined[col] = pd.qcut(combined[f].rank(method='first'), q=5, labels=False, duplicates='drop').fillna(-1).astype(str) + '_' + combined['feature_12'].fillna('_M_').astype(str)
    elif f in cat_feats:
        col = f'f12_x_{f}'
        combined[col] = combined['feature_12'].fillna('_M_').astype(str) + '_' + combined[f].fillna('_M_').astype(str)

combined['sum_binary'] = combined[binary_feats].sum(axis=1)

for f in binary_feats:
    combined[f] = combined[f].fillna(combined[f].mode()[0])
for f in num_feats:
    combined[f] = combined[f].fillna(combined[f].median())

combo_cols = [c for c in combined.columns if c.startswith('f12_x_')]
catboost_features = all_feats + miss_cols + ['n_miss_highlift', 'sum_binary'] + combo_cols
cat_feature_names = cat_feats + combo_cols
cat_indices_cb = [catboost_features.index(f) for f in cat_feature_names]
lgb_features = num_feats + binary_feats + miss_cols + ['n_miss_highlift', 'sum_binary']

X_all = combined.iloc[:n_train].reset_index(drop=True)
X_test_all = combined.iloc[n_train:].reset_index(drop=True)

print(f"  CatBoost features: {len(catboost_features)} ({len(cat_indices_cb)} categorical)")
print(f"  LGB features: {len(lgb_features)}")
print(f"  Time: {time.time()-t0:.1f}s")

# ============================================================
# 3. ADVERSARIAL VALIDATION — learn train/test similarity
# ============================================================
print(f"\n{'='*70}")
print("ADVERSARIAL VALIDATION")
print(f"{'='*70}")

# Use numeric + binary + miss indicators to distinguish train vs test
adv_features = num_feats + binary_feats + miss_cols + ['n_miss_highlift', 'sum_binary']
X_adv_train = X_all[adv_features].values.astype(np.float32)
X_adv_test = X_test_all[adv_features].values.astype(np.float32)

X_adv = np.vstack([X_adv_train, X_adv_test])
y_adv = np.array([0]*n_train + [1]*n_test)

# Quick 3-fold adversarial validation
adv_oof = np.zeros(len(y_adv))
skf_adv = StratifiedKFold(3, shuffle=True, random_state=999)
for fold, (tr_idx, va_idx) in enumerate(skf_adv.split(X_adv, y_adv)):
    dtrain = lgb.Dataset(X_adv[tr_idx], label=y_adv[tr_idx])
    dval = lgb.Dataset(X_adv[va_idx], label=y_adv[va_idx])
    m = lgb.train({
        'objective': 'binary', 'metric': 'auc',
        'learning_rate': 0.05, 'num_leaves': 31, 'max_depth': 5,
        'verbose': -1, 'n_jobs': -1, 'seed': 999,
    }, dtrain, 500, valid_sets=[dval], callbacks=[lgb.early_stopping(50, verbose=False)])
    adv_oof[va_idx] = m.predict(X_adv[va_idx])

from sklearn.metrics import roc_auc_score
adv_auc = roc_auc_score(y_adv, adv_oof)
print(f"  Adversarial AUC: {adv_auc:.4f}")

# Extract train-portion adversarial scores (probability of being "test-like")
adv_train_scores = adv_oof[:n_train]

if adv_auc > 0.52:
    # Meaningful distribution shift — weight train samples by test-similarity
    # Higher adv score = more test-like = higher weight
    # Normalize to mean=1 so total weight is preserved
    sample_weights = adv_train_scores / adv_train_scores.mean()
    # Clip extremes
    sample_weights = np.clip(sample_weights, 0.5, 2.0)
    print(f"  Using adversarial weights: min={sample_weights.min():.3f} max={sample_weights.max():.3f} mean={sample_weights.mean():.3f}")
    USE_ADV_WEIGHTS = True
else:
    print(f"  Train/test distributions are similar (AUC={adv_auc:.4f}). Skipping adversarial weights.")
    sample_weights = np.ones(n_train)
    USE_ADV_WEIGHTS = False

# ============================================================
# 4. LEVEL-1 TRAINING (base models — same as V3 but with adv weights)
# ============================================================
print(f"\n{'='*70}")
print("LEVEL-1 BASE MODELS")
print(f"{'='*70}")

N_FOLDS = 5
N_SEEDS = 2

catboost_configs = [
    {'name': 'CB_shallow_fast', 'iterations': 2000, 'learning_rate': 0.05, 'depth': 6,
     'l2_leaf_reg': 5.0, 'bagging_temperature': 1.0, 'random_strength': 1.0, 'border_count': 128},
    {'name': 'CB_lossguide', 'iterations': 2500, 'learning_rate': 0.03, 'depth': 8,
     'l2_leaf_reg': 3.0, 'grow_policy': 'Lossguide', 'max_leaves': 127,
     'bagging_temperature': 0.8, 'random_strength': 0.5},
]

all_oof = {}
all_test = {}

# ---------- CatBoost configs ----------
for cfg_idx, cfg in enumerate(catboost_configs):
    name = cfg.pop('name')
    print(f"\n  CONFIG {cfg_idx+1}: {name}")

    oof = np.zeros(n_train)
    test_preds = np.zeros(n_test)

    for seed_idx in range(N_SEEDS):
        seed = 42 + seed_idx * 17
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)

        for fold, (tr_idx, va_idx) in enumerate(skf.split(X_all, y)):
            t_fold = time.time()
            X_tr = X_all.iloc[tr_idx][catboost_features].copy()
            X_va = X_all.iloc[va_idx][catboost_features].copy()
            X_te = X_test_all[catboost_features].copy()

            for f in cat_feature_names:
                X_tr[f] = X_tr[f].fillna('_MISS_').astype(str)
                X_va[f] = X_va[f].fillna('_MISS_').astype(str)
                X_te[f] = X_te[f].fillna('_MISS_').astype(str)

            # Use adversarial weights if applicable
            w_tr = sample_weights[tr_idx] if USE_ADV_WEIGHTS else None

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
            if USE_ADV_WEIGHTS:
                from catboost import Pool
                train_pool = Pool(X_tr, y[tr_idx], cat_features=cat_indices_cb, weight=w_tr)
                val_pool = Pool(X_va, y[va_idx], cat_features=cat_indices_cb)
                m.fit(train_pool, eval_set=val_pool, verbose=0)
            else:
                m.fit(X_tr, y[tr_idx], eval_set=(X_va, y[va_idx]), verbose=0)

            p_va = m.predict_proba(X_va)[:, 1]
            p_te = m.predict_proba(X_te)[:, 1]
            oof[va_idx] += p_va / N_SEEDS
            test_preds += p_te / (N_FOLDS * N_SEEDS)

            sc = average_precision_score(y[va_idx], p_va)
            print(f"    s{seed} f{fold+1}: {sc:.6f} ({time.time()-t_fold:.0f}s)")

    oof_score = average_precision_score(y, oof)
    print(f"    >> {name} OOF: {oof_score:.6f}")
    all_oof[name] = oof
    all_test[name] = test_preds
    cfg['name'] = name

# ---------- LGB with Target Encoding ----------
print(f"\n  CONFIG 3: LGB_with_TE")
oof_lgb = np.zeros(n_train)
test_lgb = np.zeros(n_test)

for seed_idx in range(N_SEEDS):
    seed = 42 + seed_idx * 17
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_all, y)):
        t_fold = time.time()
        y_tr = y[tr_idx]
        X_tr = X_all.iloc[tr_idx].copy()
        X_va = X_all.iloc[va_idx].copy()
        X_te = X_test_all.copy()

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

        w_tr = sample_weights[tr_idx] if USE_ADV_WEIGHTS else None
        dtrain = lgb.Dataset(X_tr_lgb, label=y_tr, weight=w_tr)
        dval = lgb.Dataset(X_va_lgb, label=y[va_idx])

        m = lgb.train({
            'objective': 'binary', 'metric': 'average_precision',
            'learning_rate': 0.01, 'num_leaves': 127, 'max_depth': 7,
            'min_child_samples': 50, 'subsample': 0.8, 'colsample_bytree': 0.8,
            'reg_alpha': 0.1, 'reg_lambda': 1.0, 'is_unbalance': True,
            'verbose': -1, 'n_jobs': -1, 'seed': seed,
        }, dtrain, 5000, valid_sets=[dval], callbacks=[lgb.early_stopping(200, verbose=False)])

        p_va = m.predict(X_va_lgb)
        p_te = m.predict(X_te_lgb)
        oof_lgb[va_idx] += p_va / N_SEEDS
        test_lgb += p_te / (N_FOLDS * N_SEEDS)

        sc = average_precision_score(y[va_idx], p_va)
        print(f"    s{seed} f{fold+1}: {sc:.6f} ({time.time()-t_fold:.0f}s)")

lgb_score = average_precision_score(y, oof_lgb)
print(f"    >> LGB_with_TE OOF: {lgb_score:.6f}")
all_oof['LGB_with_TE'] = oof_lgb
all_test['LGB_with_TE'] = test_lgb

# ---------- LGB with FOCAL LOSS ----------
print(f"\n  CONFIG 4: LGB_focal")

def focal_loss_lgb(y_true, y_pred, gamma=2.0, alpha=0.25):
    """Custom focal loss for LightGBM"""
    p = 1.0 / (1.0 + np.exp(-y_pred))
    p = np.clip(p, 1e-7, 1 - 1e-7)
    # grad
    pt = np.where(y_true == 1, p, 1 - p)
    alpha_t = np.where(y_true == 1, alpha, 1 - alpha)
    grad = alpha_t * (gamma * pt**(gamma-1) * np.log(pt + 1e-7) * (2*y_true - 1) * p * (1-p)
            + pt**gamma * (p - y_true))
    # hess (approximate)
    hess = alpha_t * pt**gamma * p * (1-p)
    hess = np.maximum(hess, 1e-7)
    return grad, hess

def focal_binary_object(y_pred, dtrain):
    y_true = dtrain.get_label()
    return focal_loss_lgb(y_true, y_pred, gamma=2.0, alpha=0.25)

oof_focal = np.zeros(n_train)
test_focal = np.zeros(n_test)

for seed_idx in range(N_SEEDS):
    seed = 42 + seed_idx * 17
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_all, y)):
        t_fold = time.time()
        y_tr = y[tr_idx]
        X_tr = X_all.iloc[tr_idx].copy()
        X_va = X_all.iloc[va_idx].copy()
        X_te = X_test_all.copy()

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

        w_tr = sample_weights[tr_idx] if USE_ADV_WEIGHTS else None
        dtrain = lgb.Dataset(X_tr_lgb, label=y_tr, weight=w_tr)
        dval = lgb.Dataset(X_va_lgb, label=y[va_idx])

        m = lgb.train({
            'metric': 'average_precision',
            'learning_rate': 0.01, 'num_leaves': 127, 'max_depth': 7,
            'min_child_samples': 50, 'subsample': 0.8, 'colsample_bytree': 0.8,
            'reg_alpha': 0.1, 'reg_lambda': 1.0,
            'verbose': -1, 'n_jobs': -1, 'seed': seed,
        }, dtrain, 5000, valid_sets=[dval], fobj=focal_binary_object,
           callbacks=[lgb.early_stopping(200, verbose=False)])

        # Focal loss outputs raw logits, convert to probability
        p_va = 1.0 / (1.0 + np.exp(-m.predict(X_va_lgb)))
        p_te = 1.0 / (1.0 + np.exp(-m.predict(X_te_lgb)))
        oof_focal[va_idx] += p_va / N_SEEDS
        test_focal += p_te / (N_FOLDS * N_SEEDS)

        sc = average_precision_score(y[va_idx], p_va)
        print(f"    s{seed} f{fold+1}: {sc:.6f} ({time.time()-t_fold:.0f}s)")

focal_score = average_precision_score(y, oof_focal)
print(f"    >> LGB_focal OOF: {focal_score:.6f}")
all_oof['LGB_focal'] = oof_focal
all_test['LGB_focal'] = test_focal

# ============================================================
# 5. LEVEL-1 SIMPLE BLEND (V3 baseline reproduced)
# ============================================================
print(f"\n{'='*70}")
print("LEVEL-1 BLEND SCORES")
print(f"{'='*70}")

model_names = list(all_oof.keys())
print("\nIndividual model OOF PR-AUC:")
for name in model_names:
    print(f"  {name}: {average_precision_score(y, all_oof[name]):.6f}")

# V3's proven weights (only CB_shallow + CB_lossguide + LGB)
v3_blend = 0.6 * all_oof['CB_shallow_fast'] + 0.1 * all_oof['CB_lossguide'] + 0.3 * all_oof['LGB_with_TE']
v3_score = average_precision_score(y, v3_blend)
print(f"\n  V3-style blend (0.6/0.1/0.3): {v3_score:.6f}")

# Grid search all 4 models with coarser grid
print("\n  Searching 4-model blend weights...")
best_blend_score = -1
best_blend_w = None

from itertools import product
for w1 in np.arange(0, 1.05, 0.1):
    for w2 in np.arange(0, 1.05 - w1, 0.1):
        for w3 in np.arange(0, 1.05 - w1 - w2, 0.1):
            w4 = round(1.0 - w1 - w2 - w3, 2)
            if w4 < -0.01:
                continue
            w4 = max(w4, 0.0)
            blend = (w1 * all_oof['CB_shallow_fast'] +
                     w2 * all_oof['CB_lossguide'] +
                     w3 * all_oof['LGB_with_TE'] +
                     w4 * all_oof['LGB_focal'])
            sc = average_precision_score(y, blend)
            if sc > best_blend_score:
                best_blend_score = sc
                best_blend_w = (w1, w2, w3, w4)

print(f"  Best 4-model blend: {best_blend_score:.6f}")
print(f"  Weights: CB_shallow={best_blend_w[0]:.1f}, CB_lossguide={best_blend_w[1]:.1f}, LGB_TE={best_blend_w[2]:.1f}, LGB_focal={best_blend_w[3]:.1f}")

# ============================================================
# 6. LEVEL-2 STACKING META-LEARNER
# ============================================================
print(f"\n{'='*70}")
print("LEVEL-2 STACKING")
print(f"{'='*70}")

# Create meta-features from Level-1 OOF predictions
meta_train = np.column_stack([all_oof[name] for name in model_names])
meta_test = np.column_stack([all_test[name] for name in model_names])

# Also add rank versions
meta_train_rank = np.column_stack([rankdata(all_oof[name]) / n_train for name in model_names])
meta_test_rank = np.column_stack([rankdata(all_test[name]) / n_test for name in model_names])

# Combined meta features: raw + rank + some interactions
meta_train_full = np.column_stack([meta_train, meta_train_rank,
                                    meta_train.max(axis=1), meta_train.min(axis=1),
                                    meta_train.std(axis=1), meta_train.mean(axis=1)])
meta_test_full = np.column_stack([meta_test, meta_test_rank,
                                   meta_test.max(axis=1), meta_test.min(axis=1),
                                   meta_test.std(axis=1), meta_test.mean(axis=1)])

print(f"  Meta features: {meta_train_full.shape[1]} (raw + rank + stats)")

# Stacking approach 1: Logistic Regression
print("\n  --- Logistic Regression stacker ---")
stack_oof_lr = np.zeros(n_train)
stack_test_lr = np.zeros(n_test)

for seed_idx in range(3):  # 3 seeds for stacker
    seed = 100 + seed_idx * 13
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(meta_train_full, y)):
        lr = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=seed)
        lr.fit(meta_train_full[tr_idx], y[tr_idx])
        p_va = lr.predict_proba(meta_train_full[va_idx])[:, 1]
        p_te = lr.predict_proba(meta_test_full)[:, 1]
        stack_oof_lr[va_idx] += p_va / 3
        stack_test_lr += p_te / (5 * 3)

lr_stack_score = average_precision_score(y, stack_oof_lr)
print(f"  LR stacker OOF: {lr_stack_score:.6f}")

# Stacking approach 2: LightGBM meta-learner (more flexible)
print("\n  --- LGB stacker ---")
stack_oof_lgb = np.zeros(n_train)
stack_test_lgb = np.zeros(n_test)

for seed_idx in range(3):
    seed = 200 + seed_idx * 11
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(meta_train_full, y)):
        dtrain = lgb.Dataset(meta_train_full[tr_idx], label=y[tr_idx])
        dval = lgb.Dataset(meta_train_full[va_idx], label=y[va_idx])
        m = lgb.train({
            'objective': 'binary', 'metric': 'average_precision',
            'learning_rate': 0.01, 'num_leaves': 7, 'max_depth': 3,
            'min_child_samples': 200, 'subsample': 0.8, 'colsample_bytree': 0.8,
            'reg_alpha': 1.0, 'reg_lambda': 5.0,
            'verbose': -1, 'n_jobs': -1, 'seed': seed,
        }, dtrain, 3000, valid_sets=[dval], callbacks=[lgb.early_stopping(100, verbose=False)])
        p_va = m.predict(meta_train_full[va_idx])
        p_te = m.predict(meta_test_full)
        stack_oof_lgb[va_idx] += p_va / 3
        stack_test_lgb += p_te / (5 * 3)

lgb_stack_score = average_precision_score(y, stack_oof_lgb)
print(f"  LGB stacker OOF: {lgb_stack_score:.6f}")

# Stacking approach 3: Ridge-like LR with stronger regularization
print("\n  --- Ridge-LR stacker ---")
stack_oof_ridge = np.zeros(n_train)
stack_test_ridge = np.zeros(n_test)

for seed_idx in range(3):
    seed = 300 + seed_idx * 7
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(meta_train_full, y)):
        lr = LogisticRegression(C=0.1, solver='lbfgs', max_iter=1000, random_state=seed)
        lr.fit(meta_train_full[tr_idx], y[tr_idx])
        p_va = lr.predict_proba(meta_train_full[va_idx])[:, 1]
        p_te = lr.predict_proba(meta_test_full)[:, 1]
        stack_oof_ridge[va_idx] += p_va / 3
        stack_test_ridge += p_te / (5 * 3)

ridge_stack_score = average_precision_score(y, stack_oof_ridge)
print(f"  Ridge-LR stacker OOF: {ridge_stack_score:.6f}")

# ============================================================
# 7. PSEUDO-LABELING (optional boost)
# ============================================================
print(f"\n{'='*70}")
print("PSEUDO-LABELING")
print(f"{'='*70}")

# Use the best L1 blend for pseudo-labels
l1_test_blend = (best_blend_w[0] * all_test['CB_shallow_fast'] +
                 best_blend_w[1] * all_test['CB_lossguide'] +
                 best_blend_w[2] * all_test['LGB_with_TE'] +
                 best_blend_w[3] * all_test['LGB_focal'])

# High confidence pseudo-labels
threshold_pos = np.percentile(l1_test_blend, 98)  # Top 2% as positive
threshold_neg = np.percentile(l1_test_blend, 50)   # Bottom 50% as negative

pseudo_pos_mask = l1_test_blend >= threshold_pos
pseudo_neg_mask = l1_test_blend <= threshold_neg
pseudo_mask = pseudo_pos_mask | pseudo_neg_mask

n_pseudo_pos = pseudo_pos_mask.sum()
n_pseudo_neg = pseudo_neg_mask.sum()
print(f"  Pseudo positives: {n_pseudo_pos} (threshold={threshold_pos:.4f})")
print(f"  Pseudo negatives: {n_pseudo_neg} (threshold={threshold_neg:.4f})")
print(f"  Total pseudo: {pseudo_mask.sum()}")

# Train a single LGB with pseudo-labeled data
pseudo_y = np.where(pseudo_pos_mask, 1, 0)[pseudo_mask]
pseudo_X = X_test_all.iloc[np.where(pseudo_mask)[0]]

# Combine with original training data
X_pseudo_all = pd.concat([X_all, pseudo_X], ignore_index=True)
y_pseudo_all = np.concatenate([y, pseudo_y])

# Give pseudo-labels lower weight
w_pseudo = np.concatenate([np.ones(n_train), np.full(pseudo_mask.sum(), 0.3)])

print(f"  Combined train size: {len(y_pseudo_all)} ({n_train} real + {pseudo_mask.sum()} pseudo)")
print(f"  Pseudo-label weight: 0.3")

# Train with pseudo-labels - single LGB config
oof_pseudo = np.zeros(n_train)
test_pseudo = np.zeros(n_test)

for seed_idx in range(N_SEEDS):
    seed = 42 + seed_idx * 17
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_all, y)):
        t_fold = time.time()
        # Val is ONLY real data
        y_tr_real = y[tr_idx]
        X_tr_real = X_all.iloc[tr_idx].copy()
        X_va = X_all.iloc[va_idx].copy()
        X_te = X_test_all.copy()

        # Add pseudo-labeled data to training fold
        X_tr_combined = pd.concat([X_tr_real, pseudo_X], ignore_index=True)
        y_tr_combined = np.concatenate([y_tr_real, pseudo_y])
        w_tr_combined = np.concatenate([np.ones(len(tr_idx)), np.full(len(pseudo_y), 0.3)])

        global_mean = y_tr_real.mean()
        te_cols = []
        for f in cat_feats:
            # Target encode only on REAL training data
            stats = pd.DataFrame({'val': X_tr_real[f], 'target': y_tr_real})
            agg = stats.groupby('val')['target'].agg(['mean', 'count'])
            agg['te'] = (agg['count'] * agg['mean'] + 30 * global_mean) / (agg['count'] + 30)
            te_map = agg['te'].to_dict()
            col = f'{f}_te'
            X_tr_combined[col] = X_tr_combined[f].map(te_map).fillna(global_mean).astype(np.float32)
            X_va[col] = X_va[f].map(te_map).fillna(global_mean).astype(np.float32)
            X_te[col] = X_te[f].map(te_map).fillna(global_mean).astype(np.float32)
            te_cols.append(col)

        lgb_feat_list = lgb_features + te_cols
        X_tr_lgb = X_tr_combined[lgb_feat_list].values.astype(np.float32)
        X_va_lgb = X_va[lgb_feat_list].values.astype(np.float32)
        X_te_lgb = X_te[lgb_feat_list].values.astype(np.float32)

        dtrain = lgb.Dataset(X_tr_lgb, label=y_tr_combined, weight=w_tr_combined)
        dval = lgb.Dataset(X_va_lgb, label=y[va_idx])

        m = lgb.train({
            'objective': 'binary', 'metric': 'average_precision',
            'learning_rate': 0.01, 'num_leaves': 127, 'max_depth': 7,
            'min_child_samples': 50, 'subsample': 0.8, 'colsample_bytree': 0.8,
            'reg_alpha': 0.1, 'reg_lambda': 1.0, 'is_unbalance': True,
            'verbose': -1, 'n_jobs': -1, 'seed': seed,
        }, dtrain, 5000, valid_sets=[dval], callbacks=[lgb.early_stopping(200, verbose=False)])

        p_va = m.predict(X_va_lgb)
        p_te = m.predict(X_te_lgb)
        oof_pseudo[va_idx] += p_va / N_SEEDS
        test_pseudo += p_te / (N_FOLDS * N_SEEDS)

        sc = average_precision_score(y[va_idx], p_va)
        print(f"    s{seed} f{fold+1}: {sc:.6f} ({time.time()-t_fold:.0f}s)")

pseudo_score = average_precision_score(y, oof_pseudo)
print(f"  >> LGB_pseudo OOF: {pseudo_score:.6f}")
all_oof['LGB_pseudo'] = oof_pseudo
all_test['LGB_pseudo'] = test_pseudo

# ============================================================
# 8. FINAL ENSEMBLE — pick the best combination
# ============================================================
print(f"\n{'='*70}")
print("FINAL ENSEMBLE SELECTION")
print(f"{'='*70}")

# Collect ALL candidate predictions
candidates = {}
candidates['V3_blend'] = (v3_blend, 0.6*all_test['CB_shallow_fast'] + 0.1*all_test['CB_lossguide'] + 0.3*all_test['LGB_with_TE'])
candidates['L1_4model_blend'] = (
    best_blend_w[0]*all_oof['CB_shallow_fast'] + best_blend_w[1]*all_oof['CB_lossguide'] +
    best_blend_w[2]*all_oof['LGB_with_TE'] + best_blend_w[3]*all_oof['LGB_focal'],
    best_blend_w[0]*all_test['CB_shallow_fast'] + best_blend_w[1]*all_test['CB_lossguide'] +
    best_blend_w[2]*all_test['LGB_with_TE'] + best_blend_w[3]*all_test['LGB_focal']
)
candidates['Stack_LR'] = (stack_oof_lr, stack_test_lr)
candidates['Stack_LGB'] = (stack_oof_lgb, stack_test_lgb)
candidates['Stack_Ridge'] = (stack_oof_ridge, stack_test_ridge)

# Also try blending stacker outputs with L1 blend
for alpha in [0.3, 0.5, 0.7]:
    for stack_name, (s_oof, s_test) in [('LR', (stack_oof_lr, stack_test_lr)),
                                          ('LGB', (stack_oof_lgb, stack_test_lgb)),
                                          ('Ridge', (stack_oof_ridge, stack_test_ridge))]:
        key = f'L1+Stack_{stack_name}_a{alpha}'
        l1_oof = candidates['L1_4model_blend'][0]
        l1_test_pred = candidates['L1_4model_blend'][1]
        candidates[key] = (alpha * l1_oof + (1-alpha) * s_oof,
                          alpha * l1_test_pred + (1-alpha) * s_test)

# Add pseudo-label blends
for alpha in [0.1, 0.2, 0.3]:
    key = f'L1+Pseudo_a{alpha}'
    l1_oof_base = candidates['L1_4model_blend'][0]
    l1_test_base = candidates['L1_4model_blend'][1]
    candidates[key] = ((1-alpha)*l1_oof_base + alpha*oof_pseudo,
                      (1-alpha)*l1_test_base + alpha*test_pseudo)

# Evaluate all
print("\nCandidate ensemble scores:")
results = []
for name, (oof_pred, test_pred) in candidates.items():
    sc = average_precision_score(y, oof_pred)
    results.append((sc, name, test_pred))
    print(f"  {name}: {sc:.6f}")

results.sort(reverse=True)
best_name = results[0][1]
best_score_final = results[0][0]
best_test_final = results[0][2]

print(f"\n{'='*70}")
print(f"BEST: {best_name} — OOF PR-AUC: {best_score_final:.6f}")
print(f"vs V3 (0.067129): {best_score_final - 0.067129:+.6f}")
print(f"vs V1 (0.066522): {best_score_final - 0.066522:+.6f}")
print(f"{'='*70}")

# ============================================================
# 9. GENERATE SUBMISSION
# ============================================================
sub = pd.DataFrame({'id': test_id, 'target': best_test_final})
out = '/Users/gunasekaran/Documents/Workspace/Zerve Hackathon/submission_v4.csv'
sub.to_csv(out, index=False)

print(f"\nSubmission: {out}")
print(f"Stats: min={sub['target'].min():.6f} max={sub['target'].max():.6f} mean={sub['target'].mean():.6f}")
print(sub.head())
print(f"\nTotal time: {time.time()-t0:.1f}s")
print("DONE!")
