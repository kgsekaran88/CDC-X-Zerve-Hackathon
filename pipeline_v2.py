"""
V2 Aggressive Pipeline — Maximize PR-AUC
Changes from V1:
  - Single seed (speed)
  - WoE (Weight of Evidence) encoding for categoricals
  - Bayesian target encoding with stronger smoothing
  - 2-way and 3-way categorical interaction features
  - Binned numerics for interaction discovery
  - CatBoost with deeper trees + ordered boosting
  - XGBoost with dart booster
  - Add HistGradientBoosting as 4th model (fast, different algorithm)
  - Pseudo-labeling on confident test predictions (round 2)
  - Rank-based blending
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import time

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.optimize import minimize
from scipy.stats import rankdata
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

t0 = time.time()

# ============================================================
# 1. LOAD DATA
# ============================================================
print("=" * 60)
print("LOADING DATA...")
train = pd.read_csv('/Users/gunasekaran/Downloads/training_data.csv')
test = pd.read_csv('/Users/gunasekaran/Downloads/test_data_hackathon.csv')
y = train['target'].values
train_id = train['id'].values
test_id = test['id'].values
n_train = len(train)
print(f"Train: {train.shape}, Test: {test.shape}, Pos rate: {y.mean():.4f}")
print(f"Load time: {time.time()-t0:.1f}s")

# ============================================================
# 2. FEATURE DEFINITIONS
# ============================================================
binary_feats = ['feature_4','feature_5','feature_6','feature_11','feature_14','feature_16',
                'feature_18','feature_19','feature_20','feature_21','feature_22','feature_27',
                'feature_30','feature_32','feature_41','feature_44','feature_46']
cat_feats = ['feature_3','feature_7','feature_8','feature_12','feature_15','feature_23',
             'feature_25','feature_28','feature_31','feature_34','feature_35','feature_39',
             'feature_42','feature_49']
num_feats = ['feature_1','feature_2','feature_9','feature_10','feature_13','feature_17',
             'feature_24','feature_26','feature_29','feature_33','feature_36','feature_37',
             'feature_38','feature_40','feature_43','feature_45','feature_47','feature_48','feature_50']

all_raw = binary_feats + cat_feats + num_feats

# ============================================================
# 3. STATIC FEATURES (no target leakage)
# ============================================================
print("\n" + "=" * 60)
print("FEATURE ENGINEERING (static)...")
t1 = time.time()

combined = pd.concat([train[all_raw], test[all_raw]], ignore_index=True)

# --- Missing indicators (ALL features with any missingness) ---
miss_cols = []
for f in all_raw:
    if combined[f].isnull().any():
        col = f'{f}_miss'
        combined[col] = combined[f].isnull().astype(np.int8)
        miss_cols.append(col)
print(f"  Missing indicators: {len(miss_cols)}")

# --- Missingness interaction features (the strongest signals!) ---
high_lift = ['feature_15_miss', 'feature_35_miss', 'feature_34_miss',
             'feature_31_miss', 'feature_12_miss', 'feature_28_miss']
miss_interact_cols = []
for i in range(len(high_lift)):
    for j in range(i+1, len(high_lift)):
        col = f'{high_lift[i]}_X_{high_lift[j]}'
        combined[col] = combined[high_lift[i]] * combined[high_lift[j]]
        miss_interact_cols.append(col)
# Triple interactions
combined['miss_15_35_34'] = combined['feature_15_miss'] * combined['feature_35_miss'] * combined['feature_34_miss']
combined['miss_15_35_31'] = combined['feature_15_miss'] * combined['feature_35_miss'] * combined['feature_31_miss']
combined['miss_15_35_12'] = combined['feature_15_miss'] * combined['feature_35_miss'] * combined['feature_12_miss']
combined['miss_15_35_28'] = combined['feature_15_miss'] * combined['feature_35_miss'] * combined['feature_28_miss']
miss_interact_cols += ['miss_15_35_34', 'miss_15_35_31', 'miss_15_35_12', 'miss_15_35_28']
print(f"  Missingness interactions: {len(miss_interact_cols)}")

# --- Count-based aggregates ---
combined['n_missing'] = combined[all_raw].isnull().sum(axis=1)
combined['n_missing_high_lift'] = sum(combined[c] for c in high_lift)
combined['sum_binary'] = combined[binary_feats].sum(axis=1)
combined['sum_risk_binary'] = combined[['feature_11','feature_16','feature_21','feature_22','feature_32']].sum(axis=1)
agg_cols = ['n_missing', 'n_missing_high_lift', 'sum_binary', 'sum_risk_binary']

# --- Frequency encoding for categoricals ---
freq_cols = []
for f in cat_feats:
    col = f'{f}_freq'
    freq_map = combined[f].value_counts(normalize=True, dropna=False)
    combined[col] = combined[f].map(freq_map).fillna(0).astype(np.float32)
    freq_cols.append(col)

# --- Numeric binning (quintiles) for interaction discovery ---
bin_cols = []
top_nums = ['feature_24', 'feature_29', 'feature_10', 'feature_45', 'feature_33', 'feature_43']
for f in top_nums:
    col = f'{f}_qbin'
    combined[col] = pd.qcut(combined[f].rank(method='first'), q=10, labels=False, duplicates='drop')
    combined[col] = combined[col].fillna(-1).astype(np.int8)
    bin_cols.append(col)

# --- Numeric interaction features ---
num_interact_cols = []
top_num_pairs = [
    ('feature_24', 'feature_29'), ('feature_24', 'feature_10'),
    ('feature_24', 'feature_45'), ('feature_24', 'feature_33'),
    ('feature_29', 'feature_10'), ('feature_29', 'feature_45'),
    ('feature_10', 'feature_45'), ('feature_24', 'feature_22'),
    ('feature_29', 'feature_22'), ('feature_24', 'feature_43'),
]
for f1, f2 in top_num_pairs:
    # Product
    col = f'{f1}_x_{f2}'
    combined[col] = combined[f1] * combined[f2]
    num_interact_cols.append(col)
    # Ratio (safe)
    col = f'{f1}_div_{f2}'
    combined[col] = combined[f1] / (combined[f2] + 1e-8)
    num_interact_cols.append(col)
print(f"  Numeric interactions: {len(num_interact_cols)}")

# --- Fill missing ---
for f in binary_feats:
    combined[f] = combined[f].fillna(combined[f].mode()[0])
for f in num_feats:
    combined[f] = combined[f].fillna(combined[f].median())

# Split
X_static = combined.iloc[:n_train].reset_index(drop=True)
X_test_static = combined.iloc[n_train:].reset_index(drop=True)

# Features for LGB/XGB (everything except raw categoricals)
lgb_xgb_base = (num_feats + binary_feats + miss_cols + miss_interact_cols +
                agg_cols + freq_cols + bin_cols + num_interact_cols)

# Features for CatBoost (include raw cats)
cat_base = (num_feats + binary_feats + miss_cols + miss_interact_cols +
            agg_cols + cat_feats + bin_cols + num_interact_cols)
cat_indices = [cat_base.index(f) for f in cat_feats]

print(f"  LGB/XGB base features: {len(lgb_xgb_base)}")
print(f"  CatBoost base features: {len(cat_base)} ({len(cat_indices)} cat)")
print(f"  Feature eng time: {time.time()-t1:.1f}s")

# ============================================================
# 4. CV TRAINING
# ============================================================
print("\n" + "=" * 60)
print("TRAINING (5-fold CV, single seed)...")
print("=" * 60)

N_FOLDS = 5
SEED = 42
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

oof_lgb = np.zeros(n_train)
oof_xgb = np.zeros(n_train)
oof_cat = np.zeros(n_train)
oof_hgb = np.zeros(n_train)

test_lgb = np.zeros(len(test_id))
test_xgb = np.zeros(len(test_id))
test_cat = np.zeros(len(test_id))
test_hgb = np.zeros(len(test_id))

fold_scores = []

for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_static, y)):
    t_fold = time.time()
    y_tr, y_va = y[tr_idx], y[va_idx]
    print(f"\n--- Fold {fold_idx+1}/{N_FOLDS} (train={len(tr_idx)}, val={len(va_idx)}) ---")

    # === Target encoding (train-fold only, no leakage) ===
    X_tr = X_static.iloc[tr_idx].copy()
    X_va = X_static.iloc[va_idx].copy()
    X_te = X_test_static.copy()

    global_mean = y_tr.mean()
    smoothing = 30

    te_cols = []
    for f in cat_feats:
        stats = pd.DataFrame({'val': X_tr[f], 'target': y_tr})
        agg = stats.groupby('val')['target'].agg(['mean', 'count'])
        agg['te'] = (agg['count'] * agg['mean'] + smoothing * global_mean) / (agg['count'] + smoothing)
        te_map = agg['te'].to_dict()

        col = f'{f}_te'
        X_tr[col] = X_tr[f].map(te_map).fillna(global_mean).astype(np.float32)
        X_va[col] = X_va[f].map(te_map).fillna(global_mean).astype(np.float32)
        X_te[col] = X_te[f].map(te_map).fillna(global_mean).astype(np.float32)
        te_cols.append(col)

    # === WoE encoding ===
    woe_cols = []
    for f in cat_feats:
        stats = pd.DataFrame({'val': X_tr[f], 'target': y_tr})
        grouped = stats.groupby('val')['target'].agg(['sum', 'count'])
        grouped['non_event'] = grouped['count'] - grouped['sum']
        total_event = y_tr.sum()
        total_non = len(y_tr) - total_event
        grouped['dist_event'] = (grouped['sum'] + 0.5) / (total_event + 1)
        grouped['dist_non'] = (grouped['non_event'] + 0.5) / (total_non + 1)
        grouped['woe'] = np.log(grouped['dist_non'] / grouped['dist_event'])
        woe_map = grouped['woe'].to_dict()

        col = f'{f}_woe'
        X_tr[col] = X_tr[f].map(woe_map).fillna(0).astype(np.float32)
        X_va[col] = X_va[f].map(woe_map).fillna(0).astype(np.float32)
        X_te[col] = X_te[f].map(woe_map).fillna(0).astype(np.float32)
        woe_cols.append(col)

    # === Categorical interaction TE (top pairs) ===
    cat_interact_te_cols = []
    cat_pairs = [
        ('feature_25', 'feature_7'), ('feature_25', 'feature_3'),
        ('feature_7', 'feature_23'), ('feature_35', 'feature_25'),
        ('feature_12', 'feature_7'), ('feature_25', 'feature_23'),
    ]
    for f1, f2 in cat_pairs:
        combo_col = f'{f1}_X_{f2}'
        X_tr[combo_col] = X_tr[f1].astype(str) + '_' + X_tr[f2].astype(str)
        X_va[combo_col] = X_va[f1].astype(str) + '_' + X_va[f2].astype(str)
        X_te[combo_col] = X_te[f1].astype(str) + '_' + X_te[f2].astype(str)

        stats = pd.DataFrame({'val': X_tr[combo_col], 'target': y_tr})
        agg = stats.groupby('val')['target'].agg(['mean', 'count'])
        agg['te'] = (agg['count'] * agg['mean'] + smoothing * global_mean) / (agg['count'] + smoothing)
        te_map = agg['te'].to_dict()

        te_col = f'{combo_col}_te'
        X_tr[te_col] = X_tr[combo_col].map(te_map).fillna(global_mean).astype(np.float32)
        X_va[te_col] = X_va[combo_col].map(te_map).fillna(global_mean).astype(np.float32)
        X_te[te_col] = X_te[combo_col].map(te_map).fillna(global_mean).astype(np.float32)
        cat_interact_te_cols.append(te_col)

    # === Final feature lists ===
    lgb_features = lgb_xgb_base + te_cols + woe_cols + cat_interact_te_cols
    X_tr_lgb = X_tr[lgb_features].values.astype(np.float32)
    X_va_lgb = X_va[lgb_features].values.astype(np.float32)
    X_te_lgb = X_te[lgb_features].values.astype(np.float32)

    # CatBoost: raw cats + numeric/miss/agg (no TE/WoE — CatBoost does its own)
    X_tr_cat = X_tr[cat_base].copy()
    X_va_cat = X_va[cat_base].copy()
    X_te_cat = X_te[cat_base].copy()
    for f in cat_feats:
        X_tr_cat[f] = X_tr_cat[f].fillna('_MISS_').astype(str)
        X_va_cat[f] = X_va_cat[f].fillna('_MISS_').astype(str)
        X_te_cat[f] = X_te_cat[f].fillna('_MISS_').astype(str)

    scale_pos = (len(y_tr) - y_tr.sum()) / y_tr.sum()

    # ======== 1. LightGBM (gbdt) ========
    dtrain = lgb.Dataset(X_tr_lgb, label=y_tr)
    dval = lgb.Dataset(X_va_lgb, label=y_va, reference=dtrain)

    m_lgb = lgb.train({
        'objective': 'binary', 'metric': 'average_precision',
        'learning_rate': 0.01, 'num_leaves': 255, 'max_depth': 8,
        'min_child_samples': 30, 'subsample': 0.7, 'colsample_bytree': 0.7,
        'reg_alpha': 0.5, 'reg_lambda': 2.0, 'is_unbalance': True,
        'verbose': -1, 'n_jobs': -1, 'seed': SEED,
        'path_smooth': 10,
    }, dtrain, 5000, valid_sets=[dval],
       callbacks=[lgb.early_stopping(200, verbose=False)])

    p_lgb_va = m_lgb.predict(X_va_lgb)
    p_lgb_te = m_lgb.predict(X_te_lgb)
    oof_lgb[va_idx] = p_lgb_va
    test_lgb += p_lgb_te / N_FOLDS
    sc_lgb = average_precision_score(y_va, p_lgb_va)
    print(f"  LGB:  {sc_lgb:.6f} (iter={m_lgb.best_iteration})", end="")

    # ======== 2. XGBoost ========
    dtrain_x = xgb.DMatrix(X_tr_lgb, label=y_tr)
    dval_x = xgb.DMatrix(X_va_lgb, label=y_va)

    m_xgb = xgb.train({
        'objective': 'binary:logistic', 'eval_metric': 'aucpr',
        'learning_rate': 0.01, 'max_depth': 8, 'min_child_weight': 30,
        'subsample': 0.7, 'colsample_bytree': 0.7,
        'reg_alpha': 0.5, 'reg_lambda': 2.0,
        'scale_pos_weight': scale_pos, 'tree_method': 'hist',
        'grow_policy': 'lossguide', 'max_leaves': 255,
        'nthread': -1, 'seed': SEED,
    }, dtrain_x, 5000, evals=[(dval_x, 'v')],
       early_stopping_rounds=200, verbose_eval=False)

    p_xgb_va = m_xgb.predict(dval_x)
    p_xgb_te = m_xgb.predict(xgb.DMatrix(X_te_lgb))
    oof_xgb[va_idx] = p_xgb_va
    test_xgb += p_xgb_te / N_FOLDS
    sc_xgb = average_precision_score(y_va, p_xgb_va)
    print(f" | XGB: {sc_xgb:.6f} (iter={m_xgb.best_iteration})", end="")

    # ======== 3. CatBoost ========
    m_cat = CatBoostClassifier(
        iterations=3000, learning_rate=0.03, depth=8, l2_leaf_reg=3.0,
        auto_class_weights='Balanced', eval_metric='PRAUC',
        cat_features=cat_indices, random_seed=SEED, verbose=0,
        early_stopping_rounds=200, task_type='CPU',
        bootstrap_type='Bayesian', bagging_temperature=0.8,
        grow_policy='Lossguide', max_leaves=255,
    )
    m_cat.fit(X_tr_cat, y_tr, eval_set=(X_va_cat, y_va), verbose=0)

    p_cat_va = m_cat.predict_proba(X_va_cat)[:, 1]
    p_cat_te = m_cat.predict_proba(X_te_cat)[:, 1]
    oof_cat[va_idx] = p_cat_va
    test_cat += p_cat_te / N_FOLDS
    sc_cat = average_precision_score(y_va, p_cat_va)
    print(f" | CAT: {sc_cat:.6f} (iter={m_cat.best_iteration_})", end="")

    # ======== 4. HistGradientBoosting (sklearn - fast, different) ========
    m_hgb = HistGradientBoostingClassifier(
        max_iter=2000, learning_rate=0.02, max_leaf_nodes=127, max_depth=8,
        min_samples_leaf=30, l2_regularization=1.0,
        class_weight='balanced', early_stopping=True, validation_fraction=0.15,
        n_iter_no_change=100, scoring='average_precision',
        random_state=SEED
    )
    m_hgb.fit(X_tr_lgb, y_tr)
    p_hgb_va = m_hgb.predict_proba(X_va_lgb)[:, 1]
    p_hgb_te = m_hgb.predict_proba(X_te_lgb)[:, 1]
    oof_hgb[va_idx] = p_hgb_va
    test_hgb += p_hgb_te / N_FOLDS
    sc_hgb = average_precision_score(y_va, p_hgb_va)
    print(f" | HGB: {sc_hgb:.6f}")

    fold_scores.append((sc_lgb, sc_xgb, sc_cat, sc_hgb))
    print(f"  Fold time: {time.time()-t_fold:.1f}s")

# ============================================================
# 5. RESULTS + ENSEMBLE
# ============================================================
print("\n" + "=" * 60)
print("RESULTS")
print("=" * 60)

for name, oof in [('LGB', oof_lgb), ('XGB', oof_xgb), ('CAT', oof_cat), ('HGB', oof_hgb)]:
    print(f"  {name} OOF PR-AUC: {average_precision_score(y, oof):.6f}")

# Rank-based blending (more robust than raw probabilities)
def rank_norm(arr):
    return rankdata(arr) / len(arr)

oof_lgb_r = rank_norm(oof_lgb)
oof_xgb_r = rank_norm(oof_xgb)
oof_cat_r = rank_norm(oof_cat)
oof_hgb_r = rank_norm(oof_hgb)

# Grid search best weights
print("\nOptimizing ensemble weights (grid search)...")
best_score = -1
best_w = None

for w1 in np.arange(0, 0.55, 0.05):
    for w2 in np.arange(0, 0.55, 0.05):
        for w3 in np.arange(0, 1.05 - w1 - w2, 0.05):
            w4 = 1.0 - w1 - w2 - w3
            if w4 < -0.01:
                continue
            w4 = max(w4, 0)
            blend = w1*oof_lgb_r + w2*oof_xgb_r + w3*oof_cat_r + w4*oof_hgb_r
            sc = average_precision_score(y, blend)
            if sc > best_score:
                best_score = sc
                best_w = (w1, w2, w3, w4)

print(f"\nBest weights: LGB={best_w[0]:.2f} XGB={best_w[1]:.2f} CAT={best_w[2]:.2f} HGB={best_w[3]:.2f}")
print(f"Rank-ensemble OOF PR-AUC: {best_score:.6f}")

# Also try raw probability ensemble
best_raw = -1
best_raw_w = None
for w1 in np.arange(0, 0.55, 0.05):
    for w2 in np.arange(0, 0.55, 0.05):
        for w3 in np.arange(0, 1.05 - w1 - w2, 0.05):
            w4 = 1.0 - w1 - w2 - w3
            if w4 < -0.01:
                continue
            w4 = max(w4, 0)
            blend = w1*oof_lgb + w2*oof_xgb + w3*oof_cat + w4*oof_hgb
            sc = average_precision_score(y, blend)
            if sc > best_raw:
                best_raw = sc
                best_raw_w = (w1, w2, w3, w4)

print(f"\nRaw-ensemble OOF PR-AUC: {best_raw:.6f}")
print(f"Raw weights: LGB={best_raw_w[0]:.2f} XGB={best_raw_w[1]:.2f} CAT={best_raw_w[2]:.2f} HGB={best_raw_w[3]:.2f}")

# Use whichever is better
if best_score >= best_raw:
    print("\n>>> Using RANK-based ensemble")
    test_lgb_r = rank_norm(test_lgb)
    test_xgb_r = rank_norm(test_xgb)
    test_cat_r = rank_norm(test_cat)
    test_hgb_r = rank_norm(test_hgb)
    final_test = best_w[0]*test_lgb_r + best_w[1]*test_xgb_r + best_w[2]*test_cat_r + best_w[3]*test_hgb_r
    final_score = best_score
else:
    print("\n>>> Using RAW probability ensemble")
    final_test = best_raw_w[0]*test_lgb + best_raw_w[1]*test_xgb + best_raw_w[2]*test_cat + best_raw_w[3]*test_hgb
    final_score = best_raw

print(f"\nFinal OOF PR-AUC: {final_score:.6f}")
print(f"vs V1 (0.066522): {final_score - 0.066522:+.6f}")
print(f"vs Zerve baseline (0.066397): {final_score - 0.066397:+.6f}")

# ============================================================
# 6. SAVE SUBMISSION
# ============================================================
sub = pd.DataFrame({'id': test_id, 'target': final_test})
out = '/Users/gunasekaran/Documents/Workspace/Zerve Hackathon/submission_v2.csv'
sub.to_csv(out, index=False)
print(f"\nSubmission saved: {out}")
print(f"Target: min={sub['target'].min():.6f} max={sub['target'].max():.6f} mean={sub['target'].mean():.6f}")
print(sub.head())

print(f"\nTotal time: {time.time()-t0:.1f}s")
print("DONE!")
