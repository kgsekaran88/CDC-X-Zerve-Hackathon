"""
CDCxZerve Hackathon - Improved Insurance Claim Prediction Pipeline
Target metric: PR-AUC (average_precision_score)
Improvements over baseline (0.066):
  1. Target encoding for categoricals (instead of label encoding)
  2. Interaction features from high-signal missingness patterns
  3. Frequency encoding for high-cardinality features
  4. CatBoost native categorical handling
  5. Lower learning rate + more rounds for LGB/XGB
  6. Multi-seed averaging for stability
  7. Optimized ensemble weights
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from scipy.optimize import minimize
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool


# ============================================================
# 1. LOAD DATA
# ============================================================
print("=" * 60)
print("STEP 1: Loading data...")
train = pd.read_csv('/Users/gunasekaran/Downloads/training_data.csv')
test = pd.read_csv('/Users/gunasekaran/Downloads/test_data_hackathon.csv')

y = train['target'].values
train_id = train['id'].values
test_id = test['id'].values

print(f"Train: {train.shape}, Test: {test.shape}, Positive rate: {y.mean():.4f}")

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

all_raw_feats = binary_feats + cat_feats + num_feats

# ============================================================
# 3. PREPROCESSING (done once, no target leakage here)
# ============================================================
print("\nSTEP 2: Preprocessing...")

# Combine for consistent processing
combined = pd.concat([train[all_raw_feats], test[all_raw_feats]], axis=0, ignore_index=True)
n_train = len(train)

# 3a. Missing indicators for features with significant missingness-target correlation
# From EDA: feature_15 (11x), feature_35 (8.9x), feature_34 (5.2x), feature_31 (2.7x),
#            feature_12 (2.3x), feature_28 (2.2x)
high_lift_missing = ['feature_15', 'feature_35', 'feature_34', 'feature_31', 'feature_12', 'feature_28']
# Also add medium-lift and high-volume missing
medium_missing = ['feature_39', 'feature_8', 'feature_45', 'feature_38']
all_missing_feats = high_lift_missing + medium_missing

miss_indicator_cols = []
for f in all_missing_feats:
    col_name = f'{f}_missing'
    combined[col_name] = combined[f].isnull().astype(np.int8)
    miss_indicator_cols.append(col_name)
print(f"  Created {len(miss_indicator_cols)} missing indicators")

# 3b. Interaction features (missingness interactions - these are huge signals!)
combined['miss_15_x_35'] = combined['feature_15_missing'] * combined['feature_35_missing']
combined['miss_15_x_34'] = combined['feature_15_missing'] * combined['feature_34_missing']
combined['miss_35_x_34'] = combined['feature_35_missing'] * combined['feature_34_missing']
combined['miss_15_x_35_x_34'] = combined['feature_15_missing'] * combined['feature_35_missing'] * combined['feature_34_missing']
combined['miss_31_x_12'] = combined['feature_31_missing'] * combined['feature_12_missing']
combined['miss_28_x_12'] = combined['feature_28_missing'] * combined['feature_12_missing']
interaction_cols = ['miss_15_x_35', 'miss_15_x_34', 'miss_35_x_34', 'miss_15_x_35_x_34', 'miss_31_x_12', 'miss_28_x_12']

# 3c. Numeric interactions (top correlated features)
combined['feat24_x_29'] = combined['feature_24'] * combined['feature_29']
combined['feat24_x_10'] = combined['feature_24'] * combined['feature_10']
combined['feat24_x_22'] = combined['feature_24'] * combined['feature_22']
combined['feat24_x_45'] = combined['feature_24'] * combined['feature_45']
combined['feat29_x_10'] = combined['feature_29'] * combined['feature_10']
numeric_interaction_cols = ['feat24_x_29', 'feat24_x_10', 'feat24_x_22', 'feat24_x_45', 'feat29_x_10']

# 3d. Aggregate features
combined['count_missing'] = combined[all_raw_feats].isnull().sum(axis=1)
combined['sum_binary'] = combined[binary_feats].sum(axis=1)
combined['sum_high_risk_binary'] = combined[['feature_11','feature_16','feature_21','feature_22','feature_32']].sum(axis=1)
agg_cols = ['count_missing', 'sum_binary', 'sum_high_risk_binary']

# 3e. Fill missing values
# Binary: fill with mode (0 or 1)
for f in binary_feats:
    mode_val = combined[f].mode()[0]
    combined[f] = combined[f].fillna(mode_val)

# Numeric: fill with median
for f in num_feats:
    med_val = combined[f].median()
    combined[f] = combined[f].fillna(med_val)

# Categorical: leave NaN for now (will handle per-model)

# 3f. Frequency encoding for ALL categoricals (used by LGB/XGB)
freq_enc_cols = []
for f in cat_feats:
    col_name = f'{f}_freq'
    freq_map = combined[f].value_counts(normalize=True, dropna=False)
    combined[col_name] = combined[f].map(freq_map).fillna(0).astype(np.float32)
    freq_enc_cols.append(col_name)
print(f"  Created {len(freq_enc_cols)} frequency-encoded columns")

# Split back
X_all = combined.iloc[:n_train].copy()
X_test_all = combined.iloc[n_train:].copy().reset_index(drop=True)

print(f"  Features available: {X_all.shape[1]} columns total")
assert len(X_all) == len(y)
assert len(X_test_all) == len(test_id)

# ============================================================
# 4. DEFINE FEATURE SETS PER MODEL
# ============================================================
# For LGB/XGB: use numeric + binary + missing indicators + interactions + freq encoding + agg
# (NO raw categoricals - use freq encoding instead)
lgb_xgb_features = (num_feats + binary_feats + miss_indicator_cols +
                     interaction_cols + numeric_interaction_cols +
                     freq_enc_cols + agg_cols)

# For CatBoost: use numeric + binary + missing indicators + interactions + agg + RAW categoricals
# CatBoost handles categoricals natively
cat_features_for_catboost = (num_feats + binary_feats + miss_indicator_cols +
                              interaction_cols + numeric_interaction_cols +
                              cat_feats + agg_cols)
cat_feature_indices = [cat_features_for_catboost.index(f) for f in cat_feats]

print(f"\n  LGB/XGB feature count: {len(lgb_xgb_features)}")
print(f"  CatBoost feature count: {len(cat_features_for_catboost)} ({len(cat_feature_indices)} categorical)")

# ============================================================
# 5. CROSS-VALIDATION WITH TARGET ENCODING + TRAINING
# ============================================================
print("\n" + "=" * 60)
print("STEP 3: 5-Fold Stratified CV Training...")
print("=" * 60)

N_FOLDS = 5
N_SEEDS = 3  # Multi-seed averaging

# Storage
oof_lgb = np.zeros(len(y))
oof_xgb = np.zeros(len(y))
oof_cat = np.zeros(len(y))

test_lgb = np.zeros(len(test_id))
test_xgb = np.zeros(len(test_id))
test_cat = np.zeros(len(test_id))

fold_scores = {'lgb': [], 'xgb': [], 'cat': []}

for seed_idx in range(N_SEEDS):
    seed = 42 + seed_idx * 11
    print(f"\n--- Seed {seed} ({seed_idx+1}/{N_SEEDS}) ---")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_all, y)):
        print(f"\n  Fold {fold_idx+1}/{N_FOLDS} (seed={seed})...")

        y_tr, y_va = y[tr_idx], y[va_idx]

        # ----- TARGET ENCODING (computed on train fold only) -----
        X_tr_raw = X_all.iloc[tr_idx].copy()
        X_va_raw = X_all.iloc[va_idx].copy()
        X_te_raw = X_test_all.copy()

        global_mean = y_tr.mean()
        smoothing = 50  # regularization parameter

        for f in cat_feats:
            # Compute target stats from train fold only
            stats = X_tr_raw[[f]].copy()
            stats['target'] = y_tr
            agg = stats.groupby(f)['target'].agg(['mean', 'count'])
            # Smoothed target encoding: (count * mean + smoothing * global_mean) / (count + smoothing)
            agg['te'] = (agg['count'] * agg['mean'] + smoothing * global_mean) / (agg['count'] + smoothing)
            te_map = agg['te'].to_dict()

            col_name = f'{f}_te'
            X_tr_raw[col_name] = X_tr_raw[f].map(te_map).fillna(global_mean).astype(np.float32)
            X_va_raw[col_name] = X_va_raw[f].map(te_map).fillna(global_mean).astype(np.float32)
            X_te_raw[col_name] = X_te_raw[f].map(te_map).fillna(global_mean).astype(np.float32)

        te_cols = [f'{f}_te' for f in cat_feats]

        # ----- LGB/XGB features: add target encoding -----
        lgb_xgb_features_full = lgb_xgb_features + te_cols

        X_tr_lgb = X_tr_raw[lgb_xgb_features_full].values.astype(np.float32)
        X_va_lgb = X_va_raw[lgb_xgb_features_full].values.astype(np.float32)
        X_te_lgb = X_te_raw[lgb_xgb_features_full].values.astype(np.float32)

        # ----- CatBoost features -----
        X_tr_cat_df = X_tr_raw[cat_features_for_catboost].copy()
        X_va_cat_df = X_va_raw[cat_features_for_catboost].copy()
        X_te_cat_df = X_te_raw[cat_features_for_catboost].copy()

        # Fill NaN in cat features with string 'MISSING' for CatBoost
        for f in cat_feats:
            X_tr_cat_df[f] = X_tr_cat_df[f].fillna('MISSING').astype(str)
            X_va_cat_df[f] = X_va_cat_df[f].fillna('MISSING').astype(str)
            X_te_cat_df[f] = X_te_cat_df[f].fillna('MISSING').astype(str)

        # ======== LightGBM ========
        dtrain = lgb.Dataset(X_tr_lgb, label=y_tr)
        dval = lgb.Dataset(X_va_lgb, label=y_va, reference=dtrain)

        lgb_params = {
            'objective': 'binary',
            'metric': 'average_precision',
            'learning_rate': 0.01,
            'num_leaves': 255,
            'max_depth': 8,
            'min_child_samples': 50,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'is_unbalance': True,
            'verbose': -1,
            'n_jobs': -1,
            'seed': seed,
        }

        lgb_model = lgb.train(
            lgb_params, dtrain, num_boost_round=5000,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(200, verbose=False)]
        )

        p_va_lgb = lgb_model.predict(X_va_lgb)
        p_te_lgb = lgb_model.predict(X_te_lgb)

        oof_lgb[va_idx] += p_va_lgb / N_SEEDS
        test_lgb += p_te_lgb / (N_FOLDS * N_SEEDS)

        lgb_score = average_precision_score(y_va, p_va_lgb)
        print(f"    LGB PR-AUC: {lgb_score:.6f} (best_iter={lgb_model.best_iteration})")

        # ======== XGBoost ========
        dtrain_xgb = xgb.DMatrix(X_tr_lgb, label=y_tr)
        dval_xgb = xgb.DMatrix(X_va_lgb, label=y_va)

        scale_pos = (len(y_tr) - y_tr.sum()) / y_tr.sum()

        xgb_params = {
            'objective': 'binary:logistic',
            'eval_metric': 'aucpr',
            'learning_rate': 0.01,
            'max_depth': 8,
            'min_child_weight': 50,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'scale_pos_weight': scale_pos,
            'tree_method': 'hist',
            'nthread': -1,
            'seed': seed,
        }

        xgb_model = xgb.train(
            xgb_params, dtrain_xgb, num_boost_round=5000,
            evals=[(dval_xgb, 'val')],
            early_stopping_rounds=200,
            verbose_eval=False
        )

        p_va_xgb = xgb_model.predict(dval_xgb)
        p_te_xgb = xgb_model.predict(xgb.DMatrix(X_te_lgb))

        oof_xgb[va_idx] += p_va_xgb / N_SEEDS
        test_xgb += p_te_xgb / (N_FOLDS * N_SEEDS)

        xgb_score = average_precision_score(y_va, p_va_xgb)
        print(f"    XGB PR-AUC: {xgb_score:.6f} (best_iter={xgb_model.best_iteration})")

        # ======== CatBoost ========
        cat_model = CatBoostClassifier(
            iterations=5000,
            learning_rate=0.03,
            depth=8,
            l2_leaf_reg=3.0,
            auto_class_weights='Balanced',
            eval_metric='PRAUC',
            cat_features=cat_feature_indices,
            random_seed=seed,
            verbose=0,
            early_stopping_rounds=200,
            task_type='CPU',
        )

        cat_model.fit(
            X_tr_cat_df, y_tr,
            eval_set=(X_va_cat_df, y_va),
            verbose=0
        )

        p_va_cat = cat_model.predict_proba(X_va_cat_df)[:, 1]
        p_te_cat = cat_model.predict_proba(X_te_cat_df)[:, 1]

        oof_cat[va_idx] += p_va_cat / N_SEEDS
        test_cat += p_te_cat / (N_FOLDS * N_SEEDS)

        cat_score = average_precision_score(y_va, p_va_cat)
        print(f"    CAT PR-AUC: {cat_score:.6f} (best_iter={cat_model.best_iteration_})")

        if seed_idx == 0:
            fold_scores['lgb'].append(lgb_score)
            fold_scores['xgb'].append(xgb_score)
            fold_scores['cat'].append(cat_score)

# ============================================================
# 6. RESULTS SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("STEP 4: Results Summary")
print("=" * 60)

lgb_oof_score = average_precision_score(y, oof_lgb)
xgb_oof_score = average_precision_score(y, oof_xgb)
cat_oof_score = average_precision_score(y, oof_cat)

print(f"\nOverall OOF PR-AUC ({N_SEEDS}-seed average):")
print(f"  LightGBM: {lgb_oof_score:.6f}")
print(f"  XGBoost:  {xgb_oof_score:.6f}")
print(f"  CatBoost: {cat_oof_score:.6f}")

print(f"\nPer-fold PR-AUC (seed 42):")
for model in ['lgb', 'xgb', 'cat']:
    scores = fold_scores[model]
    print(f"  {model}: {[f'{s:.6f}' for s in scores]} mean={np.mean(scores):.6f} std={np.std(scores):.6f}")

# ============================================================
# 7. ENSEMBLE OPTIMIZATION
# ============================================================
print("\n" + "=" * 60)
print("STEP 5: Ensemble Weight Optimization")
print("=" * 60)

def neg_prauc(weights):
    w = weights / weights.sum()
    blend = w[0] * oof_lgb + w[1] * oof_xgb + w[2] * oof_cat
    return -average_precision_score(y, blend)

# Grid search for robustness (SLSQP can get stuck in local minima)
best_score = -1
best_w = np.array([1/3, 1/3, 1/3])

for w1 in np.arange(0, 1.05, 0.05):
    for w2 in np.arange(0, 1.05 - w1, 0.05):
        w3 = 1.0 - w1 - w2
        if w3 < 0:
            continue
        blend = w1 * oof_lgb + w2 * oof_xgb + w3 * oof_cat
        score = average_precision_score(y, blend)
        if score > best_score:
            best_score = score
            best_w = np.array([w1, w2, w3])

print(f"\nBest ensemble weights: LGB={best_w[0]:.2f}, XGB={best_w[1]:.2f}, CAT={best_w[2]:.2f}")
print(f"Ensemble OOF PR-AUC: {best_score:.6f}")
print(f"vs LGB alone:  {best_score - lgb_oof_score:+.6f}")
print(f"vs XGB alone:  {best_score - xgb_oof_score:+.6f}")
print(f"vs CAT alone:  {best_score - cat_oof_score:+.6f}")
print(f"vs Zerve baseline (0.066): {best_score - 0.066397:+.6f}")

# ============================================================
# 8. GENERATE SUBMISSION
# ============================================================
print("\n" + "=" * 60)
print("STEP 6: Generating submission...")
print("=" * 60)

test_blend = best_w[0] * test_lgb + best_w[1] * test_xgb + best_w[2] * test_cat

sub = pd.DataFrame({'id': test_id, 'target': test_blend})

out_path = '/Users/gunasekaran/Documents/Workspace/Zerve Hackathon/submission_improved.csv'
sub.to_csv(out_path, index=False)

print(f"\nSubmission saved to: {out_path}")
print(f"Shape: {sub.shape}")
print(f"Target stats: min={sub['target'].min():.6f}, max={sub['target'].max():.6f}, mean={sub['target'].mean():.6f}")
print(f"\nFirst 5 rows:")
print(sub.head())

# Also save individual model predictions for analysis
sub_all = pd.DataFrame({
    'id': test_id,
    'lgb': test_lgb,
    'xgb': test_xgb,
    'cat': test_cat,
    'ensemble': test_blend
})
sub_all.to_csv('/Users/gunasekaran/Documents/Workspace/Zerve Hackathon/all_model_preds.csv', index=False)

print(f"\nAll model predictions saved to all_model_preds.csv")
print("\n✅ PIPELINE COMPLETE!")
