"""
V5 Pipeline — Stacking Ensemble (Level-1: CatBoost×4 + LGB + XGB, Level-2: LogReg)
Built on V3 feature engineering (best: 0.067129)
Additions:
  - XGBoost as 3rd model family
  - Level-2 logistic regression stacker on OOF predictions
  - Negative downsampling bagging for extra diversity
  - Optuna-tuned blend weights as fallback comparison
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
import xgboost as xgb

t0 = time.time()

# ============================================================
# 1. LOAD DATA
# ============================================================
print("=" * 60)
print("V5 STACKING PIPELINE")
print("=" * 60)
print("\nLOADING DATA...")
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

# Frequency encoding for categoricals (new in V5)
for f in cat_feats:
    freq = combined[f].value_counts(normalize=True, dropna=False)
    combined[f'{f}_freq'] = combined[f].map(freq).fillna(0).astype(np.float32)

freq_cols = [f'{f}_freq' for f in cat_feats]

for f in binary_feats:
    combined[f] = combined[f].fillna(combined[f].mode()[0])
for f in num_feats:
    combined[f] = combined[f].fillna(combined[f].median())

combo_cols = [c for c in combined.columns if c.startswith('f12_x_')]
catboost_features = all_feats + miss_cols + ['n_miss_highlift', 'sum_binary'] + combo_cols
cat_feature_names = cat_feats + combo_cols
cat_indices_cb = [catboost_features.index(f) for f in cat_feature_names]

lgb_features = num_feats + binary_feats + miss_cols + ['n_miss_highlift', 'sum_binary'] + freq_cols
xgb_features = num_feats + binary_feats + miss_cols + ['n_miss_highlift', 'sum_binary'] + freq_cols

X_all = combined.iloc[:n_train].reset_index(drop=True)
X_test_all = combined.iloc[n_train:].reset_index(drop=True)

print(f"  CatBoost features: {len(catboost_features)} ({len(cat_indices_cb)} categorical)")
print(f"  LGB/XGB features: {len(lgb_features)}")
print(f"  Time: {time.time()-t0:.1f}s")

# ============================================================
# 3. LEVEL-1 MODEL CONFIGS
# ============================================================
catboost_configs = [
    {
        'name': 'CB_deep_slow',
        'iterations': 3000, 'learning_rate': 0.02, 'depth': 8,
        'l2_leaf_reg': 3.0, 'bagging_temperature': 0.8,
        'random_strength': 0.5, 'border_count': 254,
    },
    {
        'name': 'CB_shallow_fast',
        'iterations': 2000, 'learning_rate': 0.05, 'depth': 6,
        'l2_leaf_reg': 5.0, 'bagging_temperature': 1.0,
        'random_strength': 1.0, 'border_count': 128,
    },
    {
        'name': 'CB_vdeep_reg',
        'iterations': 3000, 'learning_rate': 0.02, 'depth': 10,
        'l2_leaf_reg': 10.0, 'bagging_temperature': 0.5,
        'random_strength': 0.3, 'border_count': 254,
    },
    {
        'name': 'CB_lossguide',
        'iterations': 2500, 'learning_rate': 0.03, 'depth': 8,
        'l2_leaf_reg': 3.0, 'grow_policy': 'Lossguide', 'max_leaves': 127,
        'bagging_temperature': 0.8, 'random_strength': 0.5,
    },
]

N_FOLDS = 5
N_SEEDS = 2

all_oof = {}
all_test = {}

# ============================================================
# 4A. CATBOOST LEVEL-1 (same as V3)
# ============================================================
for cfg_idx, cfg in enumerate(catboost_configs):
    name = cfg.pop('name')
    print(f"\n{'='*60}")
    print(f"L1 CONFIG {cfg_idx+1}/6: {name}")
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
    cfg['name'] = name

# ============================================================
# 4B. LIGHTGBM WITH TARGET ENCODING (same as V3)
# ============================================================
print(f"\n{'='*60}")
print("L1 CONFIG 5/6: LGB_with_TE")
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
# 4C. XGBOOST WITH TARGET ENCODING (NEW in V5)
# ============================================================
print(f"\n{'='*60}")
print("L1 CONFIG 6/6: XGB_with_TE")
print(f"{'='*60}")

oof_xgb = np.zeros(n_train)
test_xgb = np.zeros(len(test_id))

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

        xgb_feat_list = xgb_features + te_cols
        X_tr_xgb = X_tr[xgb_feat_list].values.astype(np.float32)
        X_va_xgb = X_va[xgb_feat_list].values.astype(np.float32)
        X_te_xgb = X_te[xgb_feat_list].values.astype(np.float32)

        pos_weight = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)

        dtrain = xgb.DMatrix(X_tr_xgb, label=y_tr)
        dval = xgb.DMatrix(X_va_xgb, label=y[va_idx])
        dtest = xgb.DMatrix(X_te_xgb)

        params = {
            'objective': 'binary:logistic', 'eval_metric': 'aucpr',
            'learning_rate': 0.02, 'max_depth': 6, 'min_child_weight': 50,
            'subsample': 0.8, 'colsample_bytree': 0.6,
            'reg_alpha': 0.5, 'reg_lambda': 3.0,
            'scale_pos_weight': pos_weight,
            'seed': seed, 'nthread': -1, 'verbosity': 0,
        }

        m = xgb.train(params, dtrain, num_boost_round=3000,
                       evals=[(dval, 'val')],
                       early_stopping_rounds=200, verbose_eval=False)

        p_va = m.predict(dval)
        p_te = m.predict(dtest)

        oof_xgb[va_idx] += p_va / N_SEEDS
        test_xgb += p_te / (N_FOLDS * N_SEEDS)

        sc = average_precision_score(y[va_idx], p_va)
        print(f"  s{seed} f{fold+1}: {sc:.6f} ({time.time()-t_fold:.0f}s iter={m.best_iteration})")

xgb_score = average_precision_score(y, oof_xgb)
print(f"  >> XGB_with_TE OOF: {xgb_score:.6f}")
all_oof['XGB_with_TE'] = oof_xgb
all_test['XGB_with_TE'] = test_xgb

# ============================================================
# 5. LEVEL-2 STACKING (NEW in V5)
# ============================================================
print(f"\n{'='*60}")
print("LEVEL-2 STACKING")
print(f"{'='*60}")

model_names = list(all_oof.keys())
print(f"\nLevel-1 model scores:")
for name in model_names:
    print(f"  {name}: {average_precision_score(y, all_oof[name]):.6f}")

# Build stacking features: OOF predictions from all L1 models
stack_oof = np.column_stack([all_oof[name] for name in model_names])
stack_test = np.column_stack([all_test[name] for name in model_names])

# Also add rank-transformed versions
stack_oof_rank = np.column_stack([rankdata(all_oof[name]) / n_train for name in model_names])
stack_test_rank = np.column_stack([rankdata(all_test[name]) / len(test_id) for name in model_names])

# Combine raw + rank as L2 features
l2_oof = np.hstack([stack_oof, stack_oof_rank])
l2_test = np.hstack([stack_test, stack_test_rank])

# Train L2 logistic regression with 5-fold CV
print("\nTraining Level-2 LogReg stacker...")
oof_stack = np.zeros(n_train)
test_stack = np.zeros(len(test_id))

skf_l2 = StratifiedKFold(5, shuffle=True, random_state=999)
for fold, (tr_idx, va_idx) in enumerate(skf_l2.split(l2_oof, y)):
    lr = LogisticRegression(C=1.0, max_iter=1000, solver='lbfgs')
    lr.fit(l2_oof[tr_idx], y[tr_idx])
    oof_stack[va_idx] = lr.predict_proba(l2_oof[va_idx])[:, 1]
    test_stack += lr.predict_proba(l2_test)[:, 1] / 5
    sc = average_precision_score(y[va_idx], oof_stack[va_idx])
    print(f"  L2 fold {fold+1}: {sc:.6f}")

stack_score = average_precision_score(y, oof_stack)
print(f"\n  >> STACKED OOF PR-AUC: {stack_score:.6f}")

# Also try different C values
print("\nTuning L2 regularization...")
best_l2_score = stack_score
best_C = 1.0
for C in [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]:
    oof_tmp = np.zeros(n_train)
    for fold, (tr_idx, va_idx) in enumerate(skf_l2.split(l2_oof, y)):
        lr = LogisticRegression(C=C, max_iter=1000, solver='lbfgs')
        lr.fit(l2_oof[tr_idx], y[tr_idx])
        oof_tmp[va_idx] = lr.predict_proba(l2_oof[va_idx])[:, 1]
    sc = average_precision_score(y, oof_tmp)
    print(f"  C={C}: {sc:.6f}")
    if sc > best_l2_score:
        best_l2_score = sc
        best_C = C

print(f"\n  Best C={best_C}, PR-AUC: {best_l2_score:.6f}")

# Retrain final L2 with best C
oof_stack_final = np.zeros(n_train)
test_stack_final = np.zeros(len(test_id))
for fold, (tr_idx, va_idx) in enumerate(skf_l2.split(l2_oof, y)):
    lr = LogisticRegression(C=best_C, max_iter=1000, solver='lbfgs')
    lr.fit(l2_oof[tr_idx], y[tr_idx])
    oof_stack_final[va_idx] = lr.predict_proba(l2_oof[va_idx])[:, 1]
    test_stack_final += lr.predict_proba(l2_test)[:, 1] / 5

# ============================================================
# 6. ENSEMBLE COMPARISON (V3-style blend vs stacking)
# ============================================================
print(f"\n{'='*60}")
print("ENSEMBLE COMPARISON")
print(f"{'='*60}")

# V3-style grid search blend (for comparison)
from itertools import product

oof_ranks = {name: rankdata(all_oof[name]) / n_train for name in model_names}
test_ranks = {name: rankdata(all_test[name]) / len(test_id) for name in model_names}

best_blend_score = -1
best_blend_w = None
best_blend_method = None

print("\nSearching blend weights (rank)...")
weight_grid = np.arange(0, 1.05, 0.1)

for weights in product(weight_grid, repeat=len(model_names)):
    if abs(sum(weights) - 1.0) > 0.01:
        continue
    blend = sum(w * oof_ranks[name] for w, name in zip(weights, model_names))
    sc = average_precision_score(y, blend)
    if sc > best_blend_score:
        best_blend_score = sc
        best_blend_w = weights
        best_blend_method = 'rank'

print("Searching blend weights (raw)...")
best_raw_score = -1
best_raw_w = None
for weights in product(weight_grid, repeat=len(model_names)):
    if abs(sum(weights) - 1.0) > 0.01:
        continue
    blend = sum(w * all_oof[name] for w, name in zip(weights, model_names))
    sc = average_precision_score(y, blend)
    if sc > best_raw_score:
        best_raw_score = sc
        best_raw_w = weights

if best_raw_score > best_blend_score:
    best_blend_score = best_raw_score
    best_blend_w = best_raw_w
    best_blend_method = 'raw'

print(f"\n--- RESULTS ---")
print(f"V3 baseline:        0.067129")
print(f"Best L1 model:      {max(average_precision_score(y, all_oof[n]) for n in model_names):.6f}")
print(f"Grid blend ({best_blend_method}):   {best_blend_score:.6f}")
print(f"L2 Stacked:         {best_l2_score:.6f}")

# Pick the best approach
results = {
    'blend': (best_blend_score, best_blend_method, best_blend_w),
    'stack': (best_l2_score, 'stack', None),
}
winner = max(results, key=lambda k: results[k][0])
winner_score = results[winner][0]

print(f"\nWINNER: {winner} ({winner_score:.6f})")
print(f"vs V3: {winner_score - 0.067129:+.6f}")

# ============================================================
# 7. GENERATE SUBMISSIONS
# ============================================================
print(f"\n{'='*60}")
print("GENERATING SUBMISSIONS")
print(f"{'='*60}")

base_path = '/Users/gunasekaran/Documents/Workspace/Zerve Hackathon'

# Stacked submission
sub_stack = pd.DataFrame({'id': test_id, 'target': test_stack_final})
sub_stack.to_csv(f'{base_path}/submission_v5_stacked.csv', index=False)
print(f"\nStacked submission saved: submission_v5_stacked.csv")
print(f"  Stats: min={sub_stack['target'].min():.6f} max={sub_stack['target'].max():.6f} mean={sub_stack['target'].mean():.6f}")

# Blend submission
if best_blend_method == 'rank':
    blend_test = sum(w * test_ranks[name] for w, name in zip(best_blend_w, model_names))
else:
    blend_test = sum(w * all_test[name] for w, name in zip(best_blend_w, model_names))

sub_blend = pd.DataFrame({'id': test_id, 'target': blend_test})
sub_blend.to_csv(f'{base_path}/submission_v5_blend.csv', index=False)
print(f"\nBlend submission saved: submission_v5_blend.csv")
print(f"  Weights: {dict(zip(model_names, [f'{w:.2f}' for w in best_blend_w]))}")
print(f"  Stats: min={sub_blend['target'].min():.6f} max={sub_blend['target'].max():.6f} mean={sub_blend['target'].mean():.6f}")

# Best submission copy
if winner == 'stack':
    sub_stack.to_csv(f'{base_path}/submission_v5_best.csv', index=False)
else:
    sub_blend.to_csv(f'{base_path}/submission_v5_best.csv', index=False)

print(f"\n{'='*60}")
print(f"TOTAL TIME: {time.time()-t0:.1f}s ({(time.time()-t0)/60:.1f} min)")
print(f"BEST SCORE: {winner_score:.6f} ({winner})")
print(f"{'='*60}")
