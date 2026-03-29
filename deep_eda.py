"""
Deep EDA: Find the real signal, identify noise features, discover hidden patterns.
Goal: Understand WHY the score is capped at ~0.066 and find what to focus on.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

train = pd.read_csv('/Users/gunasekaran/Downloads/training_data.csv')
y = train['target'].values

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

# ===========================================================
# 1. SINGLE-FEATURE PR-AUC (how much does each feature alone predict?)
# ===========================================================
print("=" * 60)
print("1. SINGLE-FEATURE PREDICTIVE POWER (PR-AUC with just 1 feature)")
print("=" * 60)

from sklearn.ensemble import HistGradientBoostingClassifier

single_scores = []
for f in all_feats:
    X_single = train[[f]].copy()
    if f in cat_feats:
        X_single[f] = X_single[f].astype('category').cat.codes
    X_single = X_single.fillna(-999)
    
    # Quick 2-fold CV
    skf = StratifiedKFold(2, shuffle=True, random_state=42)
    oof = np.zeros(len(y))
    for tr, va in skf.split(X_single, y):
        m = HistGradientBoostingClassifier(max_iter=100, max_depth=3, random_state=42,
                                            class_weight='balanced')
        m.fit(X_single.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X_single.iloc[va])[:, 1]
    sc = average_precision_score(y, oof)
    single_scores.append((f, sc))

single_scores.sort(key=lambda x: x[1], reverse=True)
print(f"\n{'Feature':<20} {'PR-AUC':>10} {'Type':>10} {'vs Random':>10}")
print("-" * 55)
baseline = y.mean()  # ~0.0364 = random PR-AUC
for f, sc in single_scores:
    ftype = 'binary' if f in binary_feats else ('cat' if f in cat_feats else 'num')
    lift = sc / baseline
    marker = " <<<" if sc > 0.040 else (" (noise)" if sc < 0.037 else "")
    print(f"  {f:<18} {sc:>10.6f} {ftype:>10} {lift:>10.2f}x{marker}")

# Features with PR-AUC < 0.037 are basically noise
noise_feats = [f for f, sc in single_scores if sc < 0.037]
signal_feats = [f for f, sc in single_scores if sc >= 0.037]
strong_feats = [f for f, sc in single_scores if sc >= 0.040]
print(f"\nNoise features (PR-AUC < 0.037): {len(noise_feats)}")
print(f"Signal features (PR-AUC >= 0.037): {len(signal_feats)}")
print(f"Strong features (PR-AUC >= 0.040): {len(strong_feats)}")

# ===========================================================
# 2. MISSING INDICATOR POWER
# ===========================================================
print("\n" + "=" * 60)
print("2. MISSING INDICATOR SINGLE-FEATURE PR-AUC")
print("=" * 60)

miss_scores = []
for f in all_feats:
    if train[f].isnull().any():
        X_miss = train[f].isnull().astype(int).values.reshape(-1, 1)
        if X_miss.sum() > 10:
            from sklearn.metrics import average_precision_score
            sc = average_precision_score(y, X_miss)
            miss_scores.append((f'{f}_missing', sc, train[f].isnull().mean()))

miss_scores.sort(key=lambda x: x[1], reverse=True)
for name, sc, pct in miss_scores:
    marker = " <<<" if sc > 0.05 else ""
    print(f"  {name:<25} PR-AUC={sc:.6f} missing_pct={pct:.3f}{marker}")

# ===========================================================
# 3. FEATURE PAIR INTERACTIONS (do any 2 features combine better?)
# ===========================================================
print("\n" + "=" * 60)
print("3. TOP FEATURE PAIR INTERACTIONS")
print("=" * 60)

# Test if combining 2 strong features improves over each alone
top10 = [f for f, _ in single_scores[:10]]
pair_results = []

for i in range(len(top10)):
    for j in range(i+1, len(top10)):
        f1, f2 = top10[i], top10[j]
        X_pair = train[[f1, f2]].copy()
        for f in [f1, f2]:
            if f in cat_feats:
                X_pair[f] = X_pair[f].astype('category').cat.codes
        X_pair = X_pair.fillna(-999)
        
        skf = StratifiedKFold(2, shuffle=True, random_state=42)
        oof = np.zeros(len(y))
        for tr, va in skf.split(X_pair, y):
            m = HistGradientBoostingClassifier(max_iter=200, max_depth=4, random_state=42,
                                                class_weight='balanced')
            m.fit(X_pair.iloc[tr], y[tr])
            oof[va] = m.predict_proba(X_pair.iloc[va])[:, 1]
        sc = average_precision_score(y, oof)
        
        sc1 = dict(single_scores)[f1]
        sc2 = dict(single_scores)[f2]
        synergy = sc - max(sc1, sc2)
        pair_results.append((f1, f2, sc, synergy))

pair_results.sort(key=lambda x: x[2], reverse=True)
print(f"\n{'Pair':<40} {'Pair PR-AUC':>12} {'Synergy':>10}")
print("-" * 65)
for f1, f2, sc, syn in pair_results[:15]:
    marker = " +++" if syn > 0.002 else ""
    print(f"  {f1} + {f2:<20} {sc:>12.6f} {syn:>+10.6f}{marker}")

# ===========================================================
# 4. CATBOOST FEATURE IMPORTANCE (Prediction Values)
# ===========================================================
print("\n" + "=" * 60)
print("4. CATBOOST FEATURE IMPORTANCE (quick 1-fold)")
print("=" * 60)

X_full = train[all_feats].copy()
for f in cat_feats:
    X_full[f] = X_full[f].fillna('_MISS_').astype(str)
for f in num_feats + binary_feats:
    X_full[f] = X_full[f].fillna(X_full[f].median())

cat_indices = [all_feats.index(f) for f in cat_feats]

skf = StratifiedKFold(2, shuffle=True, random_state=42)
tr_idx, va_idx = next(iter(skf.split(X_full, y)))

m = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=8,
                        auto_class_weights='Balanced', cat_features=cat_indices,
                        random_seed=42, verbose=0)
m.fit(X_full.iloc[tr_idx], y[tr_idx], eval_set=(X_full.iloc[va_idx], y[va_idx]), verbose=0)

imp = m.get_feature_importance()
feat_imp = sorted(zip(all_feats, imp), key=lambda x: x[1], reverse=True)

print(f"\n{'Feature':<20} {'Importance':>12}")
print("-" * 35)
for f, i in feat_imp:
    marker = " <<<" if i > 3.0 else (" (drop?)" if i < 0.5 else "")
    print(f"  {f:<18} {i:>12.2f}{marker}")

drop_candidates = [f for f, i in feat_imp if i < 0.5]
print(f"\nDrop candidates (importance < 0.5): {len(drop_candidates)}: {drop_candidates}")

# ===========================================================
# 5. ABLATION: CatBoost with only top features vs all features
# ===========================================================
print("\n" + "=" * 60)
print("5. ABLATION: CatBoost with FEWER features")
print("=" * 60)

top_feats_by_imp = [f for f, i in feat_imp if i >= 1.0]
top_cats = [f for f in top_feats_by_imp if f in cat_feats]
top_cat_indices = [top_feats_by_imp.index(f) for f in top_cats]

X_top = train[top_feats_by_imp].copy()
for f in top_cats:
    X_top[f] = X_top[f].fillna('_MISS_').astype(str)
for f in top_feats_by_imp:
    if f not in top_cats:
        X_top[f] = X_top[f].fillna(X_top[f].median())

skf = StratifiedKFold(5, shuffle=True, random_state=42)
oof_all = np.zeros(len(y))
oof_top = np.zeros(len(y))

for fold, (tr, va) in enumerate(skf.split(X_full, y)):
    # All features
    m_all = CatBoostClassifier(iterations=1500, learning_rate=0.03, depth=8,
                                auto_class_weights='Balanced', cat_features=cat_indices,
                                random_seed=42, verbose=0, early_stopping_rounds=150)
    m_all.fit(X_full.iloc[tr], y[tr], eval_set=(X_full.iloc[va], y[va]), verbose=0)
    oof_all[va] = m_all.predict_proba(X_full.iloc[va])[:, 1]
    
    # Top features only
    m_top = CatBoostClassifier(iterations=1500, learning_rate=0.03, depth=8,
                                auto_class_weights='Balanced', cat_features=top_cat_indices,
                                random_seed=42, verbose=0, early_stopping_rounds=150)
    m_top.fit(X_top.iloc[tr], y[tr], eval_set=(X_top.iloc[va], y[va]), verbose=0)
    oof_top[va] = m_top.predict_proba(X_top.iloc[va])[:, 1]
    
    sc_all = average_precision_score(y[va], oof_all[va])
    sc_top = average_precision_score(y[va], oof_top[va])
    print(f"  Fold {fold+1}: All={sc_all:.6f} Top({len(top_feats_by_imp)})={sc_top:.6f} diff={sc_top-sc_all:+.6f}")

print(f"\nOOF All features ({len(all_feats)}): {average_precision_score(y, oof_all):.6f}")
print(f"OOF Top features ({len(top_feats_by_imp)}): {average_precision_score(y, oof_top):.6f}")

print("\n✅ DEEP EDA COMPLETE")
