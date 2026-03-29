import pandas as pd
import numpy as np

train = pd.read_csv('/Users/gunasekaran/Downloads/training_data.csv')
test = pd.read_csv('/Users/gunasekaran/Downloads/test_data_hackathon.csv')

print("=== BASIC STATS ===")
print(f"Train: {train.shape}, Test: {test.shape}")
print(f"Target rate: {train['target'].mean():.4f} ({train['target'].sum()} / {len(train)})")

binary_feats = ['feature_4','feature_5','feature_6','feature_11','feature_14','feature_16','feature_18','feature_19','feature_20','feature_21','feature_22','feature_27','feature_30','feature_32','feature_41','feature_44','feature_46']
cat_feats = ['feature_3','feature_7','feature_8','feature_12','feature_15','feature_23','feature_25','feature_28','feature_31','feature_34','feature_35','feature_39','feature_42','feature_49']
num_feats = ['feature_1','feature_2','feature_9','feature_10','feature_13','feature_17','feature_24','feature_26','feature_29','feature_33','feature_36','feature_37','feature_38','feature_40','feature_43','feature_45','feature_47','feature_48','feature_50']

print(f"\nBinary: {len(binary_feats)}, Cat: {len(cat_feats)}, Num: {len(num_feats)}")

print("\n=== MISSING VALUES (train) ===")
miss = train.isnull().sum()
miss = miss[miss > 0].sort_values(ascending=False)
for f, v in miss.items():
    pct = v / len(train) * 100
    if f != 'target':
        mask = train[f].isnull()
        rate_miss = train.loc[mask, 'target'].mean() if mask.sum() > 0 else 0
        rate_pres = train.loc[~mask, 'target'].mean()
        lift = rate_miss / rate_pres if rate_pres > 0 else 0
        print(f"  {f}: {pct:.1f}% missing | claim_miss={rate_miss:.4f} claim_pres={rate_pres:.4f} lift={lift:.1f}x")

print("\n=== CATEGORICAL CARDINALITY ===")
for f in cat_feats:
    n_train = train[f].nunique()
    n_test = test[f].nunique()
    unseen = set(test[f].dropna().unique()) - set(train[f].dropna().unique())
    print(f"  {f}: train={n_train}, test={n_test}, unseen_in_test={len(unseen)}")

print("\n=== NUMERIC FEATURE CORRELATIONS WITH TARGET ===")
corrs = []
for f in num_feats:
    c = train[[f, 'target']].dropna().corr().iloc[0, 1]
    corrs.append((f, c))
corrs.sort(key=lambda x: abs(x[1]), reverse=True)
for f, c in corrs:
    print(f"  {f}: {c:.4f}")

print("\n=== TOP BINARY FEATURE LIFT ===")
for f in binary_feats:
    vals = sorted(train[f].dropna().unique())
    if len(vals) == 2:
        r0 = train.loc[train[f] == vals[0], 'target'].mean()
        r1 = train.loc[train[f] == vals[1], 'target'].mean()
        lift = max(r0, r1) / min(r0, r1) if min(r0, r1) > 0 else 999
        print(f"  {f}: val0_rate={r0:.4f} val1_rate={r1:.4f} lift={lift:.1f}x")
