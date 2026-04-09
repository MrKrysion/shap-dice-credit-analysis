"""
Revealing gender-related bias in credit scoring using SHAP and DiCE
German Credit Dataset analysis
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import shap
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score
import dice_ml
from dice_ml import Dice

# ── 1. Load & preprocess ──────────────────────────────────────────────────────
print("=== Loading data ===")
df = pd.read_csv('german_credit.csv')
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print(f"\npersonal_status_sex value counts:\n{df['personal_status_sex'].value_counts()}")
print(f"\ndefault distribution:\n{df['default'].value_counts()}")

# Create binary gender variable for analysis: male=1, female=0
df['gender'] = df['personal_status_sex'].apply(
    lambda x: 0 if 'female' in str(x).lower() else 1
)
print(f"\nGender distribution (0=female, 1=male):\n{df['gender'].value_counts()}")
print(f"\nDefault rate by gender:")
print(df.groupby('gender')['default'].mean().rename({0:'female',1:'male'}))

# Encode all categorical columns
df_enc = df.copy()
label_encoders = {}
categorical_cols = df_enc.select_dtypes(include='object').columns.tolist()
for col in categorical_cols:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col].astype(str))
    label_encoders[col] = le

# Features and target (drop personal_status_sex but keep gender for analysis)
feature_cols = [c for c in df_enc.columns if c not in ['default', 'gender']]
X = df_enc[feature_cols]
y = df_enc['default']
gender = df_enc['gender']

# ── 2. Train / test split ────────────────────────────────────────────────────
X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(
    X, y, gender, test_size=0.2, random_state=42, stratify=y
)

# ── 3. Random Forest ─────────────────────────────────────────────────────────
print("\n=== Random Forest ===")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_preds)
rf_cv = cross_val_score(rf, X, y, cv=5, scoring='accuracy').mean()
print(f"Test accuracy: {rf_acc:.3f}")
print(f"5-fold CV accuracy: {rf_cv:.3f}")
print(classification_report(y_test, rf_preds))

# ── 4. Logistic Regression ───────────────────────────────────────────────────
print("\n=== Logistic Regression ===")
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_sc, y_train)
lr_preds = lr.predict(X_test_sc)
lr_acc = accuracy_score(y_test, lr_preds)
lr_cv = cross_val_score(lr, scaler.fit_transform(X), y, cv=5, scoring='accuracy').mean()
print(f"Test accuracy: {lr_acc:.3f}")
print(f"5-fold CV accuracy: {lr_cv:.3f}")
print(classification_report(y_test, lr_preds))

# ── 5. Gender bias in predictions ────────────────────────────────────────────
print("\n=== Gender bias analysis ===")
for name, preds in [('RF', rf_preds), ('LR', lr_preds)]:
    male_mask   = g_test == 1
    female_mask = g_test == 0
    male_default_rate   = preds[male_mask].mean()
    female_default_rate = preds[female_mask].mean()
    actual_male   = y_test[male_mask].mean()
    actual_female = y_test[female_mask].mean()
    print(f"\n{name}:")
    print(f"  Actual default rate  - male: {actual_male:.3f}, female: {actual_female:.3f}")
    print(f"  Predicted default rate - male: {male_default_rate:.3f}, female: {female_default_rate:.3f}")

# ── 6. SHAP analysis ─────────────────────────────────────────────────────────
print("\n=== SHAP analysis ===")
explainer = shap.TreeExplainer(rf)
shap_values_all = explainer.shap_values(X_test)
# New SHAP returns (n_samples, n_features, n_classes); use class 1 (default)
if shap_values_all.ndim == 3:
    sv = shap_values_all[:, :, 1]
else:
    sv = shap_values_all[1]

# Mean absolute SHAP per feature
mean_abs_shap = np.abs(sv).mean(axis=0)
shap_df = pd.DataFrame({'feature': feature_cols, 'mean_abs_shap': mean_abs_shap})
shap_df = shap_df.sort_values('mean_abs_shap', ascending=False)
print("\nTop 10 features by mean |SHAP|:")
print(shap_df.head(10).to_string(index=False))

# personal_status_sex rank
pss_rank = shap_df.reset_index(drop=True)
pss_idx  = pss_rank[pss_rank['feature'] == 'personal_status_sex'].index[0]
print(f"\npersonal_status_sex rank: {pss_idx+1} / {len(feature_cols)}")
print(f"personal_status_sex mean |SHAP|: {shap_df[shap_df['feature']=='personal_status_sex']['mean_abs_shap'].values[0]:.5f}")

# SHAP by gender group (male vs female test samples)
male_idx   = X_test.index[g_test == 1]
female_idx = X_test.index[g_test == 0]
X_test_pos = list(range(len(X_test)))
male_pos   = [i for i, idx in enumerate(X_test.index) if idx in set(male_idx)]
female_pos = [i for i, idx in enumerate(X_test.index) if idx in set(female_idx)]

sv_male   = sv[male_pos]
sv_female = sv[female_pos]
mean_shap_male   = sv_male.mean(axis=0)
mean_shap_female = sv_female.mean(axis=0)

shap_gender_df = pd.DataFrame({
    'feature': feature_cols,
    'shap_male': mean_shap_male,
    'shap_female': mean_shap_female
}).sort_values('shap_male', key=abs, ascending=False)
print("\nMean SHAP (signed) by gender for top features:")
print(shap_gender_df.head(10).to_string(index=False))

# ── 7. FIGURES ───────────────────────────────────────────────────────────────

# Fig 1: Global SHAP bar plot (top 10)
plt.figure(figsize=(8, 5))
top10 = shap_df.head(10)
colors = ['#c0392b' if f == 'personal_status_sex' else '#2980b9' for f in top10['feature']]
bars = plt.barh(top10['feature'][::-1], top10['mean_abs_shap'][::-1], color=colors[::-1])
plt.xlabel('Mean |SHAP value|')
plt.title('Figure 1: Global Feature Importance (Random Forest, SHAP)')
plt.tight_layout()
plt.savefig('fig1_shap_global.png', dpi=150, bbox_inches='tight')
plt.close()
print("\nFigure 1 saved.")

# Fig 2: Mean signed SHAP by gender for top 8 features
top8_features = shap_df.head(8)['feature'].tolist()
idx8 = [feature_cols.index(f) for f in top8_features]
male_top8   = mean_shap_male[idx8]
female_top8 = mean_shap_female[idx8]

x = np.arange(len(top8_features))
w = 0.35
fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(x - w/2, male_top8,   w, label='Male',   color='#2980b9', alpha=0.85)
ax.bar(x + w/2, female_top8, w, label='Female', color='#e74c3c', alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(top8_features, rotation=30, ha='right', fontsize=9)
ax.set_ylabel('Mean SHAP value (signed)')
ax.set_title('Figure 2: Mean SHAP by Gender Group (top 8 features)')
ax.legend()
ax.axhline(0, color='black', linewidth=0.8)
plt.tight_layout()
plt.savefig('fig2_shap_gender.png', dpi=150, bbox_inches='tight')
plt.close()
print("Figure 2 saved.")

# ── 8. DiCE counterfactual analysis ──────────────────────────────────────────
print("\n=== DiCE counterfactual analysis ===")

# Use a small subset of X_train for the DiCE data backend
# Use the original encoded dataframe
train_df_dice = X_train.copy()
train_df_dice['default'] = y_train.values

# Identify numerical and categorical features for DiCE
num_features = X.select_dtypes(include=[np.number]).columns.tolist()
cat_features = []  # all already encoded as int

d = dice_ml.Data(
    dataframe=train_df_dice,
    continuous_features=num_features,
    outcome_name='default'
)

m = dice_ml.Model(model=rf, backend='sklearn')
exp = Dice(d, m, method='random')

# Pick female applicants predicted as default=1 (bad credit)
female_test_idx = [i for i, idx in enumerate(X_test.index) if idx in set(female_idx)]
female_test_X   = X_test.iloc[female_test_idx]
female_test_y   = y_test.iloc[female_test_idx]

# Among those, find ones the model predicts as bad (default=1)
female_pred = rf.predict(female_test_X)
bad_female_idx = [i for i, p in enumerate(female_pred) if p == 1]
print(f"\nFemale test applicants: {len(female_test_X)}")
print(f"Predicted bad credit (default=1): {len(bad_female_idx)}")

# Generate counterfactuals for first such applicant
query_instance = female_test_X.iloc[[bad_female_idx[0]]]
print(f"\nQuery instance (female, predicted default):")
print(query_instance.to_string())

# Features to vary (exclude personal_status_sex to see what else needs changing)
features_to_vary = [f for f in feature_cols if f != 'personal_status_sex']

cf_result = exp.generate_counterfactuals(
    query_instance,
    total_CFs=4,
    desired_class='opposite',
    features_to_vary=features_to_vary,
    random_seed=42
)

cf_df = cf_result.cf_examples_list[0].final_cfs_df
print("\nCounterfactual explanations (desired outcome = good credit):")
print(cf_df.to_string())

# Compare original vs counterfactuals: which features change?
orig_vals = query_instance.iloc[0]
changes_list = []
for _, cf_row in cf_df.iterrows():
    changed = [(feat, orig_vals[feat], cf_row[feat])
               for feat in feature_cols
               if abs(orig_vals[feat] - cf_row[feat]) > 1e-6]
    changes_list.append(changed)
    print(f"\n  Changes: {changed}")

# Summarise which features appear most often in counterfactuals
from collections import Counter
change_counts = Counter([c[0] for changes in changes_list for c in changes])
print(f"\nMost frequently changed features across CFs: {change_counts.most_common(5)}")

# Same analysis for a male applicant predicted bad
male_test_X   = X_test.iloc[male_pos]
male_pred = rf.predict(male_test_X)
bad_male_idx  = [i for i, p in enumerate(male_pred) if p == 1]
print(f"\nMale test applicants: {len(male_test_X)}")
print(f"Predicted bad credit: {len(bad_male_idx)}")

query_male = male_test_X.iloc[[bad_male_idx[0]]]
cf_result_m = exp.generate_counterfactuals(
    query_male,
    total_CFs=4,
    desired_class='opposite',
    features_to_vary=features_to_vary,
    random_seed=42
)
cf_df_m = cf_result_m.cf_examples_list[0].final_cfs_df
orig_m   = query_male.iloc[0]
changes_m = []
for _, cf_row in cf_df_m.iterrows():
    changed = [(feat, orig_m[feat], cf_row[feat])
               for feat in feature_cols
               if abs(orig_m[feat] - cf_row[feat]) > 1e-6]
    changes_m.append(changed)

change_counts_m = Counter([c[0] for changes in changes_m for c in changes])
change_counts_f = Counter([c[0] for changes in changes_list for c in changes])
print(f"Male CF most-changed features:   {change_counts_m.most_common(5)}")
print(f"Female CF most-changed features: {change_counts_f.most_common(5)}")

# Fig 3: CF feature change frequency comparison (male vs female)
all_cf_features = list(set(list(change_counts_m.keys()) + list(change_counts_f.keys())))
male_freq   = [change_counts_m.get(f, 0) for f in all_cf_features]
female_freq = [change_counts_f.get(f, 0) for f in all_cf_features]

sort_order = np.argsort([-m+(-f) for m,f in zip(male_freq, female_freq)])
sorted_feats  = [all_cf_features[i] for i in sort_order]
sorted_male   = [male_freq[i]   for i in sort_order]
sorted_female = [female_freq[i] for i in sort_order]

x = np.arange(len(sorted_feats))
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(x - w/2, sorted_male,   w, label='Male',   color='#2980b9', alpha=0.85)
ax.bar(x + w/2, sorted_female, w, label='Female', color='#e74c3c', alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(sorted_feats, rotation=30, ha='right', fontsize=9)
ax.set_ylabel('Frequency changed across 4 CFs')
ax.set_title('Figure 3: DiCE – Feature Change Frequency by Gender')
ax.legend()
plt.tight_layout()
plt.savefig('fig3_dice_gender.png', dpi=150, bbox_inches='tight')
plt.close()
print("Figure 3 saved.")

# ── 9. Summary statistics table ───────────────────────────────────────────────
print("\n=== Summary ===")
print(f"Dataset size: {len(df)} applicants")
print(f"Female applicants: {(df['gender']==0).sum()} ({(df['gender']==0).mean()*100:.1f}%)")
print(f"Male applicants:   {(df['gender']==1).sum()} ({(df['gender']==1).mean()*100:.1f}%)")
print(f"Overall default rate: {df['default'].mean():.3f}")
print(f"Female default rate:  {df[df['gender']==0]['default'].mean():.3f}")
print(f"Male default rate:    {df[df['gender']==1]['default'].mean():.3f}")
print(f"\nRF accuracy: {rf_acc:.3f} | LR accuracy: {lr_acc:.3f}")
print(f"RF CV accuracy: {rf_cv:.3f} | LR CV accuracy: {lr_cv:.3f}")
print(f"\npersonal_status_sex SHAP rank: {pss_idx+1}")

# Disparity in predicted default rates
rf_male_rate   = rf_preds[g_test.values == 1].mean()
rf_female_rate = rf_preds[g_test.values == 0].mean()
print(f"\nRF predicted default - male: {rf_male_rate:.3f}, female: {rf_female_rate:.3f}")
print(f"Difference: {abs(rf_male_rate - rf_female_rate):.3f}")

print("\nDone.")