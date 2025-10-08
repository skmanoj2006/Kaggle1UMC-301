import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

# =====================
# 1. Load Data
# =====================
train = pd.read_csv("/kaggle/input/iisc-umc-301-kaggle-competition-1/train.csv")
test = pd.read_csv("/kaggle/input/iisc-umc-301-kaggle-competition-1/test.csv")

target = "song_popularity"
id_col = "id"
X = train.drop([target, id_col], axis=1)
y = train[target]
X_test = test.drop([id_col], axis=1)

# =====================
# 2. Feature Engineering
# =====================
def feature_engineering(df):
    df = df.copy()
    # Log transform duration
    if "song_duration_ms" in df.columns:
        df["log_duration"] = np.log1p(df["song_duration_ms"])
    # Scale loudness
    if "loudness" in df.columns:
        df["loudness_scaled"] = (df["loudness"] - df["loudness"].mean()) / df["loudness"].std()
    # Tempo bins
    if "tempo" in df.columns:
        df["tempo_bin"] = pd.qcut(df["tempo"], q=5, labels=False, duplicates="drop")
    # Interaction: danceability × energy
    if "danceability" in df.columns and "energy" in df.columns:
        df["dance_energy"] = df["danceability"] * df["energy"]
    return df

X = feature_engineering(X)
X_test = feature_engineering(X_test)

# Handle categorical features
cat_features = X.select_dtypes(include=["object"]).columns.tolist()
for col in cat_features:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    X_test[col] = le.transform(X_test[col].astype(str))

# Ensure numeric type
X = X.apply(pd.to_numeric, errors="ignore")
X_test = X_test.apply(pd.to_numeric, errors="ignore")

# =====================
# 3. Out-of-Fold Training
# =====================
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds_xgb = np.zeros(len(X))
oof_preds_lgb = np.zeros(len(X))
oof_preds_cat = np.zeros(len(X))
test_preds_xgb = np.zeros(len(X_test))
test_preds_lgb = np.zeros(len(X_test))
test_preds_cat = np.zeros(len(X_test))

for fold, (train_idx, val_idx) in enumerate(kf.split(X, y), 1):
    print(f"===== Fold {fold} =====")
    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

    # --- XGBoost ---
    model_xgb = xgb.XGBClassifier(
        n_estimators=1000,
        learning_rate=0.02,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        random_state=42,
        use_label_encoder=False
    )
    model_xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False, early_stopping_rounds=50)
    oof_preds_xgb[val_idx] = model_xgb.predict_proba(X_val)[:, 1]
    test_preds_xgb += model_xgb.predict_proba(X_test)[:, 1] / kf.n_splits

    # --- LightGBM ---
    model_lgb = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.01,
        num_leaves=64,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    model_lgb.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )
    oof_preds_lgb[val_idx] = model_lgb.predict_proba(X_val)[:, 1]
    test_preds_lgb += model_lgb.predict_proba(X_test)[:, 1] / kf.n_splits

    # --- CatBoost ---
    model_cat = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.03,
        depth=8,
        eval_metric="AUC",
        random_seed=42,
        verbose=0
    )
    model_cat.fit(X_tr, y_tr, eval_set=(X_val, y_val), cat_features=cat_features, use_best_model=True)
    oof_preds_cat[val_idx] = model_cat.predict_proba(X_val)[:, 1]
    test_preds_cat += model_cat.predict_proba(X_test)[:, 1] / kf.n_splits

    print(f"Fold {fold} done.")

# =====================
# 4. Meta-Model (Stacking)
# =====================
stacked_train = np.vstack([oof_preds_xgb, oof_preds_lgb, oof_preds_cat]).T
stacked_test = np.vstack([test_preds_xgb, test_preds_lgb, test_preds_cat]).T

meta_model = LogisticRegression(max_iter=1000, solver="lbfgs")
meta_model.fit(stacked_train, y)
final_preds = meta_model.predict_proba(stacked_test)[:, 1]

# =====================
# 5. Evaluate OOF
# =====================
auc_xgb = roc_auc_score(y, oof_preds_xgb)
auc_lgb = roc_auc_score(y, oof_preds_lgb)
auc_cat = roc_auc_score(y, oof_preds_cat)
auc_stack = roc_auc_score(y, meta_model.predict_proba(stacked_train)[:, 1])

print("\nModel AUCs:")
print(f"XGBoost: {auc_xgb:.4f}")
print(f"LightGBM: {auc_lgb:.4f}")
print(f"CatBoost: {auc_cat:.4f}")
print(f"Stacked Ensemble (Meta LR): {auc_stack:.4f}")

# =====================
# 6. Submission
# =====================
submission = pd.DataFrame({
    id_col: test[id_col],
    target: (final_preds * 9999).astype(int)
})
submission.to_csv("/kaggle/working/submission.csv", index=False)
print("Good to go")
