
# %%
import pandas as pd
import numpy as np
from openap.drag import Drag
from sklearn.metrics import mean_squared_error
from lightgbm import LGBMRegressor
# from lightgbm import LGBMRegressor

df_features = pd.read_parquet('dff_lgb_rank_all_stats.parquet')
# %%
df_features_train = df_features[df_features['dataset'] == 'train'].drop(columns='dataset')
df_features_train = df_features_train[(df_features_train['ff_kgs'] < 6.5) & (df_features_train['ff_kgs'] > 0.05)]
# %%
# df_features_rank = pd.read_parquet('data/dff_lgb_rank.parquet')
df_features_rank = df_features[df_features['dataset'] == 'submission'].drop(columns='dataset')
# %%

target_col = "ff_kgs"
categorical_features = ["typecode", "source", "phase"]
base_params = {
    "n_estimators": 5000,
    "learning_rate": 0.01,
    "subsample": 0.8,              # row subsampling
    "colsample_bytree": 0.8,       # feature subsampling
    "reg_lambda": 0.5,
    "reg_alpha": 0.1,
    "metric": "rmse",
}

seeds = [46]
dropped_columns = [
    "hour_landed", "hour_takeoff", "day_of_year", target_col, "fuel_kg", "idx",
    "compute_gs", "compute_track", "source", "latitude", "longitude",
    "max_tow_ch_set", "min_tow_ch_set"
]

minmax_cols = [
    c for c in df_features_train.columns
    if ("_min" in c or "_max" in c)
    # and ("groundspeed" not in c)
    and ("vertical_rate" not in c)
]

median_cols = [
    c for c in df_features_train.columns
    if "_median" in c
]

dropped_columns.extend(minmax_cols)
dropped_columns.extend(median_cols)
X_train = df_features_train.drop(columns=dropped_columns, errors="ignore")
y_train = df_features_train[target_col]
# Build X_test from rank; drop leak cols, keep features only
X_test = df_features_rank.drop(columns=dropped_columns, errors="ignore").copy()
# Ensure 'deltat' exists for final kg computation
if "deltat" not in df_features_rank.columns:
    raise ValueError("'deltat' must exist in df_features_rank for fuel_kg computation.")
# Align columns: X_test must have EXACTLY the training columns in the same order
train_columns = list(X_train.columns)
# Drop any extra columns in test not seen in training
extra_test_cols = [c for c in X_test.columns if c not in train_columns]
if extra_test_cols:
    X_test = X_test.drop(columns=extra_test_cols)
# Add any missing columns in test (should be rare), fill with NaN
for c in train_columns:
    if c not in X_test.columns:
        X_test[c] = np.nan
X_test = X_test[train_columns]

cat_feats_actual = [c for c in categorical_features if c in train_columns]

preds = []
train_preds = []
for seed in seeds:
    params = {
        **base_params,
        "random_state": seed,
        "bagging_seed": seed,
        "feature_fraction_seed": seed,
    }

    model = LGBMRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train)],
        categorical_feature=cat_feats_actual
    )
    train_pred = model.predict(X_train)
    rmse_train = mean_squared_error(y_train*X_train['deltat'], train_pred*X_train['deltat'], squared=False)
    print(f"Train RMSE (seed {seed}): {rmse_train:.5f}")
    train_preds.append(train_pred)
    preds.append(model.predict(X_test))

train_preds = np.vstack(train_preds)  # shape: (n_models, n_train_samples)
train_pred_median = np.median(train_preds, axis=0)
rmse_train_median = mean_squared_error(y_train*X_train['deltat'], train_pred_median*X_train['deltat'], squared=False)
print(f"\nMedian-Ensemble Train RMSE: {rmse_train_median:.5f}")
# Median of predictions
preds = np.vstack(preds)                 # shape: (5, n_samples)
ff_kgs_median = np.median(preds, axis=0) # shape: (n_samples,)

df_features_rank["ff_kgs"] = ff_kgs_median
df_features_rank["fuel_kg"] = ff_kgs_median * df_features_rank["deltat"].values

# %%

df_fuel_submission_final = pd.read_parquet('data/fuel_rank_submission.parquet')
df_fuel_submission_final["fuel_kg"] = df_features_rank["fuel_kg"].values
df_fuel_submission_final.to_parquet('data/resourceful-quiver_v42.parquet', index=False)

print(f"✅ Added fuel_kg to df_fuel_submission_final — new shape: {df_fuel_submission_final.shape}")
print(df_fuel_submission_final[['idx', 'fuel_kg']].head())
 