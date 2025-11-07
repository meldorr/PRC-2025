# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import root_mean_squared_error as rmse
import os

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_percentage_error,
    mean_absolute_error,
)


from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Lasso
from sklearn.linear_model import Ridge
import lightgbm as lgb
from lightgbm import LGBMRegressor as lgbreg
import glob
import joblib
from sklearn.model_selection import KFold, cross_val_score
import numpy as np
import pickle
import utils

# %%
flist = pd.read_parquet(utils.data_dir / "flightlist_rank.parquet")[
    [
        "flight_date",
        "aircraft_type",
        "takeoff",
        "landed",
        "origin_icao",
        "destination_icao",
        "flight_id",
    ]
]
flight = pd.read_parquet(utils.lgbm_data_dir / "newprc_fuel_rank.parquet").rename(
    columns={"fid": "flight_id"}
)
fuel = pd.read_parquet(utils.data_dir / "fuel_rank_updated.parquet")
fuel = fuel.merge(flight, how="left")
dff = pd.merge(fuel, flist, on="flight_id", how="left")
ac_tows = pd.read_csv(utils.data_dir / "ac_tows.csv")
dff = dff.merge(
    ac_tows,
    left_on="aircraft_type",
    right_on="ac",
    how="left",
).assign(dataset="submission")

dff_train = pd.read_parquet(utils.lgbm_data_dir / "processed_fuel_train.parquet").assign(dataset="train")
dff_all = pd.concat([dff, dff_train])

dff_all.to_parquet(utils.lgbm_data_dir / "processed_fuel_rank_n_train.parquet", index=False)
# %%
dff = pd.read_parquet(utils.lgbm_data_dir / "processed_fuel_rank_n_train.parquet")

# Extract the day
dff["flight_date"] = pd.to_datetime(dff["flight_date"], format="%Y-%m-%d")
dff["day_of_year"] = dff["flight_date"].dt.dayofyear
dff["takeoff"] = pd.to_datetime(dff["takeoff"])
dff["landed"] = pd.to_datetime(dff["landed"])
dff["hour_takeoff"] = dff["takeoff"].dt.hour
dff["hour_landed"] = dff["landed"].dt.hour

dff = dff.drop(
    columns=[
        "flight_id",
        "start",
        "end",
        "takeoff",
        "landed",
        "flight_date",
        "ac",
        "aircraft_type",
        "origin_icao",
        "destination_icao",
        # "phase",
        # "day_of_year",
        # "hour_takeoff",
        # "hour_landed",
        # "source",
        # "vertical_rate_max",
        # "ff_kgs",
        # "TAS",
        # "mach",
        # "compute_gs",
        # "compute_track",
        # "m_tow",
        # "track",
        # "tow_est_kg",
        # "longitude",
    ]
)
ct_features = [
    "typecode",
    "source",
    "phase",
    "day_of_year",
    "hour_takeoff",
    "hour_landed",
]
dff[ct_features] = dff[ct_features].astype("category")
dff.to_parquet(utils.lgbm_data_dir / "dff_lgb_rank.parquet", index=False)
# %%%% Predict Rank
############### Train-Rank #################
dff0 = pd.read_parquet(utils.lgbm_data_dir / "dff_lgb_rank.parquet")
dff_test = pd.read_parquet(utils.lgbm_data_dir / "dff_lgb.parquet")
columns = dff_test.columns.tolist()
columns.append("dataset")
# dff =dff
ct_features = [
    "typecode",
    "source",
    "phase",
    "day_of_year",
    "hour_takeoff",
    "hour_landed",
]
dff = dff0.copy()
dff = dff0[columns]
dff[ct_features] = dff[ct_features].astype("category")

# ############### Train-Rank #################
# dff["fuel_kg"] = dff["ff_kgs"] # comment out if we want to predict fuel burn directly

# dff = dff.query("ff_kgs<20")


X_train = dff.query("dataset=='train'").reset_index(drop=True)
y_train = dff.query("dataset=='train'").reset_index(drop=True)["fuel_kg"]
X_test = dff.query("dataset=='submission'").reset_index(drop=True)
y_test = dff.query("dataset=='submission'").reset_index(drop=True)["fuel_kg"]
X_train = X_train.query("ff_kgs<10")
y_train = y_train[X_train.index]
X_train = X_train.drop(columns=["idx", "fuel_kg", "ff_kgs", "dataset"])
X_test = X_test.drop(columns=["fuel_kg", "ff_kgs", "dataset"])
y_train = y_train[X_train.index]
column_indices = [X_train.columns.get_loc(col) for col in ct_features]


model = lgbreg(
    # reg_alpha=0.17,
    # reg_lambda=0.03,
    # random_state=33,
    num_leaves=215,
    learning_rate=0.08,
    n_estimators=800,
    # colsample_bytree=0.5,
    # importance_type="gain",
    force_col_wise=True,
    n_jobs=6,
)
# train the model
# model.fit(
#     X_train,
#     y_train,
#     categorical_feature=ct_features,
# )
## uncommment to use test/train model
model = joblib.load(utils.model_dir / "lgbm_ff_estim_meteo_v0.pkl")  # uncommment to use test/train model
preds = model.predict(X_test.drop(columns=["idx"]), categorical_feature=ct_features)
print(preds)
X_test = X_test.assign(fuel_true=y_test, fuel_pred=abs(preds))
dff1 = pd.read_parquet(utils.data_dir / "fuel_rank_submission.parquet")
df_out = dff1.merge(X_test[["idx", "deltat", "fuel_pred"]], on="idx")
df_out.fuel_pred.describe()
# %%
df_out = df_out.assign(fuel_kg=lambda x: x.fuel_pred * x.deltat) # comment out to predict fuel burn
df_out = df_out.assign(fuel_kg= df_out.fuel_pred) # uncomment to predict fuel burn directly
df_out = df_out.drop(columns=["deltat", "fuel_pred"])
df_out
# %% if save uncomment
# l = [
#     int(f.split(".")[0].split("r_v")[1])
#     for f in glob.glob(utils.data_dir / "prc-2025-resourceful-quiver/resourceful-quiver_v*.parquet")
# ]
l = [f.stem.split(".")[0].split("r_v")[1] for f in (utils.data_dir / "prc-2025-resourceful-quiver").glob("*.parquet")]

l.append(-1)
l = np.array(l).astype(int)
print(l)
print(np.max(l)+1)
df_out.to_parquet( utils.data_dir /
    f"prc-2025-resourceful-quiver/resourceful-quiver_v{int(np.max(l)+1)}.parquet",
    index=False,
)
# %% mc cp prc-2025-resourceful-quiver/resourceful-quiver_v7.parquet opensky/prc-2025-resourceful-quiver/

# %%
#  mc cp -r opensky/prc-2025-resourceful-quiver/ ../
