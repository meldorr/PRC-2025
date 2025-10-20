# %%#########################3##3 TEST REAL ON REAL ################################3
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from sklearn.ensemble import HistGradientBoostingRegressor

from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_percentage_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
)
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from glob import glob

import openap.prop
import lightgbm as lgb
from lightgbm import LGBMRegressor as lgbreg
from itertools import product
import joblib

matplotlib.rc("font", size=12)
matplotlib.rc("font", family="Ubuntu")
matplotlib.rc("lines", linewidth=2, markersize=8)
matplotlib.rc("grid", color="darkgray", linestyle=":")
#########################3##3 TEST REAL ON REAL ################################3
# %%#########################3##3 TEST REAL ON REAL ################################3
gs = False
gs = True
plot = False
test = False
printt = False
plot = True
test = True


def classify_time(hour, nb_of_partition=24):
    range_of_hour = 24 / nb_of_partition

    return hour // range_of_hour


dff = pd.read_parquet("ch24_dff.parquet")
dff["adepdespair"] = dff["adep"] + dff["ades"]
dff["countrypair"] = dff["country_code_adep"] + dff["country_code_ades"]

dff["actual_offblock_time"] = pd.to_datetime(dff["actual_offblock_time"])
dff["arrival_time"] = pd.to_datetime(dff["arrival_time"])
dff["hour_offblock"] = dff["actual_offblock_time"].dt.hour
dff["hour_arrival"] = dff["arrival_time"].dt.hour
dff["time_of_day_offblock"] = dff["hour_offblock"].apply(classify_time)
dff["time_of_day_arrival"] = dff["hour_arrival"].apply(classify_time)
dff["date"] = pd.to_datetime(dff["date"], format="%Y-%m-%d")
dff["day_of_year"] = dff["date"].dt.dayofyear
dff = dff.astype(
    {
        col: "float32"
        for col in dff.drop(columns="flight_id").select_dtypes(include="float").columns
    }
)

# Drop unnecessary column
dff = dff.drop(columns=["hour_offblock", "hour_arrival"])
dff = dff.drop(columns=["date"])


dff = dff.drop(
    columns=[
        "ac",
        "callsign",
        "name_adep",
        "name_ades",
        "actual_offblock_time",
        "arrival_time",
        "airline",
    ]
)
ct_features = [
    "adep",
    "country_code_adep",
    "ades",
    "country_code_ades",
    "aircraft_type",
    "adepdespair",
    "countrypair",
]
dff[ct_features] = dff[ct_features].astype("category")

dff = dff.drop(
    columns=[
        # "country_code_ades",
        # "mean_initclimb_mass_loss",
        # "mean_initclimb_thrust",
        # "country_code_adep",
        "mean_descent_thrust",  ####-----bad
        # "mean_descent_fuelflow",          ####-----seems to be important
        # "country_code_adep",
        # "max_climb_vertacc",  ####-----bad
        "mean_climb_mass_loss",  ####-----bad
        "mean_initclimb_mass_loss",  ####-----bad
        "mean_neg_descent_vertacc",  ####-----bad
        "mean_pos_initclimb_vertacc",  ####-----bad
        "min_descent_vertacc",  ####-----bad
        "min_rod",  ####-----bad
        "mean_rod",  ####-----bad
        "median_rod",  ####-----bad
        # "mean_climb_fuelflow",
        "dur_descent",  ####-----bad
        "mean_cruise_humidity",  ####-----bad
        "mean_cruise_temperature",  ####-----bad
        # "max_initclimb_vertacc",  ####-----bad
        "dur_cruise2",
        "mean_descent_tas",  ####-----bad
        # "mean_climb_thrust",
        # "time_of_day_offblock",
        # "time_of_day_arrival",
        "max_descent_tas",  ####-----bad
        # "mean_climb_tas",
        # "max_climb_tas",
        # "dur_cruise",
        "taxiout_time",
        "fuel_spent",
    ]
)
ct_features = [
    "adep",
    "country_code_adep",
    "ades",
    "wtc",
    "country_code_ades",
    "aircraft_type",
    "adepdespair",
    "countrypair",
]
dff[ct_features] = dff[ct_features].astype("category")
# %%

# median_tas = True

df_new = pd.concat(
    [
        pd.read_parquet("flightlist_train.parquet"),
        pd.read_parquet("flightlist_rank.parquet"),
    ]
).assign(ac=lambda x: x.aircraft_type.str.lower())
acs = df_new.aircraft_type.unique().tolist()
df_new["ac"] = df_new["ac"].astype("category")
# df_real = (
#     pd.read_parquet("ch24_dff.parquet")
#     .assign(ac=lambda x: x.aircraft_type.str.lower())
#     .query("aircraft_type in @acs")
# )
df_real = (
    dff.copy()
    .assign(ac=lambda x: x.aircraft_type.str.lower())
    .query("aircraft_type in @acs")
)
df_real["ac"] = df_real["ac"].astype("category")
# df_real = df_real.query(f"aircraft_type in @acs")
# df_real["acin"] = df_real.aircraft_type.apply(lambda x: x in acs)
# df_real = df_real.query("acin").drop(columns=["acin"])

ac_dict = (
    df_new[["ac"]]
    .drop_duplicates()
    .reset_index(drop=True)
    .reset_index()
    .set_index("ac")
    .to_dict()
)

df_real["ac"] = df_real.aircraft_type.str.lower().apply(lambda x: ac_dict["index"][x])
df_real["ac"] = df_real["ac"].astype("category")
df_new["ac"] = df_new.aircraft_type.str.lower().apply(lambda x: ac_dict["index"][x])
df_new["ac"] = df_new["ac"].astype("category")
pd.DataFrame().from_dict(ac_dict).reset_index().rename(
    columns={"level_0": "ac", "index": "num"}
).to_csv("mass_estim_ac_dist.csv", index=False)
# %%
results_err = []
results_all = []
coefs_dict = []
# for dim, file in product(["2d", "3d_tas", "3d_temp", "4d"], files):
for dim in ["24_feat"]:
    # for dim in ["2d"]:
    ac = "all"
    print(dim)
    columns = [
        "aircraft_type",
        "mean_initroc",
        "median_initroc",
        "max_initroc",
        "mean_roc",
        "median_roc",
        "max_roc",
        "mean_pos_climb_vertacc",
        "dur_initclimb",
        "dur_climb",
        "dur_cruise",
        "distance",
        "mean_cruise_altitude",
        "mean_cruise_tas",
        "mean_climb_tas",
        "mean_initclimb_tas",
        "flight_duration",
        "min_tow_ch",
        "max_tow_ch",
        "m_tow",
        "adepdespair",
        # "countrypair",
        "time_of_day_arrival",
        "time_of_day_offblock",
        "day_of_year",
    ]
    dataset_real = df_real.query("dataset =='challenge'")

    X_real = dataset_real[columns]

    y_real = dataset_real[["tow"]].values
    X_train, X_test, y_train, y_test = train_test_split(
        X_real, y_real, test_size=0.2, random_state=33
    )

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
        n_jobs=1,
    )
    ct_features = [
        "adepdespair",
        # # "countrypair",
        "time_of_day_offblock",
        "time_of_day_arrival",
        "day_of_year",
        "aircraft_type",
    ]
    model.fit(X_train, y_train, categorical_feature=ct_features)
    y_pred = model.predict(X_test, categorical_feature=ct_features)
    np.set_printoptions(precision=2)
    #### Save
    joblib.dump(model, f"lgbm_mass_estim_{dim}.pkl")
    model.booster_.save_model(f"lgbm_mass_estim_{dim}.txt")
    diff = np.concatenate(
        (y_pred.reshape(len(y_pred), 1), y_test.reshape(len(y_test), 1)), 1
    )
    df_testing = X_test.assign(
        pred=y_pred.reshape(len(y_pred), 1), test=y_test.reshape(len(y_test), 1)
    )
    df_testing = df_testing.assign(error=lambda x: x.pred - x.test)
    df_testing = df_testing.assign(error_percent=lambda x: abs(x.error / x.test) * 100)
    rmse = root_mean_squared_error(y_test, y_pred)
    mae = df_testing.error.abs().mean()
    me = df_testing.error.median()
    mape = df_testing.error_percent.mean()
    std = df_testing.error.std()
    rmse = root_mean_squared_error(df_testing.test.values, df_testing.pred.values)
    if plot:
        plt.figure(figsize=(6, 4))
        ax = plt.gca()
        ax.scatter(
            np.round(df_testing.pred) / 1000,
            np.round(df_testing.test) / 1000,
            c="tab:blue",
            s=35,
        )
        ax.plot(
            [min(df_testing.test / 1000), max(df_testing.pred / 1000)],
            [min(df_testing.test / 1000), max(df_testing.pred / 1000)],
            color="tab:red",
            label="error = 0",
        )  # y=x line

        ax.set_xlabel("Predicted TOW, tons")
        # ax.grid(True)
        ax.set_ylabel("Test TOW, tons", rotation=0, ha="left")
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.yaxis.set_label_coords(-0.095, 1.02)
        stats = []
        ax.grid(True)

        mae = df_testing.error.abs().mean()
        me = df_testing.error.median()
        mape = df_testing.error_percent.mean()
        std = df_testing.error.std()
        rmse = root_mean_squared_error(df_testing.test.values, df_testing.pred.values)

        stats = [
            f"RMSE:  {int(rmse)} kg\n"
            f"MAE:   {int(mae)} kg\n"
            f"MAPE:  {mape:.2f} % \n"
            f"ME:    {int(me):+03d} kg\n"
            # f"STD:   {int(std)} kg\n"
        ]

        ax.text(
            0.95,
            0.35,
            stats[0],
            ha="right",
            transform=ax.transAxes,
            fontsize=12,
            fontfamily="monospace",
            verticalalignment="top",
        )
        # ax.set_title(f"{ac}-linear-{dim}")
        ax.legend()
        plt.tight_layout()
        # plt.savefig(
        #     f"figures/{ac}_train_test_acc_check_mult_{dim}.png",
        #     bbox_inches="tight",
        #     dpi=100,
        # )
        plt.show()
    results_err.append(
        {
            "ac": ac,
            "dim": dim,
            "mape": mape,
            "rmse": int(rmse),
            # "mae":int(mae),
            # "me":int(me),
        }
    )
    df = df_testing
    #     [
    #         "ac",
    #         # "flight_id",
    #         "mean_cruise_altitude",
    #         "distance",
    #         "test",
    #         "mean_cruise_tas",
    #         "median_temperature",
    #         "pred",
    #         "error",
    #         "error_percent",
    #     ]
    #     ]

    df = df.rename(
        columns={
            "test": "takeoff_mass",
            "pred": "lgbm",
            "error": "lgbm_err",
            "error_percent": "lgbm_mape",
        }
    )
    # df.to_parquet(f"data/realreal_{ac}_err_mapes_{dim}.parquet", index=False)
dfeat = pd.DataFrame(columns, columns=["col_name"])
dfeat = dfeat.assign(imp=model.feature_importances_)

pd.DataFrame().from_dict(results_err)
# dfeat.sort_values(by="imp")
# %%
results_err = []
results_all = []
coefs_dict = []
# for dim, file in product(["2d", "3d_tas", "3d_temp", "4d"], files):
# for dim in ["3d_tas", "4d"]:
for dim in ["3d_tas"]:
    ac = "all"
    print(dim)

    dataset_real = df_real

    if dim == "3d_tas":

        X_train = dataset_real[
            ["ac", "median_altitude", "distance", "median_groundspeed"]
        ]
        X_test = df_new[["idx", "ac", "median_alt", "flight_dist", "median_gs"]]
    elif dim == "4d":
        X_train = dataset_real[
            [
                "ac",
                "median_altitude",
                "distance",
                "median_groundspeed",
                "median_temperature",
            ]
        ]
        X_test = df_new[
            [
                "idx",
                "ac",
                "median_altitude",
                "distance",
                "median_gs",
                "median_temperature",
            ]
        ]

    y_train = dataset_real[["tow"]].values

    model = lgbreg(n_job=8, boosting_type="goss", verbosity=-1).fit(
        X_train, y_train, categorical_feature=["ac"]
    )
    y_pred = model.predict(X_test.drop(columns="idx"))
    joblib.dump(model, f"lgbm_mass_estim_{dim}_full.pkl")
    X_test = X_test.assign(tow_pred=y_pred)


# %%
df_new.merge(X_test[["idx", "tow_pred"]]).to_parquet("processed_fuel_train_tow.parquet")
# %%
