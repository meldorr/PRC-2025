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

# median_tas = True

df_new = pd.read_csv("processed_fuel_train.csv").assign(
    ac=lambda x: x.aircraft_type.str.lower()
)
# acs = df_new.aircraft_type.unique().tolist()
df_new["ac"] = df_new["ac"].astype("category")
df_real = pd.read_csv("tow12025_gs11.csv").assign(
    ac=lambda x: x.aircraft_type.str.lower()
)
df_real["ac"] = df_real["ac"].astype("category")
# df_real = df_real.query(f"aircraft_type in @acs")
# df_real["acin"] = df_real.aircraft_type.apply(lambda x: x in acs)
# df_real = df_real.query("acin").drop(columns=["acin"])

# ac_dict = (
#     df_new[["ac"]]
#     .drop_duplicates()
#     .reset_index(drop=True)
#     .reset_index()
#     .set_index("ac")
#     .to_dict()
# )

# df_real["ac"] = df_real.aircraft_type.str.lower().apply(lambda x: ac_dict["index"][x])
# df_new["ac"] = df_new.aircraft_type.str.lower().apply(lambda x: ac_dict["index"][x])
# %%
results_err = []
results_all = []
coefs_dict = []
# for dim, file in product(["2d", "3d_tas", "3d_temp", "4d"], files):
for dim in ["3d_tas"]:
    # for dim in ["2d"]:
    ac = "all"
    print(dim)

    dataset_real = df_real

    if dim == "3d_tas":
        X_real = dataset_real[
            ["ac", "median_altitude", "distance", "median_groundspeed"]
        ]
        # if median_tas:
        #     X_real = dataset_real[
        #         ["ac", "median_altitude", "distance", "median_groundspeed"]
        # ]
    elif dim == "4d":
        X_real = dataset_real[
            [
                "ac",
                "median_altitude",
                "distance",
                "mean_cruise_tas",
                "median_temperature",
            ]
        ]
        # if median_tas:
        #     X_real = dataset_real[
        #         [
        #             "ac",
        #             "median_altitude",
        #             "distance",
        #             "median_groundspeed",
        #             "median_temperature",
        #         ]
        #     ]

    y_real = dataset_real[["tow"]].values
    X_train, X_test, y_train, y_test = train_test_split(
        X_real, y_real, test_size=0.2, random_state=33
    )

    model = lgbreg(n_job=8, boosting_type="goss", verbosity=-1)
    model.fit(X_train, y_train, categorical_feature=["ac"])
    y_pred = model.predict(X_test, categorical_feature=["ac"])
    np.set_printoptions(precision=2)
    #### Save
    joblib.dump(model, f"lgbm_mass_estim_{dim}.pkl")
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
    if plot and dim == "4d":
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
    # df.to_csv(f"data/realreal_{ac}_err_mapes_{dim}.csv", index=False)

pd.DataFrame().from_dict(results_err)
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
df_new.merge(X_test[["idx", "tow_pred"]]).to_parquet("processed_fuel_train_tow.csv")
# %%
