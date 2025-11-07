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
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Lasso
from sklearn.linear_model import Ridge
import lightgbm as lgb
from lightgbm import LGBMRegressor as lgbreg
from tqdm import tqdm
import glob
from sklearn.model_selection import KFold, cross_val_score
import numpy as np
import pickle

import utils

# %%
flist = pd.read_parquet(utils.data_dir / "flightlist_train.parquet")[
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
flight = pd.read_parquet(utils.lgbm_data_dir / "newprc7_fuel_train.parquet").rename(
    columns={"fid": "flight_id"}
)
fuel = pd.read_parquet(utils.data_dir / "fuel_train_updated.parquet")
fuel = fuel.merge(flight)
dff = pd.merge(fuel, flist, on="flight_id", how="inner")
ac_tows = pd.read_csv(utils.data_dir / "ac_tows.csv")
dff = dff.merge(
    ac_tows,
    left_on="aircraft_type",
    right_on="ac",
    how="left",
)
out_takeoff_mask = dff.start < dff.takeoff
out_landed_mask = dff.end > dff.landed
dff = dff.assign(window_out_takeoff=out_takeoff_mask, window_out_landed=out_landed_mask)
dff.to_parquet(utils.lgbm_data_dir / "processed_fuel_train.parquet", index=False)
# %%
dff = pd.read_parquet(utils.lgbm_data_dir / "processed_fuel_train.parquet")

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
        "day_of_year",
        "hour_takeoff",
        "hour_landed",
        "source",
        # "vertical_rate_max",
        # "ff_kgs",
        # "TAS",
        # "mach",
        "compute_gs",
        "compute_track",
        # "m_tow",
        # "track",
        # "tow_est_kg",
        "longitude",
        "latitude",
        "max_tow_ch_set",
        "min_tow_ch_set"
    ]
)
ct_features = [
    "typecode",
    # "source",
    "phase",
    # "window_out_takeoff",
    # "window_out_landed"
    # "day_of_year",
    # "hour_takeoff",
    # "hour_landed",
]
dff[ct_features] = dff[ct_features].astype("category")
dff = dff.assign(ff_res= (dff.ff_kgs - dff.ff_kgs_est).fillna(0))
dff.to_parquet(utils.lgbm_data_dir / "dff_lgb.parquet", index=False)
# %%
############### Train-Test check #################
dff = pd.read_parquet(utils.lgbm_data_dir / "dff_lgb.parquet")
# dff =dff
ct_features = [
    "typecode",
    # "source",
    "phase",
    # "origin_icao",
    # "destination_icao",
    # "day_of_year",
    # "hour_takeoff",
    # "hour_landed",
]
dff[ct_features] = dff[ct_features].astype("category")

# ############### Train-Test check #################
# dff["fuel_kg"] = dff["ff_kgs"] # uncomment to train fuel burn directly
ok_mask = ~(dff.window_out_takeoff | dff.window_out_landed)
X = dff[ok_mask].reset_index(drop=True).drop(columns=['window_out_takeoff', 'window_out_landed'])
# y = dff.reset_index(drop=True)["fuel_kg"]
y = dff[ok_mask].reset_index(drop=True)['ff_res'].drop(columns=['window_out_takeoff', 'window_out_landed'])
dfeat = pd.DataFrame(
    list(X.drop(columns=["idx", "fuel_kg", "ff_kgs", "ff_res"]).columns), columns=["col_name"]
)

rmserr = []
for i in range(1):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )
    
    X_train = X_train.query(f"ff_kgs<6.5").query(f"TAS < 550").query("CAS < 300").query('mass_est > 20000')
    
    fuel_true = X_test['fuel_kg']
    
    X_train = X_train.drop(columns=["idx", "fuel_kg", "ff_kgs", "ff_res"])
    X_test = X_test.drop(columns=["fuel_kg", "ff_kgs", "ff_res"])
    y_train = y_train[X_train.index]
    column_indices = [X_train.columns.get_loc(col) for col in ct_features]

    model = lgbreg(
        n_estimators=5000,
        learning_rate=0.01,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,  # L1 regularization
        reg_lambda=0.5,  # L2 regularization
        # random_state=42,
        n_jobs=6,
    )
    # # train the model
    model.fit(
        X_train,
        y_train,
        categorical_feature=ct_features,
    )
    # model = joblib.load("lgbm_ff_estim.pkl")
    # # make the prediction using the resulting model
    pred = model.predict(X_test.drop(columns=["idx"]), categorical_feature=ct_features)
    print(pred)
    joblib.dump(model, utils.model_dir / "lgbm_ff_estim_ff_res.pkl")
    fuel_pred = (pred + X_test.ff_kgs_est.fillna(0)) * X_test.deltat
    X_test = X_test.assign(fuel_true=fuel_true, fuel_pred=fuel_pred, ff_res_pred=pred)
    df = pd.DataFrame(y_test.values, columns=["y_test"])
    df = df.assign(y_pred=pred)
    print(f"RMSE{i}:", rmse(df.y_test, df.y_pred))
    print(f"MAPE{i}:", 100 * mean_absolute_percentage_error(df.y_test, df.y_pred), " %")
    rmserr.append(
        {
            # "ff_kgs_lim": val,
            "rmse": rmse(df.y_test, df.y_pred),
            "mape": 100 * mean_absolute_percentage_error(df.y_test, df.y_pred),
        }
    )

    dfeat = dfeat.assign(imp=model.feature_importances_)
    dfeat = dfeat.rename(columns={"imp": f"imp{i}"})
fig = plt.figure()
ax = fig.add_subplot()
# ax.scatter(df.y_pred, df.y_test)
ax.scatter(X_test.fuel_pred, X_test.fuel_true)
ax.set_aspect('equal')
ax.set_xlabel('pred residual')
ax.set_ylabel('true residual')
fig.show()
dff0 = pd.read_parquet(utils.lgbm_data_dir / "dff_lgb.parquet")
df_out = (
    X_test[["idx", "deltat", "fuel_true", "fuel_pred", "ff_res_pred"]]
    .merge(dff[["idx", "fuel_kg", "ff_kgs", "ff_kgs_est", "ff_res"]])
    # .assign(fuel_kg_pred=lambda x: x.fuel_pred * x.deltat)
)
rmserr = pd.DataFrame().from_dict(rmserr)
print("RMSE :", rmserr.rmse.mean())
print("MAPE :", rmserr.mape.mean(), " %")
print(
    (str(round(100 * mean_absolute_percentage_error(df.y_test, df.y_pred), 3))) + " %"
)
dfeat = dfeat.assign(sumimp=dfeat.iloc[:, 1:].sum(axis=1))
dfeat.sort_values(by=["sumimp"])

## %%
# print((str(round(100*mean_absolute_percentage_error(df.query("y_test<10").y_pred, df.query("y_test<10").y_test),3)))+" %")

# %%
print(
    (
        str(
            round(
                100
                * mean_absolute_percentage_error(df_out.fuel_true, df_out.fuel_pred),
                3,
            )
        )
    )
    + " %"
)
df_out = df_out.assign(
    err=lambda x: x.fuel_true - x.fuel_pred, err_ff=lambda x: x.ff_kgs - (x.ff_kgs_est + x.ff_res)
)
df_out = df_out.assign(ape=lambda x: abs(x.err) / x.fuel_kg * 100)
# # %%
# df_out1 = df_out.copy()
## df_out = df_out1.query("ff_kgs<20")
# %%

bins = 20

# Compute 2D histogram
H, xedges, yedges = np.histogram2d(df_out.fuel_pred, df_out.fuel_true, bins=bins)

Hmasked = np.ma.masked_where(H == 0, H)
plt.figure(figsize=(8, 4))
ax = plt.gca()
ax.grid(True)
ax.scatter(
    df_out.fuel_pred,
    df_out.fuel_true,
    c="tab:blue",
    s=5,
    # alpha = 0.6,
)
# Create grid for plotting
XX, YY = np.meshgrid(0.5 * (xedges[:-1] + xedges[1:]), 0.5 * (yedges[:-1] + yedges[1:]))

contour = plt.contourf(XX, YY, Hmasked.T, levels=15, alpha=0.5, cmap="viridis")
plt.colorbar(contour, label="Number of points")
# plt.xlim(0,2)
# plt.ylim(0,2)
ax.plot(
    [
        min(min(df_out.fuel_true), min(df_out.fuel_pred)),
        max(max(df_out.fuel_true), max(df_out.fuel_pred)),
    ],
    [
        min(min(df_out.fuel_true), min(df_out.fuel_pred)),
        max(max(df_out.fuel_true), max(df_out.fuel_pred)),
    ],
    color="tab:red",
    label="error = 0",
)  # y=x line

ax.set_xlabel("Predicted Fuelflow, kgs")
# ax.grid(True)
ax.set_ylabel("Real Fuelflow, kgs", rotation=0, ha="left")
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)
ax.yaxis.set_label_coords(-0.095, 1.02)
stats = []

mae = df_out.err_ff.abs().mean()
me = df_out.err_ff.median()
mape = 100 * mean_absolute_percentage_error(
    df_out.fuel_true.values, df_out.fuel_pred.values
)
rmse_ = rmse(df_out.fuel_true.values, df_out.fuel_pred.values)

stats = [
    # f"RMSE:  {format(int(rmse), ",")} kg\n"
    f"RMSE:   {np.round(rmse_,4)} kg\n"
    f"MAE:   {np.round(mae,4)} kg\n"
    f"ME:    {np.round(me,4)} kg\n"
    f"MAPE:   {mape:.2f} % \n"
    # f"STD:   {int(std)} kg\n"
]

ax.text(
    0.95,
    0.29,
    stats[0],
    ha="right",
    transform=ax.transAxes,
    fontsize=12,
    fontfamily="monospace",
    verticalalignment="top",
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, boxstyle="round,pad=0.2"),
)
plt.legend()
plt.savefig("ff.png")
# %%

bins = 20

# Compute 2D histogram
H, xedges, yedges = np.histogram2d(
    np.round(df_out.fuel_pred), np.round(df_out.fuel_kg), bins=bins
)

Hmasked = np.ma.masked_where(H == 0, H)
plt.figure(figsize=(8, 4))
ax = plt.gca()
ax.grid(True)
ax.scatter(
    np.round(df_out.fuel_pred),
    np.round(df_out.fuel_kg),
    c="tab:blue",
    s=5,
    # alpha = 0.6,
)
# Create grid for plotting
XX, YY = np.meshgrid(0.5 * (xedges[:-1] + xedges[1:]), 0.5 * (yedges[:-1] + yedges[1:]))

contour = plt.contourf(XX, YY, Hmasked.T, levels=15, alpha=0.5, cmap="viridis")
plt.colorbar(contour, label="Number of points")
ax.plot(
    [
        min(min(df_out.fuel_kg), min(df_out.fuel_kg_pred)),
        max(max(df_out.fuel_kg), max(df_out.fuel_kg_pred)),
    ],
    [
        min(min(df_out.fuel_kg), min(df_out.fuel_kg_pred)),
        max(max(df_out.fuel_kg), max(df_out.fuel_kg_pred)),
    ],
    color="tab:red",
    label="error = 0",
)  # y=x line
# ax.set_xlim(-1000, 25000)
# ax.set_ylim(-1000, 25000)
ax.set_xlabel("Predicted Fuel, kg")
# ax.grid(True)
ax.set_ylabel("Real Fuel, kg", rotation=0, ha="left")
ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)
ax.yaxis.set_label_coords(-0.095, 1.02)
stats = []

mae = df_out.err.abs().mean()
me = df_out.err.median()
mape = 100 * mean_absolute_percentage_error(
    df_out.fuel_kg.values, df_out.fuel_kg_pred.values
)
rmse_ = rmse(df_out.fuel_kg.values, df_out.fuel_kg_pred.values)

stats = [
    # f"RMSE:  {format(int(rmse), ",")} kg\n"
    f"RMSE:   {np.round(rmse_,2)} kg\n"
    f"MAE:    {np.round(mae,2)} kg\n"
    f"ME:   {np.round(me,3)} kg\n"
    f"MAPE:   {mape:.2f} % \n"
    # f"STD:   {int(std)} kg\n"
]

ax.text(
    0.95,
    0.29,
    stats[0],
    ha="right",
    transform=ax.transAxes,
    fontsize=12,
    fontfamily="monospace",
    verticalalignment="top",
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, boxstyle="round,pad=0.2"),
)
plt.legend()
plt.savefig("fuel.png")
# %%
############## RMSE per ac  ################################333
df = df_out.merge(fuel[["idx", "flight_id", "typecode"]], on="idx", how="left")
l = []
for ac in df.typecode.unique():
    df1 = df.query("typecode==@ac")
    bins = 20

    # Compute 2D histogram
    H, xedges, yedges = np.histogram2d(df1.fuel_pred, df1.fuel_true, bins=bins)

    Hmasked = np.ma.masked_where(H == 0, H)
    plt.figure(figsize=(8, 4))
    ax = plt.gca()
    ax.grid(True)
    ax.scatter(
        df1.fuel_pred,
        df1.fuel_true,
        c="tab:blue",
        s=5,
        # alpha = 0.6,
    )

    XX, YY = np.meshgrid(
        0.5 * (xedges[:-1] + xedges[1:]), 0.5 * (yedges[:-1] + yedges[1:])
    )

    # contour = plt.contourf(XX, YY, Hmasked.T, levels=15, alpha=0.5, cmap="viridis")
    # plt.colorbar(contour, label="Number of points")
    # plt.xlim(0,2)
    # plt.ylim(0,2)
    ax.plot(
        [
            min(min(df1.fuel_true), min(df1.fuel_pred)),
            max(max(df1.fuel_true), max(df1.fuel_pred)),
        ],
        [
            min(min(df1.fuel_true), min(df1.fuel_pred)),
            max(max(df1.fuel_true), max(df1.fuel_pred)),
        ],
        color="tab:red",
        label="error = 0",
    )  # y=x line

    ax.set_xlabel("Predicted Fuelflow, kgs")
    # ax.grid(True)
    ax.set_ylabel("Real Fuelflow, kgs", rotation=0, ha="left")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.yaxis.set_label_coords(-0.095, 1.02)
    stats = []

    mae = df1.err_ff.abs().mean()
    me = df1.err_ff.median()
    mape = 100 * mean_absolute_percentage_error(
        df1.fuel_true.values, df1.fuel_pred.values
    )
    rmse_ = rmse(df1.fuel_true.values, df1.fuel_pred.values)

    stats = [
        # f"RMSE:  {format(int(rmse), ",")} kg\n"
        f"RMSE:   {np.round(rmse_,4)} kg\n"
        f"MAE:   {np.round(mae,4)} kg\n"
        f"ME:    {np.round(me,4)} kg\n"
        f"MAPE:   {mape:.2f} % \n"
        # f"STD:   {int(std)} kg\n"
    ]

    ax.text(
        0.95,
        0.29,
        stats[0],
        ha="right",
        transform=ax.transAxes,
        fontsize=12,
        fontfamily="monospace",
        verticalalignment="top",
        bbox=dict(
            facecolor="white", edgecolor="none", alpha=0.7, boxstyle="round,pad=0.2"
        ),
    )
    plt.title(ac)
    plt.legend()
    plt.show()
    l.append(
        {
            "ac": ac,
            "rmse": rmse(
                df.query("typecode==@ac").fuel_true, df.query("typecode==@ac").fuel_pred
            ),
        }
    )

# %%
df2 = pd.DataFrame().from_dict(l)
# %%
############## RMSE per ac  ################################333
df = df_out.merge(fuel[["idx", "flight_id", "typecode"]], on="idx", how="left")
l = []
for ac in df.typecode.unique():
    bins = 20
    df1 = df.query("typecode==@ac")
    # Compute 2D histogram
    H, xedges, yedges = np.histogram2d(
        np.round(df1.fuel_kg_pred), np.round(df1.fuel_kg), bins=bins
    )

    Hmasked = np.ma.masked_where(H == 0, H)
    plt.figure(figsize=(8, 4))
    ax = plt.gca()
    ax.grid(True)
    ax.scatter(
        np.round(df1.fuel_kg_pred),
        np.round(df1.fuel_kg),
        c="tab:blue",
        s=5,
        # alpha = 0.6,
    )
    # Create grid for plotting
    XX, YY = np.meshgrid(
        0.5 * (xedges[:-1] + xedges[1:]), 0.5 * (yedges[:-1] + yedges[1:])
    )

    # contour = plt.contourf(XX, YY, Hmasked.T, levels=15, alpha=0.5, cmap="viridis")
    # plt.colorbar(contour, label="Number of points")
    ax.plot(
        [
            min(min(df1.fuel_kg), min(df1.fuel_kg_pred)),
            max(max(df1.fuel_kg), max(df1.fuel_kg_pred)),
        ],
        [
            min(min(df1.fuel_kg), min(df1.fuel_kg_pred)),
            max(max(df1.fuel_kg), max(df1.fuel_kg_pred)),
        ],
        color="tab:red",
        label="error = 0",
    )  # y=x line
    # ax.set_xlim(-1000, 25000)
    # ax.set_ylim(-1000, 25000)
    ax.set_xlabel("Predicted Fuel, kg")
    # ax.grid(True)
    ax.set_ylabel("Real Fuel, kg", rotation=0, ha="left")
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.yaxis.set_label_coords(-0.095, 1.02)
    stats = []

    mae = df1.err.abs().mean()
    me = df1.err.median()
    mape = 100 * mean_absolute_percentage_error(
        df1.fuel_kg.values, df1.fuel_kg_pred.values
    )
    rmse_ = rmse(df1.fuel_kg.values, df1.fuel_kg_pred.values)

    stats = [
        # f"RMSE:  {format(int(rmse), ",")} kg\n"
        f"RMSE:   {np.round(rmse_,2)} kg\n"
        f"MAE:    {np.round(mae,2)} kg\n"
        f"ME:   {np.round(me,3)} kg\n"
        f"MAPE:   {mape:.2f} % \n"
        # f"STD:   {int(std)} kg\n"
    ]

    ax.text(
        0.95,
        0.29,
        stats[0],
        ha="right",
        transform=ax.transAxes,
        fontsize=12,
        fontfamily="monospace",
        verticalalignment="top",
        bbox=dict(
            facecolor="white", edgecolor="none", alpha=0.7, boxstyle="round,pad=0.2"
        ),
    )
    plt.legend()
    plt.title(ac)
    l.append(
        {
            "ac": ac,
            "rmse": rmse(
                df.query("typecode==@ac").fuel_kg,
                df.query("typecode==@ac").fuel_kg_pred,
            ),
        }
    )

# %%
df3 = pd.DataFrame().from_dict(l)
# %%
flist = pd.read_parquet(utils.data_dir / "flightlist_train.parquet")[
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
flight = pd.read_parquet(utils.lgbm_data_dir / "newprc7_fuel_train.parquet").rename(
    columns={"fid": "flight_id"}
)
fuel = pd.read_parquet(utils.data_dir / "fuel_train_updated.parquet")
fuel = fuel.merge(flight)
dff = pd.merge(fuel, flist, on="flight_id", how="inner")
ac_tows = pd.read_csv(utils.data_dir / "ac_tows.csv")
dff = dff.merge(
    ac_tows,
    left_on="aircraft_type",
    right_on="ac",
    how="left",
)
dff = dff.assign(tow_pr=lambda x: x.tow_est_kg / x.m_tow)
import seaborn as sns

g = sns.catplot(
    data=dff,
    kind="bar",
    x="aircraft_type",
    y="tow_pr",
    # hue="aircraft_type",
    palette="tab10",
    alpha=0.6,
    height=4,
    aspect=1.5,
)

g.despine(left=True)
# g.set_axis_labels("", "TOW, %MTOW", rotation=0, ha = 'left')

# g.ax.yaxis.set_label_coords(-0.05, 1.09)
# g.ax.set_ylim(np.percentile(df[pl],1), np.percentile(df[pl],99))
g.set_xticklabels(dff["aircraft_type"].unique(), rotation=45, ha="right", fontsize=10)

# if pl != "tow_ratio":
#     g._legend.remove()
# else:
# g._legend.set_title("")


g.set_axis_labels("", "num of flights")
ax = g.ax
# %%
