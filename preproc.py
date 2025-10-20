# %%
from traffic.core import Traffic, Flight
import pandas as pd
import glob
import matplotlib.pyplot as plt
import openap
import numpy as np
from pathlib import Path
from tqdm import tqdm
import joblib
import lightgbm as lgb
import warnings

root_dir = Path().resolve()

warnings.filterwarnings("ignore")


# for f in tqdm(glob.glob("flights_train/*.parquet")):
#     f = f.split("/")[1].split(".")[0]
#     df = pd.read_parquet(f"flights_train/{f}.parquet")
#     ax = plt.sublot()
#     plt.scatter(df.timestamp, df.altitude, s=1)
#     plt.scatter(
#         df.query("source=='acars'").timestamp,
#         df.query("source=='acars'").altitude.fillna(0),
#         s=10,
#         c="r",
#     )
#     plt.savefig("figs/f.png")
#     plt.show()
# %%
def ts(f):
    f.data = (
        f.data.sort_values(by="timestamp")
        .assign(ts=(f.data.timestamp - f.data.timestamp.iloc[0]).dt.seconds)
        .drop_duplicates(subset=["ts"])
    )
    return f


def get_mach_cas(f):
    tas = f.data.TAS.values
    tas[np.where(np.isnan(tas))] = f.data.groundspeed.values[np.where(np.isnan(tas))]
    alt = f.data.altitude.values
    mach = openap.aero.tas2mach(tas * openap.aero.kts, alt * openap.aero.ft)
    cas = openap.aero.tas2cas(tas * openap.aero.kts, alt * openap.aero.ft)
    return f.assign(mach=mach, CAS=cas, TAS=tas)


def estimate_mass(f):
    model = joblib.load("lgbm_mass_estim_3d_tas.pkl")
    df = f.data[["typecode", "altitude", "groundspeed", "distance_km"]].copy()
    ac = df.typecode.str.lower().iloc[0]
    # ac_dict = pd.read_csv("mass_estim_ac_dict.csv")
    # if ac not in ac_dict.ac.unique():
    #     print(f.data.flight_id.iloc[0], ac)
    #     return
    X_test = pd.DataFrame().from_dict(
        [
            {
                # "ac": ac_dict.query(f"ac=='{ac}'").num.iloc[0],
                "ac": ac,
                "median_altitude": df.altitude.median(),
                "distance": df.distance_km.max(),
                "median_groundspeed": df.groundspeed.median(),
            }
        ]
    )
    X_test["ac"] = X_test["ac"].astype("category")
    mass = model.predict(X_test)

    return f.assign(tow_est_kg=mass[0])


def estimate_mass_24_orig(f):
    model = joblib.load("lgbm_mass_estim_3d_tas.pkl")
    df = f.data.assign(vertical_acc=lambda x: x.vertical_rate.diff() / x.ts.diff() / 60)
    ac_tows = pd.read_csv("ac_tows.csv")
    flist = pd.concat(
        [
            pd.read_parquet("flightlist_train.parquet"),
            pd.read_parquet("flightlist_rank.parquet"),
        ]
    )
    df_climb = df.query("phase=='CLIMB'")
    df_init = df_climb.query("altitude<10000")
    df_cruise = df.query("phase=='CRUISE'")
    apair = (
        flist.query(f"flight_id=='{df.flight_id.iloc[0]}'").origin_icao.iloc[0]
        + flist.query(f"flight_id=='{df.flight_id.iloc[0]}'").destination_icao.iloc[0]
    )
    X_test = pd.DataFrame().from_dict(
        [
            {
                "aircraft_type": df.typecode.iloc[0],
                "mean_initroc": df_init.vertical_rate.mean(),
                "median_initroc": df_init.vertical_rate.median(),
                "max_initroc": df_init.vertical_rate.max(),
                "mean_roc": df_climb.vertical_rate.mean(),
                "median_roc": df_climb.vertical_rate.median(),
                "max_roc": df_climb.vertical_rate.max(),
                "mean_pos_climb_vertacc": df_climb.query(
                    "vertical_acc>0"
                ).vertical_acc.mean(),
                "dur_initclimb": (
                    df_init.timestamp.max() - df_init.timestamp.min()
                ).seconds,
                "dur_climb": (
                    df_climb.timestamp.max() - df_climb.timestamp.min()
                ).seconds,
                "dur_cruise": (
                    df_cruise.timestamp.max() - df_cruise.timestamp.min()
                ).seconds,
                "distance": df.distance.max(),
                "mean_cruise_altitude": df_cruise.altitude.mean(),
                "mean_cruise_tas": df_cruise.TAS.mean(),
                "mean_climb_tas": df_climb.TAS.mean(),
                "mean_initclimb_tas": df_init.TAS.mean(),
                "flight_duration": (df.timestamp.max() - df.timestamp.min()).seconds
                / 60,
                "min_tow_ch": ac_tows.query(
                    f"ac=='{df.typecode.iloc[0]}'"
                ).min_tow_ch_set.iloc[0],
                "max_tow_ch": ac_tows.query(
                    f"ac=='{df.typecode.iloc[0]}'"
                ).max_tow_ch_set.iloc[0],
                "m_tow": ac_tows.query(f"ac=='{df.typecode.iloc[0]}'").m_tow.iloc[0],
                "adepdespair": apair,
                "time_of_day_arrival": flist.query(
                    f"flight_id=='{df.flight_id.iloc[0]}'"
                )
                .takeoff.iloc[0]
                .hour,
                "time_of_day_offblock": list.query(
                    f"flight_id=='{df.flight_id.iloc[0]}'"
                )
                .landed.iloc[0]
                .hour,
                "day_of_year": flist.query(f"flight_id=='{df.flight_id.iloc[0]}'")
                .takeoff.iloc[0]
                .dayofyear,
            }
        ]
    )
    ct_features = [
        "adepdespair",
        # "countrypair",
        # "time_of_day_arrival",
        # "day_of_year",
        "aircraft_type",
    ]
    X_test[ct_features] = X_test[ct_features].astype("category")
    mass = model.predict(X_test)

    return f.assign(tow_est_kg=mass[0])


def estimate_mass_24_chgpt(f):

    # Load model and data
    model = joblib.load("lgbm_mass_estim_24_feat.pkl")
    ac_tows = pd.read_csv("ac_tows.csv")
    flist = pd.concat(
        [
            pd.read_parquet("flightlist_train.parquet"),
            pd.read_parquet("flightlist_rank.parquet"),
        ]
    )

    df = f.data.copy()

    # Compute vertical acceleration safely

    df["vertical_acc"] = df.vertical_rate.diff() / df.ts.diff() / 60

    flight_id = df.flight_id.iloc[0]
    typecode = df.typecode.iloc[0]

    # Query subsets safely
    def safe_query(data, q):
        try:
            result = data.query(q)
            return result if not result.empty else pd.DataFrame(columns=data.columns)
        except Exception:
            return pd.DataFrame(columns=data.columns)

    df_climb = safe_query(df, "phase=='CLIMB'")
    df_init = safe_query(df_climb, "altitude<10000")
    df_cruise = safe_query(df, "phase=='CRUISE'")

    # Safe extraction of airport pair and timing

    fl = flist.query(f"flight_id=='{flight_id}'")
    origin = fl.origin_icao.iloc[0] if not fl.empty else "UNK"
    dest = fl.destination_icao.iloc[0] if not fl.empty else "UNK"
    apair = origin + dest
    tod = fl.takeoff.iloc[0].hour if not fl.empty else np.nan
    todl = fl.landed.iloc[0].hour if not fl.empty else np.nan
    doy = fl.takeoff.iloc[0].dayofyear if not fl.empty else np.nan

    # Safe aircraft tow lookup
    try:
        tow_row = ac_tows.query(f"ac=='{typecode}'").iloc[0]
        min_tow = tow_row.min_tow_ch_set
        max_tow = tow_row.max_tow_ch_set
        m_tow = tow_row.m_tow
        oew = tow_row.oew
    except Exception:
        min_tow, max_tow, m_tow = np.nan, np.nan, np.nan

    # Helper: safe mean/median/max
    safe_stat = lambda s, func: func(s) if not s.empty else np.nan

    # Build feature dict with robust fallbacks
    X_test = pd.DataFrame(
        [
            {
                "aircraft_type": typecode,
                "mean_initroc": safe_stat(df_init.vertical_rate, np.mean),
                "median_initroc": safe_stat(df_init.vertical_rate, np.median),
                "max_initroc": safe_stat(df_init.vertical_rate, np.max),
                "mean_roc": safe_stat(df_climb.vertical_rate, np.mean),
                "median_roc": safe_stat(df_climb.vertical_rate, np.median),
                "max_roc": safe_stat(df_climb.vertical_rate, np.max),
                "mean_pos_climb_vertacc": safe_stat(
                    df_climb.query("vertical_acc>0")["vertical_acc"], np.mean
                ),
                "dur_initclimb": (
                    (df_init.timestamp.max() - df_init.timestamp.min()).seconds
                    if not df_init.empty
                    else 0
                ),
                "dur_climb": (
                    (df_climb.timestamp.max() - df_climb.timestamp.min()).seconds
                    if not df_climb.empty
                    else 0
                ),
                "dur_cruise": (
                    (df_cruise.timestamp.max() - df_cruise.timestamp.min()).seconds
                    if not df_cruise.empty
                    else 0
                ),
                "distance": df.distance.max() if "distance" in df else np.nan,
                "mean_cruise_altitude": safe_stat(df_cruise.altitude, np.mean),
                "mean_cruise_tas": safe_stat(df_cruise.TAS, np.mean),
                "mean_climb_tas": safe_stat(df_climb.TAS, np.mean),
                "mean_initclimb_tas": safe_stat(df_init.TAS, np.mean),
                "flight_duration": (
                    (df.timestamp.max() - df.timestamp.min()).seconds / 60
                    if "timestamp" in df
                    else np.nan
                ),
                "min_tow_ch": min_tow,
                "max_tow_ch": max_tow,
                "m_tow": m_tow,
                "adepdespair": apair,
                "time_of_day_arrival": tod,
                "time_of_day_offblock": todl,
                "day_of_year": doy,
            }
        ]
    )

    # Handle categorical features
    ct_features = [
        "adepdespair",
        # "countrypair",
        # "time_of_day_offblock",
        # "time_of_day_arrival",
        # "day_of_year",
        "aircraft_type",
    ]
    X_test[ct_features] = X_test[ct_features].astype("category")

    # Predict mass safely
    try:
        mass = model.predict(X_test, categorical_feature=ct_features)[0]
    except Exception as e:
        # print(f"[ERROR] Prediction failed: {e}")
        mass = np.nan
    if m_tow != np.nan:
        if mass > 1.2 * m_tow or mass == np.nan:
            mass = 0.99 * m_tow
        elif mass < 0.9 * oew:
            mass = 0.6 * m_tow
        elif mass == np.nan:
            mass = 0.85 * m_tow

    return f.assign(tow_est_kg=mass)


def est_dist(f):
    f = f.cumulative_distance()
    f = f.assign(distance_km=lambda x: x.cumdist * openap.aero.nm / 1000)
    return f


def est_ff(f):
    ac = f.data.typecode.iloc[0]
    mass = f.data.tow_est_kg
    tas = f.data.TAS
    alt = f.data.altitude
    vs = f.data.vertical_rate
    dt = f.data.ts.diff().fillna(0)
    mass_ = mass
    for i in range(5):

        fuel = openap.FuelFlow(ac, use_synonym=True)
        ff = fuel.enroute(mass=mass, tas=tas, alt=alt, vs=vs)

        mass = mass_ - ff * np.cumsum(dt)

    # drag = openap.Drag(ac, wave_drag=True,use_synonym=True)

    # D = drag.clean(mass=mass, tas=tas, alt=alt, vs=vs)
    # gamma = np.arctan2(vs * openap.aero.fpm, tas * openap.aero.kts)
    # T = D + mass * 9.81 * np.sin(gamma)

    # return f.assign(ff_kgs_est=ff, thrust_est = T, mass_est=mass)
    return f.assign(ff_kgs_est=ff, mass_est=mass)


def save_fligths(f):
    fid = f.flight_id
    f.to_parquet(f"flights_train_updated/{fid}.parquet")


def save_fligths_rank(f):
    fid = f.flight_id
    f.to_parquet(f"flights_rank_updated/{fid}.parquet")


# %%
rank = True
rank = False
files = glob.glob("flights_train/*.parquet")[:]
if rank:
    files = glob.glob("flights_rank/*.parquet")
for i in range(5, 2 + len(files) // 2000):
    mi = (i - 1) * 2000
    if i * 2000 > len(files):
        ma = len(files)
    else:
        ma = i * 2000
    t = Traffic(pd.concat([pd.read_parquet(f) for f in files[mi:ma]]))
    if rank:
        t1 = (
            t.filter()
            .resample("1s")
            .phases()
            .pipe(ts)
            .pipe(est_dist)
            .pipe(get_mach_cas)
            .pipe(estimate_mass_24_chgpt)
            .pipe(est_ff)
            .pipe(save_fligths_rank)
            .eval(8, desc=f"{i}")
        )

    else:
        t1 = (
            t.filter()
            .resample("1s")
            .phases()
            .pipe(ts)
            .pipe(est_dist)
            .pipe(get_mach_cas)
            .pipe(estimate_mass_24_chgpt)
            .pipe(est_ff)
            .pipe(save_fligths)
            .eval(8, desc=f"{i}")
        )

# %%
# %%
