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
import warnings

root_dir = Path().resolve()

warnings.filterwarnings("ignore")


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
    X_test = pd.DataFrame().from_dict(
        [
            {
                "ac": df.typecode.str.lower().iloc[0],
                "alt": df.altitude.median(),
                "dist": df.distance_km.max(),
                "gs": df.groundspeed.median(),
            }
        ]
    )
    X_test["ac"] = X_test["ac"].astype("category")
    mass = model.predict(X_test)

    return f.assign(tow_est_kg=mass[0])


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
files = glob.glob("flights_train/*.parquet")
if rank:
    files = glob.glob("flights_rank/*.parquet")
for i in range(1, 2 + len(files) // 2000):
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
            .pipe(estimate_mass)
            .pipe(get_mach_cas)
            .pipe(est_ff)
            .pipe(save_fligths_rank)
            .eval(6, desc=f"{i}")
        )

    else:
        t1 = (
            t.filter()
            .resample("1s")
            .phases()
            .pipe(ts)
            .pipe(est_dist)
            .pipe(estimate_mass)
            .pipe(get_mach_cas)
            .pipe(est_ff)
            .pipe(save_fligths)
            .eval(6, desc=f"{i}")
        )

# %%
