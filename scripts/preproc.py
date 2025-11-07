import pandas as pd
import numpy as np
import utils
from tqdm import tqdm
from traffic.core import Flight, Traffic
from fastmeteo.source import ArcoEra5
import joblib
import openap
from argparse import ArgumentParser
import fill_gap

import warnings

warnings.filterwarnings(
    action = 'ignore',
    category = UserWarning,
    message = r".*Drag polar:\s*using synonym"
    # module = r'openap\.drag'
)

era5_path = "/media/zpyang/extra/meteo/era5-zarr"
meteo_grid = ArcoEra5(local_store=era5_path)

outlier_train = pd.read_parquet(utils.data_dir / 'outliers_fuel_window_train.parquet')
outlier_rank = pd.read_parquet(utils.data_dir / 'outliers_fuel_window_rank.parquet')
train_ok_mask = utils.get_ok_mask(outlier_train.flight_id, utils.flight_list_train)
rank_ok_mask = utils.get_ok_mask(outlier_rank.flight_id, utils.flight_list_rank)

def ts(f):
    f.data = (
        f.data.sort_values(by="timestamp")
        .assign(ts=(f.data.timestamp - f.data.timestamp.iloc[0]).dt.total_seconds())
        .drop_duplicates(subset=["ts"])
    )
    return f

def get_mach_cas(f):
    tas = f.data.TAS.values
    tas[np.where(np.isnan(tas))] = f.data.groundspeed.values[np.where(np.isnan(tas))]
    alt = f.data.altitude.values
    mach = openap.aero.tas2mach(tas * openap.aero.kts, alt * openap.aero.ft)
    cas = openap.aero.tas2cas(tas * openap.aero.kts, alt * openap.aero.ft)
    return f.assign(mach=mach, CAS=cas)


def estimate_mass(f):
    model = joblib.load(utils.model_dir / "lgbm_mass_estim_3d_tas.pkl")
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

def estimate_mass_24_chgpt(f):

    # Load model and data
    model = joblib.load(utils.model_dir / "lgbm_mass_estim_24_feat.pkl")
    ac_tows = pd.read_csv(utils.data_dir / "ac_tows.csv")
    flist = pd.concat(
        [
            # pd.read_parquet("flightlist_train.parquet"),
            # pd.read_parquet("flightlist_rank.parquet"),
            utils.flight_list_train,
            utils.flight_list_rank,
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
        if mass > 1.2 * m_tow:
            mass = 0.99 * m_tow
        elif mass < 0.9 * oew:
            mass = 1.15 * oew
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

def compute_tas(flight: Flight) -> pd.DataFrame:  
    # fid = flight.flight_id
    # if flight_set is None:
    #     flight_set = utils.FlightSet.get_set(fid)
    # if flight_set is utils.FlightSet.TRAIN:
    #     fuel_segs = utils.train_fuel_segs_by_id[fid]
    # else:
    #     fuel_segs = utils.rank_fuel_segs_by_id[fid]
    
    f_df = flight.data
    vg = f_df.groundspeed * openap.aero.kts
    dt = f_df.timestamp.diff().dt.total_seconds()
    vgx = vg * np.sin(np.radians(f_df.track))
    vgy = vg * np.cos(np.radians(f_df.track))
    vax = vgx - f_df.u_component_of_wind
    vay = vgy - f_df.v_component_of_wind
    va = np.sqrt((vax**2 + vay**2))
    compute_tas = va / openap.aero.kts
    airdist = compute_tas * dt * openap.aero.kts
    f_df.loc[f_df.TAS.isna(), 'TAS'] = compute_tas[f_df.TAS.isna()] # this does not work after resampling
    f_df = f_df.assign(
        airdist=airdist.cumsum() / 1000,
        # TAS=compute_tas # we just assign all TAS to computed TAS, given that ACARS data is sparse anyway
    )
    del vg, dt, vgx, vgy, vax, vay, va, compute_tas, airdist
    return Flight(f_df)

def proc_train(batchsize=100, num_thread=6, flight_list=None):
    if flight_list is None:
        warnings.warn("Please provide a flight list of training data...")
        return None
    total = len(flight_list)
    num_loops = np.ceil(total / batchsize).astype(int)
    for i in tqdm(range(num_loops), f'processing train data, total: {total}'):
        start = i * batchsize
        end = (i + 1) * batchsize if i != num_loops - 1 else total
        
        fid_batch = flight_list.flight_id.iloc[start: end]
        t = Traffic(pd.concat([utils.get_fdf(fid, utils.FlightSet.TRAIN) for fid in fid_batch]))
        t = (
            t
            .pipe(utils.add_airport)
            .pipe(utils.interp_lla)
            .pipe(utils.estimate_missing_acars_cluster)
            .pipe(fill_gap.fix_alt)
            .pipe(utils.interp_lla)
            .filter(altitude=(9), latitude=(11), longitude=(11))
            .resample('1s', projection='lcc')
            .phases()
            # .pipe(utils.get_wind, meteo_grid)
            # .pipe(compute_tas)
            .pipe(ts)
            .pipe(est_dist)
            .pipe(get_mach_cas)
            .pipe(estimate_mass_24_chgpt)
            .pipe(est_ff)
            .pipe(utils.save_flight_train)
            .eval(num_thread, f"processing from {start} to {end}")
        )

def proc_rank(batchsize=100, num_thread=6, flight_list=None):
    if flight_list is None:
        warnings.warn("Please provide a flight list of ranking data...")
        return None
    total = len(flight_list)
    num_loops = np.ceil(total / batchsize).astype(int)
    for i in tqdm(range(num_loops), f'processing rank data, total: {total}'):
        start = i * batchsize
        end = (i + 1) * batchsize if i != num_loops - 1 else total
        
        fid_batch = flight_list.flight_id.iloc[start: end]
        t = Traffic(pd.concat([utils.get_fdf(fid, utils.FlightSet.RANK) for fid in fid_batch]))
        t = (
            t
            .pipe(utils.add_airport)
            .pipe(utils.interp_lla)
            .pipe(utils.estimate_missing_acars_cluster)
            .pipe(fill_gap.fix_alt)
            .pipe(utils.interp_lla)
            .filter(altitude=(9), latitude=(11), longitude=(11))
            .resample('1s', projection='lcc')
            .phases()
            .pipe(utils.get_wind, meteo_grid)
            .pipe(compute_tas)
            .pipe(ts)
            .pipe(est_dist)
            .pipe(get_mach_cas)
            .pipe(estimate_mass_24_chgpt)
            .pipe(est_ff)
            .pipe(utils.save_flight_rank)
            .eval(num_thread, f"processing from {start} to {end}")
        )


def main(args):
    batchsize = args.batchsize
    threads = args.jobs
    if args.train:
        if args.all:
            flight_list = utils.flight_list_train.sort_values(by='takeoff')
        else:
            flight_list = utils.flight_list_train[train_ok_mask].sort_values(by='takeoff')
        if args.skip_existing:
            proc_dir = utils.data_dir / 'flights_train_preproc'
            fids = [f.stem for f in proc_dir.glob("*.parquet")]
            proc_mask = ~flight_list.flight_id.isin(fids)
            flight_list = flight_list[proc_mask]
        proc_train(batchsize=batchsize, num_thread=threads, flight_list=flight_list)
    if args.rank:
        if args.all:
            flight_list = utils.flight_list_rank.sort_values(by='takeoff')
        else:
            flight_list = utils.flight_list_rank[rank_ok_mask].sort_values(by='takeoff')

        if args.skip_existing:
            proc_dir = utils.data_dir / 'flights_rank_preproc'
            fids = [f.stem for f in proc_dir.glob("*.parquet")]
            proc_mask = ~flight_list.flight_id.isin(fids)
            flight_list = flight_list[proc_mask]

        proc_rank(batchsize=batchsize, num_thread=threads, flight_list=flight_list)


if __name__== "__main__":
    parser = ArgumentParser(description='preprocess flights')
    parser.add_argument('-b', '--batchsize', type=int, default=100)
    parser.add_argument('-j', '--jobs', type=int, default=6)
    parser.add_argument('--skip-existing', action='store_true')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--rank', action='store_true')
    parser.add_argument('--all', action='store_true')
    main(parser.parse_args())