import numpy as np
import pandas as pd
import os
from pathlib import Path
from traffic.core import Flight, Traffic
import pyproj
import openap as oap
from scipy.signal import savgol_filter
from enum import Enum

# load necessary files and paths

parent_dir = Path(os.path.abspath('')).resolve().parent

if not os.path.exists(parent_dir / "data"):
    parent_dir = Path(os.path.abspath(__file__)).resolve().parent.parent
data_dir = parent_dir / "data"
model_dir = parent_dir / "models"
train_traj_dir = data_dir / "flights_train"
rank_traj_dir = data_dir / "flights_rank"
# train_trajs = glob(str(train_traj_dir.resolve()) + '/*.parquet')
# rank_trajs = glob(str(rank_traj_dir.resolve()) + '/*.parquet')

airport_data = pd.read_parquet(data_dir / 'apt_updated.parquet')
fuel_train_data = pd.read_parquet(data_dir / 'fuel_train.parquet')
fuel_rank_data = pd.read_parquet(data_dir / 'fuel_rank_submission.parquet')
flight_list_train = pd.read_parquet(data_dir / 'flightlist_train.parquet')
flight_list_rank = pd.read_parquet(data_dir / 'flightlist_rank.parquet')
train_fuel_segs_by_id = {fid: grp for fid, grp in fuel_train_data.sort_values('start').groupby('flight_id')}
rank_fuel_segs_by_id = {fid: grp for fid, grp in fuel_rank_data.sort_values('start').groupby('flight_id')}

dups_train_fid = pd.read_parquet(data_dir / 'dup_latlon_fid_train.parquet').flight_id
dups_rank_fid = pd.read_parquet(data_dir / 'dup_latlon_fid_rank.parquet').flight_id

class FlightSet(Enum):
    UNKNOWN = 0
    TRAIN = 1
    RANK = 2
    @classmethod
    def get_set(cls, fid: str) -> Enum:
        if (train_traj_dir / f"{fid}.parquet").exists():
            return cls.TRAIN
        elif (rank_traj_dir / f"{fid}.parquet").exists():
            return cls.RANK
        else:
            print(f'flight {fid} not found in train and rank!!!!')
            return cls.UNKNOWN

def get_ok_mask(outlier_ids, flight_list):
    return ~flight_list.flight_id.isin(outlier_ids)

def update_airports():
    airport_data = pd.read_parquet(data_dir / 'apt.parquet')
    apt_data_full = pd.read_csv(data_dir / 'airports.csv', header=0, usecols=['latitude_deg', 'longitude_deg', 'icao_code', 'elevation_ft'])
    icao_elev_nan = airport_data[airport_data.elevation.isna()].icao
    # for icao in icao_elev_nan:
    #     airport_data.loc[airport_data.icao==icao, 'elevation'] = apt_data_full[apt_data_full.icao_code==icao]['elevation_ft']
    def fill_elev(row):
        if np.isnan(row.elevation):
            elev = apt_data_full.loc[apt_data_full.icao_code==row.icao, 'elevation_ft'].values[0]
            row.loc['elevation'] = 0.0 if np.isnan(elev) else elev
        return row
    airport_data = airport_data.apply(fill_elev, axis=1)
    airport_data.to_parquet(data_dir / 'apt_updated.parquet')

def get_fdf(fid, flight_set: FlightSet | None =None, include_airport=False):
    if flight_set is None:
        flight_set = FlightSet.get_set(fid)

    if flight_set == FlightSet.TRAIN:
        df_path = train_traj_dir / f"{fid}.parquet"
        flight_list = flight_list_train
    elif flight_set == FlightSet.RANK:
        df_path = rank_traj_dir / f"{fid}.parquet"
        flight_list = flight_list_rank
    else:
        print(f'flight {fid} not found in train and rank!!!!')
        return None

    df = (
        pd.read_parquet(df_path)
        .drop_duplicates(subset='timestamp')
        .sort_values(by='timestamp')
        .reset_index(drop=True)
    )
    
    # drop duplicate in latitude and longitude that are not nan
    valid_mask = ~(df.latitude.notna() & df.longitude.notna() & df.duplicated(subset=['latitude', 'longitude']))
    # drop latitude that are not within (-90, 90) degrees
    valid_mask &= ((df.latitude <= 90) & (df.latitude >= -90))
    # drop longitude that are not with (-180, 180) degrees
    valid_mask &= ((df.longitude >= -180) & (df.longitude <= 180))
    
    # drop data where ground speed that are too slow while above certain altitude, could be because of gps jamming
    valid_mask &= ~((df.groundspeed <= 200) & (df.altitude >= 20000))
    df = df[valid_mask].reset_index(drop=True)
    if not include_airport:
        return df
    else:
        f_info = flight_list[flight_list.flight_id == fid]
        apt_to = airport_data[airport_data.icao==f_info.origin_icao.iloc[0]]
        apt_ld = airport_data[airport_data.icao==f_info.destination_icao.iloc[0]]
        t_to = f_info.takeoff.iloc[0]
        t_ld = f_info.landed.iloc[0]
        row_to = pd.DataFrame({
            'timestamp': t_to,
            'flight_id': fid,
            'typecode': df.typecode[0],
            'latitude': apt_to.latitude.iloc[0],
            'longitude': apt_to.longitude.iloc[0],
            'altitude': apt_to.elevation.iloc[0],
            'groundspeed': np.nan,
            'track': np.nan,
            'vertical_rate': np.nan,
            'mach': np.nan,
            'TAS': np.nan,
            'CAS': np.nan,
            'source': 'airport'
        }, index=[0])
        row_ld = pd.DataFrame({
            'timestamp': t_ld,
            'flight_id': fid,
            'typecode': df.typecode[0],
            'latitude': apt_ld.latitude.iloc[0],
            'longitude': apt_ld.longitude.iloc[0],
            'altitude': apt_ld.elevation.iloc[0],
            'groundspeed': np.nan,
            'track': np.nan,
            'vertical_rate': np.nan,
            'mach': np.nan,
            'TAS': np.nan,
            'CAS': np.nan,
            'source': 'airport'
        }, index=[len(df)])
        return pd.concat([row_to, df, row_ld], ignore_index=True)

def add_airport(flight: Flight):
    fid = flight.flight_id
    if FlightSet.get_set(fid) == FlightSet.TRAIN:
        f_info = flight_list_train[flight_list_train.flight_id == fid]
    elif FlightSet.get_set(fid) == FlightSet.RANK:
        f_info = flight_list_rank[flight_list_rank.flight_id == fid]
    else:
        print(f'flight {fid} not found in train and rank!!!!')
        return flight
    apt_to = airport_data[airport_data.icao==f_info.origin_icao.iloc[0]]
    apt_ld = airport_data[airport_data.icao==f_info.destination_icao.iloc[0]]
    t_to = f_info.takeoff.iloc[0]
    t_ld = f_info.landed.iloc[0]
    row_to = pd.DataFrame({
        'timestamp': t_to,
        'flight_id': fid,
        'typecode': flight.data.typecode[0],
        'latitude': apt_to.latitude.iloc[0],
        'longitude': apt_to.longitude.iloc[0],
        'altitude': apt_to.elevation.iloc[0],
        'groundspeed': np.nan,
        'track': np.nan,
        'vertical_rate': np.nan,
        'mach': np.nan,
        'TAS': np.nan,
        'CAS': np.nan,
        'source': 'airport'
    }, index=[0])
    row_ld = pd.DataFrame({
        'timestamp': t_ld,
        'flight_id': fid,
        'typecode': flight.data.typecode[0],
        'latitude': apt_ld.latitude.iloc[0],
        'longitude': apt_ld.longitude.iloc[0],
        'altitude': apt_ld.elevation.iloc[0],
        'groundspeed': np.nan,
        'track': np.nan,
        'vertical_rate': np.nan,
        'mach': np.nan,
        'TAS': np.nan,
        'CAS': np.nan,
        'source': 'airport'
    }, index=[len(flight.data)])
    return Flight(pd.concat([row_to, flight.data, row_ld], ignore_index=True))

def get_projection(df: pd.DataFrame):
    lon_unwrap = np.degrees(np.unwrap(np.radians(df['longitude'].dropna())))
    lon0 = lon_unwrap.mean()
    lon1 = lon_unwrap.min()
    lon2 = lon_unwrap.max()
    return pyproj.Proj(
        proj='lcc',
        ellps="WGS84",
        lat_0=df.latitude.mean(),
        lat_1=df.latitude.min(),
        lat_2=df.latitude.max(),
        lon_0=lon0,
        lon_1=lon1,
        lon_2=lon2
    )

def interp_lla(flight: Flight, proj=None) -> Flight:
    if proj is None:
        proj = get_projection(flight.data)
    flight = flight.compute_xy(proj)
    xya_col = ['x', 'y', 'altitude']
    df_proj_interp = flight.data
    try:
        df_proj_interp.loc[:,xya_col] = df_proj_interp.set_index('timestamp')[xya_col].interpolate(method='time').reset_index(drop=True).bfill().ffill()
    except Exception:
        print(flight.flight_id)
    flight_interp = Flight(df_proj_interp).compute_latlon_from_xy(proj).drop(columns=['x', 'y'])
    return flight_interp

def get_wind(flight, meteo_grid):
    return Flight(meteo_grid.interpolate(flight.data))

def get_wind_df(df, meteo_grid):
    return meteo_grid.interpolate(df)

def save_flight_rank(flight):
    flight.to_parquet(data_dir / f'flight_rank_preproc/{flight.flight_id}.parquet')
    return flight

def save_flight_train(flight):
    flight.to_parquet(data_dir / f'flight_train_preproc/{flight.flight_id}.parquet')
    return flight

def get_continuous_acars_cluster(df):
    # find acars data indices that are not surrounded by adsb data
    acars_idx = np.where(df.source=='acars')[0]
    split_indices = np.where(np.diff(acars_idx) != 1)[0] + 1
    clusters = [cluster for cluster in np.split(acars_idx, split_indices) if len(cluster) > 1]
    return clusters

def estimate_missing_acars_cluster(flight, include_airport=True):
    # estimate vertical rate, groundspeed, and track based on lla for sparse ACARS clusters
    df = flight.data

    if include_airport:
        clusters = []
        clusters.append(np.array([0,1]))
        clusters.append(np.array([len(df)-2, len(df)-1]))
        fill_col = ['groundspeed', 'track', 'vertical_rate']
        for idx in clusters:
            sub_df = df.iloc[idx]
            dt = sub_df.timestamp.diff().dt.total_seconds().iloc[1]
            if dt <= 60:
                df.loc[idx, fill_col] = df.loc[idx, fill_col].bfill().ffill()
            else:
                compute_vs = (sub_df.altitude.diff() / (dt / 60.0)) .bfill().ffill()
                compute_df = Flight(sub_df).cumulative_distance().data[['compute_gs', 'compute_track']]
                compute_track = compute_df.compute_track
                compute_gs = compute_df.compute_gs
                if len(compute_track) > 10:
                    compute_track = savgol_filter(compute_track, window_length=10, polyorder=2)
                df.loc[idx,'groundspeed'] = compute_gs
                df.loc[idx,'track'] = compute_track
                df.loc[idx,'vertical_rate'] = compute_vs

    subset_col = ['timestamp', 'latitude', 'longitude', 'altitude']
    clusters = get_continuous_acars_cluster(flight.data)
    for idx in clusters:
        sub_df = df.iloc[idx][subset_col]
        dt = sub_df.timestamp.diff().dt.total_seconds()
        compute_vs = (sub_df.altitude.diff() / (dt / 60.0)).bfill().ffill()
        compute_df = Flight(sub_df).cumulative_distance().data[['compute_gs', 'compute_track']]
        compute_track = compute_df.compute_track
        compute_gs = compute_df.compute_gs
        if len(compute_track) > 10:
            compute_track = savgol_filter(compute_track, window_length=10, polyorder=2)
        df.loc[idx,'groundspeed'] = compute_gs
        df.loc[idx,'track'] = compute_track
        df.loc[idx,'vertical_rate'] = compute_vs
    return Flight(df)


def compute_tas(flight: Flight) -> pd.DataFrame:
    f_df = flight.data
    vg = f_df.groundspeed * oap.aero.kts
    dt = f_df.timestamp.diff().dt.total_seconds() # type: ignore
    vgx = vg * np.sin(np.radians(f_df.track))
    vgy = vg * np.cos(np.radians(f_df.track))
    vax = vgx - f_df.u_component_of_wind
    vay = vgy - f_df.v_component_of_wind
    va = np.sqrt((vax**2 + vay**2))
    compute_tas = va / oap.aero.kts
    airdist = compute_tas * dt * oap.aero.kts
    f_df.loc[f_df.TAS.isna(), 'TAS'] = compute_tas[f_df.TAS.isna()]
    f_df = f_df.assign(
        airdist=airdist.cumsum() / 1000,
    )
    del vg, dt, vgx, vgy, vax, vay, va, compute_tas, airdist
    # f_df = f_df.assign(distance=f_df.airdist_max)

    return Flight(f_df)