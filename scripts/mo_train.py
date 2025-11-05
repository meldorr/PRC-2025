import pandas as pd
import numpy as np
import utils
from tqdm import tqdm
from traffic.core import Traffic
from typing import Dict

class FlightDataProcessor:
    def __init__(self, flight_repo: str):
        self.flight_df = pd.read_parquet(flight_repo)
        self.traffic = Traffic.from_file(flight_repo)

        self.flight_id = self.flight_df['flight_id'].unique()
        if len(self.flight_id) != 1:
            raise ValueError("DataFrame must contain data for exactly one flight_id.")
        self.flight_id = self.flight_id[0]

        self.processed_df = self.flight_df.copy()

    def get_missing_data_summary(self) -> pd.DataFrame:
        missing_info = {col: self.flight_df[col].isna().sum() for col in self.flight_df.columns}
        return pd.DataFrame(missing_info, index=[0])
    
    def is_timestamp_monotonic(self) -> bool:
        return self.flight_df['timestamp'].is_monotonic_increasing

    def retrieve_flight_info(self, data_dir = "data/flightlist_train.parquet", airport_info = "data/apt.parquet") -> dict:
        flightlist_train = pd.read_parquet(data_dir)
        flight_info = flightlist_train[flightlist_train.flight_id == self.flight_id].to_dict(orient="records")[0]
        apt_train = pd.read_parquet(airport_info)
        takeoff_apt = flight_info['destination_icao']
        takeoff_apt_info = apt_train[apt_train.icao == takeoff_apt].to_dict(orient="records")[0]
        landing_apt = flight_info['origin_icao']
        landing_apt_info = apt_train[apt_train.icao == landing_apt].to_dict(orient="records")[0]
        flight_info["takeoff_apt_info"] = takeoff_apt_info
        flight_info["landing_apt_info"] = landing_apt_info
        return flight_info

    def is_time_between_landing_and_takeoff(self, data_dir = "data/flightlist_train.parquet") -> bool:
        retrieved_flight_info = self.retrieve_flight_info(data_dir)
        takeoff_time = retrieved_flight_info['takeoff']
        landing_time = retrieved_flight_info['landed']
        min_timestamp = self.flight_df['timestamp'].min()
        max_timestamp = self.flight_df['timestamp'].max()
        return min_timestamp >= takeoff_time and max_timestamp <= landing_time

    def fill_altitude(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass

    def fill_longitude(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass

    def fill_latitude(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass   

    def fill_track(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass

    def fill_mach(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass

    def fill_groundspeed(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass

    def fill_vertical_rate(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass   

    def fill_cas(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass

    def fill_tas(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass

    def sample_data(self, processed = True) -> pd.DataFrame:
        if processed:
            #use self.processed_df
            pass
        else:
            #use self.flight_df
            pass
        # return DataFrame with resampled data in self.processed_df
        pass

    def check_altitude_af_vertical_rate(self) -> pd.DataFrame:
        # return DataFrame with boolean values indicating inconsistencies between altitude and vertical_rate
        pass

    def check_long_lat_af_groundspeed_track(self) -> pd.DataFrame:
        # return DataFrame with boolean values indicating inconsistencies between longitude, latitude and groundspeed
        pass


from pathlib import Path
class FlightSegment():
    def __init__(self, fuel_consumed_reading: Dict, flight_folder: Path):
        self.fuel_consumed_reading = fuel_consumed_reading
        self.start_time = pd.to_datetime(fuel_consumed_reading['start'])
        self.end_time = pd.to_datetime(fuel_consumed_reading['end'])
        # self.fuel_consumed = fuel_consumed_reading['fuel_kg']
        self.duration = (self.end_time - self.start_time).total_seconds()
        # self.average_fuel_flow = self.fuel_consumed / self.duration if self.duration > 0 else 0
        # print(f"{flight_folder}{fuel_consumed_reading['flight_id']}.parquet")
        self.flight = FlightDataProcessor(flight_folder / f"{fuel_consumed_reading['flight_id']}.parquet")
        self.fuel_consumed = None
        self.airport_info = None
        self.distance_flown_before = None
        self.distance_flown_after = None
        self.processed_segment_df = None
        self.absolute_altitude_gain = None
        self.absolute_altitude_loss = None

    def check_data_completeness(self) -> pd.DataFrame:
        # return DataFrame with missing data summary for the flight segment
        pass

    def extract_segment_data(self, processed: bool = True) -> pd.DataFrame:
        if processed:
            # use self.flight.processed_df
            pass
        else:
            # use self.flight.flight_df
            pass
        # return DataFrame with data for the flight segment
        pass

from math import radians, sin, cos, asin, sqrt
KNOT_TO_KMH = 1.852
def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0  # Earth radius (m)
    φ1, λ1, φ2, λ2 = map(radians, [lat1, lon1, lat2, lon2])
    dφ = φ2 - φ1
    dλ = λ2 - λ1
    a = sin(dφ/2)**2 + cos(φ1) * cos(φ2) * sin(dλ/2)**2
    c = 2 * asin(sqrt(a))
    return R * c

def speed_of_sound_kmh_ISA(alt_ft):
    """Approximate speed of sound (km/h) using ISA up to tropopause."""
    alt_m = float(alt_ft) * 0.3048
    T0, L = 288.15, 0.0065
    T = T0 - L*alt_m if alt_m <= 11000 else 216.65
    a_ms = (1.4 * 287.05 * T) ** 0.5
    return a_ms * 3.6

def ref_speed_kmh(row):
    """Prefer groundspeed (knots). If NaN, use Mach * a(alt). Return km/h or NaN."""
    gs = row.get("groundspeed", np.nan)
    if pd.notna(gs):
        return float(gs) * KNOT_TO_KMH
    m = row.get("mach", np.nan)
    if pd.notna(m) and float(m) > 0:
        alt_ft = row.get("altitude", np.nan)
        if pd.isna(alt_ft):
            return np.nan
        return float(m) * speed_of_sound_kmh_ISA(float(alt_ft))
    return np.nan

X = []
Y = []

for i in tqdm(range(len(utils.fuel_rank_data))):
    flight_seg_dict = utils.fuel_rank_data.iloc[i].to_dict()
    try:
        segment = FlightSegment(flight_seg_dict, flight_folder=utils.data_dir / 'flight_rank_preproc')
    except:
        print(i)
        continue
    df = segment.flight.flight_df.copy()
    start = pd.to_datetime(segment.start_time)
    end   = pd.to_datetime(segment.end_time)
    if not segment.flight.is_timestamp_monotonic():
        raise ValueError("Timestamps are not strictly monotonic increasing.")

    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').set_index('timestamp')
    df = df.drop_duplicates(subset=['longitude', 'latitude', 'altitude'])
    if df.index.has_duplicates:
        num_cols = ['latitude','longitude','altitude','groundspeed','track',
                     'vertical_rate','mach','TAS','CAS']
        agg_map = {c: 'mean' for c in num_cols if c in df.columns}
        for c in ['flight_id','typecode','source']:
            if c in df.columns:
                agg_map[c] = 'first'
        df = df.groupby(level=0, sort=True).agg(agg_map)

    prev_row = df.loc[:start].tail(1)   # one before (<= start)
    next_row = df.loc[end:].head(1)     # one after (>= end)
    inside   = df.loc[start:end]
    aug = pd.concat([prev_row, inside, next_row]).sort_index()
    for ts in (start, end):
        if ts not in aug.index:
            aug = pd.concat([aug, pd.DataFrame({c: np.nan for c in aug.columns}, index=[ts])])
    aug = aug.sort_index()
    cols_to_interp = [c for c in ['latitude', 'longitude', 'altitude'] if c in aug.columns]
    aug[cols_to_interp] = aug[cols_to_interp].interpolate(method='time', limit_direction='both')
    window = aug.loc[start:end].copy()
    if len(window) < 2:
        distance_flown_m = 0.0
    else:
        lat = window['latitude'].to_numpy()
        lon = window['longitude'].to_numpy()
        distance_flown_m = float(np.sum([
            haversine_m(lat[i-1], lon[i-1], lat[i], lon[i])
            for i in range(1, len(window))
        ]))
    
    ascend = 0
    descend = 0
    alt = window['altitude'].to_numpy()
    delta = alt[1::60] - alt[:-1:60]

    ascend = float(delta[delta > 0].sum() )     # total ascent
    descend = float(-delta[delta < 0].sum())    # total descent

    result_vector = [distance_flown_m, ascend, descend,
                         flight_seg_dict['dt'],
                         flight_seg_dict['aircraft_type']]
    result_vector.extend([max(0.0, (start - pd.to_datetime(flight_seg_dict['takeoff'])).total_seconds()),
                      max(0.0, (pd.to_datetime(flight_seg_dict['landed']) - end).total_seconds())])

    
    X.append(result_vector)
    Y.append(flight_seg_dict['fuel_kg'])
print(len(X), len(Y))

X_arr = np.asarray(X, dtype=object)   # last feature is categorical → keep object dtype
Y_arr = np.asarray(Y, dtype=float)    # numeric target

# Save as .npy
np.save("X_rank.npy", X_arr)
np.save("Y_rank.npy", Y_arr)