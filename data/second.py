import pandas as pd
import os
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from math import radians, sin, cos, asin, sqrt
import pickle
import pyproj
from traffic.core import Flight
from traffic.core import Traffic
import sys
sys.path.append("..")
from flight_prc import FlightSegment

KNOT_TO_KMH = 1.852

def plot_flight(df):
    """
    Plots altitude vs timestamp (top)
    and longitude vs latitude (bottom).
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=False)

    # --- Plot 1: Altitude vs Timestamp ---
    axes[0].scatter(df['timestamp'], df['altitude'], s = 1)
    axes[0].set_title("Altitude vs Time")
    axes[0].set_xlabel("Timestamp")
    axes[0].set_ylabel("Altitude (ft or m)")
    axes[0].tick_params(axis='x', rotation=45)

    # --- Plot 2: Longitude vs Latitude ---
    axes[1].scatter(df['longitude'], df['latitude'], s = 1)
    axes[1].set_title("Flight Path (Longitude vs Latitude)")
    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")

    plt.tight_layout()
    plt.show()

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

def get_projection(df):
   lat_unwrap = np.degrees(np.unwrap(np.radians(df['latitude'].dropna())))
   lon_unwrap = np.degrees(np.unwrap(np.radians(df['longitude'].dropna())))
   lat0 = lat_unwrap.mean()
   lat1 = lat_unwrap.min()
   lat2 = lat_unwrap.max()
   lon0 = lon_unwrap.mean()
   lon1 = lon_unwrap.min()
   lon2 = lon_unwrap.max()
   proj = pyproj.Proj(proj='lcc', ellps="WGS84", lat_0=lat0, lat_1=lat1, lat_2=lat2, lon_0=lon0, lon_1=lon1, lon_2=lon2)
   return proj

def interp_lla(flight: Flight, proj=None) -> Flight:
   if proj is None:
       proj = get_projection(flight.data)
   flight = flight.compute_xy(proj)
   xya_col = ['x', 'y', 'altitude']
   df_proj_interp = flight.data
   df_proj_interp.loc[:,xya_col] = df_proj_interp.set_index('timestamp')[xya_col].interpolate(method='time').reset_index(drop=True).bfill().ffill()
   flight_interp = Flight(df_proj_interp).compute_latlon_from_xy(proj)
   return flight_interp

apt_df = pd.read_parquet("apt.parquet")
apt_df.fillna(0, inplace=True)

flightlist_train = pd.read_parquet("flightlist_train.parquet")
flightlist_train.duplicated().sum()

#FIX VERTICAL RATE HANDLING IN THE FUNCTION BELOW

def fill_gap(gap, df_flight, phase_beginning, phase_end, max_altitude):

    time_gap_minutes = int(gap.time_diff_seconds.iloc[-1] / 60.0)

    to_be_inserted = pd.DataFrame(
        data=np.nan,
        index=[np.nan] * time_gap_minutes,
        columns=df_flight.columns
    )

    if phase_beginning ==  phase_end:
        to_be_inserted["altitude"] = np.linspace(
            gap.altitude.iloc[0], gap.altitude.iloc[-1], num=time_gap_minutes
        )
        to_be_inserted["timestamp"] = pd.date_range(
            start=gap.timestamp.iloc[0] + pd.Timedelta(minutes=1),
            periods=time_gap_minutes,
            freq='min'
        )
        to_be_inserted["vertical_rate"] = np.ones(time_gap_minutes) * (gap.altitude.iloc[-1] - gap.altitude.iloc[0]) / time_gap_minutes

    elif phase_beginning == "ascending" and phase_end == "cruising":
        # if gap.index[0] > 0:
        #     point_before = df_flight.iloc[gap.index[0]-1]
        #     get the last VR and extrapolate with damping
        if gap.altitude.iloc[-1] > gap.altitude.iloc[0]:
            alt_diff = gap.altitude.iloc[-1] - gap.altitude.iloc[0]
            time_diff_min = gap.time_diff_seconds.iloc[-1] / 60
            climb_rate = max(850, alt_diff/time_diff_min)
            n_ascend = int(alt_diff / climb_rate)
            if time_gap_minutes < n_ascend:
                n_ascend = time_gap_minutes
                print(f"Warning: {n_ascend} ascend points exceed time gap of {time_gap_minutes} minutes.")
            n_cruise = time_gap_minutes - n_ascend
            ascend_altitudes = np.linspace(
                gap.altitude.iloc[0], gap.altitude.iloc[0] + n_ascend * climb_rate, num=n_ascend, endpoint=False
            )
            ascend_vr = np.ones(n_ascend) * climb_rate
            cruise_altitudes = np.full(n_cruise, gap.altitude.iloc[-1])
            cruise_vr = np.zeros(n_cruise)
            to_be_inserted["altitude"] = np.concatenate([ascend_altitudes, cruise_altitudes])
            to_be_inserted["vertical_rate"] = np.concatenate([ascend_vr, cruise_vr])

            to_be_inserted["timestamp"] = pd.date_range(
                start=gap.timestamp.iloc[0] + pd.Timedelta(minutes=1),
                periods=time_gap_minutes,
                freq='min'
            )
        else:
            to_be_inserted["altitude"] = np.linspace(
                gap.altitude.iloc[0], gap.altitude.iloc[-1], num=time_gap_minutes
            )
            to_be_inserted["vertical_rate"] = np.ones(time_gap_minutes) * (gap.altitude.iloc[-1] - gap.altitude.iloc[0]) / time_gap_minutes
            to_be_inserted["timestamp"] = pd.date_range(
                start=gap.timestamp.iloc[0] + pd.Timedelta(minutes=1),
                periods=time_gap_minutes,
                freq='min'
            )


    elif phase_beginning == "ascending" and phase_end == "descending":
        asce_alt_diff = max_altitude - gap.altitude.iloc[0]
        desc_alt_diff = max_altitude - gap.altitude.iloc[-1]
        n_ascend = int(asce_alt_diff / 850) # 850 ft per minute climb rate
        n_descend = int(desc_alt_diff / 850) # 850 ft per minute descent rate
        total_needed = n_ascend + n_descend
        if total_needed <= time_gap_minutes:
            n_cruise = time_gap_minutes - total_needed
        else:
            scale = time_gap_minutes / total_needed
            n_ascend = int(n_ascend * scale)
            n_descend = time_gap_minutes - n_ascend
            n_cruise = 0 # no cruise phase
        ascend_altitudes = np.linspace(
            gap.altitude.iloc[0], gap.altitude.iloc[0] + n_ascend * 850, num=n_ascend, endpoint=False
        )
        cruise_altitudes = np.full(n_cruise, max_altitude)
        descend_altitudes = np.linspace(
            max_altitude, gap.altitude.iloc[-1], num=n_descend, endpoint=False
        )
        to_be_inserted["altitude"] = np.concatenate([ascend_altitudes, cruise_altitudes, descend_altitudes])
        to_be_inserted["timestamp"] = pd.date_range(
            start=gap.timestamp.iloc[0] + pd.Timedelta(minutes=1),
            periods=time_gap_minutes,
            freq='min'
        )

    elif phase_beginning == "cruising" and phase_end == "descending":
        if gap.altitude.iloc[0] > gap.altitude.iloc[-1]:
            alt_diff = gap.altitude.iloc[0] - gap.altitude.iloc[-1]
            time_diff_min = gap.time_diff_seconds.iloc[-1] / 60
            descend_rate = max(850, alt_diff/time_diff_min)
            n_descend = int(alt_diff / descend_rate) # 850 ft per minute descent rate
            n_descend = min(n_descend, time_gap_minutes)
            n_cruise = time_gap_minutes - n_descend
            cruise_altitudes = np.full(n_cruise, gap.altitude.iloc[0])
            descend_altitudes = np.linspace(
                gap.altitude.iloc[0], gap.altitude.iloc[0] - n_descend * descend_rate, num=n_descend, endpoint=False
            )
            cruise_altitudes = np.full(n_cruise, gap.altitude.iloc[0])
            to_be_inserted["altitude"] = np.concatenate([cruise_altitudes, descend_altitudes])

            to_be_inserted["timestamp"] = pd.date_range(
                start=gap.timestamp.iloc[0] + pd.Timedelta(minutes=1),
                periods=time_gap_minutes,
                freq='min'
            )
        else:
            to_be_inserted["altitude"] = np.linspace(
                gap.altitude.iloc[0], gap.altitude.iloc[-1], num=time_gap_minutes
            )
            to_be_inserted["timestamp"] = pd.date_range(
                start=gap.timestamp.iloc[0] + pd.Timedelta(minutes=1),
                periods=time_gap_minutes,
                freq='min'
            )
    
    return to_be_inserted


def second(f: Flight):
    df_flight_train = f.data
    flight_train_dir = df_flight_train.flight_id.copy().dropna().iloc[0]
    flight_train_dir = flight_train_dir + ".parquet"
    df_flight_train.dropna(subset=["timestamp", "latitude", "longitude", "altitude"], inplace=True)
    df_flight_train.drop_duplicates(subset=["timestamp"], keep="first", inplace=True)
    df_flight_train.drop_duplicates(subset=["latitude", "longitude"], inplace=True)

    flight_details = flightlist_train[flightlist_train.flight_id == flight_train_dir.split('.')[0]]
    
    takeoff_timestamp = flight_details.takeoff.iloc[0]
    landed_timestamp  = flight_details.landed.iloc[0]
    
    takeoff_apt_coordinates = apt_df[apt_df.icao == flight_details.origin_icao.iloc[0]][['latitude', 'longitude', 'elevation']].values[0]
    landed_apt_coordinates  = apt_df[apt_df.icao == flight_details.destination_icao.iloc[0]][['latitude', 'longitude', 'elevation']].values[0]
    
    takeoff_point = [takeoff_timestamp,
                     df_flight_train.iloc[0]["flight_id"],
                     df_flight_train.iloc[0]["typecode"],
                     takeoff_apt_coordinates[0],
                     takeoff_apt_coordinates[1],
                     takeoff_apt_coordinates[2],
                     0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]

    landed_point = [landed_timestamp,
                    df_flight_train.iloc[0]["flight_id"],
                    df_flight_train.iloc[0]["typecode"],
                    landed_apt_coordinates[0],
                    landed_apt_coordinates[1],
                    landed_apt_coordinates[2],
                    0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan]
    
    takeoff_df = pd.DataFrame([takeoff_point], columns=df_flight_train.columns)
    landed_df  = pd.DataFrame([landed_point],  columns=df_flight_train.columns)
    
    df_flight_train = pd.concat([takeoff_df, df_flight_train, landed_df], ignore_index=True)


    # #CHECK IF TIMESTAMPS ARE MONOTONICALLY INCREASING
    # alt_time_indexed = (
    #     df_flight_train
    #     .set_index('timestamp')
    #     .sort_index()
    #     ['altitude']
    #     .interpolate(method='time', limit_area='inside')  # uses actual time gaps
    # )    
    # df_flight_train['altitude'] = alt_time_indexed.reindex(df_flight_train['timestamp']).values
    # # df_flight_train.altitude = df_flight_train.altitude.ffill()

    ts = pd.to_datetime(df_flight_train["timestamp"], errors="coerce")
    td = ts.diff().iloc[1:]

    df_flight_train.loc[:, "time_diff_seconds"] = td.dt.total_seconds()
    df_flight_train["timestamp"] = pd.to_datetime(df_flight_train["timestamp"])
    df_flight_train = df_flight_train.sort_values("timestamp").reset_index(drop=True)
    n = len(df_flight_train)
    keep = np.ones(n, dtype=bool)

    for i in range(2, n-2):
        prev = df_flight_train.iloc[i-1]
        curr = df_flight_train.iloc[i]
        dt_sec = (curr["timestamp"] - prev["timestamp"]).total_seconds()
        if dt_sec <= 0:
            keep[i] = False
            continue
        d_m = haversine_m(prev["latitude"], prev["longitude"],
                          curr["latitude"], curr["longitude"])
        speed_est_kmh = (d_m / 1000.0) / (dt_sec / 3600.0)  # km/h
        ref_kmh = ref_speed_kmh(curr)  # using current point's GS/Mach
        # valid_speed = pd.notna(ref_kmh) and (0.4*ref_kmh <= speed_est_kmh <= 2.3*ref_kmh)
        if ref_kmh is np.nan:
            continue  # cannot validate speed without reference
        valid_speed = (0.4*ref_kmh <= speed_est_kmh <= 2.3*ref_kmh)
        vr = prev.get("vertical_rate", np.nan)
        if pd.isna(vr):
            # vr = 0.0  # treat missing as 0 per your rule branch
            continue
        vr = float(vr)
        alt_delta_ft = abs(float(curr["altitude"]) - float(prev["altitude"]))
        dt_min = dt_sec / 60.0
        if dt_min > 15:
            continue  # skip too large gaps
        if abs(vr) < 1e-6:  # zero VR branch
            valid_vert = (abs(alt_delta_ft) <= 100.0)
        else:
            vert_est_fpm = alt_delta_ft / dt_min  # ft/min
            valid_vert = (0.4*abs(vr) <= vert_est_fpm <= 2.3*abs(vr))
        # drop current row if any check fails
        # if not (valid_speed and valid_vert):
        #     keep[i] = False
    df_flight_train = df_flight_train[keep].reset_index(drop=True)

    to_fill = df_flight_train[df_flight_train.time_diff_seconds > 1000]
    max_altitude = df_flight_train.altitude.max()
    if max_altitude < 30000:
        max_altitude = 35000

    segments_processed_tofill = []

    for gaps_index in to_fill.index:
        gap = df_flight_train.loc[gaps_index-1 : gaps_index]
        beginning = gap.iloc[0]
        end = gap.iloc[1]

        if beginning.altitude < 30000:
            beginning_time_flown = (beginning.timestamp - takeoff_timestamp).total_seconds()
            beginning_time_to_land = (landed_timestamp - beginning.timestamp).total_seconds()
            
            if beginning_time_flown < 50*60 and beginning_time_to_land > beginning_time_flown:
                phase_beginning = "ascending"
            elif beginning_time_to_land < 50*60 and beginning_time_to_land < beginning_time_flown:
                phase_beginning = "descending"
            else:
                phase_beginning = "cruising"
        else:
            phase_beginning = "cruising"

        if end.altitude < 30000: 
            ending_time_flown = (end.timestamp - takeoff_timestamp).total_seconds()
            ending_time_to_land = (landed_timestamp - end.timestamp).total_seconds()

            if ending_time_flown < 50*60 and ending_time_to_land > ending_time_flown:
                phase_end = "ascending"
            elif ending_time_to_land < 50*60 and ending_time_to_land < ending_time_flown:
                phase_end = "descending"
            else:   
                phase_end = "cruising"

        else:
            phase_end = "cruising"
            
        segments_processed_tofill.append(fill_gap(gap, df_flight_train, phase_beginning, phase_end, max_altitude))

    for segment in segments_processed_tofill:
        df_flight_train = pd.concat([df_flight_train, segment], ignore_index=True)

    df_flight_train.sort_values(by="timestamp", inplace=True)
    df_flight_train.reset_index(drop=True, inplace=True)

    df_flight_train.to_parquet(os.path.join("flights_train_second", flight_train_dir))

