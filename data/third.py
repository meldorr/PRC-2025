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



if not os.path.exists("flights_rank_third"):
    os.makedirs("flights_rank_third")

if not os.path.exists("flights_train_third"):
    os.makedirs("flights_train_third")

def third(dff_flight: Flight):
    try:
        dff_resampled_xy = interp_lla(dff_flight)
    except:
        return
    
    flight_dir = dff_resampled_xy.data.copy().flight_id.dropna().iloc[0]
    flight_dir = flight_dir + ".parquet"
    output_path = os.path.join("flights_train_third", flight_dir)
    dff_resampled_xy.data.to_parquet(output_path, index=False)