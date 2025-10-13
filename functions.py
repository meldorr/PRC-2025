import pandas as pd
import numpy as np
from geo import qdrdist_matrix
from geopy import distance
from bluesky.tools import geo

def gs_estimate(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Estimate the ground speed based on position change
    Args:
        df (DataFrame): data with lats and lons
    Returns:
        gs_est (Series): ground speed estimates [kts]
        trk_est (Series): track estimate [deg]
    """
    # Sort in chronological order
    df.sort_values(by='timestamp', inplace=True)

    # Point 0
    t0 = np.array(df['timestamp'])
    lat0 = np.array(df['latitude'])
    lon0 = np.array(df['longitude'])
    # Point 1
    t1 = np.roll(df['timestamp'], -1)
    lat1 = np.roll(df['latitude'], -1)
    lon1 = np.roll(df['longitude'], -1)

    # Calculate tracks and distances
    trk, d = qdrdist_matrix(lat0, lon0, lat1, lon1)

    d = np.array(d)[0]                                  # [nm]
    dt = np.array(t1 - t0, dtype=np.float64) / 1e9      # [s]

    # Estimations
    gs_est = np.where((dt / 3600) > 0., d / (dt / 3600), np.nan)  # [kts]
    trk_est = np.array(trk)[0] % 360                    # [deg]

    # Set last value to NaN, because this connects the first and last data point
    gs_est[-1] = np.nan
    trk_est[-1] = np.nan

    # Estimates are from the previous to current data points
    gs_est = np.roll(gs_est, 1)
    trk_est = np.roll(trk_est, 1)

    return pd.Series(gs_est), pd.Series(trk_est)