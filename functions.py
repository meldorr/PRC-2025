import pandas as pd
from geopy import distance

def gs_estimate(df: pd.DataFrame) -> pd.Series:
    """
    Estimate the ground speed based on position change
    Args:
        df (DataFrame): data with lats and lons
    Returns:
        gs_est (Series): ground speed estimates [kts]
    """
    # dist = distance.distance()
    gs_est = pd.Series(0)
    return gs_est