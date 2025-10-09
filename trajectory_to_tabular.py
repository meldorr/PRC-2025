import pandas as pd
from typing import Optional, Tuple
from trajectory_to_series import compute_flight_phase

def count_adsb_acars(df_segment: pd.DataFrame) -> Tuple[int, int]:
    adsb_count = (df_segment['source'].str.upper() == 'ADSB').sum()
    acars_count = (df_segment['source'].str.upper() == 'ACARS').sum()
    return adsb_count, acars_count

def get_aircraft_type(df_segment: pd.DataFrame) -> Optional[str]:
    if "typecode" not in df_segment.columns or df_segment.empty:
        return None

    unique_types = df_segment["typecode"].dropna().unique()

    if len(unique_types) == 0:
        return None
    if len(unique_types) > 1:
        print(f"⚠️ Multiple typecodes found: {unique_types}")
        return None

    return str(unique_types[0])


def get_feature_stats(df_segment: pd.DataFrame, feature_name: str) -> Tuple[float, float, float, float]:
    """
    Return (mean, stdev, min, max) of a feature in the trajectory segment.
    """
    if feature_name not in df_segment.columns:
        raise KeyError(f"Feature '{feature_name}' not in DataFrame columns")

    return (
        df_segment[feature_name].mean(),
        df_segment[feature_name].std(),
        df_segment[feature_name].min(),
        df_segment[feature_name].max()
    )

def count_flight_phases(df: pd.DataFrame) -> Tuple[int, int, int]:
    """
    Count the number of occurrences of each main flight phase in a trajectory.

    Parameters
    ----------
    df : pd.DataFrame
        Input trajectory data containing at least the columns required
        by `compute_flight_phase` (e.g., 'timestamp', 'altitude',
        'groundspeed', 'vertical_rate').

    Returns
    -------
    Tuple[int, int, int]
        A tuple of integers representing the counts of
        (climb_phases, cruise_phases, descent_phases).
    """
    df = df.copy()
    df["phase"] = compute_flight_phase(df)

    # Count occurrences of each phase label
    segment_counts = df["phase"].value_counts()

    n_climb = int(segment_counts.get("CL", 0))
    n_cruise = int(segment_counts.get("CR", 0))
    n_descent = int(segment_counts.get("DE", 0))

    return n_climb, n_cruise, n_descent