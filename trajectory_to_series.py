import pandas as pd
from openap.phase import FlightPhase

def compute_groundspeed_rate(df: pd.DataFrame) -> pd.Series:
    if not {"timestamp", "groundspeed"}.issubset(df.columns):
        raise ValueError("DataFrame must contain 'timestamp' and 'groundspeed' columns")

    df_sorted = df.sort_values("timestamp").reset_index()
    df_sorted["timestamp"] = pd.to_datetime(df_sorted["timestamp"])

    dt = df_sorted["timestamp"].diff().dt.total_seconds()
    dgs = df_sorted["groundspeed"].diff()
    gs_rate = dgs / dt

    # Re-align to original index order
    gs_rate.index = df_sorted["index"]
    return gs_rate.reindex(df.index)

def compute_flight_phase(df: pd.DataFrame) -> pd.Series:
    """
    Compute flight phase labels based on trajectory features.
    """
    df = df.sort_values("timestamp").reset_index(drop=True)
    
    ts = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds()
    alt = df["altitude"].values
    spd = df["groundspeed"].values
    roc = df["vertical_rate"].values

    fp = FlightPhase()
    fp.set_trajectory(ts, alt, spd, roc)

    labels = fp.phaselabel()
    return pd.Series(labels, index=df.index, name="phase")