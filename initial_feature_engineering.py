# %%

## This is the code for initial feature engineering

## First check that we have all the data
import pandas as pd
import os

# Read the fuel parquet
df = pd.read_parquet("data/fuel_train.parquet")

# Get unique flight IDs from the dataset
unique_ids = set(df["flight_id"].unique())
print("Number of unique flight IDs in fuel_train:", len(unique_ids))

# List all IDs from filenames in flight_train folder
folder_path = "data/flight_train/"
ids = {os.path.splitext(f)[0] for f in os.listdir(folder_path) if f.endswith(".parquet")}
print("Total IDs from filenames:", len(ids))

# Compare
available_ids = ids & unique_ids        # present in both
missing_ids = ids - unique_ids          # exist in folder but not in fuel_train
extra_ids = unique_ids - ids            # exist in fuel_train but no file in folder

print("Available IDs:", len(available_ids))
print("Missing IDs:", len(missing_ids))
print("Extra IDs:", len(extra_ids))

assert((len(missing_ids) == 0) & (len(extra_ids) == 0))

## Then check we have all the airport in our dataset
flightlist_train = pd.read_parquet("data/flightlist_train.parquet")
df_airport = pd.read_parquet("data/apt.parquet")

# Combine origin and destination ICAO codes into one unique set
icao_codes = set(flightlist_train['origin_icao']).union(set(flightlist_train['destination_icao']))

# All airport identifiers
airport_idents = set(df_airport['icao'])

# Differences
missing_in_airports = icao_codes - airport_idents   # Codes in flights but not in airports.csv
unused_in_flights = airport_idents - icao_codes    # Codes in airports.csv but not used in flights

print(f"Missing in airports.csv: {len(missing_in_airports)}")

assert(len(missing_in_airports) == 0)

## Add the airport lat lon to the flightlist

# Select only needed columns
df_airport = df_airport[['icao', 'latitude', 'longitude', 'elevation']]

# Merge for origin
flightlist_train = flightlist_train.merge(
    df_airport,
    left_on='origin_icao',
    right_on='icao',
    how='left',
    suffixes=('', '_origin')
)

# Rename merged columns for clarity
flightlist_train.rename(columns={
    'latitude': 'origin_lat',
    'longitude': 'origin_lon',
    'elevation': 'origin_elev'
}, inplace=True)

# Drop the duplicate ident column
flightlist_train.drop(columns=['icao'], inplace=True)

# Merge for destination
flightlist_train = flightlist_train.merge(
    df_airport,
    left_on='destination_icao',
    right_on='icao',
    how='left',
    suffixes=('', '_dest')
)

# Rename merged columns for destination
flightlist_train.rename(columns={
    'latitude': 'dest_lat',
    'longitude': 'dest_lon',
    'elevation': 'dest_elev'
}, inplace=True)

# Drop the duplicate ident column
flightlist_train.drop(columns=['icao'], inplace=True)

output_path = "data/flightlist_train_latlon.parquet"
flightlist_train.to_parquet(output_path, index=False)

# %%
import pandas as pd
import numpy as np
import os
from joblib import Parallel, delayed

# Paths
FLIGHT_PATH = "data/flight_train/"

# Read fuel data
df_fuel = pd.read_parquet("data/fuel_train.parquet")

# Convert timestamps
df_fuel["start"] = pd.to_datetime(df_fuel["start"])
df_fuel["end"] = pd.to_datetime(df_fuel["end"])

# Haversine function
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0  # Earth radius in km
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

# Optional: subset for quick testing
# df_fuel = df_fuel[:1]

# %%
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import os

# Number of random flights to plot
N = min(20, len(df_fuel))  # adjust as needed
sample_rows = df_fuel.sample(n=N, random_state=42)

# Ensure output directory exists
os.makedirs("figures", exist_ok=True)

counter = 0

for _, fuel_row in sample_rows.iterrows():
    counter += 1
    flight_id = fuel_row["flight_id"]
    start_time = fuel_row["start"]
    end_time = fuel_row["end"]

    file_path = os.path.join(FLIGHT_PATH, f"{flight_id}.parquet")
    if not os.path.exists(file_path):
        print(f"⚠️ Missing file for {flight_id}")
        continue

    # --- Read the flight data ---
    df_sub = pd.read_parquet(file_path)
    df_sub["timestamp"] = pd.to_datetime(df_sub["timestamp"])

    # Find closest start/end indices
    start_idx = (df_sub["timestamp"] - start_time).abs().argmin()
    end_idx = (df_sub["timestamp"] - end_time).abs().argmin()

    start_point = df_sub.iloc[start_idx]
    end_point = df_sub.iloc[end_idx]

    # start_point = df_sub.iloc[0]
    # end_point = df_sub.iloc[-1]

    # --- Create subplots ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=False)
    fig.suptitle(f"Flight {flight_id} — {df_sub['typecode'].iloc[0]}", fontsize=12, y=0.96)

    # --- Plot 1: Flight path (Lat vs Lon) ---
    for src, sub_src in df_sub.groupby("source"):
        color = "red" if src.lower() == "acars" else "blue"
        ax1.plot(sub_src["longitude"], sub_src["latitude"], color=color, alpha=0.5, linewidth=1.2, label=src.upper())

    # Start (black) and End (magenta)
    ax1.scatter(start_point["longitude"], start_point["latitude"], color="black", s=50, zorder=5, label="Start")
    ax1.scatter(end_point["longitude"], end_point["latitude"], color="#ff00ff", s=50, zorder=5, label="End")

    ax1.set_xlabel("Longitude")
    ax1.set_ylabel("Latitude")
    ax1.set_title("Flight Path (Blue = ADSB, Red = ACARS)")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    # --- Plot 2: Altitude vs Time ---
    for src, sub_src in df_sub.groupby("source"):
        color = "red" if src.lower() == "acars" else "blue"
        ax2.plot(sub_src["timestamp"], sub_src["altitude"], color=color, alpha=0.5, linewidth=1.2, label=src.upper())

    ax2.axvline(start_point["timestamp"], color="black", linestyle="--", label="Start")
    ax2.axvline(end_point["timestamp"], color="#ff00ff", linestyle="--", label="End")

    ax2.set_xlabel("Timestamp (UTC)")
    ax2.set_ylabel("Altitude (ft or m)")
    ax2.set_title("Altitude vs Time")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    # Format timestamps on x-axis
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d\n%H:%M:%S"))
    plt.setp(ax2.get_xticklabels(), rotation=45, ha="right")

    # Add note about timestamp format
    ax2.text(
        0.99, -0.25,
        "Timestamp format: YYYY-MM-DD HH:MM:SS (UTC)",
        transform=ax2.transAxes,
        ha="right", va="center",
        fontsize=9, color="gray"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # Save figure
    plt.savefig(f"figures/{counter:03d}_randsample.png", dpi=150)
    plt.show()

# %%
from typing import Tuple, Optional
from openap.phase import FlightPhase

def count_adsb_acars(df_segment: pd.DataFrame) -> Tuple[int, int]:
    adsb_count = (df_segment['source'].str.upper() == 'ADSB').sum()
    acars_count = (df_segment['source'].str.upper() == 'ACARS').sum()
    return adsb_count, acars_count

def get_aircraft_type(df_segment: pd.DataFrame) -> Optional[str]:
    if "typecode" not in df_segment.columns or df_sub.empty:
        return None

    unique_types = df_segment["typecode"].dropna().unique()

    if len(unique_types) == 0:
        return None  # no valid typecodes
    if len(unique_types) > 1:
        print(f"⚠️ Multiple typecodes found: {unique_types}")
        return None

    return str(unique_types[0])

def get_feature_stats(df_segment: pd.DataFrame, feature_name: str) -> float:
    """
    take the segment and feature name, return mean, stdev, min, and max of the feature
    """

    return df_segment[feature_name].mean(), df_segment[feature_name].std(), df_segment[feature_name].min(), df_segment[feature_name].max()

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
    gs_rate = gs_rate.reindex(df.index)

    return gs_rate

def compute_flight_phase(df):
    """
    How does this handle data with no groundspeed, and VR?
    """
    # Ensure DataFrame is sorted by timestamp
    df = df.sort_values("timestamp").reset_index(drop=True)
    
    # Compute time since start in seconds
    ts = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds()
    alt = df["altitude"].values
    spd = df["groundspeed"].values
    roc = df["vertical_rate"].values

    # Initialize and set up flight phase detector
    fp = FlightPhase()
    fp.set_trajectory(ts, alt, spd, roc)

    # Get phase labels
    labels = fp.phaselabel()

    # Return as pandas Series aligned to df
    return pd.Series(labels, index=df.index, name="phase")

def count_flight_phases(df):
    # Compute phase labels first
    df = df.copy()
    df["phase"] = compute_flight_phase(df)

    # Identify transitions between consecutive phases
    phase_changes = df["phase"].shift(1) != df["phase"]
    segment_ids = phase_changes.cumsum()

    # Count one occurrence per continuous phase segment
    segment_counts = df["phase"].value_counts()

    # Extract counts for each phase of interest
    n_climb = segment_counts.get("CL", 0)
    n_cruise = segment_counts.get("CR", 0)
    n_descent = segment_counts.get("DE", 0)

    return {
        "CL": int(n_climb),
        "CR": int(n_cruise),
        "DE": int(n_descent)
    }

import pandas as pd
from typing import Optional

def get_segment_duration(df: pd.DataFrame) -> Optional[float]:
    if "timestamp" not in df.columns or df.empty:
        return None

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")

    duration = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds()
    return duration if duration >= 0 else None

from joblib import Parallel, delayed
import pandas as pd
import os

sample_rows = df_fuel

# Add new columns to store results
sample_rows["n_adsb"] = 0
sample_rows["n_acars"] = 0

# --- Main execution ---
features = ["groundspeed", "vertical_rate", "altitude", "gs_rate"]
# sample_rows = df_fuel.head(50)
# N = min(20, len(df_fuel))  # adjust as needed
# sample_rows = df_fuel.sample(n=N, random_state=42)

for idx, fuel_row in sample_rows.iterrows():
    if(idx % 1000 == 0):
        print(f"{idx}/{len(sample_rows)}")

    flight_id = fuel_row["flight_id"]
    start_time = fuel_row["start"]
    end_time = fuel_row["end"]

    file_path = os.path.join(FLIGHT_PATH, f"{flight_id}.parquet")
    if not os.path.exists(file_path):
        print(f"⚠️ Missing file for {flight_id}")
        continue

    # --- Read the flight data ---
    df_sub = pd.read_parquet(file_path)
    df_sub["timestamp"] = pd.to_datetime(df_sub["timestamp"])

    # Find closest start/end indices
    start_idx = (df_sub["timestamp"] - start_time).abs().argmin()
    end_idx = (df_sub["timestamp"] - end_time).abs().argmin()

    df_sub["gs_rate"] = compute_groundspeed_rate(df_sub)

    df_sub = df_sub.iloc[start_idx:end_idx + 1].reset_index(drop=True)

    # Keep only data between start and end
    if start_idx > end_idx:
        start_idx, end_idx = end_idx, start_idx  # ensure correct order

    # Count ADSB and ACARS
    n_adsb, n_acars = count_adsb_acars(df_sub)
    phase_counts = count_flight_phases(df_sub)

    # --- Store common values ---
    sample_rows.loc[idx, "n_adsb"] = n_adsb
    sample_rows.loc[idx, "n_acars"] = n_acars
    sample_rows.loc[idx, "ac_type"] = get_aircraft_type(df_sub)
    sample_rows.loc[idx, "duration"] = get_segment_duration(df_sub)
    sample_rows.loc[idx, "n_climb"] = phase_counts['CL']
    sample_rows.loc[idx, "n_cruise"] = phase_counts['CR']
    sample_rows.loc[idx, "n_descent"] = phase_counts['DE']

    # --- Automatically compute and assign stats ---
    for feature in features:
        mean, std, min_val, max_val = get_feature_stats(df_sub, feature)
        sample_rows.loc[idx, f"{feature}_mean"] = mean
        sample_rows.loc[idx, f"{feature}_std"] = std
        sample_rows.loc[idx, f"{feature}_min"] = min_val
        sample_rows.loc[idx, f"{feature}_max"] = max_val

if(len(sample_rows) >= 133984):
    sample_rows.to_parquet('data/fuel_features.parquet')

# %%
df = pd.read_parquet("data/fuel_train.parquet")
df["start"] = pd.to_datetime(df_fuel["start"])
df["end"] = pd.to_datetime(df_fuel["end"])

df["duration"] = (df["end"] - df["start"]).dt.total_seconds()

df["fuel_rate"] = df["fuel_kg"] / df["duration"]

# Example: assume you already have your valid_rates Series
# lower, upper = valid_rates.quantile([0.01, 0.99])

lower, upper = df["fuel_rate"].quantile([0.01, 0.99])

below = (df["fuel_rate"] < lower).sum()
above = (df["fuel_rate"] > upper).sum()

print(f"1st percentile: {lower:.3f}")
print(f"99th percentile: {upper:.3f}")
print(f"Range (1–99%): [{lower:.3f}, {upper:.3f}]")
print(f"Count below lower bound: {below}")
print(f"Count above upper bound: {above}")
print(f"Total outliers (outside 1–99% range): {below + above}, {(below+above)/len(df) * 100}")

df["fuel_rate"][df["fuel_rate"] <= 10].hist(bins=30, edgecolor="black")

plt.title("Distribution of Fuel Rate")
plt.xlabel("Fuel Rate [kg/s]")
plt.ylabel("Frequency")
# plt.xlim(-0.1, 5)
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()

df["duration"][df["fuel_rate"] <= 10].hist(bins=30, edgecolor="black")

plt.title("Distribution of Fuel Rate")
plt.xlabel("Duration [s]")
plt.ylabel("Frequency")
# plt.xlim(-0.1, 5)
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()

# %%
df_sub = df_sub[df_sub["source"] == "adsb"].reset_index(drop=True)
df_sub["phase"] = compute_flight_phase(df_sub)
df_sub = df_sub[df_sub["phase"] != "NA"].reset_index(drop=True)

# --- Prepare data ---
ts = (df_sub["timestamp"] - df_sub["timestamp"].iloc[0]).dt.total_seconds()
alt = df_sub["altitude"].values
labels = df_sub["phase"].values

# --- Plot ---
phase_colors = {
    "CL": "blue",
    "CR": "orange",
    "DE": "green"
}

plt.figure(figsize=(10, 6))

for phase, color in phase_colors.items():
    mask = labels == phase
    plt.plot(ts[mask], alt[mask], color=color, label=phase)

plt.xlabel("Time (seconds)")
plt.ylabel("Altitude (ft)")
plt.title("Flight Altitude vs Time by Phase")
plt.legend(title="Phase")
plt.grid(True)
plt.show()

# %%
# Determine which column has the dominant value for each row
def get_phase(row):
    if row['n_climb'] >= row['n_cruise'] and row['n_climb'] >= row['n_descent']:
        return 'CL'
    elif row['n_cruise'] >= row['n_climb'] and row['n_cruise'] >= row['n_descent']:
        return 'CR'
    else:
        return 'DE'

# Create the new 'phase' column
sample_rows['phase'] = sample_rows.apply(get_phase, axis=1)

sample_rows['fuel_rate'] = sample_rows['fuel_kg']/ sample_rows['duration']

# Define colors for each phase
phase_colors = {'CL': 'blue', 'CR': 'orange', 'DE': 'green'}

# Create subplots
fig, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

# Loop through each phase and its corresponding subplot
for ax, (phase, color) in zip(axes, phase_colors.items()):
    subset = sample_rows[sample_rows['phase'] == phase]
    ax.hist(
        subset['fuel_rate'],
        bins=30,
        range=(0, 5),
        color=color,
        alpha=0.7,
        edgecolor='black'
    )
    ax.set_title(f'Fuel Rate Distribution — {phase}')
    ax.set_xlim(0, 5)
    ax.set_ylabel('Count')
    ax.grid(True, linestyle='--', alpha=0.4)

# Label x-axis only once at the bottom
axes[-1].set_xlabel('Fuel Rate [kg/s]')

# Adjust layout
plt.tight_layout()
plt.show()

for ax, (phase, color) in zip(axes, phase_colors.items()):
    subset = sample_rows[sample_rows['phase'] == phase]

    print(phase, subset['fuel_rate'].mean())