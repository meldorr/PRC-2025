# %%
from traffic.core import Traffic, Flight
import pandas as pd
import glob
import matplotlib.pyplot as plt
import openap
import numpy as np
from openap import Thrust, FuelFlow
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

root_dir = Path().resolve()


# %%
#
# Uncomment and run if "fuel_rank_submission.parquet" or "flightlist_train.parquet" modified

# rank = False
# rank = True


# if rank:
#     files = glob.glob("flights_rank/*.parquet")
#     fuel = pd.read_parquet("fuel_rank_submission.parquet")
#     flist = pd.read_parquet("flightlist_rank.parquet")
#     apt = pd.read_parquet("apt.parquet")
#     fids = [f.split("/")[1].split(".")[0] for f in files]
#     fuel = fuel.assign(
#         deltat=lambda x: (x["end"] - x["start"]).dt.total_seconds(),
#         ff_kgs=lambda x: x["fuel_kg"] / x["deltat"],
#     )
#     fuel["start"] = fuel.start.dt.tz_localize(tz="UTC")
#     fuel["end"] = fuel.end.dt.tz_localize(tz="UTC")
#     fuel.to_parquet("fuel_rank_updated.parquet")
# else:
#     files = glob.glob("flights_train/*.parquet")
#     fuel = pd.read_parquet("fuel_train.parquet")
#     flist = pd.read_parquet("flightlist_train.parquet")
#     apt = pd.read_parquet("apt.parquet")
#     fids = [f.split("/")[1].split(".")[0] for f in files]
#     fuel = fuel.query("flight_id in @fids").assign(
#         deltat=lambda x: (x["end"] - x["start"]).dt.total_seconds(),
#         ff_kgs=lambda x: x["fuel_kg"] / x["deltat"],
#     )
#     fuel.to_parquet("fuel_train_updated.parquet")
# %%


def process_fid(fid, fuel, rank):
    results = []
    if rank:
        flight = pd.read_parquet(f"flights_rank_updated/{fid}.parquet").sort_values(
            by="timestamp"
        )
        flight["timestamp"] = flight["timestamp"].dt.tz_localize(tz="UTC")
    else:
        flight = pd.read_parquet(f"flights_train_updated/{fid}.parquet").sort_values(
            by="timestamp"
        )

    flight_dist = flight.distance_km.max()
    fid_fuel = fuel.query("flight_id==@fid").sort_values(by="start")

    # if rank:
    #     # fid_fuel["start"] = fid_fuel.start.dt.tz_convert(tz="UTC")
    #     # fid_fuel["end"] = fid_fuel.end.dt.tz_convert(tz="UTC")
    #     fid_fuel["start"] = fid_fuel.start.dt.tz_localize(tz="UTC")
    #     fid_fuel["end"] = fid_fuel.end.dt.tz_localize(tz="UTC")

    for idx in fid_fuel.idx.values:
        start = fid_fuel.start.loc[idx]
        end = fid_fuel.end.loc[idx]

        flight1 = flight[(flight.timestamp > start) & (flight.timestamp < end)]
        idx_dist = (
            flight1.distance_km.max() - flight1.distance_km.min()
            if len(flight1)
            else np.nan
        )

        base_dict = {
            "idx": idx,
            "fid": fid,
            "start": start,
            "end": end,
            "fuel_kg": fid_fuel.fuel_kg.loc[idx],
            "typecode": flight.typecode.values[0],
            "source": flight.source.values[0],
            "full_flight_dist_": flight_dist,
            "tow_est_kg": (
                flight.tow_est_kg.values[0] if not rank else flight.tow_est_kg.mean()
            ),
        }

        if len(flight1) < 1:
            results.append(
                {
                    **base_dict,
                    "latitude": np.nan,
                    "longitude": np.nan,
                    "altitude": np.nan,
                    "groundspeed": np.nan,
                    "track": np.nan,
                    "vertical_rate_mean": np.nan,
                    "vertical_rate_max": np.nan,
                    "vertical_rate_min": np.nan,
                    "mach": np.nan,
                    "TAS": np.nan,
                    "CAS": np.nan,
                    "phase": np.nan,
                    "compute_gs": np.nan,
                    "compute_track": np.nan,
                    "ff_kgs_est": np.nan,
                    "mass_est": np.nan,
                    "idx_dist": np.nan,
                }
            )
        else:
            results.append(
                {
                    **base_dict,
                    "latitude": flight1.latitude.mean(),
                    "longitude": flight1.longitude.mean(),
                    "altitude": flight1.altitude.mean(),
                    "groundspeed": flight1.groundspeed.mean(),
                    "track": flight1.track.mean(),
                    "vertical_rate_mean": flight1.vertical_rate.mean(),
                    "vertical_rate_max": flight1.vertical_rate.max(),
                    "vertical_rate_min": flight1.vertical_rate.min(),
                    "mach": flight1.mach.mean(),
                    "TAS": flight1.TAS.mean(),
                    "CAS": flight1.CAS.mean(),
                    "phase": flight1.phase.values[0],
                    "compute_gs": flight1.groundspeed.mean(),
                    "compute_track": flight1.track.mean(),
                    "ff_kgs_est": flight1.ff_kgs_est.mean(),
                    "mass_est": flight1.mass_est.mean(),
                    "idx_dist": idx_dist,
                }
            )

    return results


def main(rank=True, n_jobs=8):
    if rank:
        fuel = pd.read_parquet("fuel_rank_updated.parquet")
        files = glob.glob("flights_rank_updated/*.parquet")
        out_file = "newprc_fuel_rank.parquet"
    else:
        fuel = pd.read_parquet("fuel_train_updated.parquet")
        files = glob.glob("flights_train_updated/prc7*.parquet")
        out_file = "newprc7_fuel_train.parquet"

    fids = [f.split("/")[-1].split(".")[0] for f in files]

    all_results = []
    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        futures = {executor.submit(process_fid, fid, fuel, rank): fid for fid in fids}
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Processing flights"
        ):
            try:
                all_results.extend(future.result())
            except Exception as e:
                print(f"processing {futures[future]}: {e}")

    pd.DataFrame(all_results).to_parquet(out_file)


if __name__ == "__main__":
    main(rank=True, n_jobs=8)

# %%
# %%
