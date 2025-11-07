# %%
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

import utils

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
        flight = pd.read_parquet(utils.data_dir / f"flights_rank_preproc_v0/{fid}.parquet").sort_values(
            by="timestamp"
        )
        flight["timestamp"] = flight["timestamp"].dt.tz_localize(tz="UTC")
    else:
        flight = pd.read_parquet(utils.data_dir / f"flights_train_preproc_v0/{fid}.parquet").sort_values(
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
        idx_airdist = (
            flight1.airdist.max() - flight1.airdist.min()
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
                    "mach": np.nan,
                    "TAS": np.nan,
                    "CAS": np.nan,
                    "phase": np.nan,
                    "compute_gs": np.nan,
                    "compute_track": np.nan,
                    "ff_kgs_est": np.nan,
                    "mass_est": np.nan,
                    "idx_dist": np.nan,
                    "groundspeed_std": np.nan,
                    "vertical_rate_std": np.nan,
                    "mach_std": np.nan,
                    "TAS_std": np.nan,
                    "CAS_std": np.nan,
                    "ff_kgs_est_std": np.nan,
                    "mass_est_std": np.nan,
                    "groundspeed_min": np.nan,
                    "vertical_rate_min": np.nan,
                    "mach_min": np.nan,
                    "TAS_min": np.nan,
                    "CAS_min": np.nan,
                    "ff_kgs_est_min": np.nan,
                    "mass_est_min": np.nan,
                    "groundspeed_max": np.nan,
                    "vertical_rate_max": np.nan,
                    "mach_max": np.nan,
                    "TAS_max": np.nan,
                    "CAS_max": np.nan,
                    "ff_kgs_est_max": np.nan,
                    "mass_est_max": np.nan,
                    "groundspeed_median": np.nan,
                    "vertical_rate_median": np.nan,
                    "mach_median": np.nan,
                    "TAS_median": np.nan,
                    "CAS_median": np.nan,
                    "ff_kgs_est_median": np.nan,
                    "mass_est_median": np.nan,
                    "idx_airdist": np.nan,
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
                    "mach": flight1.mach.mean(),
                    "TAS": flight1.TAS.mean(),
                    "CAS": flight1.CAS.mean(),
                    "phase": flight1.phase.values[0],
                    "compute_gs": flight1.groundspeed.mean(),
                    "compute_track": flight1.track.mean(),
                    "ff_kgs_est": flight1.ff_kgs_est.mean(),
                    "mass_est": flight1.mass_est.mean(),
                    "idx_dist": idx_dist,
                    "groundspeed_std": flight1.groundspeed.std(),
                    "vertical_rate_std": flight1.vertical_rate.std(),
                    "mach_std": flight1.mach.std(),
                    "TAS_std": flight1.TAS.std(),
                    "CAS_std": flight1.CAS.std(),
                    "ff_kgs_est_std": flight1.ff_kgs_est.std(),
                    "mass_est_std": flight1.mass_est.std(),
                    "groundspeed_min": flight1.groundspeed.min(),
                    "vertical_rate_min": flight1.vertical_rate.min(),
                    "mach_min": flight1.mach.min(),
                    "TAS_min": flight1.TAS.min(),
                    "CAS_min": flight1.CAS.min(),
                    "ff_kgs_est_min": flight1.ff_kgs_est.min(),
                    "mass_est_min": flight1.mass_est.min(),
                    "groundspeed_max": flight1.groundspeed.max(),
                    "vertical_rate_max": flight1.vertical_rate.max(),
                    "mach_max": flight1.mach.max(),
                    "TAS_max": flight1.TAS.max(),
                    "CAS_max": flight1.CAS.max(),
                    "ff_kgs_est_max": flight1.ff_kgs_est.max(),
                    "mass_est_max": flight1.mass_est.max(),
                    "groundspeed_median": flight1.groundspeed.median(),
                    "vertical_rate_median": flight1.vertical_rate.median(),
                    "mach_median": flight1.mach.median(),
                    "TAS_median": flight1.TAS.median(),
                    "CAS_median": flight1.CAS.median(),
                    "ff_kgs_est_median": flight1.ff_kgs_est.median(),
                    "mass_est_median": flight1.mass_est.median(),
                    "idx_airdist": idx_airdist,
                }
            )

    return results


def main(args):
    if args.rank:
        proc_dir = utils.data_dir / 'flights_rank_preproc_v0'
        fids = [f.stem for f in proc_dir.glob("*.parquet")]
        fuel = pd.read_parquet(utils.data_dir / "fuel_rank_updated.parquet")
        out_file = utils.lgbm_data_dir / "newprc_fuel_rank.parquet"

        all_results = []
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = {executor.submit(process_fid, fid, fuel, True): fid for fid in fids}
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="Processing flights"
            ):
                try:
                    all_results.extend(future.result())
                except Exception as e:
                    print(f"processing {futures[future]}: {e}")

        pd.DataFrame(all_results).to_parquet(out_file)
    
    if args.train:
        proc_dir = utils.data_dir / 'flights_train_preproc_v0'
        fids = [f.stem for f in proc_dir.glob("*.parquet")]
        fuel = pd.read_parquet(utils.data_dir / "fuel_train_updated.parquet")
        out_file = utils.lgbm_data_dir / "newprc7_fuel_train.parquet"

        all_results = []
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = {executor.submit(process_fid, fid, fuel, False): fid for fid in fids}
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="Processing flights"
            ):
                try:
                    all_results.extend(future.result())
                except Exception as e:
                    print(f"processing {futures[future]}: {e}")

        pd.DataFrame(all_results).to_parquet(out_file)


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--rank', action='store_true')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('-j', '--jobs', type=int, default=8)
    main(parser.parse_args())