import pandas as pd
import numpy as np

from tqdm.contrib.concurrent import process_map
from tqdm import tqdm

from . import data
from .data import FlightSet
from .preprocessor import FlightProc
from pathlib import Path

from concurrent.futures import ProcessPoolExecutor, as_completed
import functools


def process_flight_raw(
    fid: str,
    in_dir: Path,
    out_dir: Path,
    flight_set: FlightSet | None = None,
):
    """
    Args:
        fid: flight id
        in_dir: where preprocessed flights are stored
        out_dir: where postprocessed dfs will be stored
        fuel_df: fuel data corresponding to the flight id
        flight_set: FlightSet.TRAIN|RANK|FINAL

    """
    out_dir.mkdir(exist_ok=True)

    flight_df = pd.read_parquet(in_dir / f"{fid}.parquet")
    fuel_df = data.get_fuel_id(fid, flight_set)
    results = []
    # flight_dist = flight_df.distance_km.max()
    for idx, row in fuel_df.iterrows():
        start = row.start
        end = row.end

        seg = flight_df[(flight_df.timestamp >= start) & (flight_df.timestamp <= end)]
        results.append(seg.merge(pd.DataFrame([row]), on="flight_id", how="left"))
    pd.concat(results).to_parquet(out_dir / f"{fid}.parquet")
    return


def process_flight_agg(fid: str, in_dir: Path, flight_set: FlightSet | None = None):
    """
    Aggregated data of a trajectory segment in the fuel window
    Args:
        fid: flight id
        in_dir: where preprocessed flights are stored
    """

    # if flight_set == FlightSet.FINAL:
    #     preproc_dir= ind
    # elif flight_set == FlightSet.RANK:
    #     preproc_dir = data.data_dir / "flights_rank_preproc"
    # elif flight_set == FlightSet.TRAIN:
    #     preproc_dir = data.data_dir / "flights_train_preproc"

    flight_df = pd.read_parquet(in_dir / f"{fid}.parquet")
    results = []
    flight_dist = flight_df.distance_km.max()
    fuel_df = data.get_fuel_id(fid, flight_set)
    for idx, row in fuel_df.iterrows():
        start = row.start
        end = row.end

        seg = flight_df[(flight_df.timestamp >= start) & (flight_df.timestamp <= end)]
        idx_dist = seg.distance_km.max() - seg.distance_km.min() if len(seg) else np.nan
        # idx_airdist = seg.airdist.max() - seg.airdist.min() if len(seg) else np.nan

        base_dict = {
            "idx": idx,
            "flight_id": fid,
            "start": start,
            "end": end,
            "fuel_kg": row.fuel_kg,
            "typecode": flight_df.typecode.values[0],
            "source": flight_df.source.values[0],
            "full_flight_dist_": flight_dist,
            "tow_est_kg": flight_df.tow_est_kg.values[0],
            # (
            #     flight_df.tow_est_kg.values[0] if not rank else flight.tow_est_kg.mean()
            # ),
        }

        if len(seg) < 1:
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
                    # "idx_airdist": np.nan,
                }
            )
        else:
            results.append(
                {
                    **base_dict,
                    "latitude": seg.latitude.mean(),
                    "longitude": seg.longitude.mean(),
                    "altitude": seg.altitude.mean(),
                    "groundspeed": seg.groundspeed.mean(),
                    "track": seg.track.mean(),
                    "vertical_rate_mean": seg.vertical_rate.mean(),
                    "mach": seg.mach.mean(),
                    "TAS": seg.TAS.mean(),
                    "CAS": seg.CAS.mean(),
                    "phase": seg.phase.values[0],
                    "compute_gs": seg.groundspeed.mean(),
                    "compute_track": seg.track.mean(),
                    "ff_kgs_est": seg.ff_kgs_est.mean(),
                    "mass_est": seg.mass_est.mean(),
                    "idx_dist": idx_dist,
                    "groundspeed_std": seg.groundspeed.std(),
                    "vertical_rate_std": seg.vertical_rate.std(),
                    "mach_std": seg.mach.std(),
                    "TAS_std": seg.TAS.std(),
                    "CAS_std": seg.CAS.std(),
                    "ff_kgs_est_std": seg.ff_kgs_est.std(),
                    "mass_est_std": seg.mass_est.std(),
                    "groundspeed_min": seg.groundspeed.min(),
                    "vertical_rate_min": seg.vertical_rate.min(),
                    "mach_min": seg.mach.min(),
                    "TAS_min": seg.TAS.min(),
                    "CAS_min": seg.CAS.min(),
                    "ff_kgs_est_min": seg.ff_kgs_est.min(),
                    "mass_est_min": seg.mass_est.min(),
                    "groundspeed_max": seg.groundspeed.max(),
                    "vertical_rate_max": seg.vertical_rate.max(),
                    "mach_max": seg.mach.max(),
                    "TAS_max": seg.TAS.max(),
                    "CAS_max": seg.CAS.max(),
                    "ff_kgs_est_max": seg.ff_kgs_est.max(),
                    "mass_est_max": seg.mass_est.max(),
                    "groundspeed_median": seg.groundspeed.median(),
                    "vertical_rate_median": seg.vertical_rate.median(),
                    "mach_median": seg.mach.median(),
                    "TAS_median": seg.TAS.median(),
                    "CAS_median": seg.CAS.median(),
                    "ff_kgs_est_median": seg.ff_kgs_est.median(),
                    "mass_est_median": seg.mass_est.median(),
                    # "idx_airdist": idx_airdist,
                }
            )

    return pd.DataFrame(results)


def process_flight_agg_simple(
    fid: str, in_dir: Path, flight_set: FlightSet | None = None
):
    """
    Aggregated data of a segment in the fuel window, simple version
    """
    flight_df = pd.read_parquet(in_dir / f"{fid}.parquet")
    fuel_df = data.get_fuel_id(fid, flight_set)
    results = []
    # flight_dist = flight_df.distance_km.max()

    for idx, row in fuel_df.iterrows():
        start = row.start
        end = row.end

        seg = flight_df[(flight_df.timestamp >= start) & (flight_df.timestamp <= end)]
        # idx_dist = seg.distance_km.max() - seg.distance_km.min() if len(seg) else np.nan
        # idx_airdist = seg.airdist.max() - seg.airdist.min() if len(seg) else np.nan

        base_dict = {
            "idx": idx,
            "flight_id": fid,
            "start": start,
            "end": end,
            "fuel_kg": row.fuel_kg,
            "typecode": flight_df.typecode.values[0],
            "source": flight_df.source.values[0],
        }
        if len(seg) == 0:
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
                    "groundspeed_std": np.nan,
                    "vertical_rate_std": np.nan,
                    "mach_std": np.nan,
                    "TAS_std": np.nan,
                    "CAS_std": np.nan,
                    "mass_est_std": np.nan,
                    "groundspeed_min": np.nan,
                    "vertical_rate_min": np.nan,
                    "mach_min": np.nan,
                    "TAS_min": np.nan,
                    "CAS_min": np.nan,
                    "mass_est_min": np.nan,
                    "groundspeed_max": np.nan,
                    "vertical_rate_max": np.nan,
                    "mach_max": np.nan,
                    "TAS_max": np.nan,
                    "CAS_max": np.nan,
                    "mass_est_max": np.nan,
                    "groundspeed_median": np.nan,
                    "vertical_rate_median": np.nan,
                    "mach_median": np.nan,
                    "TAS_median": np.nan,
                    "CAS_median": np.nan,
                }
            )
        else:
            results.append(
                {
                    **base_dict,
                    "latitude": seg.latitude.mean(),
                    "longitude": seg.longitude.mean(),
                    "altitude": seg.altitude.mean(),
                    "groundspeed": seg.groundspeed.mean(),
                    "track": seg.track.mean(),
                    "vertical_rate_mean": seg.vertical_rate.mean(),
                    "mach": seg.mach.mean(),
                    "TAS": seg.TAS.mean(),
                    "CAS": seg.CAS.mean(),
                    "phase": seg.phase.values[0],
                    "groundspeed_std": seg.groundspeed.std(),
                    "vertical_rate_std": seg.vertical_rate.std(),
                    "mach_std": seg.mach.std(),
                    "TAS_std": seg.TAS.std(),
                    "CAS_std": seg.CAS.std(),
                    "groundspeed_min": seg.groundspeed.min(),
                    "vertical_rate_min": seg.vertical_rate.min(),
                    "mach_min": seg.mach.min(),
                    "TAS_min": seg.TAS.min(),
                    "CAS_min": seg.CAS.min(),
                    "groundspeed_max": seg.groundspeed.max(),
                    "vertical_rate_max": seg.vertical_rate.max(),
                    "mach_max": seg.mach.max(),
                    "TAS_max": seg.TAS.max(),
                    "CAS_max": seg.CAS.max(),
                    "groundspeed_median": seg.groundspeed.median(),
                    "vertical_rate_median": seg.vertical_rate.median(),
                    "mach_median": seg.mach.median(),
                    "TAS_median": seg.TAS.median(),
                    "CAS_median": seg.CAS.median(),
                }
            )
        return results


def infer_from_dir(dir: Path):
    name = dir.name.lower()
    if "train" in name:
        flight_set = FlightSet.TRAIN
    elif "rank" in name:
        flight_set = FlightSet.RANK
    elif "final" in name:
        flight_set = FlightSet.FINAL
    else:
        print("no flight set specified and cannot be inferred from the directory")
        return None

    return flight_set


def run_proc(
    process_func,
    in_dir: Path,
    flight_set: FlightSet | None = None,
    max_workers: int | None = None,
    **kwargs,
):
    """
    Use processpool executer to run your process_func that makes a dataset
    by default in_dir will be mapped to process_func using functools.partial
    additional static argument of process_func can be provided as kwargs and will be mapped
    Args:
        process_func: processing function to be submitted to the processpool, by default it should have the signature
                        ( in_dir, fid, fuel_df)
                        fid: flight_id
                        in_dir: directory of the processed flights
        in_dir: input directory to the process_func, where the preprocessed flights sit
        flight_set: TRAIN | RANK | FINAL
        max_workers: Use all cores by default, or specify an integer
        **kwargs: static inputs to be mapped to process_func
    Return:
        all_results: list of results from process_func
    """
    if not in_dir.exists():
        print("no input directory found")
        return None
    if flight_set is None:
        # infer flight_set from in_dir
        flight_set = infer_from_dir(in_dir)

    fids = [f.stem for f in in_dir.glob("*.parquet")]

    func = functools.partial(process_func, in_dir=in_dir, **kwargs)
    all_results = []
    with ProcessPoolExecutor(max_workers=max_workers) as exe:
        futures = {exe.submit(func, fid=fid): fid for fid in fids}
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Processing flights"
        ):
            try:
                all_results.append(future.result())
            except Exception as e:
                print(f"Error processing {futures[future]}: {e}")

    return all_results


def make_lgbm_dataset(
    in_dir: Path, out_dir: Path | None = None, flight_set: FlightSet | None = None
):
    results = run_proc(
        process_func=process_flight_agg, in_dir=in_dir, flight_set=flight_set
    )
    df = pd.concat(results).sort_values(by="idx").reset_index(drop=True)
    if out_dir is not None:
        out_dir.mkdir(exist_ok=True)
        file_name = f"df_lgbm_{flight_set.name.lower()}.parquet"
        df.to_parquet(out_dir / file_name)
    return df


def make_raw_dataset(in_dir: Path, out_dir: Path, flight_set: FlightSet | None = None):
    run_proc(
        process_func=process_flight_raw,
        in_dir=in_dir,
        out_dir=out_dir,
    )
