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

from second import second
from third import third


def proc_train(batchsize=100, num_thread=6, flight_list=None):
   
    total = len(flight_list)
    num_loops = np.ceil(total / batchsize).astype(int)
    for i in tqdm(range(num_loops), f'processing rank data, total: {total}'):
        start = i * batchsize
        end = (i + 1) * batchsize if i != num_loops - 1 else total
        
        fid_batch = flight_list[start: end]
        t = Traffic(pd.concat([pd.read_parquet(os.path.join("flights_train_first", flight_train_dir)) for flight_train_dir in fid_batch]))
        t = (
            t
            .pipe(second)
            .eval(num_thread, f"processing from {start} to {end}")
        )

def proc_train2(batchsize=150, num_thread=8, flight_list=None):
   
    total = len(flight_list)
    num_loops = np.ceil(total / batchsize).astype(int)
    for i in tqdm(range(num_loops), f'processing rank data, total: {total}'):
        start = i * batchsize
        end = (i + 1) * batchsize if i != num_loops - 1 else total
        
        fid_batch = flight_list[start: end]
        t = Traffic(pd.concat([pd.read_parquet(os.path.join("flights_train_first", flight_train_dir)) for flight_train_dir in fid_batch]))
        t = (
            t
            .pipe(third)
            .eval(num_thread, f"processing from {start} to {end}")
        )


if __name__ == "__main__":
    flight_list = os.listdir("flights_train_second")
    proc_train2(flight_list=flight_list)