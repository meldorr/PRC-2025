import pandas as pd
from traffic.core import Traffic
from typing import Dict

class FlightDataProcessor:
    def __init__(self, flight_repo: str):
        self.flight_df = pd.read_parquet(flight_repo)
        self.traffic = Traffic.from_file(flight_repo)

        self.flight_id = self.flight_df['flight_id'].unique()
        if len(self.flight_id) != 1:
            raise ValueError("DataFrame must contain data for exactly one flight_id.")
        self.flight_id = self.flight_id[0]

        self.processed_df = self.flight_df.copy()

    def get_missing_data_summary(self) -> pd.DataFrame:
        missing_info = {col: self.flight_df[col].isna().sum() for col in self.flight_df.columns}
        return pd.DataFrame(missing_info, index=[0])
    
    def is_timestamp_monotonic(self) -> bool:
        return self.flight_df['timestamp'].is_monotonic_increasing

    def retrieve_flight_info(self, data_dir = "data/flightlist_train.parquet", airport_info = "data/apt.parquet") -> dict:
        flightlist_train = pd.read_parquet(data_dir)
        flight_info = flightlist_train[flightlist_train.flight_id == self.flight_id].to_dict(orient="records")[0]
        apt_train = pd.read_parquet(airport_info)
        takeoff_apt = flight_info['destination_icao']
        takeoff_apt_info = apt_train[apt_train.icao == takeoff_apt].to_dict(orient="records")[0]
        landing_apt = flight_info['origin_icao']
        landing_apt_info = apt_train[apt_train.icao == landing_apt].to_dict(orient="records")[0]
        flight_info["takeoff_apt_info"] = takeoff_apt_info
        flight_info["landing_apt_info"] = landing_apt_info
        return flight_info

    def is_time_between_landing_and_takeoff(self, data_dir = "data/flightlist_train.parquet") -> bool:
        retrieved_flight_info = self.retrieve_flight_info(data_dir)
        takeoff_time = retrieved_flight_info['takeoff']
        landing_time = retrieved_flight_info['landed']
        min_timestamp = self.flight_df['timestamp'].min()
        max_timestamp = self.flight_df['timestamp'].max()
        return min_timestamp >= takeoff_time and max_timestamp <= landing_time

    def fill_altitude(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass

    def fill_longitude(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass

    def fill_latitude(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass   

    def fill_track(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass

    def fill_mach(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass

    def fill_groundspeed(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass

    def fill_vertical_rate(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass   

    def fill_cas(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass

    def fill_tas(self) -> pd.DataFrame:
        # return DataFrame with filled values values in self.processed_df
        pass

    def sample_data(self, processed = True) -> pd.DataFrame:
        if processed:
            #use self.processed_df
            pass
        else:
            #use self.flight_df
            pass
        # return DataFrame with resampled data in self.processed_df
        pass

    def check_altitude_af_vertical_rate(self) -> pd.DataFrame:
        # return DataFrame with boolean values indicating inconsistencies between altitude and vertical_rate
        pass

    def check_long_lat_af_groundspeed_track(self) -> pd.DataFrame:
        # return DataFrame with boolean values indicating inconsistencies between longitude, latitude and groundspeed
        pass



class FlightSegment():
    def __init__(self, fuel_consumed_reading: Dict, flight_folder: str = "data/flight_train/"):
        self.fuel_consumed_reading = fuel_consumed_reading
        self.start_time = pd.to_datetime(fuel_consumed_reading['start'])
        self.end_time = pd.to_datetime(fuel_consumed_reading['end'])
        # self.fuel_consumed = fuel_consumed_reading['fuel_kg']
        self.duration = (self.end_time - self.start_time).total_seconds()
        # self.average_fuel_flow = self.fuel_consumed / self.duration if self.duration > 0 else 0
        self.flight = FlightDataProcessor(f"{flight_folder}{fuel_consumed_reading['flight_id']}.parquet")
        self.fuel_consumed = None
        self.airport_info = None
        self.distance_flown_before = None
        self.distance_flown_after = None
        self.processed_segment_df = None
        self.absolute_altitude_gain = None
        self.absolute_altitude_loss = None

    def check_data_completeness(self) -> pd.DataFrame:
        # return DataFrame with missing data summary for the flight segment
        pass

    def extract_segment_data(self, processed: bool = True) -> pd.DataFrame:
        if processed:
            # use self.flight.processed_df
            pass
        else:
            # use self.flight.flight_df
            pass
        # return DataFrame with data for the flight segment
        pass