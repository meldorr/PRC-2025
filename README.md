# resqu
Team Resourceful-Quiver

### install
`pip install -e .`
or 
`uv pip install -e .`

### cli
preprocessing
`resqu-preproc --help`

training
TODO

### folder structure
q

### tips
`resqu.data` should have all the directories and metadata loaded
all path to directories are `pathlib.Path`, which should make globing and getting specific file ergonomic
This I suspects would be the most useful module for other tasks
Also have methods for getting the raw flight, flight_list, and fuel data by `flight_id`
Also have a `FlightSet` enum to specify the dataset `TRAIN`, `RANK`, or `FINAL`
Example
```
from resqu import data
from resqu.data import FlightSet

fuel_train_data = data.fuel_train_data # getting the fuel_train.parquet
flight_list_train = data.flight_list_train # getting the flightlist_train.parquet

fid = 'prc770822360'
df = data.get_raw_df(fid) # automatically infer the FlightSet
df = data.get_raw_df(fid, FlightSet.TRAIN) # does the same thing

# you can also pass in the FlightSet to be explicit
flight_info = data.get_flight_info(fid) # returns the row in flight list corresponds to the flight_id
fuel_data = data.get_fuel_info(fid) # grabs the rows in fuel data corresponds to the flight_id
```
For `glob` with `pathlib`
```
preproc_dir = data.data_dir / "flights_train_preproc"

file_names = [f for f in preproc_dir.glob("*.parquet")] # this should give you all the file names as a list, you can index or iterate this later to grab specific fill for post processing
```