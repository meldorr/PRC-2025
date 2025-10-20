Hello world



- everything is jupyter notebook, so may have issues if run via terminal
- to make a submission file run model_lgbm_rank.py
- to make test/train vizualizaiton run model_lgbm.py
- to generate everything from scratch you need to upload both flights_rank and flights_train folders, then run preproc.py with both rank=True and rank=False one by one. then run make_df.py with rank=True and rank=False. after that you can use model_lgbm.py and model_lgbm_rank.py
- to make a submisison from this location (don't forget to change the version):   
mc cp prc-2025-resourceful-quiver/resourceful-quiver_v1.parquet opensky/prc-2025-resourceful-quiver/


-3d tas tow estim model colums  (RMSE 7600):[["ac", "median_altitude", "distance", "median_groundspeed"]]

-25 feat tow estim model columns (RMSE 3000):[[
    'aircraft_type',   
    'mean_initroc',
    'median_initroc',
    'max_initroc',
    'mean_roc',
    'median_roc',
    'max_roc',
    'mean_pos_climb_vertacc',
    'dur_initclimb',
    'dur_climb',
    'dur_cruise',
    'distance',
    'mean_cruise_altitude',
    'mean_cruise_tas',
    'mean_climb_tas',
    'mean_initclimb_tas',
    'flight_duration', 
    'fuel_spent',
    'min_tow_ch',
    'max_tow_ch',
    'm_tow',
    'adepdespair',
    'time_of_day_arrival',
    'day_of_year'
 ]]
    
    
    ct_features = [
        "adepdespair",
        "aircraft_type",
    ]


    initclimb - part of climb where altitude<10000ft
    climb - full climb
    roc in fpm
    vertacc - vertical_rate.diff()/dt_min
    tas kts

    'aircraft_type',                        ---- A320
    'mean_initroc',
    'median_initroc',
    'max_initroc',
    'mean_roc',
    'median_roc',
    'max_roc',
    'mean_pos_climb_vertacc',               ---- df_climb.query("vertical_acc>0").vertical_acc.mean()
    'dur_initclimb',                        ---- in seconds
    'dur_climb',                            ---- in seconds
    'dur_cruise',                           ---- in seconds
    'distance',                             ---- airdistance in km
    'mean_cruise_altitude',
    'mean_cruise_tas',
    'mean_climb_tas',
    'mean_initclimb_tas',
    'flight_duration',                      ---- in minutes: 350
    'min_tow_ch',                           ---- check ac_tows.csv
    'max_tow_ch',                           ---- check ac_tows.csv
    'm_tow',                                ---- check ac_tows.csv
    'adepdespair',                          ---- LTFMLFPG
    'countrypair', excluded (improves RMSE by 100-150, but not provided in the 2025 challenge data, and I am a bit lazy to search for it)                       ---- TRFR
    'time_of_day_arrival',                  ---- float64, 0-23
    'day_of_year'                           ---- float64, 1-365