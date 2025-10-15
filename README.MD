Hello world



- everything is jupyter notebook, so may have issues if run via terminal
- to make a submission file run model_lgbm_rank.py
- to make test/train vizualizaiton run model_lgbm.py
- to generate everything from scratch you need to upload both flights_rank and flights_train folders, then run preproc.py with both rank=True and rank=False one by one. then run make_df.py with rank=True and rank=False. after that you can use model_lgbm.py and model_lgbm_rank.py
- to make a submisison from this location (don't forget to change the version):   
mc cp prc-2025-resourceful-quiver/resourceful-quiver_v1.parquet opensky/prc-2025-resourceful-quiver/


-tow estim model colums:[["ac", "median_altitude", "distance", "median_groundspeed"]]