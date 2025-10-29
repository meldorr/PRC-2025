import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from utils import rank_traj_dir, rank_fuel_segs_by_id, flight_list_rank, airport_data, train_traj_dir, train_fuel_segs_by_id, flight_list_train


def vis_flight(f_df, fuel_window=None, plot_source=False):
    fid = f_df.flight_id.iloc[0]
    fig = plt.figure(figsize=(18,10))
    fig.suptitle(f'{fid}')
    fig.subplots_adjust(hspace=0.3)
    axs = fig.subplots(2,3)

    for ax in axs.flatten():
        ax.tick_params(axis='x', labelrotation=35)
        if fuel_window is not None:
            for start, end in zip(fuel_window.start, fuel_window.end):
                ax.axvspan(start, end, alpha=0.1, facecolor='y', ec='g', lw=.5, ls='--')

    axs[0,0].set_title('altitude')
    axs[0,1].set_title('latitude')
    axs[0,2].set_title('longitude')
    axs[1,0].set_title('vertical_rate')
    axs[1,1].set_title('groundspeed')
    axs[1,2].set_title('track')

    if plot_source:
        axs[0,0].scatter(f_df.timestamp[f_df.source=='adsb'], f_df.altitude[f_df.source=='adsb'], s=0.5, alpha=0.5)
        axs[0,0].scatter(f_df.timestamp[f_df.source=='acars'], f_df.altitude[f_df.source=='acars'], s=5, color='r')
        
        axs[0,1].scatter(f_df.timestamp[f_df.source=='adsb'], f_df.latitude[f_df.source=='adsb'], s=0.5, alpha=0.5)
        axs[0,1].scatter(f_df.timestamp[f_df.source=='acars'], f_df.latitude[f_df.source=='acars'], s=5, color='r')

        
        axs[0,2].scatter(f_df.timestamp[f_df.source=='adsb'], f_df.longitude[f_df.source=='adsb'], s=0.5, alpha=0.5)
        axs[0,2].scatter(f_df.timestamp[f_df.source=='acars'], f_df.longitude[f_df.source=='acars'], s=5, color='r')

        axs[1,0].scatter(f_df.timestamp[f_df.source=='adsb'], f_df.vertical_rate[f_df.source=='adsb'], s=0.5, alpha=0.5)
        axs[1,0].scatter(f_df.timestamp[f_df.source=='acars'], f_df.vertical_rate[f_df.source=='acars'], s=5, color='r')

        axs[1,1].scatter(f_df.timestamp[f_df.source=='adsb'], f_df.groundspeed[f_df.source=='adsb'], s=0.5, alpha=0.5)
        axs[1,1].scatter(f_df.timestamp[f_df.source=='acars'], f_df.groundspeed[f_df.source=='acars'], s=5, color='r')
        
        axs[1,2].scatter(f_df.timestamp[f_df.source=='adsb'], f_df.track[f_df.source=='adsb'], s=0.5, alpha=0.5)
        axs[1,2].scatter(f_df.timestamp[f_df.source=='acars'], f_df.track[f_df.source=='acars'], s=5, color='r')
    else:
        axs[0,0].scatter(f_df.timestamp, f_df.altitude, s=0.5, alpha=0.5)
        axs[0,1].scatter(f_df.timestamp, f_df.latitude, s=0.5, alpha=0.5)
        axs[0,2].scatter(f_df.timestamp, f_df.longitude, s=0.5, alpha=0.5)
        axs[1,0].scatter(f_df.timestamp, f_df.vertical_rate, s=0.5, alpha=0.5)
        axs[1,1].scatter(f_df.timestamp, f_df.groundspeed, s=0.5, alpha=0.5)
        axs[1,2].scatter(f_df.timestamp, f_df.track, s=0.5, alpha=0.5)
    return fig, axs

def vis_rank_flight(f, include_airport=True, plot_source=True):
    if type(f) is str:
        fid = f
        f_df = pd.read_parquet(rank_traj_dir / (fid + ".parquet"))
    elif type(f) is pd.DataFrame:
        fid = f.flight_id.iloc[0]
        f_df = f

    window = rank_fuel_segs_by_id[fid]
    fig, axs = vis_flight(f_df, window, plot_source=plot_source)
   
    if include_airport:
        f_info = flight_list_rank[flight_list_rank.flight_id==fid]
        apt_o = airport_data[airport_data.icao==f_info.origin_icao.iloc[0]]
        apt_d = airport_data[airport_data.icao==f_info.destination_icao.iloc[0]]
        t_takeoff = f_info.takeoff
        t_landing = f_info.landed
        axs[0,0].scatter(t_takeoff, apt_o.elevation, color='limegreen', marker='^')
        axs[0,0].scatter(t_landing, apt_d.elevation, color='limegreen', marker='v')
        axs[0,1].scatter(t_takeoff, apt_o.latitude, color='limegreen', marker='^')
        axs[0,1].scatter(t_landing, apt_d.latitude, color='limegreen', marker='v')
        axs[0,2].scatter(t_takeoff, apt_o.longitude, color='limegreen', marker='^')
        axs[0,2].scatter(t_landing, apt_d.longitude, color='limegreen', marker='v')
    return fig, axs

# widgets.interact(lambda x: vis_rank_flight(dups_rank_fid[x]), x=widgets.IntSlider(min=0, max=len(dups_rank_fid)-1, step=1, value=0))
def vis_train_flight(f, include_airport=True, plot_source=True):
    if type(f) is str:
        fid = f
        f_df = pd.read_parquet(train_traj_dir / (fid + ".parquet"))
    elif type(f) is pd.DataFrame:
        fid = f.flight_id.iloc[0]
        f_df = f

    window = train_fuel_segs_by_id[fid]   
    fig, axs = vis_flight(f_df, window, plot_source=plot_source)
    
    if include_airport:
        f_info = flight_list_train[flight_list_train.flight_id==fid]
        apt_o = airport_data[airport_data.icao==f_info.origin_icao.iloc[0]]
        apt_d = airport_data[airport_data.icao==f_info.destination_icao.iloc[0]]
        t_takeoff = f_info.takeoff
        t_landing = f_info.landed
        axs[0,0].scatter(t_takeoff, apt_o.elevation, color='limegreen', marker='^')
        axs[0,0].scatter(t_landing, apt_d.elevation, color='limegreen', marker='v')
        axs[0,1].scatter(t_takeoff, apt_o.latitude, color='limegreen', marker='^')
        axs[0,1].scatter(t_landing, apt_d.latitude, color='limegreen', marker='v')
        axs[0,2].scatter(t_takeoff, apt_o.longitude, color='limegreen', marker='^')
        axs[0,2].scatter(t_landing, apt_d.longitude, color='limegreen', marker='v')
    return fig, axs
# widgets.interact(lambda x: vis_train_flight(dups_train_fid[x]), x=widgets.IntSlider(min=0, max=len(dups_train_fid)-1, step=1, value=0))