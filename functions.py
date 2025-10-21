import pandas as pd
import numpy as np
from geo import qdrdist_matrix
import openap

"""
This file contains the following functions:
- aerodynamic_properties    :   Get relevant areodynamic properties
- engine_properties         :   Get relevant engine properties
- gs_estimate               :   Estimate the ground speed and track angle based on position change
- isa                       :   International Standard Atmosphere (ISA)
- gs_to_tas                 :   Convert ground speed to true airspeed
- tas_to_mach               :   Convert true airspeed to Mach number
- mach_to_tas               :   Convert Mach number to true airspeed
- drag_estimate             :   Estimate drag
- work_done                 :   Compute the work done for the data points in the input DataFrame
"""


#
# Some constants
#


layers = ['troposphere',
          'tropopause',
          'stratosphere1',
          'stratosphere2',
          'stratopause',
          'mesosphere1',
          'mesosphere2',
          'mesopause']

# Base heights [m]
hb = [0.,
      11000.,
      20000.,
      32000,
      47000,
      51000,
      71000.,
      84852.]

# Temperature lapse rate [K/m]
a = [-0.0065,
     0.,
     0.001,
     0.0028,
     0.,
     -0.0028,
     -0.002]

# Base values
Tb = 288.15     # [K]
pb = 101325.    # [Pa]
rhob = 1.225    # [kg/m3]

R = 287.05287   # [J/kg K]
g = 9.80665     # [m/s2]
gamma = 1.4     # [-]


#
# Functions
#


def aerodynamic_properties(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Get relevant areodynamic properties
    Args:
        df (DataFrame): data with type code
    Returns:
        surface (Series): wing surface area [m2]
        cd0 (Series): zero-lift drag coefficient
        k (Series): lift-induced drag factor
    """

    # Get correct column name
    type_col = 'typecode' if 'typecode' in df.columns else 'aircraft_type'

    # DataFrame with multiple type codes
    if len(df[type_col].unique()) > 1:
        # Collect relevant parameters
        surfaces = dict()
        cd0s = dict()
        ks = dict()
        for typecode in openap.prop.available_aircraft():
            ac = openap.prop.aircraft(typecode)
            surfaces[typecode.upper()] = ac.get('wing').get('area')
            if 'drag' in ac.keys():
                cd0s[typecode.upper()] = ac.get('drag').get('cd0')
                ks[typecode.upper()] = ac.get('drag').get('k')
            else:
                print(typecode)
        
        # Map to DataFrame
        surface = df[type_col].map(surfaces)
        cd0 = df[type_col].map(cd0s)
        k = df[type_col].map(ks)
    # DataFrame with just one type code
    else:
        ac = openap.prop.aircraft(df[type_col].iloc[0])

        surface = [ac.get('wing').get('area')]*len(df)
        cd0 = [ac.get('drag').get('cd0') if 'drag' in ac.keys() else np.nan]*len(df)
        k = [ac.get('drag').get('k') if 'drag' in ac.keys() else np.nan]*len(df)
    
    return pd.Series(surface), pd.Series(cd0), pd.Series(k)

def engine_properties(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Get relevant engine properties
    Args:
        df (DataFrame): data with type code
    Returns:
        number (Series): number of engines
        enine_type (Series): engine type
    """

    # Get correct column name
    type_col = 'typecode' if 'typecode' in df.columns else 'aircraft_type'

    # DataFrame with multiple type codes
    if len(df[type_col].unique()) > 1:
        # Collect relevant parameters
        numbers = dict()
        engine_types = dict()
        for typecode in openap.prop.available_aircraft():
            ac = openap.prop.aircraft(typecode)
            numbers[typecode.upper()] = ac.get('engine').get('number')
            engine_types[typecode.upper()] = ac.get('engine').get('type')
        
        # Map to DataFrame
        number = df[type_col].map(numbers)
        engine_type = df[type_col].map(engine_types)
    # DataFrame with just one type code
    else:
        ac = openap.prop.aircraft(df[type_col].iloc[0])

        number = [ac.get('engine').get('number')]*len(df)
        engine_type = [ac.get('engine').get('type')]*len(df)
    
    return pd.Series(number), pd.Series(engine_type)

def gs_estimate(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Estimate the ground speed and track angle based on position change
    Args:
        df (DataFrame): data with lats and lons
    Returns:
        gs_est (Series): ground speed estimates [kts]
        trk_est (Series): track estimate [deg]
    """
    # Sort in chronological order
    df.sort_values(by='timestamp', inplace=True)

    # Point 0
    t0 = np.array(df['timestamp'])
    lat0 = np.array(df['latitude'])
    lon0 = np.array(df['longitude'])
    # Point 1
    t1 = np.roll(df['timestamp'], -1)
    lat1 = np.roll(df['latitude'], -1)
    lon1 = np.roll(df['longitude'], -1)

    # Calculate tracks and distances
    trk, d = qdrdist_matrix(lat0, lon0, lat1, lon1)

    d = np.array(d)[0]                                  # [nm]
    dt = np.array(t1 - t0, dtype=np.float64) / 1e9      # [s]

    # Estimations
    gs_est = np.where((dt / 3600) > 0., d / (dt / 3600), np.nan)  # [kts]
    trk_est = np.array(trk)[0] % 360                    # [deg]

    # Set last value to NaN, because this connects the first and last data point
    gs_est[-1] = np.nan
    trk_est[-1] = np.nan

    # Estimates are from the previous to current data points
    gs_est = np.roll(gs_est, 1)
    trk_est = np.roll(trk_est, 1)

    return pd.Series(gs_est), pd.Series(trk_est)

def isa(df: pd.DataFrame, deltaT: float = 0.) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    International Standard Atmosphere (ISA)

    Parameters:
        df (DataFrame): flight data with altitude [ft]
        deltaT (float): base temperature shift [deg K or deg C]
    
    Returns:
        tuple: Temperature (K), Pressure (Pa), Density (kg/m3)
    """
    # Convert to [m]
    altitude = np.array(df.altitude)*0.3048

    # Start values
    T0 = np.ones(len(df))*(Tb + deltaT)
    p0 = np.ones(len(df))*pb
    rho0 = np.ones(len(df))*rhob

    for i, h0 in enumerate(hb):
        # Reached the mesopause
        if h0 == hb[-1]:
            return pd.Series(T0), pd.Series(p0), pd.Series(rho0)
        
        # Heigth delta
        dh = np.minimum(altitude - h0, hb[i + 1] - h0)
        
        # Parameters
        T1 = np.where(dh > 0, T0 + a[i]*dh, T0)
        if np.abs(a[i]) > 0.:
            gaR = g/(a[i]*R)
            p1 = np.where(dh > 0, p0*(np.power(T1/T0, -gaR)), p0)
            rho1 = np.where(dh > 0, rho0*(np.power(T1/T0, -gaR - 1)), rho0)
        else:
            egRT = np.exp((-g/(R*T0))*dh)
            p1 = np.where(dh > 0, p0*egRT, p0)
            rho1 = np.where(dh > 0, rho0*egRT, rho0)
        
        # Update 0 values
        T0 = T1
        p0 = p1
        rho0 = rho1

def gs_to_tas(df: pd.DataFrame) -> pd.Series:
    """
    Convert ground speed to true airspeed
    Args:
        df (DataFrame): flight data with track [deg], ground speed [m/s], u- [m/s] and v wind [m/s]
    Returns:
        tas (Series): true airspeed [m/s]
    """
    gs_u = -np.array(df.groundspeed) * np.sin(np.deg2rad(df.track))
    gs_v = -np.array(df.groundspeed) * np.cos(np.deg2rad(df.track))

    tas = np.sqrt(np.power(gs_u - df.u, 2), np.power(gs_v - df.v, 2))
    return pd.Series(tas)

def tas_to_mach(df: pd.DataFrame) -> pd.Series:
    """
    Convert true airspeed to Mach number
    Args:
        df (DataFrame): flight data with true airspeed [m/s] and temperature [K]
    Returns:
        mach (Series): Mach number [-]
    """
    c = np.sqrt(gamma * R * df.temperature)
    mach = np.array(df.TAS) / c
    return pd.Series(mach)

def mach_to_tas(df: pd.DataFrame) -> pd.Series:
    """
    Convert Mach number to true airspeed
    Args:
        df (DataFrame): flight data with Mach number [-] and temperature [K]
    Returns:
        tas (Series): true airspeed [m/s]
    """
    c = np.sqrt(gamma * R * df.temperature)
    tas = np.array(df.mach)*c
    return pd.Series(tas)

def drag_estimate(df: pd.DataFrame) -> pd.Series:
    """
    Estimate drag
    Args:
        df (DataFrame): flight data with mass, density, TAS, wing_surface, cd0, k
    Returns:
        D (Series): drag estimation
    """

    CL = 2*df.mass*g/(df.density * df.TAS*df.TAS * df.wing_surface)

    CD = df.cd0 + df.k * CL*CL

    D = CD * 0.5 * df.density * df.TAS*df.TAS * df.wing_surface

    return pd.Series(D)

def thrust_estimate(df: pd.DataFrame) -> pd.Series:
    """
    Estimate the thrust
    Args:
        df (DataFrame): flight data with mass [kg], true airspeed [m/s], acceleration [m/s2], drag force [N] and vertical speed [m/s]
    Returns:
        T (Series): thrust force [N]
    """
    T = df.mass*g * df.vertical_rate / df.TAS + df.mass * df.acceleration + df.drag

    return pd.Series(T)

def work_done(df: pd.DataFrame) -> float:
    """
    Compute the work done for the data points in the input DataFrame
    Args:
        df (DataFrame): flight data with drag [N], latitude [deg] and longitude [deg]
    Returns:
        W (float): work done [Nm]
    """
    # Sort in chronological order
    df.sort_values(by='timestamp', inplace=True)

    # Point 0
    t0 = np.array(df['timestamp'])
    lat0 = np.array(df['latitude'])
    lon0 = np.array(df['longitude'])
    # Point 1
    t1 = np.roll(df['timestamp'], -1)
    lat1 = np.roll(df['latitude'], -1)
    lon1 = np.roll(df['longitude'], -1)

    # Calculate tracks and distances
    trk, d = qdrdist_matrix(lat0, lon0, lat1, lon1)

    # Work done
    W = d*np.array(df.drag)
    W = np.sum(W[:-1])

    return W
