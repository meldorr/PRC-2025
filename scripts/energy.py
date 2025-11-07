"""Energy related features"""

import numpy as np
import pandas as pd
import openap
from traffic.core import Flight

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


class Energy:

    @staticmethod
    def mass_properties(df: pd.DataFrame) -> tuple[pd.Series]:
        """
        Get relevant mass properties
        Args:
            df (DataFrame): data with type code
        Returns:
            mtow (Series): maximum take-off weight [kg]
            mlw (Series): maximum landing weight [kg]
        """

        # Get correct column name
        type_col = 'typecode' if 'typecode' in df.columns else 'aircraft_type'

        # DataFrame with multiple type codes
        if len(df[type_col].unique()) > 1:
            # Collect relevant parameters
            mtows = dict()
            mlws = dict()
            for typecode in openap.prop.available_aircraft():
                ac = openap.prop.aircraft(typecode)
                mtows[typecode.upper()] = ac.get('mtow')
                mlws[typecode.upper()] = ac.get('mlw')
            
            # Map to DataFrame
            mtow = df[type_col].map(mtows)
            mlw = df[type_col].map(mlws)
        # DataFrame with just one type code
        else:
            ac = openap.prop.aircraft(df[type_col].iloc[0])

            mtow = [ac.get('mtow')]*len(df)
            mlw = [ac.get('mlw')]*len(df)
        
        return pd.Series(mtow), pd.Series(mlw)
    
    @staticmethod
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
    
    @staticmethod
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
    
    @staticmethod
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
    
    @staticmethod
    def acceleration(df: pd.DataFrame, order: int = 1) -> pd.Series:
        """
        Estimate acceleration
        Args:
            df (DataFrame): flight data with TAS and dt
        Returns:
            acceleration (Series): acceleration estimate
        """
        acceleration = 0.

        # First order backward
        if order == 1:
            tas_currrent = np.array(df.TAS)
            t_current = np.array(df.timestamp)
            tas_prev = np.roll(df.TAS, 1)
            t_prev = np.roll(df.timestamp, 1)

            acceleration = (tas_currrent - tas_prev) / (t_current - t_prev)
        # Second order backward
        elif order == 2:
            tas_current = np.array(df.TAS)
            tas_prev = np.roll(df.TAS, 1)
            tas_2prev = np.roll(df.TAS, 2)
            t_current = np.array(df.timestamp)
            t_prev = np.roll(df.timestamp, 1)
            t_2prev = np.roll(df.timestamp, 2)

            # Probably on works well if dt is constant
            acceleration = (tas_current - 2*tas_prev + tas_2prev)/np.power(t_current + t_prev + t_2prev, 2)

        return acceleration
    
    @staticmethod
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

    @staticmethod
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
    
    @staticmethod
    def work_done(df: pd.DataFrame) -> float:
        """
        Compute the work done for the data points in the input DataFrame
        Args:
            df (DataFrame): flight data with drag [N], latitude [deg] and longitude [deg]
        Returns:
            W (float): work done [Nm]
        """
        # Sort in chronological order
        df = df.sort_values(by='timestamp')

        # Time delta
        dt = np.roll(df['timestamp'], -1) - np.array(df['timestamp'])
        dt = np.array(dt, dtype=np.float64) / 1e9
        dt[-1] = np.nan
        dt = np.roll(dt, 1)

        # Air distance
        s = df.TAS*dt

        # Work done
        W = s*np.array(df.drag)
        W = np.sum(W[:-1])

        return float(W)
    
    @staticmethod
    def density_from_temperature(temperature, pressure) -> float:
        """
        first get pressure from baro alt -> based on isa
        get rho from pressure and temperature
        """
        return pressure/(R*temperature)


def energy_pipe(flight: Flight):
    """
    0. aero properties, don't have to add to the dataframe or not
    1. get acceleration
    2. drag
    3. thrust
    """
    flight['wing_surface'], flight['cd0'], flight['k'] = Energy.aerodynamic_properties(flight)
    _, flight['pressure'], _ = Energy.isa(flight)
    flight['density'] = Energy.density_from_temperature(flight.temperature, flight.pressure)
    flight['drag'] = Energy.drag_estimate(flight)
    flight['acceleration'] = Energy.acceleration(flight)
    flight['thrust'] = Energy.thrust_estimate(flight)

    return flight