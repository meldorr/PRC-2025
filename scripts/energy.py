"""Energy related features"""

import numpy as np
import pandas as pd
import openap
from traffic.core import Flight

# ----- Units -----
kt = 0.51445    # [m/s]
ft = 0.3048     # [m]

# ----- International Standard Atmosphere -----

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
    def aerodynamic_properties(df: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
        """
        Get relevant areodynamic properties
        Args:
            df (DataFrame): data with type code
        Returns:
            surface (Series): wing surface area [m2]
            cd0 (Series): zero-lift drag coefficient [-]
            k (Series): lift-induced drag factor [-]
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
            tuple: Temperature [K], Pressure [Pa], Density [kg/m3]
        """
        # Convert to [m]
        alt = np.array(df.altitude)*ft  # [m]

        # Start values
        T0 = np.ones(len(df))*(Tb + deltaT)
        p0 = np.ones(len(df))*pb
        rho0 = np.ones(len(df))*rhob

        for i, h0 in enumerate(hb):
            # Reached the mesopause
            if h0 == hb[-1]:
                return pd.Series(T0), pd.Series(p0), pd.Series(rho0)
            
            # Heigth delta
            dh = np.minimum(alt - h0, hb[i + 1] - h0)
            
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
    def density_from_temperature(temperature, pressure) -> float:
        """
        first get pressure from baro alt -> based on isa
        get rho from pressure and temperature
        """
        return pressure/(R*temperature)

    @staticmethod
    def acceleration(df: pd.DataFrame, order: int = 1) -> pd.Series:
        """
        Estimate acceleration
        Args:
            df (DataFrame): flight data with TAS [kts]
        Returns:
            acceleration (Series): acceleration estimate [m/s2]
        """
        a = 0.
        tas = np.array(df.TAS)*kt   # [m/s]

        # First order backward
        if order == 1:
            t_current = np.array(df.timestamp)
            tas_prev = np.roll(tas, 1)
            t_prev = np.roll(df.timestamp, 1)

            a = (tas - tas_prev) / (t_current - t_prev)
        # Second order backward
        elif order == 2:
            tas_prev = np.roll(tas, 1)
            tas_2prev = np.roll(tas, 2)
            t_current = np.array(df.timestamp)
            t_prev = np.roll(df.timestamp, 1)
            t_2prev = np.roll(df.timestamp, 2)

            # Probably on works well if dt is constant
            a = (tas - 2*tas_prev + tas_2prev)/np.power(t_current + t_prev + t_2prev, 2)

        return a

    @staticmethod
    def drag_estimate(df: pd.DataFrame) -> pd.Series:
        """
        Estimate drag
        Args:
            df (DataFrame): flight data with mass [kg], density [kg/m3], TAS [kts], wing_surface [m2], cd0 [-], k [-]
        Returns:
            D (Series): drag estimation [N]
        """

        tas = np.array(df.tas)*kt   # [m/s]

        CL = 2*df.mass*g/(df.density * tas*tas * df.wing_surface)

        CD = df.cd0 + df.k * CL*CL

        D = CD * 0.5 * df.density * tas*tas * df.wing_surface

        return pd.Series(D)

    @staticmethod
    def thrust_estimate(df: pd.DataFrame) -> pd.Series:
        """
        Estimate the thrust
        Args:
            df (DataFrame): flight data with mass [kg], TAS [kts], acceleration [m/s2], drag force [N] and vertical rate [fpm]
        Returns:
            T (Series): thrust force [N]
        """
        vs = np.array(df.vertical_rate)*ft/60.  # [m/s]

        T = df.mass*g * vs / df.TAS + df.mass * df.acceleration + df.drag

        return pd.Series(T)
    
    @staticmethod
    def work_done(df: pd.DataFrame) -> float:
        """
        Compute the work done for a flight segment
        Args:
            df (DataFrame): flight data with thrust [N] and TAS [kts]
        Returns:
            W (float): work done [Nm]
        """
        # Sort in chronological order
        df = df.sort_values(by='timestamp')

        # Unit conversion
        tas = np.array(df.TAS)*kt   # [m/s]

        # Time delta
        dt = np.roll(df.timestamp, -1) - np.array(df.timestamp)
        dt = np.array(dt, dtype=np.float64) / 1e9
        dt[-1] = np.nan
        dt = np.roll(dt, 1)

        # Air distance
        s = tas*dt

        # Work done
        W = s*np.array(df.thrust)
        W = np.sum(W[:-1])

        return float(W)


def energy_pipe(flight_segment: Flight):
    """
    0. aero properties, don't have to add to the dataframe or not
    1. get acceleration
    2. drag
    3. thrust
    """
    df = flight_segment.data
    df['wing_surface'], df['cd0'], df['k'] = Energy.aerodynamic_properties(df)
    _, df['pressure'], _ = Energy.isa(df)
    df['density'] = Energy.density_from_temperature(df.temperature, df.pressure)
    df['drag'] = Energy.drag_estimate(df)
    df['acceleration'] = Energy.acceleration(df)
    df['thrust'] = Energy.thrust_estimate(df)

    return Flight(df)
