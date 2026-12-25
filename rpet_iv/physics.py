"""Process relations used ONLY by the simulator.

The models never import this file. They have to learn the plant from its sensors,
lab results and meters, as they would on a real line.

The forms are standard; the constants are assumptions chosen to give plausible
behaviour. They are not fitted to any real line.
"""
import numpy as np

R = 8.314            # J/mol/K
MH_K, MH_A = 2.1e-4, 0.82   # Mark-Houwink: IV = K * Mn^a (IV in dL/g)
WATER = 18.0         # g/mol


def iv_to_mn(iv):
    return (iv / MH_K) ** (1 / MH_A)


def mn_to_iv(mn):
    return MH_K * mn ** MH_A


def arrhenius(value_at_ref, ea, temp_c, ref_c):
    return value_at_ref * np.exp(-ea / R * (1 / (temp_c + 273.15) - 1 / (ref_c + 273.15)))


def drying_rate(dryer_c):
    """First-order drying rate, 1/h."""
    return arrhenius(1.05, 45e3, dryer_c, 165.0)


def equilibrium_moisture(dew_point_c):
    """Moisture (ppm) the flake cannot go below for a given dryer-air dew point."""
    return 15.0 * np.exp(0.06 * (dew_point_c + 40.0))


def moisture_out(moist_in, dew_point_c, drying_number):
    eq = equilibrium_moisture(dew_point_c)
    return eq + (moist_in - eq) * np.exp(-drying_number)


def extrude_iv(iv_in, moisture_ppm, melt_c, melt_minutes):
    """Each water molecule cuts one chain (hydrolysis); heat cuts more (thermal)."""
    scissions = moisture_ppm * 1e-6 / WATER
    scissions += arrhenius(4.0e-7, 180e3, melt_c, 285.0) * melt_minutes
    return mn_to_iv(1 / (1 / iv_to_mn(iv_in) + scissions))


def melt_viscosity(iv, melt_c, contamination):
    """Pa.s. Viscosity scales with molar mass^3.4; contamination thins the melt."""
    eta_ref = 300.0 * (iv_to_mn(iv) / iv_to_mn(0.74)) ** 3.4
    return eta_ref * np.exp(57e3 / R * (1 / (melt_c + 273.15) - 1 / 558.15)) * (1 - 3.0 * contamination)


def dryer_energy(dryer_c, ambient_c, throughput):
    """kWh/kg: heating the flake at 50% efficiency plus a fixed blower/regeneration load."""
    return 1.5 * (dryer_c - ambient_c) / 3600 / 0.5 + 25.0 / throughput


def extruder_energy(viscosity, barrel_c, dryer_c, throughput):
    """kWh/kg: melt enthalpy, viscous drive work and barrel heat losses."""
    enthalpy = (1.8 * (barrel_c - dryer_c) + 50.0) / 3600 / 0.65
    drive = 0.09 * (viscosity / 300.0) ** 0.4
    losses = 0.16 * (barrel_c - 25.0) / throughput
    return enthalpy + drive + losses
