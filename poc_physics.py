"""Prefix-only physical proxies for the documented ZeMA hydraulic rig."""
import numpy as np

from valve_transient import transient_features

NOMINAL_FLOW = 7.5 / 60  # L/s, Helwig §4.5.1
GAS_VOLUME = 0.6  # L, Helwig §4.5.1
COMPONENT_SENSORS = {
    "pump": ("PS1", "FS1", "EPS1", "VS1"),
    "valve": ("PS1", "PS2", "PS3", "FS1"),
    "cooler": ("PS5", "PS6", "TS3", "TS4", "FS2"),
    "accumulator": ("PS1", "TS1"),
}


def charging_ramps(ps1):
    """Return ramp portions within the first 1.5 s, using absolute bar."""
    if ps1.ndim != 2 or ps1.shape[1] < 150:
        raise ValueError("PS1 requires at least 150 samples at 100 Hz")
    ramps = []
    for pressure in ps1[:, :150].astype(float) + 1:
        low = np.flatnonzero(pressure >= 153)
        if low.size:
            start = low[0]
            high = np.flatnonzero(pressure[start:] >= 187)
            if high.size and high[0] >= 8:
                ramps.append(pressure[start:start + high[0] + 1])
                continue
        ramps.append(None)
    return ramps


def ramp_terms(pressure, exponent):
    time = np.arange(len(pressure)) / 100
    inverse_difference = pressure[0] ** (-1 / exponent) - pressure ** (-1 / exponent)
    return time, inverse_difference, pressure - pressure[0]


def precharge(ramps, oil_temperature, flow=NOMINAL_FLOW, compliance=0, exponent=1.4):
    """Return nominal or calibrated estimates in gauge bar at a 20 °C reference."""
    output = np.full(len(ramps), np.nan)
    for i, pressure in enumerate(ramps):
        if pressure is None:
            continue
        time, inverse_difference, delta_pressure = ramp_terms(pressure, exponent)
        coefficient = inverse_difference @ (flow * time - compliance * delta_pressure)
        coefficient /= inverse_difference @ inverse_difference
        if coefficient > 0:
            gas_pressure = (coefficient / GAS_VOLUME) ** exponent
            output[i] = gas_pressure * 293.15 / (oil_temperature[i] + 273.15) - 1
    return output


def block_average(values, factor):
    if values.shape[1] % factor:
        raise ValueError("Averaging needs complete sample bins")
    return values.reshape(len(values), -1, factor).mean(axis=2, dtype=np.float32)


def physics_inputs(raw, seconds):
    """Compute explicit per-component proxies with no labels or fitted constants."""
    ps1 = raw["PS1"][:, :seconds * 100]
    oil_temperature = raw["TS1"][:, :2].mean(axis=1)
    ramp = charging_ramps(ps1)
    nominal_p0 = precharge(ramp, oil_temperature)
    pressure_10hz = block_average(ps1, 10)
    flow = raw["FS1"][:, :seconds * 10]
    motor = block_average(raw["EPS1"][:, :seconds * 100], 10)
    # bar · L/min / 0.6 converts to watts. PS1 and FS1 are at different
    # points, so this is a pressure-flow product proxy, not shaft efficiency.
    hydraulic_proxy = pressure_10hz * flow / 0.6
    thermal_difference = raw["TS3"][:, :seconds] - raw["TS4"][:, :seconds]
    cooling_flow = block_average(raw["FS2"][:, :seconds * 10], 10)
    valve = transient_features(block_average(raw["PS2"][:, :seconds * 100], 10), "PS2", seconds)
    valve_columns = ["max_abs_derivative", "early_late_delta"]
    if seconds >= 12:
        valve_columns += ["response_amplitude", "t10", "t90", "rise_time", "response_overshoot"]
    return {
        "pump": {"fs1_flow_shortfall_proxy_lmin": 7.5 - flow.mean(1),
                 "pressure_flow_product_w": hydraulic_proxy.mean(1),
                 "motor_minus_pressure_flow_proxy_w": (motor - hydraulic_proxy).mean(1)},
        "valve": {key: valve[f"trans__PS2__{key}"].to_numpy() for key in valve_columns},
        "cooler": {"ts3_minus_ts4_k": thermal_difference.mean(1),
                   "flow_temperature_product": (thermal_difference * cooling_flow).mean(1)},
        "accumulator": {"nominal_p0_bar": nominal_p0, "ts1_proxy_c": oil_temperature},
    }
