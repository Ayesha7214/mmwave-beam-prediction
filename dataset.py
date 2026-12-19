"""
dataset.py - generates the samples used for training and testing.

One sample = one vehicle on the highway at time t:
  * its true position (x, y) and velocity v (along the road),
  * the NOISY received power of the n_measured WIDE probe beams, measured at t,
  * the NOISY received power of all n_beams narrow beams, measured at t
    (used only by exhaustive and hierarchical search),
  * the TRUE (noiseless) gain of every narrow beam at t + report_delay,
    when the chosen beam is actually used.
The label is the best narrow beam at t + report_delay.
"""
import numpy as np

from config import WEATHER
from channel import (dft_codebook, wide_codebook, channel_vectors, measure_beams,
                     beam_gains, weather_attenuation_db_per_km)


def to_dbm(power_w):
    return 10 * np.log10(np.maximum(power_w, 1e-20)) + 30


def generate_dataset(cfg, n, rng, speed_kmh=None, weather=None):
    """Create n samples. speed_kmh / weather fix the speed or weather of all
    samples (used by the experiments); by default they follow cfg."""
    narrow, _ = dft_codebook(cfg.n_antennas, cfg.n_beams)
    wide, _ = wide_codebook(cfg.n_antennas, cfg.n_measured)

    # --- where the vehicles are and how they move
    x0 = rng.uniform(-cfg.road_half_length, cfg.road_half_length, n)
    y = rng.choice(np.array(cfg.lane_y), n)
    direction = rng.choice([-1.0, 1.0], n)
    if speed_kmh is None:
        speed = rng.uniform(cfg.speed_kmh[0], cfg.speed_kmh[1], n)
    else:
        speed = np.full(n, float(speed_kmh))
    v = direction * speed / 3.6                       # m/s, signed
    x1 = x0 + v * cfg.report_delay_s                  # position when the beam is used

    # --- weather of each sample
    weather = weather or cfg.weather
    if weather == "mixed":
        w = rng.choice(np.array(list(WEATHER)), n)
    else:
        w = np.full(n, weather)
    att = np.array([weather_attenuation_db_per_km(cfg, name) for name in w])

    # --- channel now (measurement) and after the delay (use)
    h0 = channel_vectors(cfg, x0, y, att)
    h1 = channel_vectors(cfg, x1, y, att)
    gain_next = beam_gains(cfg, h1, narrow)

    return {
        "x": x0, "y": y, "v": v, "speed_kmh": speed, "weather": w,
        "rsrp_wide_dbm": to_dbm(measure_beams(cfg, h0, wide, rng)),      # probe beams, time t
        "rsrp_narrow_dbm": to_dbm(measure_beams(cfg, h0, narrow, rng)),  # all narrow beams, time t
        "gain_next": gain_next,                                         # true, time t + delay
        "best_beam": np.argmax(gain_next, axis=1),
    }


def make_features(cfg, data, use_position, rng=None, gps_std_m=None):
    """Input vector of the neural network for every sample:
       [RSRP of the n_measured wide probe beams (dBm)]  (+ [x, y, v] if use_position).
    The position can be corrupted by GPS noise of std gps_std_m metres."""
    features = [data["rsrp_wide_dbm"]]
    if use_position:
        std = cfg.gps_std_m if gps_std_m is None else gps_std_m
        rng = rng or np.random.default_rng(0)
        x = data["x"] + std * rng.standard_normal(data["x"].size)
        y = data["y"] + std * rng.standard_normal(data["y"].size)
        features.append(np.column_stack([x, y, data["v"]]))
    return np.hstack(features)
