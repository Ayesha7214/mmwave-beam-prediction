"""
channel.py - the physical layer: antenna array, beam codebook, weather loss
and the geometric mmWave channel between the RSU and a vehicle.

Coordinate system
-----------------
* RSU at the origin. Its antenna array lies along the x axis (parallel to the road).
* A vehicle at (x, y) is seen at angle theta from the array broadside (the y axis):
      sin(theta) = x / sqrt(x^2 + y^2)
* Every path l has a complex gain g_l and a departure angle theta_l.
  The channel vector is  h = sqrt(N) * sum_l g_l * a(theta_l).
* With beam f_m the received power is  P_tx * |f_m^H h|^2.
"""
import numpy as np

from config import WEATHER

C = 3e8  # speed of light (m/s)


# ------------------------------------------------------------------ array and codebook
def steering_vector(theta, n_antennas):
    """ULA response a(theta) with half-wavelength spacing, unit norm.
    theta: array of angles (rad), any shape -> output shape (..., n_antennas)."""
    n = np.arange(n_antennas)
    return np.exp(1j * np.pi * n * np.sin(theta)[..., None]) / np.sqrt(n_antennas)


def dft_codebook(n_antennas, n_beams):
    """DFT codebook: n_beams beams whose pointing directions are spread uniformly
    in sin(theta) over (-1, 1). Returns (n_beams, n_antennas) and the angles (rad)."""
    u = -1 + (2 * np.arange(n_beams) + 1) / n_beams     # beam centres in sin(theta)
    angles = np.arcsin(u)
    return steering_vector(angles, n_antennas), angles


def wide_codebook(n_antennas, n_wide):
    """n_wide WIDE probe beams that together cover the whole sector.
    Each uses only the first n_wide antennas (a smaller array has a wider beam),
    so wide beam k covers the same range of sin(theta) as n_beams/n_wide narrow beams.
    Returns (n_wide, n_antennas) and the beam centres in sin(theta)."""
    u = -1 + (2 * np.arange(n_wide) + 1) / n_wide
    beams = np.zeros((n_wide, n_antennas), complex)
    beams[:, :n_wide] = steering_vector(np.arcsin(u), n_wide)       # unit norm, rest of array off
    return beams, u


# ------------------------------------------------------------------ weather (ITU-R)
def fog_coefficient(f_ghz, temperature_c):
    """ITU-R P.840 specific attenuation coefficient K_l, in (dB/km)/(g/m^3),
    from the double-Debye model of water permittivity."""
    th = 300.0 / (temperature_c + 273.15)
    e0 = 77.66 + 103.3 * (th - 1)
    e1 = 0.0671 * e0
    e2 = 3.52
    fp = 20.20 - 146 * (th - 1) + 316 * (th - 1) ** 2   # principal relaxation frequency (GHz)
    fs = 39.8 * fp                                     # secondary relaxation frequency (GHz)
    eps_im = f_ghz * (e0 - e1) / (fp * (1 + (f_ghz / fp) ** 2)) + f_ghz * (e1 - e2) / (fs * (1 + (f_ghz / fs) ** 2))
    eps_re = (e0 - e1) / (1 + (f_ghz / fp) ** 2) + (e1 - e2) / (1 + (f_ghz / fs) ** 2) + e2
    eta = (2 + eps_re) / eps_im
    return 0.819 * f_ghz / (eps_im * (1 + eta ** 2))


def weather_attenuation_db_per_km(cfg, weather):
    """Specific attenuation (dB/km) of one weather condition:
    fog (ITU-R P.840: K_l * M) + rain (ITU-R P.838: k * R^alpha)."""
    fog_lwc, rain_rate = WEATHER[weather]
    fog = fog_coefficient(cfg.fc / 1e9, cfg.temperature_c) * fog_lwc
    rain = cfg.rain_k * rain_rate ** cfg.rain_alpha if rain_rate > 0 else 0.0
    return fog + rain


# ------------------------------------------------------------------ channel
def channel_vectors(cfg, x, y, atten_db_per_km):
    """Channel vector h for vehicles at positions (x, y).
    x, y, atten_db_per_km: arrays of length n. Returns complex array (n, n_antennas).

    Paths: 1 line-of-sight path + one reflection per building (scatterer).
    Each path: free-space path loss, weather loss over its length, and the
    phase given by its exact length (so the channel follows the geometry)."""
    lam = C / cfg.fc
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    att = np.asarray(atten_db_per_km, float)

    # list of (path length, departure angle, extra loss in dB, extra phase)
    paths = [(np.hypot(x, y), np.arctan2(x, y), 0.0, 0.0)]           # line of sight
    for sx, sy in cfg.scatterers:                                      # reflections
        d1 = np.hypot(sx, sy)                                         # RSU -> wall
        d2 = np.hypot(x - sx, y - sy)                                 # wall -> vehicle
        angle = np.full_like(x, np.arctan2(sx, sy))                   # leaves the RSU towards the wall
        paths.append((d1 + d2, angle, cfg.reflection_loss_db, np.pi))

    h = np.zeros((x.size, cfg.n_antennas), complex)
    for d, angle, loss_db, phase in paths:
        amplitude = lam / (4 * np.pi * d)                              # free-space path loss
        amplitude = amplitude * 10 ** (-(loss_db + att * d / 1000) / 20)  # reflection + weather
        gain = amplitude * np.exp(-1j * (2 * np.pi * d / lam) + 1j * phase)
        h += gain[:, None] * steering_vector(angle, cfg.n_antennas)
    return np.sqrt(cfg.n_antennas) * h


def noise_power_w(cfg):
    """Thermal noise power k*T*B*NF in watts (-174 dBm/Hz)."""
    return 10 ** ((-174 + 10 * np.log10(cfg.bandwidth) + cfg.noise_figure_db - 30) / 10)


def beam_gains(cfg, h, codebook):
    """|f_m^H h|^2 for every beam m. h: (n, N), codebook: (M, N) -> (n, M)."""
    return np.abs(h @ codebook.conj().T) ** 2


def measure_beams(cfg, h, codebook, rng):
    """Noisy received power (W) of every beam, as the receiver would measure it.
    Each measurement averages n_pilots pilot symbols, so the noise variance is
    divided by n_pilots."""
    p_tx = 10 ** ((cfg.tx_power_dbm - 30) / 10)
    clean = np.sqrt(p_tx) * (h @ codebook.conj().T)                  # noiseless received amplitude
    sigma2 = noise_power_w(cfg) / cfg.n_pilots
    noise = np.sqrt(sigma2 / 2) * (rng.standard_normal(clean.shape) + 1j * rng.standard_normal(clean.shape))
    return np.abs(clean + noise) ** 2
