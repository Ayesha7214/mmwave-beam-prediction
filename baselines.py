"""
baselines.py - the classical beam selection methods the predictor is compared with.

Each method returns
  scores   : (n, n_beams) array over the NARROW beams, higher = better;
             the method uses its top-scored beam
  overhead : number of beam measurements it needed (each costs one time slot)
"""
import numpy as np

from channel import dft_codebook, wide_codebook


def exhaustive_search(cfg, data):
    """Measure all n_beams narrow beams (noisy) and keep the strongest.
    Most accurate at the moment of measurement, but costs n_beams slots."""
    return data["rsrp_narrow_dbm"].copy(), cfg.n_beams


def hierarchical_search(cfg, data):
    """Stage 1: measure the n_measured wide beams and pick the strongest.
    Stage 2: measure the n_beams / n_measured narrow beams inside that wide
    beam and keep the strongest."""
    per_wide = cfg.n_beams // cfg.n_measured                  # narrow beams under one wide beam
    n = data["rsrp_narrow_dbm"].shape[0]
    best_wide = np.argmax(data["rsrp_wide_dbm"], axis=1)      # stage 1
    scores = np.full((n, cfg.n_beams), -np.inf)
    for j in range(per_wide):                                 # stage 2
        beam = best_wide * per_wide + j
        scores[np.arange(n), beam] = data["rsrp_narrow_dbm"][np.arange(n), beam]
    return scores, cfg.n_measured + per_wide


def interpolation(cfg, data):
    """Measure the n_measured wide beams and estimate the direction of the
    strongest path by parabolic interpolation: fit a parabola through the RSRP
    (dB) of the strongest wide beam and its two neighbours, take the vertex as
    the direction, and rank the narrow beams by how close they point to it.
    Costs only n_measured slots.
    Note: for a half-wavelength array, sin(theta) = -1 and +1 are the same
    direction (end-fire), so the beams are treated as a circle: the neighbour
    of the first wide beam is the last one."""
    k = cfg.n_measured
    _, u_wide = wide_codebook(cfg.n_antennas, k)
    _, narrow_angles = dft_codebook(cfg.n_antennas, cfg.n_beams)
    p = data["rsrp_wide_dbm"]
    rows = np.arange(p.shape[0])
    centre = np.argmax(p, axis=1)
    left, mid, right = p[rows, (centre - 1) % k], p[rows, centre], p[rows, (centre + 1) % k]
    denom = left - 2 * mid + right
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.where(denom < 0, 0.5 * (left - right) / denom, 0.0)   # vertex offset, in wide beams
    u_est = u_wide[centre] + np.clip(delta, -0.5, 0.5) * (2.0 / k)       # estimated sin(theta)
    diff = np.sin(narrow_angles)[None, :] - u_est[:, None]
    circular_distance = np.abs((diff + 1) % 2 - 1)                       # distance on the u-circle
    return -circular_distance, k
