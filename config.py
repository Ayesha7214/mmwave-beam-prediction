"""
config.py - every simulation and training parameter in ONE place.

To change the system (e.g. in the viva), edit a default below, or override it
in code:   cfg = Config(n_measured=16, tx_power_dbm=10)
Nothing else in the project has hard-coded numbers.
"""
from dataclasses import dataclass, replace


@dataclass
class Config:
    # ---------------- radio ----------------
    fc: float = 28e9               # carrier frequency (Hz)
    bandwidth: float = 100e6       # system bandwidth (Hz)
    tx_power_dbm: float = 15.0     # RSU transmit power (dBm)
    noise_figure_db: float = 7.0   # receiver noise figure (dB)
    n_antennas: int = 64           # RSU uniform linear array (ULA), half-wavelength spacing
    n_beams: int = 64              # size of the DFT beam codebook
    n_pilots: int = 4              # pilot symbols averaged in each beam measurement

    # ---------------- geometry (metres) ----------------
    # RSU at the origin, its array parallel to the road (x axis).
    road_half_length: float = 150.0                  # road runs from x = -150 to +150 m
    lane_y: tuple = (25.0, 28.5, 32.0, 35.5)         # lateral distance of each lane from the RSU
    # Building walls on the far side of the road act as reflectors (x, y).
    scatterers: tuple = ((-100.0, 65.0), (-30.0, 70.0), (40.0, 62.0), (110.0, 68.0))
    reflection_loss_db: float = 10.0                 # extra loss of a reflected path

    # ---------------- mobility ----------------
    speed_kmh: tuple = (30.0, 150.0)   # speeds drawn uniformly from this range
    report_delay_s: float = 0.04       # beam is measured at t and used at t + delay

    # ---------------- weather ----------------
    weather: str = "clear"             # key of WEATHER below, or "mixed" (random per sample)
    temperature_c: float = 15.0        # used by the ITU-R P.840 fog model
    rain_k: float = 0.2051             # ITU-R P.838 coefficients at 28 GHz (horizontal pol.)
    rain_alpha: float = 0.9679         #   change both if you change fc

    # ---------------- beam measurement ----------------
    n_measured: int = 8                # number of WIDE probe beams the predictor measures
    gps_std_m: float = 0.0             # std of the position error given to the predictor

    # ---------------- time budget (for effective rate) ----------------
    slot_s: float = 1e-4               # time to measure one beam
    frame_s: float = 0.04              # beam is re-selected once per frame
    outage_snr_db: float = 0.0         # link is "in outage" below this SNR

    # ---------------- dataset and neural network ----------------
    n_train: int = 30000
    n_test: int = 10000
    hidden_layers: tuple = (256, 256)  # neurons in each hidden layer of the MLP
    learning_rate: float = 1e-3
    max_epochs: int = 80
    seed: int = 1


# Weather conditions: (fog liquid water content in g/m^3, rain rate in mm/h)
# Light fog ~ 300 m visibility, dense fog ~ 50 m visibility.
WEATHER = {
    "clear":         (0.0,  0.0),
    "light_fog":     (0.05, 0.0),
    "dense_fog":     (0.5,  0.0),
    "moderate_rain": (0.0, 25.0),
    "heavy_rain":    (0.0, 100.0),
}


def with_changes(cfg: Config, **changes) -> Config:
    """Return a copy of cfg with some fields changed (cfg itself is not modified)."""
    return replace(cfg, **changes)
