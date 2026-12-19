"""
metrics.py - how every method is scored, always on the TRUE channel at the
moment the beam is used (t + report_delay).

  top1          : chosen beam is the true best beam
  top3          : true best beam is among the method's 3 highest-scored beams
  gain_loss_db  : mean of 10*log10(G_best / G_chosen) - how much beamforming gain is lost
  snr_db        : mean received SNR with the chosen beam
  outage        : fraction of samples with SNR below cfg.outage_snr_db
  overhead_pct  : beams measured as % of the codebook
  eff_rate      : (1 - training time / frame time) * mean log2(1 + SNR)   (bit/s/Hz)
"""
import numpy as np

from channel import noise_power_w


def evaluate(cfg, data, scores, overhead):
    gains = data["gain_next"]
    n = gains.shape[0]
    rows = np.arange(n)
    order = np.argsort(-scores, axis=1)
    chosen = order[:, 0]
    best = data["best_beam"]

    g_best = gains[rows, best]
    g_chosen = gains[rows, chosen]
    p_tx = 10 ** ((cfg.tx_power_dbm - 30) / 10)
    snr = p_tx * g_chosen / noise_power_w(cfg)
    snr_db = 10 * np.log10(snr)

    training_fraction = overhead * cfg.slot_s / cfg.frame_s
    return {
        "top1": float(np.mean(chosen == best)),
        "top3": float(np.mean(np.any(order[:, :3] == best[:, None], axis=1))),
        "gain_loss_db": float(np.mean(10 * np.log10(g_best / g_chosen))),
        "snr_db": float(np.mean(snr_db)),
        "outage": float(np.mean(snr_db < cfg.outage_snr_db)),
        "overhead_beams": int(overhead),
        "overhead_pct": 100.0 * overhead / cfg.n_beams,
        "eff_rate": float(max(0.0, 1 - training_fraction) * np.mean(np.log2(1 + snr))),
    }
