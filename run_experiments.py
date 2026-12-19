"""
run_experiments.py - runs the four experiments of the project and saves
the tables (results/*.csv) and figures (figures/*.png).

Usage:
    python run_experiments.py              # all experiments (about 5 minutes on a laptop CPU)
    python run_experiments.py --exp 2      # only experiment 2
    python run_experiments.py --quick      # smaller datasets, for a fast demo (~1 minute)

Experiments
    1  number of wide probe beams measured (4, 8, 16)
    2  vehicle speed (30 ... 150 km/h)
    3  weather (clear, light fog, dense fog, moderate rain, heavy rain)
    4  GPS position error given to the predictor (0 ... 10 m)
"""
import argparse
import csv
import os
import time

import numpy as np

from config import Config, WEATHER, with_changes
from dataset import generate_dataset, make_features
from baselines import exhaustive_search, hierarchical_search, interpolation
from model import BeamPredictor
from metrics import evaluate
from channel import weather_attenuation_db_per_km
import plots

RESULTS, FIGURES = "results", "figures"


# ------------------------------------------------------------------ helpers
def train_predictors(cfg, train):
    """Train the two neural networks: with and without the vehicle position."""
    models = {}
    for name, use_pos in [("NN (RSRP only)", False), ("NN (RSRP + position)", True)]:
        t = time.time()
        models[name] = BeamPredictor(cfg).fit(make_features(cfg, train, use_pos), train["best_beam"])
        print(f"    trained {name:22s} n_measured={cfg.n_measured:2d}  "
              f"epochs={models[name].epochs_run:3d}  {time.time() - t:5.1f} s")
    return models


def evaluate_all(cfg, test, models, gps_std_m=None):
    """Score every method on one test set. Returns {method: metrics}."""
    out = {}
    for name, method in [("Exhaustive search", exhaustive_search),
                         ("Hierarchical search", hierarchical_search),
                         ("Interpolation", interpolation)]:
        scores, overhead = method(cfg, test)
        out[name] = evaluate(cfg, test, scores, overhead)
    for name, model in models.items():
        use_pos = "position" in name
        features = make_features(cfg, test, use_pos, np.random.default_rng(cfg.seed + 7), gps_std_m)
        out[name] = evaluate(cfg, test, model.scores(features), cfg.n_measured)
    return out


def save_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_table(title, results):
    print(f"\n  {title}")
    print(f"  {'method':22s} {'top-1':>6s} {'top-3':>6s} {'loss dB':>8s} {'SNR dB':>7s} "
          f"{'outage':>7s} {'beams':>6s} {'rate':>6s}")
    for name, r in results.items():
        print(f"  {name:22s} {r['top1']:6.3f} {r['top3']:6.3f} {r['gain_loss_db']:8.2f} "
              f"{r['snr_db']:7.2f} {r['outage']:7.3f} {r['overhead_beams']:6d} {r['eff_rate']:6.2f}")


def collect(results_list):
    """[{method: metrics}, ...] -> {method: [metrics, ...]} for plotting."""
    return {m: [r[m] for r in results_list] for m in results_list[0]}


# ------------------------------------------------------------------ experiments
def experiment_1(cfg, cache):
    """Accuracy, gain loss and overhead for 4, 8 and 16 wide probe beams."""
    print("\nExperiment 1: number of probe beams")
    rows, per_k = [], []
    ks = [4, 8, 16]
    for k in ks:
        cfg_k = with_changes(cfg, n_measured=k)
        train = generate_dataset(cfg_k, cfg.n_train, np.random.default_rng(cfg.seed))
        test = generate_dataset(cfg_k, cfg.n_test, np.random.default_rng(cfg.seed + 100))
        models = train_predictors(cfg_k, train)
        res = evaluate_all(cfg_k, test, models)
        per_k.append(res)
        rows += [{"n_measured": k, "method": m, **r} for m, r in res.items()]
        print_table(f"{k} probe beams", res)
        if k == cfg.n_measured:                       # keep the default models for experiments 2-4
            cache["models"], cache["train"] = models, train
            plots.save_rate_bars(f"{FIGURES}/exp1_effective_rate.png", res)
            plots.save_training_curve(f"{FIGURES}/training_curve.png", models["NN (RSRP + position)"])
    save_csv(f"{RESULTS}/exp1_probe_beams.csv", rows)
    plots.save_two_panels(f"{FIGURES}/exp1_probe_beams.png", ks, collect(per_k),
                          [("top1", "Top-1 accuracy"), ("gain_loss_db", "Mean beamforming gain loss (dB)")],
                          "Number of wide probe beams measured", "Experiment 1: number of probe beams")


def default_models(cfg, cache):
    """Models trained with the default configuration (reused by experiments 2-4)."""
    if "models" not in cache:
        print("  training the default models ...")
        cache["train"] = generate_dataset(cfg, cfg.n_train, np.random.default_rng(cfg.seed))
        cache["models"] = train_predictors(cfg, cache["train"])
    return cache["models"]


def experiment_2(cfg, cache):
    """Same trained models, tested on vehicles at fixed speeds."""
    print("\nExperiment 2: vehicle speed")
    models = default_models(cfg, cache)
    speeds = [30, 60, 90, 120, 150]
    rows, per_speed = [], []
    for i, s in enumerate(speeds):
        test = generate_dataset(cfg, cfg.n_test, np.random.default_rng(cfg.seed + 200 + i), speed_kmh=s)
        res = evaluate_all(cfg, test, models)
        per_speed.append(res)
        rows += [{"speed_kmh": s, "method": m, **r} for m, r in res.items()]
        print_table(f"{s} km/h", res)
    save_csv(f"{RESULTS}/exp2_speed.csv", rows)
    plots.save_two_panels(f"{FIGURES}/exp2_speed.png", speeds, collect(per_speed),
                          [("top1", "Top-1 accuracy"), ("gain_loss_db", "Mean beamforming gain loss (dB)")],
                          f"Vehicle speed (km/h), report delay {cfg.report_delay_s * 1000:.0f} ms",
                          "Experiment 2: vehicle speed")


def experiment_3(cfg, cache):
    """Models trained in clear weather, tested in each weather condition."""
    print("\nExperiment 3: weather (models trained in clear weather)")
    models = default_models(cfg, cache)
    names = list(WEATHER)
    max_range_km = np.hypot(cfg.road_half_length, max(cfg.lane_y)) / 1000
    rows, per_weather, labels = [], [], []
    for i, w in enumerate(names):
        att = weather_attenuation_db_per_km(cfg, w)
        test = generate_dataset(cfg, cfg.n_test, np.random.default_rng(cfg.seed + 300 + i), weather=w)
        res = evaluate_all(cfg, test, models)
        per_weather.append(res)
        rows += [{"weather": w, "atten_db_per_km": att, "method": m, **r} for m, r in res.items()]
        labels.append(f"{w.replace('_', ' ').replace('moderate', 'mod.')}\n{att * max_range_km:.2f} dB")
        print_table(f"{w}: {att:.2f} dB/km, up to {att * max_range_km:.2f} dB at the edge of coverage", res)
    save_csv(f"{RESULTS}/exp3_weather.csv", rows)
    plots.save_two_panels(f"{FIGURES}/exp3_weather.png", np.arange(len(names)), collect(per_weather),
                          [("top1", "Top-1 accuracy"), ("outage", f"Outage probability (SNR < {cfg.outage_snr_db:g} dB)")],
                          "Weather (extra loss at the edge of coverage)", "Experiment 3: weather",
                          xticklabels=labels)


def experiment_4(cfg, cache):
    """Position error added to the predictor's input at test time."""
    print("\nExperiment 4: GPS position error")
    models = dict(default_models(cfg, cache))
    # one more model: trained with 2 m of GPS noise on its position input
    cfg_noisy = with_changes(cfg, gps_std_m=2.0)
    train = cache["train"]
    name = "NN (RSRP + position), trained with 2 m GPS noise"
    features = make_features(cfg_noisy, train, True, np.random.default_rng(cfg.seed + 5))
    models[name] = BeamPredictor(cfg).fit(features, train["best_beam"])
    print(f"    trained {name}")
    test = generate_dataset(cfg, cfg.n_test, np.random.default_rng(cfg.seed + 400))
    stds = [0, 1, 2, 5, 10]
    rows, per_std = [], []
    for s in stds:
        res = evaluate_all(cfg, test, models, gps_std_m=s)
        per_std.append(res)
        rows += [{"gps_std_m": s, "method": m, **r} for m, r in res.items()]
        print_table(f"GPS error std = {s} m", res)
    save_csv(f"{RESULTS}/exp4_gps_error.csv", rows)
    plots.save_two_panels(f"{FIGURES}/exp4_gps_error.png", stds, collect(per_std),
                          [("top1", "Top-1 accuracy"), ("gain_loss_db", "Mean beamforming gain loss (dB)")],
                          "Standard deviation of the position error (m)", "Experiment 4: position error")


# ------------------------------------------------------------------ main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", default="all", choices=["all", "1", "2", "3", "4"])
    parser.add_argument("--quick", action="store_true", help="smaller datasets for a fast run")
    args = parser.parse_args()

    cfg = Config()
    if args.quick:
        cfg = with_changes(cfg, n_train=8000, n_test=3000)
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(FIGURES, exist_ok=True)
    plots.save_scenario(f"{FIGURES}/scenario.png", cfg)

    start, cache = time.time(), {}
    experiments = {"1": experiment_1, "2": experiment_2, "3": experiment_3, "4": experiment_4}
    for key, run in experiments.items():
        if args.exp in ("all", key):
            run(cfg, cache)
    print(f"\nDone in {time.time() - start:.0f} s. Tables in {RESULTS}/, figures in {FIGURES}/.")


if __name__ == "__main__":
    main()
