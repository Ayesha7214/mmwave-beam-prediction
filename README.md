# Deep-Learning Beam Prediction for mmWave Vehicular Links in Fog and Rain

EE851 Advanced Digital Communication Systems, term project (Fall 2026)
Ayesha Khanam, NUST SEECS

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ayesha7214/mmwave-beam-prediction/blob/main/demo.ipynb)

A roadside unit (RSU) at 28 GHz must point a narrow beam (1 of 64) at each passing
vehicle. Testing all 64 beams takes time, and at highway speed the vehicle moves
before the beam is used. This project measures only a few **wide probe beams** and
uses a small neural network, given those measurements and the vehicle's position,
to **predict the best narrow beam**. It is compared with exhaustive search,
hierarchical search and interpolation, under different speeds, weather and GPS errors.

![Scenario](figures/scenario.png)

---

## 1. Installation

You need Python 3.9 or newer.

```bash
git clone https://github.com/Ayesha7214/mmwave-beam-prediction.git
cd mmwave-beam-prediction
pip install -r requirements.txt
```

Packages: `numpy`, `scipy`, `scikit-learn`, `matplotlib`. No GPU is needed.

**Google Colab:** click the *Open in Colab* badge above and run the cells from the top
(Runtime > Run all). The first cell clones the repository and installs everything.

## 2. Running the code

| Command | What it does | Time (laptop CPU) |
| --- | --- | --- |
| `python run_experiments.py` | All four experiments: tables in `results/`, figures in `figures/` | ~2.5 min |
| `python run_experiments.py --exp 2` | Only experiment 2 (or 1, 3, 4) | ~1 min |
| `python run_experiments.py --quick` | All experiments on smaller datasets, for a fast demo | ~40 s |
| `demo.ipynb` | Step-by-step walk-through with plots (used in the demo video) | ~2 min |

Every run uses fixed random seeds, so it reproduces the same numbers.

## 3. Example input and expected output

**Input** (one sample, from `dataset.py`): the RSRP of the 8 wide probe beams in dBm,
`[-85.2, -91.7, -85.5, -93.8, -90.3, -85.1, -69.7, -82.4]`, plus the vehicle's
position and velocity, `x = 24.6 m, y = 28.5 m, v = -27.9 m/s` (100 km/h towards -x).
Probe beam 6 is clearly the strongest.

**Output:** the predicted best narrow beam (0 to 63) and the probability of every
beam. For this sample the true best beam 40 ms later is **beam 52**, one of the
eight narrow beams (48 to 55) under probe beam 6.

**Expected results** of `python run_experiments.py` (experiment 1, 8 probe beams,
speeds 30 to 150 km/h, 40 ms report delay, clear weather):

| Method | Beams measured | Top-1 accuracy | Top-3 accuracy | Gain loss (dB) | Effective rate (bit/s/Hz) |
| --- | --- | --- | --- | --- | --- |
| Exhaustive search | 64 | 0.80 | 0.96 | 2.2 | 5.02 |
| Hierarchical search | 16 | 0.73 | 0.88 | 3.6 | 5.43 |
| Interpolation | 8 | 0.20 | 0.56 | 13.8 | 2.98 |
| NN (RSRP only) | 8 | 0.48 | 0.92 | 7.2 | 4.54 |
| **NN (RSRP + position)** | **8** | **0.85** | **0.99** | **1.4** | **6.09** |

The console prints one table like this for every setting of every experiment.

## 4. The experiments

| # | Varies | Figure | Table |
| --- | --- | --- | --- |
| 1 | Number of wide probe beams: 4, 8, 16 | `figures/exp1_probe_beams.png`, `figures/exp1_effective_rate.png` | `results/exp1_probe_beams.csv` |
| 2 | Vehicle speed: 30 to 150 km/h | `figures/exp2_speed.png` | `results/exp2_speed.csv` |
| 3 | Weather: clear, light fog, dense fog, moderate rain, heavy rain | `figures/exp3_weather.png` | `results/exp3_weather.csv` |
| 4 | GPS error on the position input: 0 to 10 m | `figures/exp4_gps_error.png` | `results/exp4_gps_error.csv` |

`figures/training_curve.png` shows the training loss and validation accuracy of the network.

**Metrics** (all measured on the true channel at the moment the beam is used):
top-1 / top-3 accuracy, mean beamforming gain loss in dB compared with the best beam,
mean SNR, outage probability (SNR < 0 dB), number of beams measured, and the
effective rate `(1 - training time / frame time) * log2(1 + SNR)`.

## 5. Code structure

```
config.py           every parameter (radio, geometry, speed, weather, network) in one place
channel.py          antenna array, beam codebooks, ITU fog/rain loss, geometric mmWave channel
dataset.py          generates samples: positions, noisy beam measurements, true best beam
baselines.py        exhaustive search, hierarchical search, interpolation
model.py            the neural network (MLP classifier) - the beam predictor
metrics.py          accuracy, gain loss, SNR, outage, effective rate
plots.py            all figures
run_experiments.py  runs experiments 1-4 and saves tables and figures
demo.ipynb          step-by-step notebook for the demo
```

How the pieces connect: `run_experiments.py` takes a `Config`, calls
`dataset.generate_dataset` (which uses `channel.py`) to make training and test data,
trains `model.BeamPredictor`, runs the methods in `baselines.py`, scores everything
with `metrics.evaluate`, and draws the results with `plots.py`.

## 6. System model in short

* **RSU:** 64-antenna uniform linear array, half-wavelength spacing, parallel to the road, 15 dBm, 28 GHz, 100 MHz bandwidth, noise figure 7 dB.
* **Road:** 300 m of highway, four lanes 25 to 35.5 m from the RSU, vehicles at 30 to 150 km/h in both directions.
* **Channel:** line-of-sight path plus one reflection from each of four buildings (10 dB reflection loss), free-space path loss, phase from the exact path length.
* **Weather:** fog from ITU-R P.840 (liquid water 0.05 or 0.5 g/m³), rain from ITU-R P.838 (25 or 100 mm/h).
* **Beams:** 64 narrow DFT beams for data; 4, 8 or 16 wide probe beams (made with a smaller part of the array) for measurement. Each measurement averages 4 noisy pilot symbols.
* **Mobility:** the beam is measured at time t and used 40 ms later, when the vehicle has moved up to 1.7 m.
* **Predictor:** MLP with two hidden layers of 256 ReLU neurons, softmax over the 64 beams, cross-entropy loss, Adam optimiser, early stopping. Inputs: the probe-beam RSRPs (dBm), and for the position-aided version the vehicle's x, y and velocity.

## 7. Changing parameters

All parameters are in `config.py`. Either edit the default there, or override it in code:

```python
from config import Config
cfg = Config(n_measured=16, tx_power_dbm=10, report_delay_s=0.08, hidden_layers=(128,))
```

Examples:

| To study | Change |
| --- | --- |
| More or fewer probe beams | `n_measured` (must divide `n_beams`: 2, 4, 8, 16, 32) |
| A larger array / finer beams | `n_antennas` and `n_beams` (keep them equal) |
| Weaker signal | `tx_power_dbm` |
| Longer feedback delay | `report_delay_s` |
| Other speeds | `speed_kmh` |
| Network size | `hidden_layers`, `learning_rate`, `max_epochs` |
| Dataset size | `n_train`, `n_test` |
| Train in all weathers | `weather="mixed"` |
| Another carrier frequency | `fc`, together with `rain_k` and `rain_alpha` from ITU-R P.838 |

## 8. References

1. A. Ravi, D. Gupta, P. Priyanshu, V. Singh and P. Kumar, "SwitchConvNet: Deep learning framework for mobility-aware spatial beam prediction in beyond 5G and 6G systems," *IEEE Trans. Veh. Technol.*, 2026.
2. Y. Jin et al., "Generalizable and robust beam prediction for 6G networks: A deep-learning framework with positioning feature fusion," *IEEE Trans. Netw. Sci. Eng.*, vol. 13, 2026.
3. A. Alkhateeb et al., "Deep learning coordinated beamforming for highly-mobile millimeter wave systems," *IEEE Access*, 2018.
4. ITU-R P.840, "Attenuation due to clouds and fog."
5. ITU-R P.838, "Specific attenuation model for rain for use in prediction methods."
