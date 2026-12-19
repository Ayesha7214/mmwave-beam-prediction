"""
model.py - the deep-learning beam predictor.

A multilayer perceptron (MLP) classifier:
    input  : RSRP of the n_measured beams (+ vehicle x, y, v)
    hidden : cfg.hidden_layers, ReLU activation
    output : one probability per beam (softmax over the n_beams classes)
Training minimises the cross-entropy between the predicted probabilities and
the true best beam, with the Adam optimiser. 10% of the training data is held
out, and training stops when its accuracy stops improving (early stopping).
The inputs are standardised first (zero mean, unit variance per feature).
"""
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class BeamPredictor:
    def __init__(self, cfg):
        self.n_beams = cfg.n_beams
        self.net = make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=cfg.hidden_layers,
                          activation="relu",
                          solver="adam",
                          learning_rate_init=cfg.learning_rate,
                          batch_size=256,
                          max_iter=cfg.max_epochs,
                          early_stopping=True,
                          validation_fraction=0.1,
                          n_iter_no_change=8,
                          random_state=cfg.seed),
        )

    def fit(self, features, best_beam):
        self.net.fit(features, best_beam)
        return self

    def scores(self, features):
        """Probability of each of the n_beams beams being the best: (n, n_beams).
        Beams never seen as 'best' in training get probability 0."""
        proba = self.net.predict_proba(features)
        full = np.zeros((features.shape[0], self.n_beams))
        full[:, self.net[-1].classes_] = proba
        return full

    @property
    def epochs_run(self):
        return self.net[-1].n_iter_
