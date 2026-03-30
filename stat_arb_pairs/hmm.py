from __future__ import annotations

import math

import numpy as np


def _logsumexp(values: np.ndarray) -> float:
    maximum = float(np.max(values))
    return maximum + float(np.log(np.exp(values - maximum).sum()))


class GaussianHMM:
    def __init__(self, n_states: int = 2, n_iter: int = 25, seed: int = 0) -> None:
        self.n_states = n_states
        self.n_iter = n_iter
        self.rng = np.random.default_rng(seed)
        self.start_prob: np.ndarray | None = None
        self.transition: np.ndarray | None = None
        self.means: np.ndarray | None = None
        self.vars: np.ndarray | None = None

    def _initialize(self, x: np.ndarray) -> None:
        n_features = x.shape[1]
        self.start_prob = np.full(self.n_states, 1.0 / self.n_states, dtype=float)
        self.transition = np.full((self.n_states, self.n_states), 1.0 / self.n_states, dtype=float)

        order = np.argsort(x[:, 0])
        splits = np.array_split(order, self.n_states)
        means = []
        vars_ = []
        for split in splits:
            cluster = x[split]
            means.append(cluster.mean(axis=0))
            vars_.append(np.maximum(cluster.var(axis=0) + 1e-4, 1e-4))
        self.means = np.vstack(means)
        self.vars = np.vstack(vars_)

    def _log_emission(self, x: np.ndarray) -> np.ndarray:
        assert self.means is not None
        assert self.vars is not None
        out = np.zeros((len(x), self.n_states), dtype=float)
        for state in range(self.n_states):
            diff = x - self.means[state]
            log_det = np.log(self.vars[state]).sum()
            quad = ((diff * diff) / self.vars[state]).sum(axis=1)
            out[:, state] = -0.5 * (log_det + quad + x.shape[1] * math.log(2.0 * math.pi))
        return out

    def fit(self, x: np.ndarray) -> "GaussianHMM":
        data = np.asarray(x, dtype=float)
        if data.ndim != 2 or len(data) < self.n_states * 5:
            raise ValueError("Expected a 2D feature matrix with enough samples.")
        self._initialize(data)
        assert self.start_prob is not None
        assert self.transition is not None

        for _ in range(self.n_iter):
            log_emission = self._log_emission(data)
            log_start = np.log(np.maximum(self.start_prob, 1e-12))
            log_trans = np.log(np.maximum(self.transition, 1e-12))

            alpha = np.zeros_like(log_emission)
            alpha[0] = log_start + log_emission[0]
            for t in range(1, len(data)):
                for j in range(self.n_states):
                    alpha[t, j] = log_emission[t, j] + _logsumexp(alpha[t - 1] + log_trans[:, j])

            beta = np.zeros_like(log_emission)
            for t in range(len(data) - 2, -1, -1):
                for i in range(self.n_states):
                    beta[t, i] = _logsumexp(log_trans[i] + log_emission[t + 1] + beta[t + 1])

            log_likelihood = _logsumexp(alpha[-1])
            gamma = np.exp(alpha + beta - log_likelihood)
            xi = np.zeros((len(data) - 1, self.n_states, self.n_states), dtype=float)
            for t in range(len(data) - 1):
                for i in range(self.n_states):
                    for j in range(self.n_states):
                        xi[t, i, j] = math.exp(
                            alpha[t, i]
                            + log_trans[i, j]
                            + log_emission[t + 1, j]
                            + beta[t + 1, j]
                            - log_likelihood
                        )

            self.start_prob = gamma[0] / gamma[0].sum()
            transition = xi.sum(axis=0)
            transition /= np.maximum(transition.sum(axis=1, keepdims=True), 1e-12)
            self.transition = transition

            weights = np.maximum(gamma.sum(axis=0), 1e-12)
            self.means = (gamma.T @ data) / weights[:, None]
            centered = data[:, None, :] - self.means[None, :, :]
            weighted_var = (gamma[:, :, None] * centered * centered).sum(axis=0) / weights[:, None]
            self.vars = np.maximum(weighted_var, 1e-4)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        data = np.asarray(x, dtype=float)
        if any(value is None for value in (self.start_prob, self.transition, self.means, self.vars)):
            raise RuntimeError("Model must be fit before prediction.")
        log_emission = self._log_emission(data)
        log_start = np.log(np.maximum(self.start_prob, 1e-12))
        log_trans = np.log(np.maximum(self.transition, 1e-12))

        delta = np.zeros_like(log_emission)
        psi = np.zeros_like(log_emission, dtype=int)
        delta[0] = log_start + log_emission[0]
        for t in range(1, len(data)):
            for j in range(self.n_states):
                scores = delta[t - 1] + log_trans[:, j]
                psi[t, j] = int(np.argmax(scores))
                delta[t, j] = scores[psi[t, j]] + log_emission[t, j]

        states = np.zeros(len(data), dtype=int)
        states[-1] = int(np.argmax(delta[-1]))
        for t in range(len(data) - 2, -1, -1):
            states[t] = psi[t + 1, states[t + 1]]
        return states
