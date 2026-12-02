"""One-factor Hull-White short-rate model fitted to the initial curve.

dr(t) = (theta(t) - a r(t)) dt + sigma dW(t)

We simulate the Ornstein-Uhlenbeck part x(t) = r(t) - alpha(t) exactly
(no discretisation error), where alpha(t) makes the model reprice P(0, T).
"""

from dataclasses import dataclass

import numpy as np

from .curve import NelsonSiegelCurve


@dataclass(frozen=True)
class HullWhite:
    a: float  # mean-reversion speed
    sigma: float  # short-rate volatility (absolute, e.g. 0.01 = 100 bp)
    curve: NelsonSiegelCurve

    def B(self, t, T):
        return (1.0 - np.exp(-self.a * (T - t))) / self.a

    def alpha(self, t):
        t = np.asarray(t, dtype=float)
        return self.curve.forward(t) + self.sigma**2 / (2.0 * self.a**2) * (1.0 - np.exp(-self.a * t)) ** 2

    def bond_price(self, t, T, r):
        """Zero-coupon bond price P(t, T) given the short rate r(t) (scalar or array of paths)."""
        B = self.B(t, T)
        log_A = (
            np.log(self.curve.discount(T) / self.curve.discount(t))
            + B * self.curve.forward(t)
            - self.sigma**2 / (4.0 * self.a) * (1.0 - np.exp(-2.0 * self.a * t)) * B**2
        )
        return np.exp(log_A - B * r)

    def simulate(self, times, n_paths, seed=None, antithetic=True):
        """Simulate short-rate paths on the grid `times` (times[0] must be 0).

        Returns an array of shape (n_paths, len(times)).
        """
        times = np.asarray(times, dtype=float)
        rng = np.random.default_rng(seed)
        n_steps = len(times) - 1
        if antithetic:
            half = rng.standard_normal((n_paths // 2, n_steps))
            shocks = np.vstack([half, -half])
        else:
            shocks = rng.standard_normal((n_paths, n_steps))

        x = np.zeros((shocks.shape[0], len(times)))
        for i in range(n_steps):
            dt = times[i + 1] - times[i]
            decay = np.exp(-self.a * dt)
            std = self.sigma * np.sqrt((1.0 - np.exp(-2.0 * self.a * dt)) / (2.0 * self.a))
            x[:, i + 1] = x[:, i] * decay + std * shocks[:, i]
        return x + self.alpha(times)


def discount_factors(times, rates):
    """Path-wise stochastic discount factor D(0, t) = exp(-integral of r), trapezoidal rule."""
    dt = np.diff(times)
    increments = 0.5 * (rates[:, 1:] + rates[:, :-1]) * dt
    integral = np.concatenate([np.zeros((rates.shape[0], 1)), np.cumsum(increments, axis=1)], axis=1)
    return np.exp(-integral)
