"""Initial yield curve (Nelson-Siegel) used to calibrate the Hull-White model."""

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class NelsonSiegelCurve:
    """Continuously compounded zero curve with an analytic instantaneous forward.

    z(t) = b0 + b1 * L(t) + b2 * (L(t) - exp(-t/tau)),  L(t) = (1 - exp(-t/tau)) / (t/tau)
    f(0, t) = b0 + b1 * exp(-t/tau) + b2 * (t/tau) * exp(-t/tau)
    """

    beta0: float = 0.030
    beta1: float = -0.010
    beta2: float = 0.010
    tau: float = 2.0

    def zero_rate(self, t):
        t = np.asarray(t, dtype=float)
        x = np.maximum(t, 1e-10) / self.tau
        loading = (1.0 - np.exp(-x)) / x
        return self.beta0 + self.beta1 * loading + self.beta2 * (loading - np.exp(-x))

    def discount(self, t):
        """Market discount factor P(0, t)."""
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero_rate(t) * t)

    def forward(self, t):
        """Instantaneous forward rate f(0, t)."""
        t = np.asarray(t, dtype=float)
        x = t / self.tau
        return self.beta0 + self.beta1 * np.exp(-x) + self.beta2 * x * np.exp(-x)

    def shifted(self, shift):
        """Parallel shift of the whole curve (e.g. shift=0.001 for +10 bp)."""
        return replace(self, beta0=self.beta0 + shift)
