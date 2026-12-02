"""Exposure profiles from simulated mark-to-market values."""

from dataclasses import dataclass

import numpy as np


@dataclass
class ExposureProfile:
    times: np.ndarray
    ee: np.ndarray  # expected exposure E[max(V, 0)]
    ene: np.ndarray  # expected negative exposure E[max(-V, 0)]
    pfe: np.ndarray  # potential future exposure (quantile of max(V, 0))
    discounted_epe: np.ndarray  # E[D(0,t) max(V, 0)]  -> CVA / FCA
    discounted_ene: np.ndarray  # E[D(0,t) max(-V, 0)] -> DVA / FBA

    @property
    def peak_pfe(self):
        return float(self.pfe.max())


def exposure_profile(times, values, discount, quantile=0.95) -> ExposureProfile:
    positive = np.maximum(values, 0.0)
    negative = np.maximum(-values, 0.0)
    return ExposureProfile(
        times=np.asarray(times, dtype=float),
        ee=positive.mean(axis=0),
        ene=negative.mean(axis=0),
        pfe=np.quantile(positive, quantile, axis=0),
        discounted_epe=(discount * positive).mean(axis=0),
        discounted_ene=(discount * negative).mean(axis=0),
    )
