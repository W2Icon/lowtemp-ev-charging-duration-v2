"""Power normalization and optional feature scaling.

Power is normalized by the charger power rating, y = P / P_rated (charger utilization),
which needs no fitted parameters. Optional feature scaling is fitted on the training
fold only.
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from . import config


class Normalizer:
    def __init__(self, e_cap: dict[str, float]):
        self.e_cap = e_cap
        self.scaler: StandardScaler | None = None

    def fit(self, train_features: np.ndarray) -> 'Normalizer':
        if config.USE_FEATURE_SCALING:
            self.scaler = StandardScaler().fit(train_features)
        return self

    def norm_power(self, p, tier_kw: float):
        """kW -> charger utilization, divided by the charger power rating of the segment."""
        return p / tier_kw

    def to_crate(self, veh: str, tier_kw: float) -> float:
        """Factor P_rated / E_cap that converts utilization back to C-rate for the duration integration."""
        return tier_kw / self.e_cap[veh]

    def transform_feat(self, features: np.ndarray) -> np.ndarray:
        if config.USE_FEATURE_SCALING and self.scaler is not None:
            return self.scaler.transform(features)
        return features
