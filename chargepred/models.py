"""Pluggable regressors for the power models (LightGBM, XGBoost, sklearn HistGBDT)."""
from __future__ import annotations

import numpy as np

from . import config


class Regressor:
    """Interface: fit(X_tr, y_tr, eval_set) with early stopping, predict(X)."""

    def fit(self, X_tr, y_tr, eval_set):
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        raise NotImplementedError


class LGBMRegressorWrap(Regressor):
    def __init__(self, **params):
        import lightgbm as lgb
        self._lgb = lgb
        self.model = lgb.LGBMRegressor(**{**config.LGBM_PARAMS, **params})

    def fit(self, X_tr, y_tr, eval_set):
        self.model.fit(X_tr, y_tr, eval_set=[eval_set], eval_metric='rmse',
                       callbacks=[self._lgb.early_stopping(
                           config.EARLY_STOPPING_ROUNDS, verbose=False)])
        return self

    def predict(self, X):
        return self.model.predict(X)


class XGBRegressorWrap(Regressor):
    def __init__(self, **params):
        from xgboost import XGBRegressor
        self.model = XGBRegressor(n_estimators=2000, learning_rate=0.05,
                                  random_state=config.SEED,
                                  early_stopping_rounds=config.EARLY_STOPPING_ROUNDS,
                                  **params)

    def fit(self, X_tr, y_tr, eval_set):
        self.model.fit(X_tr, y_tr, eval_set=[eval_set], verbose=False)
        return self

    def predict(self, X):
        return self.model.predict(X)


class HistGBDTWrap(Regressor):
    def __init__(self, **params):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.model = HistGradientBoostingRegressor(
            max_iter=2000, early_stopping=True, random_state=config.SEED, **params)

    def fit(self, X_tr, y_tr, eval_set):
        self.model.fit(X_tr, y_tr)
        return self

    def predict(self, X):
        return self.model.predict(X)


_REGISTRY = {'lgbm': LGBMRegressorWrap, 'xgb': XGBRegressorWrap, 'hist': HistGBDTWrap}


def make_regressor(name: str = None, **params) -> Regressor:
    return _REGISTRY[name or config.MODEL_NAME](**params)
