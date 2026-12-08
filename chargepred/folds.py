"""Vehicle-stratified, segment-grouped K-fold splitter (Section III-F, Fig. 6).

GroupKFold on seg_uid is run inside each vehicle, and sub-folds with the same index are
merged. Every validation fold therefore holds about 1/n of the segments of each vehicle
(an 80:20 train-test ratio per vehicle for n = 5), and no segment is split across folds.
The interface follows sklearn *KFold. X must be the samples table with a 'veh' column.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupKFold


class StratifiedByVehicleGroupKFold:
    def __init__(self, n_splits: int, veh_col: str = 'veh'):
        self.n_splits = n_splits
        self.veh_col = veh_col

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        veh = np.asarray(X[self.veh_col])
        groups = np.asarray(groups)
        idx = np.arange(len(X))
        seg_fold = np.full(len(X), -1, dtype=int)
        # GroupKFold on seg_uid inside each vehicle
        for v in np.unique(veh):
            sub = idx[veh == v]
            gkf = GroupKFold(n_splits=self.n_splits)
            for f, (_, va) in enumerate(gkf.split(sub, groups=groups[sub])):
                seg_fold[sub[va]] = f
        if (seg_fold < 0).any():
            raise RuntimeError('some samples have no fold (a vehicle has fewer segments than n_splits?)')
        for f in range(self.n_splits):
            yield idx[seg_fold != f], idx[seg_fold == f]
