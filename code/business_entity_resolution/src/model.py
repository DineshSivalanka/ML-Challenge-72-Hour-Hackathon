"""LightGBM ML Matching Model wrapper for Business Entity Resolution."""

import os
import pickle
import numpy as np
import pandas as pd
from typing import Optional, Union

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    from sklearn.ensemble import HistGradientBoostingClassifier


class EntityMatcherModel:
    """Gradient boosted decision tree model wrapper for entity resolution candidate pair classification."""

    def __init__(
        self,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        max_depth: int = 6,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.feature_names = []
        self.optimal_threshold = 0.5

        if LIGHTGBM_AVAILABLE:
            self.model_type = "LightGBM (LGBMClassifier)"
            self.clf = lgb.LGBMClassifier(
                objective="binary",
                boosting_type="gbdt",
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                max_depth=self.max_depth,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                verbose=-1,
            )
        else:
            self.model_type = "Scikit-Learn (HistGradientBoostingClassifier)"
            self.clf = HistGradientBoostingClassifier(
                max_iter=self.n_estimators,
                learning_rate=self.learning_rate,
                max_leaf_nodes=self.num_leaves,
                max_depth=self.max_depth,
                random_state=self.random_state,
                verbose=0,
            )

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
        sample_weight: Optional[np.ndarray] = None,
        feature_names: Optional[list[str]] = None,
    ):
        """Train the pairwise classification model."""
        if isinstance(X, pd.DataFrame):
            self.feature_names = list(X.columns)
            X_arr = X.values
        else:
            X_arr = np.asarray(X)
            self.feature_names = feature_names or [f"feature_{i}" for i in range(X_arr.shape[1])]

        y_arr = np.asarray(y)

        if LIGHTGBM_AVAILABLE:
            if sample_weight is not None:
                self.clf.fit(X_arr, y_arr, sample_weight=sample_weight)
            else:
                self.clf.fit(X_arr, y_arr)
        else:
            if sample_weight is not None:
                self.clf.fit(X_arr, y_arr, sample_weight=sample_weight)
            else:
                self.clf.fit(X_arr, y_arr)

        return self

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Predict continuous probabilities P(match) for candidate pairs."""
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
        else:
            X_arr = np.asarray(X)
        probs = self.clf.predict_proba(X_arr)
        return probs[:, 1]

    def predict(self, X: Union[pd.DataFrame, np.ndarray], threshold: Optional[float] = None) -> np.ndarray:
        """Predict binary classification at given or optimal threshold."""
        tau = threshold if threshold is not None else self.optimal_threshold
        probs = self.predict_proba(X)
        return (probs >= tau).astype(np.int32)

    def get_feature_importances(self) -> dict[str, float]:
        """Extract feature importances sorted descending."""
        if not self.feature_names:
            return {}
        if LIGHTGBM_AVAILABLE:
            importances = self.clf.feature_importances_
        else:
            importances = getattr(self.clf, "feature_importances_", np.zeros(len(self.feature_names)))
        
        feat_imp = {name: float(imp) for name, imp in zip(self.feature_names, importances)}
        return dict(sorted(feat_imp.items(), key=lambda x: x[1], reverse=True))

    def save(self, file_path: str):
        """Save model checkpoint."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        payload = {
            "model_type": self.model_type,
            "feature_names": self.feature_names,
            "optimal_threshold": self.optimal_threshold,
            "hyperparameters": {
                "n_estimators": self.n_estimators,
                "learning_rate": self.learning_rate,
                "num_leaves": self.num_leaves,
                "max_depth": self.max_depth,
                "subsample": self.subsample,
                "colsample_bytree": self.colsample_bytree,
                "random_state": self.random_state,
            },
            "clf": self.clf,
        }
        with open(file_path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, file_path: str) -> "EntityMatcherModel":
        """Load model checkpoint."""
        with open(file_path, "rb") as f:
            payload = pickle.load(f)
        obj = cls(
            n_estimators=payload["hyperparameters"]["n_estimators"],
            learning_rate=payload["hyperparameters"]["learning_rate"],
            num_leaves=payload["hyperparameters"]["num_leaves"],
            max_depth=payload["hyperparameters"]["max_depth"],
            subsample=payload["hyperparameters"]["subsample"],
            colsample_bytree=payload["hyperparameters"]["colsample_bytree"],
            random_state=payload["hyperparameters"]["random_state"],
        )
        obj.model_type = payload["model_type"]
        obj.feature_names = payload["feature_names"]
        obj.optimal_threshold = payload["optimal_threshold"]
        obj.clf = payload["clf"]
        return obj
