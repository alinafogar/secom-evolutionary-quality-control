"""Small shared utilities for the SECOM experiments."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


def load_secom(data_dir="data/raw"):
    """Load measurements and encode fail as 1, pass as 0."""
    data_dir = Path(data_dir)
    X = pd.read_csv(data_dir / "secom.data", sep=r"\s+", header=None, na_values="NaN")
    original_labels = pd.read_csv(
        data_dir / "secom_labels.data", sep=r"\s+", header=None, usecols=[0]
    )[0]
    y = (original_labels == 1).astype(int)
    return X, y


class FoldLocalFeatureFilter(BaseEstimator, TransformerMixin):
    """Drop highly missing and constant columns using only the fitted rows."""

    def __init__(self, max_missing_fraction=0.5):
        self.max_missing_fraction = max_missing_fraction

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        if values.ndim != 2:
            raise ValueError("X must be a two-dimensional feature matrix")

        self.n_features_in_ = values.shape[1]
        missing_fraction = np.isnan(values).mean(axis=0)
        nonconstant = np.array([
            np.unique(column[~np.isnan(column)]).size > 1
            for column in values.T
        ])
        self.support_ = (missing_fraction <= self.max_missing_fraction) & nonconstant
        self.feature_indices_ = np.flatnonzero(self.support_)
        if not self.support_.any():
            raise ValueError("The fold-local filter removed every feature")
        return self

    def transform(self, X):
        check_is_fitted(self, "support_")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of columns than the fitted data")
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, self.support_]
        return np.asarray(X)[:, self.support_]

    def get_support(self):
        check_is_fitted(self, "support_")
        return self.support_.copy()


def make_preprocessing(scale=True, max_missing_fraction=0.5):
    """Build preprocessing that can be fitted safely inside each CV fold."""
    steps = [
        ("filter", FoldLocalFeatureFilter(max_missing_fraction=max_missing_fraction)),
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def balanced_error_rate(y_true, y_pred):
    """Average false-negative and false-positive rates."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    positive = y_true == 1
    negative = y_true == 0
    fnr = np.mean(y_pred[positive] == 0) if positive.any() else 0.0
    fpr = np.mean(y_pred[negative] == 1) if negative.any() else 0.0
    return 0.5 * (fnr + fpr)


def cross_validated_fitness(
    mask,
    parameters,
    X,
    y,
    cv,
    feature_penalty=0.1,
    max_missing_fraction=0.5,
):
    """Evaluate one mask and parameter vector on fixed development CV folds."""
    from sklearn.linear_model import LogisticRegression

    mask = np.asarray(mask, dtype=bool)
    parameters = np.asarray(parameters, dtype=float)
    if mask.ndim != 1 or mask.size != X.shape[1] or not mask.any():
        raise ValueError("mask must select at least one of the original features")
    if parameters.shape != (3,):
        raise ValueError("parameters must be [log10(C), positive_weight, threshold]")

    log10_c, positive_weight, threshold = parameters
    C = 10.0 ** log10_c
    fold_ber = []

    for train_index, validation_index in cv.split(X, y):
        X_train = X.iloc[train_index, mask]
        X_validation = X.iloc[validation_index, mask]
        y_train = y.iloc[train_index]
        y_validation = y.iloc[validation_index]

        feature_filter = FoldLocalFeatureFilter(max_missing_fraction)
        feature_filter.fit(X_train)
        if not feature_filter.get_support().any():
            fold_ber.append(1.0)
            continue

        X_train = feature_filter.transform(X_train)
        X_validation = feature_filter.transform(X_validation)
        imputer = SimpleImputer(strategy="median")
        X_train = imputer.fit_transform(X_train)
        X_validation = imputer.transform(X_validation)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_validation = scaler.transform(X_validation)

        model = LogisticRegression(
            C=C,
            l1_ratio=0.0,
            class_weight={0: 1.0, 1: float(positive_weight)},
            max_iter=3000,
        )
        model.fit(X_train, y_train)
        probability = model.predict_proba(X_validation)[:, 1]
        prediction = (probability >= threshold).astype(int)
        fold_ber.append(balanced_error_rate(y_validation, prediction))

    return float(np.mean(fold_ber) + feature_penalty * mask.mean())
