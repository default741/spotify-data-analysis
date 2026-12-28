"""Stages 6 and 7: the six models and their search spaces."""

from typing import Any

from scipy.stats import loguniform, randint, uniform
from sklearn.base import RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

REFERENCE = "median_predictor"


def baseline_models(seed: int) -> dict[str, RegressorMixin]:
    """Return the reference and the six models with standard settings."""
    return {
        REFERENCE: DummyRegressor(strategy="median"),
        "ridge": Ridge(),
        "nearest_neighbours": KNeighborsRegressor(),
        "support_vector": SVR(),
        "decision_tree": DecisionTreeRegressor(random_state=seed),
        "random_forest": RandomForestRegressor(300, random_state=seed),
        "gradient_boosting": GradientBoostingRegressor(random_state=seed),
    }


def search_space(name: str) -> dict[str, Any]:
    """Return the settings to sample for one model.

    All six models have a space, because the top three are not known in advance.
    """
    spaces: dict[str, dict[str, Any]] = {
        "ridge": {"alpha": loguniform(1e-2, 1e3)},
        "nearest_neighbours": {
            "n_neighbors": randint(2, 41),
            "weights": ["uniform", "distance"],
            "p": [1, 2],
        },
        "support_vector": {
            "C": loguniform(1e-1, 1e2),
            "epsilon": loguniform(1e-2, 5e-1),
            "gamma": loguniform(1e-4, 1e-1),
        },
        "decision_tree": {
            "max_depth": randint(2, 16),
            "min_samples_leaf": randint(1, 41),
        },
        "random_forest": {
            "max_depth": [None, 6, 10, 15],
            "max_features": uniform(0.15, 0.85),
            "min_samples_leaf": randint(1, 11),
        },
        "gradient_boosting": {
            "n_estimators": randint(100, 801),
            "learning_rate": loguniform(1e-2, 2e-1),
            "max_depth": randint(2, 6),
            "min_samples_leaf": randint(1, 31),
            "subsample": uniform(0.5, 0.5),
            "max_features": uniform(0.2, 0.8),
        },
    }
    return {f"model__{key}": value for key, value in spaces[name].items()}
