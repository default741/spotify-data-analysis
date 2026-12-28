"""Stage 5: imputation, encoding, scaling and selection inside a pipeline."""

import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectFpr, SelectFromModel, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from spotify_streams.pipeline.features import CATEGORICAL

SELECTORS = ("all_features", "significant_only", "lasso", "forest_importance")


def make_preprocessor(columns: list[str], scale: bool = True) -> ColumnTransformer:
    """Create the steps that turn a table into numbers.

    Args:
        columns: Features to use.
        scale: Whether to standardise the numeric features.

    Returns:
        An unfitted transformer. Fitting it on training folds only is what keeps
        information about held-out songs out of the model.
    """
    numeric = [name for name in columns if name not in CATEGORICAL]
    categorical = [name for name in columns if name in CATEGORICAL]
    steps: list[tuple] = [
        ("impute", SimpleImputer(strategy="median", add_indicator=True))
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    encoder = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformer = ColumnTransformer(
        [("numeric", Pipeline(steps), numeric), ("category", encoder, categorical)],
        verbose_feature_names_out=False,
    )
    return transformer.set_output(transform="pandas")


def make_selector(name: str, seed: int):
    """Create a feature selector.

    Args:
        name: One of `SELECTORS`.
        seed: Seed for the forest.

    Returns:
        An unfitted selector, or "passthrough" to keep everything.
    """
    if name == "all_features":
        return "passthrough"
    if name == "significant_only":
        return SelectFpr(f_regression, alpha=0.05)
    if name == "lasso":
        return SelectFromModel(Lasso(alpha=0.01), threshold=1e-8)
    if name == "forest_importance":
        forest = RandomForestRegressor(100, random_state=seed)
        return SelectFromModel(forest, threshold="median")
    raise ValueError(f"Unknown selector: {name}")


def make_pipeline(
    model: RegressorMixin,
    columns: list[str],
    selector: str = "all_features",
    scale: bool = True,
    seed: int = 0,
) -> Pipeline:
    """Join preprocessing, selection and model into one estimator."""
    return Pipeline(
        [
            ("prepare", make_preprocessor(columns, scale)),
            ("select", make_selector(selector, seed)),
            ("model", model),
        ]
    )


def selected_names(pipeline: Pipeline, songs: pd.DataFrame) -> list[str]:
    """Return the features a fitted pipeline passes to its model."""
    names = pipeline["prepare"].get_feature_names_out()
    if pipeline["select"] == "passthrough":
        return list(names)
    return list(names[pipeline["select"].get_support()])
