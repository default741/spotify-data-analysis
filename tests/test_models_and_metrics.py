import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor as LibraryForest
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.tree import DecisionTreeRegressor as LibraryTree

from spotify_streams import metrics
from spotify_streams.models import (
    DecisionTreeRegressor,
    LinearRegression,
    NeuralNetworkRegressor,
    RandomForestRegressor,
)


@pytest.fixture
def problem():
    rng = np.random.RandomState(3)
    features = rng.uniform(size=(200, 4))
    target = features @ [0.5, -0.2, 0.0, 0.3] + 0.1 + rng.normal(0, 0.02, 200)
    return features, target


def test_metrics_match_scikit_learn(problem):
    _, actual = problem
    predicted = actual + np.linspace(-0.1, 0.2, len(actual))
    assert metrics.r_squared(actual, predicted) == pytest.approx(
        r2_score(actual, predicted)
    )
    assert metrics.mae(actual, predicted) == pytest.approx(
        mean_absolute_error(actual, predicted)
    )
    assert metrics.rmse(actual, predicted) ** 2 == pytest.approx(
        metrics.mse(actual, predicted)
    )
    with pytest.raises(ValueError, match="shape"):
        metrics.mse(actual, actual[:-1])


def test_gradient_descent_reaches_the_ridge_solution(problem):
    features, target = problem
    model = LinearRegression(np.random.RandomState(0), penalise_intercept=False)
    model.fit(features, target)
    library = Ridge(alpha=1.0).fit(features, target)
    assert model.coef == pytest.approx(library.coef_, abs=1e-6)
    assert model.intercept == pytest.approx(library.intercept_, abs=1e-6)


def test_linear_updates_match_the_original_loop(problem):
    features, target = problem
    rng = np.random.RandomState(5)
    coef, intercept = rng.uniform(size=4), rng.uniform()
    for _ in range(50):
        error = features @ coef + intercept - target
        coef_step = 0.1 * 2 / 200 * (features.T @ error + coef)
        intercept -= 0.1 * 2 / 200 * (error.sum() + intercept)
        coef = coef - coef_step
    model = LinearRegression(np.random.RandomState(5), num_iterations=50)
    model.fit(features, target)
    assert model.coef == pytest.approx(coef, abs=1e-12)
    assert model.intercept == pytest.approx(intercept, abs=1e-12)


def test_linear_regression_reports_divergence(problem):
    model = LinearRegression(np.random.RandomState(0), learning_rate=50)
    with pytest.raises(ValueError, match="diverged"):
        model.fit(*problem)


def test_network_gradients_match_finite_differences(problem):
    features, target = problem[0], problem[1].reshape(-1, 1)
    model = NeuralNetworkRegressor(np.random.RandomState(2), [5, 4], 0.1, 0)
    model.fit(features, target)

    def loss() -> float:
        return float(np.mean((target.ravel() - model.predict(features)) ** 2))

    for weight, gradient in zip(
        model.weights, model.gradients(features, target), strict=True
    ):
        for position in ((0, 0), (1, 0)):
            weight[position] += 1e-6
            above = loss()
            weight[position] -= 2e-6
            below = loss()
            weight[position] += 1e-6
            assert gradient[position] == pytest.approx((above - below) / 2e-6, abs=1e-6)


def test_rounding_gradients_stops_the_original_network(problem):
    features, target = problem
    fixed = NeuralNetworkRegressor(np.random.RandomState(0), [8], 0.05, 3000)
    assert metrics.r_squared(target, fixed.fit(*problem).predict(features)) > 0.8
    model = NeuralNetworkRegressor(np.random.RandomState(0), [8], 0.05, 0, True)
    model.fit(features, target)
    near = model.predict(features).reshape(-1, 1) + 0.4
    assert all(np.all(g == 0) for g in model.gradients(features, near))


def test_tree_matches_scikit_learn(problem):
    features, target = problem
    tree = DecisionTreeRegressor(max_depth=4, min_samples_split=2)
    library = LibraryTree(max_depth=4, min_samples_leaf=2, random_state=0)
    ours = tree.fit(features, target).predict(features)
    assert ours == pytest.approx(library.fit(features, target).predict(features))


def test_forest_performs_like_scikit_learn(problem):
    features, target = problem
    train, test = slice(0, 150), slice(150, None)
    forest = RandomForestRegressor(np.random.RandomState(0), n_estimators=50)
    library = LibraryForest(50, max_depth=5, min_samples_leaf=2, random_state=0)
    ours = forest.fit(features[train], target[train]).predict(features[test])
    theirs = library.fit(features[train], target[train]).predict(features[test])
    difference = metrics.r_squared(target[test], ours) - metrics.r_squared(
        target[test], theirs
    )
    assert abs(difference) < 0.05


@pytest.mark.parametrize(
    "model",
    [
        LinearRegression(np.random.RandomState(0)),
        NeuralNetworkRegressor(np.random.RandomState(0), [2], 0.1, 1),
        DecisionTreeRegressor(),
        RandomForestRegressor(np.random.RandomState(0)),
    ],
)
def test_models_must_be_fitted_first(model):
    with pytest.raises(ValueError, match="not fitted"):
        model.predict(np.ones((1, 2)))
