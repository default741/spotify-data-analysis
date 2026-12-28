"""Linear regression trained by full-batch gradient descent."""

import numpy as np


class LinearRegression:
    """Linear regression with an L2 penalty, as in the original assignment.

    The penalty is divided by the number of samples, so its effect shrinks as the
    training set grows.
    """

    def __init__(
        self,
        rng: np.random.RandomState,
        learning_rate: float = 0.1,
        num_iterations: int = 8000,
        l2: float = 1.0,
        penalise_intercept: bool = True,
    ) -> None:
        """Store the settings.

        Args:
            rng: Source of the random starting weights.
            learning_rate: Step size of each update.
            num_iterations: Number of updates.
            l2: Strength of the L2 penalty.
            penalise_intercept: Whether to shrink the intercept too. The original
                assignment did; the usual definition does not.
        """
        self.rng = rng
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.l2 = l2
        self.penalise_intercept = penalise_intercept
        self.coef: np.ndarray | None = None
        self.intercept = 0.0

    def fit(self, features: np.ndarray, target: np.ndarray) -> "LinearRegression":
        """Train the model.

        The gradient needs the data only through a few sums of products. Computing
        them once gives the same updates as the original loop, only faster.

        Args:
            features: Scaled feature matrix, one row per song.
            target: Scaled target vector.

        Returns:
            The fitted model.

        Raises:
            ValueError: If the inputs differ in length or training diverges.
        """
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        if len(features) != len(target):
            raise ValueError("Features and target must have the same length.")

        count, width = features.shape
        # The intercept is treated as the weight of a constant column of ones.
        columns = np.column_stack([features, np.ones(count)])
        penalty = np.full(width + 1, self.l2)
        if not self.penalise_intercept:
            penalty[-1] = 0.0
        curvature = columns.T @ columns + np.diag(penalty)
        products = columns.T @ target
        step = self.learning_rate * 2 / count

        weights = np.append(self.rng.uniform(size=width), self.rng.uniform())
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(self.num_iterations):
                weights = weights - step * (curvature @ weights - products)

        if not np.all(np.isfinite(weights)):
            raise ValueError("Training diverged. Use a smaller learning rate.")
        self.coef = weights[:-1]
        self.intercept = float(weights[-1])
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict the scaled target for each row."""
        if self.coef is None:
            raise ValueError("Model not fitted. Call fit() first.")
        return np.asarray(features, dtype=float) @ self.coef + self.intercept
