"""A small fully connected neural network with ReLU activations."""

import numpy as np


class NeuralNetworkRegressor:
    """Network trained by full-batch gradient descent on squared error.

    Like the original, the layers have no bias terms.
    """

    def __init__(
        self,
        rng: np.random.RandomState,
        hidden_layers: list[int],
        learning_rate: float,
        epochs: int,
        original: bool = False,
    ) -> None:
        """Store the settings.

        Args:
            rng: Source of the random starting weights.
            hidden_layers: Number of units in each hidden layer.
            learning_rate: Step size of each update.
            epochs: Number of passes over the training data.
            original: Reproduce the original code, which starts from large weights
                and rounds gradients to two decimals. The rounding turns small
                gradients into zero, so the network stops learning.
        """
        self.rng = rng
        self.hidden_layers = hidden_layers
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.original = original
        self.weights: list[np.ndarray] = []

    def _round(self, gradient: np.ndarray) -> np.ndarray:
        return np.round(gradient, 2) if self.original else gradient

    def _start_weights(self, inputs: int) -> None:
        sizes = [inputs, *self.hidden_layers, 1]
        self.weights = []
        for before, after in zip(sizes[:-1], sizes[1:], strict=True):
            # He initialisation keeps the signal at a stable size in ReLU layers.
            scale = 1.0 if self.original else np.sqrt(2 / before)
            self.weights.append(self.rng.normal(size=(before, after)) * scale)

    def _forward(self, features: np.ndarray) -> list[np.ndarray]:
        """Return the input followed by the output of every layer."""
        layers = [features]
        for weight in self.weights[:-1]:
            layers.append(np.maximum(layers[-1] @ weight, 0))
        layers.append(layers[-1] @ self.weights[-1])
        return layers

    def gradients(self, features: np.ndarray, target: np.ndarray) -> list[np.ndarray]:
        """Compute the gradient of the loss for every weight matrix.

        Args:
            features: Scaled feature matrix.
            target: Scaled target as a single column.

        Returns:
            One gradient per weight matrix, from input to output.
        """
        layers = self._forward(features)
        signal = self._round(-2 * (target - layers[-1]) / len(features))
        result = [layers[-2].T @ signal]
        for index in range(len(self.weights) - 1, 0, -1):
            signal = self._round(signal @ self.weights[index].T)
            signal = np.where(layers[index] > 0, signal, 0)
            result.insert(0, layers[index - 1].T @ signal)
        return result

    def fit(self, features: np.ndarray, target: np.ndarray) -> "NeuralNetworkRegressor":
        """Train the network.

        Args:
            features: Scaled feature matrix, one row per song.
            target: Scaled target vector.

        Returns:
            The fitted model.
        """
        features = np.asarray(features, dtype=float)
        column = np.asarray(target, dtype=float).reshape(-1, 1)
        self._start_weights(features.shape[1])
        for _ in range(self.epochs):
            gradients = self.gradients(features, column)
            for weight, gradient in zip(self.weights, gradients, strict=True):
                weight -= self.learning_rate * gradient
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict the scaled target for each row."""
        if not self.weights:
            raise ValueError("Model not fitted. Call fit() first.")
        return self._forward(np.asarray(features, dtype=float))[-1].ravel()
