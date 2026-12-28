"""Regression trees and a bagged forest.

The original forest crashed before producing a result, so this is a repaired
version of the same algorithm: every feature is tried at every split.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Node:
    """One node of a tree; a leaf has no children."""

    value: float
    feature: int = -1
    threshold: float = 0.0
    left: "Node | None" = None
    right: "Node | None" = None


class DecisionTreeRegressor:
    """Tree that picks the split with the largest variance reduction."""

    def __init__(self, max_depth: int = 5, min_samples_split: int = 2) -> None:
        """Store the settings.

        Args:
            max_depth: Largest number of splits between the root and a leaf.
            min_samples_split: Smallest node that may be split. As in the original
                code, each side of a split must also keep this many samples.
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root: Node | None = None

    def fit(self, features: np.ndarray, target: np.ndarray) -> "DecisionTreeRegressor":
        """Grow the tree on training data."""
        self.root = self._grow(np.asarray(features, float), np.asarray(target, float))
        return self

    def _best_split(
        self, features: np.ndarray, target: np.ndarray
    ) -> tuple[int, float] | None:
        """Find the best feature and threshold, or None if no split helps."""
        count = len(target)
        order = np.argsort(features, axis=0, kind="stable")
        ordered = np.take_along_axis(features, order, axis=0)
        sums = np.cumsum(target[order], axis=0)
        left_count = np.arange(1, count)[:, None]
        left_sum, total = sums[:-1], sums[-1]
        # Minimising variance is the same as maximising this score.
        score = left_sum**2 / left_count
        score += (total - left_sum) ** 2 / (count - left_count)
        allowed = ordered[1:] > ordered[:-1]
        allowed &= left_count >= self.min_samples_split
        allowed &= count - left_count >= self.min_samples_split
        score = np.where(allowed, score, -np.inf)
        row, column = np.unravel_index(np.argmax(score), score.shape)
        if score[row, column] <= total[column] ** 2 / count + 1e-12:
            return None
        return int(column), float(ordered[row, column])

    def _grow(self, features: np.ndarray, target: np.ndarray, depth: int = 0) -> Node:
        node = Node(value=float(target.mean()))
        if depth >= self.max_depth or len(target) < max(self.min_samples_split, 2):
            return node
        split = self._best_split(features, target)
        if split is None:
            return node
        node.feature, node.threshold = split
        left = features[:, node.feature] <= node.threshold
        node.left = self._grow(features[left], target[left], depth + 1)
        node.right = self._grow(features[~left], target[~left], depth + 1)
        return node

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict the target for each row."""
        if self.root is None:
            raise ValueError("Model not fitted. Call fit() first.")
        features = np.asarray(features, dtype=float)
        result = np.empty(len(features))
        stack = [(self.root, np.arange(len(features)))]
        while stack:
            node, rows = stack.pop()
            if node.left is None or node.right is None:
                result[rows] = node.value
                continue
            left = features[rows, node.feature] <= node.threshold
            stack.append((node.left, rows[left]))
            stack.append((node.right, rows[~left]))
        return result


class RandomForestRegressor:
    """Average of trees, each trained on a bootstrap sample."""

    def __init__(
        self,
        rng: np.random.RandomState,
        n_estimators: int = 100,
        max_depth: int = 5,
        min_samples_split: int = 2,
    ) -> None:
        """Store the settings.

        Args:
            rng: Source of the bootstrap samples.
            n_estimators: Number of trees.
            max_depth: Largest depth of each tree.
            min_samples_split: Smallest node that may be split.
        """
        self.rng = rng
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.trees: list[DecisionTreeRegressor] = []

    def fit(self, features: np.ndarray, target: np.ndarray) -> "RandomForestRegressor":
        """Train every tree on its own bootstrap sample."""
        features = np.asarray(features, dtype=float)
        target = np.asarray(target, dtype=float)
        self.trees = []
        for _ in range(self.n_estimators):
            rows = self.rng.choice(len(target), len(target), replace=True)
            tree = DecisionTreeRegressor(self.max_depth, self.min_samples_split)
            self.trees.append(tree.fit(features[rows], target[rows]))
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Return the average prediction of all trees."""
        if not self.trees:
            raise ValueError("Model not fitted. Call fit() first.")
        return np.mean([tree.predict(features) for tree in self.trees], axis=0)
