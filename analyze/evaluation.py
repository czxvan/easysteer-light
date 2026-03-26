from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from .extraction import FeatureBundle


@dataclass
class LayerMetric:
    method: str
    layer: int
    train_acc: float
    test_acc: float


@dataclass
class LayerEvaluationResult:
    feature_bundle: FeatureBundle
    metrics: list[LayerMetric]
    artifacts: dict[tuple[str, int], dict[str, Any]] = field(default_factory=dict)

    @property
    def best_overall(self) -> LayerMetric:
        return max(self.metrics, key=lambda item: (item.test_acc, item.train_acc))

    def get_metrics_by_method(self) -> dict[str, list[LayerMetric]]:
        grouped: dict[str, list[LayerMetric]] = {}
        for metric in self.metrics:
            grouped.setdefault(metric.method, []).append(metric)
        for items in grouped.values():
            items.sort(key=lambda item: item.layer)
        return grouped

    def get_metric(self, method: str | None = None, layer: int | None = None) -> LayerMetric:
        if method is None and layer is None:
            return self.best_overall
        for metric in self.metrics:
            if metric.method == method and metric.layer == layer:
                return metric
        raise KeyError(f"Metric not found for method={method}, layer={layer}")

    def get_artifact(self, method: str | None = None, layer: int | None = None) -> dict[str, Any]:
        metric = self.get_metric(method=method, layer=layer)
        return self.artifacts[(metric.method, metric.layer)]

    def save_csv(self, output_path: str | Path) -> None:
        rows = [asdict(metric) for metric in self.metrics]
        with Path(output_path).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    def save_summary(self, output_path: str | Path) -> None:
        payload = {
            "best_overall": asdict(self.best_overall),
            "metrics": [asdict(metric) for metric in self.metrics],
        }
        Path(output_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class LayerEvaluator:
    def __init__(self, test_size: float = 0.3, seed: int = 42, methods: list[str] | None = None):
        self.test_size = test_size
        self.seed = seed
        self.methods = methods or ["diffmean", "pca_center"]

    def evaluate(self, feature_bundle: FeatureBundle) -> LayerEvaluationResult:
        labels = feature_bundle.labels
        if labels is None:
            raise ValueError("Layer evaluation requires a labeled binary dataset.")
        positive_indices = np.where(labels == 1)[0]
        negative_indices = np.where(labels == 0)[0]
        if len(positive_indices) != len(negative_indices):
            raise ValueError("Current evaluator expects equal numbers of positive and negative samples.")

        positive = feature_bundle.features[positive_indices]
        negative = feature_bundle.features[negative_indices]
        pair_indices = np.arange(len(positive_indices))
        train_pairs, test_pairs = train_test_split(
            pair_indices,
            test_size=self.test_size,
            random_state=self.seed,
            shuffle=True,
        )
        train_pairs = np.sort(train_pairs)
        test_pairs = np.sort(test_pairs)

        metrics: list[LayerMetric] = []
        artifacts: dict[tuple[str, int], dict[str, Any]] = {}
        for layer in range(feature_bundle.n_layers):
            pos_train = positive[train_pairs, layer, :]
            neg_train = negative[train_pairs, layer, :]
            pos_test = positive[test_pairs, layer, :]
            neg_test = negative[test_pairs, layer, :]

            for method in self.methods:
                direction = self._extract_direction(method, pos_train, neg_train)
                train_acc, threshold = self._evaluate_split(pos_train, neg_train, direction)
                test_acc, _ = self._evaluate_split(pos_test, neg_test, direction, threshold=threshold)

                metric = LayerMetric(
                    method=method,
                    layer=layer,
                    train_acc=float(train_acc),
                    test_acc=float(test_acc),
                )
                metrics.append(metric)
                artifacts[(method, layer)] = {
                    "direction": direction,
                    "threshold": float(threshold),
                }

        return LayerEvaluationResult(
            feature_bundle=feature_bundle,
            metrics=metrics,
            artifacts=artifacts,
        )

    def _extract_direction(self, method: str, pos_train: np.ndarray, neg_train: np.ndarray) -> np.ndarray:
        if method == "diffmean":
            direction = np.mean(pos_train, axis=0) - np.mean(neg_train, axis=0)
        elif method == "pca_center":
            pair_count = min(len(pos_train), len(neg_train))
            centers = (pos_train[:pair_count] + neg_train[:pair_count]) / 2.0
            centered = np.vstack([pos_train[:pair_count] - centers, neg_train[:pair_count] - centers])
            pca = PCA(n_components=1, random_state=self.seed)
            pca.fit(centered)
            direction = pca.components_[0]
        else:
            raise ValueError(f"Unsupported method: {method}")

        norm = np.linalg.norm(direction)
        if norm > 0:
            direction = direction / norm
        if np.mean(pos_train @ direction) < np.mean(neg_train @ direction):
            direction = -direction
        return direction.astype(np.float32)

    @staticmethod
    def _evaluate_split(
        pos_features: np.ndarray,
        neg_features: np.ndarray,
        direction: np.ndarray,
        threshold: float | None = None,
    ) -> tuple[float, float]:
        pos_scores = pos_features @ direction
        neg_scores = neg_features @ direction
        scores = np.concatenate([pos_scores, neg_scores])
        labels = np.concatenate(
            [np.ones(len(pos_scores), dtype=np.int64), np.zeros(len(neg_scores), dtype=np.int64)]
        )
        if threshold is None:
            threshold = (float(np.mean(pos_scores)) + float(np.mean(neg_scores))) / 2.0
        predictions = (scores >= threshold).astype(np.int64)
        return float(accuracy_score(labels, predictions)), float(threshold)
