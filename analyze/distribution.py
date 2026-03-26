from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from .extraction import FeatureBundle


@dataclass
class LayerDistribution:
    layer: int
    explained_variance_1d: float
    separation_score: float | None


@dataclass
class DistributionAnalysisResult:
    feature_bundle: FeatureBundle
    layer_results: list[LayerDistribution]
    projections: dict[int, np.ndarray]

    def top_layers(self, top_k: int = 4) -> list[int]:
        ranked = sorted(
            self.layer_results,
            key=lambda item: (
                item.explained_variance_1d,
                item.separation_score if item.separation_score is not None else float("-inf"),
            ),
            reverse=True,
        )
        return [item.layer for item in ranked[:top_k]]

    def save_csv(self, output_path: str | Path) -> None:
        with Path(output_path).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["layer", "explained_variance_1d", "separation_score"])
            writer.writeheader()
            for item in self.layer_results:
                writer.writerow(
                    {
                        "layer": item.layer,
                        "explained_variance_1d": item.explained_variance_1d,
                        "separation_score": item.separation_score,
                    }
                )


class DistributionAnalyzer:
    def __init__(self, seed: int = 42):
        self.seed = seed

    def analyze(self, feature_bundle: FeatureBundle) -> DistributionAnalysisResult:
        projections: dict[int, np.ndarray] = {}
        layer_results: list[LayerDistribution] = []
        labels = feature_bundle.labels
        for layer in range(feature_bundle.n_layers):
            layer_features = feature_bundle.features[:, layer, :]
            pca = PCA(n_components=2, random_state=self.seed)
            projection = pca.fit_transform(layer_features)
            projections[layer] = projection

            separation_score = None
            if labels is not None:
                pc1 = projection[:, 0]
                positive = pc1[labels == 1]
                negative = pc1[labels == 0]
                if len(positive) > 0 and len(negative) > 0:
                    # 使用 PC1 上的标准化均值差，减少尺度差异对分数稳定性的影响。
                    mean_gap = float(np.mean(positive) - np.mean(negative))
                    var_positive = float(np.var(positive, ddof=1)) if len(positive) > 1 else 0.0
                    var_negative = float(np.var(negative, ddof=1)) if len(negative) > 1 else 0.0
                    pooled_std = float(np.sqrt((var_positive + var_negative) / 2.0))
                    separation_score = float(abs(mean_gap) / (pooled_std + 1e-8))

            layer_results.append(
                LayerDistribution(
                    layer=layer,
                    explained_variance_1d=float(pca.explained_variance_ratio_[0]),
                    separation_score=separation_score,
                )
            )

        return DistributionAnalysisResult(
            feature_bundle=feature_bundle,
            layer_results=layer_results,
            projections=projections,
        )
