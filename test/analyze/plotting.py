from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .distribution import DistributionAnalysisResult
from .evaluation import LayerEvaluationResult
from .posthoc import PromptProjectionResult


class AnalysisPlotter:
    def __init__(self, output_dir: str | Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_distribution(self, result: DistributionAnalysisResult, top_k: int = 4) -> None:
        self._plot_distribution_scores(result, self.output_dir / "distribution_scores.png")
        self._plot_distribution_scatter_grid(result, self.output_dir / "distribution_scatter_grid.png", top_k=top_k)

    def plot_evaluation(self, result: LayerEvaluationResult) -> None:
        self._plot_accuracy_curves(result, self.output_dir / "evaluation_acc_curves.png")
        self._plot_accuracy_heatmap(result, self.output_dir / "evaluation_acc_heatmap.png")

    def plot_prompt_projection(self, result: PromptProjectionResult) -> None:
        self._plot_projection_scores(result, self.output_dir / "posthoc_projection_scores.png")
        self._plot_projection_plane(result, self.output_dir / "posthoc_projection_plane.png")

    def _plot_distribution_scores(self, result: DistributionAnalysisResult, output_path: Path) -> None:
        layers = [item.layer for item in result.layer_results]
        variances = [item.explained_variance_2d for item in result.layer_results]
        separations = [item.separation_score if item.separation_score is not None else np.nan for item in result.layer_results]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
        axes[0].plot(layers, variances, marker="o")
        axes[0].set_title("2D PCA Explained Variance")
        axes[0].set_xlabel("Layer")
        axes[0].set_ylabel("Variance")
        axes[0].grid(alpha=0.3)

        axes[1].plot(layers, separations, marker="o", color="#d95f02")
        axes[1].set_title("Positive/Negative Center Distance")
        axes[1].set_xlabel("Layer")
        axes[1].set_ylabel("Distance")
        axes[1].grid(alpha=0.3)

        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _plot_distribution_scatter_grid(self, result: DistributionAnalysisResult, output_path: Path, top_k: int) -> None:
        selected_layers = result.top_layers(top_k=top_k)
        labels = result.feature_bundle.labels
        label_names = result.feature_bundle.dataset.label_names
        ncols = 2
        nrows = math.ceil(len(selected_layers) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.5 * nrows), constrained_layout=True)
        axes = np.atleast_1d(axes).reshape(nrows, ncols)
        colors = {1: "#d95f02", 0: "#1b9e77"}

        for idx, layer in enumerate(selected_layers):
            row, col = divmod(idx, ncols)
            ax = axes[row, col]
            points = result.projections[layer]
            if labels is None:
                ax.scatter(points[:, 0], points[:, 1], s=18, alpha=0.75)
            else:
                for label in sorted(set(labels.tolist())):
                    mask = labels == label
                    ax.scatter(
                        points[mask, 0],
                        points[mask, 1],
                        s=18,
                        alpha=0.75,
                        color=colors.get(label, "#1f77b4"),
                        label=label_names.get(label, str(label)),
                    )
                if idx == 0:
                    ax.legend()
            ax.set_title(f"Layer {layer}")
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.grid(alpha=0.2)

        for idx in range(len(selected_layers), nrows * ncols):
            row, col = divmod(idx, ncols)
            axes[row, col].axis("off")

        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _plot_accuracy_curves(self, result: LayerEvaluationResult, output_path: Path) -> None:
        grouped = result.get_metrics_by_method()
        fig, ax = plt.subplots(figsize=(10, 5))
        for method, metrics in grouped.items():
            ax.plot(
                [metric.layer for metric in metrics],
                [metric.test_acc for metric in metrics],
                marker="o",
                label=method,
            )
        ax.set_title("Per-Layer ACC")
        ax.set_xlabel("Layer")
        ax.set_ylabel("ACC")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _plot_accuracy_heatmap(self, result: LayerEvaluationResult, output_path: Path) -> None:
        grouped = result.get_metrics_by_method()
        methods = sorted(grouped.keys())
        matrix = np.full((len(methods), result.feature_bundle.n_layers), np.nan, dtype=np.float32)
        for method_idx, method in enumerate(methods):
            for metric in grouped[method]:
                matrix[method_idx, metric.layer] = metric.test_acc

        fig, ax = plt.subplots(figsize=(max(10, result.feature_bundle.n_layers * 0.5), 3.2))
        image = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_title("Layer vs Method ACC")
        ax.set_xlabel("Layer")
        ax.set_yticks(np.arange(len(methods)))
        ax.set_yticklabels(methods)
        ax.set_xticks(np.arange(result.feature_bundle.n_layers))
        fig.colorbar(image, ax=ax, label="ACC")
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _plot_projection_scores(self, result: PromptProjectionResult, output_path: Path) -> None:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        if len(result.prompts) == 1:
            ax.scatter([result.scores[0]], [0.0], s=100, color="#d95f02")
            ax.axvline(result.scores[0], color="#d95f02", linestyle="--", alpha=0.5)
            ax.set_yticks([])
        else:
            order = np.arange(len(result.prompts))
            ax.plot(order, result.scores, marker="o", color="#d95f02")
            for idx, score in enumerate(result.scores):
                ax.text(idx, score, str(idx), fontsize=8, ha="center", va="bottom")
            ax.set_xlabel("Prompt order")
        ax.set_title(f"Projection Score | layer={result.layer} | method={result.method}")
        ax.set_ylabel("Score")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _plot_projection_plane(self, result: PromptProjectionResult, output_path: Path) -> None:
        fig, ax = plt.subplots(figsize=(8, 6))
        if result.background_coordinates is not None:
            if result.background_labels is None:
                ax.scatter(result.background_coordinates[:, 0], result.background_coordinates[:, 1], s=16, alpha=0.15, color="#7f7f7f")
            else:
                colors = {1: "#d95f02", 0: "#1b9e77"}
                for label in sorted(set(result.background_labels.tolist())):
                    mask = result.background_labels == label
                    ax.scatter(
                        result.background_coordinates[mask, 0],
                        result.background_coordinates[mask, 1],
                        s=16,
                        alpha=0.15,
                        color=colors.get(label, "#7f7f7f"),
                        label=f"background:{result.background_group_names.get(label, str(label))}",
                    )

        if len(result.prompts) == 1:
            ax.scatter(result.prompt_coordinates[:, 0], result.prompt_coordinates[:, 1], s=120, color="#111111", marker="*")
        else:
            ax.plot(result.prompt_coordinates[:, 0], result.prompt_coordinates[:, 1], marker="o", linewidth=2, color="#111111")
            for idx, (x_value, y_value) in enumerate(result.prompt_coordinates):
                ax.text(x_value, y_value, str(idx), fontsize=8, ha="center", va="bottom")

        ax.set_title(f"Prompt Position in 2D Subspace | layer={result.layer} | method={result.method}")
        ax.set_xlabel("Direction projection")
        ax.set_ylabel("Orthogonal context axis")
        ax.grid(alpha=0.25)
        if result.background_labels is not None:
            ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
        plt.close(fig)
