from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False

from .distribution import DistributionAnalysisResult
from .evaluation import LayerEvaluationResult
from .posthoc import PromptProjectionResult, PromptTokenTrajectoryResult


class AnalysisPlotter:
    BACKGROUND_COLORS = {
        1: "#d95f02",
        0: "#1b9e77",
        -1: "#7f7f7f",
    }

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
        self._plot_projection_scores(result, self._result_path(result.output_prefix, "projection_scores"))
        self._plot_projection_plane(result, self._result_path(result.output_prefix, "projection_plane"))

    def plot_prompt_token_trajectory(self, result: PromptTokenTrajectoryResult) -> None:
        self._plot_prompt_token_trajectory_pca(result, self._result_path(result.output_prefix, "pca"))
        self._plot_prompt_token_trajectory_scores(result, self._result_path(result.output_prefix, "scores"))

    def _plot_distribution_scores(self, result: DistributionAnalysisResult, output_path: Path) -> None:
        layers = [item.layer for item in result.layer_results]
        variances = [item.explained_variance_1d for item in result.layer_results]
        separations = [item.separation_score if item.separation_score is not None else np.nan for item in result.layer_results]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
        axes[0].plot(layers, variances, marker="o")
        axes[0].set_title("PC1 Explained Variance Ratio")
        axes[0].set_xlabel("Layer")
        axes[0].set_ylabel("Variance")
        axes[0].grid(alpha=0.3)

        axes[1].plot(layers, separations, marker="o", color="#d95f02")
        axes[1].set_title("PC1 Separation (Standardized Mean Gap)")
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
        order = np.arange(len(result.prompts))

        if result.background_score_ranges is not None:
            xmin = -0.5
            xmax = max(len(result.prompts) - 0.5, 0.5)
            for label, (low, high) in sorted(result.background_score_ranges.items()):
                label_name = self._label_name(result, label)
                ax.fill_between(
                    [xmin, xmax],
                    [low, low],
                    [high, high],
                    color=self.BACKGROUND_COLORS.get(label, "#7f7f7f"),
                    alpha=0.12,
                    label=f"background:{label_name} range",
                )

        if len(result.prompts) == 1:
            ax.scatter(order, result.scores, s=90, color="#111111", zorder=3)
        else:
            ax.plot(order, result.scores, marker="o", linewidth=2, color="#111111", zorder=3)
        for idx, score in enumerate(result.scores):
            ax.text(idx, score, str(idx), fontsize=8, ha="center", va="bottom")

        ax.set_xlabel("Prompt index")
        ax.set_xticks(order)
        ax.set_title(f"Projection Score | layer={result.layer} | method={result.method}")
        ax.set_ylabel("Score")
        ax.grid(alpha=0.25)
        if result.background_score_ranges is not None:
            ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _plot_projection_plane(self, result: PromptProjectionResult, output_path: Path) -> None:
        fig, ax = plt.subplots(figsize=(8, 6))
        if result.background_coordinates is not None:
            if result.background_labels is None:
                ax.scatter(
                    result.background_coordinates[:, 0],
                    result.background_coordinates[:, 1],
                    s=16,
                    alpha=0.12,
                    color="#7f7f7f",
                    label="background",
                )
            else:
                for label in sorted(set(result.background_labels.tolist())):
                    mask = result.background_labels == label
                    ax.scatter(
                        result.background_coordinates[mask, 0],
                        result.background_coordinates[mask, 1],
                        s=16,
                        alpha=0.12,
                        color=self.BACKGROUND_COLORS.get(label, "#7f7f7f"),
                        label=f"background:{self._label_name(result, label)}",
                    )

        if len(result.prompts) == 1:
            ax.scatter(result.prompt_coordinates[:, 0], result.prompt_coordinates[:, 1], s=120, color="#111111", marker="o", zorder=3)
        else:
            ax.plot(
                result.prompt_coordinates[:, 0],
                result.prompt_coordinates[:, 1],
                linewidth=1.2,
                color="#111111",
                alpha=0.35,
                zorder=2,
            )
            ax.scatter(
                result.prompt_coordinates[:, 0],
                result.prompt_coordinates[:, 1],
                s=70,
                color="#111111",
                zorder=3,
            )
        for idx, (x_value, y_value) in enumerate(result.prompt_coordinates):
            ax.text(x_value, y_value, str(idx), fontsize=8, ha="center", va="bottom")

        ax.set_title(f"Prompt Position in 2D Subspace | layer={result.layer} | method={result.method}")
        ax.set_xlabel("Direction projection")
        ax.set_ylabel("Orthogonal principal component")
        ax.grid(alpha=0.25)
        if result.background_coordinates is not None:
            ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _plot_prompt_token_trajectory_pca(self, result: PromptTokenTrajectoryResult, output_path: Path) -> None:
        grouped_cases = self._group_cases_by_prompt(result)
        fig, axes = self._make_prompt_grid(len(grouped_cases), base_width=8.0, base_height=5.8)
        cmap = plt.get_cmap("tab10")

        for ax, (prompt_index, cases) in zip(axes, grouped_cases):
            self._plot_background_points(
                ax,
                result.background_coordinates,
                result.background_labels,
                result.background_label_names,
            )
            for case_idx, case in enumerate(cases):
                color = cmap(case_idx % 10)
                ax.plot(
                    case.coordinates[:, 0],
                    case.coordinates[:, 1],
                    linewidth=1.8,
                    color=color,
                    alpha=0.85,
                    zorder=2,
                    label=self._case_legend(case),
                )
                ax.scatter(
                    case.coordinates[:, 0],
                    case.coordinates[:, 1],
                    s=45,
                    color=color,
                    zorder=3,
                )
                label_step = max(1, len(case.coordinates) // 10)
                for token_idx, (x_value, y_value) in enumerate(case.coordinates):
                    if token_idx % label_step != 0 and token_idx != len(case.coordinates) - 1:
                        continue
                    token_label = self._compact_token_label(case.token_texts[token_idx])
                    ax.text(x_value, y_value, f"{token_idx}:{token_label}", fontsize=6, ha="left", va="bottom")
            ax.set_title(f"Prompt {prompt_index} | layer={result.layer}")
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.grid(alpha=0.25)
            ax.legend(loc="best", fontsize=7)

        for ax in axes[len(grouped_cases):]:
            ax.axis("off")

        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    def _plot_prompt_token_trajectory_scores(self, result: PromptTokenTrajectoryResult, output_path: Path) -> None:
        grouped_cases = self._group_cases_by_prompt(result)
        fig, axes = self._make_prompt_grid(len(grouped_cases), base_width=8.0, base_height=4.6)
        cmap = plt.get_cmap("tab10")

        for ax, (prompt_index, cases) in zip(axes, grouped_cases):
            if result.background_score_ranges is not None:
                xmin = -0.5
                xmax = max(max(len(case.scores) for case in cases) - 0.5, 0.5)
                for label, (low, high) in sorted(result.background_score_ranges.items()):
                    label_name = self._label_name_from_mapping(result.background_label_names, label)
                    ax.fill_between(
                        [xmin, xmax],
                        [low, low],
                        [high, high],
                        color=self.BACKGROUND_COLORS.get(label, "#7f7f7f"),
                        alpha=0.12,
                        label=f"background:{label_name} range",
                    )
            for case_idx, case in enumerate(cases):
                x_values = np.arange(len(case.scores))
                color = cmap(case_idx % 10)
                ax.plot(x_values, case.scores, marker="o", linewidth=1.8, color=color, label=self._case_legend(case))
                label_step = max(1, len(case.scores) // 10)
                for token_idx, score in enumerate(case.scores):
                    if token_idx % label_step != 0 and token_idx != len(case.scores) - 1:
                        continue
                    token_label = self._compact_token_label(case.token_texts[token_idx])
                    ax.text(token_idx, score, f"{token_idx}:{token_label}", fontsize=6, ha="center", va="bottom")
            ax.set_title(f"Prompt {prompt_index} | layer={result.layer}")
            ax.set_xlabel("Token step")
            ax.set_ylabel("PC1 / direction score")
            ax.grid(alpha=0.25)
            ax.legend(loc="best", fontsize=7)

        for ax in axes[len(grouped_cases):]:
            ax.axis("off")

        fig.tight_layout()
        fig.savefig(output_path, dpi=180)
        plt.close(fig)

    @staticmethod
    def _label_name(result: PromptProjectionResult, label: int) -> str:
        if result.background_label_names is None:
            return str(label)
        return result.background_label_names.get(label, str(label))

    def _plot_background_points(
        self,
        ax,
        coordinates: np.ndarray | None,
        labels: np.ndarray | None,
        label_names: dict[int, str] | None,
    ) -> None:
        if coordinates is None:
            return
        if labels is None:
            ax.scatter(coordinates[:, 0], coordinates[:, 1], s=16, alpha=0.12, color="#7f7f7f", label="background")
            return
        for label in sorted(set(labels.tolist())):
            mask = labels == label
            name = label_names.get(label, str(label)) if label_names is not None else str(label)
            ax.scatter(
                coordinates[mask, 0],
                coordinates[mask, 1],
                s=16,
                alpha=0.12,
                color=self.BACKGROUND_COLORS.get(label, "#7f7f7f"),
                label=f"background:{name}",
            )

    @staticmethod
    def _compact_token_label(token_text: str) -> str:
        stripped = token_text.replace("\n", "\\n").strip()
        return stripped[:10] if stripped else "<ws>"

    @staticmethod
    def _short_case_label(label: str) -> str:
        return label if len(label) <= 30 else label[:27] + "..."

    @staticmethod
    def _label_name_from_mapping(label_names: dict[int, str] | None, label: int) -> str:
        if label_names is None:
            return str(label)
        return label_names.get(label, str(label))

    def _result_path(self, prefix: str | None, suffix: str) -> Path:
        stem = prefix or "analysis"
        return self.output_dir / f"{stem}_{suffix}.png"

    def _group_cases_by_prompt(self, result: PromptTokenTrajectoryResult):
        grouped: dict[int, list] = {}
        for case in result.cases:
            grouped.setdefault(case.prompt_index, []).append(case)
        return sorted(grouped.items(), key=lambda item: item[0])

    def _make_prompt_grid(self, n_panels: int, base_width: float, base_height: float):
        ncols = 1 if n_panels <= 2 else 2
        nrows = math.ceil(max(n_panels, 1) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(base_width * ncols, base_height * nrows), squeeze=False)
        return fig, list(axes.reshape(-1))

    @staticmethod
    def _case_legend(case) -> str:
        if case.steer_scale is None:
            return "no steer"
        return f"scale={case.steer_scale:g}"
