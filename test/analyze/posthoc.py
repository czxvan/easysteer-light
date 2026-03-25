from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.decomposition import PCA

from .evaluation import LayerEvaluationResult
from .extraction import HiddenStateFeatureExtractor


@dataclass
class PromptProjectionResult:
    method: str
    layer: int
    prompts: list[str]
    scores: np.ndarray
    prompt_coordinates: np.ndarray
    background_coordinates: np.ndarray | None = None
    background_labels: np.ndarray | None = None
    background_group_names: dict[int, str] | None = None


class SubspaceInspector:
    def __init__(self, extractor: HiddenStateFeatureExtractor):
        self.extractor = extractor

    def inspect_prompts(
        self,
        evaluation_result: LayerEvaluationResult,
        prompts: str | list[str],
        method: str | None = None,
        layer: int | None = None,
        dataset_name: str = "prompt_projection",
        force_recapture: bool = True,
    ) -> PromptProjectionResult:
        metric = evaluation_result.get_metric(method=method, layer=layer)
        artifact = evaluation_result.get_artifact(method=metric.method, layer=metric.layer)
        direction = np.asarray(artifact["direction"], dtype=np.float32)

        prompt_dataset = self.extractor.build_prompt_dataset(prompts, name=dataset_name)
        prompt_bundle = self.extractor.capture_dataset(
            prompt_dataset,
            cache_path=self.extractor.default_cache_path(prompt_dataset.name),
            force_recapture=force_recapture,
        )
        prompt_features = prompt_bundle.features[:, metric.layer, :]

        background_features = evaluation_result.feature_bundle.features[:, metric.layer, :]
        background_labels = evaluation_result.feature_bundle.labels
        basis, origin = self._build_context_basis(direction, background_features)

        # 第 0 维永远对应目标方向的投影分数，因此它既能用于打分，也能用于画轨迹。
        background_coordinates = self._project(background_features, basis, origin)
        prompt_coordinates = self._project(prompt_features, basis, origin)
        scores = prompt_coordinates[:, 0]

        return PromptProjectionResult(
            method=metric.method,
            layer=metric.layer,
            prompts=[prompts] if isinstance(prompts, str) else list(prompts),
            scores=scores,
            prompt_coordinates=prompt_coordinates,
            background_coordinates=background_coordinates,
            background_labels=background_labels,
            background_group_names=evaluation_result.feature_bundle.dataset.group_names,
        )

    @staticmethod
    def _build_context_basis(direction: np.ndarray, background_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        axis1 = direction / np.linalg.norm(direction)
        background_mean = np.mean(background_features, axis=0, keepdims=True)
        centered = background_features - background_mean

        # 我们固定横轴为“目标方向”，再在其正交补空间里找一个主变化方向做纵轴。
        residual = centered - np.outer(centered @ axis1, axis1)
        if np.allclose(residual, 0):
            pca = PCA(n_components=2, random_state=42)
            pca.fit(centered)
            candidate = pca.components_[1]
        else:
            pca = PCA(n_components=1, random_state=42)
            pca.fit(residual)
            candidate = pca.components_[0]

        axis2 = candidate - np.dot(candidate, axis1) * axis1
        norm = np.linalg.norm(axis2)
        if norm <= 1e-8:
            axis2 = np.zeros_like(axis1)
            axis2[1] = 1.0 if axis2.shape[0] > 1 else 0.0
        else:
            axis2 = axis2 / norm

        return np.vstack([axis1, axis2]).astype(np.float32), background_mean.astype(np.float32)

    @staticmethod
    def _project(features: np.ndarray, basis: np.ndarray, origin: np.ndarray) -> np.ndarray:
        return (features - origin) @ basis.T
