from __future__ import annotations

import csv
import tempfile
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from sklearn.decomposition import PCA
import torch
from vllm.steer_vectors.request import SteerVectorRequest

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
    background_label_names: dict[int, str] | None = None
    background_score_ranges: dict[int, tuple[float, float]] | None = None
    output_prefix: str | None = None

    def to_dataframe(self):
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("pandas is required for to_dataframe().") from exc

        rows = []
        for idx, prompt in enumerate(self.prompts):
            rows.append(
                {
                    "prompt_index": idx,
                    "prompt": prompt,
                    "score": float(self.scores[idx]),
                    "x": float(self.prompt_coordinates[idx, 0]),
                    "y": float(self.prompt_coordinates[idx, 1]),
                }
            )
        return pd.DataFrame(rows)

    def save_csv(self, output_path: str | Path) -> None:
        rows = [
            {
                "prompt_index": idx,
                "prompt": prompt,
                "score": float(self.scores[idx]),
                "x": float(self.prompt_coordinates[idx, 0]),
                "y": float(self.prompt_coordinates[idx, 1]),
            }
            for idx, prompt in enumerate(self.prompts)
        ]
        with Path(output_path).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["prompt_index", "prompt", "score", "x", "y"])
            writer.writeheader()
            writer.writerows(rows)


@dataclass
class TokenTrajectoryCase:
    prompt_index: int
    prompt_label: str
    label: str
    prompt: str
    formatted_prompt: str
    steer_scale: float | None
    generated_text: str
    full_generated_text: str
    token_ids: list[int]
    token_texts: list[str]
    token_kinds: list[str]
    coordinates: np.ndarray
    scores: np.ndarray


@dataclass
class PromptTokenTrajectoryResult:
    method: str
    layer: int
    cases: list[TokenTrajectoryCase]
    background_coordinates: np.ndarray
    background_labels: np.ndarray | None = None
    background_label_names: dict[int, str] | None = None
    background_score_ranges: dict[int, tuple[float, float]] | None = None
    output_prefix: str | None = None

    @property
    def scores(self):
        if len(self.cases) == 1:
            return self.cases[0].scores
        return [case.scores for case in self.cases]

    @property
    def outputs(self):
        if len(self.cases) == 1:
            return self.cases[0].full_generated_text
        return [case.full_generated_text for case in self.cases]

    def to_dataframe(self):
        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError("pandas is required for to_dataframe().") from exc

        rows = []
        for case_index, case in enumerate(self.cases):
            for token_index, (token_id, token_text, token_kind, score, coord) in enumerate(
                zip(case.token_ids, case.token_texts, case.token_kinds, case.scores, case.coordinates)
            ):
                rows.append(
                    {
                        "case_index": case_index,
                        "case_label": case.label,
                        "prompt": case.prompt,
                        "formatted_prompt": case.formatted_prompt,
                        "steer_scale": case.steer_scale,
                        "generated_text": case.generated_text,
                        "full_generated_text": case.full_generated_text,
                        "token_index": token_index,
                        "token_id": int(token_id),
                        "token_text": token_text,
                        "token_kind": token_kind,
                        "score": float(score),
                        "x": float(coord[0]),
                        "y": float(coord[1]),
                    }
                )
        return pd.DataFrame(rows)

    def save_csv(self, output_path: str | Path) -> None:
        rows = []
        for case_index, case in enumerate(self.cases):
            for token_index, (token_id, token_text, token_kind, score, coord) in enumerate(
                zip(case.token_ids, case.token_texts, case.token_kinds, case.scores, case.coordinates)
            ):
                rows.append(
                    {
                        "case_index": case_index,
                        "prompt_index": case.prompt_index,
                        "prompt_label": case.prompt_label,
                        "case_label": case.label,
                        "prompt": case.prompt,
                        "formatted_prompt": case.formatted_prompt,
                        "steer_scale": case.steer_scale,
                        "generated_text": case.generated_text,
                        "full_generated_text": case.full_generated_text,
                        "token_index": token_index,
                        "token_id": int(token_id),
                        "token_text": token_text,
                        "token_kind": token_kind,
                        "score": float(score),
                        "x": float(coord[0]),
                        "y": float(coord[1]),
                    }
                )
        fieldnames = [
            "case_index",
            "prompt_index",
            "prompt_label",
            "case_label",
            "prompt",
            "formatted_prompt",
            "steer_scale",
            "generated_text",
            "full_generated_text",
            "token_index",
            "token_id",
            "token_text",
            "token_kind",
            "score",
            "x",
            "y",
        ]
        with Path(output_path).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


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
        output_prefix: str | None = None,
    ) -> PromptProjectionResult:
        del dataset_name, force_recapture
        token_result = self.inspect_prompt_token_trajectory(
            evaluation_result=evaluation_result,
            prompts=prompts,
            method=method,
            layer=layer,
            max_tokens=0,
            output_prefix=output_prefix,
        )
        return PromptProjectionResult(
            method=token_result.method,
            layer=token_result.layer,
            prompts=[case.prompt for case in token_result.cases],
            scores=np.asarray([case.scores[0] for case in token_result.cases], dtype=np.float32),
            prompt_coordinates=np.asarray([case.coordinates[0] for case in token_result.cases], dtype=np.float32),
            output_prefix=token_result.output_prefix,
            background_coordinates=token_result.background_coordinates,
            background_labels=token_result.background_labels,
            background_label_names=token_result.background_label_names,
            background_score_ranges=token_result.background_score_ranges,
        )

    def inspect_prompt_token_trajectory(
        self,
        evaluation_result: LayerEvaluationResult,
        prompts: str | list[str],
        method: str | None = None,
        layer: int | None = None,
        max_tokens: int = 64,
        steer_scales: list[float] | None = None,
        steer_vector_path: str | None = None,
        target_layers: list[int] | None = None,
        prefill_trigger_positions: list[int] | None = None,
        output_prefix: str | None = None,
    ) -> PromptTokenTrajectoryResult:
        metric = evaluation_result.get_metric(method=method, layer=layer)
        artifact = evaluation_result.get_artifact(method=metric.method, layer=metric.layer)
        background_features = evaluation_result.feature_bundle.features[:, metric.layer, :]
        background_labels = evaluation_result.feature_bundle.labels
        pca = PCA(n_components=2, random_state=42)
        background_coordinates = pca.fit_transform(background_features)
        background_score_ranges = self._compute_score_ranges(background_coordinates[:, 0], background_labels)
        tokenizer = self.extractor.build_tokenizer()
        prompt_list = [prompts] if isinstance(prompts, str) else list(prompts)
        formatted_prompts = self.extractor.build_prompt_dataset(prompt_list, name="token_trajectory_prompts").prompts
        cases: list[TokenTrajectoryCase] = []

        steer_scales = list(steer_scales) if steer_scales is not None else []
        temp_vector_path = None
        if steer_scales and steer_vector_path is None:
            temp_vector_path = self._materialize_direction_vector(
                artifact["direction"],
                output_dir=self.extractor.output_dir,
            )
            steer_vector_path = temp_vector_path

        try:
            if steer_scales:
                resolved_prefill_positions = prefill_trigger_positions if prefill_trigger_positions is not None else [-1]
                for prompt_idx, (raw_prompt, formatted_prompt) in enumerate(zip(prompt_list, formatted_prompts)):
                    for scale_idx, scale in enumerate(steer_scales):
                        steer_request = SteerVectorRequest(
                            steer_vector_name=f"analysis_p{prompt_idx}_s{scale_idx}",
                            steer_vector_int_id=prompt_idx * max(len(steer_scales), 1) + scale_idx + 1,
                            steer_vector_local_path=str(steer_vector_path),
                            scale=float(scale),
                            target_layers=target_layers or [metric.layer],
                            prefill_trigger_positions=resolved_prefill_positions,
                        )
                        case = self._build_token_trajectory_case(
                            prompt_index=prompt_idx,
                            raw_prompt=raw_prompt,
                            formatted_prompt=formatted_prompt,
                            label=f"prompt{prompt_idx}_scale={scale:g}",
                            layer=metric.layer,
                            pca=pca,
                            max_tokens=max_tokens,
                            steer_scale=float(scale),
                            steer_vector_request=steer_request,
                            tokenizer=tokenizer,
                        )
                        cases.append(case)
            else:
                for prompt_idx, (raw_prompt, formatted_prompt) in enumerate(zip(prompt_list, formatted_prompts)):
                    case = self._build_token_trajectory_case(
                        prompt_index=prompt_idx,
                        raw_prompt=raw_prompt,
                        formatted_prompt=formatted_prompt,
                        label=raw_prompt,
                        layer=metric.layer,
                        pca=pca,
                        max_tokens=max_tokens,
                        steer_scale=None,
                        steer_vector_request=None,
                        tokenizer=tokenizer,
                    )
                    cases.append(case)
        finally:
            if temp_vector_path is not None:
                Path(temp_vector_path).unlink(missing_ok=True)

        return PromptTokenTrajectoryResult(
            method=metric.method,
            layer=metric.layer,
            cases=cases,
            output_prefix=output_prefix or self._default_output_prefix("prompt_token_trajectory"),
            background_coordinates=background_coordinates,
            background_labels=background_labels,
            background_label_names=getattr(evaluation_result.feature_bundle.dataset, "label_names", None),
            background_score_ranges=background_score_ranges,
        )

    def _build_token_trajectory_case(
        self,
        *,
        prompt_index: int,
        raw_prompt: str,
        formatted_prompt: str,
        label: str,
        layer: int,
        pca: PCA,
        max_tokens: int,
        steer_scale: float | None,
        steer_vector_request,
        tokenizer,
    ) -> TokenTrajectoryCase:
        hidden_states, outputs = self.extractor.capture_hidden_states(
            [formatted_prompt],
            max_tokens=max_tokens + 1,
            steer_vector_request=steer_vector_request,
        )
        layer_sequence = self._to_numpy(hidden_states[0][layer])
        output = outputs[0]
        prompt_ids = list(getattr(output, "prompt_token_ids", []) or [])
        generated = getattr(output, "outputs", None) or []
        generated_ids = list(generated[0].token_ids) if generated else []
        tracked_generated_ids = generated_ids[:max(0, len(layer_sequence) - len(prompt_ids))]
        tracked_token_ids = prompt_ids[-1:] + tracked_generated_ids
        tracked_vectors = layer_sequence[-len(tracked_token_ids):]
        token_texts = [tokenizer.decode([token_id]) for token_id in tracked_token_ids]
        token_kinds = ["prompt"] + ["generated"] * max(0, len(tracked_token_ids) - 1)
        generated_text = tokenizer.decode(tracked_generated_ids)
        full_generated_text = generated[0].text if generated else ""
        coordinates = pca.transform(tracked_vectors)
        scores = coordinates[:, 0]
        return TokenTrajectoryCase(
            prompt_index=prompt_index,
            prompt_label=f"prompt{prompt_index}",
            label=label,
            prompt=raw_prompt,
            formatted_prompt=formatted_prompt,
            steer_scale=steer_scale,
            generated_text=generated_text,
            full_generated_text=full_generated_text,
            token_ids=tracked_token_ids,
            token_texts=token_texts,
            token_kinds=token_kinds,
            coordinates=np.asarray(coordinates, dtype=np.float32),
            scores=np.asarray(scores, dtype=np.float32),
        )

    @staticmethod
    def _extract_token_ids(output, sequence_length: int) -> list[int]:
        prompt_ids = list(getattr(output, "prompt_token_ids", []) or [])
        generated = getattr(output, "outputs", None) or []
        generated_ids = list(generated[0].token_ids) if generated else []
        token_ids = prompt_ids + generated_ids
        return token_ids[:sequence_length]

    @staticmethod
    def _materialize_direction_vector(direction: np.ndarray, output_dir: Path) -> str:
        vector = np.asarray(direction, dtype=np.float32)
        with tempfile.NamedTemporaryFile(
            prefix="analysis_direction_",
            suffix=".pt",
            dir=output_dir,
            delete=False,
        ) as handle:
            path = handle.name
        torch.save(torch.tensor(vector, dtype=torch.float32), path)
        return path

    @staticmethod
    def _default_output_prefix(base: str) -> str:
        return f"{base}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"

    @staticmethod
    def _to_numpy(value) -> np.ndarray:
        if torch.is_tensor(value):
            return value.detach().float().cpu().numpy()
        return np.asarray(value, dtype=np.float32)

    @staticmethod
    def _compute_score_ranges(
        scores: np.ndarray,
        labels: np.ndarray | None,
    ) -> dict[int, tuple[float, float]] | None:
        if len(scores) == 0:
            return None
        if labels is None:
            return {-1: (float(np.min(scores)), float(np.max(scores)))}

        ranges: dict[int, tuple[float, float]] = {}
        for label in sorted(set(labels.tolist())):
            label_scores = scores[labels == label]
            if len(label_scores) == 0:
                continue
            ranges[int(label)] = (float(np.min(label_scores)), float(np.max(label_scores)))
        return ranges or None
