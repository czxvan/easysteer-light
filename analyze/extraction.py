from __future__ import annotations

import atexit
import gc
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import AnalyzerConfig, TokenSelectionConfig
from .dataset import PromptDataset, PromptDatasetLoader

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


@dataclass
class FeatureBundle:
    dataset: PromptDataset
    features: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def labels(self) -> np.ndarray | None:
        if self.dataset.labels is None:
            return None
        return np.asarray(self.dataset.labels, dtype=np.int64)

    @property
    def n_layers(self) -> int:
        return int(self.features.shape[1])

    def save(self, cache_path: Path) -> None:
        label_array = np.asarray(self.dataset.labels if self.dataset.labels is not None else [], dtype=np.int64)
        np.savez_compressed(
            cache_path,
            features=self.features,
            prompts=np.asarray(self.dataset.prompts, dtype=object),
            labels=label_array,
            has_labels=np.asarray([self.dataset.labels is not None], dtype=np.int8),
            label_names_json=np.asarray([json.dumps(self.dataset.label_names, ensure_ascii=False)]),
            dataset_metadata_json=np.asarray([json.dumps(self.dataset.metadata, ensure_ascii=False)]),
            dataset_name=np.asarray([self.dataset.name]),
            metadata_json=np.asarray([json.dumps(self.metadata, ensure_ascii=False)]),
        )

    @classmethod
    def load(cls, cache_path: Path) -> "FeatureBundle":
        cached = np.load(cache_path, allow_pickle=True)
        has_labels = bool(int(cached["has_labels"][0]))
        labels = cached["labels"].tolist() if has_labels else None
        dataset = PromptDataset(
            name=str(cached["dataset_name"][0]),
            prompts=cached["prompts"].tolist(),
            labels=labels,
            label_names={int(k): v for k, v in json.loads(str(cached["label_names_json"][0])).items()},
            metadata=json.loads(str(cached["dataset_metadata_json"][0])),
        )
        return cls(
            dataset=dataset,
            features=cached["features"],
            metadata=json.loads(str(cached["metadata_json"][0])),
        )


class HiddenStateFeatureExtractor:
    def __init__(
        self,
        model_path: str,
        output_dir: str | Path = "analyze/outputs",
        capture_mode: str = "generate",
        gpu_memory_utilization: float = 0.45,
        tensor_parallel_size: int = 1,
        trust_remote_code: bool = False,
        token_selection: TokenSelectionConfig | None = None,
        capture_max_tokens: int = 1,
        enable_steer_vector: bool = False,
        max_steer_vectors: int = 8,
    ):
        self.model_path = model_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.capture_mode = capture_mode
        self.gpu_memory_utilization = gpu_memory_utilization
        self.tensor_parallel_size = tensor_parallel_size
        self.trust_remote_code = trust_remote_code
        self.token_selection = token_selection or TokenSelectionConfig()
        self.capture_max_tokens = capture_max_tokens
        self.enable_steer_vector = enable_steer_vector
        self.max_steer_vectors = max_steer_vectors
        self._tokenizer = None
        self._llm = None
        self._closed = False
        atexit.register(self.close)

    @classmethod
    def from_config(
        cls,
        config: AnalyzerConfig,
    ) -> "HiddenStateFeatureExtractor":
        return cls(
            model_path=config.resolve_model_path(),
            output_dir=config.resolve_output_dir(),
            capture_mode=config.capture_mode,
            gpu_memory_utilization=config.gpu_memory_utilization,
            tensor_parallel_size=config.tensor_parallel_size,
            trust_remote_code=config.trust_remote_code,
            token_selection=config.token_selection,
            capture_max_tokens=config.capture_max_tokens,
            enable_steer_vector=config.enable_steer_vector,
            max_steer_vectors=config.max_steer_vectors,
        )

    def load_binary_dataset(self, data_path: str | Path, name: str | None = None) -> PromptDataset:
        loader = PromptDatasetLoader(self.build_tokenizer())
        return loader.load_binary_dataset(data_path, name=name)

    def build_prompt_dataset(self, prompts: str | list[str], name: str = "adhoc_prompts") -> PromptDataset:
        loader = PromptDatasetLoader(self.build_tokenizer())
        return loader.build_prompt_dataset(prompts, name=name)

    def build_tokenizer(self):
        from transformers import AutoTokenizer

        if self._tokenizer is not None:
            return self._tokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=self.trust_remote_code,
        )
        return self._tokenizer

    def get_llm(self):
        from vllm import LLM

        if self._closed:
            raise RuntimeError("HiddenStateFeatureExtractor has been closed.")
        if self._llm is not None:
            return self._llm

        llm_kwargs = {
            "model": self.model_path,
            "tensor_parallel_size": self.tensor_parallel_size,
            "enforce_eager": True,
            "enable_prefix_caching": False,
            "enable_chunked_prefill": False,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "trust_remote_code": self.trust_remote_code,
            "enable_steer_vector": self.enable_steer_vector,
            "max_steer_vectors": self.max_steer_vectors,
        }
        self._llm = LLM(**llm_kwargs)
        return self._llm

    def close(self) -> None:
        if self._closed:
            return

        llm = self._llm
        self._llm = None
        self._tokenizer = None
        self._closed = True

        if llm is not None:
            try:
                llm.reset_mm_cache()
            except Exception:
                pass
            try:
                llm.llm_engine.engine_core.shutdown()
            except Exception:
                pass
            del llm

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "HiddenStateFeatureExtractor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def capture_dataset(
        self,
        dataset: PromptDataset,
        cache_path: str | Path | None = None,
        force_recapture: bool = False,
    ) -> FeatureBundle:
        cache_file = Path(cache_path) if cache_path is not None else self.default_cache_path(dataset.name)
        if cache_file.exists() and not force_recapture:
            return FeatureBundle.load(cache_file)

        hidden_states = self._capture_hidden_states(dataset.prompts)
        features = self._aggregate(hidden_states)
        bundle = FeatureBundle(
            dataset=dataset,
            features=features,
            metadata={
                "model_path": self.model_path,
                "capture_mode": self.capture_mode,
                "token_selection": self.token_selection.to_dict(),
                "capture_max_tokens": self.capture_max_tokens,
                "n_samples": len(dataset.prompts),
                "n_layers": int(features.shape[1]),
                "hidden_dim": int(features.shape[2]),
            },
        )
        bundle.save(cache_file)
        return bundle

    def default_cache_path(self, dataset_name: str) -> Path:
        model_name = Path(self.model_path).name
        safe_dataset = re.sub(r"[^a-zA-Z0-9_-]+", "_", dataset_name).strip("_") or "dataset"
        safe_model = re.sub(r"[^a-zA-Z0-9_-]+", "_", model_name).strip("_") or "model"
        token_suffix = self._token_selection_suffix()
        return self.output_dir / f"{safe_dataset}_{safe_model}_{self.capture_mode}_{token_suffix}.npz"

    def capture_hidden_states(
        self,
        prompts: list[str],
        *,
        max_tokens: int | None = None,
        steer_vector_request: Any | None = None,
    ) -> tuple[list[list[Any]], Any]:
        from easysteer.hidden_states import get_all_hidden_states, get_all_hidden_states_generate

        if steer_vector_request is not None and not self.enable_steer_vector:
            raise ValueError(
                "Steer vector capture requires enable_steer_vector=True in AnalyzerConfig."
            )
        llm = self.get_llm()
        if self.capture_mode == "embed":
            if steer_vector_request is not None:
                raise ValueError("Steer vector capture currently requires generate mode.")
            hidden_states, _ = get_all_hidden_states(llm, prompts, split_by_samples=True)
        else:
            hidden_states, outputs = get_all_hidden_states_generate(
                llm,
                prompts,
                max_tokens=max_tokens or self.capture_max_tokens,
                split_by_samples=True,
                steer_vector_request=steer_vector_request,
                use_tqdm=False,
            )
            return hidden_states, outputs
        return hidden_states, None

    def _capture_hidden_states(self, prompts: list[str]) -> list[list[Any]]:
        hidden_states, _ = self.capture_hidden_states(prompts)
        return hidden_states

    def _aggregate(self, hidden_states: list[list[Any]]) -> np.ndarray:
        if not hidden_states:
            raise ValueError("No hidden states were captured.")
        n_samples = len(hidden_states)
        n_layers = len(hidden_states[0])
        first_vector = self._aggregate_token_sequence(hidden_states[0][0])
        hidden_dim = int(first_vector.shape[0])
        features = np.zeros((n_samples, n_layers, hidden_dim), dtype=np.float32)
        for sample_idx, sample_layers in enumerate(hidden_states):
            for layer_idx, layer_hidden in enumerate(sample_layers):
                features[sample_idx, layer_idx] = self._aggregate_token_sequence(layer_hidden)
        return features

    def _aggregate_token_sequence(self, hidden_state_sequence: Any) -> np.ndarray:
        if torch.is_tensor(hidden_state_sequence):
            sequence = hidden_state_sequence.detach().float().cpu().numpy()
        else:
            sequence = np.asarray(hidden_state_sequence, dtype=np.float32)
        if len(sequence) == 0:
            raise ValueError("Cannot aggregate an empty hidden-state sequence.")

        mode = self.token_selection.mode
        if mode == "last_k_mean":
            k = min(self.token_selection.last_k, len(sequence))
            selected = sequence[-k:]
        elif mode == "last_token":
            selected = sequence[-1:]
        elif mode == "positions_mean":
            selected = sequence[self._resolve_positions(len(sequence))]
        else:
            raise ValueError(f"Unsupported token selection mode: {mode}")
        return np.asarray(np.mean(selected, axis=0), dtype=np.float32)

    def _resolve_positions(self, sequence_length: int) -> list[int]:
        if not self.token_selection.positions:
            raise ValueError("token_selection.positions is required for positions_mean mode.")
        resolved: list[int] = []
        for raw_pos in self.token_selection.positions:
            position = raw_pos if raw_pos >= 0 else sequence_length + raw_pos
            if position < 0 or position >= sequence_length:
                raise IndexError(
                    f"Token position {raw_pos} is out of range for sequence length {sequence_length}."
                )
            resolved.append(position)
        return resolved

    def _token_selection_suffix(self) -> str:
        mode = self.token_selection.mode
        if mode == "last_k_mean":
            return f"last{self.token_selection.last_k}mean"
        if mode == "last_token":
            return "lasttoken"
        if mode == "positions_mean":
            joined = "_".join(str(pos) for pos in self.token_selection.positions or [])
            return f"positions_{joined or 'none'}_mean"
        safe_mode = re.sub(r"[^a-zA-Z0-9_-]+", "_", mode).strip("_") or "tokens"
        return safe_mode
