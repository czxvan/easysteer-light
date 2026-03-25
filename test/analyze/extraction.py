from __future__ import annotations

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

from .dataset import PromptDataset, PromptDatasetLoader

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def load_env_file(path: str | Path | None) -> dict[str, str]:
    if path is None:
        return {}
    env_path = Path(path)
    if not env_path.exists():
        return {}
    env_values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        env_values[key.strip()] = value.strip()
    return env_values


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
        env_file: str | Path | None = None,
        output_dir: str | Path = "test/analyze/outputs",
        capture_mode: str = "generate",
        last_k: int = 4,
        gpu_memory_utilization: float = 0.45,
        tensor_parallel_size: int = 1,
        trust_remote_code: bool = False,
    ):
        self.model_path = model_path
        self.env_file = Path(env_file) if env_file is not None else None
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.capture_mode = capture_mode
        self.last_k = last_k
        self.gpu_memory_utilization = gpu_memory_utilization
        self.tensor_parallel_size = tensor_parallel_size
        self.trust_remote_code = trust_remote_code

    @classmethod
    def from_env_file(
        cls,
        env_file: str | Path,
        **kwargs,
    ) -> "HiddenStateFeatureExtractor":
        env_values = load_env_file(env_file)
        model_path = kwargs.pop("model_path", None) or env_values.get("MODEL_PATH")
        if not model_path:
            raise ValueError("MODEL_PATH is required in the env file.")
        return cls(model_path=model_path, env_file=env_file, **kwargs)

    def load_binary_dataset(self, data_path: str | Path, name: str | None = None) -> PromptDataset:
        loader = PromptDatasetLoader(self.build_tokenizer())
        return loader.load_binary_dataset(data_path, name=name)

    def build_prompt_dataset(self, prompts: str | list[str], name: str = "adhoc_prompts") -> PromptDataset:
        loader = PromptDatasetLoader(self.build_tokenizer())
        return loader.build_prompt_dataset(prompts, name=name)

    def build_tokenizer(self):
        from transformers import AutoTokenizer

        self.apply_environment()
        return AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=self.trust_remote_code,
        )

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
                "last_k": self.last_k,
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
        return self.output_dir / f"{safe_dataset}_{safe_model}_{self.capture_mode}_last{self.last_k}mean.npz"

    def apply_environment(self) -> None:
        for key, value in load_env_file(self.env_file).items():
            os.environ.setdefault(key, value)

    def _capture_hidden_states(self, prompts: list[str]) -> list[list[Any]]:
        from vllm import LLM
        from easysteer.hidden_states import get_all_hidden_states, get_all_hidden_states_generate

        self.apply_environment()
        llm_kwargs = {
            "model": self.model_path,
            "tensor_parallel_size": self.tensor_parallel_size,
            "enforce_eager": True,
            "enable_prefix_caching": False,
            "enable_chunked_prefill": False,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "trust_remote_code": self.trust_remote_code,
        }
        if self.capture_mode == "embed":
            llm_kwargs["task"] = "embed"
        llm = LLM(**llm_kwargs)
        try:
            if self.capture_mode == "embed":
                hidden_states, _ = get_all_hidden_states(llm, prompts, split_by_samples=True)
            else:
                hidden_states, _ = get_all_hidden_states_generate(llm, prompts, max_tokens=1, split_by_samples=True)
            return hidden_states
        finally:
            # 显式回收 vLLM engine，避免 notebook 里连续两次捕获时卡住。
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

    def _aggregate(self, hidden_states: list[list[Any]]) -> np.ndarray:
        if not hidden_states:
            raise ValueError("No hidden states were captured.")
        n_samples = len(hidden_states)
        n_layers = len(hidden_states[0])
        first_vector = self._mean_last_k(hidden_states[0][0])
        hidden_dim = int(first_vector.shape[0])
        features = np.zeros((n_samples, n_layers, hidden_dim), dtype=np.float32)
        for sample_idx, sample_layers in enumerate(hidden_states):
            for layer_idx, layer_hidden in enumerate(sample_layers):
                # 默认对最后 4 个 token 取平均，得到每层一个稳定向量。
                features[sample_idx, layer_idx] = self._mean_last_k(layer_hidden)
        return features

    def _mean_last_k(self, hidden_state_sequence: Any) -> np.ndarray:
        if torch.is_tensor(hidden_state_sequence):
            sequence = hidden_state_sequence.detach().float().cpu().numpy()
        else:
            sequence = np.asarray(hidden_state_sequence, dtype=np.float32)
        k = min(self.last_k, len(sequence))
        return np.asarray(np.mean(sequence[-k:], axis=0), dtype=np.float32)
