from __future__ import annotations

import json
import os
from datetime import datetime
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TokenSelectionConfig:
    mode: str = "last_k_mean" # Options: "last_k_mean", "last_token" or "positions_mean"
    last_k: int = 4
    positions: list[int] | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "TokenSelectionConfig":
        if payload is None:
            return cls()
        return cls(
            mode=str(payload.get("mode", "last_k_mean")),
            last_k=int(payload.get("last_k", 4)),
            positions=list(payload["positions"]) if payload.get("positions") is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AnalyzerConfig:
    model_path: str | None = None
    output_dir: str = "analyze/outputs"
    create_run_subdir: bool = True
    capture_mode: str = "generate"
    gpu_memory_utilization: float = 0.45
    tensor_parallel_size: int = 1
    trust_remote_code: bool = False
    capture_max_tokens: int = 1
    enable_steer_vector: bool = False
    max_steer_vectors: int = 8
    token_selection: TokenSelectionConfig = field(default_factory=TokenSelectionConfig)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AnalyzerConfig":
        return cls(
            model_path=payload.get("model_path", os.environ.get("MODEL_PATH")),
            output_dir=str(payload.get("output_dir", "outputs")),
            create_run_subdir=bool(payload.get("create_run_subdir", True)),
            capture_mode=str(payload.get("capture_mode", "generate")),
            gpu_memory_utilization=float(payload.get("gpu_memory_utilization", 0.45)),
            tensor_parallel_size=int(payload.get("tensor_parallel_size", 1)),
            trust_remote_code=bool(payload.get("trust_remote_code", False)),
            capture_max_tokens=int(payload.get("capture_max_tokens", 1)),
            enable_steer_vector=bool(payload.get("enable_steer_vector", False)),
            max_steer_vectors=int(payload.get("max_steer_vectors", 8)),
            token_selection=TokenSelectionConfig.from_dict(payload.get("token_selection")),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "AnalyzerConfig":
        config_path = Path(path)
        suffix = config_path.suffix.lower()
        raw_text = config_path.read_text(encoding="utf-8")
        if suffix == ".json":
            payload = json.loads(raw_text)
        elif suffix in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise ImportError("PyYAML is required to load YAML analyzer configs.") from exc
            payload = yaml.safe_load(raw_text)
        else:
            raise ValueError(f"Unsupported config format: {config_path}")
        if not isinstance(payload, dict):
            raise ValueError("Analyzer config file must contain a dictionary/object at the top level.")
        return cls.from_dict(payload)

    @classmethod
    def from_env(cls, **overrides: Any) -> "AnalyzerConfig":
        payload: dict[str, Any] = {
            "model_path": os.environ.get("MODEL_PATH"),
        }
        payload.update({key: value for key, value in overrides.items() if value is not None})
        return cls.from_dict(payload)

    def resolve_model_path(self) -> str:
        model_path = self.model_path or os.environ.get("MODEL_PATH")
        if not model_path:
            raise ValueError(
                "model_path is required. Set it in the config file or export MODEL_PATH in the environment."
            )
        return model_path

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["token_selection"] = self.token_selection.to_dict()
        return payload

    def resolve_output_dir(self) -> Path:
        return Path(self.output_dir)

    def resolve_run_output_dir(self) -> Path:
        base_dir = self.resolve_output_dir()
        if not self.create_run_subdir:
            return base_dir
        return base_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
