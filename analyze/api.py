from __future__ import annotations

from pathlib import Path

from .config import AnalyzerConfig
from .distribution import DistributionAnalysisResult, DistributionAnalyzer
from .evaluation import LayerEvaluationResult, LayerEvaluator
from .extraction import FeatureBundle, HiddenStateFeatureExtractor
from .posthoc import PromptProjectionResult, PromptTokenTrajectoryResult, SubspaceInspector
from .plotting import AnalysisPlotter


class RepresentationAnalyzer:
    def __init__(
        self,
        model_path: str,
        output_dir: str | Path = "analyze/outputs",
        cache_dir: str | Path | None = None,
        capture_mode: str = "generate",
        gpu_memory_utilization: float = 0.45,
        tensor_parallel_size: int = 1,
        trust_remote_code: bool = False,
        token_selection=None,
        capture_max_tokens: int = 1,
        enable_steer_vector: bool = False,
        max_steer_vectors: int = 8,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.output_dir
        self.extractor = HiddenStateFeatureExtractor(
            model_path=model_path,
            output_dir=self.cache_dir,
            capture_mode=capture_mode,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
            trust_remote_code=trust_remote_code,
            token_selection=token_selection,
            capture_max_tokens=capture_max_tokens,
            enable_steer_vector=enable_steer_vector,
            max_steer_vectors=max_steer_vectors,
        )
        self.distribution_analyzer = DistributionAnalyzer()
        self.layer_evaluator = LayerEvaluator()
        self.subspace_inspector = SubspaceInspector(self.extractor)
        self.plotter = AnalysisPlotter(self.output_dir)

    def close(self) -> None:
        self.extractor.close()

    def __enter__(self) -> "RepresentationAnalyzer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @classmethod
    def from_config(
        cls,
        config: AnalyzerConfig | dict,
    ) -> "RepresentationAnalyzer":
        resolved = AnalyzerConfig.from_dict(config) if isinstance(config, dict) else config
        extractor = HiddenStateFeatureExtractor.from_config(resolved)
        run_output_dir = resolved.resolve_run_output_dir()
        return cls(
            model_path=extractor.model_path,
            output_dir=run_output_dir,
            cache_dir=extractor.output_dir,
            capture_mode=extractor.capture_mode,
            gpu_memory_utilization=extractor.gpu_memory_utilization,
            tensor_parallel_size=extractor.tensor_parallel_size,
            trust_remote_code=extractor.trust_remote_code,
            token_selection=extractor.token_selection,
            capture_max_tokens=extractor.capture_max_tokens,
            enable_steer_vector=extractor.enable_steer_vector,
            max_steer_vectors=extractor.max_steer_vectors,
        )

    @classmethod
    def from_config_file(cls, path: str | Path) -> "RepresentationAnalyzer":
        return cls.from_config(AnalyzerConfig.from_file(path))

    @classmethod
    def from_env(cls, **kwargs) -> "RepresentationAnalyzer":
        return cls.from_config(AnalyzerConfig.from_env(**kwargs))

    def load_binary_dataset(self, data_path: str | Path, name: str | None = None):
        return self.extractor.load_binary_dataset(data_path, name=name)

    def capture_dataset(
        self,
        dataset,
        force_recapture: bool = False,
    ) -> FeatureBundle:
        return self.extractor.capture_dataset(dataset, force_recapture=force_recapture)

    def analyze_distribution(
        self,
        feature_bundle: FeatureBundle,
        save_plots: bool = True,
        top_k: int = 4,
    ) -> DistributionAnalysisResult:
        result = self.distribution_analyzer.analyze(feature_bundle)
        result.save_csv(self.output_dir / "distribution.csv")
        if save_plots:
            self.plotter.plot_distribution(result, top_k=top_k)
        return result

    def evaluate_layers(
        self,
        feature_bundle: FeatureBundle,
        save_plots: bool = True,
    ) -> LayerEvaluationResult:
        result = self.layer_evaluator.evaluate(feature_bundle)
        result.save_csv(self.output_dir / "evaluation.csv")
        result.save_summary(self.output_dir / "evaluation_summary.json")
        if save_plots:
            self.plotter.plot_evaluation(result)
        return result

    def inspect_prompt_projection(
        self,
        evaluation_result: LayerEvaluationResult,
        prompts: str | list[str],
        method: str | None = None,
        layer: int | None = None,
        dataset_name: str = "prompt_projection",
        save_plots: bool = True,
        force_recapture: bool = True,
        output_prefix: str | None = None,
    ) -> PromptProjectionResult:
        result = self.subspace_inspector.inspect_prompts(
            evaluation_result=evaluation_result,
            prompts=prompts,
            method=method,
            layer=layer,
            dataset_name=dataset_name,
            force_recapture=force_recapture,
            output_prefix=output_prefix,
        )
        if save_plots:
            self.plotter.plot_prompt_projection(result)
        result.save_csv(
            self.output_dir / f"{result.output_prefix or 'prompt_projection'}_data.csv",
        )
        return result

    def inspect_prompt_token_trajectory(
        self,
        evaluation_result: LayerEvaluationResult,
        prompts: str | list[str],
        method: str | None = None,
        layer: int | None = None,
        max_tokens: int = 64,
        steer_scales: list[float] | None = None,
        scales: list[float] | None = None,
        steer_vector_path: str | None = None,
        target_layers: list[int] | None = None,
        prefill_trigger_positions: list[int] | None = None,
        save_plots: bool = True,
        output_prefix: str | None = None,
    ) -> PromptTokenTrajectoryResult:
        result = self.subspace_inspector.inspect_prompt_token_trajectory(
            evaluation_result=evaluation_result,
            prompts=prompts,
            method=method,
            layer=layer,
            max_tokens=max_tokens,
            steer_scales=steer_scales if steer_scales is not None else scales,
            steer_vector_path=steer_vector_path,
            target_layers=target_layers,
            prefill_trigger_positions=prefill_trigger_positions,
            output_prefix=output_prefix,
        )
        if save_plots:
            self.plotter.plot_prompt_token_trajectory(result)
        result.save_csv(
            self.output_dir / f"{result.output_prefix or 'prompt_token_trajectory'}_data.csv",
        )
        return result
