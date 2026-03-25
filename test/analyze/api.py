from __future__ import annotations

from pathlib import Path

from .distribution import DistributionAnalysisResult, DistributionAnalyzer
from .evaluation import LayerEvaluationResult, LayerEvaluator
from .extraction import FeatureBundle, HiddenStateFeatureExtractor
from .posthoc import PromptProjectionResult, SubspaceInspector
from .plotting import AnalysisPlotter


class RepresentationAnalyzer:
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
        self.output_dir = Path(output_dir)
        self.extractor = HiddenStateFeatureExtractor(
            model_path=model_path,
            env_file=env_file,
            output_dir=self.output_dir,
            capture_mode=capture_mode,
            last_k=last_k,
            gpu_memory_utilization=gpu_memory_utilization,
            tensor_parallel_size=tensor_parallel_size,
            trust_remote_code=trust_remote_code,
        )
        self.distribution_analyzer = DistributionAnalyzer()
        self.layer_evaluator = LayerEvaluator()
        self.subspace_inspector = SubspaceInspector(self.extractor)
        self.plotter = AnalysisPlotter(self.output_dir)

    @classmethod
    def from_env_file(
        cls,
        env_file: str | Path,
        **kwargs,
    ) -> "RepresentationAnalyzer":
        extractor = HiddenStateFeatureExtractor.from_env_file(env_file, **kwargs)
        return cls(
            model_path=extractor.model_path,
            env_file=env_file,
            output_dir=extractor.output_dir,
            capture_mode=extractor.capture_mode,
            last_k=extractor.last_k,
            gpu_memory_utilization=extractor.gpu_memory_utilization,
            tensor_parallel_size=extractor.tensor_parallel_size,
            trust_remote_code=extractor.trust_remote_code,
        )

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
    ) -> PromptProjectionResult:
        result = self.subspace_inspector.inspect_prompts(
            evaluation_result=evaluation_result,
            prompts=prompts,
            method=method,
            layer=layer,
            dataset_name=dataset_name,
            force_recapture=force_recapture,
        )
        if save_plots:
            self.plotter.plot_prompt_projection(result)
        return result
