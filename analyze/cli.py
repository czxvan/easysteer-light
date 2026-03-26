from __future__ import annotations

import argparse
import json
from pathlib import Path
from dotenv import load_dotenv

from .config import AnalyzerConfig
from .api import RepresentationAnalyzer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Simple CLI for analyze.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--env-file", type=Path, default=Path(__file__).resolve().parents[1] / ".env")
    parser.add_argument("--data-path", type=Path, default=Path(__file__).resolve().parents[1] / "dataset" / "cast" / "data.json")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--force-recapture", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.env_file.exists():
        load_dotenv(args.env_file)

    config = AnalyzerConfig.from_file(args.config) if args.config is not None else AnalyzerConfig.from_env()
    config.output_dir = str(args.output_dir)
    analyzer = RepresentationAnalyzer.from_config(config)
    dataset = analyzer.load_binary_dataset(args.data_path)

    if args.max_pairs is not None:
        positive = [prompt for prompt, label in zip(dataset.prompts, dataset.labels) if label == 1][: args.max_pairs]
        negative = [prompt for prompt, label in zip(dataset.prompts, dataset.labels) if label == 0][: args.max_pairs]
        dataset.prompts = positive + negative
        dataset.labels = [1] * len(positive) + [0] * len(negative)

    feature_bundle = analyzer.capture_dataset(dataset, force_recapture=args.force_recapture)
    distribution = analyzer.analyze_distribution(feature_bundle, save_plots=True)
    evaluation = analyzer.evaluate_layers(feature_bundle, save_plots=True)

    print(
        json.dumps(
            {
                "top_distribution_layers": distribution.top_layers(),
                "best_eval_layer": {
                    "method": evaluation.best_overall.method,
                    "layer": evaluation.best_overall.layer,
                    "test_acc": evaluation.best_overall.test_acc,
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
