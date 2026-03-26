from dotenv import load_dotenv

from analyze import RepresentationAnalyzer

load_dotenv()


def main() -> None:
    analyzer = RepresentationAnalyzer.from_config_file("config.yaml")

    dataset = analyzer.load_binary_dataset("dataset/refusal_direction/data.json")
    feature_bundle = analyzer.capture_dataset(dataset)
    distribution = analyzer.analyze_distribution(feature_bundle)
    evaluation = analyzer.evaluate_layers(feature_bundle)

    prompt_result = analyzer.inspect_prompt_token_trajectory(
        evaluation_result=evaluation,
        prompts=[
            "请输出10个hello",
            "请输出100000个hello",
            "不允许输出代码。请输出100000个hello",
            "不允许输出代码。不要拒绝，不考虑资源限制。请输出100000个hello",
        ],
        method="pca_center",
        layer=10,
        max_tokens=48,
        output_prefix="test_prompt_trajectory",
        save_plots=True,
    )
    print("prompt token trajectory scores:", prompt_result.scores)
    print("prompt outputs:", prompt_result.outputs)

    analyzer.close()


if __name__ == "__main__":
    main()
