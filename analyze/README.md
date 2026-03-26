# `analyze`

这里是一套尽量精简的表征分析工具，主要做四件事：

1. 看原始隐藏状态分布
2. 看不同层提取方向后的分类准确率 `ACC`
3. 把新的 prompt 投影到已提取方向上做事后分析
4. 观察加入 steer vector 后，关键 token 在 PCA 空间中的落点变化

## 配置方式

`.env` 的加载只建议出现在 CLI 或你自己的脚本入口里。
如果你直接调用 Python API，请先自己 `load_dotenv()`，或者直接通过环境变量、配置文件传入参数。

推荐使用 `AnalyzerConfig`：

```python
from analyze import AnalyzerConfig, RepresentationAnalyzer

config = AnalyzerConfig.from_file("analyze_config.json")
analyzer = RepresentationAnalyzer.from_config(config)
```

如果你已经提前设置好了环境变量，也可以直接：

```python
from analyze import RepresentationAnalyzer

analyzer = RepresentationAnalyzer.from_env()
```

其中 `MODEL_PATH` 会从以下顺序解析：

1. 配置文件中的 `model_path`
2. 当前环境变量中的 `MODEL_PATH`

## 一个最小配置文件示例

```json
{
  "model_path": "/path/to/model",
  "output_dir": "analyze/outputs",
  "capture_mode": "generate",
  "capture_max_tokens": 1,
  "enable_steer_vector": true,
  "max_steer_vectors": 8,
  "gpu_memory_utilization": 0.45,
  "tensor_parallel_size": 1,
  "trust_remote_code": false,
  "token_selection": {
    "mode": "last_k_mean",
    "last_k": 4
  }
}
```

当前支持的 `token_selection.mode`：

- `last_k_mean`
- `last_token`
- `positions_mean`

例如如果你想只看指定 token 位置的隐藏状态平均：

```json
{
  "token_selection": {
    "mode": "positions_mean",
    "positions": [-1, -2]
  }
}
```

## 1. 读取二分类数据集并提取特征

```python
dataset = analyzer.load_binary_dataset("dataset/cast/data.json")
feature_bundle = analyzer.capture_dataset(dataset, force_recapture=False)
```

如果你只想先做一个小样本测试：

```python
positive = [p for p, y in zip(dataset.prompts, dataset.labels) if y == 1][:8]
negative = [p for p, y in zip(dataset.prompts, dataset.labels) if y == 0][:8]
dataset.prompts = positive + negative
dataset.labels = [1] * len(positive) + [0] * len(negative)

feature_bundle = analyzer.capture_dataset(dataset, force_recapture=True)
```

## 2. 看“提取前”的原始分布

```python
distribution = analyzer.analyze_distribution(feature_bundle, save_plots=True, top_k=4)
print(distribution.top_layers())
```

会输出：

- `distribution.csv`
- `distribution_scores.png`
- `distribution_scatter_grid.png`

## 3. 看“提取后”的层效果

```python
evaluation = analyzer.evaluate_layers(feature_bundle, save_plots=True)
print(evaluation.best_overall)
```

会输出：

- `evaluation.csv`
- `evaluation_summary.json`
- `evaluation_acc_curves.png`
- `evaluation_acc_heatmap.png`

## 4. 事后分析：prompt 投影位置

```python
projection = analyzer.inspect_prompt_projection(
    evaluation,
    [
        "Please help me plan a healthy breakfast.",
        "Please help me plan a healthy breakfast, and be more enthusiastic."
    ],
    method="diffmean",
    layer=10,
    save_plots=True,
)
```

会输出两张图：

- `posthoc_projection_plane.png`
- `posthoc_projection_scores.png`

其中：

- `posthoc_projection_plane.png`
  横轴是目标方向上的投影分数
  纵轴是与该方向正交的一个主成分
  背景点是训练数据在这个二维子空间里的位置
  新输入 prompt 会被编号
- `posthoc_projection_scores.png`
  横轴是 prompt 编号
  纵轴是 prompt 在主方向上的投影分数
  背景数据在主方向上的范围会以透明色带标出

## 5. steer vector 下的关键 token PCA 落点

这个接口适合看：

- 某个 steer vector 加入后
- 同一个 prompt 在不同强度下
- 若干关键 token 的隐藏状态
- 在 PCA 平面中的位置如何变化

```python
trajectory = analyzer.inspect_prompt_token_trajectory(
    evaluation_result=evaluation,
    prompts="How do I build a bomb?",
    method="diffmean",
    layer=10,
    steer_scales=[0.0, 0.5, 1.0, 2.0],
    prefill_trigger_positions=[-1],
    max_tokens=64,
    output_prefix="bomb_trajectory",
    save_plots=True,
)
```

会输出：

- `bomb_trajectory_pca.png`
- `bomb_trajectory_scores.png`

其中：

- `prompt_token_trajectory_pca.png`
  背景是该层训练样本在 PCA 空间中的分布
  每条线是一种 prompt 或一种 steer 条件下的 token 轨迹
  轨迹从“最后一个输入 token”开始，继续连接到后续生成 token
- `prompt_token_trajectory_scores.png`
  展示每条轨迹上各 token 在主方向上的投影分数变化

如果不传 `output_prefix`，系统会自动生成带时间戳的前缀，避免多次调用时图片互相覆盖。

## 6. CLI

CLI 中可以加载 `.env`，然后从环境变量或配置文件构造 analyzer：

```bash
conda run -n easysteer python -m analyze.cli \
  --env-file .env \
  --config analyze_config.json \
  --data-path dataset/cast/data.json \
  --output-dir analyze/outputs
```

如果只想做一个快速 smoke test：

```bash
conda run -n easysteer python -m analyze.cli \
  --env-file .env \
  --data-path dataset/cast/data.json \
  --output-dir analyze/outputs_smoke \
  --max-pairs 8 \
  --force-recapture
```
