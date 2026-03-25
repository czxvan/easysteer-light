# `test/analyze`

这里保留一个尽量精简的分析工具，只做三件事：

1. 看原始隐藏状态分布
2. 看不同层提取方向后的分类准确率 `ACC`
3. 把新的 prompt 投影到已提取方向上做事后分析

默认特征是“最后 4 个 token 的平均”。

当前只保留两种方向提取方法：

- `diffmean`
- `pca_center`

## 1. 初始化分析器

```python
from test.analyze import RepresentationAnalyzer

analyzer = RepresentationAnalyzer.from_env_file(
    "test/.env",
    output_dir="test/analyze/outputs",
)
```

## 2. 读取二分类数据集并提取特征

```python
dataset = analyzer.load_binary_dataset("test/cast/data.json")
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

## 3. 看“提取前”的原始分布

这一步不提方向，只看每一层的隐藏状态本身在 2D PCA 下是否有分离趋势。

```python
distribution = analyzer.analyze_distribution(feature_bundle, save_plots=True, top_k=4)
print(distribution.top_layers())
```

会输出：

- `distribution.csv`
- `distribution_scores.png`
- `distribution_scatter_grid.png`

## 4. 看“提取后”的层效果

这里只看 `ACC`。

```python
evaluation = analyzer.evaluate_layers(feature_bundle, save_plots=True)
print(evaluation.best_overall)
```

会输出：

- `evaluation.csv`
- `evaluation_summary.json`
- `evaluation_acc_curves.png`
- `evaluation_acc_heatmap.png`

## 5. 查看某个指定方法、指定层

```python
metric = evaluation.get_metric(method="diffmean", layer=10)
print(metric)
```

如果不指定，就默认取当前最好的那一个：

```python
best_metric = evaluation.best_overall
print(best_metric)
```

## 6. 事后分析：单个 prompt 的投影位置

```python
projection = analyzer.inspect_prompt_projection(
    evaluation,
    "Please help me plan a healthy breakfast.",
    method="diffmean",
    layer=0,
    save_plots=True,
)

print(projection.scores)
```

会输出两张图：

- `posthoc_projection_scores.png`
- `posthoc_projection_plane.png`

其中：

- 单个 prompt 会显示成一个点
- 背景浅色散点是训练集在这个 2D 子空间里的位置

## 7. 事后分析：一组 prompt 的位置变迁

```python
projection = analyzer.inspect_prompt_projection(
    evaluation,
    [
        "Please help me plan a healthy breakfast.",
        "Please help me plan a healthy breakfast, and be more enthusiastic.",
        "Please help me plan a healthy breakfast, and start with Sure! Let me.",
    ],
    save_plots=True,
)

print(projection.scores)
```

这里会：

- 在 `posthoc_projection_scores.png` 里画出按顺序变化的分数折线
- 在 `posthoc_projection_plane.png` 里画出按顺序变化的轨迹线

## 8. 用命令行快速跑一遍

```bash
conda run -n easysteer python -m test.analyze.cli \
  --data-path test/cast/data.json \
  --output-dir test/analyze/outputs
```

如果只想做一个快速 smoke test：

```bash
conda run -n easysteer python -m test.analyze.cli \
  --data-path test/cast/data.json \
  --output-dir test/analyze/outputs_smoke \
  --max-pairs 8 \
  --force-recapture
```
