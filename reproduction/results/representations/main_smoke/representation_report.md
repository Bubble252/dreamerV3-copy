# DreamerV3 中间表征学习报告

本报告是学习诊断，不是论文复现结果。

## 如何阅读

- `deter`：GRU 历史记忆；
- `stoch`/`post.prob`：当前观测更新后的离散随机表征；
- `prior.prob`：只根据历史动作预测的表征；
- `feat`：actor、critic 和预测头读取的联合特征；
- KL：后验与先验的差异；
- effective rank：特征是否使用了多个方向；
- dead fraction：有多少离散 code 在每个 category 中几乎不用。

## 指标

```text
episode_00.npz: effective_rank=316.900, kl_mean=21.336863, dead_fraction=0.838
```

`calibration.csv` 按预测分位 bin 汇总 reward、continuation 与 value 的预测均值、目标均值和 MAE；它用于检查可靠性，不证明因果。

![PCA](plots/feature_pca.png)

![KL](plots/posterior_prior_kl.png)
