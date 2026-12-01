#!/usr/bin/env python3
"""Build learning-oriented metrics and plots from representation arrays."""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np


matplotlib.use("Agg")
import matplotlib.pyplot as plt


HORIZONS = [1, 5, 15, 45]


def effective_rank(features: np.ndarray) -> float | None:
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or features.shape[0] == 0:
        return None
    centered = features - features.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    singular = singular[singular > 0]
    if singular.size == 0:
        return 0.0
    probabilities = singular / singular.sum()
    entropy = -(probabilities * np.log(probabilities)).sum()
    return float(np.exp(entropy))


def stable_rank(matrix: np.ndarray) -> float:
    matrix = np.asarray(matrix, dtype=np.float64)
    singular = np.linalg.svd(matrix, compute_uv=False)
    denominator = float(singular[0] ** 2) if singular.size else 0.0
    return 0.0 if denominator == 0.0 else float(np.sum(singular**2) / denominator)


def categorical_stats(logits: np.ndarray) -> dict[str, Any]:
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    usage = probabilities.mean(axis=0)
    entropy = -(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0))).sum(-1)
    dead = usage < (1.0 / probabilities.shape[-1])
    return {
        "usage": usage,
        "entropy": entropy.mean(axis=-1),
        "dead_fraction": float(dead.mean()),
    }


def discounted_returns(rewards: np.ndarray, discounts: np.ndarray, gamma: float = 0.997):
    returns = np.zeros_like(rewards, dtype=np.float64)
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = float(rewards[index]) + gamma * float(discounts[index]) * running
        returns[index] = running
    return returns


def calibration_bins(
    predictions: np.ndarray,
    targets: np.ndarray,
    bins: int = 10,
) -> list[dict[str, float | int]]:
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1)
    if predictions.shape != targets.shape:
        raise ValueError("predictions and targets must have the same shape")
    if predictions.size == 0:
        return []
    edges = np.quantile(predictions, np.linspace(0.0, 1.0, bins + 1))
    edges = np.unique(edges)
    if edges.size == 1:
        assignment = np.zeros_like(predictions, dtype=np.int64)
        effective_bins = 1
    else:
        effective_bins = edges.size - 1
        assignment = np.clip(np.digitize(predictions, edges[1:-1]), 0, effective_bins - 1)
    rows = []
    for index in range(effective_bins):
        mask = assignment == index
        if not mask.any():
            continue
        rows.append(
            {
                "bin": index,
                "count": int(mask.sum()),
                "prediction_mean": float(predictions[mask].mean()),
                "target_mean": float(targets[mask].mean()),
                "mae": float(np.abs(predictions[mask] - targets[mask]).mean()),
            }
        )
    return rows


def load_episodes(root: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(root.rglob("episode_*.npz")):
        with np.load(path) as data:
            arrays = {name: data[name] for name in data.files}
        metadata_path = path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        records.append({"path": path, "arrays": arrays, "metadata": metadata})
    return records


def write_training_metrics(root: Path, metrics_path: Path) -> dict[str, Any]:
    rows = [
        json.loads(line)
        for line in metrics_path.read_text().splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"no metrics in {metrics_path}")
    columns = sorted({key for row in rows for key in row})
    root.mkdir(parents=True, exist_ok=True)
    plots = root / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    with (root / "training_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    plot_columns = [
        key
        for key in (
            "model_loss",
            "kl",
            "actor_entropy",
            "value_loss",
            "fps",
        )
        if key in columns
    ]
    if plot_columns:
        fig, axes = plt.subplots(
            len(plot_columns), 1, figsize=(8, 2.2 * len(plot_columns)), squeeze=False
        )
        for axis, key in zip(axes[:, 0], plot_columns):
            values = [
                (row.get("step", index), row[key])
                for index, row in enumerate(rows)
                if key in row
            ]
            axis.plot([value[0] for value in values], [value[1] for value in values])
            axis.set_title(key)
        fig.tight_layout()
        fig.savefig(plots / "training_health.png", dpi=160)
        plt.close(fig)

    manifest_path = root / "representation_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    )
    manifest["training_metrics"] = {
        "source": str(metrics_path),
        "rows": len(rows),
        "columns": columns,
    }
    manifest["rows"] = len(rows)
    manifest["columns"] = columns
    outputs = manifest.setdefault("outputs", [])
    for name in ("training_metrics.csv", "plots/training_health.png"):
        if name not in outputs:
            outputs.append(name)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def episode_metrics(record: dict[str, Any]) -> dict[str, Any]:
    arrays = record["arrays"]
    post = categorical_stats(arrays["post.logit"])
    prior = categorical_stats(arrays["prior.logit"])
    post_prob = arrays["post.prob"]
    prior_prob = arrays["prior.prob"]
    kl = np.sum(
        post_prob * (np.log(np.clip(post_prob, 1e-12, 1.0)) - np.log(np.clip(prior_prob, 1e-12, 1.0))),
        axis=(1, 2),
    )
    returns = discounted_returns(arrays["reward"], arrays["discount"])
    metrics = {
        "path": str(record["path"]),
        "effective_rank": effective_rank(arrays["feat"].reshape(len(arrays["feat"]), -1)),
        "stable_rank": stable_rank(arrays["feat"]),
        "post_entropy_mean": float(post["entropy"].mean()),
        "prior_entropy_mean": float(prior["entropy"].mean()),
        "dead_fraction": post["dead_fraction"],
        "kl_mean": float(kl.mean()),
        "deter_mean": float(arrays["deter"].mean()),
        "deter_std": float(arrays["deter"].std()),
        "deter_norm_mean": float(np.linalg.norm(arrays["deter"], axis=-1).mean()),
        "stoch_mean": float(arrays["post.stoch"].mean()),
        "stoch_std": float(arrays["post.stoch"].std()),
        "stoch_norm_mean": float(np.linalg.norm(arrays["post.stoch"], axis=-1).mean()),
        "action_mean": float(arrays["action"].mean()),
        "action_std": float(arrays["action"].std()),
        "action_abs_mean": float(np.abs(arrays["action"]).mean()),
        "action_saturation": float((np.abs(arrays["action"]) >= 0.99).mean()),
        "action_smoothness": float(
            np.linalg.norm(np.diff(arrays["action"], axis=0), axis=-1).mean()
        ),
        "action_sensitivity_feature_mean": float(
            arrays["action_sensitivity_feature"].mean()
        ),
        "action_sensitivity_reward_abs_mean": float(
            np.abs(arrays["action_sensitivity_reward"]).mean()
        ),
        "action_sensitivity_value_abs_mean": float(
            np.abs(arrays["action_sensitivity_value"]).mean()
        ),
        "reward_mae": float(np.abs(arrays["reward_pred"] - arrays["reward"]).mean()),
        "reward_correlation": float(
            np.corrcoef(arrays["reward_pred"], arrays["reward"])[0, 1]
        )
        if len(arrays["reward"]) > 1
        and np.std(arrays["reward_pred"]) > 0
        and np.std(arrays["reward"]) > 0
        else 0.0,
        "continuation_brier": float(
            np.mean(
                (
                    arrays["continuation_pred"]
                    - (1.0 - arrays["is_terminal"].astype(np.float32))
                )
                ** 2
            )
        ),
        "value_mae": float(np.abs(arrays["value"] - returns).mean()),
        "value_correlation": float(
            np.corrcoef(arrays["value"], returns)[0, 1]
        )
        if (
            len(returns) > 1
            and np.std(arrays["value"]) > 0
            and np.std(returns) > 0
        )
        else 0.0,
        "one_step_bellman_residual": float(
            np.mean(
                np.abs(
                    arrays["value"][:-1]
                    - (
                        arrays["reward"][:-1]
                        + arrays["discount"][:-1] * arrays["value"][1:]
                    )
                )
            )
        )
        if len(returns) > 1
        else 0.0,
        "kl": kl,
        "returns": returns,
    }
    if "reconstruction_mse" in arrays:
        metrics["reconstruction_mse_mean"] = float(
            np.asarray(arrays["reconstruction_mse"]).mean()
        )
    if "open_loop_reward_mse_by_horizon" in arrays:
        for horizon, value in zip(
            HORIZONS, arrays["open_loop_reward_mse_by_horizon"]
        ):
            metrics[f"open_loop_reward_mse_h{horizon}"] = float(value)
    if "posterior_prior_kl_by_horizon" in arrays:
        for horizon, value in zip(
            HORIZONS, arrays["posterior_prior_kl_by_horizon"]
        ):
            metrics[f"posterior_prior_kl_h{horizon}"] = float(value)
    return metrics


def write_outputs(root: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError(f"no episode_*.npz files under {root}")
    rows = [episode_metrics(record) for record in records]
    plots = root / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    scalar_fields = [
        key
        for key in rows[0]
        if key not in {"path", "kl", "returns"}
    ]
    with (root / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", *scalar_fields])
        writer.writeheader()
        for row in rows:
            writer.writerow({"path": row["path"], **{key: row[key] for key in scalar_fields}})

    heatmap_fields = ["checkpoint", "episode", "domain", "task", *scalar_fields]
    with (root / "checkpoint_metric_heatmap.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=heatmap_fields)
        writer.writeheader()
        for record, row in zip(records, rows):
            metadata = record["metadata"]
            writer.writerow(
                {
                    "checkpoint": Path(row["path"]).parent.name,
                    "episode": metadata.get("episode"),
                    "domain": metadata.get("domain"),
                    "task": metadata.get("task"),
                    **{key: row[key] for key in scalar_fields},
                }
            )

    with (root / "latent_dimension_stats.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["path", "array", "dimension", "mean", "std", "min", "max"],
        )
        writer.writeheader()
        for record in records:
            for name in ("deter", "post.stoch", "feat"):
                values = np.asarray(record["arrays"][name]).reshape(
                    len(record["arrays"][name]), -1
                )
                for dimension in range(values.shape[1]):
                    column = values[:, dimension]
                    writer.writerow(
                        {
                            "path": record["path"],
                            "array": name,
                            "dimension": dimension,
                            "mean": float(column.mean()),
                            "std": float(column.std()),
                            "min": float(column.min()),
                            "max": float(column.max()),
                        }
                    )

    calibration_rows = []
    for record in records:
        arrays = record["arrays"]
        targets = discounted_returns(arrays["reward"], arrays["discount"])
        calibration_rows.extend(
            {
                "path": str(record["path"]),
                "quantity": "reward",
                **row,
            }
            for row in calibration_bins(arrays["reward_pred"], arrays["reward"])
        )
        calibration_rows.extend(
            {
                "path": str(record["path"]),
                "quantity": "continuation",
                **row,
            }
            for row in calibration_bins(
                arrays["continuation_pred"],
                1.0 - arrays["is_terminal"].astype(np.float32),
            )
        )
        calibration_rows.extend(
            {
                "path": str(record["path"]),
                "quantity": "value",
                **row,
            }
            for row in calibration_bins(arrays["value"], targets)
        )
    with (root / "calibration.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "path",
                "quantity",
                "bin",
                "count",
                "prediction_mean",
                "target_mean",
                "mae",
            ],
        )
        writer.writeheader()
        writer.writerows(calibration_rows)

    features = np.concatenate([record["arrays"]["feat"] for record in records], axis=0)
    centered = features - features.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    plt.figure(figsize=(7, 5))
    offset = 0
    for record in records:
        count = len(record["arrays"]["feat"])
        projection = centered[offset : offset + count] @ vh[:2].T
        offset += count
        implementation = record["metadata"].get(
            "implementation", "dreamerv3-torch"
        )
        checkpoint = Path(record["path"]).parent.name
        label = f"{implementation}:{checkpoint}"
        plt.plot(projection[:, 0], projection[:, 1], linewidth=0.6, alpha=0.5)
        plt.scatter(
            projection[:, 0],
            projection[:, 1],
            s=8,
            alpha=0.7,
            label=label,
        )
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.title("Dreamer feature PCA")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(plots / "feature_pca.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4))
    for index, row in enumerate(rows):
        plt.plot(row["kl"], label=f"episode {index}")
    plt.xlabel("step")
    plt.ylabel("posterior-prior KL")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots / "posterior_prior_kl.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4))
    for index, record in enumerate(records):
        record_arrays = record["arrays"]
        plt.plot(
            np.linalg.norm(record_arrays["deter"], axis=-1),
            label=f"episode {index} deter",
        )
        plt.plot(
            np.linalg.norm(record_arrays["post.stoch"], axis=-1),
            label=f"episode {index} stoch",
        )
    plt.xlabel("step")
    plt.ylabel("L2 norm")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots / "latent_norms.png", dpi=160)
    plt.close()

    usage = np.mean(
        [categorical_stats(record["arrays"]["post.logit"])["usage"] for record in records],
        axis=0,
    )
    plt.figure(figsize=(8, 4))
    plt.imshow(usage.T, aspect="auto", interpolation="nearest")
    plt.xlabel("category")
    plt.ylabel("code")
    plt.colorbar(label="mean posterior probability")
    plt.tight_layout()
    plt.savefig(plots / "code_usage.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 4))
    first = records[0]["arrays"]
    first_returns = discounted_returns(first["reward"], first["discount"])
    plt.plot(first["reward"], label="reward")
    plt.plot(first["reward_pred"], label="reward prediction")
    plt.plot(first["continuation_pred"], label="continuation prediction")
    plt.plot(first["value"], label="value")
    plt.plot(first_returns, label="offline discounted return")
    plt.xlabel("step")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots / "prediction_curves.png", dpi=160)
    plt.close()

    plt.figure(figsize=(6, 5))
    for quantity in ("reward", "continuation", "value"):
        subset = [row for row in calibration_rows if row["quantity"] == quantity]
        plt.plot(
            [row["prediction_mean"] for row in subset],
            [row["target_mean"] for row in subset],
            marker="o",
            label=quantity,
        )
    lower = min(
        min(row["prediction_mean"], row["target_mean"]) for row in calibration_rows
    )
    upper = max(
        max(row["prediction_mean"], row["target_mean"]) for row in calibration_rows
    )
    plt.plot([lower, upper], [lower, upper], linestyle="--", color="black")
    plt.xlabel("prediction mean")
    plt.ylabel("target mean")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots / "calibration.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 4))
    action = first["action"]
    for dimension in range(min(3, action.shape[-1])):
        plt.plot(action[:, dimension], label=f"action[{dimension}]")
    plt.xlabel("step")
    plt.ylabel("normalized action")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots / "action_curves.png", dpi=160)
    plt.close()

    sensitivity = {
        key: np.mean(
            [record["arrays"][key].mean(axis=0) for record in records], axis=0
        )
        for key in (
            "action_sensitivity_feature",
            "action_sensitivity_reward",
            "action_sensitivity_value",
        )
    }
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for axis, (name, values) in zip(axes, sensitivity.items()):
        image = axis.imshow(values, aspect="auto", interpolation="nearest")
        axis.set_title(name.removeprefix("action_sensitivity_"))
        axis.set_xlabel("delta")
        axis.set_ylabel("action dimension")
        axis.set_xticks(range(values.shape[1]), ["-0.5", "+0.5"])
        fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(plots / "action_sensitivity.png", dpi=160)
    plt.close(fig)

    if "open_loop_reward_mse_by_horizon" in records[0]["arrays"]:
        reward_errors = np.mean(
            [
                record["arrays"]["open_loop_reward_mse_by_horizon"]
                for record in records
            ],
            axis=0,
        )
        series = [("reward absolute error", reward_errors)]
        if "posterior_prior_kl_by_horizon" in records[0]["arrays"]:
            series.append(
                (
                    "posterior-prior KL",
                    np.mean(
                        [
                            record["arrays"]["posterior_prior_kl_by_horizon"]
                            for record in records
                        ],
                        axis=0,
                    ),
                )
            )
        if "open_loop_mse_by_horizon" in records[0]["arrays"]:
            series.append(
                (
                    "image MSE",
                    np.mean(
                        [
                            record["arrays"]["open_loop_mse_by_horizon"]
                            for record in records
                        ],
                        axis=0,
                    ),
                )
            )
        fig, axes = plt.subplots(
            1, len(series), figsize=(4.5 * len(series), 3.5), squeeze=False
        )
        for axis, (label, values) in zip(axes[0], series):
            axis.plot(HORIZONS, values, marker="o")
            axis.set_title(label)
            axis.set_xlabel("open-loop horizon")
            axis.set_xticks(HORIZONS)
        fig.tight_layout()
        fig.savefig(plots / "open_loop_horizons.png", dpi=160)
        plt.close(fig)

    has_vision = all(
        "reconstruction_image" in record["arrays"] for record in records
    )
    if has_vision:
        plt.figure(figsize=(8, 4))
        for index, record in enumerate(records):
            plt.plot(
                record["arrays"]["reconstruction_mse"],
                label=f"episode {index}",
            )
        plt.xlabel("step")
        plt.ylabel("reconstruction MSE")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plots / "reconstruction_mse.png", dpi=160)
        plt.close()

        sample = records[0]["arrays"]
        indices = np.linspace(
            0,
            len(sample["observation_image"]) - 1,
            min(6, len(sample["observation_image"])),
        ).astype(int)
        fig, axes = plt.subplots(2, len(indices), figsize=(2 * len(indices), 4))
        for column, index in enumerate(indices):
            axes[0, column].imshow(
                np.clip(sample["observation_image"][index], 0, 255).astype(np.uint8)
            )
            axes[0, column].set_title(f"step {index}")
            axes[0, column].axis("off")
            axes[1, column].imshow(
                np.clip(sample["reconstruction_image"][index], 0.0, 1.0)
            )
            axes[1, column].axis("off")
        fig.tight_layout()
        fig.savefig(plots / "vision_reconstruction.png", dpi=160)
        plt.close(fig)

    report = [
        "# DreamerV3 中间表征学习报告",
        "",
        "本报告是学习诊断，不是论文复现结果。",
        "",
        "## 如何阅读",
        "",
        "- `deter`：GRU 历史记忆；",
        "- `stoch`/`post.prob`：当前观测更新后的离散随机表征；",
        "- `prior.prob`：只根据历史动作预测的表征；",
        "- `feat`：actor、critic 和预测头读取的联合特征；",
        "- KL：后验与先验的差异；",
        "- effective rank：特征是否使用了多个方向；",
        "- dead fraction：有多少离散 code 在每个 category 中几乎不用。",
        "",
        "## 指标",
        "",
        "```text",
    ]
    for row in rows:
        report.append(
            f"{Path(row['path']).name}: effective_rank={row['effective_rank']:.3f}, "
            f"kl_mean={row['kl_mean']:.6f}, dead_fraction={row['dead_fraction']:.3f}"
        )
    report.extend(
        [
            "```",
            "",
            "`calibration.csv` 按预测分位 bin 汇总 reward、continuation 与 value 的"
            "预测均值、目标均值和 MAE；它用于检查可靠性，不证明因果。",
            "",
            "![PCA](plots/feature_pca.png)",
            "",
            "![KL](plots/posterior_prior_kl.png)",
            "",
        ]
    )
    (root / "representation_report.md").write_text("\n".join(report))
    (root / "representation_report.html").write_text(
        "<html><body><pre>"
        + html.escape("\n".join(report))
        + "</pre><img src='plots/feature_pca.png'><img src='plots/posterior_prior_kl.png'></body></html>"
    )
    (root / "index.html").write_text(
        "\n".join(
            [
                "<!doctype html><html><head><meta charset='utf-8'>",
                "<title>DreamerV3 representation diagnostics</title></head><body>",
                "<h1>DreamerV3 中间表征学习包</h1>",
                "<p>学习诊断，不是论文复现结论。</p>",
                "<ul>",
                "<li><a href='representation_report.md'>中文报告</a></li>",
                "<li><a href='metrics.csv'>episode metrics</a></li>",
                "<li><a href='checkpoint_metric_heatmap.csv'>checkpoint heatmap data</a></li>",
                "<li><a href='calibration.csv'>calibration bins</a></li>",
                "<li><a href='plots/feature_pca.png'>feature PCA</a></li>",
                "<li><a href='plots/posterior_prior_kl.png'>posterior-prior KL</a></li>",
                "</ul>",
                "<iframe src='representation_report.html' style='width:100%;height:70vh'></iframe>",
                "</body></html>",
            ]
        )
    )
    analysis_manifest = {
        "episodes": len(records),
        "metrics": scalar_fields,
        "calibration_rows": len(calibration_rows),
        "learning_artifact": True,
        "paper_comparison": False,
        "outputs": [
            "metrics.csv",
            "calibration.csv",
            "checkpoint_metric_heatmap.csv",
            "latent_dimension_stats.csv",
            "representation_report.md",
            "representation_report.html",
            "index.html",
            "plots/feature_pca.png",
            "plots/posterior_prior_kl.png",
            "plots/latent_norms.png",
            "plots/code_usage.png",
            "plots/prediction_curves.png",
            "plots/calibration.png",
            "plots/action_curves.png",
            "plots/action_sensitivity.png",
            "plots/open_loop_horizons.png",
        ],
    }
    if has_vision:
        analysis_manifest["outputs"].extend(
            ["plots/reconstruction_mse.png", "plots/vision_reconstruction.png"]
        )
    manifest_path = root / "representation_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    )
    manifest.update(analysis_manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--metrics-jsonl", type=Path)
    args = parser.parse_args()
    records = load_episodes(args.root)
    manifest = write_outputs(args.root, records)
    if args.metrics_jsonl is not None:
        manifest = write_training_metrics(args.root, args.metrics_jsonl)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
