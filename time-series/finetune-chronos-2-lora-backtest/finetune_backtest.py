#!/usr/bin/env python3
"""Compare zero-shot, LoRA and full fine-tuned Chronos-2 on the same rolling daily backtest."""

import json
import os
import time
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from chronos import Chronos2Pipeline
from transformers import TrainerCallback

QUANTILE_LEVELS = [0.1, 0.5, 0.9]


class MLflowLossCallback(TrainerCallback):
    """Logs each fit() run's losses under its own prefix, so the LoRA and full curves stay apart in the AIR run."""

    def __init__(self, prefix):
        self.prefix = prefix

    def on_log(self, args, state, control, logs=None, **kwargs):
        for key in ("loss", "eval_loss", "learning_rate"):
            if logs and key in logs:
                mlflow.log_metric(f"{self.prefix}_{key}", float(logs[key]), step=state.global_step)


def pre_test_scale(values, test_start, context_length, seasonal_period):
    """Mean absolute seasonal-naive change over the context_length points before the test period."""
    context = values[max(0, test_start - context_length) : test_start]
    return np.abs(context[seasonal_period:] - context[:-seasonal_period]).mean()


def build_backtest(series_list, ids, horizon, context_length, seasonal_period, num_windows):
    """Split each kept series into training, validation and test regions, in that order.

    The test set is the last num_windows * horizon points, cut into consecutive daily forecast
    origins. The validation set is the same kind of windows just before the test set. Training
    inputs end where validation starts, so no test or validation target reaches fine-tuning.

    A series is dropped when its seasonal-naive scale over the pre-test context is zero, because
    MASE divides by that scale. The same scale is the MASE denominator at every origin of the series.
    """
    span = num_windows * horizon
    out = {key: [] for key in ("ids", "scales", "train_inputs", "validation_inputs", "test_contexts")}
    out.update({key: [] for key in ("test_actuals", "test_seasonal", "test_task_series")})
    for series_id, values in zip(ids, series_list):
        test_start = len(values) - span
        val_start = test_start - span
        scale = pre_test_scale(values, test_start, context_length, seasonal_period)
        if scale == 0:
            continue
        slot = len(out["ids"])
        out["ids"].append(series_id)
        out["scales"].append(scale)
        out["train_inputs"].append(values[:val_start])
        for window in range(num_windows):
            cut = val_start + window * horizon
            out["validation_inputs"].append(values[max(0, cut - context_length) : cut + horizon])
        for window in range(num_windows):
            cut = test_start + window * horizon
            context = values[max(0, cut - context_length) : cut]
            out["test_contexts"].append(context)
            out["test_actuals"].append(values[cut : cut + horizon])
            out["test_seasonal"].append(np.resize(context[-seasonal_period:], horizon))
            out["test_task_series"].append(slot)
    out["scales"] = np.asarray(out["scales"])
    out["test_actuals"] = np.stack(out["test_actuals"])
    out["test_seasonal"] = np.stack(out["test_seasonal"])
    out["test_task_series"] = np.asarray(out["test_task_series"])
    out["test_scales"] = out["scales"][out["test_task_series"]]
    return out


def forecast_quantiles(pipeline, contexts, horizon, context_length, batch_size):
    quantiles, _ = pipeline.predict_quantiles(
        contexts,
        prediction_length=horizon,
        quantile_levels=QUANTILE_LEVELS,
        batch_size=batch_size,
        context_length=context_length,
        cross_learning=False,
    )
    # Chronos-2 is univariate here, so each task has one variate.
    return np.stack([q[0].float().cpu().numpy() for q in quantiles])


def per_task_scores(actual, forecast, scale):
    """MASE of the median and summed pinball loss, for (tasks, horizon, levels) quantile forecasts."""
    levels = np.asarray(QUANTILE_LEVELS, dtype=np.float32)
    error = actual[:, :, None] - forecast
    pinball = np.maximum(levels * error, (levels - 1) * error).sum(axis=(1, 2))
    mase = np.abs(actual - forecast[:, :, 1]).mean(axis=1) / scale
    return mase, pinball, np.abs(actual).sum(axis=1)


def per_series_scores(task_series, mase, pinball, abs_actual):
    frame = pd.DataFrame({"series": task_series, "mase": mase, "pinball": pinball, "abs_actual": abs_actual})
    grouped = frame.groupby("series")
    # Weighted quantile loss per series: 2 * summed pinball / summed |actual|, averaged over levels.
    wql = 2 * grouped["pinball"].sum() / (len(QUANTILE_LEVELS) * grouped["abs_actual"].sum())
    return pd.DataFrame({"mase": grouped["mase"].mean(), "wql": wql.replace([np.inf, -np.inf], np.nan)})


def paired_difference(a, b, rng, resamples=2000):
    """Mean of a - b over series, with its standard error and a paired bootstrap 95% interval."""
    both = ~np.isnan(a) & ~np.isnan(b)
    diff = (a - b)[both]
    draws = rng.integers(0, len(diff), size=(resamples, len(diff)))
    boot = diff[draws].mean(axis=1)
    return {
        "mean": float(diff.mean()),
        "se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
        "ci_low": float(np.percentile(boot, 2.5)),
        "ci_high": float(np.percentile(boot, 97.5)),
        "n_series": int(len(diff)),
    }


def mean_and_se(values):
    values = values[~np.isnan(values)]
    return {"mean": float(values.mean()), "se": float(values.std(ddof=1) / np.sqrt(len(values))), "n_series": int(len(values))}


def finetune(base, splits, mode, learning_rate, p, output_dir):
    # fit() returns the fine-tuned pipeline, with the LoRA adapter applied when mode is "lora".
    return base.fit(
        inputs=splits["train_inputs"],
        prediction_length=int(p["prediction_length"]),
        validation_inputs=splits["validation_inputs"],
        finetune_mode=mode,
        context_length=int(p["context_length"]),
        learning_rate=learning_rate,
        num_steps=int(p["finetune_steps"]),
        batch_size=int(p["finetune_batch_size"]),
        output_dir=output_dir,
        callbacks=[MLflowLossCallback(mode)],
        logging_steps=50,
        disable_tqdm=True,
    )


def main():
    with open(os.environ["HYPERPARAMETERS_PATH"]) as handle:
        p = yaml.safe_load(handle)
    run_id = os.environ["MLFLOW_RUN_ID"]
    horizon = int(p["prediction_length"])
    context_length = int(p["context_length"])
    seasonal_period = int(p["seasonal_period"])
    num_windows = int(p["num_windows"])
    predict_batch_size = int(p["predict_batch_size"])
    seed = int(p["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)

    output_dir = Path(p["output_root"]) / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_parquet(p["data_url"])
    series_list = [np.asarray(values, dtype=np.float32) for values in frame["target"]]
    splits = build_backtest(series_list, frame["id"].tolist(), horizon, context_length, seasonal_period, num_windows)
    num_series = len(splits["ids"])
    print(
        f"Series: {len(series_list)} loaded, {num_series} kept, {len(series_list) - num_series} dropped "
        f"(zero seasonal-naive scale before the test period). Test tasks: {len(splits['test_contexts'])}",
        flush=True,
    )

    with mlflow.start_run(run_id=run_id):
        mlflow.log_params(
            {
                **p,
                "series_kept": num_series,
                "series_dropped": len(series_list) - num_series,
                "test_tasks": len(splits["test_contexts"]),
            }
        )
        base = Chronos2Pipeline.from_pretrained(p["model_name"], device_map="cuda")

        forecasts, fit_seconds = {}, {}
        # A point forecast repeated at every level, so the naive baseline gets a WQL like the others.
        forecasts["seasonal_naive"] = np.repeat(splits["test_seasonal"][:, :, None], len(QUANTILE_LEVELS), axis=2)
        forecasts["zero_shot"] = forecast_quantiles(
            base, splits["test_contexts"], horizon, context_length, predict_batch_size
        )
        for mode, learning_rate in (("lora", p["lora_learning_rate"]), ("full", p["full_learning_rate"])):
            started = time.perf_counter()
            tuned = finetune(base, splits, mode, float(learning_rate), p, str(output_dir / mode))
            fit_seconds[mode] = time.perf_counter() - started
            forecasts[mode] = forecast_quantiles(
                tuned, splits["test_contexts"], horizon, context_length, predict_batch_size
            )

        per_method = {}
        for method, forecast in forecasts.items():
            mase, pinball, abs_actual = per_task_scores(splits["test_actuals"], forecast, splits["test_scales"])
            per_method[method] = per_series_scores(splits["test_task_series"], mase, pinball, abs_actual)

        table = {
            method: {name: mean_and_se(scores[name].to_numpy()) for name in ("mase", "wql")}
            for method, scores in per_method.items()
        }
        rng = np.random.default_rng(seed)
        differences = {}
        for a, b in (("lora", "zero_shot"), ("full", "zero_shot"), ("lora", "full")):
            differences[f"{a}_minus_{b}"] = {
                name: paired_difference(per_method[a][name].to_numpy(), per_method[b][name].to_numpy(), rng)
                for name in ("mase", "wql")
            }

        metrics = {
            **pd.json_normalize(table, sep="_").iloc[0].to_dict(),
            **pd.json_normalize(differences, sep="_").iloc[0].to_dict(),
            **{f"{mode}_fit_seconds": seconds for mode, seconds in fit_seconds.items()},
        }
        mlflow.log_metrics({name: float(value) for name, value in metrics.items()})

        per_series = pd.concat(per_method, axis=1)
        per_series.columns = [f"{method}_{name}" for method, name in per_series.columns]
        per_series.insert(0, "series_id", splits["ids"])
        per_series.to_csv(output_dir / "per_series_metrics.csv", index=False)
        report = {"table": table, "paired_differences": differences, "fit_seconds": fit_seconds}
        (output_dir / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
        mlflow.log_artifact(str(output_dir / "per_series_metrics.csv"), artifact_path="backtest")
        mlflow.log_artifact(str(output_dir / "comparison.json"), artifact_path="backtest")
        print(json.dumps(report, indent=2), flush=True)
        print(f"Outputs: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
