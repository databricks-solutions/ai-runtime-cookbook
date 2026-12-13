# Fine-tuning Chronos-2 with LoRA and full fine-tuning, on a rolling backtest

This recipe asks whether fine-tuning a time-series foundation model beats zero-shot forecasting on one dataset. It compares [amazon/chronos-2](https://huggingface.co/amazon/chronos-2) with a LoRA fine-tune and a full fine-tune, using `Chronos2Pipeline.fit()`. All three are scored on the same 14 daily origins for 320 hourly electricity series, on one A10 GPU.

The [zero-shot forecasting recipe](../time-series-forecasting-chronos-3/) covers forecasting without fine-tuning, and uses the newer Chronos-3. This recipe stays on Chronos-2 because `chronos-forecasting` 3.0.0 does not support fine-tuning Chronos-3. It covers the decision after zero-shot: whether to fine-tune, and which mode to use.

Data comes from the `monash_electricity_hourly` config of [autogluon/chronos_datasets](https://huggingface.co/datasets/autogluon/chronos_datasets), licensed CC BY 4.0. It has 321 hourly client series of 26,304 points each. One series is dropped because its MASE scale (defined under Metrics below) is zero, which leaves 320 series.

The last 14 days (336 hours) are the test set. It is cut into 14 consecutive daily origins of 24 hours each. The 14 days before it are the validation set. Training inputs end where validation starts. Validation inputs end at their last validation target, which is before the test set. Test targets are never used for fine-tuning, checkpoint selection, or hyperparameters.

Methods:

- Seasonal naive: the previous day's values, as a floor.
- Zero-shot Chronos-2.
- LoRA fine-tuning with `learning_rate=1e-5`, the value the `fit()` docstring recommends for LoRA, and the default LoRA config.
- Full fine-tuning with `learning_rate=1e-6`, the `fit()` default.

The Chronos-2 quickstart fine-tunes at higher rates, `1e-5` for full and `1e-4` for LoRA. This recipe does not run those rates.

Both fine-tunes run 500 steps at batch size 64, with a 2,048-point context. These settings were fixed before any run and not tuned. Read the comparison as "library-default settings", not "best possible fine-tune". `fit()` keeps the checkpoint with the lowest validation loss (`load_best_model_at_end`, metric `eval_loss`), and the validation loss is logged to the AIR run.

Metrics, per series and averaged over its 14 origins:

- MASE: mean absolute error of the median forecast, divided by the series' seasonal-naive scale at lag 24. That scale is the mean absolute seasonal-naive change over the 2,048 points before the test period. It is one value per series, used at every origin.
- WQL: 2 times the summed pinball loss at levels 0.1, 0.5 and 0.9, divided by the summed absolute actuals, averaged over those levels. The seasonal-naive forecast is repeated at all three levels, so it has a WQL too.

Uncertainty treats series as the independent unit. The 14 targets of one series are non-overlapping 24-hour blocks, but their 2,048-point contexts share most of their history. Each metric is reported as its mean across series, with its standard error across series. Differences are paired per series, with a paired bootstrap 95% interval over series (2,000 resamples). A fine-tune counts as better only if its interval for the difference excludes zero.

## Before you run

The model and dataset are public, and no Hugging Face token is needed. The run writes the fine-tuned checkpoints to `parameters.output_root`, which is a Unity Catalog volume directory. It must exist and be writable. To use another volume, submit with this override:

```bash
databricks air run -f workload.yaml --override parameters.output_root=/Volumes/<catalog>/<schema>/<volume>/<dir> --watch
```

## Run

```bash
databricks air run -f workload.yaml --watch
```

## Results

One run, on 320 series and 4,480 test tasks (320 series times 14 origins). Container time was 9 minutes 4 seconds. The LoRA fit took 236 seconds and the full fit took 229 seconds.

Full fine-tuning is slightly better than zero-shot on both metrics, and both intervals exclude zero. LoRA is slightly worse on MASE, and its interval excludes zero. Its WQL difference from zero-shot is not distinguishable from zero. The full fine-tune's MASE gain is about 0.5% of zero-shot MASE, which is small. The standard errors and intervals are conditional on this single 14-day test period. Other periods could change the ranking.

| Method | MASE (mean ± SE over series) | WQL (mean ± SE over series) |
|---|---|---|
| Seasonal naive | 1.828 ± 0.039 | 0.179 ± 0.009 |
| Zero-shot Chronos-2 | 1.231 ± 0.031 | 0.0830 ± 0.0043 |
| LoRA fine-tune | 1.233 ± 0.031 | 0.0830 ± 0.0043 |
| Full fine-tune | 1.226 ± 0.031 | 0.0826 ± 0.0043 |

Paired differences over series (negative is better), with paired bootstrap 95% intervals:

| Comparison | MASE diff (95% CI) | WQL diff (95% CI) |
|---|---|---|
| LoRA minus zero-shot | +0.0013 (+0.0008, +0.0018) | +0.000032 (−0.000013, +0.000076) |
| Full minus zero-shot | −0.0056 (−0.0072, −0.0040) | −0.00035 (−0.00059, −0.00011) |
| LoRA minus full | +0.0069 (+0.0054, +0.0084) | +0.00038 (+0.00018, +0.00059) |

Caveat: Chronos-2's pretraining data is not checked here, so this dataset may overlap with it. If it does, the zero-shot numbers may be optimistic. So this result can't tell "fine-tuning doesn't help" apart from "zero-shot already saw this data". The paired comparison between methods still uses the same inputs.

The run writes `lora/finetuned-ckpt` and `full/finetuned-ckpt` under `<output_root>/<MLFLOW_RUN_ID>/`. The LoRA checkpoint is an adapter on `amazon/chronos-2`. `per_series_metrics.csv` and `comparison.json` hold the per-series scores and the comparison. The AIR MLflow run has the summary metrics, the training and validation loss curves, and these two files under `backtest/`.

To load a fine-tuned checkpoint in a new process, replace `<output_root>` and `<MLFLOW_RUN_ID>` and run this. The snippet needs a GPU (`device_map="cuda"`) and read access to the volume at `<output_root>`. `full/finetuned-ckpt` loads the same way: change `lora` in the path to `full`.

```python
from pathlib import Path

import numpy as np
import pandas as pd
from chronos import Chronos2Pipeline

output_dir = Path("<output_root>/<MLFLOW_RUN_ID>")
pipeline = Chronos2Pipeline.from_pretrained(output_dir / "lora" / "finetuned-ckpt", device_map="cuda")
url = "https://huggingface.co/datasets/autogluon/chronos_datasets/resolve/main/monash_electricity_hourly/train-00000-of-00001.parquet"
values = np.asarray(pd.read_parquet(url).iloc[0]["target"], dtype=np.float32)
quantiles, _ = pipeline.predict_quantiles([values[-2048:]], prediction_length=24, quantile_levels=[0.1, 0.5, 0.9])
print(quantiles[0][0][:, 1])  # the median forecast for the next 24 hours
```
