"""Collect the stage results into summary.json and log them to the AIR MLflow run."""

import json
import os
from pathlib import Path

import mlflow

from common import P, WORK

RUN_ID = os.environ["MLFLOW_RUN_ID"]

work = Path(WORK)
metrics = json.loads((work / "opd_stats.json").read_text())
for tag in ("student_before", "teacher", "opd"):
    result = json.loads((work / f"eval_{tag}.json").read_text())
    metrics[f"gsm8k_acc_{tag}"] = result["accuracy"]
    metrics[f"gsm8k_se_{tag}"] = result["standard_error"]
summary = {"parameters": {k: P[k] for k in sorted(P)}, "metrics": metrics}
print(json.dumps(summary, indent=2), flush=True)

out = Path(P["output_root"]) / RUN_ID
out.mkdir(parents=True, exist_ok=True)
(out / "summary.json").write_text(json.dumps(summary, indent=2))
# The HF trainer ended the AIR run after training, so reopen it by ID for the final metrics.
with mlflow.start_run(run_id=RUN_ID):
    mlflow.log_metrics(metrics)
    mlflow.log_artifact(str(out / "summary.json"))
