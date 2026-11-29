# Knowledge distillation: vLLM teacher, TRL student

This recipe distills math reasoning from `Qwen/Qwen2.5-7B-Instruct` (the teacher) into `Qwen/Qwen2.5-0.5B-Instruct` (the student) on one H100.

The teacher samples up to 4 solutions for each of 4,000 GSM8K training questions using vLLM batch inference. The recipe keeps the first solution with a correct final answer. The student then runs 2 epochs of supervised fine-tuning on those solutions with TRL, with loss on the solution tokens only. The recipe measures the student's greedy accuracy on all 1,319 GSM8K test questions before and after. The run takes about 10 minutes in the container, plus provisioning and queueing.

## Run

```bash
databricks air run -f workload.yaml --watch
```

## Results

The run prints each stage's results. It writes `summary.json` to `<output_root>/<MLflow run ID>/` and logs the metrics to MLflow.

Two validation runs on an H100 produced these results:

| Stage | Run 1 | Run 2 |
|---|---|---|
| Teacher batch generation | 3,882 of 4,000 solved, in 176 s | 3,889 of 4,000 solved, in 172 s |
| Student fine-tuning | 3,882 examples × 2 epochs, in 105 s | 3,889 examples × 2 epochs, in 105 s |
| Student GSM8K accuracy (1,319 questions) | 47.1% → 51.2% | 47.1% → 49.9% |

With 1,319 questions, each accuracy has a standard error of about 1.4 points, and their difference about 1.9 points if the two evaluations are treated as independent. The 4.1-point and 2.8-point gains are about 2.1 and 1.4 times that, so only the first run's gain is clearly larger than the measurement noise. The test set is only used for this report. No checkpoint is selected on it.

Notes:

- `train_student.py` disables PyTorch's cuDNN attention backend. An earlier validation run with it enabled hit NaN gradients partway through the first epoch and produced a broken student. The training also stops with an error if gradients become non-finite.
- Each stage runs in its own process. This fully releases GPU memory between vLLM and training.
