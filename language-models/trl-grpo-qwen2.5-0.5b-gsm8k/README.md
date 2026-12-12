# GRPO on GSM8K math with Hugging Face TRL

This recipe trains `Qwen/Qwen2.5-0.5B-Instruct` with GRPO (Group Relative Policy Optimization) on GSM8K math questions on one A10, using [TRL](https://github.com/huggingface/trl) and a LoRA adapter. For each prompt, GRPO samples 8 answers and rewards each one: 1 for a correct final answer, plus 0.2 if it contains the `####` marker the prompt asks for. It then pushes the model toward the answers that scored above their group's average.

The run trains for 100 steps and measures greedy accuracy on all 1,319 GSM8K test questions before and after training. It takes about 38 minutes in the container, plus provisioning and queueing.

## Run

```bash
databricks air run -f workload.yaml --watch
```

## Results

The run prints accuracy before and after training and the mean reward per logging interval. It writes `metrics.json` and the LoRA adapter (`grpo_adapter/`) to `<output_root>/<MLflow run ID>/`. It also logs the training loss and reward curves and the final metrics to the MLflow run, and uploads `metrics.json`.

Two validation runs on an A10 produced these results:

| Metric | Run 1 | Run 2 |
|---|---|---|
| GSM8K accuracy, base model | 36.4% | 36.4% |
| GSM8K accuracy, after GRPO | 39.3% | 43.2% |
| Mean reward, first → last logging interval | 0.27 → 0.64 | 0.27 → 0.69 |
| Training time (100 steps) | 26 minutes | 24 minutes |

With 1,319 questions, each accuracy has a standard error of about 1.3 points, and the difference between two of them about 1.9 points if the evaluations are treated as independent. The gains of 2.9 and 6.8 points are about 1.5 and 3.6 times that, so GRPO likely improves accuracy. The two after-training accuracies differ by 3.9 points, about twice that standard error, so expect the size of the gain to vary from run to run. The rising reward shows GRPO is learning. The test set is only used for this report. No checkpoint is selected on it.
