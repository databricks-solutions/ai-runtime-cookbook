# Multi-turn tool-use reinforcement learning with TRL's AsyncGRPOTrainer

This recipe trains `Qwen/Qwen3-1.7B` with LoRA to answer SQL questions by calling tools over several turns. It runs 80 steps of GRPO (Group Relative Policy Optimization) with [TRL](https://github.com/huggingface/trl) 1.18.0's `AsyncGRPOTrainer` on `GPU_8xH100`. The validated run took 47 minutes 28 seconds in the container, including setup, model loading and evaluation.

Each rollout gets a fresh in-memory SQLite database. The model explores it with a read-only `run_query` tool, then submits an answer with `submit_answer`. The first answer is final, and later tool calls return an error. The reward is 1 when the submitted query returns the same rows as the gold query.

`AsyncGRPOTrainer` separates generation from training. A `vllm serve` process on GPU 0 generates rollouts while the trainer on GPU 1 trains. The trainer has no colocate mode and can't share a GPU with the server. The recipe uses two of the node's eight GPUs.

The recipe trains on 2,000 questions from the train split. It measures task success on every usable question in the test split, before and after training, with the same tools and reward. Both sets skip questions with any of these:

- A database script longer than 1,500 characters. This keeps prompts within the server's 8,192-token window.
- A gold query that uses `LIMIT`. Without a full `ORDER BY`, it has no single correct answer.
- A gold result that is empty or has more than 200 rows.
- A database or gold query that fails to run.

The recipe logs reward curves and before and after success to MLflow.

## Before you run

- Data: [`gretelai/synthetic_text_to_sql`](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) (Apache 2.0, public, ungated).
- Model: [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache 2.0, public, ungated). Its chat template supports tool calls.
- The run writes to `/Volumes/main/default/air_examples/trl-async-grpo-tool-use`. That volume must exist and be writable. To write to another volume, override `output_root`:

  ```bash
  databricks air run -f workload.yaml --override parameters.output_root=/Volumes/<catalog>/<schema>/<volume>/<dir> --watch
  ```

## Run

```bash
databricks air run -f workload.yaml --watch
```

## Results

The run writes `metrics.json` and the LoRA adapter (`adapter/`) to `<output_root>/<MLflow run ID>/`. Run 2 on an 8×H100 node produced the results below with the corrected evaluation harness.

To load the trained adapter in a new process, run these lines:

```python
from pathlib import Path

from peft import PeftModel
from transformers import AutoModelForCausalLM

output_dir = Path("<output_root>/<MLflow run ID>")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B")
model = PeftModel.from_pretrained(base, output_dir / "adapter")
```

| Metric | Base model | After 80 GRPO steps |
|---|---|---|
| Held-out test success (3,224 questions) | 53.2% ± 0.9 | 68.7% ± 0.8 |
| Submitted an answer | 88.1% ± 0.6 | 98.9% ± 0.2 |
| Tool calls per question | 2.163 ± 0.016 | 2.110 ± 0.009 |
| Tool calls that returned an error | 8.6% | 5.7% |

Each ± is one standard error over the 3,224 usable test questions. Treating the two evaluations as independent, the standard error of the difference is about 1.2 percentage points. The 15.5-point gain is about 13 times that. The tool error rate pools all tool calls, so it has no standard error. The test split is used only for this report. No checkpoint is selected on it.

Evaluation now uses the same tool schemas, TRL-selected chat template and `parse_response` parser as training. Both disable thinking. The previous chat-completions harness omitted tool return schemas and used Qwen3's native template, which drops empty thinking blocks from historical assistant tool-call turns. In a diagnostic, the base model often ran a query and then answered in prose instead of calling `submit_answer`. Both parsers agreed on the generated tool calls. Rendering, rather than missed valid tool calls, was the observed mismatch.

Run 1 with the previous harness reported 24.6% base success and 67.8% after training. Run 2 with the corrected harness reports 53.2% and 68.7%. The base score changed much more than the trained score. The previous 43.2-point gain overstated the training effect. The corrected gain is 15.5 points.

In Run 2, training reward was 0.527 at step 1 and averaged 0.540 over steps 1 to 10, close to the 0.532 base evaluation. It averaged 0.715 over steps 71 to 80. Training averages all 8 sampled rollouts per question at temperature 1.0 on the train split, not the best of 8. Evaluation uses one greedy rollout per held-out test question. The two metrics need not be equal.

The fraction of groups where all 8 completions got the same reward rose from 0.81 to 0.91 between those windows. Those groups carry no learning signal. Entropy fell from 0.034 to 0.029. Window summaries use the last value logged at each step. Generation was the bottleneck. Each step waited on average 28 seconds for rollouts, against about 2 seconds for the forward and backward pass.

The run logs these metrics to the AIR MLflow run:

- `eval/success`, `eval/submit_rate` and `eval/tool_calls_per_episode` at step 0 (the base model) and at the final step (the trained adapter), each with an `_se` companion holding its standard error. `eval/tool_error_rate` is logged at both steps without a companion.
- Per-step reward and timing metrics, including `reward`, `frac_zero_std_groups`, `perf/rollout_wait_s` and `perf/fwd_bwd_s`. Read these with the guide in TRL's [async GRPO documentation](https://huggingface.co/docs/trl/async_grpo_trainer). They show whether the run is generation-bound or trainer-bound.
