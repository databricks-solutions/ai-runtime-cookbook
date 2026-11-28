# Long-context SFT with Ulysses sequence parallelism on 8xH100

This recipe splits one long sequence across 8 H100 GPUs with DeepSpeed Ulysses sequence parallelism (SP=8), then fully fine-tunes `Qwen/Qwen3-8B` on `zai-org/LongAlign-10k` at 16K to 128K tokens. It measures tokens per second and peak memory per GPU for SP=8 and for the SP=1 baseline, which runs one sequence per GPU with data parallelism.

Both layouts use DeepSpeed ZeRO-3 and gradient checkpointing. Checkpointing recomputes activations in the backward pass. That lowers peak memory and adds compute, so it also lowers tokens per second. The two layouts differ in how many sequences each optimizer step trains on. SP=8 trains one sequence per step, and SP=1 trains one per GPU, which is eight per step at the same sequence length. So compare tokens per second, not seconds per step. The recipe makes no claim about model quality.

## Before you run

- No secrets are needed. The model and dataset are ungated.
- The outputs go to `parameters.output_root`, a shared Unity Catalog volume (`/Volumes/main/default/air_examples/long-context-sft-ulysses-sequence-parallel-8xh100`). It must exist and be writable. To use another volume, submit with this override:

  ```bash
  databricks air run -f workload.yaml --override parameters.output_root=/Volumes/<catalog>/<schema>/<volume>/<dir> --watch
  ```
- Check the license of `zai-org/LongAlign-10k` before you redistribute anything derived from it. The dataset card does not state one.

## Run

```bash
databricks air run -f workload.yaml --watch
```

The default sweep runs six points, each in its own process group:

| Point | Sequence lengths (tokens) |
|---|---|
| SP=8 (all 8 GPUs on one sequence) | 16384, 65536, 131072 |
| SP=1 (one sequence per GPU) | 16384, 32768, 65536 |

Each point runs one untimed warm-up step and then 3 timed optimizer steps. A point that runs out of memory is recorded as `oom`. The sweep exits non-zero unless every point is `ok` or an SP=1 point is `oom`.

## Results

The run took 6 minutes 58 seconds in the container, including the model and dataset download.

Metrics are logged to the AIR run, keyed by point, for example `sp8_seq131072_tokens_per_s`. Each point also has `_peak_allocated_gb_per_gpu`, `_peak_reserved_gb_per_gpu`, `_sec_per_iter`, `_final_loss`, and `_ok`. The table is written to `<output_root>/<MLFLOW_RUN_ID>/sweep_table.csv` and `sweep_results.json`. Each point's training log is attached to the run under `sweep/logs`. Each point's result JSON includes its three timed step durations in `step_times_sec`.

Measured on one `GPU_8xH100` node at the default parameters. Seconds per step and tokens per second are means over the 3 timed steps. Tokens per second is the rate across all 8 GPUs, so both layouts are compared on the same node. Peak GiB per GPU is the peak allocated memory on the most loaded GPU.

| Point | Status | Tokens/s (8 GPUs) | Seconds per step | Peak GiB per GPU |
|---|---|---|---|---|
| SP=8, 16384 | ok | 11,180 | 1.47 | 25.6 |
| SP=8, 65536 | ok | 17,896 | 3.66 | 39.2 |
| SP=8, 131072 | ok | 11,334 | 11.56 | 60.2 |
| SP=1, 16384 | ok | 34,519 | 3.80 | 55.6 |
| SP=1, 32768 | oom | n/a | n/a | n/a |
| SP=1, 65536 | oom | n/a | n/a | n/a |

Spread of the three timed steps, in seconds (fastest to slowest): SP=8 at 16K, 1.17 to 2.04; SP=8 at 64K, 3.53 to 3.89; SP=8 at 128K, 11.30 to 12.03; SP=1 at 16K, 3.55 to 4.24. In every point, the first timed step is slower than the next two. At SP=8 and 16K it is 2.04 s against about 1.18 s for the next two.

The SP=1 points at 32K and 64K ran out of memory. Without sequence parallelism, the 32K point does not fit. At 16K, SP=1 gives more tokens per second than SP=8 on this hardware, 34,519 against 11,180. So SP is for fitting long contexts, not for speed at short ones. SP=8 is the only layout in this sweep that runs 128K, and it does so at 60.2 GiB peak per GPU.
