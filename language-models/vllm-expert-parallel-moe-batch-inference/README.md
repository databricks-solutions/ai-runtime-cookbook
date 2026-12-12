# Batch inference with a frontier-scale MoE model: vLLM tensor parallel vs. data and expert parallel

This recipe runs offline batch generation with [vLLM](https://github.com/vllm-project/vllm) 0.34.0 on [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash), a mixture-of-experts (MoE) model with 320B total parameters and 18B active per token, on one 8x H100 node. It runs the same 1,000 prompts under two parallel layouts and compares them: tensor parallel 8 (TP8), and data parallel 8 with expert parallel 8 (DP8+EP8). Expert parallelism (EP) spreads each MoE layer's experts across GPUs, so no single GPU holds a full copy of the experts.

The two validated runs took 25 to 26 minutes in the container, including a 2- to 3-minute checkpoint download. Model startup takes most of the rest.

## Before you run

- **Local disk.** The checkpoint needs about 336 GiB of free space on a local disk. The download stage prints the free space and stops before downloading if there is not enough. It uses the disk set by the `local_scratch_dir` parameter (`/tmp` on the tested node, which had about 28 TB free). Each run downloads the checkpoint again unless the scratch disk still holds it.
- **Output volume.** The run writes to `/Volumes/main/default/air_examples/vllm-expert-parallel-moe-batch-inference`. That volume must exist and be writable. To write to another volume, override `output_root`:

  ```bash
  databricks air run -f workload.yaml --override parameters.output_root=/Volumes/<catalog>/<schema>/<volume>/<dir> --watch
  ```

- **Dataset license.** The prompts come from [`tatsu-lab/alpaca`](https://huggingface.co/datasets/tatsu-lab/alpaca), which is licensed CC BY-NC 4.0: non-commercial use only. The model is MIT licensed.

## Run

```bash
databricks air run -f workload.yaml --watch
```

The workload runs four stages in order: `download`, `generate --layout tp8`, `generate --layout dp8_ep`, and `summary`. Both layouts use the same prompts, the same MoE kernel (`moe_backend: triton`), and the same batched-token budget, so the comparison is like for like.

## Results

For each layout, the run writes `generations.parquet` (the prompt, the output text, and token counts for every prompt) and `metrics.json` to `<output_root>/<MLflow run ID>/<layout>/`. The `summary` stage prints a throughput table and the fraction of greedy outputs that are identical across the two layouts. The same metrics are logged to the AI Runtime MLflow run.

`metrics.json` holds output tokens per second, generation time, and startup time. Generation time is measured after warm-up. For TP8 it covers the timed `generate` call. For DP8+EP8 it runs from a shared start barrier to the last rank's generate end, so it excludes row building, file writes and engine teardown. Startup time covers model load, CUDA graph capture and compilation.

The checkpoint revision is `46a050bec13002ad29ee795c16e61cf4fa3c4a9c`, the main-branch commit that the download stage logs. The safetensors weights are 305.8 GiB in 74 files.

Results from two validated runs on one `GPU_8xH100` node with the default parameters: 1000 Alpaca prompts, up to 512 new tokens each, greedy decoding.

| Run | Layout | Output tokens | Output tokens/s | Generation time (s) | Startup (s) | Engines | KV-cache tokens (log, per engine) |
|---|---|---|---|---|---|---|---|
| 1 | TP8 | 226,723 | 5,366 | 42.3 | 819 | 1 | 867,737 |
| 1 | DP8+EP8 | 224,624 | 2,960 | 75.9 | 307 | 8 | 80,457 |
| 2 | TP8 | 225,629 | 4,969 | 45.4 | 826 | 1 | 867,737 |
| 2 | DP8+EP8 | 225,259 | 2,912 | 77.3 | 314 | 8 | 80,457 |

TP8 generated about 1.8 times as many output tokens per second as DP8+EP8 in run 1 and about 1.7 times as many in run 2.

Greedy decoding gave identical outputs for 13.1% of prompts across the two layouts in run 1 and 14.5% in run 2. Compare throughput, not text, across layouts.
