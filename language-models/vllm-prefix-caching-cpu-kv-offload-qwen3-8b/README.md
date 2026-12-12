# vLLM prefix caching and CPU KV offload on shared-prefix requests

This recipe runs one request stream through vLLM on one H100 in three passes: with prefix caching off, with prefix caching on, and with prefix caching plus vLLM's CPU KV offload. The stream reuses 40 shared prefixes of 4,096 tokens, and the GPU KV cache holds only part of them. `vllm bench serve` generates the load with its `prefix_repetition` dataset, and the recipe reads vLLM's prefix-cache counters from `/metrics` to report hit rates.

The model is `Qwen/Qwen3-8B` (ungated, Apache-2.0), served by vLLM 0.34.0 on standard environment version `6`. The GPU KV budget is fixed at 8 GiB with `--kv-cache-memory-bytes`, which gives 58,240 tokens, 35.5% of the prefix tokens. The CPU tier for the offload pass is 32 GiB.

## Before you run

The default `output_root` in `workload.yaml`, `/Volumes/main/default/air_examples/vllm-prefix-caching-cpu-kv-offload-qwen3-8b`, must be an existing Unity Catalog volume you can write to. To use a different volume, submit with this override:

```bash
databricks air run -f workload.yaml --override parameters.output_root=/Volumes/<catalog>/<schema>/<volume>/<path> --watch
```

## Run

```bash
databricks air run -f workload.yaml --watch
```

## Results

Each configuration starts a fresh vLLM server, so its prefix cache starts empty. The run has no separate warm-up stream, so the first requests of each configuration are cold. Each configuration sends 800 requests with 16 in flight. Container time for the run was 10 minutes 4 seconds.

Hit rates are the change in vLLM's counters over each stream. The CPU (external) hit rate is `vllm:external_prefix_cache_hits` over `vllm:external_prefix_cache_queries`, which is n/a for the GPU-only configuration because it has no KV connector.

| Configuration | Output tok/s | Wall time (s) | TTFT median ms | TTFT mean ms | GPU prefix hit rate | CPU (external) hit rate |
|---|---|---|---|---|---|---|
| `prefix_off` | 443.2 | 115.5 | 543.9 | 662.5 | n/a | n/a |
| `prefix_gpu` | 593.0 | 86.3 | 356.4 | 433.7 | 31.3% | n/a |
| `prefix_cpu_offload` | 1182.7 | 43.3 | 153.0 | 205.9 | 31.6% | 90.5% |

The run writes `results.json`, `results.csv` and `config.json` to `<output_root>/<MLFLOW_RUN_ID>/`, along with each configuration's server log (`<configuration>_server.log`) and its `vllm bench serve` result (`<configuration>/bench.json`). The metrics in the table are logged to the AIR MLflow run, prefixed with the configuration name, for example `prefix_cpu_offload/output_throughput`.

The table is from one run. `vllm bench serve` reports each mean and median without a standard error.
