# Disaggregated prefill and decode with vLLM NixlConnector on one 8x H100 node

This recipe runs the same open-loop request stream against two serving layouts on the same 8 GPUs. In the colocated layout, each GPU runs a full vLLM instance. In the disaggregated layout, prefill and decode run in separate instances, and each request's KV cache moves between them through vLLM's `NixlConnector` (UCX on the same host). A small router sends each request to a prefill instance and then to a decode instance. `vllm bench serve` generates the load and records each request's time to first token (TTFT) and inter-token latency (ITL). The recipe compares the layouts on those.

The model is [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) (Apache-2.0, ungated). Each instance runs on one H100 with tensor parallel size 1. The stream has Poisson arrivals at 24 requests per second, 3,600 requests in all. Each request asks for 256 output tokens with greedy decoding and `ignore_eos`. About 21% of the requests have long prompts, at about 4,096 tokens, and the rest have prompts of about 256 tokens. The recipe runs one split, 3 prefill and 5 decode instances.

## Before you run

The results go to `/Volumes/main/default/air_examples/vllm-disaggregated-prefill-decode-8xh100`, which must exist and be writable. To use another volume, submit with this override:

```bash
databricks air run -f workload.yaml --override parameters.output_root=/Volumes/<catalog>/<schema>/<volume>/<dir> --watch
```

## Run

```bash
databricks air run -f workload.yaml --watch
```

## Results

The run took 11 minutes 16 seconds in the container. Both layouts completed all 3,600 measured requests with no failures, and both kept up with the offered rate. Each layout writes `bench.json`, the per-request results from `vllm bench serve`, and `summary.json`. The run also writes `comparison.json` and `config.json` to `<output_root>/<MLFLOW_RUN_ID>/`. The summary metrics are logged to the AIR MLflow run, prefixed with `colocated/` or `disagg/`.

Each overall latency percentile has a bootstrap standard error over requests (200 resamples). The standard error of a difference is the square root of the sum of the two squared standard errors. The layouts share one request stream, so treating them as independent is conservative.

Measured on one `GPU_8xH100` node with the default parameters. Overall latency values are p50 or p99, with bootstrap standard errors in parentheses. The measured prompts average 1,121 tokens.

| Metric | Colocated (8 x TP=1) | Disaggregated (3 prefill + 5 decode) |
|---|---|---|
| Completed rate (req/s, offered 24.0) | 23.72 | 23.70 |
| Output tokens/s | 6,072 | 6,068 |
| TTFT p50 (ms) | 29.59 (0.07) | 68.64 (0.17) |
| TTFT p99 (ms) | 147.6 (0.57) | 257.3 (5.43) |
| ITL p50 (ms) | 7.05 (0.004) | 7.12 (0.005) |
| ITL p99 (ms) | 13.04 (0.18) | 10.30 (0.04) |
| Short-prompt TTFT p99 / ITL p99 (ms) | 36.8 / 12.82 | 169.2 / 10.24 |
| Long-prompt TTFT p99 / ITL p99 (ms) | 151.0 / 14.51 | 287.1 / 10.45 |

Disaggregated minus colocated, with the standard error of the difference:

| Metric | Difference | SE |
|---|---|---|
| TTFT p50 (ms) | +39.0 | 0.19 |
| TTFT p99 (ms) | +109.7 | 5.46 |
| ITL p50 (ms) | +0.07 | 0.006 |
| ITL p99 (ms) | −2.75 | 0.18 |
| Output tokens/s | −3.6 | not computed |

At this load, disaggregation lowered p99 ITL by about 2.75 ms (21%) and raised TTFT by about 39 ms at p50 and 110 ms at p99. Output throughput differed by less than 0.1%. The run does not test saturation or any other split, so it does not show a throughput benefit.

Check `keeps_up` in each `summary.json`. It is `true` when completed requests over the whole run are at least 95% of the offered rate.

The server logs end with an `EngineDeadError` traceback when the recipe stops the servers after the measurement. It does not indicate a failed request, since both layouts completed every request with no failures.
