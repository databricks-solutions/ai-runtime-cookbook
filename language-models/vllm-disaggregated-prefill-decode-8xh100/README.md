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

The run took 11 minutes 10 seconds in the container. Both layouts completed all 3,600 requests with no failures, and both kept up with the offered rate. The summary uses the 3,112 requests that start after the first 20 seconds. Each layout writes `bench.json`, the per-request results from `vllm bench serve`, and `summary.json`. The run also writes `comparison.json` and `config.json` to `<output_root>/<MLFLOW_RUN_ID>/`. The summary metrics are logged to the AIR MLflow run, prefixed with `colocated/` or `disagg/`.

Each latency has a bootstrap standard error over requests (200 resamples). The standard error of a difference is the square root of the sum of the two squared standard errors. The layouts share one request stream, so treating them as independent is conservative.

Measured on one `GPU_8xH100` node with the default parameters. Values are p50 or p99, with bootstrap standard errors in parentheses. The measured prompts average 1,108 tokens.

| Metric | Colocated (8 x TP=1) | Disaggregated (3 prefill + 5 decode) |
|---|---|---|
| Completed rate (req/s, offered 24.0) | 23.71 | 23.69 |
| Output tokens/s | 6,044 | 6,040 |
| TTFT p50 (ms) | 30.10 (0.10) | 69.83 (0.17) |
| TTFT p99 (ms) | 146.0 (0.6) | 258.4 (7.5) |
| ITL p50 (ms) | 7.30 (0.004) | 7.38 (0.005) |
| ITL p99 (ms) | 13.00 (0.12) | 10.96 (0.03) |
| Short-prompt TTFT p99 / ITL p99 (ms) | 36.9 / 12.9 | 163.8 / 10.9 |
| Long-prompt TTFT p99 / ITL p99 (ms) | 151.3 / 15.0 | 290.3 / 11.0 |

Disaggregated minus colocated, with the standard error of the difference:

| Metric | Difference | SE |
|---|---|---|
| TTFT p50 (ms) | +39.7 | 0.20 |
| TTFT p99 (ms) | +112.4 | 7.5 |
| ITL p50 (ms) | +0.08 | 0.006 |
| ITL p99 (ms) | −2.05 | 0.13 |
| Output tokens/s | −4.4 | not computed |

At this load, disaggregation lowered p99 ITL by about 2 ms and raised TTFT, by about 40 ms at p50 and about 112 ms at p99. Throughput was the same to within 0.1%. The run does not test saturation or any other split, so it does not show a throughput benefit.

Check `keeps_up` in each `summary.json`. It is `true` when completed requests over the whole run are at least 95% of the offered rate.

The server logs end with an `EngineDeadError` traceback when the recipe stops the servers after the measurement. It does not indicate a failed request, since both layouts completed every request with no failures.
