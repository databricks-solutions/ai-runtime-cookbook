"""Compare prefix caching and CPU KV offload in vLLM 0.34 on one H100.

Each configuration starts a fresh vLLM server, so its prefix cache starts empty.
vllm bench serve then sends the same seeded prefix_repetition stream: a fixed set
of long shared prefixes, each request reusing one of them with a unique question.
The GPU KV budget is fixed and holds only part of the prefixes, so the GPU-only
cache cannot keep them all. The script reads vLLM's prefix-cache counters from
/metrics around each run.

  prefix_off          prefix caching disabled
  prefix_gpu          prefix caching on; cached blocks live only in the GPU KV cache
  prefix_cpu_offload  prefix caching on, plus the OffloadingConnector CPU tier
"""

import csv
import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

import mlflow
import yaml

PORT = 8100
BASE_URL = f"http://127.0.0.1:{PORT}"
CONFIG_NAMES = ["prefix_off", "prefix_gpu", "prefix_cpu_offload"]
GIB = 2**30
COUNTER_NAMES = [
    "vllm:prefix_cache_queries",
    "vllm:prefix_cache_hits",
    "vllm:external_prefix_cache_queries",
    "vllm:external_prefix_cache_hits",
]
# The fields reported in the README and logged to MLflow. Names from vllm bench serve, except the hit rates.
REPORTED_KEYS = [
    "output_throughput",
    "duration",
    "mean_ttft_ms",
    "median_ttft_ms",
    "median_e2el_ms",
    "gpu_prefix_hit_rate",
    "external_prefix_hit_rate",
    "gpu_kv_cache_tokens",
    "gpu_kv_fraction_of_prefixes",
]

with open(os.environ["HYPERPARAMETERS_PATH"]) as f:
    P = yaml.safe_load(f)


def server_cmd(name):
    cmd = [
        "vllm",
        "serve",
        P["model_name"],
        "--served-model-name",
        P["model_name"],
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(int(P["max_model_len"])),
        # An absolute KV budget. It is fixed across configurations, and it overrides gpu_memory_utilization.
        "--kv-cache-memory-bytes",
        str(int(float(P["gpu_kv_gib"]) * GIB)),
        "--max-num-seqs",
        str(int(P["max_num_seqs"])),
        "--no-enable-prefix-caching" if name == "prefix_off" else "--enable-prefix-caching",
    ]
    if name == "prefix_cpu_offload":
        kv_transfer = {
            "kv_connector": "OffloadingConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {"cpu_bytes_to_use": int(float(P["cpu_offload_gib"]) * GIB)},
        }
        cmd += ["--kv-transfer-config", json.dumps(kv_transfer)]
    return cmd


def start_server(cmd, log_path):
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy(), start_new_session=True)
    return proc, log


def stop_server(proc, log):
    # vLLM's engine-core child can outlive the parent and keep GPU memory, so the backstop signals the whole group.
    proc.terminate()
    deadline = time.monotonic() + 60
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(1)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()
    log.close()
    wait_gpu_free()


def wait_gpu_free(timeout_s=180):
    # The next server needs the GPU, and leftover memory would make it fail for a confusing reason.
    deadline = time.monotonic() + timeout_s
    while True:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        used = int(out.split()[0])
        if used < 500:
            return
        if time.monotonic() > deadline:
            raise RuntimeError(f"GPU memory still in use after teardown: {used} MiB")
        time.sleep(5)


def wait_ready(proc, log_path, timeout_s):
    deadline = time.monotonic() + timeout_s
    while True:
        if proc.poll() is not None:
            tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-60:])
            raise RuntimeError(f"vLLM exited with code {proc.returncode}. Last log lines:\n{tail}")
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=5) as resp:
                if resp.status == 200:
                    return
        except OSError:
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(f"vLLM not ready after {timeout_s} s")
        time.sleep(5)


def fetch_counters():
    """Prefix-cache counters, summed over labels. A counter vLLM does not export reads as None."""
    with urllib.request.urlopen(f"{BASE_URL}/metrics", timeout=30) as resp:
        text = resp.read().decode()
    totals = {}
    for name in COUNTER_NAMES:
        # prometheus_client writes counters with a _total suffix.
        pattern = re.compile(rf"^{re.escape(name)}(?:_total)?(?:\{{[^}}]*\}})?\s+(\S+)$", re.MULTILINE)
        values = [float(v) for v in pattern.findall(text)]
        totals[name] = sum(values) if values else None
    return totals


def hit_rates(before, after):
    def delta(name):
        if before[name] is None or after[name] is None:
            return None
        return after[name] - before[name]

    gpu_queries = delta("vllm:prefix_cache_queries")
    gpu_hits = delta("vllm:prefix_cache_hits")
    external_queries = delta("vllm:external_prefix_cache_queries")
    external_hits = delta("vllm:external_prefix_cache_hits")
    return {
        "gpu_prefix_hit_rate": gpu_hits / gpu_queries if gpu_queries else None,
        "external_prefix_hit_rate": external_hits / external_queries if external_queries else None,
    }


def run_bench(bench_dir):
    """Closed loop with max_concurrency requests in flight, over the seeded prefix_repetition stream."""
    subprocess.run(
        [
            "vllm",
            "bench",
            "serve",
            "--backend",
            "openai",
            "--base-url",
            BASE_URL,
            "--endpoint",
            "/v1/completions",
            "--model",
            P["model_name"],
            "--tokenizer",
            P["model_name"],
            "--dataset-name",
            "prefix_repetition",
            "--prefix-repetition-prefix-len",
            str(int(P["doc_tokens"])),
            "--prefix-repetition-suffix-len",
            str(int(P["question_tokens"])),
            "--prefix-repetition-num-prefixes",
            str(int(P["num_documents"])),
            "--prefix-repetition-output-len",
            str(int(P["max_output_tokens"])),
            "--num-prompts",
            str(int(P["num_requests"])),
            "--max-concurrency",
            str(int(P["concurrency"])),
            "--ignore-eos",
            "--temperature",
            "0",
            "--seed",
            str(int(P["seed"])),
            "--save-result",
            "--result-dir",
            str(bench_dir),
            "--result-filename",
            "bench.json",
            "--disable-tqdm",
        ],
        check=True,
    )
    bench = json.loads((bench_dir / "bench.json").read_text())
    if bench["failed"]:
        raise RuntimeError(f"{bench_dir.name}: {bench['failed']} requests failed")
    return bench


def gpu_kv_tokens_from_log(log_path):
    match = re.search(r"GPU KV cache size: ([\d,]+) tokens", log_path.read_text(errors="replace"))
    return int(match.group(1).replace(",", "")) if match else None


def run_config(name, cpu_gib, run_dir):
    log_path = run_dir / f"{name}_server.log"
    proc, log = start_server(server_cmd(name), log_path)
    try:
        wait_ready(proc, log_path, int(P["startup_timeout_s"]))
        before = fetch_counters()
        bench_dir = run_dir / name
        bench_dir.mkdir(parents=True, exist_ok=True)
        bench = run_bench(bench_dir)
        after = fetch_counters()
    finally:
        stop_server(proc, log)

    summary = {key: bench[key] for key in REPORTED_KEYS if key in bench}
    summary.update(hit_rates(before, after))
    gpu_tokens = gpu_kv_tokens_from_log(log_path)
    summary["gpu_kv_cache_tokens"] = gpu_tokens
    distinct_prefix_tokens = int(P["num_documents"]) * int(P["doc_tokens"])
    summary["gpu_kv_fraction_of_prefixes"] = gpu_tokens / distinct_prefix_tokens if gpu_tokens else None
    return summary


def write_csv(path, summaries):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config", *REPORTED_KEYS])
        for name in CONFIG_NAMES:
            writer.writerow([name, *[summaries[name].get(key) for key in REPORTED_KEYS]])


def log_to_mlflow(run_id, cpu_gib, summaries):
    params = {
        "model": P["model_name"],
        "num_documents": int(P["num_documents"]),
        "doc_tokens": int(P["doc_tokens"]),
        "num_requests": int(P["num_requests"]),
        "gpu_kv_gib": float(P["gpu_kv_gib"]),
        "cpu_offload_gib": cpu_gib,
        "concurrency": int(P["concurrency"]),
        "max_output_tokens": int(P["max_output_tokens"]),
        "seed": int(P["seed"]),
    }
    metrics = {}
    for name, summary in summaries.items():
        for key in REPORTED_KEYS:
            if summary.get(key) is not None:
                metrics[f"{name}/{key}"] = float(summary[key])
    with mlflow.start_run(run_id=run_id):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)


def main():
    run_id = os.environ["MLFLOW_RUN_ID"]
    run_dir = Path(P["output_root"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    cpu_gib = float(P["cpu_offload_gib"])
    with open(run_dir / "config.json", "w") as f:
        json.dump(P, f, indent=2)

    summaries = {}
    for name in CONFIG_NAMES:
        print(f"=== config: {name}", flush=True)
        summaries[name] = run_config(name, cpu_gib, run_dir)
        print(f"{name}: " + json.dumps(summaries[name]), flush=True)

    with open(run_dir / "results.json", "w") as f:
        json.dump(summaries, f, indent=2)
    write_csv(run_dir / "results.csv", summaries)
    log_to_mlflow(run_id, cpu_gib, summaries)
    print("Logged to MLflow run", run_id, "; results in", run_dir, flush=True)


if __name__ == "__main__":
    main()
