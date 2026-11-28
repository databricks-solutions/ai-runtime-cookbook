"""Compare colocated and disaggregated vLLM serving on one 8x H100 node.

Both layouts use the same 8 GPUs and the same open-loop request stream. Each
layout starts its vLLM instances and disagg_router.py, then vllm bench serve
sends the stream through the router. This script reads the per-request results
that bench serve saves and compares the layouts.
"""

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
import mlflow
import numpy as np
import yaml
from transformers import AutoTokenizer

NUM_GPUS = 8
ROUTER_PORT = 8000
BOOTSTRAP_REPS = 200
# Measured prompts longer than this count as long in the per-class latency stats.
LONG_PROMPT_TOKENS = 1024
PROMPTS_PATH = Path("/tmp/disagg_prompts.jsonl")
HERE = Path(__file__).resolve().parent
ROUTER_SCRIPT = HERE / "disagg_router.py"
VLLM_BIN = os.path.join(os.path.dirname(sys.executable), "vllm")

with open(os.environ["HYPERPARAMETERS_PATH"]) as f:
    P = yaml.safe_load(f)


def instance_specs(layout):
    """One TP=1 instance per GPU. Colocated instances serve every request; disagg instances split by role."""
    if layout == "colocated":
        return [
            {"name": f"colocated-{i}", "role": "colocated", "gpu": i, "port": 8100 + i, "side_channel": None, "kv": None}
            for i in range(NUM_GPUS)
        ]
    prefill = int(P["prefill_instances"])
    specs = []
    for j in range(prefill):
        specs.append(
            {
                "name": f"prefill-{j}",
                "role": "prefill",
                "gpu": j,
                "port": 8100 + j,
                "side_channel": 5600 + j,
                "kv": {"kv_connector": "NixlConnector", "kv_role": "kv_producer", "kv_load_failure_policy": "fail"},
            }
        )
    for k in range(NUM_GPUS - prefill):
        specs.append(
            {
                "name": f"decode-{k}",
                "role": "decode",
                "gpu": prefill + k,
                "port": 8200 + k,
                "side_channel": 5610 + k,
                "kv": {"kv_connector": "NixlConnector", "kv_role": "kv_consumer", "kv_load_failure_policy": "fail"},
            }
        )
    return specs


def vllm_cmd(spec):
    cmd = [
        VLLM_BIN if os.path.exists(VLLM_BIN) else "vllm",
        "serve",
        P["model_name"],
        "--served-model-name",
        P["model_name"],
        "--host",
        "127.0.0.1",
        "--port",
        str(spec["port"]),
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        str(int(P["max_model_len"])),
        "--gpu-memory-utilization",
        str(float(P["gpu_memory_utilization"])),
        "--max-num-batched-tokens",
        str(int(P["max_num_batched_tokens"])),
        "--max-num-seqs",
        str(int(P["max_num_seqs"])),
    ]
    if spec["kv"] is not None:
        cmd += ["--kv-transfer-config", json.dumps(spec["kv"])]
    return cmd


def spawn(cmd, log_path, env):
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    return proc, log


def _signal_group(proc, sig):
    # Engine-core children can outlive the parent and keep GPU memory, so the backstop signals the whole group.
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def stop(procs):
    for proc, _ in procs:
        proc.terminate()
    deadline = time.monotonic() + 60
    for proc, _ in procs:
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(1)
    for proc, _ in procs:
        _signal_group(proc, signal.SIGKILL)
        proc.wait()
    for _, log in procs:
        log.close()
    wait_gpus_free()


def wait_gpus_free(timeout_s=180):
    # The next layout needs all 8 GPUs, and leftover memory from this one would make it fail for a confusing reason.
    deadline = time.monotonic() + timeout_s
    while True:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        used = [int(x) for x in out.split()]
        if max(used) < 500:
            return
        if time.monotonic() > deadline:
            raise RuntimeError(f"GPU memory still in use after teardown: {used} MiB")
        time.sleep(5)


async def wait_one(session, url, name, proc, timeout_s, label):
    deadline = time.monotonic() + timeout_s
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"{label}: {name} exited with code {proc.returncode}; see its log in the run directory")
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
                if resp.status == 200:
                    print(f"{label}: {name} ready", flush=True)
                    return
        except (aiohttp.ClientError, asyncio.TimeoutError):
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(f"{label}: {name} not ready after {timeout_s} s")
        await asyncio.sleep(5)


async def wait_ready(targets, timeout_s, label):
    """targets maps a health URL to (name, process)."""
    async with aiohttp.ClientSession() as session:
        await asyncio.gather(
            *[wait_one(session, url, name, proc, timeout_s, label) for url, (name, proc) in targets.items()]
        )


def write_prompts(tokenizer):
    """Random token ids decoded to text, one prompt per line, with a seeded long and short mix.

    vllm bench serve reads the text and tokenizes it again, so prompt lengths are approximate.
    The summary reports the lengths bench serve measured.
    """
    rng = np.random.default_rng(int(P["seed"]))
    num_prompts = int(P["arrival_rate"] * P["duration_s"])
    with open(PROMPTS_PATH, "w") as f:
        for _ in range(num_prompts):
            long = rng.random() < float(P["long_fraction"])
            length = int(P["long_prompt_tokens"]) if long else int(P["short_prompt_tokens"])
            ids = rng.integers(1000, 150000, size=length).tolist()
            f.write(json.dumps({"prompt": tokenizer.decode(ids)}) + "\n")
    return num_prompts


def run_bench(layout_dir, num_prompts):
    """Open-loop Poisson arrivals at arrival_rate, greedy output of a fixed length, ignoring EOS."""
    cmd = [
        VLLM_BIN if os.path.exists(VLLM_BIN) else "vllm",
        "bench",
        "serve",
        "--backend",
        "openai",
        "--base-url",
        f"http://127.0.0.1:{ROUTER_PORT}",
        "--endpoint",
        "/v1/completions",
        "--model",
        P["model_name"],
        "--tokenizer",
        P["model_name"],
        "--dataset-name",
        "custom",
        "--dataset-path",
        str(PROMPTS_PATH),
        "--skip-chat-template",
        "--num-prompts",
        str(num_prompts),
        "--custom-output-len",
        str(int(P["max_output_tokens"])),
        "--ignore-eos",
        "--temperature",
        "0",
        "--request-rate",
        str(float(P["arrival_rate"])),
        "--num-warmups",
        "8",
        "--seed",
        str(int(P["seed"])),
        "--percentile-metrics",
        "ttft,itl",
        "--metric-percentiles",
        "50,99",
        "--disable-tqdm",
        "--save-result",
        "--save-detailed",
        "--result-dir",
        str(layout_dir),
        "--result-filename",
        "bench.json",
    ]
    subprocess.run(cmd, check=True)
    return json.loads((layout_dir / "bench.json").read_text())


def bootstrap_se(ttft_ms, itl_ms, seed):
    """Standard error of each statistic, resampling requests (the unit of independence)."""
    rng = np.random.default_rng(seed)
    n = len(ttft_ms)
    draws = {"ttft_ms_p50": [], "ttft_ms_p99": [], "itl_ms_p50": [], "itl_ms_p99": []}
    for _ in range(BOOTSTRAP_REPS):
        idx = rng.integers(0, n, n)
        ttft = ttft_ms[idx]
        itl = np.concatenate([itl_ms[i] for i in idx])
        draws["ttft_ms_p50"].append(np.percentile(ttft, 50))
        draws["ttft_ms_p99"].append(np.percentile(ttft, 99))
        draws["itl_ms_p50"].append(np.percentile(itl, 50))
        draws["itl_ms_p99"].append(np.percentile(itl, 99))
    return {f"{k}_se": float(np.std(v, ddof=1)) for k, v in draws.items()}


def summarize(layout, bench):
    """Latency and throughput over the requests that start after the warm-up window."""
    if bench["failed"]:
        first = next(e for e in bench["errors"] if e)
        raise RuntimeError(f"{layout}: {bench['failed']} requests failed; first error: {first}")
    warmup_s = float(P["warmup_s"])
    start = np.asarray(bench["start_times"], dtype=float)
    t0 = start.min()
    keep = np.flatnonzero(start - t0 >= warmup_s)
    ttft_ms = np.asarray([bench["ttfts"][i] for i in keep]) * 1e3
    itl_ms = [np.asarray(bench["itls"][i]) * 1e3 for i in keep]
    end = np.asarray([start[i] + bench["latencies"][i] for i in keep])
    out_tokens = np.asarray(bench["output_lens"])[keep]
    prompt_lens = np.asarray(bench["input_lens"])[keep]
    window_s = end.max() - (t0 + warmup_s)
    completed_rate = bench["completed"] / bench["duration"]
    summary = {
        "requests_measured": int(len(keep)),
        "completed": int(bench["completed"]),
        "failed": int(bench["failed"]),
        "offered_rate_rps": float(P["arrival_rate"]),
        "completed_rate_rps": float(completed_rate),
        "keeps_up": bool(completed_rate >= 0.95 * float(P["arrival_rate"])),
        "measured_window_s": float(window_s),
        "output_tokens_per_s": float(out_tokens.sum() / window_s),
        "measured_input_tokens_mean": float(prompt_lens.mean()),
        "long_fraction_measured": float((prompt_lens > LONG_PROMPT_TOKENS).mean()),
        "ttft_ms_p50": float(np.percentile(ttft_ms, 50)),
        "ttft_ms_p99": float(np.percentile(ttft_ms, 99)),
        "itl_ms_p50": float(np.percentile(np.concatenate(itl_ms), 50)),
        "itl_ms_p99": float(np.percentile(np.concatenate(itl_ms), 99)),
    }
    summary.update(bootstrap_se(ttft_ms, itl_ms, int(P["seed"])))
    for name, mask in (
        ("short", prompt_lens <= LONG_PROMPT_TOKENS),
        ("long", prompt_lens > LONG_PROMPT_TOKENS),
    ):
        if mask.any():
            summary[f"{name}_ttft_ms_p99"] = float(np.percentile(ttft_ms[mask], 99))
            summary[f"{name}_itl_ms_p99"] = float(np.percentile(np.concatenate([itl_ms[i] for i in np.flatnonzero(mask)]), 99))
    return summary


async def run_layout(layout, run_dir, num_prompts):
    layout_dir = run_dir / layout
    logs_dir = layout_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    specs = instance_specs(layout)
    procs = []
    try:
        targets = {}
        for spec in specs:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(spec["gpu"]))
            if spec["side_channel"] is not None:
                env["VLLM_NIXL_SIDE_CHANNEL_PORT"] = str(spec["side_channel"])
            proc, log = spawn(vllm_cmd(spec), logs_dir / f"{spec['name']}.log", env)
            procs.append((proc, log))
            targets[f"http://127.0.0.1:{spec['port']}/health"] = (spec["name"], proc)
        await wait_ready(targets, int(P["startup_timeout_s"]), layout)

        if layout == "colocated":
            router_args = ["--mode", "colocated", "--instances", *[f"127.0.0.1:{s['port']}" for s in specs]]
        else:
            prefill = [f"127.0.0.1:{s['port']}" for s in specs if s["role"] == "prefill"]
            decode = [f"127.0.0.1:{s['port']}" for s in specs if s["role"] == "decode"]
            router_args = ["--mode", "disagg", "--prefill", *prefill, "--decode", *decode]
        router_cmd = [sys.executable, str(ROUTER_SCRIPT), "--port", str(ROUTER_PORT), *router_args]
        router_proc, router_log = spawn(router_cmd, logs_dir / "router.log", dict(os.environ))
        procs.append((router_proc, router_log))
        await wait_ready({f"http://127.0.0.1:{ROUTER_PORT}/healthz": ("router", router_proc)}, 120, layout)
        bench = run_bench(layout_dir, num_prompts)
    finally:
        stop(procs)
    return summarize(layout, bench)


def build_comparison(summaries):
    a, b = summaries["colocated"], summaries["disagg"]
    out = {}
    for key in ("ttft_ms_p50", "ttft_ms_p99", "itl_ms_p50", "itl_ms_p99", "output_tokens_per_s"):
        out[f"disagg_minus_colocated/{key}"] = b[key] - a[key]
        if f"{key}_se" in a:
            out[f"disagg_minus_colocated/{key}_se"] = float(np.hypot(a[f"{key}_se"], b[f"{key}_se"]))
    return out


def log_to_mlflow(run_id, summaries, comparison):
    params = {
        "model": P["model_name"],
        "prefill_instances": int(P["prefill_instances"]),
        "arrival_rate_rps": float(P["arrival_rate"]),
        "duration_s": float(P["duration_s"]),
        "warmup_s": float(P["warmup_s"]),
        "long_fraction": float(P["long_fraction"]),
        "seed": int(P["seed"]),
    }
    metrics = {}
    for layout, summary in summaries.items():
        for key, value in summary.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[f"{layout}/{key}"] = float(value)
    metrics.update({k: float(v) for k, v in comparison.items()})
    with mlflow.start_run(run_id=run_id):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)


async def main():
    run_id = os.environ["MLFLOW_RUN_ID"]
    run_dir = Path(P["output_root"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(P["model_name"])
    num_prompts = write_prompts(tokenizer)
    with open(run_dir / "config.json", "w") as f:
        json.dump({**P, "num_prompts": num_prompts}, f, indent=2, default=str)

    summaries = {}
    for layout in ("colocated", "disagg"):
        print(f"=== layout: {layout}", flush=True)
        summaries[layout] = await run_layout(layout, run_dir, num_prompts)
        (run_dir / layout / "summary.json").write_text(json.dumps(summaries[layout], indent=2))
        print(f"{layout}: " + json.dumps(summaries[layout], indent=2), flush=True)

    comparison = build_comparison(summaries)
    (run_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))
    log_to_mlflow(run_id, summaries, comparison)
    print("Logged to MLflow run", run_id, "; results in", run_dir, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
