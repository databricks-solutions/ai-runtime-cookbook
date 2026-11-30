"""Multi-turn tool-use reinforcement learning with TRL's AsyncGRPOTrainer.

The model answers questions about small SQLite databases from gretelai/synthetic_text_to_sql.
Each rollout gets a fresh in-memory database. The model explores it with a read-only run_query
tool, then calls submit_answer, which ends the task. The environment rewards 1.0 when the submitted
query returns the same rows as the gold query, and 0.0 otherwise.

Generation runs on a vLLM server on GPU 0, started by workload.yaml. This script trains on GPU 1.
Evaluation runs the same tools over the server's OpenAI-compatible API, on the same held-out test
rows before and after training. The trained LoRA adapter is loaded into the server at runtime.
"""

import itertools
import json
import os
import re
import sqlite3
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlflow
import requests
import yaml
from datasets import Dataset, load_dataset
from peft import LoraConfig
from transformers import AutoTokenizer

from trl import AsyncGRPOConfig, AsyncGRPOTrainer
from trl.chat_template_utils import (
    add_response_schema,
    get_training_chat_template,
    is_chat_template_prefix_preserving,
    parse_response,
)

with open(os.environ["HYPERPARAMETERS_PATH"]) as f:
    P = yaml.safe_load(f)

WORK = Path("/tmp/trl-recipe")
VLLM_URL = "http://localhost:8000"
DATASET = "gretelai/synthetic_text_to_sql"
ADAPTER_NAME = "grpo_final"

QUERY_TIMEOUT_S = 5.0
MAX_ROWS_SHOWN = 20
MAX_TOOL_OUTPUT_CHARS = 2000
MAX_CONTEXT_CHARS = 1500  # keeps prompts within the 8192-token server window
MAX_GOLD_ROWS = 200

PROMPT_TEMPLATE = (
    "Here is a SQLite database schema:\n{schema}\n\n"
    "Question: {question}\n\n"
    "Use run_query to inspect the data if you need to. When you are sure of the answer, "
    "call submit_answer with one SQLite SELECT query that answers the question."
)


def schema_only(sql_context):
    """The model sees CREATE statements. The INSERT rows stay hidden, so it has to query the data."""
    statements = re.findall(r"CREATE\s+(?:TABLE|VIEW)\b[^;]*;", sql_context, flags=re.IGNORECASE | re.DOTALL)
    return "\n".join(s.strip() for s in statements)


def run_select(conn, query):
    """Run one statement with a time limit. Raises sqlite3.Error on failure or timeout."""
    deadline = time.monotonic() + QUERY_TIMEOUT_S
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        return conn.execute(query).fetchall()
    finally:
        conn.set_progress_handler(None, 0)


def normalize_rows(rows):
    """Order-insensitive, type-tolerant form of a result set, so equivalent answers compare equal."""

    def norm(value):
        if isinstance(value, float):
            value = round(value, 2)
            return int(value) if value.is_integer() else value
        if isinstance(value, str):
            return value.strip().lower()
        return value

    return sorted((tuple(norm(v) for v in row) for row in rows), key=repr)


class SQLEnv:
    """One environment per rollout. TRL exposes its public methods as tools.

    reset() receives the row's sql_context and sql columns as keyword arguments.
    get_reward() is the only reward source, so no reward_funcs are passed to the trainer.
    """

    def reset(self, sql_context: str, sql: str, **kwargs) -> None:
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.executescript(sql_context)
        self.gold = normalize_rows(run_select(self._conn, sql))
        # The model cannot write to the database, and the tool results cannot change the gold answer.
        self._conn.execute("PRAGMA query_only = ON")
        self.submitted = False
        self.submitted_rows = None

    def run_query(self, query: str) -> str:
        """Run a read-only SQLite SELECT query against the database and return up to 20 rows.

        Args:
            query: A SQLite SELECT statement.

        Returns:
            The rows as text.
        """
        if self.submitted:
            raise RuntimeError("an answer was already submitted")
        rows = run_select(self._conn, query)
        text = "\n".join(str(row) for row in rows[:MAX_ROWS_SHOWN]) or "(no rows)"
        if len(rows) > MAX_ROWS_SHOWN:
            text += f"\n... {len(rows) - MAX_ROWS_SHOWN} more rows not shown"
        return text[:MAX_TOOL_OUTPUT_CHARS]

    def submit_answer(self, query: str) -> str:
        """Submit the final SQLite SELECT query that answers the question. This ends the task.

        Args:
            query: The final SQLite SELECT statement.

        Returns:
            A confirmation message.
        """
        if self.submitted:
            raise RuntimeError("an answer was already submitted")
        # The first answer is final, even when its query fails. A failing query raises, so the model sees the error.
        self.submitted = True
        self.submitted_rows = normalize_rows(run_select(self._conn, query))
        return "Answer submitted."

    def get_reward(self) -> float:
        return float(self.submitted_rows == self.gold)


def usable(row):
    """True when the schema is short, the gold query has no LIMIT, and it returns 1 to MAX_GOLD_ROWS rows."""
    if len(row["sql_context"]) > MAX_CONTEXT_CHARS:
        return False
    # LIMIT without a total ORDER BY can return other rows, so such a query has no single answer.
    if re.search(r"\bLIMIT\b", row["sql"], flags=re.IGNORECASE):
        return False
    env = SQLEnv()
    try:
        env.reset(sql_context=row["sql_context"], sql=row["sql"])
    except sqlite3.Error:
        return False
    return 0 < len(env.gold) <= MAX_GOLD_ROWS


def build_split(split, n_examples, seed):
    """Usable rows from one split, shuffled by seed. n_examples=None keeps every usable row."""
    rows = load_dataset(DATASET, split=split).shuffle(seed=seed)
    kept = [
        {
            "prompt": [
                {
                    "role": "user",
                    "content": PROMPT_TEMPLATE.format(
                        schema=schema_only(row["sql_context"]), question=row["sql_prompt"]
                    ),
                }
            ],
            "sql_context": row["sql_context"],
            "sql": row["sql"],
        }
        for row in itertools.islice(filter(usable, rows), n_examples)
    ]
    print(f"[data] {split}: kept {len(kept)} rows", flush=True)
    return Dataset.from_list(kept)


def chat(model, messages, tools, temperature, tokenizer, chat_template):
    # Render locally: the chat API drops tool return schemas and uses a different Qwen3 template.
    prompt_ids = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        return_dict=False,
        add_generation_prompt=True,
        chat_template=chat_template,
        enable_thinking=False,
    )
    response = requests.post(
        f"{VLLM_URL}/v1/completions",
        json={
            "model": model,
            "prompt": prompt_ids,
            "temperature": temperature,
            "top_p": 1.0,
            "top_k": 0,
            "repetition_penalty": 1.0,
            "max_tokens": P["max_completion_length"],
            "return_token_ids": True,
        },
        timeout=600,
    )
    response.raise_for_status()
    output_ids = response.json()["choices"][0]["token_ids"]
    return parse_response(tokenizer, output_ids, prefix=prompt_ids, tools=tools)


def run_episode(model, row, temperature, tokenizer, chat_template):
    env = SQLEnv()
    env.reset(sql_context=row["sql_context"], sql=row["sql"])
    tools = {tool.__name__: tool for tool in (env.run_query, env.submit_answer)}
    messages = list(row["prompt"])
    tool_calls = tool_errors = 0
    for _ in range(P["max_tool_calling_iterations"]):
        message = chat(model, messages, list(tools.values()), temperature, tokenizer, chat_template)
        calls = message.get("tool_calls") or []
        if not calls:
            break
        messages.append(message)
        for call in calls:
            function = call["function"]
            tool_calls += 1
            try:
                tool = tools.get(function["name"])
                if tool is None:
                    raise ValueError(f"unknown tool {function['name']}")
                content = str(tool(**function.get("arguments", {})))
            except Exception as error:  # the same error text that TRL gives the model
                content = str({"error": str(error)})
                tool_errors += 1
            messages.append({"role": "tool", "name": function["name"], "content": content})
            # The episode ends at submit_answer, so later calls are not run or counted.
            if env.submitted:
                break
        if env.submitted:
            break
    return {
        "success": env.get_reward(),
        "submitted": env.submitted,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
    }


def evaluate(model, rows, label, tokenizer, chat_template):
    """Greedy decoding over the held-out rows. Returns summary metrics keyed by label.

    The success, submit and tool-call metrics also get a `<name>_se` companion: the standard error over the
    sampled questions. The tool error rate is pooled over all tool calls and has no standard error.
    """
    with ThreadPoolExecutor(max_workers=32) as pool:
        episodes = list(pool.map(lambda row: run_episode(model, row, 0.0, tokenizer, chat_template), rows))
    summary = {}
    for name, values in {
        "success": [e["success"] for e in episodes],
        "submit_rate": [1.0 if e["submitted"] else 0.0 for e in episodes],
        "tool_calls_per_episode": [float(e["tool_calls"]) for e in episodes],
    }.items():
        summary[f"{label}/{name}"] = statistics.mean(values)
        summary[f"{label}/{name}_se"] = statistics.stdev(values) / len(values) ** 0.5
    total_calls = sum(e["tool_calls"] for e in episodes)
    summary[f"{label}/tool_error_rate"] = sum(e["tool_errors"] for e in episodes) / max(1, total_calls)
    print(f"[eval] {label}: {json.dumps(summary, indent=2)}", flush=True)
    return summary


def log_eval_metrics(run_id, result, step):
    """Log one evaluation's metrics to the AIR run."""
    client = mlflow.MlflowClient()
    for key, value in result.items():
        client.log_metric(run_id, key, float(value), step=step)


def main():
    run_id = os.environ["MLFLOW_RUN_ID"]
    model_name = os.environ["MODEL_NAME"]
    out = Path(P["output_root"]) / run_id
    out.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)

    train_ds = build_split("train", P["train_samples"], seed=0)
    eval_ds = build_split("test", None, seed=0)
    tokenizer = add_response_schema(AutoTokenizer.from_pretrained(model_name))
    # Match AsyncGRPOTrainer's template selection for multi-turn tools, including historical assistant turns.
    chat_template = None
    if not is_chat_template_prefix_preserving(tokenizer):
        chat_template = get_training_chat_template(tokenizer)

    # Baseline: the base model through the same multi-turn tool loop, on the held-out rows.
    # Logged before training: the run exists but the trainer's MLflow callback has not resumed it yet.
    base = evaluate(model_name, eval_ds, "eval", tokenizer, chat_template)
    log_eval_metrics(run_id, base, step=0)

    trainer = AsyncGRPOTrainer(
        model=model_name,
        args=AsyncGRPOConfig(
            output_dir=str(WORK / "trainer"),
            max_steps=P["max_steps"],
            # AIR passes values such as 5e-05 to the recipe as strings, so the learning rate is cast.
            learning_rate=float(P["learning_rate"]),
            num_generations=P["num_generations"],
            max_completion_length=P["max_completion_length"],
            max_tool_calling_iterations=P["max_tool_calling_iterations"],
            gradient_accumulation_steps=P["gradient_accumulation_steps"],
            max_concurrent_rollouts=P["max_concurrent_rollouts"],
            chat_template_kwargs={"enable_thinking": False},
            temperature=1.0,
            bf16=True,
            logging_steps=1,
            save_strategy="no",
            # Logs the reward and rollout curves to the AIR run (MLFLOW_RUN_ID).
            report_to="mlflow",
            seed=0,
        ),
        train_dataset=train_ds,
        processing_class=tokenizer,
        environment_factory=SQLEnv,
        peft_config=LoraConfig(
            r=P["lora_r"],
            lora_alpha=2 * P["lora_r"],
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )
    trainer.train()

    adapter_dir = out / "adapter"
    trainer.save_model(str(adapter_dir))
    print(f"[train] adapter saved to {adapter_dir}", flush=True)

    # Load the trained adapter into the running server and repeat the evaluation on the same rows.
    requests.post(
        f"{VLLM_URL}/v1/load_lora_adapter",
        json={"lora_name": ADAPTER_NAME, "lora_path": str(adapter_dir)},
        timeout=600,
    ).raise_for_status()
    after = evaluate(ADAPTER_NAME, eval_ds, "eval", tokenizer, chat_template)
    final_step = trainer.state.global_step

    metrics = {
        "model": model_name,
        "train_rows": len(train_ds),
        "eval_rows": len(eval_ds),
        "train_steps": final_step,
        **{f"before_{k}": v for k, v in base.items()},
        **{f"after_{k}": v for k, v in after.items()},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    log_eval_metrics(run_id, after, step=final_step)
    mlflow.MlflowClient().log_artifact(run_id, str(out / "metrics.json"))
    print(f"[done] wrote {out / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
