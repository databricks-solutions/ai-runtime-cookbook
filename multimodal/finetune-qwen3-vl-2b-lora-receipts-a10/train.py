#!/usr/bin/env python3
"""LoRA fine-tuning of Qwen3-VL-2B-Instruct for receipt field extraction on one A10.

Scores the plain base model and a schema-prompted base model, trains a LoRA adapter on the CORD-v2
train split, then scores the tuned model. All three rows share greedy decoding and the scorer on the
CORD-v2 test split; the plain base and tuned rows also share the same prompt, while the schema
baseline lists the train split's field paths, the same paths the tuned model is trained to emit.
Validation loss is reported before and after training as a sanity check; nothing is selected on any
split.

Run from this recipe's directory:

    databricks air run -f workload.yaml --watch
"""

import json
import logging
import math
import os
from collections import Counter

import mlflow
import torch
import yaml
from datasets import load_dataset
from peft import LoraConfig
from transformers import (
    AutoImageProcessor,
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    set_seed,
)
from trl import SFTConfig, SFTTrainer

for _name in ("mlflow.tracking.context.registry", "py4j"):
    logging.getLogger(_name).setLevel(logging.ERROR)

PROMPT = "Extract the fields of this receipt as a JSON object. Return only the JSON."
# LoRA on the language model's attention and MLP projections only. The vision tower (model.visual)
# and lm_head stay frozen.
LORA_TARGET_REGEX = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)


def load_params() -> dict:
    """Read the ``parameters:`` block that ``air`` materializes from the workload YAML."""
    with open(os.environ["HYPERPARAMETERS_PATH"]) as f:
        return yaml.safe_load(f)


def load_processor(model_name: str, min_pixels: int, max_pixels: int):
    # Bounds the visual tokens per receipt. Qwen3-VL uses 16-pixel patches merged 2x2, so one visual token
    # covers 32x32 pixels, and max_pixels=602112 allows about 588 tokens. Passing size here keeps the bound
    # on every call, including the ones SFTTrainer's collator makes during training.
    processor = AutoProcessor.from_pretrained(model_name)
    processor.image_processor = AutoImageProcessor.from_pretrained(
        model_name, size={"shortest_edge": min_pixels, "longest_edge": max_pixels}
    )
    return processor


def build_prompt(processor, text: str) -> str:
    return processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}],
        tokenize=False,
        add_generation_prompt=True,
    )


def sft_dataset(rows, prompt_text: str):
    """Prompt-completion rows for ``SFTTrainer``: the chat-templated prompt and the receipt image as
    the prompt, the gold JSON followed by the end marker as the completion. The completion ends with
    ``<|im_end|>`` so the model learns to stop after the JSON."""
    return rows.map(
        lambda row: {
            "prompt": prompt_text,
            "completion": json.dumps(json.loads(row["ground_truth"])["gt_parse"], ensure_ascii=False) + "<|im_end|>",
        },
        remove_columns=["ground_truth"],
    )


def normalize_value(value) -> str:
    text = " ".join(str(value).split()).lower()
    try:
        number = float(text.replace(",", ""))
    except ValueError:
        return text
    return f"{number:.4f}" if math.isfinite(number) else text


def flatten(obj, path: str = "") -> list[tuple[str, str]]:
    """Leaf (field path, value) pairs. List items share their parent's path, so order does not matter."""
    if isinstance(obj, dict):
        items = []
        for key, value in obj.items():
            items += flatten(value, f"{path}.{key}" if path else str(key))
        return items
    if isinstance(obj, list):
        items = []
        for value in obj:
            items += flatten(value, path)
        return items
    return [(path, normalize_value(obj))]


def schema_prompt(train_rows) -> str:
    """Base-model baseline prompt. It lists the field paths seen in the train split, never the test split."""
    paths = sorted({path for row in train_rows for path, _ in flatten(json.loads(row["ground_truth"])["gt_parse"])})
    return PROMPT + "\nFields (dot-separated paths; a dot separates nested keys):\n" + "\n".join(paths)


def field_scores(pred: dict, gold: dict) -> tuple[float, bool]:
    """Field-level F1 and exact match over multisets of (path, value) pairs."""
    p, g = Counter(flatten(pred)), Counter(flatten(gold))
    tp = sum((p & g).values())
    n_pred, n_gold = sum(p.values()), sum(g.values())
    if n_pred == 0 or n_gold == 0 or tp == 0:
        return 0.0, p == g
    precision, recall = tp / n_pred, tp / n_gold
    return 2 * precision * recall / (precision + recall), p == g


def parse_prediction(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def mean_se(values: list[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, float("nan")
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(var / n)


@torch.no_grad()
def generate_texts(model, processor, rows, prompt_text: str, batch_size: int, max_new_tokens: int) -> list[str]:
    model.eval()
    processor.tokenizer.padding_side = "left"
    texts = []
    for start in range(0, len(rows), batch_size):
        # Slicing a datasets.Dataset returns a dict of columns, so take rows one by one.
        chunk = [rows[i] for i in range(start, min(start + batch_size, len(rows)))]
        enc = processor(
            text=[prompt_text] * len(chunk),
            images=[r["image"].convert("RGB") for r in chunk],
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
        texts += processor.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        print(f"generated {len(texts)}/{len(rows)}", flush=True)
    return texts


def score(texts: list[str], rows) -> list[dict]:
    scored = []
    for text, row in zip(texts, rows):
        gold = json.loads(row["ground_truth"])["gt_parse"]
        pred = parse_prediction(text)
        f1, exact = field_scores(pred or {}, gold)
        scored.append({"prediction": text, "parsed": pred is not None, "field_f1": f1, "exact": exact})
    return scored


def summarize(name: str, scored: list[dict]) -> dict:
    f1_mean, f1_se = mean_se([s["field_f1"] for s in scored])
    em_mean, em_se = mean_se([float(s["exact"]) for s in scored])
    parse_mean, _ = mean_se([float(s["parsed"]) for s in scored])
    return {
        f"{name}_field_f1": f1_mean,
        f"{name}_field_f1_se": f1_se,
        f"{name}_exact_match": em_mean,
        f"{name}_exact_match_se": em_se,
        f"{name}_parse_rate": parse_mean,
    }


def paired_diff(name: str, tuned_scored: list[dict], other_scored: list[dict]) -> dict:
    """Tuned minus another row, per receipt. Both rows score the same receipts, so the SE is over the differences."""
    diff_f1 = [t["field_f1"] - o["field_f1"] for t, o in zip(tuned_scored, other_scored)]
    diff_em = [float(t["exact"]) - float(o["exact"]) for t, o in zip(tuned_scored, other_scored)]
    f1_mean, f1_se = mean_se(diff_f1)
    em_mean, em_se = mean_se(diff_em)
    return {
        f"{name}_field_f1": f1_mean,
        f"{name}_field_f1_se": f1_se,
        f"{name}_exact_match": em_mean,
        f"{name}_exact_match_se": em_se,
    }


def main() -> None:
    p = load_params()
    set_seed(int(p["seed"]))
    print("CUDA:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", flush=True)

    # AIR creates this run for the attempt. Pop it so the trainer's MLflow callback logs into the
    # run we open below instead of starting one; no fallback run is created.
    run_id = os.environ.pop("MLFLOW_RUN_ID")
    output_dir = os.path.join(p["output_root"], run_id)
    os.makedirs(output_dir, exist_ok=True)

    train_rows = load_dataset(p["dataset_name"], split="train")
    val_rows = load_dataset(p["dataset_name"], split="validation")
    test_rows = load_dataset(p["dataset_name"], split="test")
    print(f"train={len(train_rows)} validation={len(val_rows)} test={len(test_rows)}", flush=True)

    processor = load_processor(p["model_name"], int(p["min_pixels"]), int(p["max_pixels"]))
    print("image size bounds:", processor.image_processor.size, flush=True)
    # Training and the tuned evaluation use PROMPT. The schema prompt is used only by the base baseline.
    prompt_text = build_prompt(processor, PROMPT)
    schema_prompt_text = build_prompt(processor, schema_prompt(train_rows))

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        p["model_name"], dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")

    def evaluate_row(name: str, model, prompt_text: str) -> list[dict]:
        """Generate, score, save the raw predictions, and log the artifact and summary for one table row."""
        texts = generate_texts(
            model, processor, test_rows, prompt_text, int(p["generation_batch_size"]), int(p["max_new_tokens"])
        )
        scored = score(texts, test_rows)
        predictions_path = os.path.join(output_dir, f"predictions_{name}.jsonl")
        with open(predictions_path, "w") as f:
            for i, s in enumerate(scored):
                f.write(json.dumps({"index": i, **s}, ensure_ascii=False) + "\n")
        mlflow.log_artifact(predictions_path)
        metrics = summarize(name, scored)
        mlflow.log_metrics(metrics)
        print(f"{name}:", metrics, flush=True)
        return scored

    with mlflow.start_run(run_id=run_id):
        mlflow.log_params(
            {
                "recipe_model": p["model_name"],
                "recipe_dataset": p["dataset_name"],
                "recipe_min_pixels": int(p["min_pixels"]),
                "recipe_max_pixels": int(p["max_pixels"]),
                "recipe_lora_r": int(p["lora_r"]),
                "recipe_lora_alpha": int(p["lora_alpha"]),
                "recipe_lora_target": "language_model attention+MLP",
                "recipe_n_train": len(train_rows),
                "recipe_n_validation": len(val_rows),
                "recipe_n_test": len(test_rows),
                "recipe_max_new_tokens": int(p["max_new_tokens"]),
            }
        )

        # Before training: the base model with the same prompt, decoding and scorer as the tuned model.
        evaluate_row("base", model, prompt_text)
        schema_scored = evaluate_row("base_schema", model, schema_prompt_text)

        # SFTTrainer's vision collator expands the image placeholder in each prompt, masks the prompt
        # tokens in the labels, pads the batch, and builds mm_token_type_ids, replacing a custom
        # dataset and collator.
        trainer = SFTTrainer(
            model=model,
            args=SFTConfig(
                output_dir="/tmp/qwen3vl-lora-sft",
                # The 1024 default would truncate the completion of receipts whose image fills the
                # visual-token cap.
                max_length=None,
                num_train_epochs=float(p["epochs"]),
                per_device_train_batch_size=int(p["per_device_batch_size"]),
                per_device_eval_batch_size=int(p["per_device_eval_batch_size"]),
                gradient_accumulation_steps=int(p["grad_accum"]),
                # AIR passes small floats as strings such as "2e-4", so cast here.
                learning_rate=float(p["learning_rate"]),
                lr_scheduler_type="cosine",
                warmup_steps=0.05,  # float in [0,1) = ratio of total steps (transformers 5.x dropped warmup_ratio)
                bf16=True,
                gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
                logging_steps=5,
                save_strategy="no",
                eval_strategy="no",
                report_to=["mlflow"],
                dataloader_num_workers=2,
                seed=int(p["seed"]),
            ),
            train_dataset=sft_dataset(train_rows, prompt_text),
            eval_dataset=sft_dataset(val_rows, prompt_text),
            processing_class=processor,
            peft_config=LoraConfig(
                r=int(p["lora_r"]),
                lora_alpha=int(p["lora_alpha"]),
                lora_dropout=float(p["lora_dropout"]),
                target_modules=LORA_TARGET_REGEX,
                bias="none",
            ),
        )
        # LoRA starts with B = 0, so this is the base model's validation loss.
        base_val_loss = trainer.evaluate()["eval_loss"]
        trainer.train()

        losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
        if not losses or not all(math.isfinite(x) for x in losses):
            raise RuntimeError(f"Training losses are missing or non-finite: {losses}")
        print(f"train loss first={losses[0]:.4f} last={losses[-1]:.4f} logged={len(losses)}", flush=True)

        adapter_dir = os.path.join(output_dir, "lora_adapter")
        trainer.model.save_pretrained(adapter_dir)
        print("saved adapter to", adapter_dir, flush=True)

        # After training: the same evaluation on the same test rows. The base row scores 0, so a
        # tuned-minus-base difference would just repeat the tuned row.
        tuned_val_loss = trainer.evaluate()["eval_loss"]
        tuned_scored = evaluate_row("tuned", trainer.model, prompt_text)
        final = {
            "base_val_loss": base_val_loss,
            "tuned_val_loss": tuned_val_loss,
            **paired_diff("diff_schema", tuned_scored, schema_scored),
        }
        mlflow.log_metrics(final)
        print("difference (tuned - base + schema):", final, flush=True)


if __name__ == "__main__":
    main()
