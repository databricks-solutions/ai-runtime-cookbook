#!/usr/bin/env python3
"""LoRA fine-tuning of Qwen3-VL-2B-Instruct for receipt field extraction on one A10.

Scores the plain base model and a schema-prompted base model, trains a LoRA adapter on the CORD-v2
train split, then scores the tuned model. All three rows share greedy decoding and the scorer on the
CORD-v2 test split; the plain base and tuned rows also share the same prompt, so the tuned-versus-base
difference isolates the effect of training, while the schema baseline lists the train split's field
paths, the same paths the tuned model is trained to emit. Validation loss is reported before and after
training as a sanity check; nothing is selected on any split.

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
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoImageProcessor,
    AutoProcessor,
    Qwen3VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)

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
    # on every call, including the one used during training.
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


class ReceiptDataset(torch.utils.data.Dataset):
    """Each item is one receipt image with the gold JSON as the assistant response (prompt tokens masked)."""

    def __init__(self, rows, processor, prompt_text: str):
        self.rows = rows
        self.processor = processor
        self.prompt_text = prompt_text

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        enc = self.processor(text=[self.prompt_text], images=[row["image"].convert("RGB")], return_tensors="pt")
        gold = json.loads(row["ground_truth"])["gt_parse"]
        target_ids = torch.tensor(
            self.processor.tokenizer(
                json.dumps(gold, ensure_ascii=False) + "<|im_end|>", add_special_tokens=False
            )["input_ids"]
        )
        prompt_ids = enc["input_ids"][0]
        return {
            "input_ids": torch.cat([prompt_ids, target_ids]),
            "labels": torch.cat([torch.full_like(prompt_ids, -100), target_ids]),
            # Qwen3-VL needs this to compute multimodal RoPE; 0 marks text tokens.
            "mm_token_type_ids": torch.cat([enc["mm_token_type_ids"][0], torch.zeros_like(target_ids)]),
            "pixel_values": enc["pixel_values"],
            "image_grid_thw": enc["image_grid_thw"],
        }


def collate(batch: list[dict], pad_token_id: int) -> dict:
    width = max(len(b["input_ids"]) for b in batch)

    def pad(key: str, fill: int) -> torch.Tensor:
        out = torch.full((len(batch), width), fill, dtype=batch[0][key].dtype)
        for i, b in enumerate(batch):
            out[i, : len(b[key])] = b[key]
        return out

    attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, b in enumerate(batch):
        attention_mask[i, : len(b["input_ids"])] = 1
    return {
        "input_ids": pad("input_ids", pad_token_id),
        "attention_mask": attention_mask,
        "labels": pad("labels", -100),
        "mm_token_type_ids": pad("mm_token_type_ids", 0),
        "pixel_values": torch.cat([b["pixel_values"] for b in batch]),
        "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batch]),
    }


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


def evaluate_row(name: str, model, processor, rows, prompt_text: str, batch_size: int, max_new_tokens: int, output_dir: str):
    """Generate, score, save the raw predictions, and log the summary for one row of the table."""
    scored = score(generate_texts(model, processor, rows, prompt_text, batch_size, max_new_tokens), rows)
    with open(os.path.join(output_dir, f"predictions_{name}.jsonl"), "w") as f:
        for i, s in enumerate(scored):
            f.write(json.dumps({"index": i, **s}, ensure_ascii=False) + "\n")
    metrics = summarize(name, scored)
    mlflow.log_metrics(metrics)
    print(f"{name}:", metrics, flush=True)
    return scored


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
    model_name = p["model_name"]
    dataset_name = p["dataset_name"]
    min_pixels = int(p["min_pixels"])
    max_pixels = int(p["max_pixels"])
    epochs = float(p["epochs"])
    per_device_batch_size = int(p["per_device_batch_size"])
    grad_accum = int(p["grad_accum"])
    learning_rate = float(p["learning_rate"])
    lora_r = int(p["lora_r"])
    lora_alpha = int(p["lora_alpha"])
    lora_dropout = float(p["lora_dropout"])
    max_new_tokens = int(p["max_new_tokens"])
    eval_batch_size = int(p["eval_batch_size"])
    per_device_eval_batch_size = int(p["per_device_eval_batch_size"])
    seed = int(p["seed"])
    output_root = p["output_root"]

    set_seed(seed)
    print("CUDA:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", flush=True)

    # AIR creates this run for the attempt. Pop it so the Trainer's MLflow callback logs into the
    # run we open below instead of starting one; no fallback run is created.
    run_id = os.environ.pop("MLFLOW_RUN_ID")
    output_dir = os.path.join(output_root, run_id)
    os.makedirs(output_dir, exist_ok=True)

    train_rows = load_dataset(dataset_name, split="train")
    val_rows = load_dataset(dataset_name, split="validation")
    test_rows = load_dataset(dataset_name, split="test")
    print(f"train={len(train_rows)} validation={len(val_rows)} test={len(test_rows)}", flush=True)

    processor = load_processor(model_name, min_pixels, max_pixels)
    print("image size bounds:", processor.image_processor.size, flush=True)
    # Training and the tuned evaluation use PROMPT. The schema prompt is used only by the base baseline.
    prompt_text = build_prompt(processor, PROMPT)
    schema_prompt_text = build_prompt(processor, schema_prompt(train_rows))
    pad_token_id = processor.tokenizer.pad_token_id

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_name, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")

    with mlflow.start_run(run_id=run_id):
        mlflow.log_params(
            {
                "recipe_model": model_name,
                "recipe_dataset": dataset_name,
                "recipe_min_pixels": min_pixels,
                "recipe_max_pixels": max_pixels,
                "recipe_lora_r": lora_r,
                "recipe_lora_alpha": lora_alpha,
                "recipe_lora_target": "language_model attention+MLP",
                "recipe_n_train": len(train_rows),
                "recipe_n_validation": len(val_rows),
                "recipe_n_test": len(test_rows),
                "recipe_max_new_tokens": max_new_tokens,
            }
        )

        # Before training: the base model with the same prompt, decoding and scorer as the tuned model.
        base_scored = evaluate_row("base", model, processor, test_rows, prompt_text, eval_batch_size, max_new_tokens, output_dir)
        schema_scored = evaluate_row(
            "base_schema", model, processor, test_rows, schema_prompt_text, eval_batch_size, max_new_tokens, output_dir
        )

        # Train: LoRA on the language model. Gradient checkpointing with use_reentrant=False works
        # with frozen vision inputs, so no enable_input_require_grads() call is needed.
        model.config.use_cache = False
        model = get_peft_model(
            model,
            LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=LORA_TARGET_REGEX,
                bias="none",
            ),
        )
        model.print_trainable_parameters()

        args = TrainingArguments(
            output_dir="/tmp/qwen3vl-lora-trainer",
            num_train_epochs=epochs,
            per_device_train_batch_size=per_device_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size,
            gradient_accumulation_steps=grad_accum,
            learning_rate=learning_rate,
            lr_scheduler_type="cosine",
            warmup_steps=0.05,  # float in [0,1) = ratio of total steps (transformers 5.x dropped warmup_ratio)
            bf16=True,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=5,
            save_strategy="no",
            eval_strategy="no",
            report_to=["mlflow"],
            remove_unused_columns=False,
            dataloader_num_workers=2,
            seed=seed,
        )
        # The collator masks prompt tokens and pads the image rows. TRL's SFTTrainer would add a pinned trl
        # dependency for this collator, so the recipe uses Trainer directly.
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=ReceiptDataset(train_rows, processor, prompt_text),
            eval_dataset=ReceiptDataset(val_rows, processor, prompt_text),
            data_collator=lambda batch: collate(batch, pad_token_id),
        )
        # LoRA starts with B = 0, so this is the base model's validation loss.
        base_val_loss = trainer.evaluate()["eval_loss"]
        trainer.train()

        losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
        if not losses or not all(math.isfinite(x) for x in losses):
            raise RuntimeError(f"Training losses are missing or non-finite: {losses}")
        print(f"train loss first={losses[0]:.4f} last={losses[-1]:.4f} logged={len(losses)}", flush=True)

        adapter_dir = os.path.join(output_dir, "lora_adapter")
        model.save_pretrained(adapter_dir)
        print("saved adapter to", adapter_dir, flush=True)

        # After training: the same evaluation on the same test rows.
        tuned_val_loss = trainer.evaluate()["eval_loss"]
        model.config.use_cache = True
        tuned_scored = evaluate_row("tuned", model, processor, test_rows, prompt_text, eval_batch_size, max_new_tokens, output_dir)
        final = {
            "base_val_loss": base_val_loss,
            "tuned_val_loss": tuned_val_loss,
            **paired_diff("diff", tuned_scored, base_scored),
            **paired_diff("diff_schema", tuned_scored, schema_scored),
        }
        mlflow.log_metrics(final)
        print("difference (tuned - baselines):", final, flush=True)

        mlflow.log_artifact(os.path.join(output_dir, "predictions_base.jsonl"))
        mlflow.log_artifact(os.path.join(output_dir, "predictions_base_schema.jsonl"))
        mlflow.log_artifact(os.path.join(output_dir, "predictions_tuned.jsonl"))


if __name__ == "__main__":
    main()
