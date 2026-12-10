# LoRA fine-tuning of Qwen3-VL-2B for receipt field extraction on one A10

This recipe fine-tunes `Qwen/Qwen3-VL-2B-Instruct` with LoRA on the language model to extract receipt fields as JSON. It runs on one 1×A10 GPU (`GPU_1xA10`) and compares three rows on the same 100 test receipts, with the same greedy decoding and scorer: the plain base model, the base model given the field schema in its prompt, and the tuned model.

The vision tower and `lm_head` stay frozen. LoRA adapters go on the language model's attention and MLP projections. Images are capped at 602,112 pixels, about 588 visual tokens, because each Qwen3-VL token covers 32×32 pixels.

Data is [CORD-v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (CC-BY-4.0): 800 train, 100 validation and 100 test receipts. The test split is scored in full. The validation split is used only for validation loss. The schema prompt's field list is built from the train split only.

The Nemotron VL LoRA recipe in this cookbook also fine-tunes on CORD-v2, but on 8×H100 and it logs training metrics only. This recipe adds a field-extraction evaluation on a single A10.

## Before you run

The default `output_root` in `workload.yaml`, `/Volumes/main/default/air_examples/finetune-qwen3-vl-2b-lora-receipts-a10`, must be an existing Unity Catalog volume you can write to. To use a different volume, submit with this override:

```bash
databricks air run -f workload.yaml --override parameters.output_root=/Volumes/<catalog>/<schema>/<volume>/<path> --watch
```

## Run

```bash
databricks air run -f workload.yaml --watch
```

## Results

All rows use the same 100 test receipts, greedy decoding with at most 512 new tokens, and the same scorer. Field-level F1 is computed per receipt over the leaf (field path, value) pairs of the gold `gt_parse` object. Numeric values are compared as numbers, and list items are matched without regard to order. Standard errors cover test-receipt sampling only. Each run used one training seed. Five default runs gave tuned field F1 0.857–0.865 and exact match 0.40–0.42; the numbers below are from the latest run. Container time was 22 minutes 25 seconds.

| Row | Prompt | Field F1 (SE) | Exact match (SE) | JSON parse rate | Validation loss |
|---|---|---|---|---|---|
| Base | Plain instruction | 0.000 (SE 0.000) | 0.00 (SE 0.000) | 0.97 | 1.026 |
| Base + schema | Plain instruction plus the field paths from the train split | 0.245 (SE 0.010) | 0.00 (SE 0.000) | 1.00 | n/a |
| Tuned (LoRA) | Plain instruction (the training prompt) | 0.860 (SE 0.017) | 0.40 (SE 0.049) | 1.00 | 0.034 |

The base validation loss was 1.034 in the first four default runs and 1.026 in the fifth. The training completion now ends with the chat template's end-of-turn sequence instead of a hand-appended end marker, so its tokens differ.

Paired difference, with SE computed from the per-receipt differences:

| Comparison | Field F1 difference (SE) | Exact match difference (SE) |
|---|---|---|
| Tuned − base + schema | +0.614 (SE 0.018) | +0.40 (SE 0.049) |

The plain base row scores 0 because none of its (path, value) pairs match the gold on any receipt. The base + schema row names the same fields the tuned model learns, so it is the fair baseline. Against that row, the tuned model's field F1 is 0.614 higher.

The run writes these files to `<output_root>/<MLFLOW_RUN_ID>/`:

- `lora_adapter/`: the PEFT LoRA adapter. Its `adapter_config.json` names `Qwen/Qwen3-VL-2B-Instruct` as the base model.
- `predictions_base.jsonl`, `predictions_base_schema.jsonl` and `predictions_tuned.jsonl`: the raw output and per-receipt scores for each row. These are also attached to the MLflow run.

To load the adapter in a new process and extract one receipt, replace `<output_root>` and `<MLFLOW_RUN_ID>` and run this:

```python
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoImageProcessor, AutoProcessor, Qwen3VLForConditionalGeneration

model_name = "Qwen/Qwen3-VL-2B-Instruct"
output_dir = Path("<output_root>/<MLFLOW_RUN_ID>")
processor = AutoProcessor.from_pretrained(model_name)
processor.image_processor = AutoImageProcessor.from_pretrained(
    model_name, size={"shortest_edge": 65536, "longest_edge": 602112}
)
base = Qwen3VLForConditionalGeneration.from_pretrained(
    model_name, dtype=torch.bfloat16, attn_implementation="sdpa"
).to("cuda")
model = PeftModel.from_pretrained(base, output_dir / "lora_adapter")
model.eval()
test = load_dataset("naver-clova-ix/cord-v2", split="test")
receipt = test[0]["image"].convert("RGB")
prompt = processor.apply_chat_template(
    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Extract the fields of this receipt as a JSON object. Return only the JSON."}]}],
    tokenize=False,
    add_generation_prompt=True,
)
inputs = processor(text=[prompt], images=[receipt], return_tensors="pt").to("cuda")
output = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```
