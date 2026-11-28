# Fine-tune gpt-oss-20b (mixture of experts) on one A10 with Unsloth

This recipe runs QLoRA fine-tuning of `unsloth/gpt-oss-20b` on a single 24 GB A10 using [Unsloth](https://github.com/unslothai/unsloth). gpt-oss-20b is a 21B-parameter mixture-of-experts (MoE) model. Unsloth loads it in 4-bit and trains LoRA adapters (0.44% of parameters) on the `HuggingFaceH4/Multilingual-Thinking` reasoning dataset for 30 steps, then generates a sample answer.

The run takes about 8 minutes in the container.

## Before you run

The default `output_root` is the shared Unity Catalog volume `/Volumes/main/default/air_examples/unsloth-moe-lora-gpt-oss-20b-a10`. The volume must already exist and be writable. To use another volume, run:

```bash
databricks air run -f workload.yaml --override parameters.output_root=/Volumes/<catalog>/<schema>/<volume>/<dir> --watch
```

## Run

```bash
databricks air run -f workload.yaml --watch
```

## Results

The run prints the training loss, peak GPU memory, time per step and a sample answer. It writes `metrics.json` and `sample.txt` to `<output_root>/<MLflow run ID>/`. Set `save_adapter: true` to also save the LoRA adapter to `<output_root>/<MLflow run ID>/lora_adapter/`. The validation run used `save_adapter: true`.

A validation run on an A10 produced these results:

| Metric | Value |
|---|---|
| Peak GPU memory after loading | 12.6 GB |
| Peak GPU memory during training | 15.8 GB of 23.7 GB |
| Time per step (batch 1 × 4 accumulation, 1,024 tokens) | 9.8 s |
| Training loss, first → last logged | 5.74 → 4.81 |

To load a saved adapter in a new process and generate one answer, run this snippet on a GPU. Replace `<MLFLOW_RUN_ID>` with the run's MLflow run ID.

```python
from pathlib import Path

from unsloth import FastLanguageModel

adapter_dir = Path("/Volumes/main/default/air_examples/unsloth-moe-lora-gpt-oss-20b-a10/<MLFLOW_RUN_ID>/lora_adapter")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=str(adapter_dir),
    max_seq_length=1024,
    load_in_4bit=True,
    dtype=None,
)
FastLanguageModel.for_inference(model)
messages = [{"role": "user", "content": "Solve x^5 + 3x^4 - 10 = 3."}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    reasoning_effort="low",
).to("cuda")
out = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```
