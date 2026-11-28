# DreamBooth LoRA fine-tuning of Z-Image, then batch image generation

This recipe teaches the `Tongyi-MAI/Z-Image` text-to-image model (6B parameters) a new subject with DreamBooth LoRA on one H100. It trains on the five photos of one dog in `diffusers/dog-example`, which are paired with the prompt "a photo of sks dog". Training runs 300 steps at 768×768 using the [diffusers example script](https://github.com/huggingface/diffusers/blob/v0.42.1/examples/dreambooth/train_dreambooth_lora_z_image.py).

The recipe then batch-generates images for 8 prompts twice: once with the LoRA and once without it. The run takes 8 minutes 31 seconds in the container.

## Before you run

The recipe writes its outputs to `/Volumes/main/default/air_examples/diffusion-lora-z-image-batch-generation`. The volume must exist and be writable. To write to another volume, override `parameters.output_root`:

```bash
databricks air run -f workload.yaml --override parameters.output_root=/Volumes/<catalog>/<schema>/<volume>/<dir> --watch
```

## Run

```bash
databricks air run -f workload.yaml --watch
```

## Results

The run writes these files to `<output_root>/<MLflow run ID>/`:

- `with_lora/*.png` and `without_lora/*.png`: one image per prompt, using the same seeds.
- `pytorch_lora_weights.safetensors`: the trained LoRA. Load it with `pipe.load_lora_weights(...)`.
- `prompts.json` and `stats.json`.

The AIR MLflow run records each training loss value that the trainer logged, one per micro-batch, under the optimizer step it belongs to, and uploads the TensorBoard logs as the `tensorboard` artifact.

To load the LoRA in a new process and generate one image with it, use this snippet. Replace `<output_root>` and `<MLFLOW_RUN_ID>` with the values from your run.

```python
from pathlib import Path

import torch
from diffusers import ZImagePipeline

lora_path = Path("<output_root>/<MLFLOW_RUN_ID>/pytorch_lora_weights.safetensors")
pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image", torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights(str(lora_path))

image = pipe(
    prompt="sks dog sitting in a red bucket",
    height=768,
    width=768,
    num_inference_steps=30,
    guidance_scale=4.0,
    generator=torch.Generator("cuda").manual_seed(0),
).images[0]
image.save("lora_check.png")
print("Saved lora_check.png with the LoRA loaded from", lora_path)
```

In a validation run on an H100, generation took about 44 seconds per 8 images (30 steps at 768×768). With the LoRA, "sks dog" prompts show the dog from the training photos. Without it, the base model draws a generic dog.

Edit `prompts` in `workload.yaml` to try other scenes. To train on your own subject, replace the dataset download in `train.py` with a directory of 3–10 images, and change `subject`.
