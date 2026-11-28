# DLRM recommendation

Train a [DLRM](https://arxiv.org/abs/1906.00091) click-through-rate model with TorchRec on about 26M rows from one day of [Criteo 1TB click logs](https://huggingface.co/datasets/criteo/CriteoClickLogs) across 4 A10 nodes with one GPU each, in about 6 minutes. TorchRec's planner shards the 26 categorical embedding tables across the GPUs.

How the data is used:

- Training uses the first `train_files` Parquet files from `train_day`. Each GPU reads its own files, and all GPUs stop at the step count of the GPU with the fewest rows.
- Validation and test use separate files from `eval_day`, so evaluation is on later traffic than training.
- Integer features become `log(1 + x)`, with missing and negative values set to 0. Categorical features are hashed into `hash_size` rows per table, and missing values get their own row.

How the model is evaluated:

- Validation AUROC and log loss are logged every `eval_every_steps` steps. Test metrics are computed once at the end.
- A baseline that always predicts the training click rate gives the log loss to beat. Its AUROC is 0.5.

## Before you run

Review the CC-BY-NC-SA-4.0 license on the dataset page. Files download automatically without a token.

The default `parameters.output_root` is a Unity Catalog volume. The volume must exist and be writable. To write outputs to another volume, run:

```bash
databricks air run -f workload.yaml --override parameters.output_root=/Volumes/<catalog>/<schema>/<volume>/<dir> --watch
```

## Run

```bash
databricks air run -f workload.yaml --watch
```

## Results

The AIR MLflow run contains training log loss, throughput, validation and test metrics, the baseline, and `sharding_plan.txt`, which shows the GPU that holds each table. These files are written to `<output_root>/<MLFLOW_RUN_ID>/`:

- `checkpoint/`: sharded model weights saved with `torch.distributed.checkpoint`, about 7 GB
- `model_config.json`: table sizes, layer sizes, feature columns, and world size
- `metrics.json`: final metrics

To reload the weights, run the snippet below under `torchrun` with the same number of ranks as training. It builds the same sharded model that `train.py` builds, then loads the checkpoint into its state dict. Replace `<MLFLOW_RUN_ID>` with the run's ID:

```python
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from train import build_model

device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device)
world = dist.get_world_size()
# The parameters from workload.yaml that build_model reads.
p = {
    "embedding_dim": 64, "hash_size": 1000000, "dense_arch_layer_sizes": [512, 256, 64],
    "over_arch_layer_sizes": [512, 256, 1], "batch_size": 8192, "learning_rate": 0.02, "eps": 1e-8,
}
model = build_model(p, device, world)
state_dict = model.state_dict()
dcp.load(state_dict, checkpoint_id=str(Path("/Volumes/main/default/air_examples/recommendation-dlrm") / "<MLFLOW_RUN_ID>" / "checkpoint"))
model.load_state_dict(state_dict)
```
