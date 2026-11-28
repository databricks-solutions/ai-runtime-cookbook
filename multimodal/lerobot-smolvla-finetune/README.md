# Fine-tune the SmolVLA robot policy with LeRobot

This recipe fine-tunes `lerobot/smolvla_base`, a 450M-parameter vision-language-action (VLA) policy, with [Hugging Face LeRobot](https://github.com/huggingface/lerobot) on one H100. It trains on `lerobot/svla_so100_pickplace`: 50 teleoperated pick-and-place episodes from an SO-100 robot arm, with top and wrist cameras. The policy learns to predict chunks of arm actions from camera images, the robot state and a language instruction. `smolvla_base` expects three cameras named `camera1` to `camera3`. The recipe maps the dataset's `top` and `wrist` cameras to `camera1` and `camera2`, and marks `camera3` as empty.

The run trains for 2,000 steps at batch size 64 and takes about 16 minutes in the container.

## Before you run

The recipe writes its outputs to `/Volumes/main/default/air_examples/lerobot-smolvla-finetune`. The volume must exist and be writable. To write to another volume, override `parameters.output_root`:

```bash
databricks air run -f workload.yaml --override parameters.output_root=/Volumes/<catalog>/<schema>/<volume>/<dir> --watch
```

## Run

```bash
databricks air run -f workload.yaml --watch
```

## Results

The run prints the training-loss curve. It writes `summary.json` and the fine-tuned policy (`pretrained_model/`, loadable with `SmolVLAPolicy.from_pretrained`) to `<output_root>/<MLflow run ID>/`, and logs the loss summary to MLflow.

In a validation run on an H100, training loss fell from 0.358 at step 50 to 0.082 at step 2,000. The recipe doesn't evaluate the policy on a robot or in simulation.

To load the saved policy in a new process and predict one action, use this snippet. Replace `<output_root>` and `<MLFLOW_RUN_ID>` with the values from your run.

```python
import glob
import shutil
import sysconfig
from pathlib import Path

# On AI Runtime, PyAV's bundled OpenSSL aborts with "FATAL FIPS SELFTEST FAILURE" when `av` is imported.
# Swap in the OpenSSL 1.1 libraries from the OpenCV wheel before LeRobot imports `av`.
site = Path(sysconfig.get_paths()["purelib"])
if (site / "av.libs").exists() and (site / "opencv_python_headless.libs").exists():
    for lib in ["ssl", "crypto"]:
        src = glob.glob(f"{site}/opencv_python_headless.libs/lib{lib}-*.so.1.1")[0]
        shutil.copy(src, glob.glob(f"{site}/av.libs/lib{lib}-*.so.1.1.1k")[0])
        shutil.copy(src, f"{site}/av.libs/")  # the replacement libssl looks up libcrypto by its own name

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

policy_dir = Path("<output_root>/<MLFLOW_RUN_ID>/pretrained_model")
policy = SmolVLAPolicy.from_pretrained(policy_dir).to("cuda").eval()
preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=policy_dir)

# The first frame of the training dataset, with the cameras renamed to the names the policy expects.
frame = LeRobotDataset("lerobot/svla_so100_pickplace", video_backend="pyav")[0]
observation = {
    "observation.images.camera1": frame["observation.images.top"],
    "observation.images.camera2": frame["observation.images.wrist"],
    "observation.state": frame["observation.state"],
    "task": frame["task"],
}
policy.reset()
action = postprocessor(policy.select_action(preprocessor(observation)))
print("Predicted action with shape", tuple(action.shape))
```
