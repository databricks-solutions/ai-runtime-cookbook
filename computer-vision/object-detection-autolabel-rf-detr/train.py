#!/usr/bin/env python3
"""Auto-label unlabeled training images with an open-vocabulary detector, then fine-tune RF-DETR on the pseudo-labels.

The human-labeled validation split chooses the auto-labeler's confidence threshold and RF-DETR's best checkpoint.
The human-labeled test split is used only for the reported numbers.
"""

import json
import os
import shutil
import time
from pathlib import Path

import mlflow
import numpy as np
import supervision as sv
import torch
import yaml
from faster_coco_eval import COCO
from faster_coco_eval.core.faster_eval_api import COCOeval
from huggingface_hub import snapshot_download
from PIL import Image
from rfdetr import RFDETR, RFDETRNano
from supervision.metrics import AveragingMethod, F1Score, MetricTarget, Precision, Recall
from torchvision.ops import batched_nms
from transformers import Owlv2ForObjectDetection, Owlv2Processor

HF_SPLITS = ("train", "validation", "test")


def load_parameters():
    with open(os.environ["HYPERPARAMETERS_PATH"]) as handle:
        p = yaml.safe_load(handle)
    # Small floats may arrive as "1e-05", which PyYAML parses as a string.
    p["learning_rate"] = float(p["learning_rate"])
    p["nms_iou"] = float(p["nms_iou"])
    p["threshold_grid"] = [float(value) for value in p["threshold_grid"]]
    if not all(0.0 < value < 1.0 for value in p["threshold_grid"]):
        raise ValueError("threshold_grid values must be in (0, 1)")
    return p


def read_split(root, split):
    """Read one Hugging Face split. Category index c maps to COCO category id c + 1."""
    records = []
    with open(root / split / "metadata.jsonl") as handle:
        for line in handle:
            row = json.loads(line)
            objects = row.get("objects") or {}
            records.append(
                {
                    "file_name": row["file_name"],
                    "width": row["width"],
                    "height": row["height"],
                    "boxes": objects.get("bbox", []),
                    "categories": [int(c) + 1 for c in objects.get("category", [])],
                }
            )
    return records


def coco_ground_truth(records, class_names):
    images, annotations = [], []
    for image_id, record in enumerate(records, start=1):
        images.append(
            {"id": image_id, "file_name": record["file_name"], "width": record["width"], "height": record["height"]}
        )
        for box, category_id in zip(record["boxes"], record["categories"]):
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": box,
                    "area": box[2] * box[3],
                    "iscrowd": 0,
                }
            )
    categories = [{"id": index + 1, "name": name} for index, name in enumerate(class_names)]
    return {"images": images, "annotations": annotations, "categories": categories}


def run_labeler(records, image_dir, p, detector, processor, device):
    """Return raw detections per image above the lowest candidate threshold, before NMS."""
    class_names = p["class_names"]
    floor = min(p["threshold_grid"])
    raw = {}
    batch_size = p["detector_batch_size"]
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        images = [Image.open(image_dir / record["file_name"]).convert("RGB") for record in batch]
        inputs = processor(text=[class_names] * len(images), images=images, return_tensors="pt").to(device)
        # Float32, no autocast. Under bf16 the box head returns bf16 boxes, and bf16 has steps of 8 px
        # between 1024 and 2048 px.
        with torch.inference_mode():
            outputs = detector(**inputs)
        target_sizes = torch.tensor([[image.height, image.width] for image in images], device=device)
        results = processor.post_process_grounded_object_detection(
            outputs=outputs,
            threshold=floor,
            target_sizes=target_sizes,
            text_labels=[class_names] * len(images),
        )
        for record, result in zip(batch, results):
            raw[record["file_name"]] = (
                result["boxes"].cpu().numpy(),
                result["scores"].cpu().numpy(),
                result["labels"].cpu().numpy(),
            )
        for image in images:
            image.close()
    return raw


def select_detections(raw_entry, threshold, nms_iou):
    """Apply a confidence threshold, then per-class NMS. Boxes stay in xyxy pixel coordinates."""
    boxes, scores, labels = raw_entry
    keep = scores >= threshold
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    if len(scores):
        order = batched_nms(
            torch.from_numpy(boxes), torch.from_numpy(scores), torch.from_numpy(labels), nms_iou
        ).numpy()
        boxes, scores, labels = boxes[order], scores[order], labels[order]
    return boxes, scores, labels


def xyxy_to_xywh(box):
    x0, y0, x1, y1 = (float(value) for value in box)
    return [x0, y0, x1 - x0, y1 - y0]


def detection_metrics(records, raw, threshold, nms_iou):
    """Micro-averaged precision, recall and F1 at IoU 0.5, from supervision's class-aware, one-to-one matching."""
    predictions, targets = [], []
    for record in records:
        boxes, scores, labels = select_detections(raw[record["file_name"]], threshold, nms_iou)
        predictions.append(sv.Detections(xyxy=boxes.reshape(-1, 4), confidence=scores, class_id=labels))
        # Human categories are COCO ids (class index + 1); the detector's labels are class indices.
        human_xyxy = np.array([[x, y, x + w, y + h] for x, y, w, h in record["boxes"]], dtype=np.float32)
        human_classes = np.array(record["categories"], dtype=int) - 1
        targets.append(sv.Detections(xyxy=human_xyxy.reshape(-1, 4), class_id=human_classes))
    options = {"metric_target": MetricTarget.BOXES, "averaging_method": AveragingMethod.MICRO}
    precision = Precision(**options).update(predictions, targets).compute()
    recall = Recall(**options).update(predictions, targets).compute()
    f1 = F1Score(**options).update(predictions, targets).compute()
    return {"precision": precision.precision_at_50, "recall": recall.recall_at_50, "f1": f1.f1_50}


def coco_results(image_id, boxes, scores, labels):
    """COCO result dicts for one image. Boxes arrive as xyxy pixels and leave as COCO xywh."""
    return [
        {"image_id": image_id, "category_id": int(label) + 1, "bbox": xyxy_to_xywh(box), "score": float(score)}
        for box, score, label in zip(boxes, scores, labels)
    ]


def labeler_predictions(records, raw, threshold, nms_iou):
    """Convert the detector's output to COCO result dicts. Image ids follow the order of `records`."""
    predictions = []
    for image_id, record in enumerate(records, start=1):
        predictions.extend(coco_results(image_id, *select_detections(raw[record["file_name"]], threshold, nms_iou)))
    return predictions


def rfdetr_predictions(model, records, image_dir, threshold=0.01):
    predictions = []
    for image_id, record in enumerate(records, start=1):
        image = Image.open(image_dir / record["file_name"]).convert("RGB")
        detections = model.predict(image, threshold=threshold)
        image.close()
        predictions.extend(coco_results(image_id, detections.xyxy, detections.confidence, detections.class_id))
    return predictions


def coco_map(ground_truth_path, predictions, image_ids):
    """COCO box mAP@[.50:.95] and mAP@.50 using faster-coco-eval, one of RF-DETR's COCO evaluator backends."""
    ground_truth = COCO(str(ground_truth_path))
    evaluator = COCOeval(ground_truth, iouType="bbox")
    evaluator.cocoDt = ground_truth.loadRes(predictions)
    evaluator.params.imgIds = image_ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {"map50_95": float(evaluator.stats[0]), "map50": float(evaluator.stats[1])}


def stage_dataset(dataset_dir, splits):
    """Lay out an RF-DETR COCO dataset. `splits` maps RF-DETR split name to (coco dict, source image dir).

    Images are symlinked from the Hugging Face snapshot rather than copied.
    """
    for split_name, (coco, source_dir) in splits.items():
        split_dir = dataset_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        for image in coco["images"]:
            os.symlink(source_dir / image["file_name"], split_dir / image["file_name"])
        (split_dir / "_annotations.coco.json").write_text(json.dumps(coco))
    return dataset_dir


def train_rfdetr(p, dataset_dir, output_dir):
    model = RFDETRNano()
    model.train(
        dataset_dir=str(dataset_dir),
        output_dir=str(output_dir),
        epochs=p["epochs"],
        batch_size=p["batch_size"],
        grad_accum_steps=1,
        lr=p["learning_rate"],
        seed=p["seed"],
        class_names=p["class_names"],
        tensorboard=False,
        run_test=False,
    )
    checkpoint = output_dir / "checkpoint_best_total.pth"
    if not checkpoint.exists():
        raise FileNotFoundError(f"RF-DETR did not write {checkpoint}")
    return checkpoint


def log_to_air_run(run_id, p, metrics, artifact_paths):
    """Log metrics and artifacts to the AIR-created MLflow run."""
    flat = {
        "labeler_threshold": metrics["labeler_threshold"],
        "labeler_test_map50_95": metrics["labeler_test"]["map50_95"],
        "labeler_test_map50": metrics["labeler_test"]["map50"],
        "labeler_validation_f1_50": metrics["labeler_threshold_sweep"][str(metrics["labeler_threshold"])]["f1"],
        "pseudo_label_count": metrics["pseudo_label_count"],
        "rfdetr_test_map50_95": metrics["rfdetr_test"]["map50_95"],
        "rfdetr_test_map50": metrics["rfdetr_test"]["map50"],
        "duration_seconds": metrics["duration_seconds"],
    }
    with mlflow.start_run(run_id=run_id):
        mlflow.log_params({key: str(value) for key, value in p.items()})
        mlflow.log_metrics(flat)
        for path in artifact_paths:
            mlflow.log_artifact(str(path))


def main():
    p = load_parameters()
    run_id = os.environ["MLFLOW_RUN_ID"]
    started = time.perf_counter()
    device = torch.device("cuda")
    torch.manual_seed(p["seed"])
    class_names = p["class_names"]

    output_dir = Path(p["output_root"]) / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(p["data_root"]) / run_id
    scratch.mkdir(parents=True, exist_ok=True)

    dataset_root = Path(
        snapshot_download(
            repo_id=p["dataset_repo"],
            repo_type="dataset",
            revision=p["dataset_revision"],
            allow_patterns=[f"{split}/*" for split in HF_SPLITS],
            local_dir=str(scratch / "hf_dataset"),
        )
    )
    splits = {split: read_split(dataset_root, split) for split in HF_SPLITS}
    image_dirs = {split: dataset_root / split for split in HF_SPLITS}

    # Human labels are used only for validation and test. The validation labels feed the F1 sweep and RF-DETR's
    # checkpoint selection; the test labels are used only for the reported mAP.
    validation_coco = coco_ground_truth(splits["validation"], class_names)
    test_ground_truth_path = scratch / "gt_test.json"
    test_ground_truth_path.write_text(json.dumps(coco_ground_truth(splits["test"], class_names)))
    test_image_ids = list(range(1, len(splits["test"]) + 1))

    # Run the auto-labeler once per split, then select the threshold on validation only.
    processor = Owlv2Processor.from_pretrained(p["detector_model"], revision=p["detector_revision"])
    detector = (
        Owlv2ForObjectDetection.from_pretrained(p["detector_model"], revision=p["detector_revision"])
        .to(device)
        .eval()
    )
    raw = {
        split: run_labeler(splits[split], image_dirs[split], p, detector, processor, device)
        for split in ("validation", "test", "train")
    }
    threshold_sweep = {}
    for threshold in p["threshold_grid"]:
        threshold_sweep[str(threshold)] = detection_metrics(
            splits["validation"], raw["validation"], threshold, p["nms_iou"]
        )
    best_threshold = max(p["threshold_grid"], key=lambda value: threshold_sweep[str(value)]["f1"])
    print(f"Validation sweep: {threshold_sweep}\nSelected threshold: {best_threshold}", flush=True)

    labeler_test_predictions = labeler_predictions(splits["test"], raw["test"], best_threshold, p["nms_iou"])
    labeler_test = coco_map(test_ground_truth_path, labeler_test_predictions, test_image_ids)

    # Build the training annotations independently of the human train labels.
    pseudo_records, pseudo_scores = [], []
    for record in splits["train"]:
        boxes, scores, labels = select_detections(raw["train"][record["file_name"]], best_threshold, p["nms_iou"])
        pseudo_records.append(
            {
                "file_name": record["file_name"],
                "width": record["width"],
                "height": record["height"],
                "boxes": [xyxy_to_xywh(box) for box in boxes],
                "categories": [int(label) + 1 for label in labels],
            }
        )
        pseudo_scores.extend(float(score) for score in scores)
    training_coco = coco_ground_truth(pseudo_records, class_names)
    pseudo_label_count = len(training_coco["annotations"])
    pseudo_coco = {
        **training_coco,
        "annotations": [
            {**annotation, "score": score}
            for annotation, score in zip(training_coco["annotations"], pseudo_scores)
        ],
    }
    pseudo_path = output_dir / "pseudo_labels_train.json"
    pseudo_path.write_text(json.dumps(pseudo_coco, indent=2) + "\n")

    # RF-DETR uses the validation labels for best-checkpoint selection only.
    dataset_dir = stage_dataset(
        scratch / "rfdetr",
        {
            "train": (training_coco, image_dirs["train"]),
            "valid": (validation_coco, image_dirs["validation"]),
        },
    )
    training_dir = scratch / "runs"
    checkpoint = train_rfdetr(p, dataset_dir, training_dir)
    model = RFDETR.from_checkpoint(checkpoint)
    test_predictions = rfdetr_predictions(model, splits["test"], image_dirs["test"])
    rfdetr_test = coco_map(test_ground_truth_path, test_predictions, test_image_ids)
    checkpoint_path = output_dir / "rfdetr_best.pth"
    shutil.copy2(checkpoint, checkpoint_path)

    metrics = {
        "labeler_model": p["detector_model"],
        "labeler_threshold": best_threshold,
        "labeler_threshold_sweep": threshold_sweep,
        "labeler_test": labeler_test,
        "pseudo_label_count": pseudo_label_count,
        "pseudo_label_images": len(splits["train"]),
        "rfdetr_model": "RFDETRNano",
        "rfdetr_test": rfdetr_test,
        "duration_seconds": time.perf_counter() - started,
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Metrics: {json.dumps(metrics, indent=2)}\nArtifacts: {output_dir}", flush=True)

    # RF-DETR writes per-epoch loss and validation mAP to scratch space, which is gone after the run.
    log_to_air_run(run_id, p, metrics, [metrics_path, pseudo_path, checkpoint_path, training_dir / "metrics.csv"])


if __name__ == "__main__":
    main()
