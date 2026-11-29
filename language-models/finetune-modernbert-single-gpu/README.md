# ModernBERT fine-tuning on AG News (single GPU)

This recipe fine-tunes `answerdotai/ModernBERT-base` into a 4-way AG News topic classifier on a single A10 GPU. The Hugging Face Trainer streams training loss and per-epoch eval metrics to the AIR MLflow run; the recipe then logs the final metrics and registers the model as a `text-classification` pipeline to Unity Catalog.

## Before you run

Set `parameters.uc_catalog` / `parameters.uc_schema` to a Unity Catalog location you can write to. If the schema doesn't exist, the recipe creates it, which needs `USE CATALOG` and `CREATE SCHEMA` on the catalog. If it already exists, as `main.default` usually does, you need `USE CATALOG`, `USE SCHEMA` and `CREATE MODEL` on it. Each run registers a new version of `<uc_catalog>.<uc_schema>.<registered_model_name>` (default `main.default.modernbert_agnews`). Both the model and dataset are public, so no Hugging Face token is needed.

## Run

```bash
databricks air run -f workload.yaml --watch
```

## Results

A new model version is registered in Unity Catalog, and the loss/eval curves plus final metrics are logged to the AIR MLflow run.
