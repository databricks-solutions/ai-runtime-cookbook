#!/usr/bin/env python3
"""Fine-tune an embedding model on FiQA and compare test retrieval quality with the pretrained model."""

import csv
import json
import os
import random
import tempfile
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
import yaml
from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    mine_hard_negatives,
    util,
)
from sentence_transformers.base.sampler import BatchSamplers
from sentence_transformers.losses import CachedMultipleNegativesRankingLoss

# Text-only EmbeddingGemma 2 loads 270M of its 740M parameters; the vision and audio encoders are not needed here.
TEXT_ONLY_CONFIG = {"vision_config": None, "audio_config": None}
# Query prefix from the EmbeddingGemma 2 model card. Documents use "title: none" when a title is missing.
QUERY_TEMPLATE = "task: search result | query: {text}"
DOCUMENT_TEMPLATE = "title: {title} | text: {text}"
RECALL_K = 100
NDCG_K = 10
SPLITS = ("train", "dev", "test")


def load_qrels(repo_name, split):
    """Returns {query_id: set(corpus_id)}. The pinned qrels list only relevant pairs."""
    path = hf_hub_download(repo_name, f"{split}.tsv", repo_type="dataset")
    qrels = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            qrels.setdefault(row["query-id"], set()).add(row["corpus-id"])
    return qrels


def encode(model, texts, batch_size):
    return model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)


def top_candidates(query_emb, corpus_emb, k):
    """Exact cosine search over the whole corpus on the GPU."""
    hits = util.semantic_search(
        torch.from_numpy(query_emb).to("cuda"), torch.from_numpy(corpus_emb).to("cuda"), top_k=k
    )
    return np.array([[hit["corpus_id"] for hit in query_hits] for query_hits in hits])


def mean_and_standard_error(values):
    """Standard error of the mean over queries, so metric differences can be compared to it."""
    return float(np.mean(values)), float(np.std(values, ddof=1) / np.sqrt(len(values)))


def paired_standard_error(values_a, values_b):
    """Standard error of the mean per-query difference of two systems on the same queries."""
    differences = np.asarray(values_a) - np.asarray(values_b)
    return float(np.std(differences, ddof=1) / np.sqrt(len(differences)))


def evaluate_rankings(ranked_ids, query_ids, qrels):
    """Each ranked list holds corpus IDs in rank order.

    Returns the mean nDCG@10 and Recall@100, each with its standard error over queries,
    plus the raw per-query values for paired comparisons between systems.
    """
    # Per-query values feed the paired standard errors. InformationRetrievalEvaluator returns only means.
    ndcg, recall = [], []
    for query_id, ranked in zip(query_ids, ranked_ids):
        relevant = qrels[query_id]
        dcg = sum(
            1.0 / np.log2(rank + 2)
            for rank, doc_id in enumerate(ranked[:NDCG_K])
            if doc_id in relevant
        )
        ideal = sum(1.0 / np.log2(rank + 2) for rank in range(min(NDCG_K, len(relevant))))
        ndcg.append(dcg / ideal)
        recall.append(sum(doc_id in relevant for doc_id in ranked[:RECALL_K]) / len(relevant))
    ndcg_mean, ndcg_se = mean_and_standard_error(ndcg)
    recall_mean, recall_se = mean_and_standard_error(recall)
    summary = {
        f"ndcg_at_{NDCG_K}": ndcg_mean,
        f"ndcg_at_{NDCG_K}_se": ndcg_se,
        f"recall_at_{RECALL_K}": recall_mean,
        f"recall_at_{RECALL_K}_se": recall_se,
    }
    return summary, {f"ndcg_at_{NDCG_K}": ndcg, f"recall_at_{RECALL_K}": recall}


def score_model(model, corpus_emb, corpus_ids, query_texts, query_ids, qrels, batch_size):
    """Retrieve the top RECALL_K documents for each query from an already encoded corpus, then score them."""
    query_emb = encode(model, query_texts, batch_size)
    candidates = top_candidates(query_emb, corpus_emb, RECALL_K)
    ranked = [corpus_ids[row].tolist() for row in candidates]
    return evaluate_rankings(ranked, query_ids, qrels)


def load_embedder(path, dtype, max_seq_length):
    model = SentenceTransformer(path, device="cuda", model_kwargs={"dtype": dtype}, config_kwargs=TEXT_ONLY_CONFIG)
    model.max_seq_length = max_seq_length
    return model


def log_to_mlflow(params, metrics, artifact_paths):
    """Logs to the AIR run that main() opened."""
    mlflow.log_params(params)
    mlflow.log_metrics(metrics)
    for path in artifact_paths:
        mlflow.log_artifact(str(path), artifact_path="results")


def main():
    with open(os.environ["HYPERPARAMETERS_PATH"]) as handle:
        p = yaml.safe_load(handle)

    # Open the AIR run before the trainer starts. The trainer's MLflow callback then logs into it and does not
    # end it. Popping the variable keeps the callback from starting a second run.
    run_id = os.environ.pop("MLFLOW_RUN_ID")
    mlflow.start_run(run_id=run_id)
    # The callback would log the trainer's arguments as params. MLFLOW_MAX_LOG_PARAMS=0 skips them, so the
    # parameters the recipe logs at the end are the ones recorded.
    os.environ["MLFLOW_MAX_LOG_PARAMS"] = "0"

    # AIR passes values such as 2e-5 as strings, so the learning rate is cast explicitly.
    embedder_lr = float(p["embedder_learning_rate"])
    if not torch.cuda.is_available():
        raise RuntimeError("This recipe requires a CUDA GPU")

    random.seed(p["seed"])
    np.random.seed(p["seed"])
    torch.manual_seed(p["seed"])
    started = time.perf_counter()
    timings = {}

    # Load the corpus, the queries, and the relevance labels for each split.
    corpus = load_dataset(p["dataset_name"], "corpus", split="corpus")
    queries = load_dataset(p["dataset_name"], "queries", split="queries")
    corpus_ids = np.array(corpus["_id"])
    embedder_docs = [
        DOCUMENT_TEMPLATE.format(title=(title.strip() or "none"), text=text.strip())
        for title, text in zip(corpus["title"], corpus["text"])
    ]
    doc_index = {doc_id: i for i, doc_id in enumerate(corpus["_id"])}
    query_text = dict(zip(queries["_id"], queries["text"]))
    qrels = {split: load_qrels(p["qrels_dataset_name"], split) for split in SPLITS}

    train_ids = sorted(qrels["train"])
    dev_ids = sorted(qrels["dev"])
    test_ids = sorted(qrels["test"])
    dev_queries = [QUERY_TEMPLATE.format(text=query_text[q].strip()) for q in dev_ids]
    test_queries = [QUERY_TEMPLATE.format(text=query_text[q].strip()) for q in test_ids]
    print(
        f"Corpus: {len(embedder_docs)} documents. Queries: train {len(train_ids)}, "
        f"dev {len(dev_ids)}, test {len(test_ids)}.",
        flush=True,
    )

    output_dir = Path(p["output_root"]) / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="finetune_"))

    # Stage 1: baseline retrieval with the pretrained embedder. The corpus is encoded once and reused for dev and test.
    stage_start = time.perf_counter()
    base = load_embedder(p["embedder_model"], torch.bfloat16, p["max_seq_length"])
    base_corpus = encode(base, embedder_docs, p["embed_batch_size"])
    base_dev, _ = score_model(base, base_corpus, corpus_ids, dev_queries, dev_ids, qrels["dev"], p["embed_batch_size"])
    base_test, base_test_queries = score_model(
        base, base_corpus, corpus_ids, test_queries, test_ids, qrels["test"], p["embed_batch_size"]
    )
    print(f"Base embedder dev: {base_dev}\nBase embedder test: {base_test}", flush=True)

    # Stage 2: mine hard negatives for training queries with the pretrained embedder.
    train_pairs = [(q, doc) for q in train_ids for doc in sorted(qrels["train"][q])]
    mining_dataset = Dataset.from_dict({
        "anchor": [QUERY_TEMPLATE.format(text=query_text[q].strip()) for q, _ in train_pairs],
        "positive": [embedder_docs[doc_index[doc]] for _, doc in train_pairs],
    })
    triplets = mine_hard_negatives(
        mining_dataset,
        base,
        anchor_column_name="anchor",
        positive_column_name="positive",
        corpus=embedder_docs,
        range_min=p["negative_range_min"],
        range_max=p["negative_range_max"],
        num_negatives=p["negatives_per_positive"],
        sampling_strategy="random",
        output_format="triplet",
        batch_size=p["embed_batch_size"],
        use_faiss=False,
        verbose=False,
    )
    timings["baseline_and_mining_seconds"] = time.perf_counter() - stage_start
    print(f"Mined {len(triplets)} (query, positive, hard negative) triplets.", flush=True)

    # Stage 3: fine-tune the bi-encoder. The cached loss gives a large in-batch negative pool without holding every activation.
    stage_start = time.perf_counter()
    trainee = load_embedder(p["embedder_model"], torch.float32, p["max_seq_length"])
    embedder_args = SentenceTransformerTrainingArguments(
        output_dir=str(scratch / "embedder"),
        num_train_epochs=p["embedder_epochs"],
        per_device_train_batch_size=p["embedder_train_batch_size"],
        learning_rate=embedder_lr,
        warmup_ratio=0.1,
        bf16=True,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        logging_steps=20,
        save_strategy="no",
        report_to="mlflow",
        seed=p["seed"],
    )
    embedder_trainer = SentenceTransformerTrainer(
        model=trainee,
        args=embedder_args,
        train_dataset=triplets,
        loss=CachedMultipleNegativesRankingLoss(trainee, mini_batch_size=p["mini_batch_size"]),
    )
    embedder_trainer.train()
    embedder_dir = output_dir / "embedder"
    trainee.save(str(embedder_dir))
    timings["embedder_training_seconds"] = time.perf_counter() - stage_start

    # Reload the saved model so the evaluated weights are the ones written to the volume.
    stage_start = time.perf_counter()
    tuned = load_embedder(str(embedder_dir), torch.bfloat16, p["max_seq_length"])
    tuned_corpus = encode(tuned, embedder_docs, p["embed_batch_size"])
    tuned_dev, _ = score_model(tuned, tuned_corpus, corpus_ids, dev_queries, dev_ids, qrels["dev"], p["embed_batch_size"])
    tuned_test, tuned_test_queries = score_model(
        tuned, tuned_corpus, corpus_ids, test_queries, test_ids, qrels["test"], p["embed_batch_size"]
    )
    print(f"Fine-tuned embedder dev: {tuned_dev}\nFine-tuned embedder test: {tuned_test}", flush=True)
    timings["tuned_embedder_eval_seconds"] = time.perf_counter() - stage_start

    results = {
        "test": {"base_embedder": base_test, "fine_tuned_embedder": tuned_test},
        "dev": {"base_embedder": base_dev, "fine_tuned_embedder": tuned_dev},
    }
    # Both models score the same test queries, so the paired standard error of the
    # per-query difference is the right uncertainty for the improvement claim.
    results["paired_standard_errors"] = {
        "fine_tuned_minus_base": {
            f"ndcg_at_{NDCG_K}_se": paired_standard_error(
                tuned_test_queries[f"ndcg_at_{NDCG_K}"], base_test_queries[f"ndcg_at_{NDCG_K}"]
            ),
            f"recall_at_{RECALL_K}_se": paired_standard_error(
                tuned_test_queries[f"recall_at_{RECALL_K}"], base_test_queries[f"recall_at_{RECALL_K}"]
            ),
        },
    }
    counts = {
        "corpus_documents": len(embedder_docs),
        "train_queries": len(train_ids),
        "dev_queries": len(dev_ids),
        "test_queries": len(test_ids),
        "mined_triplets": len(triplets),
    }
    metrics = {**counts, **timings, "total_seconds": time.perf_counter() - started, "results": results}
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    parameters = {**p, "embedder_learning_rate": embedder_lr}
    (output_dir / "parameters.json").write_text(json.dumps(parameters, indent=2) + "\n")

    # MLflow metric names cannot contain "@", so the metric keys use "at".
    flat_metrics = {}
    for split in ("dev", "test"):
        for system, scores in results[split].items():
            for key, value in scores.items():
                flat_metrics[f"{split}_{system}_{key}"] = value
    for comparison, se_scores in results["paired_standard_errors"].items():
        for key, value in se_scores.items():
            flat_metrics[f"test_{comparison}_{key}"] = value
    flat_metrics.update(timings)
    flat_metrics.update({"total_seconds": metrics["total_seconds"], **counts})
    log_params = {key: (json.dumps(value) if isinstance(value, list) else str(value)) for key, value in parameters.items()}
    log_to_mlflow(log_params, flat_metrics, [output_dir / "metrics.json", output_dir / "parameters.json"])
    mlflow.end_run()

    print(json.dumps(results, indent=2), flush=True)
    print(f"Saved models and metrics under {output_dir}", flush=True)


if __name__ == "__main__":
    main()
