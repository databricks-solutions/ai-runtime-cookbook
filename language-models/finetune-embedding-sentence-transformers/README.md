# Fine-tune an embedding model for retrieval

This recipe fine-tunes [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) with Sentence Transformers 6 on the FiQA financial question-answering benchmark from [BEIR](https://huggingface.co/datasets/BeIR/fiqa). It compares the base and fine-tuned embedders on held-out test queries with nDCG@10 and Recall@100, on one A10 GPU. The cookbook's [text-embeddings-qwen3-search](../text-embeddings-qwen3-search/) recipe covers inference-only embeddings; this recipe covers the fine-tuning side.

The embedder is a bi-encoder: it encodes each question and each document separately, so the whole corpus can be encoded once and searched with vector similarity.

## Before you run

The recipe uses only public models and datasets, so it does not need a Hugging Face token. Check licenses before you reuse the results:

- EmbeddingGemma 2's model card lists Apache 2.0. Its license link points to Google's Gemma 4 license terms, so read those terms before you reuse the model.
- The BEIR FiQA dataset and its relevance labels are CC BY-SA 4.0. This license requires attribution and share-alike terms. It is not a permissive license.

The run writes to `/Volumes/main/default/air_examples/finetune-embedding-sentence-transformers`. That volume must exist and be writable. To write to another volume, override `output_root`:

```bash
databricks air run -f workload.yaml --override parameters.output_root=/Volumes/<catalog>/<schema>/<volume>/<dir> --watch
```

## Run

From this recipe directory:

```bash
databricks air run -f workload.yaml --watch
```

The validated run took about 32 minutes in the container on one A10. Each stage is logged to the job output, so you can see progress before the run finishes.

## Results

Each run saves its files in `<output_root>/<MLFLOW_RUN_ID>/`:

| Path | What it contains |
| --- | --- |
| `embedder/` | The fine-tuned Sentence Transformers embedder. |
| `metrics.json` | Dataset counts, stage timings, and dev and test metrics with standard errors for each system. It also includes the paired standard error of the fine-tuning comparison. |
| `parameters.json` | The settings used for the run. |

To load the saved embedder in a new process and encode one query and one document, run these lines:

```python
from pathlib import Path

from sentence_transformers import SentenceTransformer

output_dir = Path("<output_root>/<MLFLOW_RUN_ID>")
embedder = SentenceTransformer(
    str(output_dir / "embedder"),
    config_kwargs={"vision_config": None, "audio_config": None},
)
embedder.max_seq_length = 256  # the length the recipe trains and evaluates with

question = "How do I hedge against inflation?"
document_title = "Inflation-linked bonds"
document_text = "Treasury Inflation-Protected Securities adjust their principal with inflation."
# The prompts the embedder was fine-tuned with. Documents use "title: none" when they have no title.
query_embedding = embedder.encode("task: search result | query: " + question)
document_embedding = embedder.encode("title: " + document_title + " | text: " + document_text)
```

Results from the validated run (one A10, 57,638 documents, 648 test queries). Standard errors are over test queries:

| System | Test nDCG@10 | Test Recall@100 |
| --- | ---: | ---: |
| Base embedder | 0.313 ± 0.013 | 0.646 ± 0.015 |
| Fine-tuned embedder | 0.423 ± 0.014 | 0.748 ± 0.014 |

Fine-tuning improves test nDCG@10 by about 11 points, about eleven times the paired standard error of the difference over the same test queries (0.010). Test Recall@100 improves by about 10 points, against a paired standard error of 0.012. The training set has 5,500 queries and 14,165 mined (query, positive, hard negative) triplets. The hard negatives are sampled from ranks 10 to 50 of the base embedder.

The model and dataset revisions used were `google/embeddinggemma-2` at `f9972ac22e696a105c482202646979e33e4b5a1e`, `BeIR/fiqa` at `979c07a7cb5ccc6ca009792241fa1250b98055dd`, and `BeIR/fiqa-qrels` at `252958f2d646e22cab6d0c72dd3f0d5de6d0655a`. Recording these revisions is optional provenance and is not needed to run the recipe.

The AIR MLflow run stores the parameters, the metrics, and the two JSON files under `results/`. `metrics.json` and the MLflow run use the same metric names: test metrics are named `test_<system>_ndcg_at_10` and `test_<system>_recall_at_100`, with matching `_se` keys for the standard errors. The paired standard errors of the fine-tuning difference are `test_fine_tuned_minus_base_*_se`.
