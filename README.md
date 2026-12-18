# PinPoint Dataset

Code + dataset for the CVPR 2026 paper ["PinPoint: Evaluation of Composed Image Retrieval with Explicit Negatives, Multi-Image Queries, and Paraphrase Testing"](https://arxiv.org/abs/2603.04598)

![image](image.png)

## Dataset Update (December 2026): v2.0

We found and fixed errors in the released ground truth (thanks to the reports in
[#2](https://github.com/pinterest/pinpoint-dataset/issues/2) and
[#3](https://github.com/pinterest/pinpoint-dataset/issues/3)). **Numbers computed on earlier
versions of `pinpoint_licensed.parquet` are not comparable with numbers on v2.0.** Every row of the
baseline table below has been rerun on v2.0.

What was wrong:

1. **Multi-image queries had copied labels.** In every release so far, 812 of the 895 multi-image
   queries carried the positive and negative candidates of an unrelated single-image query that
   shares the first reference image (for example, a pinstripe power-suit query labeled with the
   answers to "show a chair inspired by this look"). There is no correct annotation to restore, so
   these queries are removed.
2. **Some intents had copied labels.** We visually reviewed every case where queries with different
   intents or different reference images share an identical positive set. 59 more queries carried
   another intent's labels: for example, "make the shirt a vivid cobalt blue" was labeled with the
   green shirts of the neighboring "change the shirt to green" query, with the cobalt shirt listed as
   a negative. These are removed. Shared label sets that fit both queries (for example, two photos of
   the same brick facade with the same instruction) are kept. Every reviewed query and decision is in
   [`data_changes/label_audit.csv`](data_changes/label_audit.csv).
3. **The February 2026 signature update corrupted reference images and labels.** Commit `5fc977b`
   replaced the reference image of 3,410 queries (754 of them with one banquet-hall photo), changed
   the positive set of 2,823 queries, split paraphrases of the same query across different reference
   images, and introduced duplicate entries in the candidate lists. Every original reference image and
   label was already part of the released corpus, so v2.0 restores them without adding images.
4. **251 images were listed as both positive and negative for the same query.** These conflicting
   judgments are removed from both lists.

How v2.0 is produced and checked:

- `pinpoint_licensed.parquet` is not hand-edited. `python build_dataset.py` rebuilds it from the two
  earlier releases in git history and the label audit, and `python build_dataset.py --check` verifies
  that the committed file matches a fresh rebuild.
- [`data_changes/v2_changes.csv`](data_changes/v2_changes.csv) records, for each of the 7,635 queries of
  the previous release, whether it was kept or removed and why, and whether its reference image,
  positives or negatives changed.
- `python validate_dataset.py` checks the invariants that the earlier releases violated: every image is
  in the corpus, no duplicate or conflicting judgments, consistent multi-image fields, no reference
  image among its own positives, and no label set shared across intents without a recorded review.
- CI runs both checks and regenerates `metrics.csv` from `standardized_results/` on every push.

| Version | Where | Queries | Notes |
|---|---|---|---|
| v2.0 | tag `v2.0` | 6,764 | This release. `pinpoint_licensed.parquet` sha256 `c0f7bfd9…82ba` |
| Previous public file | commit `059d6e4` | 7,635 | Contains problems 1–4 |
| Initial release | commit `1dd9d69` (`pinpoint_metadata.parquet`) | 7,846 | Used for Table 3 of the paper; contains problems 1, 2 and 4 |

The numbers in Table 3 of the paper were computed on the initial release and are superseded by the
table below.

## Dataset Statistics

| Statistic | Value |
|-----------|-------|
| Total Queries | 6,764 |
| Corpus Images | 109,600 |
| Relevance Judgments | 269K |
| Query Types (`query_category`) | 6 |
| Interest Categories (`l1_interest`) | 23 |
| Avg. Positive Answers per Query | 8.8 |
| Paraphrase Groups (queries sharing reference images) | 1,132 |
| Instruction Paraphrases per Intent | 6 |
| Multi-Image Queries | 1.2% |

**What makes PinPoint unique:**
- **Multiple Correct Answers**: Unlike single-answer benchmarks, each query has ~8.8 relevant results on average
- **Explicit Hard Negatives**: Each query includes challenging negatives that models commonly confuse with positives
- **Paraphrase Robustness**: 6 instruction variants per intent to measure linguistic sensitivity (for the text-conditioned baselines below, precision@10 varies by 0.17–0.21 on average across the paraphrases of a query)
- **Multi-Image Queries**: 78 queries use two reference images for complex composition; after the December 2026 fixes this is too few for reliable multi-image conclusions
- **Demographic Metadata**: A skin-tone bucket for fairness analysis, available for 47% of queries (3,180; the rest are `UNKNOWN`)

## Quick Start: Load and Explore the Data

```python
import pandas as pd

# Load the dataset
df = pd.read_parquet("pinpoint_licensed.parquet")

# View a sample query
sample = df.iloc[0]
print(f"Query ID: {sample['query_id']}")
print(f"Instruction: {sample['instruction']}")
print(f"Query Image: {sample['query_image_signature']}")
print(f"Positive candidates: {sample['positive_candidates'][:3]}...")  # First 3
print(f"Negative candidates: {sample['negative_candidates'][:3]}...")  # First 3
```

## Viewing Images

Images are hosted on Pinterest CDN. To view any image signature:

```python
def signature_to_url(signature):
    """Convert a Pinterest signature to a viewable image URL."""
    return f"https://i.pinimg.com/736x/{signature[:2]}/{signature[2:4]}/{signature[4:6]}/{signature}.jpg"

# Example
sig = "afd9ded10f1efd368cd8294da0bb34ce"
url = signature_to_url(sig)
# https://i.pinimg.com/736x/af/d9/de/afd9ded10f1efd368cd8294da0bb34ce.jpg
```

---

## Evaluate Your Model

### Step 1: Generate Results in the Required Format

Your results file must be a JSON file with this structure:

```json
{
    "00001": {
        "retrieved_items": ["signature1", "signature2", "signature3", ...]
    },
    "00002": {
        "retrieved_items": ["signature_a", "signature_b", "signature_c", ...]
    }
}
```

**Format requirements:**
- Keys are query IDs (5-digit strings: `"00001"`, `"00042"`, etc.)
- `retrieved_items`: ranked list of image signatures (best match first)
- Image signatures must match those in `index_signatures.txt`
- Include up to 50 items per query for full metric calculation
- Include every query. A query your model cannot answer should have an empty `retrieved_items`
  list, which scores 0. `evaluate.py` rejects files with missing queries (dropping hard queries would
  inflate the averages) or with the same item retrieved twice (which would inflate precision), unless
  you pass `--allow_missing` or `--allow_duplicates`

See `standardized_results/` for example files.

### Step 2: Run Evaluation

```bash
# Install minimal dependencies
pip install -r requirements-eval.txt

# Evaluate your results
python evaluate.py --results your_results.json --output your_metrics.csv
```

Or compare multiple methods at once:

```bash
python evaluate.py --results_dir ./my_results/ --output comparison.csv
```

### Step 3: Report uncertainty

The output includes 95% bootstrap confidence intervals (`*_ci_low`, `*_ci_high`) for precision@1,
precision@10, mAP@10, NegRecall@10 and mAP@10 (no neg). Queries are not independent (each intent has
about six paraphrases on the same reference images), so the bootstrap resamples the 1,132 paraphrase
groups rather than individual queries. To check whether one method beats another, use the paired
comparison, which bootstraps the per-query differences:

```bash
python evaluate.py --compare baseline_results.json your_results.json
```

It prints B − A with a 95% interval and a two-sided p-value for each headline metric. The output
also records the sha256 of the ground-truth file, so every row of a metrics file says which data it
was computed on.

---

## Rerank Your Results with a VLM

The paper proposes a training-free reranking method that uses an off-the-shelf Vision-Language Model (VLM) to rescore retrieval candidates. For each candidate, the VLM is asked whether it is a precise match for the query image + instruction, and the logit probabilities of the "True" / "False" tokens are used to compute a relevance score:

```
score = P(True) / (P(True) + P(False))
```

Candidates are then sorted by this score; ties keep their retrieval order. For multi-image queries, both reference images are sent to the VLM. On the BGE-VL MLLM S1 baseline, reranking the top 50 with Qwen2.5-VL-7B-Instruct raises mAP@10 from 0.276 to 0.360 (paired 95% CI of the gain: +0.072 to +0.097; see the baseline table below); for v2.0 we have not rerun it on other retrieval methods.

### Prerequisites

You need a VLM that exposes an **OpenAI-compatible chat completions API with `logprobs` support**. Any of these will work:

| Serving framework | Example command |
|---|---|
| [vLLM](https://github.com/vllm-project/vllm) | `vllm serve Qwen/Qwen2.5-VL-7B-Instruct` |
| [SGLang](https://github.com/sgl-project/sglang) | `python -m sglang.launch_server --model Qwen/Qwen2.5-VL-7B-Instruct` |
| [Ollama](https://ollama.com/) | `ollama serve` (after `ollama pull qwen2.5-vl:7b`) |

The default and recommended model is **Qwen2.5-VL-7B-Instruct** (requires ~16 GB VRAM). Other VLMs that support logprobs in their API will also work.

### Step 1: Start your VLM server

```bash
# Example with vLLM (adjust for your setup)
pip install vllm
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --port 8000
```

Verify the server is running:

```bash
curl http://localhost:8000/v1/models
```

### Step 2: Run the reranker

```bash
pip install -r requirements-eval.txt  # pandas, numpy, tqdm, requests

python rerank.py \
    --results your_results.json \
    --output your_reranked_results.json \
    --api_base http://localhost:8000/v1 \
    --model Qwen/Qwen2.5-VL-7B-Instruct \
    --top_n 20
```

| Flag | Description | Default |
|------|-------------|---------|
| `--results` | Your input results JSON file (required) | — |
| `--output` | Output path for reranked results (required) | — |
| `--ground_truth` | Path to the PinPoint parquet file | `pinpoint_licensed.parquet` |
| `--api_base` | Base URL of your OpenAI-compatible API | `http://localhost:8000/v1` |
| `--model` | Model name to send to the API | `Qwen/Qwen2.5-VL-7B-Instruct` |
| `--top_n` | How many top candidates to rerank per query | `20` |
| `--timeout` | API request timeout in seconds | `30` |
| `--num_workers` | Number of queries scored concurrently | `1` |
| `--scores_output` | Optional path to save every candidate's VLM score | — |

The script reports how many VLM calls failed (timeouts, HTTP errors, images the server could not
fetch). Failed candidates are ranked last, so check that this count is zero or explained before
reporting numbers. `--scores_output` saves the raw score of every candidate, which lets others audit a
reranked file without rerunning the VLM.

The output file is in the **exact same JSON format** as the input, so you can evaluate it directly:

```bash
python evaluate.py --results your_reranked_results.json --output reranked_metrics.csv
```

### Using a custom VLM backend

If your VLM is not served behind an OpenAI-compatible API, you can subclass `VLMClient` in `rerank.py` and implement a single method:

```python
from rerank import VLMClient, build_messages, compute_relevance_score

class MyClient(VLMClient):
    def score_candidate(self, messages):
        # `messages` is a list of chat messages (OpenAI format) containing
        # the system prompt, reference image, candidate image, and instructions.
        #
        # Call your VLM however you like. You need to return the logit-based
        # relevance score, or None on failure.
        #
        # The key requirement: generate exactly 1 token with logprobs enabled,
        # then extract the "True" and "False" log-probabilities and call:
        return compute_relevance_score(top_logprobs)
```

Then use it programmatically:

```python
from rerank import rerank_results
import pandas as pd, json

client = MyClient(...)
results = json.load(open("your_results.json"))
gt_df = pd.read_parquet("pinpoint_licensed.parquet")

reranked = rerank_results(client, results, gt_df, top_n=20)
json.dump(reranked, open("reranked_results.json", "w"), indent=2)
```

---

## Baseline Results

Results on PinPoint v2.0 (6,764 queries, sorted by mAP@10). The interval is the 95% cluster
bootstrap over paraphrase groups (`evaluate.py`, 1,000 resamples, seed 0).

| Model | Precision@1 | Precision@10 | mAP@10 (95% CI) | NegRecall@10 | mAP@10 (no neg) | ling_sens_range |
|-------|-------------|--------------|-----------------|--------------|-----------------|-----------------|
| BGE-VL MLLM S1 + Qwen2.5-VL-7B rerank | 0.537 | 0.310 | 0.360 (0.345–0.377) | 0.054 | 0.369 | 0.196 |
| BGE-VL MLLM S1 | 0.435 | 0.257 | 0.276 (0.262–0.290) | 0.089 | 0.295 | 0.177 |
| BGE-VL MLLM S2 | 0.370 | 0.255 | 0.255 (0.242–0.269) | 0.167 | 0.307 | 0.166 |
| BGE-VL CLIP Large | 0.322 | 0.212 | 0.215 (0.202–0.229) | 0.122 | 0.239 | 0.210 |
| MetaCLIP2 (combined) | 0.116 | 0.186 | 0.156 (0.146–0.167) | 0.201 | 0.234 | 0.192 |
| MetaCLIP2 (text only) | 0.165 | 0.109 | 0.108 (0.098–0.117) | 0.066 | 0.119 | 0.199 |
| MetaCLIP2 (image only) | 0.000 | 0.114 | 0.079 (0.072–0.087) | 0.356 | 0.151 | 0.000 |

**Key insight:** NegRecall@10 measures how often models retrieve explicit negatives. Higher mAP@10 (no neg) vs mAP@10 indicates sensitivity to hard negatives.

Overlapping intervals do not settle a comparison; use the paired test. For example,
`python evaluate.py --compare <S2 results> <S1 results>` shows that S1 beats S2 on mAP@10
(+0.021, 95% CI +0.013 to +0.029) but not on precision@10 (+0.001, CI −0.004 to +0.007, p = 0.66),
and that S2 is better once negatives are removed (mAP@10 no neg −0.012, CI −0.020 to −0.004): S1's
lead comes from retrieving fewer hard negatives.

How these numbers were produced (result files are in `standardized_results/`, and `reproduce.sh`
regenerates every row with the code in this repository):

- Every model embeds every image, corpus and query alike, from the `736x` CDN rendition
  (`baselines/download_images.py`), and retrieves the top 50 images from the full corpus with exact
  inner-product search. Two corpus images (`1269714db704dc89eb1fcfe18fbc8c4e`,
  `a5b5625b26942bd4d5cd5513b235bc83`) are no longer served by the CDN and were not indexed; both are
  negatives only.
- MetaCLIP2 rows: `build_faiss_index.py` and `run_retrieval.py` with `ViT-H-14-worldwide-quickgelu`;
  the combined query is 0.8 × text + 0.2 × image. Environment: `baselines/requirements-metaclip2.txt`.
- BGE-VL rows: `baselines/bge_vl.py` with pinned Hugging Face revisions; the MLLM variants run in fp16
  with the composed-image-retrieval task instruction. Environment: `baselines/requirements-bge-vl.txt`.
  On a 200-query check (20 of them multi-image), `baselines/bge_vl.py` returns the same top-50 lists
  as the files in `standardized_results/`.
- For multi-image queries, the BGE-VL query embedding is the mean of the per-image query embeddings
  and the MetaCLIP2 image embedding is the mean of both image embeddings.
- Reranked row: `rerank.py --top_n 50` on the BGE-VL MLLM S1 results, served by vLLM 0.35.0 with
  Qwen2.5-VL-7B-Instruct at a pinned revision (`baselines/requirements-rerank.txt`). All 338,200 VLM
  calls succeeded. The score of every candidate is in
  `standardized_results/rerank_scores_bge_vl_mllm_s1_top50.json.gz`.
- vLLM batching is not bit-deterministic. Reranking 300 random queries a second time changed some
  candidate scores (median difference 3e-10, maximum 0.35) and the top 10 of 262 of the 300 queries,
  but moved mAP@10 by 0.001 and precision@1 by 0.007 on that subset. Expect reruns of the reranked
  row to differ at about this level.
- Check against the earlier table: earlier BGE-VL MLLM rows embedded corpus images from `236x`
  thumbnails and query images from `736x`. With that protocol, on the 3,532 queries whose reference
  images and instruction did not change, all six retrieval baselines agree with the earlier result
  files within 0.001 mAP@10. v2.0 uses `736x` for every model instead. The earlier reranked file does
  not reproduce, and we could not recover its exact setup; on the same 3,532 queries it scores 0.343
  mAP@10 against 0.390 for a rerun.
- The GPT-5 text and MetaCLIP2 SLERP rows of earlier versions of this table were removed: we could not
  rerun them, and their result files covered only 7,566 of the 7,635 queries of the previous release.

## Known Limitations

- **Multi-image queries.** Only 78 multi-image queries (16 reference-image pairs) remain, too few for reliable
  conclusions. Multi-image results computed on earlier releases measured copied labels and should not
  be used.
- **Remaining label errors.** The v2.0 audit reviewed every label set shared across intents or
  reference images. It cannot find missing positives or mislabeled negatives within a single query's
  own lists. Please report errors as GitHub issues; fixes will ship as new tagged versions with an
  entry in `data_changes/`.
- **Queries are not independent.** The roughly six paraphrases of an intent share reference images and
  labels. Treat the 1,132 paraphrase groups, not the 6,764 queries, as the unit of sampling; the
  intervals in `evaluate.py` do so.
- **`ling_sens` is not a standalone score.** It is the range (or standard deviation) of precision@10
  across the paraphrases that share reference images, averaged over the 1,132 paraphrase groups. A model that ignores the instruction
  scores 0 (see the image-only row), so read it together with mAP@10.
- **Images are served by the Pinterest CDN.** Images can disappear (two corpus images already have),
  and results depend on the rendition, so report which one you used (`736x` for the table above).
  `build_faiss_index.py` writes the images it could not load to `failed_images.txt`.
- **Attribution.** We do not own the images in this dataset. We made our best effort to find the
  attribution and license of every image, and `image_attribution.json` is what we have as of now: it
  covers 78,788 of the 109,600 corpus images and does not include the 30,514 images used as references,
  positives or negatives. If you are the owner of an image and want it credited or removed, please open
  an issue.
- **Demographic metadata.** The skin-tone bucket is known for 3,180 queries (47%), which limits
  fairness breakdowns.

---

## Output Metrics

The evaluation script computes:

| Metric | Description |
|--------|-------------|
| Precision@k | Fraction of top-k results that are relevant |
| Recall@k | Fraction of relevant items found in top-k |
| mAP@k | Mean Average Precision at k |
| NegRecall@k | Fraction of hard negatives retrieved in top-k |
| mAP@k_noNeg | mAP@k after removing negatives from results |
| delta_mAP@k_noNeg | Improvement when negatives removed |
| ling_sens_range | Linguistic sensitivity (precision range across paraphrases) |
| ling_sens_std | Linguistic sensitivity (standard deviation) |

---

## Dataset Files

| File | Description |
|------|-------------|
| `pinpoint_licensed.parquet` | Query corpus with ground truth (v2.0, 6,764 queries) |
| `index_signatures.txt` | Corpus image signatures (109,600 images) |
| `image_attribution.json` | Attribution and license of 78,788 corpus images (see Known Limitations) |
| `data_changes/label_audit.csv` | Queries reviewed for copied labels, with the keep/drop decision and reason |
| `data_changes/v2_changes.csv` | What changed for each query of the previous release, and why |
| `build_dataset.py` | Rebuilds `pinpoint_licensed.parquet` from the earlier releases (`--check` verifies it) |
| `validate_dataset.py` | Checks the dataset invariants |
| `standardized_results/` | Result files of the baseline table |
| `metrics.csv` | Metrics of the baseline table, regenerated from `standardized_results/` |
| `baselines/` | BGE-VL baseline, image downloader, and pinned environments for every baseline |
| `reproduce.sh` | Regenerates every row of the baseline table |
| `requirements-eval.txt` | Minimal dependencies for evaluation only |
| `requirements.txt` | Full dependencies for MetaCLIP2 pipeline |

### Data Schema (`pinpoint_licensed.parquet`)

| Column | Type | Description |
|--------|------|-------------|
| `query_id` | string | Unique query identifier |
| `query_image_signature` | string | Reference image signature |
| `query_image_signature2` | string | Second reference image; null for single-image queries |
| `instruction` | string | Text instruction for the query |
| `positive_candidates` | list | Ground truth relevant images |
| `negative_candidates` | list | Hard negative images |

---

## Full Pipeline (MetaCLIP2 Example)

If you want to run the complete retrieval pipeline using the provided MetaCLIP2 implementation:

### Installation

```bash
# Option 1: Automated setup
bash setup.sh

# Option 2: Manual installation
pip install torch torchvision  # Add --index-url for CUDA/CPU specific
pip install "open-clip-torch @ git+https://github.com/mlfoundations/open_clip.git@main"
pip install faiss-cpu  # or faiss-gpu
pip install numpy pandas pyarrow pillow requests tqdm
```

### Run Pipeline

```bash
# Step 1: Build FAISS index (~109k images)
python build_faiss_index.py --output_dir ./indices/metaclip2

# Step 2: Run retrieval
python run_retrieval.py \
    --index_dir ./indices/metaclip2 \
    --output_file results.json \
    --mode combined \
    --alpha 0.8

# Step 3: Evaluate
python evaluate.py --results results.json --output metrics.csv
```

**Retrieval modes:**
- `combined`: Weighted average of image + text embeddings (default: 80% text, 20% image)
- `text_only`: Text embedding only
- `image_only`: Image embedding only

### Checkpointing

Both scripts support checkpointing for interrupted runs:
- Index building: Saves every 1000 batches
- Retrieval: Saves every 100 queries

Use `--no_resume` to start fresh.

Images that cannot be downloaded or decoded are not indexed. Their signatures are written to
`failed_images.txt` in the output directory, counted in the index metadata, and reported at the end of
the run; check this list before comparing numbers.

---

## Extending to Other Models

**Option A (Recommended):** Use your own retrieval pipeline, output results in the JSON format above, and run `evaluate.py`.

**Option B:** Modify the provided code:
- `utils/model_loader.py` - Replace embedding model
- `utils/embeddings.py` - Update embedding generation

---

## Project Structure

```
pinpoint-dataset/
├── evaluate.py              # Evaluation script (most users need only this)
├── rerank.py                # VLM reranking script
├── build_faiss_index.py     # Build FAISS index (MetaCLIP2 example)
├── run_retrieval.py         # Run retrieval (MetaCLIP2 example)
├── build_dataset.py         # Rebuild the ground truth from earlier releases
├── validate_dataset.py      # Dataset invariants (run in CI)
├── reproduce.sh             # Regenerate the baseline table
├── baselines/               # BGE-VL baseline, image downloader, pinned environments
├── data_changes/            # Label audit and per-query change log for v2.0
├── utils/                   # Utility modules
├── pinpoint_licensed.parquet
├── index_signatures.txt
├── standardized_results/
├── requirements.txt         # Full dependencies (MetaCLIP2 pipeline)
├── requirements-eval.txt    # Minimal dependencies (evaluation only)
└── setup.sh
```

---

## License

- **Code**: Apache 2.0 (see CODE_LICENSE.TXT)
- **Data**: CC BY 4.0 (see DATA_LICENSE.TXT)

Note: Images are re-hosted on Pinterest CDN. We do not own the images. `image_attribution.json` holds the attribution we have been able to find so far, which covers 78,788 corpus images and not the reference, positive or negative images (see Known Limitations).

The dataset is released under CC BY 4.0 [see DATA_LICENSE.TXT]. Note that although we verified that the images within the dataset were listed as having a CC BY 2.0 license, we make no representations or warranties regarding the license status of each image. You should verify your ability to use each image for yourself.

---

## Citation

```bibtex
@InProceedings{Mahadev_2026_CVPR,
    author    = {Mahadev, Rohan and Yuan, Joyce and Poirson, Patrick and Xue, David and Wu, Hao-Yu and Kislyuk, Dmitry},
    title     = {PinPoint: Evaluation of Composed Image Retrieval with Explicit Negatives, Multi-Image Queries, and Paraphrase Testing},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {9742-9751}
}
```

---

## Contact

For questions or issues, please open a GitHub issue.
