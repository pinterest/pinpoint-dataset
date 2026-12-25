#!/usr/bin/env bash
# Regenerate every row of the README baseline table and metrics.csv.
#
# Each baseline has its own pinned environment (baselines/requirements-*.txt); set
# METACLIP_PY, BGE_PY and RERANK_PY to the interpreters of those environments.
# Steps are skipped when their output exists, so the script can be resumed.
# Needs one GPU for the retrieval baselines and a GPU for the VLM server; the full run
# takes several GPU-hours, dominated by the BGE-VL-MLLM corpus embeddings and the reranking.
set -euo pipefail
cd "$(dirname "$0")"

METACLIP_PY=${METACLIP_PY:-python}
BGE_PY=${BGE_PY:-python}
RERANK_PY=${RERANK_PY:-python}
WORK=${WORK:-work}
OUT=${OUT:-$WORK/results}
IMAGES=$WORK/images/736x
mkdir -p "$OUT"

python validate_dataset.py
python build_dataset.py --check

[ -f "$IMAGES/download_failures.txt" ] || python baselines/download_images.py --size 736x --out_dir "$IMAGES"

# MetaCLIP2 (ViT-H-14-worldwide-quickgelu): combined = 0.8 * text + 0.2 * image
if [ ! -f "$WORK/metaclip2_index/index.faiss" ]; then
  sed "s|^|$IMAGES/|; s|\$|.jpg|" index_signatures.txt > "$WORK/corpus_paths.txt"
  $METACLIP_PY build_faiss_index.py --image_list "$WORK/corpus_paths.txt" --output_dir "$WORK/metaclip2_index"
fi
for mode in combined text_only image_only; do
  f=$OUT/metaclip2_retrieval_results_$mode.json
  [ -f "$f" ] || $METACLIP_PY run_retrieval.py --query_file pinpoint_licensed.parquet \
    --index_dir "$WORK/metaclip2_index" --output_file "$f" --mode $mode --no_resume
done

# BGE-VL
for pair in "BAAI/BGE-VL-large bge_vl_clip_large 32" "BAAI/BGE-VL-MLLM-S1 bge_vl_mllm_s1 8" "BAAI/BGE-VL-MLLM-S2 bge_vl_mllm_s2 8"; do
  read -r model name bs <<< "$pair"
  f=$OUT/${name}_retrieval_results_licensed.json
  [ -f "$f" ] && continue
  [ -f "$WORK/emb_$name/corpus_0.npz" ] || $BGE_PY baselines/bge_vl.py corpus --model "$model" \
    --images "$IMAGES" --embeddings "$WORK/emb_$name" --batch_size "$bs"
  $BGE_PY baselines/bge_vl.py query --model "$model" --images "$IMAGES" --embeddings "$WORK/emb_$name" --output "$f"
done

# VLM reranking of the BGE-VL-MLLM-S1 top 50; start the server first, e.g.
#   vllm serve Qwen/Qwen2.5-VL-7B-Instruct --revision cc594898137f460bfe9f0759e9844b3ce807cfb5 \
#     --max-model-len 16384 --limit-mm-per-prompt '{"image": 3}'
f=$OUT/bge_vl_mllm_s1_retrieval_results_licensed_reranked.json
[ -f "$f" ] || $RERANK_PY rerank.py --results "$OUT/bge_vl_mllm_s1_retrieval_results_licensed.json" \
  --output "$f" --scores_output "$WORK/rerank_scores.json" --top_n 50 --num_workers 64 --timeout 300

python evaluate.py --results_dir "$OUT" --output "$WORK/metrics.csv"
echo "Compare $WORK/metrics.csv with metrics.csv, or score individual rows with: python evaluate.py --compare standardized_results/X.json $OUT/X.json"
