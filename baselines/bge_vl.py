#!/usr/bin/env python3
"""
BGE-VL baselines (BGE-VL-large, BGE-VL-MLLM-S1, BGE-VL-MLLM-S2) for PinPoint.

Steps (shards let you split the work across GPUs; omit them to use one GPU):

    # 1. Embed the corpus
    python baselines/bge_vl.py corpus --model BAAI/BGE-VL-MLLM-S1 \
        --images images/736x --embeddings embeddings/bge_vl_mllm_s1 --shard 0 --num_shards 4

    # 2. Embed the queries and search the full corpus (exact inner product)
    python baselines/bge_vl.py query --model BAAI/BGE-VL-MLLM-S1 \
        --images images/736x --embeddings embeddings/bge_vl_mllm_s1 \
        --output results/bge_vl_mllm_s1.json --shard 0 --num_shards 4

    # 3. Merge query shards into one results file
    python baselines/bge_vl.py merge --output results/bge_vl_mllm_s1.json --num_shards 4

Protocol: the MLLM models use their composed-image-retrieval task instruction
and last-token embeddings in float16; BGE-VL-large adds the image and text
features as in its model card. For multi-image queries the query embedding is
the normalized mean of the per-image query embeddings. Model code is loaded
with trust_remote_code at the pinned revisions below; the MLLM models need
transformers 4.46 (see baselines/requirements-bge-vl.txt).
"""

import argparse
import glob
import json
import os
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel

ROOT = Path(__file__).resolve().parent.parent
REVISIONS = {
    "BAAI/BGE-VL-large": "40fb48217f521df22a2a5bf15edd52ed1146ef05",
    "BAAI/BGE-VL-MLLM-S1": "455ac20c111813fbb263dd0f22d47d173a971582",
    "BAAI/BGE-VL-MLLM-S2": "20137e245f277e7eca277bbb436ce7d632a16406",
}
CIR_PROMPT = ("Retrieve the target image that best meets the combined criteria by "
              "using both the provided image and the image retrieval instructions: ")


def is_mllm(name):
    return "MLLM" in name


def load(name):
    kwargs = {"trust_remote_code": True, "revision": REVISIONS[name]}
    if is_mllm(name):
        kwargs["torch_dtype"] = torch.float16
    model = AutoModel.from_pretrained(name, **kwargs)
    model.set_processor(name)
    return model.eval().cuda()


@torch.no_grad()
def encode_candidates(model, name, paths):
    if is_mllm(name):
        emb = model(**model.data_process(images=paths, q_or_c="c"), output_hidden_states=True)[:, -1, :]
    else:
        emb = model.encode(images=paths)
    return F.normalize(emb.float(), dim=-1).cpu().numpy()


@torch.no_grad()
def encode_query(model, name, path, text):
    if is_mllm(name):
        inputs = model.data_process(images=path, text=text, q_or_c="q", task_instruction=CIR_PROMPT)
        emb = model(**inputs, output_hidden_states=True)[:, -1, :]
    else:
        emb = model.encode(images=path, text=text)
    return F.normalize(emb.float(), dim=-1).cpu().numpy()[0]


def corpus(args):
    sigs = Path(args.corpus).read_text().split()[args.shard::args.num_shards]
    model = load(args.model)
    kept, missing, embs = [], [], []
    for i in tqdm(range(0, len(sigs), args.batch_size), desc=f"corpus shard {args.shard}"):
        batch = sigs[i:i + args.batch_size]
        missing += [s for s in batch if not os.path.exists(f"{args.images}/{s}.jpg")]
        batch = [s for s in batch if os.path.exists(f"{args.images}/{s}.jpg")]
        if batch:
            embs.append(encode_candidates(model, args.model, [f"{args.images}/{s}.jpg" for s in batch]))
            kept += batch
    os.makedirs(args.embeddings, exist_ok=True)
    np.savez(f"{args.embeddings}/corpus_{args.shard}.npz", sigs=np.array(kept),
             embs=np.concatenate(embs).astype(np.float32))
    print(f"shard {args.shard}: embedded {len(kept)}/{len(sigs)}; missing images: {missing}")


def query(args):
    shards = [np.load(f) for f in sorted(glob.glob(f"{args.embeddings}/corpus_*.npz"))]
    sigs = np.concatenate([s["sigs"] for s in shards])
    index = faiss.IndexFlatIP(shards[0]["embs"].shape[1])
    index.add(np.concatenate([s["embs"] for s in shards]))
    print(f"index: {index.ntotal} images")

    gt = pd.read_parquet(args.ground_truth).iloc[args.shard::args.num_shards]
    model = load(args.model)
    results, unanswered = {}, []
    for row in tqdm(gt.itertuples(), total=len(gt), desc=f"queries shard {args.shard}"):
        qid = row.query_id.removeprefix("query_").zfill(5)
        refs = [row.query_image_signature] + ([row.query_image_signature2]
                                              if isinstance(row.query_image_signature2, str) else [])
        paths = [f"{args.images}/{s}.jpg" for s in refs]
        if not all(os.path.exists(p) for p in paths):
            unanswered.append(qid)
            results[qid] = {"retrieved_items": []}
            continue
        emb = np.mean([encode_query(model, args.model, p, row.instruction) for p in paths], axis=0)
        emb /= np.linalg.norm(emb)
        _, idx = index.search(emb[None].astype(np.float32), args.top_k)
        results[qid] = {"retrieved_items": sigs[idx[0]].tolist()}
    out = f"{args.output}.part{args.shard}" if args.num_shards > 1 else args.output
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f)
    print(f"wrote {len(results)} queries to {out}; {len(unanswered)} unanswered "
          f"(reference image missing): {unanswered}")


def merge(args):
    results = {}
    for i in range(args.num_shards):
        with open(f"{args.output}.part{i}") as f:
            results.update(json.load(f))
    expected = {q.removeprefix("query_").zfill(5) for q in pd.read_parquet(args.ground_truth).query_id}
    if set(results) != expected:
        raise SystemExit(f"merged shards cover {len(set(results) & expected)}/{len(expected)} queries")
    with open(args.output, "w") as f:
        json.dump(dict(sorted(results.items())), f)
    for i in range(args.num_shards):
        os.remove(f"{args.output}.part{i}")
    print(f"wrote {len(results)} queries to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["corpus", "query", "merge"])
    parser.add_argument("--model", choices=sorted(REVISIONS))
    parser.add_argument("--images", help="Directory of <signature>.jpg files (see download_images.py)")
    parser.add_argument("--embeddings", help="Directory for corpus embedding shards")
    parser.add_argument("--output", help="Results JSON path")
    parser.add_argument("--corpus", default=str(ROOT / "index_signatures.txt"))
    parser.add_argument("--ground_truth", default=str(ROOT / "pinpoint_licensed.parquet"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--top_k", type=int, default=50)
    args = parser.parse_args()
    {"corpus": corpus, "query": query, "merge": merge}[args.command](args)


if __name__ == "__main__":
    main()
