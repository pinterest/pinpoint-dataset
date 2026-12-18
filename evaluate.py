#!/usr/bin/env python3
"""
Evaluate retrieval results against ground truth.

This script computes standard retrieval metrics including:
  - Precision@k, Recall@k, mAP@k (mean Average Precision)
  - Negative recall@k (how many negative examples were retrieved)
  - Metrics with negatives removed
  - Linguistic sensitivity (variance across different text instructions
    for same images)
  - 95% bootstrap confidence intervals for the headline metrics

Queries are not independent: each intent has about six paraphrases on the
same reference image(s). Confidence intervals therefore resample paraphrase
groups (queries sharing reference images), not individual queries.

Usage:
    # Evaluate a single result file
    python evaluate.py \
        --results results.json \
        --ground_truth ground_truth.parquet \
        --output metrics.csv

    # Evaluate all JSON files in a directory
    python evaluate.py \
        --results_dir ./results \
        --ground_truth ground_truth.parquet \
        --output all_metrics.csv

    # Paired comparison of two models (difference B - A with 95% CI)
    python evaluate.py --compare a.json b.json

Input format:
    results.json: {
        "00001": {
            "retrieved_items": ["signature1", "signature2", ...]
        },
        ...
    }

    Every ground-truth query must appear in the results file; a query the
    model could not answer should be given an empty retrieved_items list,
    which scores 0. Files with missing queries or duplicate retrieved items
    are rejected unless --allow_missing / --allow_duplicates is passed.

    ground_truth.parquet: Must contain columns:
        - query_id: Query identifier (will be normalized to 5-digit format)
        - positive_candidates: List/array of relevant item identifiers
        - negative_candidates: List/array of negative item identifiers
            (optional)
        - query_image_signature: Image identifier (for linguistic sensitivity)
        - query_image_signature2: Optional second image
            (for linguistic sensitivity)
"""

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from utils.data_utils import filter_out_negatives, normalize_query_id
from utils.metrics import (calculate_metrics_at_k,
                           calculate_neg_recall_at_k)

warnings.filterwarnings("ignore")

KS = [1, 5, 10, 50]
HEADLINE = ["precision@1", "precision@10", "mAP@10", "NegRecall@10",
            "mAP@10_noNeg"]
N_BOOTSTRAP = 1000
SEED = 0


class InvalidResults(ValueError):
    pass


def load_results(file_path: str) -> Dict:
    """Load a standardized JSON results file"""
    with open(file_path, "r") as f:
        return json.load(f)


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def as_list(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    return x if isinstance(x, list) else []


def paraphrase_groups(gt_df: pd.DataFrame) -> np.ndarray:
    """Group index per query: queries sharing reference image(s)."""
    img2 = gt_df["query_image_signature2"].where(
        gt_df["query_image_signature2"].notna(), "")
    key = gt_df["query_image_signature"].astype(str) + "|" + img2.astype(str)
    return pd.factorize(key)[0]


def per_query_scores(results: Dict, gt_df: pd.DataFrame,
                     allow_missing: bool = False,
                     allow_duplicates: bool = False) -> pd.DataFrame:
    """
    Score every ground-truth query.

    Returns:
        DataFrame with one row per scored query and one column per metric,
        plus "group" (paraphrase group index).
    """
    groups = paraphrase_groups(gt_df)
    rows, missing, duplicated = [], [], []
    for group, (_, row) in zip(groups, gt_df.iterrows()):
        query_id = normalize_query_id(row["query_id"])
        if query_id not in results:
            missing.append(query_id)
            continue

        retrieved = results[query_id].get("retrieved_items", [])
        if len(retrieved) != len(set(retrieved)):
            duplicated.append(query_id)
        relevant = as_list(row["positive_candidates"])
        negative = as_list(row.get("negative_candidates", []))

        scores = {"group": group}
        for k in KS:
            m = calculate_metrics_at_k(retrieved, relevant, k)
            scores[f"mAP@{k}"] = m["ap"]
            scores[f"precision@{k}"] = m["precision"]
            scores[f"recall@{k}"] = m["recall"]
            scores[f"NegRecall@{k}"] = calculate_neg_recall_at_k(
                retrieved, negative, k)

        # "No negatives" variant: remove negatives from retrieved,
        # preserve order
        retrieved_no_neg = filter_out_negatives(retrieved, negative)
        for k in KS:
            scores[f"mAP@{k}_noNeg"] = calculate_metrics_at_k(
                retrieved_no_neg, relevant, k)["ap"]
        rows.append(scores)

    print(f"  Matched {len(rows)}/{len(gt_df)} queries")
    unknown = set(results) - {normalize_query_id(q)
                              for q in gt_df["query_id"]}
    if unknown:
        print(f"  ⚠️  {len(unknown)} result entries are not ground-truth "
              f"queries and were ignored")
    if missing and not allow_missing:
        raise InvalidResults(
            f"{len(missing)} queries missing from results (e.g. "
            f"{', '.join(missing[:3])}); give unanswered queries an empty "
            f"retrieved_items list, or pass --allow_missing to score only "
            f"the matched subset")
    if duplicated and not allow_duplicates:
        raise InvalidResults(
            f"{len(duplicated)} queries retrieve the same item more than once "
            f"(e.g. {', '.join(duplicated[:3])}), which inflates precision; "
            f"deduplicate them or pass --allow_duplicates")
    if not rows:
        raise InvalidResults("no queries matched")
    return pd.DataFrame(rows)


def cluster_bootstrap(values: np.ndarray, groups: np.ndarray,
                      n: int = N_BOOTSTRAP, seed: int = SEED) -> np.ndarray:
    """Bootstrap replicates of the mean, resampling whole groups."""
    _, g = np.unique(groups, return_inverse=True)
    sums = np.bincount(g, weights=values)
    counts = np.bincount(g).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(sums),
                                               size=(n, len(sums)))
    return sums[idx].sum(axis=1) / counts[idx].sum(axis=1)


def evaluate_model(model_name: str, results: Dict, gt_df: pd.DataFrame,
                   allow_missing: bool = False,
                   allow_duplicates: bool = False) -> Dict:
    """
    Evaluate a single model using standardized format.

    Args:
        model_name: Name of the model being evaluated
        results: Dictionary mapping query_id to {"retrieved_items": [...]}
        gt_df: Ground truth DataFrame

    Returns:
        Dictionary of aggregated metrics
    """
    print(f"Evaluating {model_name}...")
    scores = per_query_scores(results, gt_df, allow_missing,
                              allow_duplicates)

    result = {"model": model_name, "total_queries": len(scores)}
    for col in scores.columns.drop("group"):
        result[col] = scores[col].mean()

    for metric in HEADLINE:
        reps = cluster_bootstrap(scores[metric].to_numpy(),
                                 scores["group"].to_numpy())
        result[f"{metric}_ci_low"], result[f"{metric}_ci_high"] = (
            np.percentile(reps, [2.5, 97.5]))

    # Impact summaries focused on @10
    result["delta_mAP@10_noNeg"] = (
        result["mAP@10_noNeg"] - result["mAP@10"])
    result["pct_increase_mAP@10_noNeg"] = (
        (result["delta_mAP@10_noNeg"] / result["mAP@10"])
        if result["mAP@10"] > 0 else 0.0
    )

    # Linguistic sensitivity: spread of precision@10 across the paraphrases
    # of each paraphrase group
    spread = scores.groupby("group")["precision@10"].agg(
        range=lambda s: s.max() - s.min(), std=lambda s: np.std(s),
        n="count")
    spread = spread[spread["n"] > 1]
    result["ling_sens_range"] = (
        spread["range"].mean() if len(spread) else 0.0)
    result["ling_sens_std"] = spread["std"].mean() if len(spread) else 0.0

    return result


def compare(path_a: str, path_b: str, gt_df: pd.DataFrame,
            allow_missing: bool, allow_duplicates: bool) -> None:
    """Paired comparison B - A over the queries both files answer."""
    a = per_query_scores(load_results(path_a), gt_df, allow_missing,
                         allow_duplicates)
    b = per_query_scores(load_results(path_b), gt_df, allow_missing,
                         allow_duplicates)
    if len(a) != len(b) or not (a["group"].to_numpy() ==
                                b["group"].to_numpy()).all():
        sys.exit("❌ The two files answer different query sets; "
                 "a paired comparison needs the same queries")
    groups = a["group"].to_numpy()
    print(f"\nB = {Path(path_b).stem}  vs  A = {Path(path_a).stem}  "
          f"({len(a)} queries, {len(np.unique(groups))} paraphrase groups)")
    print(f"{'metric':<14}{'A':>8}{'B':>8}{'B - A':>9}   95% CI      p")
    for metric in HEADLINE:
        diff = b[metric].to_numpy() - a[metric].to_numpy()
        reps = cluster_bootstrap(diff, groups)
        lo, hi = np.percentile(reps, [2.5, 97.5])
        p = min(1.0, 2 * min((reps <= 0).mean(), (reps >= 0).mean()))
        p_text = f"{p:.3f}" if p > 0 else f"<{2 / len(reps):.3f}"
        print(f"{metric:<14}{a[metric].mean():8.4f}{b[metric].mean():8.4f}"
              f"{diff.mean():+9.4f}   [{lo:+.4f}, {hi:+.4f}]  {p_text}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "--results",
        type=str,
        default=None,
        help="Path to single results JSON file"
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=None,
        help="Directory containing multiple results JSON files"
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("A", "B"),
        default=None,
        help="Paired comparison of two results files (reports B - A)"
    )
    parser.add_argument(
        "--ground_truth",
        type=str,
        default="pinpoint_licensed.parquet",
        help=("Path to ground truth parquet file. "
              "Default: pinpoint_licensed.parquet")
    )
    parser.add_argument(
        "--output",
        type=str,
        default="metrics.csv",
        help="Output CSV file for metrics. Default: metrics.csv"
    )
    parser.add_argument(
        "--allow_missing",
        action="store_true",
        help="Score only the queries present in a results file instead of "
             "rejecting it. Numbers are then not comparable to the table."
    )
    parser.add_argument(
        "--allow_duplicates",
        action="store_true",
        help="Accept results that retrieve the same item more than once"
    )

    args = parser.parse_args()

    modes = [args.results, args.results_dir, args.compare]
    if sum(m is not None for m in modes) != 1:
        parser.error("Provide exactly one of --results, --results_dir, "
                     "--compare")

    # Load ground truth
    print("Loading ground truth...")
    gt_df = pd.read_parquet(args.ground_truth)
    gt_hash = sha256(args.ground_truth)
    print(f"Loaded {len(gt_df)} queries (sha256 {gt_hash[:12]})")

    if args.compare:
        try:
            compare(*args.compare, gt_df, args.allow_missing,
                    args.allow_duplicates)
        except InvalidResults as e:
            sys.exit(f"❌ {e}")
        return

    # Find result files
    if args.results:
        result_files = [Path(args.results)]
    else:
        results_dir = Path(args.results_dir)
        result_files = sorted(results_dir.glob("*.json"))

    if not result_files:
        sys.exit("❌ No result files found!")

    print(f"Found {len(result_files)} result file(s)")

    # Evaluate each model
    all_results, failures = [], []
    for file_path in result_files:
        model_name = file_path.stem
        print(f"\nProcessing {model_name}...")
        try:
            results = load_results(str(file_path))
            all_results.append(evaluate_model(
                model_name, results, gt_df, args.allow_missing,
                args.allow_duplicates))
        except (InvalidResults, ValueError, KeyError, OSError) as e:
            print(f"  ❌ {e}")
            failures.append(model_name)

    if failures:
        sys.exit(f"\n❌ {len(failures)} result file(s) could not be "
                 f"evaluated: {', '.join(failures)}; no metrics written")

    # Create DataFrame and save
    df = pd.DataFrame(all_results)
    df["ground_truth_sha256"] = gt_hash

    # Reorder columns
    column_order = [
        "model",
        "precision@1",
        "precision@10",
        "NegRecall@10",
        "mAP@10",
        "mAP@10_noNeg",
        "delta_mAP@10_noNeg",
        "pct_increase_mAP@10_noNeg",
        "ling_sens_range",
        "total_queries",
        "mAP@1",
        "mAP@5",
        "mAP@50",
        "mAP@1_noNeg",
        "mAP@5_noNeg",
        "mAP@50_noNeg",
        "NegRecall@1",
        "NegRecall@5",
        "NegRecall@50",
        "precision@5",
        "precision@50",
        "recall@1",
        "recall@5",
        "recall@10",
        "recall@50",
        "ling_sens_std",
    ] + [f"{m}_ci_{s}" for m in HEADLINE for s in ("low", "high")] + [
        "ground_truth_sha256",
    ]

    df = df[column_order]

    # Sort by mAP@10
    df = df.sort_values("mAP@10", ascending=False)

    # Save to CSV
    df.to_csv(args.output, index=False, float_format="%.4f")
    print(f"\n✅ Saved metrics to {args.output}")


if __name__ == "__main__":
    main()
