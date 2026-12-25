#!/usr/bin/env python3
"""
Check the invariants every PinPoint release must satisfy. Exits non-zero on any violation.

Each check guards against a problem found in an earlier release:
  - every referenced image is in the corpus, and the corpus has no duplicates
  - query ids are unique
  - query_image_signature2 is null exactly for single-image queries
  - no empty positive lists, no duplicate candidates, no image both positive and negative
  - no reference image among its own query's positives
  - an identical positive set may only be shared within one paraphrase group of at most
    six queries, unless every query involved was reviewed in data_changes/label_audit.csv
    (copied labels across intents or across reference images)
  - no query that the label audit dropped is present

Usage:
    python validate_dataset.py
    python validate_dataset.py --ground_truth pinpoint_licensed.parquet --corpus index_signatures.txt
"""

import argparse
import collections
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PARAPHRASES_PER_INTENT = 6


def check(gt: pd.DataFrame, corpus_list, audit: pd.DataFrame):
    errors = []

    def fail(name, bad):
        bad = list(bad)
        if bad:
            errors.append(f"{name}: {len(bad)} (e.g. {', '.join(map(str, bad[:5]))})")

    corpus = set(corpus_list)
    fail("duplicate corpus signatures", [s for s, n in collections.Counter(corpus_list).items() if n > 1])
    fail("duplicate query ids", gt.query_id[gt.query_id.duplicated()])

    img2 = gt.query_image_signature2
    fail("img2 set to an empty or 'None' string", gt.query_id[img2.isin(["", "None"])])
    fail("img2 null/non-null disagrees with is_single", gt.query_id[img2.isna() != gt.is_single])

    refs = [{a} | ({b} if isinstance(b, str) else set()) for a, b in zip(gt.query_image_signature, img2)]
    fail("reference images not in corpus", sorted({s for x in refs for s in x} - corpus))
    for col in ("positive_candidates", "negative_candidates"):
        fail(f"{col} not in corpus", sorted({s for x in gt[col] for s in x} - corpus))
        fail(f"duplicate entries in {col}", gt.query_id[gt[col].apply(lambda x: len(x) != len(set(x)))])
    fail("queries without positives", gt.query_id[gt.positive_candidates.apply(len) == 0])
    fail("images both positive and negative",
         gt.query_id[[bool(set(p) & set(n)) for p, n in zip(gt.positive_candidates, gt.negative_candidates)]])
    fail("reference image among its own positives",
         gt.query_id[[bool(r & set(p)) for r, p in zip(refs, gt.positive_candidates)]])

    reviewed = set(audit.query_id[audit.decision == "keep"])
    fail("queries dropped by the label audit are present", gt.query_id[gt.query_id.isin(audit.query_id[audit.decision == "drop"])])
    group = gt.query_image_signature + "|" + img2.fillna("")
    clusters = collections.defaultdict(list)
    for qid, g, pos in zip(gt.query_id, group, gt.positive_candidates):
        clusters[frozenset(pos)].append((qid, g))
    suspicious = []
    for members in clusters.values():
        if len({g for _, g in members}) > 1 or len(members) > PARAPHRASES_PER_INTENT:
            suspicious += [q for q, _ in members if q not in reviewed]
    fail("queries sharing a positive set across intents or reference images, not in the label audit",
         sorted(suspicious))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ground_truth", default=str(ROOT / "pinpoint_licensed.parquet"))
    parser.add_argument("--corpus", default=str(ROOT / "index_signatures.txt"))
    parser.add_argument("--audit", default=str(ROOT / "data_changes" / "label_audit.csv"))
    args = parser.parse_args()

    gt = pd.read_parquet(args.ground_truth)
    corpus = Path(args.corpus).read_text().split()
    errors = check(gt, corpus, pd.read_csv(args.audit))

    n_pos = gt.positive_candidates.apply(len)
    n_neg = gt.negative_candidates.apply(len)
    groups = (gt.query_image_signature + "|" + gt.query_image_signature2.fillna("")).nunique()
    print(f"{len(gt)} queries ({(~gt.is_single).sum()} multi-image) in {groups} paraphrase groups; "
          f"corpus {len(corpus)} images; {n_pos.mean():.2f} positives and {n_neg.mean():.2f} negatives per query; "
          f"{int(n_pos.sum() + n_neg.sum())} judgments")
    if errors:
        print("FAILED")
        for e in errors:
            print(f"  {e}")
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
