#!/usr/bin/env python3
"""
Rebuild pinpoint_licensed.parquet (v2) from the earlier releases in git history.

The corrected file is derived, not hand-edited:

  1. Start from the initial release (commit 1dd9d69, pinpoint_metadata.parquet),
     restricted to the queries of the previous public file (commit 059d6e4).
     This undoes the reference-image and label corruption of commit 5fc977b.
  2. Drop multi-image queries whose positive set equals that of a single-image
     query sharing the first reference image (copied labels).
  3. Drop the queries marked "drop" in data_changes/label_audit.csv
     (copied labels found by visual audit).
  4. Remove images listed as both positive and negative for the same query.

It also writes data_changes/v2_changes.csv, which records for every query of the
previous public file what changed and why.

Usage:
    # Verify the committed file matches a fresh rebuild (needs full git history)
    python build_dataset.py --check

    # Rebuild
    python build_dataset.py --output pinpoint_licensed.parquet
"""

import argparse
import collections
import io
import subprocess
import sys
from pathlib import Path

import pandas as pd

INITIAL_RELEASE = ("1dd9d69", "pinpoint_metadata.parquet")
PREVIOUS_RELEASE = ("059d6e4", "pinpoint_licensed.parquet")
ROOT = Path(__file__).resolve().parent


def read_parquet_at(commit: str, path: str) -> pd.DataFrame:
    blob = subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{path}"],
                          check=True, capture_output=True).stdout
    return pd.read_parquet(io.BytesIO(blob))


def labels(x) -> frozenset:
    return frozenset(s for s in x if s)


def img2(x):
    return x if isinstance(x, str) and x not in ("", "None") else None


def canonical(df: pd.DataFrame) -> pd.DataFrame:
    def cell(v):
        if isinstance(v, str):
            return v
        if hasattr(v, "__len__"):
            return repr([str(s) for s in v])
        return "" if pd.isna(v) else str(v)
    return df.reset_index(drop=True).map(cell)


def build():
    v0 = read_parquet_at(*INITIAL_RELEASE)
    prev = read_parquet_at(*PREVIOUS_RELEASE)
    corpus = set((ROOT / "index_signatures.txt").read_text().split())
    audit = pd.read_csv(ROOT / "data_changes" / "label_audit.csv")
    audit_drop = dict(audit[audit.decision == "drop"][["query_id", "reason"]].values)

    single_pos = collections.defaultdict(set)
    for r in v0[v0.is_single].itertuples():
        single_pos[r.query_image_signature].add(labels(r.positive_candidates))

    df = v0.set_index("query_id").loc[prev.query_id].reset_index()
    prev = prev.set_index("query_id")

    rows, log = [], []
    for r in df.itertuples(index=False):
        p = prev.loc[r.query_id]
        entry = {"query_id": r.query_id, "status": "kept", "reason": ""}
        if not r.is_single and labels(r.positive_candidates) in single_pos[r.query_image_signature]:
            entry.update(status="removed", reason="multi-image query carries the labels of a single-image "
                                                  "query that shares its first reference image")
        elif r.query_id in audit_drop:
            entry.update(status="removed", reason=f"label audit: {audit_drop[r.query_id]}")

        pos, neg = list(r.positive_candidates), list(r.negative_candidates)
        both = set(pos) & set(neg)
        pos = [s for s in pos if s not in both]
        neg = [s for s in neg if s not in both]
        if entry["status"] == "kept" and not pos:
            entry.update(status="removed", reason="no positives left after removing conflicting judgments")

        entry.update(
            reference_restored=(r.query_image_signature != p.query_image_signature
                                or img2(r.query_image_signature2) != img2(p.query_image_signature2)),
            positives_changed=labels(pos) != labels(p.positive_candidates),
            negatives_changed=labels(neg) != labels(p.negative_candidates),
            conflicts_removed=len(both),
        )
        log.append(entry)
        if entry["status"] == "kept":
            row = r._asdict()
            row["query_image_signature2"] = img2(r.query_image_signature2)
            row["positive_candidates"], row["negative_candidates"] = pos, neg
            rows.append(row)

    out = pd.DataFrame(rows, columns=df.columns)
    log = pd.DataFrame(log)

    refs = set(out.query_image_signature) | set(out.query_image_signature2.dropna())
    cands = {s for col in ("positive_candidates", "negative_candidates") for x in out[col] for s in x}
    missing = (refs | cands) - corpus
    if missing:
        sys.exit(f"{len(missing)} referenced images are not in index_signatures.txt")
    return out, log


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="pinpoint_licensed.parquet")
    parser.add_argument("--changes", default="data_changes/v2_changes.csv")
    parser.add_argument("--check", action="store_true",
                        help="Compare a fresh rebuild with the committed files instead of writing")
    args = parser.parse_args()

    out, log = build()
    removed = log[log.status == "removed"]
    print(f"{len(log)} queries in the previous release -> {len(out)} kept, {len(removed)} removed")
    for reason, n in removed.reason.str.split(":").str[0].value_counts().items():
        print(f"  removed, {reason}: {n}")
    kept = log[log.status == "kept"]
    print(f"  kept with restored reference images: {kept.reference_restored.sum()}, "
          f"changed positives: {kept.positives_changed.sum()}, "
          f"conflicting judgments removed: {kept.conflicts_removed.sum()}")

    if args.check:
        committed = pd.read_parquet(ROOT / args.output)
        committed_log = pd.read_csv(ROOT / args.changes, keep_default_na=False)
        ok_data = canonical(committed).equals(canonical(out))
        ok_log = canonical(committed_log).equals(canonical(log))
        print(f"{args.output}: {'matches rebuild' if ok_data else 'DIFFERS from rebuild'}")
        print(f"{args.changes}: {'matches rebuild' if ok_log else 'DIFFERS from rebuild'}")
        sys.exit(0 if ok_data and ok_log else 1)

    out.to_parquet(ROOT / args.output, index=False)
    log.to_csv(ROOT / args.changes, index=False)
    print(f"wrote {args.output} and {args.changes}")


if __name__ == "__main__":
    main()
