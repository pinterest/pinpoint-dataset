#!/usr/bin/env python3
"""
Download the corpus and query images from the Pinterest CDN.

Images are saved as <out_dir>/<signature>.jpg. Already downloaded images are
skipped, so the script can be rerun to resume. Signatures that cannot be
downloaded are written to <out_dir>/download_failures.txt; two corpus images
(1269714db704dc89eb1fcfe18fbc8c4e, a5b5625b26942bd4d5cd5513b235bc83) are
expected to fail with HTTP 403.

Usage:
    python baselines/download_images.py --size 736x --out_dir images/736x
"""

import argparse
import concurrent.futures as cf
import os
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", choices=["236x", "736x"], default="736x")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--corpus", default=str(ROOT / "index_signatures.txt"))
    parser.add_argument("--ground_truth", default=str(ROOT / "pinpoint_licensed.parquet"))
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    gt = pd.read_parquet(args.ground_truth)
    sigs = set(Path(args.corpus).read_text().split())
    sigs |= set(gt.query_image_signature) | set(gt.query_image_signature2.dropna())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    todo = sorted(s for s in sigs if not (out / f"{s}.jpg").exists())
    print(f"{len(sigs)} images, {len(todo)} to download")

    session = requests.Session()
    session.mount("https://", HTTPAdapter(pool_maxsize=args.workers))

    def fetch(sig):
        url = f"https://i.pinimg.com/{args.size}/{sig[:2]}/{sig[2:4]}/{sig[4:6]}/{sig}.jpg"
        status = "error"
        for _ in range(4):
            try:
                r = session.get(url, timeout=20)
            except requests.RequestException:
                continue
            if r.status_code == 200:
                tmp = out / f"{sig}.jpg.tmp"
                tmp.write_bytes(r.content)
                os.replace(tmp, out / f"{sig}.jpg")
                return sig, None
            status = str(r.status_code)
            if r.status_code in (403, 404):
                break
        return sig, status

    with cf.ThreadPoolExecutor(args.workers) as pool:
        failures = {s: st for s, st in pool.map(fetch, todo) if st}
    (out / "download_failures.txt").write_text("".join(f"{s} {st}\n" for s, st in sorted(failures.items())))
    print(f"done; {len(failures)} failures listed in {out / 'download_failures.txt'}")


if __name__ == "__main__":
    main()
