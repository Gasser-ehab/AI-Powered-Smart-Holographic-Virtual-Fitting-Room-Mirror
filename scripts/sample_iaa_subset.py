"""Draw a seeded random subset of an annotation sheet for the second annotator, with the annotation
columns blanked so the second annotator works blind.

Run:  python scripts/sample_iaa_subset.py data/raw/human/annotation_A1.csv --fraction 0.4 --seed 13 \
          --out data/raw/human/annotation_A2_iaa.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import random

BLANK = ("intent", "annotated", "phenomena", "variation_tags", "ambiguous", "multi_intent", "notes")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("sheet")
    parser.add_argument("--fraction", type=float, default=0.4)
    parser.add_argument("--minimum", type=int, default=100)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.sheet, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows, fields = list(reader), reader.fieldnames or []
    k = min(len(rows), max(args.minimum, math.ceil(args.fraction * len(rows))))
    subset = sorted(random.Random(args.seed).sample(rows, k), key=lambda r: r["id"])
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in subset:
            writer.writerow({f: ("" if f in BLANK else row.get(f, "")) for f in fields})
    print(f"wrote {k} of {len(rows)} rows (seed {args.seed}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
