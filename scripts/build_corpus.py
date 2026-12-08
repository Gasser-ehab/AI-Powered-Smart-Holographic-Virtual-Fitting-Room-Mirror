"""One command to rebuild the synthetic corpus end to end:
generate -> validate (abort on any error/warning) -> group-aware split + leakage audit -> statistics.

Run:  python scripts/build_corpus.py [--config configs/corpus.yaml]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from fashion_nlu.data import generate, split, stats, validate
from fashion_nlu.paths import PROJECT_ROOT


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "corpus.yaml"))
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = cfg["output"]

    generate.main(["--config", args.config])
    if validate.main([str(PROJECT_ROOT / out["corpus"]), "--strict", "--quiet-info"]) != 0:
        print("validation failed; corpus not split", file=sys.stderr)
        return 1
    split.main(["--config", args.config])
    stats.main([str(PROJECT_ROOT / out["splits_dir"]), "--out", str(PROJECT_ROOT / out["stats_dir"])])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
