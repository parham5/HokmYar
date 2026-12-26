"""Convert a DeepHokm .npz checkpoint to the flat JSON the TS loader expects.

The JSON output is a local research artifact (weights are NOT committed to
the HokmYar repository; redistribution awaits the weight owner's permission).

Usage:
  .venv/bin/python scripts/deephokm-convert.py \
      --npz /tmp/deephokm/checkpoints/qhybrid_k6144.npz --out /tmp/qhybrid_k6144.json
"""
import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import numpy as np

    with np.load(args.npz) as z:
        raw = {k: np.asarray(z[k]).reshape(-1).tolist() for k in z.files}
    Path(args.out).write_text(json.dumps(raw))
    total = sum(len(v) for v in raw.values())
    print(f"wrote {args.out}: {len(raw)} tensors, {total} params")


if __name__ == "__main__":
    main()
