"""Command-line interface for the frozen scRIVE queue."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import build_scrive_order


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scrive-order",
        description="Build a certified scRIVE review queue from an NPZ input.",
    )
    parser.add_argument("input", type=Path, help="NPZ input file")
    parser.add_argument("output", type=Path, help="new JSON output file (never overwritten)")
    return parser


def main() -> None:
    args = _parser().parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        required = {"probabilities", "group_sizes", "group_ids", "donor_ids"}
        missing = sorted(required.difference(data.files))
        if missing:
            raise SystemExit(f"input is missing required arrays: {', '.join(missing)}")
        for name in ("group_ids", "donor_ids"):
            ids = data[name]
            if ids.ndim != 1 or ids.dtype.kind != "U" or any(not s.strip() for s in ids):
                raise SystemExit(f"{name} must be a 1-D array of nonblank Unicode strings")
        if data["group_sizes"].ndim != 1:
            raise SystemExit("group_sizes must be a 1-D array")
        plan = build_scrive_order(
            data["probabilities"],
            data["group_sizes"],
            tuple(map(str, data["group_ids"])),
            tuple(map(str, data["donor_ids"])),
        )
    payload = {
        "schema_version": "1.0",
        "order_indices": list(plan.order_indices),
        "certificate": asdict(plan.certificate),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
    try:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
    except FileExistsError:
        raise SystemExit(f"refusing to overwrite existing output: {args.output}") from None


if __name__ == "__main__":
    main()

