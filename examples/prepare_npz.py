"""Convert cell posteriors and donor-local review groups into aligned NPZ arrays."""

import argparse
import csv
from pathlib import Path

import numpy as np


def prepare(source, output):
    groups, seen = {}, set()
    with Path(source).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        columns = [c for c in fields if c.startswith("p_")]
        if (not {"cell_id", "group_id", "donor_id"}.issubset(fields) or not columns
                or len(fields) != len(set(fields)) or "p_" in columns):
            raise ValueError("need unique cell_id, group_id, donor_id and p_<class> headers")
        for line, row in enumerate(reader, 2):
            cell, group, donor = (row[k] for k in ("cell_id", "group_id", "donor_id"))
            if None in row or any(not s or not s.strip() or s != s.strip() for s in (cell, group, donor)):
                raise ValueError(f"line {line}: missing/unclean ID or unexpected field")
            if cell in seen:
                raise ValueError(f"line {line}: duplicate cell ID {cell}")
            seen.add(cell)
            p = np.array([row[k] for k in columns], dtype=np.float64)
            if not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1, rtol=0, atol=1e-6):
                raise ValueError(f"line {line}: expected normalized posteriors, not counts or logits")
            if group not in groups:
                groups[group] = [donor, 0, np.zeros_like(p)]
            if groups[group][0] != donor:
                raise ValueError(f"line {line}: group {group} spans donors")
            groups[group][1] += 1
            groups[group][2] += p / p.sum()
    if not groups:
        raise ValueError("no cells")
    arrays = dict(
        probabilities=np.stack([s / n for _, n, s in groups.values()]),
        group_sizes=np.array([n for _, n, _ in groups.values()]),
        group_ids=np.array(list(groups), dtype=str),
        donor_ids=np.array([d for d, _, _ in groups.values()], dtype=str),
        class_names=np.array([c[2:] for c in columns], dtype=str),
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    print(f"{len(seen)} cells -> {len(groups)} groups x {len(columns)} classes: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("npz", type=Path)
    args = parser.parse_args()
    prepare(args.csv, args.npz)
