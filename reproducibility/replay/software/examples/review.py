"""Run the public Python API; optionally replay and validate a saved CLI result."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scrive import build_scrive_order


def canonical(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True, allow_nan=False)


def review(npz, saved=None):
    with np.load(npz, allow_pickle=False) as data:
        p, sizes = data["probabilities"], data["group_sizes"]
        ids, donors = data["group_ids"].tolist(), data["donor_ids"].tolist()
    plan = build_scrive_order(p, sizes, ids, donors)
    cert = plan.certificate
    order = cert.ordered_group_ids
    if sorted(plan.order_indices) != list(range(len(ids))) or tuple(ids[i] for i in plan.order_indices) != order:
        raise ValueError("indices do not map bijectively to input IDs")
    if set(order) != set(ids) or len(set(order)) != len(ids):
        raise ValueError("incomplete or duplicated group IDs")
    digest = hashlib.sha256(canonical(order).encode("utf-8")).hexdigest()
    if digest != cert.sequence_sha256:
        raise ValueError("ordered-ID digest mismatch")
    if not (cert.all_groups_emitted_once and cert.objective_monotone and cert.greedy_marginals_nonincreasing):
        raise ValueError("queue certificate failed")
    if saved is not None:
        # Replay is intentionally strict: compare every field, including both digests.
        expected = dict(schema_version="1.0", order_indices=plan.order_indices, certificate=asdict(cert))
        if canonical(json.loads(Path(saved).read_text(encoding="utf-8"))) != canonical(expected):
            raise ValueError("saved JSON does not match the replayed plan and certificate")
        print("saved JSON matches full API replay")
    by_id = dict(zip(ids, zip(donors, sizes)))
    budget = (len(ids) + 4) // 5
    print(f"input_sha256:    {cert.input_sha256}\nsequence_sha256: {digest}")
    print(f"review {budget}/{len(ids)} groups (ceil of 20%)")
    print("rank\tgroup_id\tdonor_id\tcells")
    for rank, gid in enumerate(order[:budget], 1):
        donor, size = by_id[gid]
        print(f"{rank}\t{gid}\t{donor}\t{size}")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path)
    parser.add_argument("--check", type=Path, metavar="QUEUE_JSON")
    args = parser.parse_args()
    review(args.npz, args.check)
