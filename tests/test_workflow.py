import csv
import json
import subprocess
import sys
from dataclasses import FrozenInstanceError
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest
import scrive

# Only example helpers are loaded from the checkout; scrive must be installed.
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))
from prepare_npz import prepare
from review import review


def call_cli(source, target):
    return subprocess.run([sys.executable, "-I", "-m", "scrive.cli", str(source), str(target)],
                          text=True, capture_output=True)


def test_tutorial_and_certificate(tmp_path):
    npz, path = tmp_path / "groups.npz", tmp_path / "queue.json"
    prepare(EXAMPLES / "cells.csv", npz)
    original = npz.read_bytes()
    with pytest.raises(FileExistsError):
        prepare(EXAMPLES / "cells.csv", npz)
    assert original == npz.read_bytes()
    assert call_cli(npz, path).returncode == 0
    before = path.read_bytes()
    failure = call_cli(npz, path)
    assert failure.returncode != 0 and "refusing to overwrite" in failure.stderr
    assert before == path.read_bytes()
    plan = review(npz, path)
    cert = plan.certificate
    assert scrive.__version__ == version("scrive-review") == "1.1.0"
    assert (cert.group_count, cert.class_count, cert.donor_count) == (10, 3, 3)
    assert cert.ordered_group_ids[:2] == ("D3:G4", "D2:G1")
    assert cert.sequence_sha256 == "5652945c04e2fc5e2fcfd29c9190d86a43894f70ad74119c98ab47047bd14db9"
    assert cert.input_sha256 == "5a2bac290d7d382386ae227db2f63c83b4867bb25e5525de51773d7eecf76a9c"
    with pytest.raises(FrozenInstanceError):
        plan.order_indices = ()
    with pytest.raises(FrozenInstanceError):
        cert.ordered_group_ids = ()
    np.testing.assert_allclose(np.cumsum(cert.marginal_gains), cert.objective_values)
    assert np.all(np.diff(cert.objective_values) >= -1e-12)
    assert np.all(np.diff(cert.marginal_gains) <= 1e-10)
    with np.load(npz, allow_pickle=False) as data:
        p, size, ids, donors = (data[k] for k in ("probabilities", "group_sizes", "group_ids", "donor_ids"))
        assert data["class_names"].tolist() == ["T", "B", "myeloid"]
        assert size.sum() == 21
        i = ids.tolist().index("D3:G4")
        np.testing.assert_allclose(p[i], [0.48, 0.12, 0.40])
        assert size[i] == 2 and donors[i] == "D3"
        other = scrive.build_scrive_order(p[::-1], size[::-1], ids[::-1], donors[::-1])
        assert other.certificate == cert
        assert other.order_indices != plan.order_indices
        size[0] += 1
        wrong = tmp_path / "other.npz"
        np.savez(wrong, probabilities=p, group_sizes=size, group_ids=ids, donor_ids=donors)
        with pytest.raises(ValueError, match="saved JSON"):
            review(wrong, path)
    for field in ("order_indices", "ordered_group_ids", "sequence_sha256", "input_sha256", "objective_monotone"):
        changed = json.loads(before)
        target = changed if field == "order_indices" else changed["certificate"]
        target[field] = None
        damaged = tmp_path / f"{field}.json"
        damaged.write_text(json.dumps(changed), encoding="utf-8")
        with pytest.raises(ValueError, match="saved JSON"):
            review(npz, damaged)


@pytest.mark.parametrize("column,value,reason", [
    ("cell_id", "c01", "duplicate cell ID"), ("group_id", "D2:G1", "spans donors"),
    ("donor_id", " ", "unclean ID"), ("p_T", "nan", "normalized posteriors"),
    ("p_T", "-0.1", "normalized posteriors"), ("p_T", "0.4", "normalized posteriors"),
])
def test_bad_cell_table(tmp_path, column, value, reason):
    with (EXAMPLES / "cells.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    rows[1][column] = value
    path = tmp_path / "bad.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=reason):
        prepare(path, tmp_path / "bad.npz")
    assert not (tmp_path / "bad.npz").exists()


@pytest.mark.parametrize("key,value", [
    ("group_ids", [1]), ("donor_ids", [["d"]]), ("group_ids", ["  "]),
    ("group_sizes", [[3]]), ("group_ids", np.array(["g"], dtype=object)),
    ("donor_ids", None),
])
def test_cli_rejects_malformed_npz(tmp_path, key, value):
    arrays = dict(probabilities=[[1.]], group_sizes=[3], group_ids=["g"], donor_ids=["d"])
    if value is None:
        del arrays[key]
    else:
        arrays[key] = value
    src, dst = tmp_path / "bad.npz", tmp_path / "out.json"
    np.savez(src, **arrays)
    assert call_cli(src, dst).returncode != 0
    assert not dst.exists()
