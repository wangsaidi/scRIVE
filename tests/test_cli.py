from __future__ import annotations

import json
import subprocess
import sys

import numpy as np


def test_cli_writes_certificate(tmp_path) -> None:
    input_path = tmp_path / "input.npz"
    output_path = tmp_path / "output.json"
    np.savez(
        input_path,
        probabilities=np.array([[0.8, 0.2], [0.2, 0.8], [0.55, 0.45]]),
        group_sizes=np.array([20, 21, 22]),
        group_ids=np.array(["g0", "g1", "g2"]),
        donor_ids=np.array(["d0", "d1", "d0"]),
    )
    subprocess.run(
        [sys.executable, "-m", "scrive.cli", str(input_path), str(output_path)],
        check=True,
    )
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert len(payload["order_indices"]) == 3
    assert payload["certificate"]["all_groups_emitted_once"] is True

