"""Build in a disposable source copy; verify the installed wheel from a separate cwd."""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
from datetime import datetime, timezone
from email.parser import BytesParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
# Original release MANIFEST_SHA256.tsv, not hashes inferred from this checkout.
ANCHORS = {
    "LICENSE": "e33f76b9319deb4f1438cecf33741e69ecc3e3393eb73c219938ed3a734d7ac0",
    "provenance/original_citation.cff": "c376b75997f5542708d685703cf8f74cb71fb682a8f9c4990fa58bdd9430db2f",
    "src/scrive_exact/method.py": "2b16b0eb43b32971e9823e7e7d0e5817767243e615598e9b4f5579bfbfbfa115",
    "src/scrive_exact/__init__.py": "28da3a1cdd4e2b4f43b3f3bcf1f65b6d9c75ba61416cc35795ded4f6bde5cf63",
    "provenance/scrive_method_lock_v1.json": "0fe43d89aefd32a2a61f8ff5e2b90fc9556b0fbffb1d6464996b726b7a09f929",
    "provenance/sparse_equivalence_receipt.json": "54c9d6d4840b03da3274985074a0b92ab60b113419eb57296adb14b7ac7b0c9e",
    "tests/test_public_api.py": "cc3f50c709a89294e8984b4954688d09e07a94c24caa58a5d1c997bed630adf7",
    "tests/test_cli.py": "2391260be5667412fbdd5c8820ee1a2a2261e4b2bcc056888b307ece79a62597",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def vpython(folder):
    venv.EnvBuilder(with_pip=True).create(folder)
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def verify(work, wheelhouse):
    require(not work.is_relative_to(ROOT) and not ROOT.is_relative_to(work), "choose an external work directory")
    work.mkdir(exist_ok=True, parents=True)
    require(not any(work.iterdir()), "work directory must be empty")
    env = {k: v for k, v in os.environ.items() if k.upper() not in {"PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE"}}
    env.update(PYTHONNOUSERSITE="1", PYTHONUTF8="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", SOURCE_DATE_EPOCH="1794096000",
               PIP_DISABLE_PIP_VERSION_CHECK="1")

    def run(*args, cwd=work, expected=0):
        result = subprocess.run(list(map(str, args)), cwd=cwd, env=env,
                                capture_output=True, text=True, encoding="utf-8", errors="replace")
        require(result.returncode == expected, f"{args[0]} exited {result.returncode}:\n{result.stdout}\n{result.stderr}")
        return result.stdout.strip()

    for rel, digest in ANCHORS.items():
        require(sha((ROOT / rel).read_bytes()) == digest, f"upstream digest mismatch: {rel}")
    src = work / "source-copy"
    shutil.copytree(ROOT, src, ignore=shutil.ignore_patterns(
        ".git", "qa", ".venv", "__pycache__", ".pytest_cache", "*.egg-info", "build", "dist", "run"))
    require(not (src / "paper").exists() and not (src / "src/scrive_p50").exists(), "paper/development payload")
    dist = work / "artifacts"
    print("Building sdist, then wheel from sdist ...", flush=True)
    builder = vpython(work / "builder")
    run(builder, "-I", "-m", "pip", "install", "build")
    run(builder, "-I", "-m", "build", "--outdir", dist, src)
    wheel, = dist.glob("*.whl")
    sdist, = dist.glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        members = {p.partition("/")[2] for p in archive.getnames()}
        for rel in [*ANCHORS, "CITATION.cff", "docs/TUTORIAL.zh-CN.md", "examples/cells.csv", "examples/review.py"]:
            require(rel in members, f"sdist missing {rel}")
        require(not any(p.startswith(("paper/", "src/scrive_p50/", "qa/")) for p in members), "sdist scope")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        require(set(n.split("/")[0] for n in names) == {
            "scrive", "scrive_exact", "scrive_review-1.1.0.dist-info"}, "unexpected wheel package")
        require(sha(archive.read("scrive_exact/method.py")) == ANCHORS["src/scrive_exact/method.py"], "wheel method")
        meta_file, = [n for n in names if n.endswith("/METADATA")]
        meta = BytesParser().parsebytes(archive.read(meta_file))
        lic, = [n for n in names if n.endswith("/licenses/LICENSE")]
        require(sha(archive.read(lic)) == ANCHORS["LICENSE"], "wheel license")
        require(meta["Version"] == "1.1.0" and meta["License-Expression"] == "BSD-3-Clause"
                and meta.get_all("Provides-Extra") == ["test"], "wheel metadata")

    print("Installing wheel in a new runtime venv; running external tests ...", flush=True)
    runtime = work / "runtime"
    py = vpython(runtime)
    offline = ["--no-index", "--find-links", wheelhouse] if wheelhouse else []
    run(py, "-I", "-m", "pip", "install", *offline, wheel)
    pip_check = run(py, "-I", "-m", "pip", "check")
    suite = work / "consumer"
    suite.mkdir()
    for name in ("examples", "tests"):
        shutil.copytree(src / name, suite / name)
    origin = json.loads(run(py, "-I", "-c",
        "import json, sys, sysconfig, scrive, scrive_exact; from pathlib import Path; "
        "p=Path(sysconfig.get_paths()['purelib']); "
        "print(json.dumps([sys.prefix!=sys.base_prefix, scrive.__version__, "
        "str(Path(scrive.__file__).relative_to(p).as_posix()), "
        "str(Path(scrive_exact.__file__).relative_to(p).as_posix()),str(p.relative_to(sys.prefix).as_posix())]))",
        cwd=suite))
    require(origin[:4] == [True, "1.1.0", "scrive/__init__.py", "scrive_exact/__init__.py"], "installed origins")
    installed = runtime / origin[-1] / "scrive_exact/method.py"
    require(sha(installed.read_bytes()) == ANCHORS["src/scrive_exact/method.py"], "installed core bytes")
    cli = py.with_name("scrive-order.exe" if os.name == "nt" else "scrive-order")
    prep = run(py, "-I", "examples/prepare_npz.py", "examples/cells.csv", "run/groups.npz", cwd=suite)
    api = run(py, "-I", "examples/review.py", "run/groups.npz", cwd=suite)
    run(cli, "run/groups.npz", "run/queue.json", cwd=suite)
    check = run(py, "-I", "examples/review.py", "run/groups.npz", "--check", "run/queue.json", cwd=suite)
    queue = suite / "run/queue.json"
    artifact_sha = sha(queue.read_bytes())
    run(cli, "run/groups.npz", "run/queue.json", cwd=suite, expected=1)
    require(artifact_sha == sha(queue.read_bytes()), "overwrite changed existing bytes")
    require(check == "saved JSON matches full API replay\n" + api, "CLI/Python parity")
    snippets = {}
    for doc in ("README.md", "docs/TUTORIAL.zh-CN.md"):
        code, = re.findall(r"^```python\n(.*?)^```", (src / doc).read_text(encoding="utf-8"), re.S | re.M)
        snippets[doc] = run(py, "-I", "-c", code, cwd=suite)
        require("D3:G4" in snippets[doc] and "D2:G1" in snippets[doc], f"example prefix: {doc}")
    run(py, "-I", "-m", "pip", "install", *offline, "pytest>=8")
    run(py, "-I", "-m", "pip", "check")
    tests = run(py, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", cwd=suite)
    # Do not include usernames, absolute machine paths or file:// install URLs in receipts.
    print(tests.splitlines()[-1], flush=True)
    deps = json.loads(run(py, "-I", "-m", "pip", "list", "--format=json"))
    data = json.loads(queue.read_bytes())
    proof = {
        "status": "passed", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "distribution": meta["Name"], "version": meta["Version"], "license": meta["License-Expression"],
        "python": platform.python_version(), "platform": [platform.system(), platform.release(), platform.machine()],
        "build_frontend": run(builder, "-I", "-c", "import build; print(build.__version__)"),
        "build": "PEP 517 isolated build: source copy -> sdist -> wheel",
        "source_date_epoch": env["SOURCE_DATE_EPOCH"], "upstream_sha256": ANCHORS,
        "artifacts_sha256": {a.name: sha(a.read_bytes()) for a in (sdist, wheel)},
        "wheel_files": sorted(names), "runtime_venv": origin[0], "installed_under_site_packages": origin[2:4],
        "installed_method_sha256": sha(installed.read_bytes()),
        "pip_check": pip_check, "installed_packages_including_test_tools": deps,
        "external_cwd": "consumer (examples and tests only; no src; isolated interpreter)",
        "pytest": tests.splitlines()[-1], "executed_doc_snippets": snippets,
        "csv_to_npz": prep, "full_api_replay": check, "repeat_cli_exit": 1, "queue_unchanged": True,
        "fixture_files_sha256": {p.name: sha(p.read_bytes()) for p in (
            suite / "examples/cells.csv", suite / "run/groups.npz", queue)},
        "certificate": data["certificate"], "order_indices": data["order_indices"],
    }
    (work / "verification.json").write_text(json.dumps(proof, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Proof: {work / 'verification.json'}\nDistributions: {dist}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="empty external directory to keep artifacts/venvs")
    parser.add_argument("--wheelhouse", type=Path, help="optional runtime + pytest dependency wheel directory")
    args = parser.parse_args()
    verify((args.work or Path(tempfile.mkdtemp(prefix="scrive-qa-"))).resolve(),
           args.wheelhouse.resolve() if args.wheelhouse else None)
