"""Verify the tracked checkout and optional companion release files; no network needed."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile


def check(folder,manifest):
    entries=manifest.read_text(encoding="utf-8").splitlines()
    for record in entries:
        digest,name=record.split("  ",1)
        p=folder/name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise SystemExit(f"Missing file or SHA-256 mismatch: {name}")
    print(f"OK: {manifest.name} ({len(entries)} files)")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    check(root,root/"CHECKSUMS.sha256")
    if args.assets:
        check(args.assets,root/"reproducibility/assets.sha256")
        folder=root/"reproducibility/tables"
        notice=(root/"DATA_CREDITS.md").read_bytes()
        expected={s.split("  ",1)[1] for s in (root/"reproducibility/assets.sha256").read_text().splitlines()}
        if {p.name for p in args.assets.iterdir() if p.is_file()}!=expected:
            raise SystemExit("Unexpected attachment list; do not publish a mixed edition.")
        for name in expected:
            with ZipFile(args.assets/name) as z:
                notices=[k for k in z.namelist() if k.split("/")[-1]=="DATA_CREDITS.md"]
                if len(notices)!=1 or z.read(notices[0])!=notice:raise SystemExit(f"Missing or altered credits: {name}")
        with ZipFile(args.assets/"Supplementary_Tables_S1-S5_TSV.zip") as z:
            if set(z.namelist())!={p.name for p in folder.glob("*.tsv")}|{"DATA_CREDITS.md"}:
                raise SystemExit("Table archive inventory differs from the checkout")
            for p in folder.glob("*.tsv"):
                if z.read(p.name)!=p.read_bytes():raise SystemExit(f"Table data mismatch: {p.name}")
        print("OK: repository tables and the reviewed TSV archive match byte for byte")
