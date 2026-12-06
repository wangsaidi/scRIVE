"""Assemble the four public v1.1.0 assets needed by the article scripts, offline."""
from hashlib import sha256
from pathlib import Path
import argparse
from zipfile import ZIP_STORED, ZipFile


ASSETS = {
    "scRIVE_Figures_1-7.zip": "a6f82ada921e0f067984a4517918158c84d48e221b3f4f5cd1a2abae929f0c37",
    "scRIVE_KBS_panel_titles.zip": "86d3b4fd68616713d8dffc2ba1d78339b81bbe7f02bc8dd25e3b30e822c8e4f4",
    "scRIVE_KBS_Supplement_Final_S1-S6.zip": "71cefeb5a562c54f346c4d05784969710370a0a72c59cbf3c598aa447a901faf",
    "scRIVE_S3_inputs.zip": "9b4f5864e6ce992b9a0ace10da717728651f4a0ab425b24d974d0ec2d5b5ac04",
}


def prepare(folder, output):
    data = {name: (folder/name).read_bytes() for name in ASSETS}
    for name, raw in data.items():
        if sha256(raw).hexdigest() != ASSETS[name]:
            raise ValueError(f"Not the recorded v1.1.0 asset: {name}")
    with ZipFile(output, "x", ZIP_STORED) as z:
        for name, raw in data.items():
            z.writestr("release-assets/"+name, raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asset_folder", type=Path)
    p.add_argument("new_zip", type=Path)
    a = p.parse_args()
    prepare(a.asset_folder, a.new_zip)
