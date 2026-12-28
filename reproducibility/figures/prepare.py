"""Check this public snapshot, optionally combining it with local supplemental inputs."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

BASE = Path(__file__).resolve().parent

def digest(payload):
    return sha256(payload).hexdigest()

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("supplement", nargs="?", type=Path, help="Supplemental_Code_2.zip")
    parser.add_argument("destination", nargs="?", type=Path, help="new directory outside this snapshot")
    args = parser.parse_args()
    if bool(args.supplement) != bool(args.destination):
        parser.error("Specify both paths or neither.")
    sources = {}
    for row in (BASE/"sources.sha256").read_text("utf-8").splitlines():
        expected, name = row.split("  ", 1)
        path = (BASE/name).resolve()
        if BASE not in path.parents or name in sources or digest(path.read_bytes()) != expected:
            raise ValueError("Source mismatch: " + name)
        sources[name] = expected
    if len(sources) != 57 or sum(n.endswith(".py") for n in sources) != 54:
        raise ValueError("Unexpected number of source files.")
    print("Verified", len(sources), "public files.")
    if not args.supplement:
        return
    dest = args.destination.resolve()
    if dest == BASE or BASE in dest.parents or dest.exists():
        raise FileExistsError("Choose a new directory outside the source snapshot.")
    expected = (BASE/"supplement.sha256").read_text("utf-8").split()[0]

    payload = args.supplement.read_bytes()
    if digest(payload) != expected:
        raise ValueError("Not the matching Supplemental Code 2. Use the original ZIP.")
    with ZipFile(BytesIO(payload)) as z:
        names = z.namelist()
        scripts = {n for n in names if n.endswith(".py")}
        if scripts != {n for n in sources if n.endswith(".py")}:
            raise ValueError("Unexpected script inventory.")
        if not set(sources).issubset(names) or len(set(names)) != len(names):
            raise ValueError("Unexpected archive inventory.")
        for name in names:
            if dest not in (dest/name).resolve().parents:
                raise ValueError("Unsafe member path.")
            if name in sources and sources[name] != digest(z.read(name)):
                raise ValueError("Source differs from supplement: " + name)
        dest.mkdir(parents=True)
        for name in names:
            path = dest/name
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = (BASE/name).read_bytes() if name in sources else z.read(name)
            with path.open("xb") as out:
                out.write(payload)
    print("Prepared local figure sources in", dest)

if __name__ == "__main__":
    main()

