"""Download the public UCI files and verify them against the frozen manifest."""
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

folder = Path("data/downloads/public_benchmarks/inv60")
folder.mkdir(exist_ok=True, parents=True)
sources = {
    "165/concrete+compressive+strength": ["165.zip"],
    "291/airfoil+self+noise": ["291.zip"],
    "243/yacht+hydrodynamics": ["243.zip"],
    "242/energy+efficiency": ["ENB2012_data.xlsx"],
    "186/wine+quality": ["winequality-red.csv", "winequality-white.csv"],
}
expected = {name: digest for digest, name in
            (line.split() for line in Path("research/INV-60/data.sha256").read_text().splitlines())}
for slug, files in sources.items():
    archive = None
    for name in files:
        dest = folder / name
        if dest.exists():
            data = dest.read_bytes()
        else:
            if archive is None:
                with urlopen("https://archive.ics.uci.edu/static/public/" + slug + ".zip", timeout=60) as response:
                    archive = response.read()
            data = archive if name.endswith(".zip") else ZipFile(io.BytesIO(archive)).read(name)
        if hashlib.sha256(data).hexdigest() != expected[name]:
            raise ValueError(f"Different UCI file: {name}")
        if not dest.exists():
            dest.write_bytes(data)
        print(name, "OK")
