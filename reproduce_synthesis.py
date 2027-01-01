# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["numpy==2.2.6", "scipy==1.15.3", "scikit-learn==1.7.2", "xgboost-cpu==3.2.0"]
# ///
"""Comprueba INV-60, 70, 71 y 72 desde un clon limpio, sin entrenar. Uso: uv run reproduce_synthesis.py"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/downloads/sintesis"
UCI = "https://archive.ics.uci.edu/static/public"
URLS = {
    "492.zip": f"{UCI}/492/metro+interstate+traffic+volume.zip",
    "560.zip": f"{UCI}/560/seoul+bike+sharing+demand.zip",
    "849.zip": f"{UCI}/849/power+consumption+of+tetouan+city.zip",
    "265.zip": f"{UCI}/265/physicochemical+properties+of+protein+tertiary+structure.zip",
    "294.zip": f"{UCI}/294/combined+cycle+power+plant.zip",
    "464.zip": f"{UCI}/464/superconductivty+data.zip",
    "471.zip": f"{UCI}/471/electrical+grid+stability+simulated+data.zip",
    "551.zip": f"{UCI}/551/gas+turbine+co+and+nox+emission+data+set.zip",
    "sarcos_inv.mat": "http://www.gaussianprocess.org/gpml/data/sarcos_inv.mat"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*args, cwd=ROOT):
    elan = str(Path.home() / ".elan/bin")
    env = {**os.environ, "PYTHONUTF8": "1", "PATH": os.environ["PATH"] + os.pathsep + elan}
    return subprocess.run(list(map(str, args)), cwd=cwd, env=env, capture_output=True, text=True, encoding="utf-8")


def data():
    DATA.mkdir(parents=True, exist_ok=True)
    for inv in ("INV-71", "INV-72"):
        for line in (ROOT / "research" / inv / "data.sha256").read_text().split("\n"):
            if line.strip():
                digest, name = line.replace("*", "").split()
                if not (DATA / name).exists():
                    urlretrieve(URLS[name], DATA / name)
                if sha(DATA / name) != digest:
                    return False
    return True


def same(a, b):
    """Igualdad con tolerancia numérica: los últimos decimales dependen del sistema."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a == b or abs(a - b) <= 1e-6 * max(1, abs(a))
    return a == b


def audit(inv, script, *extra):
    path = ROOT / "research" / inv / "results/decision.json"
    saved = path.read_bytes()
    try:
        res = run(sys.executable, ROOT / script, DATA, path.parent, *extra)
        return res.returncode == 0 and same(json.loads(saved), json.loads(path.read_bytes()))
    finally:
        path.write_bytes(saved)


def seal(inv, prefixes):
    lines = (ROOT / "research" / inv / "SEAL.sha256").read_text().split("\n")
    pairs = [l.replace("*", "").split() for l in lines if l.strip()]
    return all(sha(ROOT / name) == digest for digest, name in pairs if name.startswith(prefixes))


if __name__ == "__main__":
    lake = shutil.which("lake") or shutil.which("lake", path=str(Path.home() / ".elan/bin"))
    lean = ROOT / "theory/lean"
    checks = {
        "Datos públicos y sus huellas": data,
        "Sello de INV-71": lambda: seal("INV-71", ("research/", "experiments/inv71")),
        "Sello de INV-72": lambda: seal("INV-72", ("research/", "experiments/")),
        "INV-60: auditoría": lambda: run(sys.executable, ROOT / "experiments/inv60_differential_knowledge/audit.py").returncode == 0,
        "INV-71: errores, política y decisión": lambda: audit("INV-71", "experiments/inv71_base_showdown/audit71.py"),
        "INV-72: errores y decisión": lambda: audit("INV-72", "experiments/inv72_problem_screen/audit72.py"),
        "INV-70: teoremas en Lean": (lambda: run(lake, "build", cwd=lean).returncode == 0
                                     and run(sys.executable, lean / "audit64.py", cwd=lean).returncode == 0) if lake else None}
    failed = 0
    for name, check in checks.items():
        ok = None if check is None else check()
        failed += ok is False
        print({True: "OK     ", False: "FALLA  ", None: "OMITIDO"}[ok], name, flush=True)
    print("\nTodo lo comprobado coincide." if not failed else f"\n{failed} comprobaciones fallan.")
    sys.exit(bool(failed))
