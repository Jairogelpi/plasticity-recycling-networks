"""Auditor de INV-72. Vuelve a leer las respuestas, recalcula errores desde las predicciones y aplica la regla.

Uso: python audit72.py DATOS RESULTADOS. Comparte con run72 los grupos; las respuestas de los CSV se releen por nombre.
"""
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

import run72

CRITERIA = {  # a) no llega gratis, b) regla estable y desconocida, c) error silencioso caro. Fijado antes de ejecutar.
    "sarcos": (False, True, True), "red_electrica": (True, False, True), "central": (False, True, False),
    "nox": (True, False, True), "superconductor": (True, True, True), "proteina": (True, True, True)}


COLUMNS = {"red_electrica": ("471.zip", ["Data_for_UCI_named.csv"], "stab"),
           "nox": ("551.zip", [f"gt_{y}.csv" for y in range(2011, 2016)], "NOX"),
           "superconductor": ("464.zip", ["train.csv"], "critical_temp"), "proteina": ("265.zip", ["CASP.csv"], "RMSD")}


def by_name(data, name):
    file, parts, column = COLUMNS[name]
    with zipfile.ZipFile(Path(data) / file) as z:
        return np.array([float(r[column]) for p in parts for r in csv.DictReader(io.TextIOWrapper(z.open(p), encoding="utf-8-sig"))])


def main(data, results):
    invalid, out = [], {}
    for name in run72.CONTROLS + run72.REAL:
        x, y, group, temporal = run72.panel(name, data)
        if name in COLUMNS and not np.array_equal(by_name(data, name), y):
            invalid.append(f"{name}: respuesta distinta de la fuente")
        rmse, cero, r2 = {a: [] for a in run72.ARMS}, [], []
        for s in range(10):
            row, z = json.loads(Path(results, f"{name}-{s}.json").read_text()), np.load(Path(results, f"{name}-{s}.npz"))
            parts = [set(group[z[k]].tolist()) for k in ("fit", "val", "test")]
            if parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]:
                invalid.append(f"{name}-{s}: grupos compartidos")
            if temporal and not max(parts[0]) < min(parts[1]) <= max(parts[1]) < min(parts[2]):
                invalid.append(f"{name}-{s}: orden temporal")
            yt = y[z["test"]]
            for a in run72.ARMS:
                e = float(np.sqrt(np.mean((z[a].astype(float) - yt) ** 2)))
                if abs(e - row["arms"][a]["rmse"]) > 1e-4 * max(e, yt.std()):
                    invalid.append(f"{name}-{s}-{a}: error no reproducido")
                rmse[a].append(e)
            r2.append(1 - rmse["red"][-1] ** 2 / yt.var())
            cero.append(row["cero"])
            if not (np.median(row["cero"]) < 0.05 and max(row["cero"]) < r2[-1]):
                invalid.append(f"{name}-{s}: cero pasos (máx {max(row['cero']):.3f}, red {r2[-1]:.3f})")
        mean = {a: float(np.mean(v)) for a, v in rmse.items()}
        best = min(run72.RIVALS, key=mean.get)
        wins = int((np.array(rmse["red"]) < np.min([rmse[a] for a in run72.RIVALS], axis=0)).sum())
        gain = 1 - mean["red"] / mean[best]
        d = bool(gain >= 0.10 and wins >= 8)
        abc = CRITERIA.get(name)
        out[name] = {"rmse": mean, "mejor_rival": best, "ganancia": gain, "semillas": wins, "r2_red": float(np.mean(r2)),
                     "cero_max": float(np.max(cero)), "abc": abc, "d": d, "aceptado": bool(abc and all(abc) and d)}
    if not out["control_red"]["d"] or out["control_arbol"]["d"]:
        invalid.append("el cribado no distingue sus controles")
    final = {"invalid": invalid, "paneles": out, "casos": [k for k, v in out.items() if v["aceptado"]]}
    Path(results, "decision.json").write_text(json.dumps(final, indent=1), encoding="utf-8")
    print("invalid", invalid, "\ncasos", final["casos"])
    for k, v in out.items():
        print(k, {a: round(e, 4) for a, e in v["rmse"].items()}, v["mejor_rival"], f"{v['ganancia']:+.3f}", v["semillas"], "d" if v["d"] else "-", f"R2 {v['r2_red']:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
