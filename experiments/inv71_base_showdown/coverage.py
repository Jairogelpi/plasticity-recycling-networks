"""Cobertura del catálogo de INV-71 y huellas de los datos. NO entrena ni evalúa nada.

El lector CSV recorre filas completas, pero aquí la columna de respuesta no se usa ni se imprime.
Los lectores entregan al final la fila cruda: solo run71.py, ya sellado, toma de ella la respuesta.
Uso: python coverage.py CARPETA   (con 492.zip, 560.zip y 849.zip de archive.ics.uci.edu)
"""
import csv
import datetime as dt
import gzip
import hashlib
import io
import math
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

WET = ("Rain", "Snow", "Drizzle", "Thunderstorm", "Squall")


def table(path, used):
    """Filas sin cabecera; `used` fija posición y nombre de cada columna leída, para no tocar la respuesta."""
    with zipfile.ZipFile(path) as f:
        name = next(n for n in f.namelist() if n.lower().endswith((".csv", ".gz")))
        raw = f.read(name)
    raw = gzip.decompress(raw) if name.endswith(".gz") else raw
    head, *rows = csv.reader(io.StringIO(raw.decode("latin-1")))
    for i, prefix in used.items():
        if not head[i].strip().startswith(prefix):
            raise ValueError(f"{path}: columna {i} es {head[i]!r}, se esperaba {prefix!r}")
    return rows


def seoul(path):
    for r in table(path, {0: "Date", 2: "Hour", 3: "Temperature", 9: "Rainfall", 10: "Snowfall", 12: "Holiday", 13: "Functioning"}):
        if r[13].strip() == "Yes":
            t = dt.datetime.strptime(r[0], "%d/%m/%Y") + dt.timedelta(hours=int(r[2]))
            off = t.weekday() > 4 or r[12].strip() != "No Holiday"
            yield t, off, float(r[3]), float(r[9]) > 0 or float(r[10]) > 0, r


def metro(path):
    rows, seen = table(path, {0: "holiday", 1: "temp", 5: "weather_main", 7: "date_time"}), set()
    holidays = {r[7][:10] for r in rows if r[0].strip() not in ("None", "")}
    for r in rows:
        t, kelvin = dt.datetime.strptime(r[7], "%Y-%m-%d %H:%M:%S"), float(r[1])
        if t not in seen and kelvin >= 200:  # duplicados por hora y ceros de sensor
            seen.add(t)
            yield t, t.weekday() > 4 or r[7][:10] in holidays, kelvin - 273.15, r[5] in WET, r


def tetouan(path):
    for r in table(path, {0: "DateTime", 1: "Temperature", 2: "Humidity"}):
        t = dt.datetime.strptime(r[0], "%m/%d/%Y %H:%M")
        yield t, t.weekday() > 4, float(r[1]), float(r[2]) >= 70, r


def main(folder):
    for name, read, file in (("seoul", seoul, "560.zip"), ("metro", metro, "492.zip"), ("tetouan", tetouan, "849.zip")):
        path = Path(folder) / file
        print(hashlib.sha256(path.read_bytes()).hexdigest(), file)
        x = sorted(read(path))
        month = [r[0].strftime("%Y-%m") for r in x]
        cells = [(r[0].hour, r[1], math.floor(r[2] / 5), r[3]) for r in x]
        cut = month[len(x) // 2]
        seen = {c for c, m in zip(cells, month) if m < cut}
        test = defaultdict(Counter)
        for c, m in zip(cells, month):
            if m >= cut:
                test[m][c] += 1
        served = sum(sum(t.values()) - len(t) for t in test.values())
        new = sum(v - 1 for t in test.values() for c, v in t.items() if c not in seen)
        print(f"{name}: filas={len(x)} train={sum(m < cut for m in month)} corte={cut} meses={len(test)} "
              f"celdas_test={len(set().union(*test.values()))} celda_mes={sum(map(len, test.values()))} "
              f"servidas={served} servidas_en_celda_nueva={new}")
        print("  filas por mes:", dict(Counter(month)))


if __name__ == "__main__":
    main(sys.argv[1])
