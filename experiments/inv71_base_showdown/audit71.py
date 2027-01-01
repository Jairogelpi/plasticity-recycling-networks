"""Auditor de INV-71. No importa run71, coverage ni la biblioteca: relee los datos, vuelve a simular
la política desde las tablas guardadas y calcula las decisiones del preregistro.

Uso: python audit71.py DATOS RESULTADOS [CARPETA_LEAN]
"""
import ast
import csv
import datetime as dt
import gzip
import io
import json
import math
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

CAP, CPU, SEEDS = 65536, 60, range(10)
PANELS = ("seoul", "metro", "tetouan")
BASES = ("R", "D", "X", "M", "K")


def raw(folder, name):
    """Lector independiente por NOMBRE de columna. Devuelve {(fecha): (celda, respuesta)}."""
    def rows(file, gz=False):
        with zipfile.ZipFile(Path(folder) / file) as z:
            data = z.read(next(n for n in z.namelist() if n.endswith("gz" if gz else "csv")))
        text = (gzip.decompress(data) if gz else data).decode("latin-1")
        r = csv.DictReader(io.StringIO(text))
        r.fieldnames = [f.strip() for f in r.fieldnames]
        return list(r)

    out = []
    if name == "seoul":
        for r in rows("560.zip"):
            if r["Functioning Day"].strip() == "No":
                continue
            day, month, year = map(int, r["Date"].split("/"))
            t = dt.datetime(year, month, day, int(r["Hour"]))
            temp = next(v for k, v in r.items() if k.startswith("Temperature"))
            wet = any(float(v) > 0 for k, v in r.items() if k.startswith(("Rainfall", "Snowfall")))
            out.append((t, t.weekday() in (5, 6) or r["Holiday"].strip() == "Holiday", float(temp), wet, r["Rented Bike Count"]))
    elif name == "metro":
        data = rows("492.zip", True)
        free = {r["date_time"].split(" ")[0] for r in data if r["holiday"].strip() not in ("", "None")}
        done = set()
        for r in data:
            t = dt.datetime.fromisoformat(r["date_time"])
            if float(r["temp"]) < 200 or t in done:
                continue
            done.add(t)
            wet = r["weather_main"] in {"Rain", "Snow", "Drizzle", "Thunderstorm", "Squall"}
            out.append((t, t.weekday() in (5, 6) or r["date_time"].split(" ")[0] in free, float(r["temp"]) - 273.15, wet, r["traffic_volume"]))
    else:
        for r in rows("849.zip"):
            date, clock = r["DateTime"].split(" ")
            m, d, y = map(int, date.split("/"))
            h, mi = map(int, clock.split(":")[:2])
            t = dt.datetime(y, m, d, h, mi)
            out.append((t, t.weekday() in (5, 6), float(r["Temperature"]), float(r["Humidity"]) >= 70, r["Zone 1 Power Consumption"]))
    out.sort(key=lambda r: r[0])
    month = [r[0].year * 12 + r[0].month for r in out]
    cut = month[len(out) // 2]
    return [(m, r[0].hour + 24 * (int(r[1]) + 2 * (int(r[3]) + 2 * (math.floor(r[2] / 5) + 10))),
             round(1000 * math.log1p(float(r[4])))) for m, r in zip(month, out) if m >= cut]


def simulate(month, cell, y, ask, base, tau, size):
    """Reimplementación mínima de la política, con el tope de bytes del preregistro."""
    known, rows, labels, pred = [], [], [], {}
    all_months = sorted(set(month))
    for k, m in enumerate(all_months):
        idx = [i for i in range(len(y)) if month[i] == m]
        consult = {cell[i]: y[i] for i in idx if ask[i]}
        now = {c: consult.get(c, base[c]) for c in known}
        labels.append(sum(c in consult for c in known))
        left = len(all_months) - k
        for i in idx:
            if ask[i]:
                continue
            c = cell[i]
            pred[i] = now.get(c, base[c])
            if c not in now and abs(y[i] - base[c]) > tau:
                used = size + 20 + sum(4 + 8 * len(r) for r in rows) + 4 * left + (len(known) + 1) * (4 + 8 * left)
                if used <= CAP:
                    known.append(c)
                    now[c] = y[i]
        rows.append([now[c] for c in known])
    return pred, labels, known, rows


def lean(folder, trace, base, known, rows):
    """Ejecuta la definición demostrada sobre lo que llegó a la biblioteca."""
    used = sorted({c for t in trace for c in [k for k, _ in t["ask"]] + [k for k, _ in t["uses"]]})
    at = {c: i for i, c in enumerate(used)}
    words = [200, len(used), *(base[c] for c in used), len(trace)]
    for t in trace:
        ask = dict(t["ask"])
        words += [ask.get(c, base[c]) for c in used] + [len(t["uses"])]
        words += [w for c, v in t["uses"] for w in (at[c], v)]
    res = subprocess.run(["lake", "exe", "cprncheck", "online"], cwd=folder, input=" ".join(map(str, words)),
                         capture_output=True, text=True, check=True).stdout
    k, r, _, mistakes = ast.literal_eval(res.strip().splitlines()[-1])
    return [used[i] for i in k] == known and r == rows and mistakes == len(known)


def compare(own, rivals, scored, seed=7199):
    """own [semilla, mes], rivals {nombre: [semilla, mes]}. Mejora frente al mejor rival y su IC95."""
    total = scored.sum()
    mine, names = own.mean(0), list(rivals)
    others = np.array([rivals[n].mean(0) for n in names])
    best = int(others.sum(1).argmin())
    draw = np.random.default_rng(seed).integers(len(scored), size=(10000, len(scored)))
    boot = 1 - mine[draw].sum(1) / others[:, draw].sum(2).min(0)
    wins = int((own.sum(1) < np.min([rivals[n].sum(1) for n in names], axis=0)).sum())
    low, high = np.percentile(boot, [2.5, 97.5])
    gain = 1 - mine.sum() / others[best].sum()
    return {"J": mine.sum() / total, "best_rival": names[best], "J_rival": others[best].sum() / total, "gain": gain,
            "ci95": [low, high], "seed_wins": wins, "win": bool(gain >= 0.10 and low > 0 and wins >= 8),
            "lose": bool(gain < -0.05)}


def main(data, results, lean_dir=None):
    results = Path(results)
    invalid, table, verdict, second = [], {}, {}, {}
    for name in PANELS:
        runs = [json.loads((results / f"{name}-{s}.json").read_text()) for s in SEEDS]
        truth = raw(data, name)
        for s in SEEDS:
            z = {k: v for k, v in np.load(results / f"{name}-{s}.npz").items()}
            month, cell, y = (z[k].tolist() for k in ("month", "cell", "y"))
            if list(zip(month, cell, y)) != truth:
                invalid.append(f"{name}-{s}: datos distintos de la fuente")
            seen, ask = set(), []
            for key in zip(month, cell):
                ask.append(key not in seen)
                seen.add(key)
            if ask != z["ask"].tolist():
                invalid.append(f"{name}-{s}: consulta mal marcada")
            arms, scored = runs[s]["tau"]["200"]["arms"], ~np.array(ask)
            order = sorted(set(month))
            for arm, a in arms.items():
                bad = (np.abs(z[f"pred_{arm}"] - z["y"]) > 200) & scored
                if [int(bad[z["month"] == m].sum()) for m in order] != a["fails"]:
                    invalid.append(f"{name}-{s}-{arm}: fallos no coinciden")
                if arm.endswith("+lib"):
                    base = z[f"base_{arm[0]}"].tolist()
                    pred, labels, known, rows = simulate(month, cell, y, ask, base, 200, a["base_bytes"])
                    if labels != a["labels"] or len(known) != a["known"] or any(z[f"pred_{arm}"][i] != p for i, p in pred.items()):
                        invalid.append(f"{name}-{s}-{arm}: la simulación independiente difiere")
                    if s == 0 and arm == "N+lib" and lean_dir:
                        trace = json.loads((results / f"{name}-trace.json").read_text())
                        if not lean(lean_dir, trace, base, known, rows):
                            invalid.append(f"{name}: difiere de Lean")
            yt = z["y"][scored]
            r2 = 1 - ((z["base_Z"][z["cell"]][scored] - yt) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
            if r2 >= 0.05:
                invalid.append(f"{name}-{s}: cero pasos con R2 {r2:.3f}")
            n = arms["N+lib"]
            if n["false_accepts"] or arms["Z+lib"]["false_accepts"] or not n["neg_checks"]:
                invalid.append(f"{name}-{s}: control de programa falso")
            if n["certified"] and not (n["verified"] and n["reload_ok"]):
                invalid.append(f"{name}-{s}: certificado o recarga")
        if runs[0]["no_leak"] is not True:
            invalid.append(f"{name}: fuga temporal")

        def costs(tau, price):
            t = [r["tau"][tau] for r in runs]
            c = {a: np.array([np.array(x["arms"][a]["fails"]) + price * np.array(x["arms"][a]["labels"]) for x in t], float)
                 for a in t[0]["arms"]}
            star = np.array([c[x["star"] + "+lib"][i] for i, x in enumerate(t)])
            return c, star, np.array(t[0]["scored"]), [x["star"] for x in t]

        def tests(tau="200", price=1.0):
            c, star, scored, _ = costs(tau, price)
            lib = {b + "+lib": c[b + "+lib"] for b in BASES}
            rest = {k: c[k] for k in "GOUF"}
            h1, h2 = compare(c["N+lib"], lib, scored), compare(star, rest, scored)
            h3 = compare(c["N+lib"], {**lib, **rest}, scored)
            return h1, h2, h3

        h1, h2, h3 = tests()
        n = [r["tau"]["200"]["arms"]["N+lib"] for r in runs]
        over = any(a["bytes"] > CAP or a["cpu"] > CPU for a in n)
        linear = sum(a["width"] == 0 for a in n) > 5
        h1["win"] = h1["win"] and not over and not linear
        h1["lose"] = h1["lose"] or over
        h3["half"] = bool(h3["J"] <= 0.5 * h3["J_rival"]) and not over
        verdict[name] = {"H1": h1, "H2": h2, "H3": h3, "N_over_budget": over, "N_linear": linear}
        second[name] = {f"tau{t}_consulta{p}": [x["gain"] for x in tests(t, p)[:2]]
                        for t, p in (("200", 0.25), ("100", 1.0), ("350", 1.0))}
        c, _, scored, stars = costs("200", 1.0)
        table[name] = {"B*": stars, "arms": {a: {
            "J": float(v.mean(0).sum() / scored.sum()), "J_min": float(v.sum(1).min() / scored.sum()), "J_max": float(v.sum(1).max() / scored.sum()),
            **{k: float(np.mean([np.sum(r["tau"]["200"]["arms"][a][k]) for r in runs])) for k in ("fails", "labels", "fails_new_cells")},
            "bytes_max": max(r["tau"]["200"]["arms"][a]["bytes"] for r in runs), "cpu_max": max(r["tau"]["200"]["arms"][a]["cpu"] for r in runs),
            **{k: float(np.mean([r["tau"]["200"]["arms"][a][k] for r in runs])) for k in ("S", "known", "blocked", "base_r2") if k in runs[0]["tau"]["200"]["arms"][a]},
        } for a, v in c.items()}, "N_certified": sum(a["certified"] for a in n)}
    passed = {h: sum(v[h]["win"] for v in verdict.values()) >= 2 and not any(v[h]["lose"] for v in verdict.values()) for h in ("H1", "H2")}
    passed["H3"] = sum(v["H3"]["half"] for v in verdict.values()) >= 2
    out = {"invalid": invalid, "passed": passed, "verdict": verdict, "secondary": second, "table": table}
    (results / "decision.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({"invalid": invalid[:20], "n_invalid": len(invalid), "passed": passed}, indent=1))
    for name, v in verdict.items():
        for h in ("H1", "H2", "H3"):
            print(name, h, json.dumps(v[h], default=lambda x: round(float(x), 4)))
    return out


if __name__ == "__main__":
    main(*sys.argv[1:])
