"""
Backtest antes/después de las fechas especiales (24/12, 31/12, 2/1) y de la
ventana de fin de año como referencia, corriendo la Mesa completa (base ingenua,
corte = sábado anterior a cada semana, sin fuga).

"Antes" = el código de la referencia git `--ref` (se extrae a una carpeta
temporal); "después" = este árbol, con y sin ventana de fin de año.

    python scripts/backtest_fechas_especiales.py --ref origin/test \
        --datos Antioquia=ruta/datos.csv --datos Atlantico=data/raw/Atlantico/datos.csv
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import subprocess
import sys
import tarfile
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PERFILES = {"defecto": None, "jamer": "jamer"}
CLAVES = ["ucp", "perfil", "fecha"]


def evaluar(raiz: Path, datos: dict, desde: int, variantes: dict) -> list:
    """Filas (variante, ucp, perfil, fecha) con la energía y el error del código en `raiz`."""
    sys.path[:0] = [str(raiz), str(raiz / "scripts")]
    import backtest_adjustments as bta
    from src.adjustments import data, perfiles, pipeline

    logging.disable(logging.WARNING)
    filas = []
    for ucp, ruta in datos.items():
        hist = data.normalizar_historico(pd.read_csv(ruta), ucp=ucp)
        reales = data.curvas_reales(hist)
        festivos = data.festivos_colombia(range(int(hist["fecha"].dt.year.min()) - 1, date.today().year + 2))
        validas = set(reales)
        lunes = date(desde, 1, 1)
        lunes += timedelta(days=(7 - lunes.weekday()) % 7)
        ultimo = date.fromisoformat(max(validas))
        while lunes + timedelta(days=6) <= ultimo:
            dias = [lunes + timedelta(days=i) for i in range(7)]
            if all(d.isoformat() in validas for d in dias):
                for variante, extras in variantes.items():
                    ctx = bta.construir_contexto(ucp, lunes, hist, festivos)
                    ctx.extras.update(extras)
                    provider = bta.con_cache(bta.proveedor_ingenuo(ctx.historico))
                    for nombre, perfil in PERFILES.items():
                        records = pipeline.run_pipeline(ctx, provider, params=perfiles.expandir(perfil, None))
                        curvas = records[-1].result.curves
                        for d in dias:
                            f = d.isoformat()
                            if f not in curvas:
                                continue
                            p, r = np.asarray(curvas[f], dtype=float), reales[f]
                            filas.append({
                                "variante": variante, "ucp": ucp, "perfil": nombre, "fecha": f,
                                "semana": lunes.isoformat(), "festivo": f in set(festivos),
                                "energia": float(p.sum()),
                                "err": float(abs(p.sum() / r.sum() - 1) * 100),
                                "sesgo": float((p.sum() / r.sum() - 1) * 100),
                                "wape": float(np.abs(p - r).sum() / r.sum() * 100),
                                "curva": [round(float(x), 6) for x in p],
                            })
            lunes += timedelta(days=7)
    return filas


def grupo(f: str, festivo: bool) -> str:
    # solo lo llama el árbol actual (el de `--ref` puede no tener el módulo)
    from src.prediction.fechas_especiales import VENTANA_FIN_ANIO, en_ventana, motivo_fecha

    d = date.fromisoformat(f)
    motivo = motivo_fecha(d)
    if motivo:
        return {"24_dic": "1. 24/12", "31_dic": "2. 31/12", "02_ene": "3. 02/01"}[motivo]
    if festivo:
        return "8. festivos"
    if en_ventana(d, VENTANA_FIN_ANIO):
        return "4. resto de la ventana"
    if d.month == 1:
        return "5. enero 7-31"
    if d.month == 2 and d.day <= 15:
        return "6. 1-15 feb"
    return "7. resto del año"


def _antes(ref: str, args: argparse.Namespace, tmp: Path) -> list:
    tar = subprocess.run(["git", "-C", str(ROOT), "archive", ref, "src", "scripts"],
                         check=True, capture_output=True).stdout
    base = tmp / "base"
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(base)
    salida = tmp / "antes.json"
    cmd = [sys.executable, str(Path(__file__).resolve()), "--raiz", str(base), "--volcar", str(salida),
           "--desde", str(args.desde)]
    for x in args.datos:
        cmd += ["--datos", x]
    subprocess.run(cmd, check=True, cwd=str(base))
    return json.loads(salida.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", action="append", required=True, metavar="UCP=CSV")
    ap.add_argument("--ref", default="origin/test", help="referencia git del 'antes'")
    ap.add_argument("--desde", type=int, default=2022)
    ap.add_argument("--raiz", help=argparse.SUPPRESS)
    ap.add_argument("--volcar", help=argparse.SUPPRESS)
    args = ap.parse_args()
    datos = {u: str(Path(p).resolve()) for u, p in (x.split("=", 1) for x in args.datos)}
    args.datos = [f"{u}={p}" for u, p in datos.items()]

    if args.volcar:
        filas = evaluar(Path(args.raiz), datos, args.desde, {"antes": {}})
        Path(args.volcar).write_text(json.dumps(filas), encoding="utf-8")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        antes = _antes(args.ref, args, Path(tmp))
    sys.path.insert(0, str(ROOT))
    from src.prediction.fechas_especiales import VENTANA_FIN_ANIO

    despues = evaluar(ROOT, datos, args.desde, {
        "sin_ventana": {"ventana_fin_anio": None},
        "con_ventana": {"ventana_fin_anio": VENTANA_FIN_ANIO},
    })
    df = pd.DataFrame(antes + despues)
    df["grupo"] = [grupo(f, x) for f, x in zip(df["fecha"], df["festivo"])]
    orden = ["antes", "sin_ventana", "con_ventana"]
    for metrica, titulo in (("err", "Error absoluto medio de energía diaria (%)"),
                            ("sesgo", "Sesgo medio de energía (%)"), ("wape", "WAPE horario medio (%)")):
        t = df.pivot_table(index=["ucp", "perfil", "grupo"], columns="variante", values=metrica, aggfunc="mean")[orden]
        n = df.pivot_table(index=["ucp", "perfil", "grupo"], columns="variante", values=metrica, aggfunc="count")
        for v in orden:
            t[f"n_{v}"] = n[v]
        print(f"\n## {titulo}\n\n{t.round(2).to_string()}")

    print("\n## Días que cambian respecto de 'antes' (curva distinta)\n")
    base = df[df.variante == "antes"].set_index(CLAVES)
    for variante in orden[1:]:
        v = df[df.variante == variante].set_index(CLAVES)
        j = v.join(base[["curva"]], rsuffix="_antes", how="inner")
        cambia = np.array([not np.allclose(a, b, rtol=0, atol=1e-3) for a, b in zip(j["curva"], j["curva_antes"])])
        j = j[cambia].reset_index()
        print(f"{variante}: {len(j)} de {len(v)} días-perfil")
        for (ucp, g), x in j.groupby(["ucp", "grupo"]):
            print(f"  {ucp} {g}: {len(x)}")
        for g, titulo in (("7. resto del año", "corrientes del resto del año"), ("8. festivos", "festivos")):
            fechas = sorted(set(j[j.grupo == g].fecha))
            if fechas:
                print(f"  {titulo} que cambian ({len(fechas)} fechas): {fechas}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
