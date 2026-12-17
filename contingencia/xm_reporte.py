"""
Reporte semanal de pronóstico en formato XM (Excel VECTORIAL + TXT).

Es la misma lógica que `generateXlsxToFolder` / `generateTxtToFolder` del
backend Node (backend/src/utils/reportGenerator.js), reescrita en Python para
poder generar el reporte SIN la plataforma web. Si se cambia el formato allá,
hay que cambiarlo acá.

Funciones puras (sin red ni base de datos): reciben el pronóstico, los factores
de potencia y los festivos y devuelven/escriben los archivos.
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

MESES = [
    "ENERO", "FEBRERO", "MARZO", "ABRIL", "MAYO", "JUNIO", "JULIO",
    "AGOSTO", "SEPTIEMBRE", "OCTUBRE", "NOVIEMBRE", "DICIEMBRE",
]

# Un registro del pronóstico: {"fecha": "YYYY-MM-DD", "p1": float, ..., "p24": float}
Registro = Mapping[str, object]


def _a_fecha(valor) -> date:
    if isinstance(valor, datetime):
        return valor.date()
    if isinstance(valor, date):
        return valor
    texto = str(valor).strip()
    for formato in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(texto[:10], formato).date()
        except ValueError:
            continue
    raise ValueError(f"Fecha no reconocida: {valor!r}")


def _numero(valor) -> float:
    try:
        n = float(str(valor).replace(",", "."))
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if math.isnan(n) else n


def redondeo_xm(v: float) -> float:
    """Igual que roundDotNet: 4 decimales si |v| < 10, si no 1 decimal."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return 0.0
    return round(v, 4) if abs(v) < 10 else round(v, 1)


def columna_potencia(dia: date, es_festivo: bool) -> str:
    """potencia1=Dom (y festivos), potencia2=Lun, ... potencia7=Sáb."""
    iso = dia.isoweekday()  # 1=Lun .. 7=Dom
    if es_festivo or iso == 7:
        return "potencia1"
    return f"potencia{iso + 1}"


def _valor_potencia(fila: Mapping[str, object] | None, columna: str) -> float:
    if not fila:
        return 0.0
    for k, v in fila.items():
        if str(k).lower() == columna and v is not None:
            return _numero(v)
    return 0.0


def nombre_base(ucp: str, ultima_fecha: date) -> str:
    """MC{ucp}AGTE{dd}{mm}: dd/mm = última fecha del pronóstico menos 6 días."""
    inicio = ultima_fecha - timedelta(days=6)
    return f"MC{ucp}AGTE{inicio:%d}{inicio:%m}"


def _cod_abrev(ucp: str) -> str:
    palabras = str(ucp).replace(" ", "")
    return "MC-" + palabras[:1].upper() + palabras[1:].lower()


def _ordenar(pronostico: Iterable[Registro]) -> list[tuple[date, Registro]]:
    return sorted(((_a_fecha(r["fecha"]), r) for r in pronostico), key=lambda t: t[0])


def generar_xlsx(
    pronostico: Sequence[Registro],
    ucp: str,
    carpeta: Path,
    nombre_base_archivo: str,
    potencias: Sequence[Mapping[str, object]] = (),
    festivos: Iterable[str] = (),
    codigo_energia: str = "PROENCNDHMC",
    codigo_potencia: str = "PROPOTCNDHMC",
) -> Path:
    """Excel hoja VECTORIAL: energía (PROENCNDHMC) y potencia (PROPOTCNDHMC) de los últimos 7 días."""
    carpeta.mkdir(parents=True, exist_ok=True)
    ordenado = _ordenar(pronostico)[-7:]
    festivos_set = {_a_fecha(f) for f in festivos}
    por_periodo = {}
    for fila in potencias:
        clave = str(fila.get("dia", fila.get("DIA", fila.get("periodo", ""))))
        por_periodo[clave] = fila
    cod = _cod_abrev(ucp)

    wb = Workbook()
    ws = wb.active
    ws.title = "VECTORIAL"
    ws.append(["CodAbrevMC", "FECHA", "PERIODO", "PRONOSTICO", "CODIGOCOLECCION"])
    for celda in ws[1]:
        celda.font = Font(color="FFFFFFFF")
        celda.fill = PatternFill("solid", fgColor="FF7A7A7A")
        celda.alignment = Alignment(vertical="center")

    for dia, rec in ordenado:
        for p in range(1, 25):
            ws.append([cod, f"{dia:%d/%m/%Y}", p, redondeo_xm(_numero(rec.get(f"p{p}"))), codigo_energia])

    for dia, rec in ordenado:
        for p in range(1, 25):
            fila_pot = por_periodo.get(str(p))
            if not fila_pot:
                ws.append([cod, f"{dia:%d/%m/%Y}", p, 0.0, codigo_potencia])
                continue
            v_periodo = _numero(rec.get(f"p{p}"))
            v_potencia = _valor_potencia(fila_pot, columna_potencia(dia, dia in festivos_set))
            t_potencia = v_periodo / v_potencia if v_potencia else 0.0
            ws.append([cod, f"{dia:%d/%m/%Y}", p, redondeo_xm(t_potencia), codigo_potencia])

    for letra, ancho in zip("ABCDE", (18, 14, 10, 14, 18)):
        ws.column_dimensions[letra].width = ancho
    ws.freeze_panes = "A2"
    for fila in ws.iter_rows(min_row=2, min_col=2, max_col=2):
        fila[0].alignment = Alignment(horizontal="right", vertical="center")

    ruta = carpeta / f"{nombre_base_archivo}.xlsx"
    wb.save(ruta)
    return ruta


def generar_txt(
    pronostico: Sequence[Registro],
    ucp: str,
    fecha_inicio: date,
    fecha_fin: date,
    carpeta: Path,
    nombre_base_archivo: str,
    potencias: Sequence[Mapping[str, object]] = (),
    festivos: Iterable[str] = (),
) -> Path:
    """TXT del reporte: matriz 24 x días con enteros truncados y las potencias (t = energía / potencia)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    total_dias = (fecha_fin - fecha_inicio).days
    numdias = total_dias + 1 if total_dias < 7 else 7

    # Último lunes en [inicio, fin) — igual que el backend; si no hay, el inicio.
    parada = fecha_inicio
    d = fecha_inicio
    while d < fecha_fin:
        if d.isoweekday() == 1:
            parada = d
        d += timedelta(days=1)

    ordenado = _ordenar(pronostico)
    fechas = [f for f, _ in ordenado][-numdias:]
    por_fecha = {f: r for f, r in ordenado}
    festivos_set = {_a_fecha(f) for f in festivos}

    lineas = [
        f"$ PRONOSTICO DEL MC {ucp} SEMANA DEL {parada:%d} DE {MESES[parada.month - 1]} DE {parada.year}"
    ]
    for p in range(1, 25):
        fila = [str(p)]
        for i in range(numdias):
            rec = por_fecha.get(fechas[i]) if i < len(fechas) else None
            fila.append(str(int(_numero(rec.get(f"p{p}"))) if rec else 0))
        lineas.append("\t".join(fila))

    for fila_pot in potencias:
        periodo = int(_numero(fila_pot.get("dia", fila_pot.get("DIA", 0))))
        fila = [str(periodo)]
        for i in range(min(len(fechas), numdias)):
            dia = fechas[i]
            rec = por_fecha.get(dia)
            if not rec:
                fila.append("0")
                continue
            v_periodo = _numero(rec.get(f"p{periodo}"))
            v_potencia = _valor_potencia(fila_pot, columna_potencia(dia, dia in festivos_set))
            fila.append(str(int(v_periodo / v_potencia) if v_potencia else 0))
        lineas.append("\t".join(fila))

    ruta = carpeta / f"{nombre_base_archivo}.txt"
    ruta.write_text("\n".join(lineas), encoding="utf-8")
    return ruta
