"""
Fechas especiales de fecha fija (24 dic, 31 dic y 2 ene) y ventana de fin de año.

Compartido por la Mesa de ajustes y el Modelo Base. No depende de
`src.adjustments` (lo puede importar cualquiera sin ciclos) ni lee disco o red.

Estas fechas son especiales aunque vengan en la lista de festivos (la API marca
el 31/12/2025 como festivo en Antioquia): ni la objetivo ni las de años
anteriores se descartan por eso; `festivos` solo excluye días base.

Método (solo con fechas anteriores a la objetivo):
- Base: mismo día de semana 2 a 4 semanas antes (2/1: 4 a 6), sin festivos ni
  días sin dato (se retrocede más).
- Factor: mediana de energía(fecha)/base en años anteriores (sin 2020) del mismo
  grupo (lunes-viernes o fin de semana), acotada a [FACTOR_MIN, FACTOR_MAX].
- Forma: promedio de las formas normalizadas de los últimos 3 años comparables.
- Solo se aplica sola con al menos MIN_ANIOS años en el factor; con menos,
  `evaluar` da el factor estimado como sugerencia (backtest: con un solo año no
  mejora al día corriente y tiene desvíos de hasta 19-27 %).
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

_FECHAS_FIJAS: Dict[Tuple[int, int], str] = {(12, 24): "24_dic", (12, 31): "31_dic", (1, 2): "02_ene"}
MOTIVOS = tuple(_FECHAS_FIJAS.values())

_PRIMERA_SEMANA_BASE = {"24_dic": 2, "31_dic": 2, "02_ene": 4}
SEMANAS_BASE = 3
MIN_SEMANAS_BASE = 2
MAX_SEMANAS_EXTRA_BASE = 4
ANIOS_EXCLUIDOS = (2020,)
ANIOS_FORMA = 3
MIN_ANIOS = 2
FACTOR_MIN, FACTOR_MAX = 0.70, 1.00

ESTADO_APLICABLE = "aplicable"
ESTADO_POCOS_ANIOS = "pocos_anios"  # menos de MIN_ANIOS años anteriores comparables
ESTADO_SIN_SEMANAS = "sin_semanas_recientes"  # no hay base de la fecha objetivo

# Ventana de fin de año: ((mes, día) inicial, (mes, día) final), ambos incluidos.
Ventana = Tuple[Tuple[int, int], Tuple[int, int]]
VENTANA_FIN_ANIO: Ventana = ((12, 22), (1, 6))
# Mercados donde los días de la ventana NO sirven de referencia a días corrientes
# de fuera de ella. Solo se activa donde el backtest mejora
# (scripts/backtest_fechas_especiales.py).
VENTANA_REFERENCIAS_POR_UCP: Dict[str, Ventana] = {"antioquia": VENTANA_FIN_ANIO}


def _fecha(d: Any) -> date:
    if isinstance(d, datetime):  # incluye pandas.Timestamp
        return d.date()
    if isinstance(d, date):
        return d
    return date.fromisoformat(str(d)[:10])


def motivo_fecha(d: Any) -> Optional[str]:
    """"24_dic" | "31_dic" | "02_ene" | None."""
    d = _fecha(d)
    return _FECHAS_FIJAS.get((d.month, d.day))


def en_ventana(d: Any, ventana: Optional[Ventana]) -> bool:
    """True si el (mes, día) de `d` cae en la ventana (puede cruzar el año)."""
    if not ventana:
        return False
    d = _fecha(d)
    md = (d.month, d.day)
    ini, fin = tuple(ventana[0]), tuple(ventana[1])
    if ini <= fin:
        return ini <= md <= fin
    return md >= ini or md <= fin


def ventana_referencias(ucp: Optional[str]) -> Optional[Ventana]:
    """Ventana de fin de año que se veta como referencia en ese mercado (None = no se veta)."""
    return VENTANA_REFERENCIAS_POR_UCP.get(str(ucp or "").strip().lower())


def sirve_de_referencia(candidata: Any, objetivo: Any, ventana: Optional[Ventana] = None) -> bool:
    """
    False si `candidata` no debe servir de referencia a `objetivo`:
    - una fecha especial (24/12, 31/12, 2/1) no es referencia de un día que no lo es;
    - con `ventana`, un día de la ventana no es referencia de un día de fuera.
    Quien llama decide si `objetivo` es un día corriente (los festivos usan sus homólogos).
    """
    if motivo_fecha(candidata) is not None and motivo_fecha(objetivo) is None:
        return False
    return not (en_ventana(candidata, ventana) and not en_ventana(objetivo, ventana))


def _curva(curvas: Mapping[str, Any], d: date) -> Optional[np.ndarray]:
    v = curvas.get(d.isoformat())
    if v is None:
        return None
    try:
        arr = np.asarray(v, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.shape != (24,) or not np.isfinite(arr).all() or (arr < 0).any() or arr.sum() <= 0:
        return None
    return arr


def _base(
    d: date, motivo: str, objetivo: date, curvas: Mapping[str, Any], festivos: set
) -> Optional[Tuple[float, List[date]]]:
    """(energía base, fechas base) de `d`, usando solo fechas < `objetivo`."""
    primera = _PRIMERA_SEMANA_BASE[motivo]
    fechas: List[date] = []
    energias: List[float] = []
    for k in range(primera, primera + SEMANAS_BASE + MAX_SEMANAS_EXTRA_BASE):
        c = d - timedelta(days=7 * k)
        if c >= objetivo or c.isoformat() in festivos:
            continue
        arr = _curva(curvas, c)
        if arr is None:
            continue
        fechas.append(c)
        energias.append(float(arr.sum()))
        if len(fechas) >= SEMANAS_BASE:
            break
    if len(fechas) < MIN_SEMANAS_BASE:
        return None
    return float(np.mean(energias)), fechas


def evaluar(d: Any, curvas: Mapping[str, Any], festivos: Iterable[str]) -> Optional[Dict[str, Any]]:
    """
    Diagnóstico de una fecha especial (None si `d` no lo es). `curvas` = {fecha
    ISO: 24 valores reales}; solo se usan fechas < d.

    Siempre: motivo, estado ("aplicable" | "pocos_anios" |
    "sin_semanas_recientes"), factor_estimado (mediana sin acotar; None sin
    años), factor (acotado), recortado, muestras (años en el factor),
    factor_min y factor_max (rango sin acotar; None sin años), anios (recientes primero), fechas_fuente
    (esa fecha en esos años), fechas_forma, ultimo_dato (último día con curva
    antes de d) y base_atrasada (todavía no hay dato de la semana base más
    reciente). energia_base, energia y fechas_base son None/[] sin base; forma
    (np.ndarray de 24, suma 1) es None sin años.
    """
    d = _fecha(d)
    motivo = motivo_fecha(d)
    if motivo is None:
        return None
    curvas = curvas or {}
    festivos_set = {str(f)[:10] for f in festivos}
    base_d = _base(d, motivo, d, curvas, festivos_set)

    hoy = d.isoformat()
    anteriores = sorted((f for f in curvas if f < hoy), reverse=True)
    ultimo = next((f for f in anteriores if _curva(curvas, _fecha(f)) is not None), None)
    esperada = d - timedelta(days=7 * _PRIMERA_SEMANA_BASE[motivo])

    fin_de_semana = d.weekday() >= 5
    primer_anio = _fecha(min(curvas)).year if curvas else d.year
    factores: List[float] = []
    anios: List[int] = []
    fuente: List[str] = []
    formas: List[np.ndarray] = []
    fechas_forma: List[str] = []
    for anio in range(d.year - 1, primer_anio - 1, -1):
        if anio in ANIOS_EXCLUIDOS:
            continue
        previa = date(anio, d.month, d.day)
        if (previa.weekday() >= 5) != fin_de_semana:
            continue
        arr = _curva(curvas, previa)
        if arr is None:
            continue
        if len(formas) < ANIOS_FORMA:
            formas.append(arr / arr.sum())
            fechas_forma.append(previa.isoformat())
        base_previa = _base(previa, motivo, d, curvas, festivos_set)
        if base_previa is None:
            continue
        factores.append(float(arr.sum()) / base_previa[0])
        anios.append(anio)
        fuente.append(previa.isoformat())

    estimado = float(np.median(factores)) if factores else None
    factor = None if estimado is None else float(min(max(estimado, FACTOR_MIN), FACTOR_MAX))
    forma = None
    if formas:
        forma = np.mean(formas, axis=0)
        forma = forma / forma.sum()
    if base_d is None:
        estado = ESTADO_SIN_SEMANAS
    elif len(factores) < MIN_ANIOS:
        estado = ESTADO_POCOS_ANIOS
    else:
        estado = ESTADO_APLICABLE
    energia_base = base_d[0] if base_d else None
    return {
        "motivo": motivo,
        "estado": estado,
        "factor_estimado": estimado,
        "factor": factor,
        "recortado": factor is not None and factor != estimado,
        "muestras": len(factores),
        "factor_min": float(min(factores)) if factores else None,
        "factor_max": float(max(factores)) if factores else None,
        "energia_base": energia_base,
        "energia": None if base_d is None or factor is None else factor * energia_base,
        "forma": forma,
        "anios": anios,
        "fechas_base": [f.isoformat() for f in base_d[1]] if base_d else [],
        "fechas_fuente": fuente,
        "fechas_forma": fechas_forma,
        "ultimo_dato": ultimo,
        "base_atrasada": ultimo is None or ultimo < esperada.isoformat(),
    }


def calcular(d: Any, curvas: Mapping[str, Any], festivos: Iterable[str]) -> Optional[Dict[str, Any]]:
    """
    `evaluar` solo cuando la fecha se puede aplicar sola (base de `d` y al menos
    MIN_ANIOS años anteriores); None en cualquier otro caso.
    """
    res = evaluar(d, curvas, festivos)
    return res if res is not None and res["estado"] == ESTADO_APLICABLE else None
