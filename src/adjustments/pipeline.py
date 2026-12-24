"""
Pipeline de ajustes encadenados: base → referencia → nivel → forma → especiales → control.

Cada paso puede estar:
- `aplicado`: se ejecuta la función del paso con sus params.
- `omitido`: pasa las curvas del paso anterior sin cambios (no aplica a `base`).
- `editado`: el paso se calcula como `aplicado` y luego las curvas manuales
  del analista (validadas con `validar_curvas_editadas`: 24 periodos,
  finitos, no negativos, fechas permitidas) reemplazan esos días; los demás
  días conservan el ajuste calculado. La curva calculada de cada día editado
  queda en `result.curvas_calculadas`. Solo para base, nivel, forma y
  especiales (referencia se fuerza con el param `semana_ref_inicio`; control no
  produce curvas).

Los params de cada paso se validan SIEMPRE (`<paso>.validar_params`, ValueError
→ 422 en el router) antes de ejecutarlo, también en `rerun_from`.

Los pasos se identifican por NOMBRE (`paso`), no por posición: los records
cargados deben traer exactamente los nombres de `STEP_ORDER` con su orden
coherente (`orden_de`), si no se lanza ValueError. Las corridas viejas de 5
pasos se migran con `migrar_records` (idempotente) antes de validarlas.

Al cambiar un paso (`rerun_from`) se recalculan todos los posteriores con
su estado y params guardados. Excepción hacia atrás: si la semana objetivo
tiene 24/12, 31/12 o 2/1 y cambia si `especiales` los fija solos (omitirlo o
cambiar `fechas_fijas`), se recalcula desde `nivel`. El pipeline pasa ese dato a
los pasos en `ctx.extras["fechas_fijas"]`.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Mapping, Optional, Union

import pandas as pd

from src.adjustments import automatico, data
from src.adjustments.referencia_reciente import ALERTA_SIN_MISMA_CLASE, unir_alertas
from src.adjustments.steps import _params, base, control, especiales, forma, nivel, referencia
from src.adjustments.types import (
    Alert,
    Curves,
    RunContext,
    StepRecord,
    StepResult,
    StepState,
    parse_date,
    validar_curvas_editadas,
)
from src.prediction.fechas_especiales import motivo_fecha

STEP_ORDER = ["base", "referencia", "nivel", "forma", "especiales", "control"]  # orden 0..5
BaseProvider = Callable[[str, date, int], Curves]  # (ucp, end_date=fecha_corte, n_days) -> curvas raw

_MODULOS = {
    "base": base,
    "referencia": referencia,
    "nivel": nivel,
    "forma": forma,
    "especiales": especiales,
    "control": control,
}
_PASOS_QUE_MODIFICAN = ("base", "nivel", "forma", "especiales")  # producen curvas; son también los editables
_AUTOMATICO_PASOS = ("nivel", "forma")  # pasos con reglas R2; anotan el estado si se pide
_NOMBRES_5_PASOS = ["base", "referencia", "nivel", "forma", "control"]


def orden_de(paso: str) -> int:
    """Posición del paso en STEP_ORDER; ValueError si no existe."""
    try:
        return STEP_ORDER.index(paso)
    except ValueError:
        raise ValueError(f"Paso desconocido {paso!r}; válidos: {STEP_ORDER}") from None


def _nombre_paso(clave: Union[int, str]) -> str:
    """Acepta el nombre del paso o su orden (int) y devuelve el nombre."""
    if isinstance(clave, str) and not clave.isdigit():
        orden_de(clave)
        return clave
    i = int(clave)
    if not 0 <= i < len(STEP_ORDER):
        raise ValueError(f"orden fuera de rango: {i}; pasos: {STEP_ORDER}")
    return STEP_ORDER[i]


def _validar_record(record: StepRecord, paso: str) -> None:
    if record.paso != paso:
        raise ValueError(f"Se esperaba el paso {paso!r}, llegó {record.paso!r}")
    if int(record.orden) != orden_de(paso):
        raise ValueError(
            f"El paso {paso!r} tiene orden {record.orden}, se esperaba {orden_de(paso)} "
            "(los records no coinciden con STEP_ORDER)"
        )


def _migrar_records_5_pasos(records: List[StepRecord]) -> List[StepRecord]:
    """
    Corridas viejas de 5 pasos: inserta `especiales` omitido (orden 4) y
    renumera `control` a orden 5. No persiste nada por sí misma.
    """
    por_paso = {r.paso: r for r in records}
    forma_rec = por_paso["forma"]
    especiales_rec = StepRecord(
        orden=orden_de("especiales"),
        paso="especiales",
        estado=StepState.OMITIDO,
        params={},
        result=StepResult(
            curves=_copiar(forma_rec.result.curves),
            diagnostics={"omitido": True, "migrado": True},
        ),
    )
    return [
        por_paso["base"],
        por_paso["referencia"],
        por_paso["nivel"],
        por_paso["forma"],
        especiales_rec,
        replace(por_paso["control"], orden=orden_de("control")),
    ]


def migrar_records(records: List[StepRecord]) -> List[StepRecord]:
    """
    Devuelve los records con los 6 pasos de `STEP_ORDER` (idempotente).

    Las corridas viejas de 5 pasos reciben `especiales` omitido (orden 4) y
    `control` renumerado a 5; las que ya traen 6 pasos se devuelven tal cual.
    No persiste nada por sí misma: el router la usa al leer (`GET`) y al armar
    `by_paso` en `PATCH` para que una corrida vieja sea compatible.
    """
    if [r.paso for r in records] == _NOMBRES_5_PASOS:
        return _migrar_records_5_pasos(records)
    return records


def _records_por_paso(records: List[StepRecord]) -> Dict[str, StepRecord]:
    """Indexa por nombre; ValueError si faltan, sobran o se repiten pasos, o el orden no cuadra."""
    records = migrar_records(records)
    nombres = [r.paso for r in records]
    if sorted(nombres) != sorted(STEP_ORDER):
        raise ValueError(
            f"Los records no coinciden con STEP_ORDER por nombre: llegaron {nombres}, se esperan {STEP_ORDER}"
        )
    for r in records:
        _validar_record(r, r.paso)
    return {r.paso: r for r in records}


# ---------------------------------------------------------------------------
# Contexto
# ---------------------------------------------------------------------------

def build_context(
    ucp: str,
    semana_inicio: date,
    fecha_emision: Optional[date] = None,
    historico: Optional[pd.DataFrame] = None,
    festivos: Optional[List[str]] = None,
) -> RunContext:
    """
    Construye el contexto de una corrida.

    - `semana_inicio` debe ser lunes, entre 1990-01-01 y 2100-12-31 (acota la
      aritmética de fechas de los pasos; fuera → ValueError).
    - `fecha_emision` default = min(hoy, semana_inicio).
    - fecha_corte = último día con 24 periodos válidos <= min(fecha_emision, semana_inicio) − 1
      (nunca dentro de la semana objetivo).
    - Si `historico`/`festivos` son None se cargan de data/raw/{ucp}/datos.csv y
      del calendario oficial de Colombia.
    """
    semana_inicio = parse_date(semana_inicio)
    if not _params.FECHA_MIN <= semana_inicio <= _params.FECHA_MAX:
        raise ValueError(
            f"semana_inicio debe estar entre {_params.FECHA_MIN} y {_params.FECHA_MAX}, "
            f"llegó {semana_inicio.isoformat()}"
        )
    if semana_inicio.weekday() != 0:
        raise ValueError(f"semana_inicio debe ser lunes, llegó {semana_inicio.isoformat()}")
    fecha_emision = parse_date(fecha_emision) or min(date.today(), semana_inicio)

    hist = (
        data.cargar_historico(ucp)
        if historico is None
        else data.normalizar_historico(historico, ucp=ucp)
    )
    limite = min(fecha_emision, semana_inicio) - timedelta(days=1)
    fecha_corte = data.calcular_fecha_corte(hist, limite)
    hist = data.recortar(hist, fecha_corte)

    if festivos is None:
        primer_anio = int(hist["fecha"].dt.year.min()) if not hist.empty else semana_inicio.year
        anios = range(min(primer_anio, semana_inicio.year - 7), semana_inicio.year + 2)
        festivos = data.festivos_colombia(anios)

    return RunContext(
        ucp=ucp,
        semana_inicio=semana_inicio,
        fecha_emision=fecha_emision,
        fecha_corte=fecha_corte,
        historico=hist,
        festivos=sorted({str(f)[:10] for f in festivos}),
    )


# ---------------------------------------------------------------------------
# Ejecución de un paso
# ---------------------------------------------------------------------------

def _copiar(curves: Curves) -> Curves:
    return {f: list(v) for f, v in curves.items()}


def _curvas_editadas(record: StepRecord) -> Curves:
    """Días editados por el analista (en records ya ejecutados, solo `fechas_editadas`)."""
    curves = record.result.curves or {}
    fechas = record.result.diagnostics.get("fechas_editadas")
    if fechas is None:
        return curves
    return {f: curves[f] for f in fechas if f in curves}


def _aplicar_edicion(
    ctx: RunContext, paso: str, calculado: StepResult, editadas: Curves
) -> StepResult:
    """
    Valida las curvas del analista y las superpone a las calculadas por el paso.
    La curva calculada de cada día editado se conserva en `curvas_calculadas`.
    """
    if paso == "base":
        inicio, _, n_dias = base.rango_base(ctx)
        permitidas = [data.iso(inicio + timedelta(days=i)) for i in range(n_dias)]
    else:
        permitidas = [data.iso(d) for d in data.dias_semana(ctx.semana_inicio)]
    if not editadas:
        raise ValueError(f"El paso {paso!r} está editado pero no trae curvas")
    validar_curvas_editadas(editadas, permitidas)

    curves = _copiar(calculado.curves)
    calculadas: Curves = {}
    for fecha, valores in editadas.items():
        f = str(fecha)[:10]
        if f in calculado.curves:
            calculadas[f] = list(calculado.curves[f])
        curves[f] = [float(v) for v in valores]
    fechas = sorted(str(f)[:10] for f in editadas)

    diag: Dict[str, Any] = {**calculado.diagnostics, "editado": True, "fechas_editadas": fechas}
    if paso == "base":
        diag["energia"] = data.energia_curvas(curves)  # refleja las curvas finales (editadas)
    return StepResult(curves=curves, diagnostics=diag, alerts=list(calculado.alerts),
                      curvas_calculadas=calculadas)


def _fechas_editadas_previas(previos: List[StepRecord]) -> set:
    """Días editados a mano en pasos ya ejecutados (para que especiales no los pise)."""
    fechas = set()
    for record in previos:
        if record.estado != StepState.EDITADO:
            continue
        for f in record.result.diagnostics.get("fechas_editadas") or []:
            fechas.add(str(f)[:10])
    return fechas


def _calcular(
    ctx: RunContext,
    paso: str,
    p: Dict[str, Any],
    prev: Curves,
    base_provider: Optional[BaseProvider],
    previos: List[StepRecord],
) -> StepResult:
    if paso == "base":
        return base.step(ctx, prev, p, base_provider=base_provider)
    if paso == "control":
        origen, energia_nivel = _energia_nivel(previos)
        result = control.step(
            ctx, prev, p,
            energia_esperada=_energia_esperada(previos),
            energia_nivel=energia_nivel,
            nivel_dias=_nivel_dias(previos),
            referencias=_nivel_diag(previos, "referencias"),
        )
        result.diagnostics["semana_inicio"] = data.iso(ctx.semana_inicio)
        result.diagnostics["origen_energia_nivel"] = origen
        return result
    if paso == "especiales":
        return especiales.step(ctx, prev, p, fechas_editadas=_fechas_editadas_previas(previos))
    if paso == "forma":
        dias_nivel = _nivel_dias(previos) or {}
        energia_base = {
            f: float(info["E_base"]) for f, info in dias_nivel.items()
            if isinstance(info, dict) and info.get("E_base") is not None
        }
        result = forma.step(ctx, prev, p, energia_base=energia_base or None)
        _sin_alertas_ya_emitidas_por_nivel(result, previos)
        return result
    return _MODULOS[paso].step(ctx, prev, p)


def _ejecutar(
    ctx: RunContext,
    paso: str,
    estado: StepState,
    params: Optional[Dict[str, Any]],
    prev: Curves,
    base_provider: Optional[BaseProvider],
    previos: List[StepRecord],
    editadas: Optional[Curves] = None,
) -> StepRecord:
    orden = orden_de(paso)
    try:
        estado = StepState(estado)
    except ValueError:
        raise ValueError(f"Estado inválido {estado!r} para {paso!r}; válidos: "
                         f"{[e.value for e in StepState]}") from None
    p = _MODULOS[paso].validar_params(params)

    if estado == StepState.OMITIDO:
        if paso == "base":
            raise ValueError("El paso base no se puede omitir")
        result = StepResult(curves=_copiar(prev), diagnostics={"omitido": True})
    elif estado == StepState.EDITADO:
        if paso not in _PASOS_QUE_MODIFICAN:
            raise ValueError(f"El paso {paso!r} no admite curvas editadas")
        # El paso se calcula igual que si estuviera aplicado y luego los días
        # editados reemplazan al cálculo (los demás días conservan el ajuste).
        calculado = _calcular(ctx, paso, p, prev, base_provider, previos)
        result = _aplicar_edicion(ctx, paso, calculado, editadas or {})
        if paso == "especiales":
            especiales.quitar_automaticos(result, result.diagnostics["fechas_editadas"])
    else:
        result = _calcular(ctx, paso, p, prev, base_provider, previos)

    if paso == "referencia":
        _aplicar_referencia(ctx, result.diagnostics)

    if estado != StepState.OMITIDO and paso in _AUTOMATICO_PASOS and ctx.extras.get("aplicar_automatico"):
        result.diagnostics["automatico"] = _diagnostico_automatico(ctx, paso)

    return StepRecord(orden=orden, paso=paso, estado=estado, params=p, result=result)


def _usa_fechas_fijas(estado: Any, params: Optional[Dict[str, Any]]) -> bool:
    """True si el paso especiales, con ese estado y params, fija solas las fechas especiales."""
    return estado != StepState.OMITIDO and especiales.validar_params(params)["fechas_fijas"]


def _diagnostico_automatico(ctx: RunContext, paso: str) -> Dict[str, Dict[str, str]]:
    """
    Estado R2 por día de la semana objetivo (solo diagnóstico; no altera curvas).

    Cada día trae `{"tipo_dia", "estado", "paso", "recomendacion"}` (contrato
    PLAN_4C). `estado` mantiene los 2 estados del pipeline
    (`automatico`/`sugerido`); `recomendacion` expone la clasificación de 3
    estados del reporte (`no_aplicar`/`automatico`/`sugerido`). `paso` permite
    al front agregar el detalle sin depender del nombre del record.
    """
    festivos = ctx.festivos or []
    por_dia: Dict[str, Dict[str, str]] = {}
    for d in data.dias_semana(ctx.semana_inicio):
        tipo = data.tipo_dia(d, festivos)
        if paso in automatico.PASOS:
            estado = automatico.estado(ctx.ucp, tipo, paso)
            recomendacion = automatico.recomendacion(ctx.ucp, tipo, paso)
        else:
            estado = recomendacion = automatico.SUGERIDO
        por_dia[data.iso(d)] = {
            "tipo_dia": tipo, "estado": estado, "paso": paso, "recomendacion": recomendacion,
        }
    return por_dia


def _aplicar_referencia(ctx: RunContext, diagnostics: Optional[Dict[str, Any]]) -> None:
    """La semana de referencia y los años excluidos viven en diagnostics del paso referencia."""
    diagnostics = diagnostics or {}
    ctx.semana_ref_inicio = parse_date(diagnostics.get("semana_ref_inicio"))
    if "anios_excluidos" in diagnostics:
        ctx.extras["anios_excluidos"] = list(diagnostics["anios_excluidos"])
    else:
        ctx.extras.pop("anios_excluidos", None)


_ALERTAS_R1_COMPARTIDAS = (ALERTA_SIN_MISMA_CLASE,)


def _sin_alertas_ya_emitidas_por_nivel(result: StepResult, previos: List[StepRecord]) -> None:
    """
    Nivel y forma eligen R1 con la misma regla y emiten la misma alerta (`R1_SIN_MISMA_CLASE`): se muestra
    una vez (la de nivel); forma solo conserva los días que nivel no reportó.
    """
    nivel_rec = {r.paso: r for r in previos}.get("nivel")
    if nivel_rec is None or nivel_rec.estado == StepState.OMITIDO:
        return
    ya = {(a.codigo, str(f)[:10]) for a in nivel_rec.result.alerts for f in a.fechas}
    nuevas: List[Alert] = []
    for a in result.alerts:
        if a.codigo not in _ALERTAS_R1_COMPARTIDAS:
            nuevas.append(a)
            continue
        fechas = [f for f in a.fechas if (a.codigo, str(f)[:10]) not in ya]
        if not fechas:
            continue
        por_fecha = (a.detalle or {}).get("por_fecha")
        if isinstance(por_fecha, dict) and all(isinstance(por_fecha.get(f), dict) for f in fechas):
            # se re-unen solo los días que quedan: el mensaje (y su conteo) refleja lo que se muestra
            por_dia = [
                Alert(a.nivel, a.codigo, por_fecha[f].get("mensaje", a.mensaje), [f],
                      {k: v for k, v in por_fecha[f].items() if k != "mensaje"})
                for f in fechas
            ]
            nuevas.extend(unir_alertas(por_dia))
        else:
            nuevas.append(replace(a, fechas=fechas))
    result.alerts = nuevas


def _nivel_diag(previos: List[StepRecord], clave: str) -> Any:
    """Entrada `clave` de los diagnostics del paso nivel; None si nivel no corrió o se omitió."""
    por_paso = {r.paso: r for r in previos}
    record = por_paso.get("nivel")
    if record is None or record.estado == StepState.OMITIDO:
        return None
    return record.result.diagnostics.get(clave)


def _nivel_dias(previos: List[StepRecord]) -> Optional[Dict[str, Dict[str, Any]]]:
    """
    E*(d) y E_base(d) por día que calculó el paso nivel (para la tendencia
    esperada del control). None si nivel se omitió: el control recalcula E*.
    """
    return _nivel_diag(previos, "dias")


def _energia_calculada(record: StepRecord) -> Dict[str, float]:
    """Energía diaria del cálculo del paso (para días editados, la curva pre-edición)."""
    curves = {**record.result.curves, **(record.result.curvas_calculadas or {})}
    return data.energia_curvas(curves)


def _energia_nivel(previos: List[StepRecord]) -> tuple:
    """
    (origen, energía diaria) de referencia para el enclavamiento del control:
    la que calculó el paso nivel (pre-edición); si nivel se omitió, la del paso
    base (sus curvas finales: nivel omitido = identidad sobre la base). A los
    días que ajustó `especiales` (aplicado=true) se les sustituye su `E_final`
    como baseline, para que el ajuste intencional no se lea como desvío.
    """
    por_paso = {r.paso: r for r in previos}
    nivel_rec = por_paso.get("nivel")
    if nivel_rec is not None and nivel_rec.estado != StepState.OMITIDO:
        origen, energia = "nivel", _energia_calculada(nivel_rec)
    elif "base" in por_paso:
        origen, energia = "base", data.energia_curvas(por_paso["base"].result.curves)
    else:
        return None, None
    esp = por_paso.get("especiales")
    if esp is not None:
        dias = esp.result.diagnostics.get("dias") or {}
        for f in esp.result.diagnostics.get("dias_ajustados") or []:
            info = dias.get(f) or {}
            e_final = info.get("E_final")
            if info.get("aplicado") and e_final is not None:
                energia[str(f)[:10]] = float(e_final)
    return origen, energia


def _energia_esperada(previos: List[StepRecord]) -> Optional[Dict[str, float]]:
    """
    Energía diaria final del paso nivel para reconciliar la forma. Los días
    editados a mano en forma y los que ajustó `especiales` no se reconcilian
    (los vigila el enclavamiento).
    """
    por_paso = {r.paso: r for r in previos}
    if "nivel" not in por_paso or "forma" not in por_paso:
        return None
    energia = data.energia_curvas(por_paso["nivel"].result.curves)
    forma_rec = por_paso["forma"]
    if forma_rec.estado == StepState.EDITADO:
        for f in forma_rec.result.diagnostics.get("fechas_editadas") or []:
            energia.pop(f, None)
    especiales_rec = por_paso.get("especiales")
    if especiales_rec is not None:
        if especiales_rec.estado == StepState.EDITADO:
            for f in especiales_rec.result.diagnostics.get("fechas_editadas") or []:
                energia.pop(f, None)
        for f in especiales_rec.result.diagnostics.get("dias_ajustados") or []:
            energia.pop(f, None)
    return energia


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------

def run_pipeline(
    ctx: RunContext,
    base_provider: BaseProvider,
    params: Optional[Dict[str, Dict[str, Any]]] = None,  # params por nombre de paso
    overrides: Optional[Mapping[Union[int, str], StepRecord]] = None,  # por orden o nombre
) -> List[StepRecord]:
    """
    Corre los 6 pasos. `overrides` (omitidos/editados/params) se indexan por
    orden o por nombre de paso; el `paso` de cada override debe coincidir con
    la clave (no se reinterpreta por posición).
    """
    params = params or {}
    if not isinstance(params, dict):
        raise ValueError("params debe ser un objeto {paso: {...}}")
    desconocidos = sorted(set(params) - set(STEP_ORDER))
    if desconocidos:
        raise ValueError(f"pasos desconocidos en params: {desconocidos}; válidos: {STEP_ORDER}")
    por_paso: Dict[str, StepRecord] = {}
    for clave, ov in (overrides or {}).items():
        paso = _nombre_paso(clave)
        if ov.paso != paso:
            raise ValueError(f"El override de {paso!r} trae el paso {ov.paso!r}")
        por_paso[paso] = ov

    _aplicar_referencia(ctx, None)
    ov_esp = por_paso.get("especiales")
    ctx.extras["fechas_fijas"] = _usa_fechas_fijas(
        ov_esp.estado if ov_esp else StepState.APLICADO,
        {**(params.get("especiales") or {}), **((ov_esp.params if ov_esp else None) or {})},
    )
    records: List[StepRecord] = []
    prev: Curves = {}
    for paso in STEP_ORDER:
        ov = por_paso.get(paso)
        if ov is not None:
            estado = StepState(ov.estado)
            p = {**(params.get(paso) or {}), **(ov.params or {})}
            editadas = _curvas_editadas(ov) if estado == StepState.EDITADO else None
        else:
            estado, p, editadas = StepState.APLICADO, params.get(paso), None
        record = _ejecutar(ctx, paso, estado, p, prev, base_provider, records, editadas)
        records.append(record)
        prev = record.result.curves
    return records


def rerun_from(
    ctx: RunContext,
    records: List[StepRecord],
    orden: Union[int, str],
    base_provider: BaseProvider,
    nuevo: StepRecord,
) -> List[StepRecord]:
    """
    Reemplaza el paso `orden` (int o nombre del paso) por `nuevo` y recalcula
    los posteriores (desde `nivel` si cambia qué pasa con una fecha fija de la
    semana; ver el docstring del módulo). `nuevo.paso` debe ser ese paso y `records` deben traer
    exactamente los pasos de STEP_ORDER (por nombre); si no, ValueError.
    """
    paso_nuevo = _nombre_paso(orden)
    if nuevo.paso != paso_nuevo:
        raise ValueError(f"El paso {orden_de(paso_nuevo)} es {paso_nuevo!r}, llegó {nuevo.paso!r}")
    por_paso = _records_por_paso(records)
    i0 = orden_de(paso_nuevo)
    anterior = por_paso["especiales"]
    vigente = nuevo if paso_nuevo == "especiales" else anterior
    ctx.extras["fechas_fijas"] = _usa_fechas_fijas(vigente.estado, vigente.params)
    cambia = ctx.extras["fechas_fijas"] != _usa_fechas_fijas(anterior.estado, anterior.params)
    if cambia and any(motivo_fecha(d) for d in data.dias_semana(ctx.semana_inicio)):
        i0 = min(i0, orden_de("nivel"))  # nivel y forma eligen referencia según eso

    nuevos: List[StepRecord] = [por_paso[p] for p in STEP_ORDER[:i0]]
    _aplicar_referencia(ctx, None)
    if "referencia" in STEP_ORDER[:i0]:
        _aplicar_referencia(ctx, por_paso["referencia"].result.diagnostics)
    prev: Curves = nuevos[-1].result.curves if nuevos else {}

    for paso in STEP_ORDER[i0:]:
        fuente = nuevo if paso == paso_nuevo else por_paso[paso]
        estado = StepState(fuente.estado)
        editadas = _curvas_editadas(fuente) if estado == StepState.EDITADO else None
        record = _ejecutar(ctx, paso, estado, fuente.params, prev, base_provider, nuevos, editadas)
        nuevos.append(record)
        prev = record.result.curves
    return nuevos


def final_curves(records: List[StepRecord]) -> Curves:
    """Curvas del último paso que modifica (base/nivel/forma/especiales), incluida la brecha."""
    por_paso = {r.paso: r for r in records}
    for paso in reversed(_PASOS_QUE_MODIFICAN):
        if paso in por_paso:
            return _copiar(por_paso[paso].result.curves)
    return {}


def approval_blockers(records: List[StepRecord]) -> List[Alert]:
    """
    Alertas de nivel "bloqueo": las emitidas por los pasos más una validación
    estructural de las curvas finales de la semana objetivo (por si el control
    se omitió).

    Alcance: SOLO la semana objetivo (lunes–domingo). Los días de brecha
    (fecha_corte+1 .. lunes−1) son estimación del modelo, no se aprueban ni se
    reportan, así que nunca bloquean; si traen valores inválidos el control
    emite el warning `BRECHA_INVALIDA` (no bloqueo).
    """
    if not records:
        return [Alert("bloqueo", "SIN_PASOS", "La corrida no tiene pasos")]
    bloqueos = [a for r in records for a in r.result.alerts if a.nivel == "bloqueo"]

    semana = next(
        (r.result.diagnostics.get("semana_inicio") for r in records
         if r.result.diagnostics.get("semana_inicio")),
        None,
    )
    if semana:
        fechas = [data.iso(d) for d in data.dias_semana(parse_date(semana))]
        vistos = {(a.codigo, tuple(a.fechas)) for a in bloqueos}
        for alerta in control.validar_curvas(final_curves(records), fechas):
            if (alerta.codigo, tuple(alerta.fechas)) not in vistos:
                bloqueos.append(alerta)
    return bloqueos
