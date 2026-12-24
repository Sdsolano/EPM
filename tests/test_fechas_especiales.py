"""24/12, 31/12, 2/1 y ventana de fin de año (datos sintéticos, sin red)."""

from datetime import date, timedelta

import numpy as np
import pytest

from src.adjustments import data, perfiles
from src.adjustments.crecimiento import crecimiento_interanual
from src.adjustments.data import PERIODOS, clase_dia, curvas_reales, festivos_colombia, iso, ventana_ctx
from src.adjustments.pipeline import approval_blockers, build_context, rerun_from, run_pipeline
from src.adjustments.referencia_reciente import seleccionar_recientes
from src.adjustments.steps import _analogos, especiales, forma, nivel
from src.adjustments.types import StepRecord, StepResult, StepState
from src.prediction import fechas_especiales as fe
from src.prediction import holiday_homology as hh
from tests.ajustes_sinteticos import ProveedorPlano, historico_sintetico

FESTIVOS = festivos_colombia(range(2019, 2028))
FACTOR = 0.8


def _historico(fin=date(2025, 12, 31)):
    """Sintético con 24/12, 31/12 y 2/1 al 80 % y forma plana."""
    hist = historico_sintetico(date(2019, 1, 1), fin)
    mask = hist["FECHA"].str[5:].isin(["12-24", "12-31", "01-02"])
    total = hist.loc[mask, PERIODOS].sum(axis=1) * FACTOR
    for p in PERIODOS:
        hist.loc[mask, p] = total / 24
    return hist


HIST = _historico()
CURVAS = curvas_reales(data.normalizar_historico(HIST))


def _ctx(semana, hist=HIST, ucp="Sintetica", emision=None):
    return build_context(ucp, semana, fecha_emision=emision or semana - timedelta(days=1), historico=hist)


def _prev(ctx):
    return {iso(d): [1000.0] * 24 for d in data.dias_semana(ctx.semana_inicio)}


# ---------------------------------------------------------------- módulo

@pytest.mark.parametrize("fecha, motivo", [
    ("2026-12-24", "24_dic"), ("2026-12-31", "31_dic"), ("2027-01-02", "02_ene"),
    ("2026-12-25", None), ("2027-01-01", None), ("2026-02-02", None),
])
def test_motivo_fecha(fecha, motivo):
    assert fe.motivo_fecha(fecha) == motivo


@pytest.mark.parametrize("fecha, semanas", [
    (date(2025, 12, 24), (2, 3, 4)), (date(2025, 12, 31), (2, 3, 4)), (date(2025, 1, 2), (4, 5, 6)),
])
def test_calcular_base_factor_y_forma(fecha, semanas):
    res = fe.calcular(fecha, CURVAS, FESTIVOS)
    assert res["fechas_base"] == [iso(fecha - timedelta(days=7 * k)) for k in semanas]
    assert res["factor"] == pytest.approx(FACTOR, rel=0.01)
    assert res["energia"] == pytest.approx(res["factor"] * res["energia_base"])
    assert res["forma"] == pytest.approx(np.full(24, 1 / 24))
    assert 2020 not in res["anios"] or fecha.month == 1
    assert all(f < iso(fecha) for f in res["fechas_fuente"] + res["fechas_base"])
    grupo = fecha.weekday() >= 5
    assert all((date.fromisoformat(f).weekday() >= 5) == grupo for f in res["fechas_fuente"])


def test_calcular_no_usa_fechas_desde_la_objetivo_y_excluye_2020():
    d = date(2025, 12, 24)
    alterado = {f: (v * 3 if f >= iso(d) or f == "2020-12-24" else v) for f, v in CURVAS.items()}
    assert fe.calcular(d, alterado, FESTIVOS)["energia"] == pytest.approx(fe.calcular(d, CURVAS, FESTIVOS)["energia"])


def test_calcular_la_base_salta_festivos_y_huecos():
    d = date(2025, 12, 24)
    res = fe.calcular(d, CURVAS, [*FESTIVOS, "2025-12-10"])
    assert res["fechas_base"] == ["2025-12-03", "2025-11-26", "2025-11-19"]
    sin_hueco = {f: v for f, v in CURVAS.items() if f != "2025-12-03"}
    assert fe.calcular(d, sin_hueco, FESTIVOS)["fechas_base"] == ["2025-12-10", "2025-11-26", "2025-11-19"]


def test_calcular_sin_historia_devuelve_none():
    assert fe.calcular(date(2025, 12, 23), CURVAS, FESTIVOS) is None
    solo_este_anio = {f: v for f, v in CURVAS.items() if f >= "2025-01-01"}
    assert fe.calcular(date(2025, 12, 24), solo_este_anio, FESTIVOS) is None
    assert fe.calcular(date(2025, 12, 24), {}, FESTIVOS) is None


def test_calcular_no_descarta_la_fecha_especial_marcada_como_festivo():
    marcados = [*FESTIVOS, "2025-12-31", "2024-12-31", "2021-12-31"]
    res = fe.calcular(date(2025, 12, 31), CURVAS, marcados)
    assert res is not None
    base = fe.calcular(date(2025, 12, 31), CURVAS, FESTIVOS)
    assert res["anios"] == base["anios"] and res["energia"] == pytest.approx(base["energia"])


@pytest.mark.parametrize("perfil", [None, "jamer"])
def test_mesa_trata_el_31_festivo_como_fecha_especial(perfil):
    semana = date(2025, 12, 29)
    ctx = build_context("Sintetica", semana, fecha_emision=semana - timedelta(days=1), historico=HIST,
                        festivos=[*FESTIVOS, "2025-12-31", "2024-12-31"])
    records = run_pipeline(ctx, ProveedorPlano(), params=perfiles.expandir(perfil, None))
    esp = records[4].result.diagnostics
    assert "2025-12-31" in esp["dias_automaticos"]
    assert esp["dias"]["2025-12-31"]["motivo"] == "31_dic"
    res = fe.calcular("2025-12-31", curvas_reales(ctx.historico), ctx.festivos)
    assert sum(records[4].result.curves["2025-12-31"]) == pytest.approx(res["energia"])
    assert approval_blockers(records) == []


# ---------------------------------------------------------------- paso especiales

@pytest.mark.parametrize("params", [{}, {"aplicar": False, "alpha": 0.0}, {"aplicar": True, "alpha": 0.25}])
def test_fecha_fija_se_aplica_al_100(params):
    ctx = _ctx(date(2025, 12, 22))
    result = especiales.step(ctx, _prev(ctx), params)
    res = fe.calcular("2025-12-24", curvas_reales(ctx.historico), ctx.festivos)
    dia = result.diagnostics["dias"]["2025-12-24"]
    assert sum(result.curves["2025-12-24"]) == pytest.approx(res["energia"])
    assert result.curves["2025-12-24"] == pytest.approx(res["forma"] * res["energia"])
    assert dia["aplicado"] is True and dia["automatico"] is True
    assert dia["motivo"] == "24_dic" and dia["factor"] == res["factor"]
    assert dia["energia_base_fecha"] == res["energia_base"] and dia["anios_fuente"] == res["anios"]
    assert "2025-12-24" in result.diagnostics["dias_ajustados"]
    alerta = next(a for a in result.alerts if a.codigo == "FECHA_ESPECIAL_APLICADA")
    assert alerta.nivel == "warning" and alerta.fechas == ["2025-12-24"]
    # el 26/12 (post-festivo) sigue como sugerencia; el 24 no
    assert not any(a.codigo == "ESPECIALES_SIN_BACKTEST" and "2025-12-26" not in result.diagnostics["dias_ajustados"]
                   for a in result.alerts)
    assert not any("2025-12-24" in a.fechas for a in result.alerts
                   if a.codigo in ("ESPECIALES_SUGERIDOS", "ESPECIALES_SIN_EVIDENCIA"))


def test_dos_de_enero_tiene_motivo_propio():
    ctx = _ctx(date(2024, 12, 30))
    result = especiales.step(ctx, _prev(ctx), {})
    assert result.diagnostics["dias_ajustados"] == ["2024-12-31", "2025-01-02"]
    assert result.diagnostics["dias"]["2025-01-02"]["motivo"] == "02_ene"


def test_fechas_fijas_false_solo_sugiere():
    ctx = _ctx(date(2025, 12, 22))
    result = especiales.step(ctx, _prev(ctx), {"fechas_fijas": False})
    assert result.curves == _prev(ctx)
    assert result.diagnostics["dias_ajustados"] == []
    assert [a.codigo for a in result.alerts if a.codigo.startswith("FECHA_ESPECIAL")] == []
    assert any(a.codigo == "ESPECIALES_SUGERIDOS" for a in result.alerts)


def test_sin_historia_queda_como_sugerencia_con_aviso():
    ctx = _ctx(date(2025, 12, 22), HIST[HIST["FECHA"] >= "2025-01-01"])
    result = especiales.step(ctx, _prev(ctx), {})
    assert result.curves == _prev(ctx)
    alerta = next(a for a in result.alerts if a.codigo == "FECHA_ESPECIAL_SIN_HISTORIA")
    assert alerta.nivel == "info" and alerta.fechas == ["2025-12-24"]
    assert any(a.codigo == "ESPECIALES_SUGERIDOS" for a in result.alerts)


def test_edicion_manual_se_respeta():
    ctx = _ctx(date(2025, 12, 22))
    result = especiales.step(ctx, _prev(ctx), {}, fechas_editadas=["2025-12-24"])
    assert result.curves == _prev(ctx)
    assert result.diagnostics["dias_preservados"] == ["2025-12-24"]
    assert result.diagnostics["dias_automaticos"] == []


@pytest.mark.parametrize("perfil", [None, "jamer"])
def test_pipeline_control_no_lee_la_fecha_fija_como_desvio(perfil):
    records = run_pipeline(_ctx(date(2025, 12, 22)), ProveedorPlano(), params=perfiles.expandir(perfil, None))
    assert records[4].result.diagnostics["dias_ajustados"] == ["2025-12-24"]
    ctrl = records[5].result
    assert ctrl.diagnostics["desvio_pp"] == pytest.approx(0.0, abs=1e-9)
    assert not any(a.codigo in ("TENDENCIA_FUERA_BANDA", "RECONCILIACION_ROTA") for a in ctrl.alerts)
    assert approval_blockers(records) == []
    assert not any("2025-12-24" in a.fechas for r in records for a in r.result.alerts
                   if a.codigo == "R1_SIN_MISMA_CLASE")


def test_especiales_editado_prevalece_sobre_la_fecha_fija():
    editada = {"2025-12-24": [1234.0] * 24}
    ov = StepRecord(4, "especiales", StepState.EDITADO, {}, StepResult(editada))
    records = run_pipeline(_ctx(date(2025, 12, 22)), ProveedorPlano(), overrides={4: ov})
    assert records[4].result.curves["2025-12-24"] == editada["2025-12-24"]


# ---------------------------------------------------------------- clase de día y referencias

def test_clase_dia_fecha_especial_y_prioridad():
    assert clase_dia("2026-12-24", FESTIVOS) == "fecha_especial"
    assert clase_dia("2025-01-02", FESTIVOS) == "fecha_especial"  # antes que post_festivo
    assert clase_dia("2025-01-02", FESTIVOS, especiales=False) == "post_festivo"
    assert clase_dia("2026-12-24", [*FESTIVOS, "2026-12-24"]) == "fecha_especial"
    assert clase_dia("2026-12-24", [*FESTIVOS, "2026-12-24"], especiales=False) == "festivo"


def test_ventana_por_mercado_y_override():
    assert fe.ventana_referencias("Antioquia") == fe.VENTANA_FIN_ANIO
    assert fe.ventana_referencias("Atlantico") is None
    ctx = _ctx(date(2025, 12, 22), ucp="Antioquia")
    assert ventana_ctx(ctx) == fe.VENTANA_FIN_ANIO
    ctx.extras["ventana_fin_anio"] = None
    assert ventana_ctx(ctx) is None


@pytest.mark.parametrize("fecha, dentro", [
    ("2025-12-21", False), ("2025-12-22", True), ("2026-01-06", True), ("2026-01-07", False),
])
def test_en_ventana_cruza_el_anio(fecha, dentro):
    assert fe.en_ventana(fecha, fe.VENTANA_FIN_ANIO) is dentro


def test_recientes_saltan_la_ventana_solo_fuera_de_ella():
    corte = date(2025, 1, 4)
    sin = seleccionar_recientes("2025-01-08", CURVAS, corte, FESTIVOS)
    con = seleccionar_recientes("2025-01-08", CURVAS, corte, FESTIVOS, ventana=fe.VENTANA_FIN_ANIO)
    assert sin.fechas == [date(2025, 1, 1) - timedelta(days=14)] or sin.fechas[0] >= date(2024, 12, 18)
    assert con.fechas == [date(2024, 12, 18)] and con.alertas == []
    dentro = seleccionar_recientes("2025-12-30", CURVAS, date(2025, 12, 27), FESTIVOS, ventana=fe.VENTANA_FIN_ANIO)
    assert dentro.fechas == [date(2025, 12, 23)]


def test_fecha_especial_no_es_referencia_ni_dispara_alerta():
    r = seleccionar_recientes("2025-01-07", CURVAS, date(2025, 1, 4), FESTIVOS)
    assert date(2024, 12, 31) not in r.fechas
    esp = seleccionar_recientes("2025-12-31", CURVAS, date(2025, 12, 27), FESTIVOS)
    assert esp.clase == "fecha_especial" and esp.alertas == [] and len(esp.fechas) == 1


def test_forma_y_nivel_no_usan_la_ventana():
    ctx = _ctx(date(2025, 1, 13), ucp="Antioquia")
    curvas, festivos = curvas_reales(ctx.historico), set(ctx.festivos)
    d = date(2025, 1, 15)  # miércoles; antes: 8/1, 1/1 festivo, 25/12 festivo, 18/12
    usados = forma._dias_mismo_dow(d, ctx, curvas, festivos, 3)
    assert not any(fe.en_ventana(f, fe.VENTANA_FIN_ANIO) for f in usados)

    ctx = _ctx(date(2025, 1, 6), ucp="Antioquia")
    energia = data.energia_diaria(ctx.historico)
    jueves = date(2025, 1, 9)  # 2/1 nunca es ancla; 26/12 solo si no hay ventana
    assert nivel._evidencia(jueves, ctx, energia, set(ctx.festivos), 364)["ancla"] == "2024-12-19"
    ctx.extras["ventana_fin_anio"] = None
    assert nivel._evidencia(jueves, ctx, energia, set(ctx.festivos), 364)["ancla"] == "2024-12-26"


def test_crecimiento_sin_ventana_alarga_hacia_atras():
    corte = date(2025, 1, 11)
    sin = crecimiento_interanual(CURVAS, corte, FESTIVOS)
    con = crecimiento_interanual(CURVAS, corte, FESTIVOS, ventana_fin_anio=fe.VENTANA_FIN_ANIO)
    assert con.n_pares > sin.n_pares - 8 and con.n_pares >= 14
    assert con.ventana[0] < sin.ventana[0] and con.ventana[1] == iso(corte)


# ---------------------------------------------------------------- homólogos

def test_nombres_observados_y_combinados():
    assert hh._normalize_holiday_name("A (observado); B (observed)") == "A; B"
    assert not any("(obs" in n for y in range(2019, 2031) for n in hh.colombia_holiday_map(y).values())


def test_festivo_combinado_encuentra_su_homologo():
    combinados = [f for y in range(2024, 2032) for f, n in hh.colombia_holiday_map(y).items() if ";" in n]
    assert combinados
    for f in combinados:
        d = date.fromisoformat(f)
        nombres = set(hh.holiday_name_for_date(d).split("; "))
        hom = hh.find_homologous_holiday_date(d, d.year - 1, FESTIVOS)
        assert nombres & set(hh.colombia_holiday_map(d.year - 1)[hom].split("; "))


# ---------------------------------------------------------------- mínimo de años, recorte, atraso y edición

def _solo_un_anio():
    return HIST[HIST["FECHA"] >= "2024-01-01"]


def test_con_un_solo_anio_no_se_aplica_y_muestra_el_factor():
    ctx = _ctx(date(2025, 12, 22), _solo_un_anio())
    reales = curvas_reales(ctx.historico)
    assert fe.calcular("2025-12-24", reales, ctx.festivos) is None
    assert fe.evaluar("2025-12-24", reales, ctx.festivos)["estado"] == fe.ESTADO_POCOS_ANIOS
    result = especiales.step(ctx, _prev(ctx), {})
    assert result.curves == _prev(ctx)
    dia = result.diagnostics["dias"]["2025-12-24"]
    assert dia["factor_estimado"] == pytest.approx(FACTOR, rel=0.01) and dia["automatico"] is False
    alerta = next(a for a in result.alerts if a.codigo == "FECHA_ESPECIAL_SIN_HISTORIA")
    assert "años anteriores" in alerta.mensaje and "0.8" in alerta.mensaje


@pytest.mark.parametrize("escala, esperado", [(1.5, fe.FACTOR_MAX), (0.5, fe.FACTOR_MIN)])
def test_factor_acotado_con_aviso(escala, esperado):
    curvas = {f: (v * escala if f[5:] == "12-24" else v) for f, v in CURVAS.items()}
    res = fe.calcular("2025-12-24", curvas, FESTIVOS)
    assert res["factor"] == esperado and res["recortado"] is True
    assert res["factor_estimado"] == pytest.approx(FACTOR * escala, rel=0.01)
    assert res["energia"] == pytest.approx(esperado * res["energia_base"])


def test_fechas_de_forma_coinciden_con_las_formas_usadas():
    res = fe.calcular("2025-12-24", CURVAS, FESTIVOS)
    assert res["fechas_forma"] == res["fechas_fuente"][: fe.ANIOS_FORMA]


def test_sin_semanas_recientes_tiene_alerta_propia():
    ctx = _ctx(date(2025, 12, 22), HIST[HIST["FECHA"] < "2025-09-01"])
    result = especiales.step(ctx, _prev(ctx), {})
    assert result.curves == _prev(ctx)
    alerta = next(a for a in result.alerts if a.codigo == "FECHA_ESPECIAL_SIN_SEMANAS")
    assert "2025-08-31" in alerta.mensaje
    assert not any(a.codigo == "FECHA_ESPECIAL_SIN_HISTORIA" for a in result.alerts)


def test_historico_atrasado_avisa_con_el_ultimo_dato():
    ctx = _ctx(date(2025, 12, 22), HIST[HIST["FECHA"] <= "2025-12-01"])
    result = especiales.step(ctx, _prev(ctx), {})
    assert result.diagnostics["dias_automaticos"] == ["2025-12-24"]
    alerta = next(a for a in result.alerts if a.codigo == "FECHA_ESPECIAL_BASE_ATRASADA")
    assert "2025-12-01" in alerta.mensaje
    al_dia = especiales.step(_ctx(date(2025, 12, 22)), _prev(ctx), {})
    assert not any(a.codigo == "FECHA_ESPECIAL_BASE_ATRASADA" for a in al_dia.alerts)


@pytest.mark.parametrize("paso", ["nivel", "forma", "especiales"])
def test_dia_editado_a_mano_no_figura_como_automatico(paso):
    editada = {"2025-12-24": [1234.0] * 24}
    orden = {"nivel": 2, "forma": 3, "especiales": 4}[paso]
    ov = StepRecord(orden, paso, StepState.EDITADO, {}, StepResult(editada))
    records = run_pipeline(_ctx(date(2025, 12, 22)), ProveedorPlano(), overrides={orden: ov})
    esp = records[4].result
    assert esp.diagnostics["dias_automaticos"] == []
    assert not any("2025-12-24" in a.fechas for a in esp.alerts
                   if a.codigo in ("FECHA_ESPECIAL_APLICADA", "ESPECIALES_SUGERIDOS"))
    assert approval_blockers(records) == []


# ---------------------------------------------------------------- clase del objetivo

def _clase(records, fecha):
    return records[2].result.diagnostics["dias"][fecha]["clase"]


def test_objetivo_conserva_su_clase_si_no_se_va_a_fijar():
    festivos = [*FESTIVOS, "2025-12-31", "2024-12-31"]

    def correr(hist, **params):
        ctx = build_context("Sintetica", date(2025, 12, 29), fecha_emision=date(2025, 12, 28),
                            historico=hist, festivos=festivos)
        return run_pipeline(ctx, ProveedorPlano(), params=perfiles.expandir("jamer", params or None))

    assert _clase(correr(HIST), "2025-12-31") == "fecha_especial"
    assert _clase(correr(_solo_un_anio()), "2025-12-31") == "festivo"
    assert _clase(correr(HIST, especiales={"fechas_fijas": False}), "2025-12-31") == "festivo"
    omitido = StepRecord(4, "especiales", StepState.OMITIDO, {}, StepResult({}))
    ctx = build_context("Sintetica", date(2025, 12, 29), fecha_emision=date(2025, 12, 28),
                        historico=HIST, festivos=festivos)
    records = run_pipeline(ctx, ProveedorPlano(), params=perfiles.expandir("jamer", None), overrides={4: omitido})
    assert _clase(records, "2025-12-31") == "festivo"
    # omitir por PATCH también recalcula nivel y forma
    de_nuevo = rerun_from(ctx, correr(HIST), 4, ProveedorPlano(), omitido)
    assert _clase(de_nuevo, "2025-12-31") == "festivo"
    assert seleccionar_recientes("2025-12-31", CURVAS, date(2025, 12, 27), festivos,
                                 objetivo_especial=False).clase == "festivo"


def test_fecha_fija_sin_aplicar_elige_referencia_como_siempre():
    # sábado 31/12/2022: sin aplicar, el 24/12 (sábado) vuelve a ser candidato; para un día corriente no
    args = ("2022-12-31", CURVAS, date(2022, 12, 24), FESTIVOS)
    assert seleccionar_recientes(*args, objetivo_especial=False).fechas == [date(2022, 12, 24)]
    assert seleccionar_recientes(*args).fechas == [date(2022, 12, 17)]
    corriente = seleccionar_recientes("2022-01-08", CURVAS, date(2022, 1, 1), FESTIVOS, objetivo_especial=False)
    assert date(2022, 1, 1) not in corriente.fechas
    sabado = seleccionar_recientes("2022-01-01", CURVAS, date(2021, 12, 25), [], objetivo_especial=False)
    assert sabado.fechas == [date(2021, 12, 25)]
    vetado = seleccionar_recientes("2023-01-07", CURVAS, date(2022, 12, 31), FESTIVOS, objetivo_especial=False)
    assert date(2022, 12, 31) not in vetado.fechas


# ---------------------------------------------------------------- análogos, forma "referencia" y post-festivo

def test_analogos_automaticos_vetan_fin_de_anio_y_respetan_el_mapa():
    ctx = _ctx(date(2025, 1, 13), ucp="Antioquia")
    d = date(2025, 1, 15)
    filtros = _analogos.filtros_efectivos(None, {2020}, 5)
    auto = _analogos.seleccion_dia(ctx, d, None, filtros)["items"]
    assert len(auto) == 5
    assert not any(fe.en_ventana(f, fe.VENTANA_FIN_ANIO) for f, _, _ in auto)
    mapa = {iso(d): ["2024-12-24"]}
    assert [f for f, _, _ in _analogos.seleccion_dia(ctx, d, mapa, filtros)["items"]] == ["2024-12-24"]


def test_ancla_de_analogos_salta_fin_de_anio():
    ctx = _ctx(date(2025, 1, 6), ucp="Antioquia")
    jueves = date(2025, 1, 9)
    energia, festivos = data.energia_diaria(ctx.historico), set(ctx.festivos)
    sel = {"seleccion": "analista", "items": [("2020-01-09", 1.0, None)]}

    def ancla():
        return _analogos.evidencia_analogos(ctx, jueves, sel, energia, festivos, set(), 6)["ancla"]

    assert ancla() == "2024-12-19"
    ctx.extras["ventana_fin_anio"] = None
    assert ancla() == "2024-12-26"


def test_forma_referencia_no_usa_la_ventana():
    ctx = _ctx(date(2025, 1, 13), ucp="Antioquia")
    ctx.semana_ref_inicio = date(2024, 12, 16)
    curvas, festivos = curvas_reales(ctx.historico), set(ctx.festivos)
    d = date(2025, 1, 22)  # referencia: 25/12; con desfase de 4 semanas
    _, usada, fechas, motivo = forma._forma_fuente(d, "referencia", 4, ctx, curvas, festivos)
    assert motivo == "referencia_no_disponible" and usada == "reciente" and "2024-12-25" not in fechas
    d = date(2025, 1, 21)  # referencia: martes 24/12
    assert forma._forma_fuente(d, "referencia", 4, ctx, curvas, festivos)[3] == "referencia_no_disponible"


@pytest.mark.parametrize("hist, params", [(HIST, {"fechas_fijas": False}), (HIST[HIST["FECHA"] >= "2024-01-01"], {})])
def test_dos_de_enero_sin_fijar_es_post_festivo(hist, params):
    ctx = _ctx(date(2024, 12, 30), hist)
    result = especiales.step(ctx, _prev(ctx), params)
    assert result.diagnostics["dias"]["2025-01-02"]["motivo"] == "post_festivo"
    assert result.curves["2025-01-02"] == _prev(ctx)["2025-01-02"]


def test_sin_semanas_es_warning_y_trae_el_factor_estimado():
    ctx = _ctx(date(2025, 12, 22), HIST[HIST["FECHA"] < "2025-09-01"])
    alerta = next(a for a in especiales.step(ctx, _prev(ctx), {}).alerts if a.codigo == "FECHA_ESPECIAL_SIN_SEMANAS")
    assert alerta.nivel == "warning" and "factor estimado 2025-12-24: 0.8" in alerta.mensaje


def test_fin_de_semana_dice_muestras_y_rango():
    ctx = _ctx(date(2026, 12, 28), _historico(date(2026, 12, 20)))  # 2/1/2027 es sábado
    result = especiales.step(ctx, _prev(ctx), {})
    dia = result.diagnostics["dias"]["2027-01-02"]
    assert dia["automatico"] is True and dia["muestras"] == 2
    assert dia["factor_min"] <= dia["factor_estimado"] <= dia["factor_max"]
    alerta = next(a for a in result.alerts if a.codigo == "FECHA_ESPECIAL_APLICADA")
    assert "2027-01-02: 2 muestras, factores" in alerta.mensaje


@pytest.mark.parametrize("semana, desde", [(date(2025, 12, 22), "nivel"), (date(2025, 8, 18), "especiales")])
def test_omitir_especiales_solo_retrocede_con_fecha_fija(semana, desde):
    ctx = _ctx(semana)
    records = run_pipeline(ctx, ProveedorPlano())
    omitido = StepRecord(4, "especiales", StepState.OMITIDO, {}, StepResult({}))
    de_nuevo = rerun_from(ctx, records, 4, ProveedorPlano(), omitido)
    assert (de_nuevo[2] is records[2]) is (desde == "especiales")
