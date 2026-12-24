"""24/12, 31/12 y 2/1 en el Modelo Base (ambos caminos). Sin red."""

import numpy as np
import pandas as pd
import pytest

from src.models.daily_level_model import MODEL_KIND
from tests.test_daily_level_model import _crear_pipeline, _parchear_nivel_constante

FORMA = np.linspace(1.0, 2.0, 24) / np.linspace(1.0, 2.0, 24).sum()
ESPECIALES = {'12-24': 0.8, '12-31': 0.7, '01-02': 0.9}
COLS = [f'P{i}' for i in range(1, 25)]


def _hist(inicio, fin):
    """1000 MWh planos; en las fechas especiales, factor propio y forma inclinada."""
    idx = pd.date_range(inicio, fin)
    curvas = np.full((len(idx), 24), 1000.0 / 24)
    for i, d in enumerate(idx):
        factor = ESPECIALES.get(d.strftime('%m-%d'))
        if factor:
            curvas[i] = 1000.0 * factor * FORMA
    df = pd.DataFrame(curvas, columns=COLS)
    df.insert(0, 'TOTAL', curvas.sum(axis=1))
    df.insert(0, 'FECHA', idx)
    df['is_festivo'] = 0
    return df


def _diario(tmp_path, monkeypatch, hist):
    _parchear_nivel_constante(monkeypatch, 1200.0)
    pipe = _crear_pipeline(tmp_path, monkeypatch, {'model': 1, 'model_kind': MODEL_KIND}, hist,
                           festivos_api=[])
    return pipe.predict_next_n_days(20).set_index('fecha')


class _ModeloConstante:
    def predict(self, x):
        return np.array([1200.0])


def _clasico(tmp_path, monkeypatch, hist):
    pipe = _crear_pipeline(tmp_path, monkeypatch, {'model': _ModeloConstante()}, hist, festivos_api=[])

    def clima(start, days=30):
        return pd.DataFrame({'fecha': pd.date_range(start, periods=days), 'temp_mean': 22.0})

    monkeypatch.setattr(pipe, 'generate_climate_forecast', clima)
    return pipe.predict_next_n_days(20).set_index('fecha')


@pytest.mark.parametrize('camino', [_diario, _clasico])
def test_fechas_especiales_usan_base_reciente_y_forma_propia(tmp_path, monkeypatch, camino):
    out = camino(tmp_path, monkeypatch, _hist('2020-10-01', '2025-12-20'))
    for fecha, factor in [('2025-12-24', 0.8), ('2025-12-31', 0.7), ('2026-01-02', 0.9)]:
        fila = out.loc[fecha]
        assert fila['demanda_predicha'] == pytest.approx(1000.0 * factor)
        assert fila[COLS].to_numpy(dtype=float) == pytest.approx(1000.0 * factor * FORMA)
        assert fila['metodo_desagregacion'] == 'special'


@pytest.mark.parametrize('camino', [_diario, _clasico])
def test_sin_anios_anteriores_no_cambia_nada(tmp_path, monkeypatch, camino):
    out = camino(tmp_path, monkeypatch, _hist('2025-03-01', '2025-12-20'))
    assert (out.loc[['2025-12-24', '2025-12-31', '2026-01-02'], 'metodo_desagregacion'] != 'special').all()
    assert out.loc['2025-12-31', 'demanda_predicha'] == pytest.approx(1200.0)


def test_no_usa_datos_de_la_fecha_ni_posteriores(tmp_path, monkeypatch):
    pipe = _crear_pipeline(tmp_path, monkeypatch, {'model': 1, 'model_kind': MODEL_KIND},
                           _hist('2020-10-01', '2026-01-10'), festivos_api=[])
    curvas = pipe._curvas_reales()
    antes = pipe._calcular_especial(pd.Timestamp('2025-12-24'), curvas)
    alteradas = {f: ([v * 5 for v in c] if f >= '2025-12-24' else c) for f, c in curvas.items()}
    assert pipe._calcular_especial(pd.Timestamp('2025-12-24'), alteradas)['energia'] == antes['energia']


@pytest.mark.parametrize('falla', [False, True])
def test_is_festivo_del_historico_con_fines_de_semana_no_anula_el_calculo(tmp_path, monkeypatch, falla):
    """Histórico con is_festivo derivado de 'TIPO DIA' (fines de semana y otros marcados)."""
    hist = _hist('2020-10-01', '2025-12-20')
    hist['is_festivo'] = 1
    pipe = _crear_pipeline(tmp_path, monkeypatch, {'model': 1, 'model_kind': MODEL_KIND}, hist, festivos_api=[])
    if falla:
        def _sin_red(*a, **k):
            raise ConnectionError('sin red')
        monkeypatch.setattr(pipe.festivos_client, 'get_festivos', _sin_red)
    out = pipe._calcular_especial(pd.Timestamp('2025-12-24'), pipe._curvas_reales())
    assert out['energia'] == pytest.approx(800.0)
