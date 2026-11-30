"""rain_v3 (bloco B do dado genérico): chuva do próprio ponto e alvo pela estação válida mais próxima (ADR 0037 da api)."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from mapi_ai.rain import config as C
from mapi_ai.rain import features as F

LAT, LON = -8.05531, -34.95116
# duas estações a até 5 km (a ~0,55 km e a ~3,3 km) e uma a mais de 6 km
ST = pd.DataFrame({"station_id": ["PERTO", "MEIO", "LONGE"], "lat": [LAT + 0.005, LAT + 0.03, LAT + 0.09], "lon": [LON, LON, LON]})
T = pd.Timestamp("2025-05-10T12:00:00Z")


def leituras(mm, ate=T + pd.Timedelta("6h")):
    ts = pd.date_range(T - pd.Timedelta("8h"), ate, freq="10min")
    return pd.concat([pd.DataFrame({"station_id": s, "ts": ts, "mm": v}) for s, v in mm.items()])


def test_entradas_do_ponto_pela_mais_proxima():
    r = leituras({"PERTO": 1.0, "MEIO": 3.0, "LONGE": 9.0})
    mx = F.features_at(r, ST, LAT, LON, [T])
    mp = F.features_at(r, ST, LAT, LON, [T], metodo="MAIS_PROXIMA")
    assert mx.p_10.iloc[0] == 3.0 and mp.p_10.iloc[0] == 1.0
    assert mp.p_60.iloc[0] == pytest.approx(6.0) and mp.p_180.iloc[0] == pytest.approx(18.0)
    assert mp.p_trend.iloc[0] == pytest.approx(0.0)                       # chuva constante: tendência zero
    # o contexto (setores e anéis) não muda com o método
    pd.testing.assert_series_equal(mx["r5_15_max_60"], mp["r5_15_max_60"])


def test_alvo_pela_mais_proxima():
    r = leituras({"PERTO": 1.0, "MEIO": 3.0, "LONGE": 9.0})
    mx = F.point_targets(r, ST, LAT, LON, [T], C.HORIZONS, C.THRESHOLDS)
    mp = F.point_targets(r, ST, LAT, LON, [T], C.HORIZONS, C.THRESHOLDS, metodo="MAIS_PROXIMA")
    assert mx.y_1h.iloc[0] == pytest.approx(18.0) and mp.y_1h.iloc[0] == pytest.approx(6.0)
    assert mp.peak_1h.iloc[0] == pytest.approx(6.0)


def test_mais_proxima_sem_dado_usa_a_proxima_valida():
    r = leituras({"MEIO": 3.0, "LONGE": 9.0})                           # a de 0,55 km não mandou nada
    mp = F.features_at(r, ST, LAT, LON, [T], metodo="MAIS_PROXIMA")
    assert mp.p_10.iloc[0] == 3.0
    y = F.point_targets(r, ST, LAT, LON, [T], C.HORIZONS, C.THRESHOLDS, metodo="MAIS_PROXIMA")
    assert y.y_1h.iloc[0] == pytest.approx(18.0)


def test_metodo_desconhecido_falha():
    with pytest.raises(ValueError):
        F.features_at(leituras({"PERTO": 1.0}), ST, LAT, LON, [T], metodo="IDW")


def test_variante_padrao_e_o_rain_v1():
    assert C.MODEL_VERSION == "rain_v1" and C.METODO_PONTO == "MAXIMO"
    assert C.DATASET == C.ROOT / "data" / "rain" / "dataset.pkl.gz" and C.MODELS_DIR == C.ROOT / "models" / "v4" / "rain"


def test_variante_rain_v3_pelo_ambiente():
    code = ("import json; from mapi_ai.rain import config as C; print(json.dumps({'v': C.MODEL_VERSION, 'm': C.METODO_PONTO, "
            "'ds': str(C.DATASET), 'md': str(C.MODELS_DIR), 'rd': str(C.REPORTS_DIR), 'rd_in': str(C.READINGS)}))")
    env = {**os.environ, "MAPI_RAIN_VERSION": "rain_v3", "PYTHONPATH": str(C.ROOT)}
    out = json.loads(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout)
    assert out["v"] == "rain_v3" and out["m"] == "MAIS_PROXIMA"
    assert out["ds"].endswith("data/rain_v3/dataset.pkl.gz") and out["md"].endswith("models/rain_v3")
    assert out["rd"].endswith("reports/rain_v3")
    assert out["rd_in"].endswith("data/rain/ped_10min.csv.gz")           # as leituras são as mesmas do rain_v1


def test_saidas_do_rain_v3_nao_tocam_as_do_rain_v1():
    code = ("import json; from mapi_ai.rain import oof, perfil, simulate_v1b as S, train; "
            "print(json.dumps([str(oof.OUT), str(perfil.OUT), str(S.OUT_DATA), str(S.OUT_MODELS), str(S.OUT_REPORT), str(train.PRED)]))")
    env = {**os.environ, "MAPI_RAIN_VERSION": "rain_v3", "PYTHONPATH": str(C.ROOT)}
    outs = json.loads(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout)
    for o in outs:
        assert "rain_v3" in o, o


def test_regras_de_alerta_usam_o_modelo_servido_em_1h():
    from mapi_ai.rain import alert_rules as AR
    assert AR.modelo_1h({"horizons": {"1h": {"model": "gb_rede_om"}}}) == "gb_rede_om"
    assert AR.modelo_1h({"horizons": {"1h": {"model": "gb_rede"}}}) == "gb_rede"


def test_avisos_antes_de_comecar_a_chover():
    from mapi_ai.rain import alert_rules as AR
    n = 30
    rows = pd.DataFrame({"slug": ["X"] * n})
    p = np.zeros(n); p[8:12] = 0.9                                     # aviso liga em 8
    p10 = np.zeros(n); p10[9:12] = 5.0
    p30 = np.full(n, 1.0)
    p60 = np.zeros(n); p60[10:] = 10.0                                 # no passo 8 ainda não chovia no ponto
    ev = pd.DataFrame({"slug": ["X"], "i": [11]})
    r = AR.evaluate_rules(rows, p, p10, p30, ev, 0.5, 0.5, 0, p60=p60)
    assert r["avisados"] == 1 and r["avisados_antes_de_chover"] == 1
    p60b = np.full(n, 10.0)                                            # já chovia: não conta
    assert AR.evaluate_rules(rows, p, p10, p30, ev, 0.5, 0.5, 0, p60=p60b)["avisados_antes_de_chover"] == 0
