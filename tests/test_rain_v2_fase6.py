"""Testes da fase 6 do rain_v2 (rótulos, bases e métricas), com dados sintéticos."""
import numpy as np
import pandas as pd
import pytest

from mapi_ai.rain_v2 import bases as B
from mapi_ai.rain_v2 import config as C
from mapi_ai.rain_v2 import metricas as M
from mapi_ai.rain_v2 import rotulos as R

T0 = pd.Timestamp("2024-04-01T00:00:00Z")
# Ponto em (-8.10, -34.95); A a ~1 km e B a ~3 km (as duas a até 5 km).
EST = pd.DataFrame({"station_id": ["A", "B"], "lat": [-8.109, -8.127], "lon": [-34.95, -34.95]})
LAT, LON = -8.10, -34.95


def leituras(mm: dict, estacao="A", horas=12, fora=()):
    """10 min por 10 min, `horas` horas; mm: índice do slot (1 = T0 + 10 min) -> mm; fora: slots marcados pelo QC."""
    n = horas * 6
    ts = [T0 + pd.Timedelta(minutes=10 * (i + 1)) for i in range(n)]
    return pd.DataFrame({"station_id": estacao, "ts": ts, "mm": [mm.get(i + 1, 0.0) for i in range(n)],
                         "fora": [(i + 1) in fora for i in range(n)]})


def test_rotulo_janela_soma_e_max10():
    # 6 mm no slot 9 (T0+90 min) e 20 mm no slot 10: janela 1 de t = T0+30 min é (T0+90, T0+150] -> só o slot 10
    lt = pd.concat([leituras({9: 6.0, 10: 20.0}), leituras({}, "B")])
    t = [T0 + pd.Timedelta(minutes=30)]
    r = R.rotulos(lt, EST, LAT, LON, t)
    assert r.y_soma_0.iloc[0] == pytest.approx(6.0)        # (T0+30, T0+90]: slot 9
    assert r.y_max10_0.iloc[0] == pytest.approx(6.0)
    assert r.y_atencao_10min_0.iloc[0] == 1.0              # 6 >= 5,4
    assert r.y_intermediario_10mmh_0.iloc[0] == 0.0
    assert r.y_soma_1.iloc[0] == pytest.approx(20.0)
    assert r.y_intermediario_10mmh_1.iloc[0] == 1.0
    assert r.y_forte_60min_1.iloc[0] == 0.0
    assert r.estacao_0.iloc[0] == "A"


def test_rotulo_qc_passa_para_a_vizinha_e_nao_vira_zero():
    # A tem leitura reprovada no QC dentro da janela 0: a janela usa B (mais longe); sem B, fica NaN
    t = [T0 + pd.Timedelta(hours=1)]
    a = leituras({8: 30.0}, fora={8})
    b = leituras({8: 2.0}, "B")
    r = R.rotulos(pd.concat([a, b]), EST, LAT, LON, t)
    assert r.estacao_0.iloc[0] == "B" and r.y_soma_0.iloc[0] == pytest.approx(2.0)
    r2 = R.rotulos(a, EST[EST.station_id == "A"], LAT, LON, t)
    assert np.isnan(r2.y_soma_0.iloc[0])
    assert np.isnan(r2.y_forte_60min_0.iloc[0])


def test_rotulo_estacao_sem_leitura_e_ausente():
    lt = leituras({}, horas=2)                             # A só até T0+2 h
    r = R.rotulos(lt, EST[EST.station_id == "A"], LAT, LON, [T0 + pd.Timedelta(hours=3)])
    assert np.isnan(r.y_soma_0.iloc[0])


def test_observado_ate_nao_ve_o_futuro():
    lt = leituras({7: 3.0, 13: 50.0})
    o = R.observado_ate(lt, EST[EST.station_id == "A"], LAT, LON, [T0 + pd.Timedelta(hours=2)])
    assert o.obs_soma_60.iloc[0] == pytest.approx(3.0)    # slot 7 = (T0+60, T0+70], dentro de (T0+60, T0+120]
    assert o.obs_max10_60.iloc[0] == pytest.approx(3.0)    # e os 50 mm do slot 13 (T0+130) ainda não chegaram


def test_bloco_e_teste_fechado():
    t = pd.Series(pd.to_datetime(["2025-09-30T19:50:00Z", "2025-09-30T20:10:00Z", "2025-10-01T00:00:00Z",
                                  "2026-03-01T00:00:00Z"], utc=True))
    assert list(C.bloco(t)) == ["treino", "guard", "calibracao", "teste"]
    with pytest.raises(PermissionError):
        R.linhas(blocos=("treino", "teste"))


def test_climatologia_so_no_treino():
    d = pd.DataFrame({"t": pd.to_datetime(["2025-10-02T12:00:00Z"], utc=True), "bloco": ["calibracao"]})
    with pytest.raises(ValueError):
        B.climatologia_ajustar(d)


def test_janela_numerica_as_of_e_fracao():
    # duas rodadas: publicada às 08:00 (1 mm/h) e às 14:00 (3 mm/h)
    horas = pd.date_range("2024-04-01T09:00:00Z", periods=10, freq="h")
    rod = pd.concat([
        pd.DataFrame({"issued_before_utc": pd.Timestamp("2024-04-01T08:00:00Z"),
                      "run_init_utc": pd.Timestamp("2024-04-01T00:00:00Z"), "hour_end_utc": horas, "precip_mm": 1.0}),
        pd.DataFrame({"issued_before_utc": pd.Timestamp("2024-04-01T14:00:00Z"),
                      "run_init_utc": pd.Timestamp("2024-04-01T06:00:00Z"), "hour_end_utc": horas + pd.Timedelta("6h"),
                      "precip_mm": 3.0})])
    t = pd.Series(pd.to_datetime(["2024-04-01T07:50:00Z", "2024-04-01T10:30:00Z", "2024-04-01T14:00:00Z"], utc=True))
    s, idade = B.janela_numerica(t, rod, 0)
    assert np.isnan(s[0])                                  # nada publicado até 07:50
    assert s[1] == pytest.approx(1.0)                      # meia hora de 11 h + meia de 12 h, rodada das 00
    assert idade[1] == pytest.approx(10.5)
    assert s[2] == pytest.approx(3.0)                      # às 14:00 já vale a rodada das 06


def test_pinball_crps_valor_unico_e_erro_absoluto():
    y = np.array([0.0, 2.0, 5.0])
    x = np.array([1.0, 2.0, 1.0])
    Q = np.column_stack([x, x, x])
    assert M.crps_quantis(y, Q, (0.1, 0.5, 0.9)) == pytest.approx(np.abs(y - x))


def test_ordenar_quantis():
    Q = M.ordenar_quantis(np.array([[3.0, 1.0, 2.0]]))
    assert list(Q[0]) == [1.0, 2.0, 3.0]


def test_brier_bss_e_escores():
    e = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0], float)
    p = np.array([0.9, 0.1, 0.0, 0.0, 0.6, 0.7, 0.0, 0.0, 0.0, 0.0])
    ref = np.full(10, 0.2)
    assert M.brier(p, e) == pytest.approx(np.mean((p - e) ** 2))
    assert M.bss(p, e, ref) == pytest.approx(1 - M.brier(p, e) / M.brier(ref, e))
    t = M.contingencia(p, e, 0.5)
    assert t == {"acertos": 2, "falsos": 1, "perdidos": 0, "negativos": 7}
    s = M.escores({"acertos": 6, "falsos": 3, "perdidos": 4, "negativos": 87})
    H, F = 0.6, 3 / 90
    esperado = (np.log(F) - np.log(H) - np.log(1 - F) + np.log(1 - H)) / (np.log(F) + np.log(H) + np.log(1 - F) + np.log(1 - H))
    assert s["pod"] == pytest.approx(0.6) and s["far"] == pytest.approx(1 / 3) and s["csi"] == pytest.approx(6 / 13)
    assert s["sedi"] == pytest.approx(esperado)
    assert np.isnan(M.escores(t)["sedi"])                  # H = 1: SEDI indefinido


def test_confiabilidade():
    c = M.confiabilidade([0.05, 0.05, 0.95], [0, 1, 1], bins=10)
    assert c[0]["n"] == 2 and c[0]["frequencia"] == 0.5 and c[9]["n"] == 1


def test_eventos_e_antecedencia():
    ini = pd.Series(pd.to_datetime(["2024-05-01T10:00Z", "2024-05-01T12:00Z", "2024-05-02T10:00Z"], utc=True))
    ev = M.eventos(ini, pd.Timedelta(hours=6))
    assert len(ev) == 2
    t = pd.Series(pd.date_range("2024-05-01T08:00Z", "2024-05-02T12:00Z", freq="10min"))
    aviso = (t == pd.Timestamp("2024-05-01T09:20Z")).to_numpy()
    a = M.antecedencia(t, aviso, ev.inicio, pd.Timedelta(hours=1))
    assert a.antecedencia_min.iloc[0] == pytest.approx(40.0)
    assert np.isnan(a.antecedencia_min.iloc[1])
    assert M.antecedencia_mediana(a.antecedencia_min) == -np.inf   # 1 de 2 perdido: a mediana cai


def test_bootstrap_ganho_igual_e_zero():
    perda = np.array([1.0, 2.0, 3.0, 4.0])
    blocos = np.array([0, 0, 1, 1])
    g, lo, hi = M.bootstrap_ganho(perda, perda, blocos, n=200)
    assert g == 0.0 and lo == 0.0 and hi == 0.0
    g, lo, hi = M.bootstrap_ganho(perda, perda / 2, blocos, n=200)
    assert g == pytest.approx(0.5) and lo == pytest.approx(0.5)


def test_blocos_contiguos_com_folga():
    from mapi_ai.rain_v2 import treino as TR
    t = pd.Series(pd.date_range("2024-04-01", periods=4 * 144, freq="10min", tz="UTC"))
    b = TR.blocos(t)
    assert set(b) == {-1, 0, 1, 2, 3}
    assert (np.diff(b[b >= 0]) >= 0).all()           # contíguos e em ordem
    assert (b == -1).sum() == 3 * 24                 # 3 cortes x 4 h de folga


def test_treinar_e_prever_sintetico():
    from mapi_ai.rain_v2 import treino as TR
    rng = np.random.default_rng(1)
    n = 3000
    t = pd.Series(pd.date_range("2024-04-01", periods=n, freq="10min", tz="UTC"))
    x = rng.gamma(0.3, 3, n)
    d = pd.DataFrame({"t": t, "bloco": "treino"})
    X = {}
    for k in C.JANELAS:
        y = np.clip(x * 0.8 + rng.normal(0, 0.5, n), 0, None)
        d[f"y_soma_{k}"] = y
        d[f"y_max10_{k}"] = y / 3
        for nome, (col, lim) in C.LIMIARES.items():
            d[f"y_{nome}_{k}"] = (d[f"y_{col}_{k}"] >= lim).astype(float)
        X[k] = pd.DataFrame({"p_60": x, "ruido": rng.normal(size=n)})
    TR.LGB.update(n_estimators=30)
    art = TR.treinar(d, X)
    p = TR.prever(art, X)
    for k in C.JANELAS:
        assert (p[f"q10_{k}"] <= p[f"q50_{k}"]).all() and (p[f"q50_{k}"] <= p[f"q90_{k}"]).all()
        assert p[f"p_intermediario_10mmh_{k}"].between(0, 1).all()
    assert not np.isnan(art["oof"][(0, "q50")][art["blocos"] >= 0]).any()
    with pytest.raises(ValueError):
        TR.treinar(d.assign(bloco="calibracao"), X)
