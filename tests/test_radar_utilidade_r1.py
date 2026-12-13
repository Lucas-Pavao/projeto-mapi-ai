"""Testes da R1.5 do radar (pré-registro em projeto-mapi-api/docs/PRE-REGISTRO-RADAR-R1-UTILIDADE.md), sintéticos."""
import numpy as np
import pandas as pd
import pytest

from mapi_ai.radar import utilidade_r1 as U

T = pd.Timestamp("2026-11-20T12:00:00Z")


def bloco(sid, ini_min, dur, mm):
    ini = T + pd.Timedelta(minutes=ini_min)
    return {"canonical_id": sid, "station_id": sid, "lat": -8.1, "lon": -34.9, "interval_start_utc": ini,
            "ts_utc": ini + pd.Timedelta(minutes=dur), "value": mm}


def test_intervalos_regras_da_secao_1():
    b = pd.DataFrame([bloco("A", 0, 10, 1.2), bloco("A", 10, 60, 0.0), bloco("A", 70, 30, 4.0), bloco("B", 0, 10, 0.4)])
    iv = U.intervalos(b, fora={("B", int((T + pd.Timedelta(minutes=10)).timestamp()))})
    a = iv[iv.estacao == "A"]
    assert len(a) == 1 + 6                          # 10 min molhado + seco de 60 min em 6; o molhado de 30 min sai
    assert a.mm.sum() == pytest.approx(1.2)
    assert (iv.estacao == "B").sum() == 0           # reprovado no QC


def test_eventos_separados_por_6h_com_margem():
    iv = pd.DataFrame({"fim": pd.to_datetime([T, T + pd.Timedelta(hours=2), T + pd.Timedelta(hours=9)], utc=True),
                       "mm": [1.0, 0.5, 0.3]})
    ev = U.eventos(iv)
    assert len(ev) == 2
    assert ev.ini.iloc[0] == T - pd.Timedelta(minutes=70) and ev.fim.iloc[0] == T + pd.Timedelta(hours=3)
    n = U.no_evento(pd.Series([T + pd.Timedelta(hours=2, minutes=30), T + pd.Timedelta(hours=5)]), ev)
    assert list(n) == [0, -1]


def test_dias_secos():
    iv = pd.DataFrame({"fim": pd.to_datetime(["2026-11-20T12:00Z", "2026-11-21T12:00Z", "2026-11-22T00:00Z"], utc=True),
                       "mm": [0.0, 0.5, 0.0]})
    assert U.dias_secos(iv) == {pd.Timestamp("2026-11-20", tz="UTC")}   # 22/11 00:00 é o fim do dia 21


def test_leitura_pixel_e_3x3():
    lo = np.zeros((5, 5)); lo[2, 3] = 8.0; lo[0, 0] = np.nan
    cinza = np.zeros((5, 5), bool)
    px, m, g = U.leitura(lo, cinza, 2, 2)
    assert px == 0.0 and m == 8.0 and not g
    lo2 = np.full((5, 5), np.nan)
    assert np.isnan(U.leitura(lo2, cinza, 2, 2)[1])


def test_imagem_do_intervalo():
    assert U.imagem_do_intervalo(pd.Timestamp("2026-11-20T12:10Z")) == pd.Timestamp("2026-11-20T12:05Z")


def test_metricas_e_veredito():
    rng = np.random.default_rng(0)
    ev = np.repeat(np.arange(6), 20)
    p = rng.gamma(0.5, 1.5, len(ev))
    r = p * 6.0 + rng.normal(0, 0.5, len(ev))        # radar em mm/h ~ pluviômetro em mm/10 min x 6
    m = U.metricas(r, p, ev, n_boot=200)
    assert m["spearman"] > 0.8 and m["pares"] == 120
    assert U.veredito(m) in ("PASSA", "INCONCLUSIVO")
    m2 = dict(m, pares_pluv_5mmh=10)
    assert U.veredito(m2) == "INCONCLUSIVO"
    m3 = dict(m, pares_pluv_5mmh=40, eventos_com_pluv_5mmh=6, pod=0.4)
    assert U.veredito(m3) == "NAO_PASSA"
    m4 = dict(m3, pod=0.6, far=0.3, spearman=0.5, spearman_ic95=[0.2, 0.7])
    assert U.veredito(m4) == "PASSA"
