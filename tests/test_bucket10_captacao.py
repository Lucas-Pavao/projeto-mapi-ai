"""Balde com captação a montante (onda 16, Fase 13; projeto-mapi-api/docs/PRE-REGISTRO-FISICA-CANAIS.md, regra A)."""
import numpy as np
import pytest

from mapi_ai import bucket10 as B10

TERR = B10.Terreno(area_m2=10_000.0, z_curva_m=np.array([0.0, 1.0]), v_curva_m3=np.array([0.0, 1000.0]), rua_rel_m=0.1)
P = np.array([0.0, 10.0, 30.0, 5.0, 0.0, 0.0])


def test_sem_captacao_identico():
    p = B10.Params10(q_cap_m3s=0.05)
    h0, V0, _ = B10.simular(P, TERR, p)
    h1, V1, _ = B10.simular(P, TERR, p, captacao=None)
    assert np.array_equal(h0, h1) and np.array_equal(V0, V1)
    a = B10.simular_passos(P, TERR, p)
    b = B10.simular_passos(P, TERR, p, captacao=None)
    assert all(np.array_equal(a[k], b[k]) for k in ("h_mm", "V_m3", "inflow_m3_h"))


def test_captacao_tira_entrada():
    cap = B10.Captacao(area_m2=10_000.0, bocas=((1_000.0, 1.0),), cano_m3s=None)
    r = B10.simular_passos(np.array([10.0]), TERR, B10.Params10(q_cap_m3s=0.0), captacao=cap)
    # 10 mm no passo: a boca de 1.000 m2 capta tudo o que chega a ela (8,6 m3 < 1 m3/s x 600 s)
    assert r["inflow_m3_h"][0] / 6.0 == pytest.approx(0.86 * 0.010 * (10_000.0 - 1_000.0))


def test_captacao_limitada_pela_boca():
    cap = B10.Captacao(area_m2=10_000.0, bocas=((5_000.0, 0.01),), cano_m3s=None)
    r = B10.simular_passos(np.array([10.0]), TERR, B10.Params10(q_cap_m3s=0.0), captacao=cap)
    # a boca capta no máximo 0,01 m3/s x 600 s = 6 m3 dos 43 m3 que chegam a ela
    assert r["inflow_m3_h"][0] / 6.0 == pytest.approx(0.86 * 0.010 * 10_000.0 - 6.0)


def test_cano_dividido():
    cap = B10.Captacao(area_m2=10_000.0, bocas=((5_000.0, 0.4),), cano_m3s=0.47)
    r = B10.simular_passos(np.array([60.0]), TERR, B10.Params10(q_cap_m3s=0.3), captacao=cap)
    # captado = min(0,4 x 600, 0,86 x 0,06 x 5.000) = 240 m3; sobra no cano (0,47 x 600 - 240) = 42 m3 < 0,3 x 600
    assert r["capacity_step_m3_h"][0] / 6.0 == pytest.approx(42.0)


def test_area_da_captacao_substitui_a_do_terreno():
    cap = B10.Captacao(area_m2=20_000.0, bocas=(), cano_m3s=None)
    r = B10.simular_passos(np.array([10.0]), TERR, B10.Params10(q_cap_m3s=0.0), captacao=cap)
    assert r["inflow_m3_h"][0] / 6.0 == pytest.approx(0.86 * 0.010 * 20_000.0)
