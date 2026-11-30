"""Checagem sem rótulo do portão de Ibura na Fase 15 (projeto-mapi-api/docs/superpowers/plans/2026-11-30-fase15-etapa-chuva.md,
Task 5): balde contínuo sobre a chuva medida, com a chuva medida como projeção de 6 h."""
import numpy as np
import pandas as pd
import pytest

from mapi_ai import bucket10 as B10
from mapi_ai.flood import checagem_fase15 as CK
from mapi_ai.flood import generico as G

TER = B10.Terreno(10_000.0, np.array([0.0, 0.5, 1.0]), np.array([0.0, 50.0, 2000.0]), 0.2)
PRM = G.ParamsGenerico("X", 10_000.0, "qualquer_via", None, 1.31, None, False, "MARE_FORA_DO_NUCLEO")


def test_simula_continuo_igual_ao_passo_a_passo():
    cfg = G.ConfigGenerico(TER, PRM, 30)
    mm = np.array([0.0, 12.0, 15.0, 2.0, 0.0])
    mare = np.zeros(5)
    lam = CK.simula_continuo(cfg, mm, mare)
    V, Vc, ref = np.zeros(1), np.zeros(1), []
    for k in range(5):
        V, Vc, zc = cfg.step(V, Vc, mm[k:k + 1], mare[k:k + 1])
        ref.append(cfg.sheet_mm(V, zc)[0])
    assert np.allclose(lam[:, 0], ref)


def test_varios_c_ef_de_uma_vez():
    cfg = G.ConfigGenerico(TER, PRM, 30)
    cfg.q = np.array([10.0, 1000.0])
    lam = CK.simula_continuo(cfg, np.array([20.0, 20.0]), np.zeros(2))
    assert lam.shape == (2, 2) and lam[1, 0] > 0 and lam[1, 1] == 0.0


def test_lacuna_zera_o_estado_e_nao_conta():
    cfg = G.ConfigGenerico(TER, PRM, 30)
    mm = np.array([20.0, np.nan, 0.0])
    lam = CK.simula_continuo(cfg, mm, np.zeros(3))
    assert lam[0, 0] > 0 and np.isnan(lam[1, 0]) and lam[2, 0] == 0.0
    lam2 = CK.simula_continuo(cfg, np.array([20.0, 0.0]), np.array([0.0, np.nan]))
    assert np.isnan(lam2[1, 0])


def test_alerta_olha_6h_a_frente():
    lam = np.zeros((80, 1)); lam[40, 0] = 150.0
    a = CK.alerta_medido(lam, passos=36)
    assert not a[3, 0] and a[4, 0] and a[40, 0] and not a[41, 0]


def test_alerta_em_passo_sem_dado_e_falso():
    lam = np.zeros((10, 1)); lam[5, 0] = np.nan; lam[6, 0] = 200.0
    a = CK.alerta_medido(lam, passos=36)
    assert not a[5, 0] and a[4, 0]


def test_dias_por_ano_conta_so_passos_calculados():
    idx = pd.date_range("2023-01-01 03:10", periods=2 * 144, freq="10min", tz="UTC")
    lam = np.zeros((len(idx), 1)); lam[144:, 0] = np.nan          # segundo dia sem dado
    a = np.zeros((len(idx), 1), bool); a[10, 0] = True
    assert CK.dias_por_ano(a, lam, idx)[0] == pytest.approx(1 / (144 / (144 * 365.25)))


def test_resumo_serie():
    idx = pd.date_range("2023-02-05 03:10", periods=2 * 144, freq="10min", tz="UTC")   # 05/02 e 06/02 de Recife
    s = pd.Series(0.0, index=idx)
    s.iloc[150:156] = 5.0                                                              # 30 mm em 1 h no dia 06/02
    r = CK.resumo_serie(s, dia="2023-02-06")
    anos = 2 * 144 / (144 * 365.25)
    assert r["total_mm_ano"] == pytest.approx(30 / anos, rel=1e-3)
    assert r["dias_FORTE_ano"] == pytest.approx(1 / anos, rel=1e-3)
    assert r["dia_mm"] == pytest.approx(30.0)


def test_c_ef_e_regras_saem_dos_dados_do_ponto():
    # faixa do cadastro e teto do cano (capacidade_efetiva.json); B se há saída cadastrada; D se há canal a <= 50 m
    assert CK.c_ef_do_ponto("AV_RECIFE_IBURA") == (0.0837, 0.3346, 0.8959)
    assert CK.regras_do_ponto("AV_RECIFE_IBURA") == {"A (sem maré)": "A", "A+B": "AB", "A+D": "AD"}
    assert CK.c_ef_do_ponto("MASCARENHAS_IMBIRIBEIRA") == (0.1377, 0.2648)
    assert CK.regras_do_ponto("MASCARENHAS_IMBIRIBEIRA") == {"A (sem maré)": "A", "A+B": "AB"}


def test_sem_b_nao_cai_na_regra_linear_antiga():
    # Mascarenhas tem refluxo NIVEL na Fase 13; a linha "A (sem maré)" não pode usar a regra linear antiga
    cfg = CK._config("MASCARENHAS_IMBIRIBEIRA", "A", (0.1377,))
    assert np.allclose(cfg.fator(np.array([-0.5, 1.5, 1.9]), None), 1.0)
    cfg_b = CK._config("MASCARENHAS_IMBIRIBEIRA", "AB", (0.1377,))
    assert cfg_b.fator(np.array([1.9]), None)[0] < 1.0


def test_resumo_dos_pontos_tem_o_aceite_de_ibura():
    r = CK.resumo_pontos()
    assert r["AV_RECIFE_IBURA"]["MAIS_PROXIMA"]["dia_mm"] == pytest.approx(98.4, abs=0.05)
    assert set(r) == set(CK.PONTOS)
