"""Critério de adoção e motor vetorizado da reconstrução da Fase 13 (projeto-mapi-api/docs/PRE-REGISTRO-FISICA-CANAIS.md)."""
import numpy as np
import pandas as pd
import pytest

from mapi_ai import bucket10 as B10
from mapi_ai import canal as K
from mapi_ai.flood import criterio_fase13 as CF
from mapi_ai.flood import reconstrucao as RE


def test_dias_forte_por_ano():
    idx = pd.date_range("2021-01-01 03:10", periods=730 * 144, freq="10min", tz="UTC")
    s = pd.Series(0.0, index=idx)
    for d in ("2021-03-01 15:00", "2021-07-10 12:00", "2022-05-05 18:00"):
        s.loc[pd.Timestamp(d, tz="UTC")] = 30.0
    assert CF.dias_forte_por_ano(s) == pytest.approx(3 / (730 / 365.25), abs=1e-9)


def test_dias_por_ano_em_recife():
    t = pd.Series(pd.to_datetime(["2023-02-06 01:00", "2023-02-06 02:00", "2023-02-06 05:00"], utc=True))
    # 01h e 02h UTC são 22h e 23h de 05/02 em Recife; 05h UTC é 06/02: dois dias
    assert CF.dias_por_ano(np.array([True, True, True]), t, anos=2.0) == pytest.approx(1.0)


def test_adota():
    assert CF.adota(1.5, 1.5) and not CF.adota(1.6, 1.5)


def test_ponto_step_sem_captacao_igual_ao_vb():
    ter = B10.Terreno(10_000.0, np.array([0.0, 1.0]), np.array([0.0, 1000.0]), 0.1)
    V, P, f = np.array([0.0, 50.0, 300.0]), np.array([0.0, 5.0, 12.0]), np.array([1.0, 0.5, 0.0])
    a = RE.VB(ter, 30.0).step(V, P, f)
    b = CF.ponto_step(V, P, f, area=10_000.0, bocas=(), cano_step=None, q_step=30.0)
    assert np.allclose(a, b)


def test_canal_step_igual_ao_simular_canal():
    c = K.Canal(nome="t", cota_rua_mdt_m=1.5, margem_mdt_m=1.4, base_mdt_m=1.0, area_bacia_m2=10_000.0,
                z_curva_m=np.array([0.0, 0.5, 1.0]), v_curva_m3=np.array([0.0, 1000.0, 3000.0]), vazao_m3s=1.0,
                largura_m=2.0, profundidade_m=1.0, declividade=0.01, n_central=0.015, n_pessimista=0.05,
                comporta="CADASTRO", bomba_m3s=0.0)
    P, M = np.array([10.0, 30.0, 0.0]), np.array([0.5, 1.6, 1.2])
    ref = K.simular_canal(P, M, c, "central")
    V = np.zeros(1)
    for k in range(3):
        V, z = CF.canal_step(V, np.array([P[k]]), np.array([M[k]]), c, K.capacidade_m3s(c, "central") * 600.0)
        assert z[0] == pytest.approx(ref["z_m"][k]) and V[0] == pytest.approx(ref["V_m3"][k])


def test_canal_step_com_bomba_pessimista_igual_ao_simular_canal():
    c = K.Canal(nome="t", cota_rua_mdt_m=1.5, margem_mdt_m=1.4, base_mdt_m=1.0, area_bacia_m2=1_000_000.0,
                z_curva_m=np.array([0.0, 0.5, 1.0]), v_curva_m3=np.array([0.0, 10_000.0, 30_000.0]), vazao_m3s=1.0,
                largura_m=2.0, profundidade_m=1.0, declividade=0.01, n_central=0.015, n_pessimista=0.05,
                comporta="CADASTRO", bomba_m3s=3.0, bomba_pessimista_m3s=2.0)
    P, M = np.array([10.0, 30.0, 0.0]), np.array([0.5, 2.6, 2.6])
    for cen in ("central", "pessimista"):
        ref = K.simular_canal(P, M, c, cen)
        V = np.zeros(1)
        for k in range(3):
            V, z = CF.canal_step(V, np.array([P[k]]), np.array([M[k]]), c, K.capacidade_m3s(c, cen) * 600.0,
                                 bomba_step=K.bomba_m3s(c, cen) * 600.0)
            assert z[0] == pytest.approx(ref["z_m"][k]) and V[0] == pytest.approx(ref["V_m3"][k])


# ---- emenda 4: regras fixas por decisão do Lucas ----

def _dias(tab):
    return lambda regras: tab["".join(sorted(regras)) or "hoje"]


def test_caminho_sem_fixas_igual_ao_procedimento():
    tab = {"hoje": 0, "A": 0, "B": 20, "C": 0, "D": 50, "ABCD": 70, "ABC": 30, "AC": 0}
    ativas, hist = CF.caminho_do_criterio(["A", "B", "C", "D"], (), _dias(tab), forte=12.0)
    assert ativas == ["A", "C"]
    assert [h["regras"] for h in hist] == ["ABCD", "ABC", "AC"]


def test_caminho_nunca_tira_regra_fixa():
    tab = {"hoje": 77, "B": 21, "C": 89, "BC": 40}
    ativas, hist = CF.caminho_do_criterio(["B", "C"], ("B",), _dias(tab), forte=11.0)
    assert ativas == ["B"]                                  # B fica por decisão, mesmo sem passar
    assert hist[-1] == {"regras": "B", "dias_ALERTA_ano": 21, "passa": False, "fixas": ["B"]}
