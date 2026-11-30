"""Núcleo do balde genérico (onda 16, Fase 14; projeto-mapi-api/docs/PRE-REGISTRO-BALDE-GENERICO.md, seção 2)."""
import json

import numpy as np
import pandas as pd
import pytest

from mapi_ai import bucket10 as B10
from mapi_ai.flood import criterio_fase13 as CF
from mapi_ai.flood import generico as G

TER = B10.Terreno(10_000.0, np.array([0.0, 0.5, 1.0]), np.array([0.0, 500.0, 2000.0]), 0.2)


def _prm(soleira=None, rua=1.31, area=10_000.0, entra=None):
    entra = soleira is not None and soleira < G.PREAMAR_MAX_MDT_M and soleira < rua if entra is None else entra
    return G.ParamsGenerico(slug="X", area_m2=area, area_fonte="qualquer_via", motivo_area=None, rua_mdt_m=rua,
                            soleira_mdt_m=soleira, mare_entra=entra, motivo=None if entra else "SEM_DRENAGEM")


def test_q_passo():
    assert G.q_passo_m3(60, 10_000) == pytest.approx(86.0)


def test_balde_nao_enche_com_chuva_igual_a_i_eq():
    cfg = G.ConfigGenerico(TER, _prm(), 40)
    V, Vc = np.zeros(1), np.zeros(1)
    for _ in range(30):
        V, Vc, _z = cfg.step(V, Vc, np.array([40 / 6]), np.array([0.0]))
    assert V[0] == pytest.approx(0.0, abs=1e-9)
    V, _, _ = cfg.step(V, Vc, np.array([1.1 * 40 / 6]), np.array([0.0]))
    assert V[0] > 0


def test_fator_so_com_drenagem_abaixo_da_preamar():
    mare = np.array([1.0, 1.5])
    assert np.allclose(G.fator(_prm(soleira=2.0, rua=3.0), mare), 1.0)
    assert G.fator(_prm(soleira=0.0, rua=1.31), mare)[0] == pytest.approx(np.sqrt(0.31 / 1.31))


def test_drenagem_acima_da_rua_nao_quebra(tmp_path):
    g, c = tmp_path / "g.json", tmp_path / "c.json"
    g.write_text(json.dumps({"pontos": {"X": {"rua_mdt_m": 1.31, "soleira_mdt_m": 1.5, "motivo": None}}}))
    c.write_text(json.dumps({"pontos": {"X": {"area_qualquer_via_m2": 5000.0}}}))
    prm = G.carregar("X", 1000.0, generico_path=g, captacao_path=c, com_mare=True)
    assert not prm.mare_entra and prm.motivo == "DRENAGEM_ACIMA_DA_RUA"
    assert np.allclose(G.fator(prm, np.array([0.0, 2.0])), 1.0)


def test_sem_drenagem_fator_um(tmp_path):
    g, c = tmp_path / "g.json", tmp_path / "c.json"
    g.write_text(json.dumps({"pontos": {"X": {"rua_mdt_m": 7.679, "soleira_mdt_m": None, "motivo": "SEM_DRENAGEM"}}}))
    c.write_text(json.dumps({"pontos": {"X": {"area_qualquer_via_m2": 5000.0}}}))
    prm = G.carregar("X", 1000.0, generico_path=g, captacao_path=c, com_mare=True)
    assert prm.motivo == "SEM_DRENAGEM" and np.allclose(G.fator(prm, np.array([1.7])), 1.0)


def test_step_igual_ponto_step():
    prm = _prm(soleira=0.0, rua=1.31)
    cfg = G.ConfigGenerico(TER, prm, 50)
    V, P, M = np.array([0.0, 40.0, 300.0]), np.array([0.0, 5.0, 12.0]), np.array([-0.5, 0.8, 1.6])
    ref = CF.ponto_step(V, P, G.fator(prm, M), prm.area_m2, (), None, G.q_passo_m3(50, prm.area_m2))
    assert np.allclose(cfg.step(V, np.zeros(3), P, M)[0], ref)


def test_carregar_area_por_qualquer_via():
    prm = G.carregar("AV_RECIFE_IBURA", 1146.0, com_mare=True)
    assert prm.area_m2 == pytest.approx(10878.94, abs=0.01) and prm.area_fonte == "qualquer_via"
    assert prm.rua_mdt_m == pytest.approx(1.31) and prm.soleira_mdt_m == pytest.approx(0.529) and prm.mare_entra


def test_mare_fora_do_nucleo_por_padrao():
    # emenda 1 do pré-registro: f = 1 no núcleo; a soleira continua registrada para o acréscimo da maré
    prm = G.carregar("AV_RECIFE_IBURA", 1146.0)
    assert not prm.mare_entra and prm.motivo == "MARE_FORA_DO_NUCLEO" and prm.soleira_mdt_m == pytest.approx(0.529)
    assert np.allclose(G.fator(prm, np.array([1.77, 0.0])), 1.0)


def test_carregar_sem_via_usa_point_terrain(tmp_path):
    g, c = tmp_path / "g.json", tmp_path / "c.json"
    g.write_text(json.dumps({"pontos": {"X": {"rua_mdt_m": 41.61, "soleira_mdt_m": 37.23, "motivo": None}}}))
    c.write_text(json.dumps({"pontos": {"X": {"area_qualquer_via_m2": None, "motivo": "nenhum pixel de via a 20 m"}}}))
    prm = G.carregar("X", 3088.0, generico_path=g, captacao_path=c, com_mare=True)
    assert prm.area_m2 == 3088.0 and prm.area_fonte == "point_terrain"
    assert prm.motivo_area == "nenhum pixel de via a 20 m"
    assert not prm.mare_entra and prm.motivo == "DRENAGEM_ACIMA_DA_PREAMAR"


class _PtFalso:
    def __init__(self):
        self.ter = TER
        self.rows = pd.DataFrame({"t": pd.to_datetime(["2023-02-06 12:00", "2023-02-06 12:10", "2023-02-06 12:20"],
                                                      utc=True), "part": "train"})
        self.idx = np.array([0, 1, 2])
        self.chamadas = []

    def _nivel(self, cfg, sc):
        self.chamadas.append((cfg.q, sc))
        return np.array([True, False, False]) if sc == "q50" else np.array([True, True, False])


def test_flags_atencao_usa_0_6_i_eq_no_q95():
    pt, prm = _PtFalso(), _prm()
    t, alerta, atencao = G.flags(pt, prm, 50)
    assert pt.chamadas == [(pytest.approx(G.q_passo_m3(50, prm.area_m2)), "q50"),
                           (pytest.approx(G.q_passo_m3(30, prm.area_m2)), "q95")]
    assert alerta.tolist() == [True, False, False] and atencao.tolist() == [False, True, False] and len(t) == 3
