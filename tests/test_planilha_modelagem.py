"""Testes das contas da planilha da modelagem (classes, série, transições, fila, maré)."""
import math

import numpy as np
import pandas as pd
import pytest

from mapi_ai import planilha_modelagem as PM

T0 = pd.Timestamp("2024-01-01T00:00:00Z")


def _blocos(linhas):
    df = pd.DataFrame(linhas, columns=["canonical_id", "km", "ts", "minutos", "mm", "aceito"])
    df["ts"] = pd.to_datetime(df.ts, utc=True)
    return df


# ---------------- classes ----------------
def test_classes_nos_cortes():
    v = [0.0, 0.0001, 4.9999, 5.0, 25.1499, 25.15, 80.0, np.nan]
    assert list(PM.classe(v)) == ["SECA", "FRACA", "FRACA", "MODERADA", "MODERADA", "FORTE", "FORTE", None]


def test_hora_invalida_nunca_vira_seca():
    assert PM.classe([np.nan])[0] is None


# ---------------- série ----------------
def test_tamanho_do_bloco_usa_inicio_declarado_ou_leitura_anterior():
    ts = pd.Series(pd.to_datetime(["2024-01-01T01:00Z", "2024-01-01T01:00Z", "2024-01-01T01:00Z"], utc=True))
    ini = pd.Series(pd.to_datetime(["2024-01-01T00:50Z", None, "2024-01-01T01:00Z"], utc=True))
    ant = pd.Series(pd.to_datetime([None, "2024-01-01T00:00Z", None], utc=True))
    m = PM.minutos_do_bloco(ts, ini, ant)
    assert m.iloc[0] == 10 and m.iloc[1] == 60 and np.isnan(m.iloc[2])


def test_bloco_de_60_min_espalha_em_6_passos_e_marca_longo():
    b = _blocos([("A", 1.0, "2024-01-01T01:00Z", 60, 1.2, True)])
    p = PM.compor_passos(b)
    assert len(p) == 6
    assert p.mm.round(6).tolist() == [0.2] * 6
    assert p.longo.all()
    h = PM.horas(p, pd.date_range("2024-01-01T01:00Z", periods=1, freq="h"))
    assert h.valida.iloc[0] and h.mm.iloc[0] == pytest.approx(1.2)
    assert h.passos_longos.iloc[0] == 6
    assert h.mm_de_bloco_longo.iloc[0] == pytest.approx(1.2)


def test_bloco_maior_que_60_min_ou_rejeitado_pelo_qc_sai():
    b = _blocos([("A", 1.0, "2024-01-01T02:00Z", 70, 5.0, True),
                 ("A", 1.0, "2024-01-01T01:00Z", 10, 5.0, False)])
    assert PM.compor_passos(b).empty


def test_mais_proxima_e_maximo_no_passo():
    b = _blocos([("PERTO", 0.5, "2024-01-01T00:10Z", 10, 1.0, True),
                 ("LONGE", 3.0, "2024-01-01T00:10Z", 10, 4.0, True)])
    assert PM.compor_passos(b, "MAIS_PROXIMA").estacao.iloc[0] == "PERTO"
    assert PM.compor_passos(b, "MAXIMO").mm.iloc[0] == 4.0


def test_estacao_rejeitada_pelo_qc_cai_para_a_seguinte():
    b = _blocos([("PERTO", 0.5, "2024-01-01T00:10Z", 10, 9.0, False),
                 ("LONGE", 3.0, "2024-01-01T00:10Z", 10, 1.0, True)])
    p = PM.compor_passos(b)
    assert p.estacao.iloc[0] == "LONGE" and p.mm.iloc[0] == 1.0


def test_hora_so_vale_com_os_6_passos_e_registra_estacao_mista():
    linhas = [("A", 0.5, f"2024-01-01T00:{m:02d}Z", 10, 1.0, True) for m in (10, 20, 30, 40, 50)]
    b = _blocos(linhas)
    fins = pd.date_range("2024-01-01T01:00Z", periods=1, freq="h")
    h = PM.horas(PM.compor_passos(b), fins)
    assert not h.valida.iloc[0] and np.isnan(h.mm.iloc[0])          # falta o passo de 01:00
    b = _blocos(linhas + [("B", 2.0, "2024-01-01T01:00Z", 10, 3.0, True)])
    h = PM.horas(PM.compor_passos(b), fins)
    assert h.valida.iloc[0] and h.mm.iloc[0] == pytest.approx(8.0)
    assert h.estacao.iloc[0] == "MISTA:A+B"


# ---------------- episódios e transições ----------------
def test_transicoes_nao_atravessam_lacuna():
    c = np.array(["SECA", "SECA", "FRACA", None, "FORTE", "SECA"], dtype=object)
    N, T, H = PM.transicoes(c)
    assert N.loc["SECA", "FRACA"] == 1
    assert N.loc["FRACA", "FORTE"] == 0             # lacuna no meio
    assert N.loc["FORTE", "SECA"] == 1
    assert T["SECA"] == 2 and T["FRACA"] == 0 and H["SECA"] == 3


def test_q_e_atraso():
    c = np.array(["SECA"] * 9 + ["FRACA"] + ["SECA"] * 10, dtype=object)
    N, T, H = PM.transicoes(c)
    Q = PM.matriz_q(N, T)
    assert Q.loc["SECA", "FRACA"] == pytest.approx(1 / 18)
    assert T["SECA"] / N.loc["SECA", "FRACA"] == pytest.approx(18.0)
    assert Q.loc["SECA", "SECA"] == pytest.approx(-1 / 18)


def test_estacionaria_bate_com_a_fracao_numa_cadeia_de_dois_estados():
    Q = pd.DataFrame([[-0.1, 0.1], [0.3, -0.3]], index=["a", "b"], columns=["a", "b"])
    pi = PM.estacionaria(Q)
    assert pi["a"] == pytest.approx(0.75) and pi["b"] == pytest.approx(0.25)


def test_episodios_censura_na_lacuna_e_na_borda():
    c = np.array(["SECA", "SECA", "FRACA", "SECA", None, "SECA"], dtype=object)
    ep = PM.episodios(c)
    assert ep.horas.tolist() == [2, 1, 1, 1]
    assert ep.censurado.tolist() == [True, False, True, True]


# ---------------- fila ----------------
def test_p_cheia_formula_fechada():
    rho = 0.5
    assert PM.p_cheia(rho) == pytest.approx(rho ** 5 * (1 - rho) / (1 - rho ** 6))
    assert PM.p_cheia(1.0) == pytest.approx(1 / 6)
    assert PM.p_cheia(1.0 + 1e-12) == pytest.approx(1 / 6)
    assert PM.p_cheia(1.0 + 1e-4) == pytest.approx(1 / 6, abs=1e-4)   # contínua em 1
    assert PM.p_cheia(50.0) == pytest.approx(1 - 1 / 50, abs=1e-3)    # rho grande: quase sempre cheia
    assert math.isnan(PM.p_cheia(float("nan")))


def test_rho_nao_depende_do_volume_da_ficha():
    a = PM.taxas(0.85, 10.0, 10000.0, 0.1, 5.0, 0.5)
    b = PM.taxas(0.85, 10.0, 10000.0, 0.1, 500.0, 2.0)
    assert a["rho"] == pytest.approx(b["rho"])
    assert a["rho"] == pytest.approx(0.85 * 10.0 * 10000.0 / (3.6e6 * 0.1))
    assert a["v_ficha_m3"] == pytest.approx((5.0 + 0.1 * 3600 * 0.5) / 5)


def test_idf_reproduz_o_documento():
    assert PM.idf_silva_araujo(5, 10) == pytest.approx(125.4, abs=0.05)
    assert PM.idf_silva_araujo(2, 60) == pytest.approx(50.3, abs=0.05)


def test_grade_q():
    assert PM.grade_q(0.1, 0.6) == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])


# ---------------- maré ----------------
def test_mare_cosseno_e_lacuna():
    te = pd.DatetimeIndex(pd.to_datetime(["2024-01-01T00:00Z", "2024-01-01T06:00Z", "2024-01-01T20:00Z"], utc=True))
    g = pd.date_range("2024-01-01T00:00Z", "2024-01-01T12:00Z", freq="3h")
    h = PM.mare_cosseno(te, np.array([0.0, 2.0, 0.0]), g)
    assert h[0] == 0.0 and h[1] == pytest.approx(1.0) and h[2] == 2.0
    assert np.isnan(h[3]) and np.isnan(h[4])            # 06h -> 20h é lacuna de 14 h


def test_fases_com_soleira_abaixo_do_nivel_medio_ficam_duas():
    h = np.array([0.05, 0.5, 1.5, 0.5])
    sub = np.array([True, True, False, False])
    f = PM.fases_mare(h, sub, lo=min(0.1, 1.28), hi=0.1)
    assert list(f) == ["BAIXA", "ALTA", "ALTA", "ALTA"]
    f = PM.fases_mare(h, sub, lo=1.28, hi=1.459)
    assert list(f) == ["BAIXA", "BAIXA", "ALTA", "BAIXA"]
    f = PM.fases_mare(np.array([1.3, 1.3]), np.array([True, False]), lo=1.28, hi=1.459)
    assert list(f) == ["ENCHENDO", "VAZANDO"]
