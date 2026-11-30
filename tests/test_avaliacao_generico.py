"""Avaliação do balde genérico (onda 16, Fase 14; projeto-mapi-api/docs/PRE-REGISTRO-BALDE-GENERICO.md, seções 4 a 6)."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from mapi_ai.flood import avaliacao_generico as AV

D = [date(2023, 1, k) for k in range(1, 8)]


def test_peirce():
    r = AV.peirce({D[0], D[2]}, com={D[0], D[1]}, sem={D[2], D[3], D[4], D[5]})
    assert (r["pod"], r["pofd"], r["peirce"]) == (pytest.approx(0.5), pytest.approx(0.25), pytest.approx(0.25))
    assert (r["acertos"], r["falsos"], r["n_com"], r["n_sem"]) == (1, 1, 2, 4)


def test_peirce_sem_dia_com_relato():
    r = AV.peirce({D[2]}, com=set(), sem={D[2], D[3]})
    assert r["pod"] is None and r["peirce"] is None and r["pofd"] == pytest.approx(0.5)


def test_dia_sem_nivel_fica_fora():
    niveis = {D[0]: "ALERTA", D[2]: "SEM_ALERTA"}
    com, sem = AV.dias_avaliados(niveis, com={D[0], D[1]}, sem={D[2], D[3]})
    assert com == {D[0]} and sem == {D[2]}


def test_dias_catalogo_ignora_reprise():
    cat = [{"tipo": "COM_RELATO", "dia": "2023-01-01", "pontos": [{"slug": "I"}, {"slug": "C"}]},
           {"tipo": "SEM_RELATO", "dia": "2023-01-02", "pontos": [{"slug": "I"}]},
           {"tipo": "REPRISE", "dia": "2023-01-03", "pontos": [{"slug": "I"}]}]
    assert AV.dias_catalogo(cat, "I") == ({D[0]}, {D[1]})


def test_linhas_avaliacao_so_dias_com_nivel_em_todos_os_modelos():
    cat = [{"tipo": "COM_RELATO", "dia": "2023-01-01", "pontos": [{"slug": "I"}]},
           {"tipo": "SEM_RELATO", "dia": "2023-01-02", "pontos": [{"slug": "I"}]},
           {"tipo": "REPRISE", "dia": "2023-01-03", "pontos": [{"slug": "I"}]}]
    por_modelo = {"generico": {D[0]: "ALERTA", D[1]: "SEM_ALERTA", D[2]: "ALERTA"}, "hoje": {D[0]: "ATENCAO"}}
    linhas = AV.linhas_avaliacao(cat, "I", por_modelo)
    assert linhas == [{"tipo": "COM_RELATO", "dia": "2023-01-01", "slug": "I", "generico": "ALERTA", "hoje": "ATENCAO"}]


def test_regra_so_chuva_dia_de_recife():
    idx = pd.date_range("2023-02-04 03:10", periods=4 * 144, freq="10min", tz="UTC")
    s = pd.Series(0.0, index=idx)
    s.loc[pd.Timestamp("2023-02-06 01:00", tz="UTC")] = 30.0          # 22h de 05/02 em Recife
    s.loc[pd.Timestamp("2023-02-06 15:00", tz="UTC"):pd.Timestamp("2023-02-06 15:50", tz="UTC")] = 4.3   # 25,8 mm em 60 min
    # 07/02 de Recife sem dado; o passo que termina à meia-noite (03:00 UTC) já é do dia novo, como em CF.dias_forte_por_ano
    s.loc[pd.Timestamp("2023-02-07 03:00", tz="UTC"):] = np.nan
    r = AV.regra_so_chuva(s)
    assert r[date(2023, 2, 4)] == "SEM_ALERTA" and r[date(2023, 2, 5)] == "ALERTA" and r[date(2023, 2, 6)] == "ALERTA"
    assert date(2023, 2, 7) not in r


def _l(i, p, a, b):
    return {"i_eq": i, "peirce": p, "dias_ALERTA_ano": a, "dias_ALERTA_ou_ATENCAO_ano": b}


def test_escolhe_i_eq():
    linhas = [_l(20, 0.9, 20.0, 30.0), _l(40, 0.5, 10.0, 20.0), _l(60, 0.5, 5.0, 10.0), _l(80, 0.6, 3.0, 30.0)]
    # 20 reprova na condição 1 (20 > 12,73); 80 reprova só na condição 2 (30 > 25,46); 40 e 60 empatam: fica o maior
    assert AV.escolhe_i_eq(linhas, forte=12.73) == 60
    assert AV.escolhe_i_eq([_l(20, 0.9, 20.0, 30.0)], forte=12.73) is None


def _linhas_perfeitas():
    out = []
    for k, d in enumerate(D):
        tipo = "COM_RELATO" if k < 3 else "SEM_RELATO"
        out.append({"tipo": tipo, "dia": str(d), "slug": "I", "g": "ALERTA" if tipo == "COM_RELATO" else "SEM_ALERTA",
                    "h": "SEM_ALERTA"})
    return out


def test_peirce_linhas_somado():
    r = AV.peirce_linhas(_linhas_perfeitas(), "g", {"I"})
    assert r["peirce"] == pytest.approx(1.0) and (r["n_com"], r["n_sem"]) == (3, 4)


def test_ic_peirce_reprodutivel_e_perfeito():
    a = AV.ic_peirce(_linhas_perfeitas(), "g", {"I"}, n=200, semente=1)
    assert a == AV.ic_peirce(_linhas_perfeitas(), "g", {"I"}, n=200, semente=1)
    assert a == (pytest.approx(1.0), pytest.approx(1.0))
    assert AV.ic_diferenca(_linhas_perfeitas(), "g", "h", {"I"}, n=200, semente=1) == (pytest.approx(1.0),
                                                                                       pytest.approx(1.0))


def test_ic_peirce_somado_com_ponto_sem_relato():
    linhas = _linhas_perfeitas() + [{"tipo": "SEM_RELATO", "dia": "2023-01-02", "slug": "J", "g": "ALERTA",
                                     "h": "SEM_ALERTA"}]
    lo, hi = AV.ic_peirce(linhas, "g", {"I", "J"}, n=200, semente=1)
    assert 0.0 <= lo <= hi <= 1.0
    assert AV.ic_peirce(linhas, "g", {"J"}, n=200, semente=1) == (None, None)


def test_volume_para_lamina():
    from mapi_ai import bucket10 as B10
    ter = B10.Terreno(1.0, np.array([0.0, 0.5, 1.0]), np.array([0.0, 500.0, 2000.0]), 0.2)
    assert AV.volume_para_lamina(ter, 15) == pytest.approx(350.0)


def test_resumo_fator():
    assert AV.resumo_fator(np.array([1.0, 0.4, 0.0, 0.0])) == {"f_menor_0_5": 0.75, "f_zero": 0.5}
