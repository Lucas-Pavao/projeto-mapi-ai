import numpy as np
import pandas as pd
import pytest

from mapi_ai import acumulado as AC


def _horas(n_horas, mm_passo=1.0, faltando=()):
    fins = pd.date_range("2024-01-01T01:00Z", periods=n_horas, freq="h")
    grade = pd.date_range(fins[0] - pd.Timedelta("50min"), fins[-1], freq="10min")
    p = pd.Series(mm_passo, index=grade)
    p = p.drop(p.index[list(faltando)])
    return AC.horas_de_passos(p, fins)


def test_hora_soma_passos_validos_e_conta():
    h = _horas(2, faltando=[0])
    assert h.mm.tolist() == [5.0, 6.0]
    assert h.n.tolist() == [5, 6]


def test_janela_de_1h_exige_os_6_passos():
    v, f = AC.janela(_horas(2, faltando=[0]), 1)
    assert np.isnan(v.iloc[0]) and f.iloc[0] == pytest.approx(5 / 6)
    assert v.iloc[1] == 6.0


def test_janela_3h_vale_com_90_por_cento_sem_reescalar():
    # 18 passos; 17 válidos = 94% → vale, soma 17 (não reescala); 16 válidos = 89% → vazia
    v, f = AC.janela(_horas(3, faltando=[0]), 3)
    assert v.iloc[2] == 17.0 and f.iloc[2] == pytest.approx(17 / 18)
    v, f = AC.janela(_horas(3, faltando=[0, 1]), 3)
    assert np.isnan(v.iloc[2]) and f.iloc[2] == pytest.approx(16 / 18)


def test_janela_no_comeco_da_serie_fica_vazia():
    v, f = AC.janela(_horas(2), 3)
    assert v.isna().all() and f.iloc[1] == pytest.approx(12 / 18)


def test_dia_calendario_e_operacional():
    t = pd.DatetimeIndex(["2025-02-06T03:00Z", "2025-02-06T04:00Z", "2025-02-06T10:00Z", "2025-02-06T11:00Z"])
    # 03:00 UTC = 00:00 local: a hora 23h–24h é do dia 05; 04:00 UTC já é do dia 06
    assert [str(d) for d in AC.dia_de(t, "calendario")] == ["2025-02-05", "2025-02-06", "2025-02-06", "2025-02-06"]
    # 10:00 UTC = 07:00 local: a hora 06h–07h fecha o dia operacional 05; 07h–08h abre o 06
    assert [str(d) for d in AC.dia_de(t, "operacional")] == ["2025-02-05", "2025-02-05", "2025-02-05", "2025-02-06"]


def test_eventos_separados_por_n_horas_nao_molhadas():
    mm = np.array([1, 0, 0, 2, 0, 0, 0, 3, np.nan, 0, 0, 4], dtype=float)
    e3 = AC.eventos(mm, 3)
    # 2 horas secas não separam; 3 separam; hora inválida conta como não molhada
    assert e3[["i_ini", "i_fim"]].values.tolist() == [[0, 3], [7, 7], [11, 11]]
    e2 = AC.eventos(mm, 2)
    assert len(e2) == 4
    e6 = AC.eventos(mm, 6)
    assert e6[["i_ini", "i_fim"]].values.tolist() == [[0, 11]] and e6.horas_invalidas.iat[0] == 1
    assert e6.total_mm.iat[0] == 10.0


def test_evento_max6h_e_classes():
    mm = np.array([30, 6, 1, 0, 0, 0, 0, 0, 0, 2], dtype=float)
    e = AC.eventos(mm, 6)
    assert len(e) == 2 and e.max1h_mm.iat[0] == 30 and e.max6h_mm.iat[0] == 37  # 6 h secas separam
    assert e.horas_forte.iat[0] == 1 and e.horas_moderada.iat[0] == 1


def test_acumulado_em_curso_fica_aberto_ate_n_horas_secas():
    mm = np.array([0, 1, 2, 0, 3, 0, 0, 0, 5], dtype=float)
    e = AC.eventos(mm, 3)
    # depois da última hora molhada (índice 4) o evento segue aberto por 2 horas (1 e 2 horas secas); na 3ª fecha
    assert AC.acumulado_em_curso(mm, e, 3).tolist() == [0, 1, 3, 3, 6, 6, 6, 0, 5]


def test_clopper_pearson_e_contagem():
    lo, hi = AC.clopper_pearson(0, 10)
    assert lo == 0 and hi == pytest.approx(0.3085, abs=1e-4)
    lo, hi = AC.clopper_pearson(5, 10)
    assert lo == pytest.approx(0.1871, abs=1e-4) and hi == pytest.approx(0.8129, abs=1e-4)
    c = AC.contar([1, 1, 0, 0, 1], [1, 0, 1, 0, 0])
    assert (c["alertas"], c["acertos"], c["falsos"], c["perdidos"]) == (3, 1, 2, 1)
    assert c["POD"] == 0.5 and c["FAR"] == pytest.approx(2 / 3)
    assert np.isnan(AC.contar([0, 0], [0, 0])["FAR"])


def test_sobreposicao_e_limiar_pareado():
    assert AC.sobrepoe((0.1, 0.5), (0.4, 0.9)) and not AC.sobrepoe((0.1, 0.3), (0.4, 0.9))
    v = np.array([5, 80, np.nan, 40, 40, 10])
    assert AC.limiar_pareado(v, 1) == 80 and AC.limiar_pareado(v, 2) == 40 and AC.limiar_pareado(v, 0) == np.inf


def test_faixa():
    c = (10, 20, 30, 40, 50)
    assert [AC.faixa(x, c) for x in (3, 10, 49.9, 50, np.nan)] == ["<10", "10-20", "40-50", ">=50", ""]
