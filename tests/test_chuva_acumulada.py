"""Onda 21: regras de evento e de acumulado dos scripts de analysis/chuva-acumulada, com casos feitos à mão."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "chuva-acumulada"))

import acumulado as A  # noqa: E402
import comum as K  # noqa: E402
import eventos as E  # noqa: E402


def serie(vals):
    t = pd.date_range("2024-01-01T01:00Z", periods=len(vals), freq="h")
    return pd.DataFrame({"t": t, "mm": np.array(vals, dtype=float)})


def test_intervalo_seco_separa_com_gap_horas_nao_molhadas():
    # molhadas em 0 e 4: 3 horas não molhadas no meio -> com gap 3 separa, com gap 4 junta
    s = serie([1, 0, 0, 0, 2, 0])
    assert len(E.detectar(s, 3)) == 2
    assert len(E.detectar(s, 4)) == 1


def test_hora_invalida_conta_como_nao_molhada_e_nunca_soma():
    s = serie([1, np.nan, np.nan, np.nan, 2])
    ev = E.detectar(s, 3)
    assert len(ev) == 2
    ev = E.detectar(s, 6)
    assert len(ev) == 1 and ev.total_mm.iat[0] == 3 and ev.horas_invalidas.iat[0] == 3


def test_abaixo_de_0_2_nao_e_molhada():
    s = serie([0.1, 0.1, 5, 0.1])
    ev = E.detectar(s, 3)
    assert len(ev) == 1 and ev.duracao_h.iat[0] == 1 and ev.classe_inicio.iat[0] == "media"


def test_pico_e_mm_antes_do_pico():
    s = serie([1, 2, 30, 4])
    ev = E.detectar(s, 3).iloc[0]
    assert ev.horas_ate_pico == 2 and ev.mm_antes_pico == 3 and ev.tem_forte and ev.classe_inicio == "fraca"


def test_acumulado_horas_entre_x_e_80():
    s = serie([20, 20, 10, 10, 30, 0])
    ev = E.detectar(s, 3)
    he = A.horas_do_evento(s, ev)
    t = A.tabela_acumulado(s, ev, he, anos=1.0, xs=(40,), y=80).iloc[0]
    # passa 40 na hora 1 (acum 40) e 80 na hora 4 (acum 90)
    assert t.eventos == 1 and t.frac_chega_y == 1 and t.h_ate_y_mediana == 3


def test_classe_nan_fica_nan():
    c = K.classe(pd.Series([np.nan, 0.1, 0.2, 5.0, 25.15]))
    assert c.isna().iat[0] and list(c.iloc[1:]) == ["seco", "fraca", "media", "forte"]
