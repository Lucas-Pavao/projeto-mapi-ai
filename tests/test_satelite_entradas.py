"""Entradas do satélite do rain_v2 (pré-registro, seção 2): disponibilidade pela criação, janela de 60 min, ausentes."""
import numpy as np
import pandas as pd
import pytest

from mapi_ai.satelite import entradas as E


def _arq(c: pd.Timestamp) -> str:
    return f"OR_ABI-L2-RRQPEF-M6_G19_s0_e0_c{c:%Y}{c.dayofyear:03d}{c:%H%M%S}0.nc"


def _caixas(criados, frac, sem_dado=None):
    n = len(criados)
    sem_dado = sem_dado if sem_dado is not None else [0.0] * n
    d = {"t_varredura": [str(c - pd.Timedelta(minutes=10)) for c in criados], "arquivo": [_arq(c) for c in criados]}
    for cx in E.CAIXAS:
        d[f"{cx}_frac_gt1"] = frac
        d[f"{cx}_p90_mm_h"] = [10 * f for f in frac]
        d[f"{cx}_frac_sem_dado"] = sem_dado
    return E.preparar_caixas(pd.DataFrame(d))


T0 = pd.Timestamp("2025-03-10T12:00:00Z")


def test_criado_em_le_o_nome():
    assert E.criado_em("OR_ABI-L2-RRQPEF-M6_G19_s20261200000204_e20261200009512_c20261200009585.nc") == \
        pd.Timestamp("2026-04-30T00:09:58.5Z")


def test_so_vale_imagem_criada_ate_t():
    c = _caixas([T0 + pd.Timedelta(minutes=m) for m in (-1, 9)], [0.1, 0.9])
    x = E.entradas_satelite(c, [T0, T0 + pd.Timedelta(minutes=8), T0 + pd.Timedelta(minutes=10)])
    assert list(x.sat_C1_frac) == [0.1, 0.1, 0.9]
    assert x.sat_idade_min.iloc[0] == pytest.approx(1.0)


def test_maximo_em_60_min_exclui_a_borda():
    criados = [T0 + pd.Timedelta(minutes=m) for m in (-70, -60, -50, -10)]
    c = _caixas(criados, [0.9, 0.8, 0.3, 0.2])
    x = E.entradas_satelite(c, [T0])
    assert x.sat_C1_frac.iloc[0] == 0.2
    assert x.sat_C1_frac_max60.iloc[0] == 0.3        # a de -60 min fica fora de (t - 60, t]


def test_imagem_velha_deixa_tudo_ausente():
    c = _caixas([T0 - pd.Timedelta(minutes=31)], [0.5])
    x = E.entradas_satelite(c, [T0, T0 - pd.Timedelta(minutes=40)])
    assert x.isna().all().all()


def test_caixa_suja_fica_ausente_e_nao_entra_no_maximo():
    c = _caixas([T0 - pd.Timedelta(minutes=20), T0 - pd.Timedelta(minutes=5)], [0.7, 0.1], sem_dado=[0.6, 0.0])
    x = E.entradas_satelite(c, [T0, T0 - pd.Timedelta(minutes=10)])
    assert x.sat_C2_frac.iloc[0] == 0.1 and x.sat_C2_frac_max60.iloc[0] == 0.1
    assert np.isnan(x.sat_C2_frac.iloc[1]) and np.isnan(x.sat_C2_frac_max60.iloc[1])
    assert x.sat_idade_min.iloc[1] == pytest.approx(10.0)
