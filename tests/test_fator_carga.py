"""Saída afogada pela diferença de carga (onda 16, Fase 13; projeto-mapi-api/docs/PRE-REGISTRO-FISICA-CANAIS.md, regra B)."""
import math

import numpy as np
import pytest

from mapi_ai import bucket10 as B10
from mapi_ai.flood import config as C
from mapi_ai.flood import fatores as FT


def test_fora_abaixo_da_soleira_livre():
    assert B10.fator_carga(np.array([-1.0, -0.72]), -0.72, 1.31).tolist() == [1.0, 1.0]


def test_fora_na_rua_fechada():
    assert B10.fator_carga(np.array([1.31, 2.0]), -0.72, 1.31).tolist() == [0.0, 0.0]


def test_ibura_raiz_da_razao_de_carga():
    assert B10.fator_carga(np.array([0.45]), -0.72, 1.31)[0] == pytest.approx(math.sqrt(0.86 / 2.03), abs=1e-4)


def _ref(**kw):
    n = 3
    base = dict(mode="NIVEL", tide_nr_m=[1.271] * (n + C.HORIZON_STEPS), sill_mdt_m=-0.72, diameter_m=0.6, delta_m=0.821)
    base.update(kw)
    return FT.Refluxo(**base), n


def test_linear_igual_ao_de_hoje():
    r, n = _ref()
    out = FT.prepare_refluxo(r, n)
    esperado = B10.fator_refluxo(np.array([1.271]), -0.72 + 0.821, 0.6)[0]
    assert out["f_obs"][0] == pytest.approx(esperado)


def test_carga_usa_a_rua_e_a_mare_no_mdt():
    r, n = _ref(regra="CARGA", street_mdt_m=1.31)
    out = FT.prepare_refluxo(r, n)
    assert out["status"] == "OK"
    assert out["f_obs"][0] == pytest.approx(math.sqrt((1.31 - (1.271 - 0.821)) / (1.31 + 0.72)), abs=1e-6)


def test_carga_sem_cota_da_rua_nao_se_aplica():
    r, n = _ref(regra="CARGA", street_mdt_m=None)
    assert FT.prepare_refluxo(r, n)["status"] == "NAO_SE_APLICA"
