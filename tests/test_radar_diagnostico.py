"""Diagnóstico a: imagem do bloco com atraso e grade de candidatos."""
from mapi_ai.radar import diagnostico_grade as DG


def test_grade_tem_37_atrasos_e_21x21():
    assert len(DG.ATRASOS) == 37 and DG.ATRASOS[0] == -180 and DG.ATRASOS[-1] == 180 and DG.R == 10


def test_lut_cor_e_desconhecida():
    lut = DG._lut()
    assert lut[(255 << 16) | (255 << 8) | 0] == 25.0
    import numpy as np
    assert np.isnan(lut[(200 << 16) | (200 << 8) | 200])
