"""Conferência física da legenda inferida do radar contra os pluviômetros (bloco R1), sem rótulo."""
import numpy as np
import pandas as pd
import pytest

from mapi_ai.radar import conferencia as CF


def test_janela_de_imagens_do_bloco():
    i = CF.instantes(pd.Timestamp("2026-11-20T10:00Z"), pd.Timestamp("2026-11-20T11:00Z"))
    assert [t.strftime("%H:%M") for t in i] == ["10:05", "10:15", "10:25", "10:35", "10:45", "10:55"]
    assert [t.strftime("%H:%M") for t in CF.instantes(pd.Timestamp("2026-11-20T10:50Z"), pd.Timestamp("2026-11-20T11:00Z"))] == ["10:55"]


def test_acumulado_do_radar():
    assert CF.acumulado([6.0, 6.0, 0.0]) == pytest.approx(2.0)          # 6 mm/h por 20 min


def test_metricas():
    radar = np.array([0.0, 0.0, 1.0, 2.0, 0.0, 0.5])
    pluv = np.array([0.0, 0.0, 1.2, 1.6, 0.4, 0.0])
    m = CF.metricas(radar, pluv, limiar=0.2)
    assert m["n"] == 6 and m["acerto"] == pytest.approx(4 / 6)
    assert m["pod"] == pytest.approx(2 / 3) and m["far"] == pytest.approx(1 / 3) and m["csi"] == pytest.approx(2 / 4)
    assert m["razao_volume_molhados"] == pytest.approx(3.5 / 3.2)
    assert m["acerto_balanceado"] == pytest.approx((2 / 3 + 2 / 3) / 2)


def test_para_se_acerto_baixo_ou_vies_de_ordem_de_grandeza():
    assert CF.deve_parar({"acerto": 0.69, "razao_volume_molhados": 1.0})
    assert CF.deve_parar({"acerto": 0.9, "razao_volume_molhados": 12.0})
    assert CF.deve_parar({"acerto": 0.9, "razao_volume_molhados": 0.05})
    assert not CF.deve_parar({"acerto": 0.9, "razao_volume_molhados": 2.0})
