"""RRQPE em caixas sobre o mar (onda 16, Fase 6.2): projeção do ABI e estatística por caixa, sem rede."""
import numpy as np
import pandas as pd
import pytest

from mapi_ai.satelite import rrqpe as R

P = {"req": 6378137.0, "rpol": 6356752.31414, "h": 35786023.0 + 6378137.0, "lon0": -75.2}


@pytest.mark.parametrize("lat,lon", [(-8.05, -34.87), (-7.7, -33.8), (0.0, -75.2)])
def test_projecao_ida_e_volta(lat, lon):
    x, y = R.latlon_para_xy(lat, lon, P)
    la, lo = R.xy_para_latlon(np.array([x]), np.array([y]), P)
    assert la[0, 0] == pytest.approx(lat, abs=1e-6) and lo[0, 0] == pytest.approx(lon, abs=1e-6)


def test_caixas_sobre_o_mar_a_leste():
    assert R.caixa_bbox("C1")[2] == pytest.approx(-34.87) and R.caixa_bbox("C3")[3] == pytest.approx(-34.87 + 120 / 110)


def test_estatisticas_por_caixa():
    lat = np.full((3, 6), -8.05)
    lon = np.array([[-34.8, -34.7, -34.5, -34.4, -34.0, -33.9]] * 3)
    rate = np.array([[0.0, 2.0, 5.0, 0.5, 10.0, 0.0]] * 3)
    valido = np.ones_like(rate, bool)
    valido[0, 0] = False
    st = R.estatisticas(rate, valido, lat, lon)
    assert st["C1_pixels"] == 6 and st["C1_frac_gt1"] == pytest.approx(3 / 5) and st["C1_frac_sem_dado"] == pytest.approx(1 / 6)
    assert st["C2_frac_gt1"] == pytest.approx(0.5) and st["C3_frac_gt1"] == pytest.approx(0.5)


def test_satelite_pela_data():
    assert R.bucket(pd.Timestamp("2024-05-01", tz="UTC"))[1] == "G16"
    assert R.bucket(pd.Timestamp("2026-05-01", tz="UTC"))[1] == "G19"
    assert R.inicio_varredura("OR_ABI-L2-RRQPEF-M6_G19_s20252001200215_e2025") == pd.Timestamp("2025-07-19T12:00:21Z")
