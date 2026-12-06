"""Variantes de raio do rain (onda 19, PRE-REGISTRO-RAIO-RAIN): regra de falta para a mais próxima a até 5 km."""
import pandas as pd

from mapi_ai.rain import features as F

EST = pd.DataFrame({"station_id": ["a", "b", "c"], "lat": [-8.0553, -8.0553, -8.0553],
                    "lon": [-34.9196, -34.9100, -34.8500]})   # ~3,5 km, ~4,5 km e ~11 km a leste do ponto


def _near(raio):
    antes = F.NEAR_KM
    try:
        F.NEAR_KM = raio
        g = F.station_geometry(EST, -8.05531, -34.95116)
        return list(g.station_id[g.near])
    finally:
        F.NEAR_KM = antes


def test_raio_5_km_pega_as_duas_dentro():
    assert _near(5.0) == ["a", "b"]


def test_raio_menor_sem_estacao_cai_na_mais_proxima():
    assert _near(2.0) == ["a"]


def test_sem_estacao_a_5_km_continua_vazio():
    antes = F.NEAR_KM
    try:
        F.NEAR_KM = 2.0
        g = F.station_geometry(EST[EST.station_id == "c"], -8.05531, -34.95116)
        assert not g.near.any()
    finally:
        F.NEAR_KM = antes
