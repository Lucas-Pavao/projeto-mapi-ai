"""Eventos reais de Ibura como teste de regressão (onda 18; reports/ibura_v0/RELATORIO.md, seção 5)."""
import pytest

from mapi_ai import ibura_escada as E

pytestmark = pytest.mark.skipif(not E.SERIE.exists(), reason="série MAIS_PROXIMA de Ibura ausente")


@pytest.fixture(scope="module")
def ev():
    return {e["data"]: e for e in E.run()["eventos"]}


def test_preamar_de_24_04_2026_e_1_86_m_as_10h16(ev):
    assert {"hora_local": "24/04 10:16", "h_m": 1.86} in ev["2026-04-24"]["preamares"]


def test_24_04_2026_teve_chuva_forte_na_noite_anterior(ev):
    e = ev["2026-04-24"]
    assert e["chuva_24h_mm"] > 80
    assert e["primeira_r60_ge_25_15"] is not None


def test_11_07_2022_e_dia_seco(ev):
    assert ev["2022-07-11"]["chuva_24h_mm"] < 1
    assert ev["2022-07-11"]["primeira_6h_ge_25"] is None
