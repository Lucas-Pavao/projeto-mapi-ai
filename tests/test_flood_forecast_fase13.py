"""Previsão com canal, captação e carga (onda 16, Fase 13; projeto-mapi-api/docs/PRE-REGISTRO-FISICA-CANAIS.md)."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mapi_ai import app as app_module
from mapi_ai import canal as K
from mapi_ai.flood import capacidade as CAP
from mapi_ai.flood import config as FC
from tests.fase13_corpos import corpos
from tests.test_flood_forecast import FakeRain, T, body

client = TestClient(app_module.app)
N = 36
NOVOS = {"canal", "captacao"}


def _sem_campos_novos(r):
    r = json.loads(json.dumps(r))
    for k in ("flood_version", "version", "code_dirty", "code_version"):
        r.pop(k, None)
    r.get("model_versions", {}).pop("flood", None)
    f = ((r.get("explanation") or {}).get("factors") or {})
    for k in NOVOS:
        f.pop(k, None)
    if f.get("refluxo"):
        f["refluxo"].pop("regra", None)
    return r


def test_tudo_off_igual_v2():
    ref = json.load(open("tests/fixtures/fase13_v2_respostas.json"))
    for nome, b in corpos().items():
        r = client.post("/v1/flood/forecast", json=b).json()
        assert _sem_campos_novos(r) == _sem_campos_novos(ref[nome]), nome


CANAL = {"canal": "Canal de teste", "cota_rua_mdt_m": 1.5, "margem_mdt_m": 1.4, "base_mdt_m": 1.0, "area_bacia_m2": 50_000.0,
         "z_curva_m": [round(0.05 * i, 2) for i in range(61)], "v_curva_m3": [200.0 * 0.05 * i for i in range(61)],
         "vazao_m3s": 0.05, "largura_m": 1.0, "profundidade_m": 0.4, "declividade": 0.01, "n_central": 0.015,
         "n_pessimista": 0.05, "comporta": "CADASTRO", "bomba_m3s": 0.0, "motivo_off": None, "bacia_toca_borda": False}


@pytest.fixture
def canal_teste(tmp_path, monkeypatch):
    f = tmp_path / "canal_ponto.json"
    f.write_text(json.dumps({"pontos": {"TESTE": CANAL}}))
    monkeypatch.setattr(K, "ARQUIVO", f)
    monkeypatch.setattr(app_module, "rain_model", FakeRain(q50=10.0, q95=12.0))


def _corpo_canal(modo, mare=2.5, **kw):
    b = body(10.0, series=[10.0] * N, now=T.isoformat(), canal_mode=modo, tide_nr_m=[mare] * (N + FC.HORIZON_STEPS),
             delta_m=0.821, outlet_sill_mdt_m=0.5, outlet_diameter_m=0.6, street_mdt_m=1.5)
    b.update(kw)
    return b


def test_canal_nivel_lamina_max(canal_teste):
    r = client.post("/v1/flood/forecast", json=_corpo_canal("NIVEL")).json()
    c = r["explanation"]["factors"]["canal"]
    assert c["status"] == "OK" and c["applied_to_level"] is True
    assert r["level"] == "ALERTA"
    assert r["horizons"][0]["sheet_q50_cm"] >= c["overflow_cm"]["q50"]["1"] >= 15.0


def test_canal_info_nao_muda_nivel(canal_teste):
    r = client.post("/v1/flood/forecast", json=_corpo_canal("INFO")).json()
    c = r["explanation"]["factors"]["canal"]
    assert c["status"] == "OK" and c["applied_to_level"] is False and c["overflow_cm"]["q50"]["1"] >= 15.0
    assert r["level"] == "SEM_ALERTA"


def test_mare_nula_com_canal(canal_teste):
    b = _corpo_canal("NIVEL")
    b["tide_nr_m"][3] = None
    r = client.post("/v1/flood/forecast", json=b).json()
    assert r["level"] == "SEM_DADO" and r["reason"] == "MARE_AUSENTE"


def test_canal_ponto_sem_canal(tmp_path, monkeypatch):
    f = tmp_path / "canal_ponto.json"
    f.write_text(json.dumps({"pontos": {}}))
    monkeypatch.setattr(K, "ARQUIVO", f)
    monkeypatch.setattr(app_module, "rain_model", FakeRain(q50=10.0, q95=12.0))
    r = client.post("/v1/flood/forecast", json=_corpo_canal("NIVEL")).json()
    assert r["explanation"]["factors"]["canal"]["status"] == "NAO_SE_APLICA"
    assert r["level"] == "SEM_ALERTA"


@pytest.fixture
def faixa_teste(tmp_path, monkeypatch):
    cap = tmp_path / "capacidade_efetiva.json"
    cap.write_text(json.dumps({"pontos": {"TESTE": {"q_min_m3s": 0.03, "q_max_m3s": 0.06, "base": "ESIG: teste",
                                                    "area_m2": 20_000.0}}}))
    capt = tmp_path / "captacao_montante.json"
    capt.write_text(json.dumps({"pontos": {"TESTE": {"area_qualquer_via_m2": 40_000.0, "bocas": [],
                                                      "cano_q_min_m3s": None, "cano_q_max_m3s": None, "motivo": None}}}))
    monkeypatch.setattr(CAP, "ARQUIVO", cap)
    monkeypatch.setattr(CAP, "CAPTACAO", capt)
    monkeypatch.setattr(app_module, "rain_model", FakeRain(q50=0.1, q95=0.2))


def test_captacao_aumenta_a_entrada(faixa_teste):
    # 1,5 mm em 10 min nos 3 últimos passos: com 20.000 m2 a entrada (25,8 m3) cabe na galeria (0,06 x 600 = 36 m3);
    # com 40.000 m2 (51,6 m3) não cabe e acumula sem saturar a curva
    b = body(1.5, series=[0.0] * 33 + [1.5] * 3, now=T.isoformat())
    via = client.post("/v1/flood/forecast", json=b).json()
    qq = client.post("/v1/flood/forecast", json={**b, "area_regra": "QUALQUER_VIA_CAPTACAO"}).json()
    cx = qq["explanation"]["factors"]["captacao"]
    assert cx["status"] == "OK" and cx["area_m2"] == 40_000.0 and cx["applied_to_level"] is True
    assert qq["horizons"][0]["sheet_q50_cm"] > via["horizons"][0]["sheet_q50_cm"]
    assert via["explanation"]["factors"]["captacao"]["status"] == "DESLIGADO"


def test_q_min_assoreado_com_limpeza_nivel_sem_dado(tmp_path, monkeypatch):
    cap = tmp_path / "capacidade_efetiva.json"
    cap.write_text(json.dumps({"pontos": {"TESTE": {"q_min_m3s": 0.10, "q_max_m3s": 0.20, "q_min_assoreado_m3s": 0.06,
                                                    "base": "sem cadastro: teste", "area_m2": 20_000.0}}}))
    monkeypatch.setattr(CAP, "ARQUIVO", cap)
    monkeypatch.setattr(app_module, "rain_model", FakeRain(q50=3.0, q95=4.0))
    b = body(3.0, series=[3.0] * N, now=T.isoformat(), limpeza_mode="NIVEL")
    r = client.post("/v1/flood/forecast", json=b).json()
    assert r["explanation"]["capacity"]["q_min_m3s"] == pytest.approx(0.06)
    r2 = client.post("/v1/flood/forecast", json={**b, "limpeza_mode": "OFF"}).json()
    assert r2["explanation"]["capacity"]["q_min_m3s"] == pytest.approx(0.10)


def test_canal_bloco_traz_bomba_com_fonte(tmp_path, monkeypatch):
    f = tmp_path / "canal_ponto.json"
    f.write_text(json.dumps({"pontos": {"TESTE": {**CANAL, "bomba_m3s": 3.0, "bomba_pessimista_m3s": 2.0, "n_bombas": 3,
                                                  "fonte_bomba": "Preuss et al. (2011)"}}}))
    monkeypatch.setattr(K, "ARQUIVO", f)
    monkeypatch.setattr(app_module, "rain_model", FakeRain(q50=10.0, q95=12.0))
    c = client.post("/v1/flood/forecast", json=_corpo_canal("INFO")).json()["explanation"]["factors"]["canal"]
    assert (c["bomba_m3s"], c["bomba_pessimist_m3s"], c["n_bombas"], c["bomba_fonte"]) == (3.0, 2.0, 3, "Preuss et al. (2011)")
    assert "3 bombas (3.0 m³/s; 2.0 m³/s na ATENÇÃO, uma parada)" in c["text"]
    assert "contada como zero" not in c["text"]


def test_canal_sem_bomba_continua_avisando_zero(canal_teste):
    c = client.post("/v1/flood/forecast", json=_corpo_canal("INFO")).json()["explanation"]["factors"]["canal"]
    assert "bomba sem cadastro contada como zero" in c["text"] and c["bomba_pessimist_m3s"] == 0.0
