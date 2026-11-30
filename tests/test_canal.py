"""Canal ao lado do ponto como segundo balde (onda 16, Fase 13; projeto-mapi-api/docs/PRE-REGISTRO-FISICA-CANAIS.md, regra D)."""
import math

import numpy as np
import pytest

from mapi_ai import canal as K


def _canal(**kw):
    base = dict(nome="teste", cota_rua_mdt_m=1.5, margem_mdt_m=1.4, base_mdt_m=1.0, area_bacia_m2=10_000.0,
                z_curva_m=np.array([0.0, 0.5, 1.0]), v_curva_m3=np.array([0.0, 1000.0, 3000.0]), vazao_m3s=1.0,
                largura_m=2.0, profundidade_m=1.0, declividade=0.01, n_central=0.015, n_pessimista=0.050,
                comporta="CADASTRO", bomba_m3s=0.0, motivo_off=None)
    base.update(kw)
    return K.Canal(**base)


def test_seco_fica_na_base():
    r = K.simular_canal(np.zeros(6), np.full(6, 0.0), _canal(), "central")
    assert np.allclose(r["z_m"], 1.0) and np.allclose(r["transbordo_cm"], 0.0)


def test_comporta_bloqueia_na_preamar():
    c = _canal()
    r = K.simular_canal(np.array([10.0]), np.array([2.0]), c, "central")
    assert r["saida_m3s"][0] == 0.0
    assert r["V_m3"][0] == pytest.approx(0.86 * 0.010 * 10_000.0)


def test_sem_comporta_sobe_com_mare():
    r = K.simular_canal(np.zeros(2), np.array([1.3, 1.3]), _canal(comporta=None), "central")
    assert r["z_m"][-1] >= 1.3 - 1e-9


def test_transbordo_relativo_a_rua():
    c = _canal(vazao_m3s=1e-9)
    v0 = float(np.interp(0.7, c.z_curva_m, c.v_curva_m3))          # z = 1,0 + 0,7 = rua + 0,2
    r = K.simular_canal(np.zeros(1), np.array([3.0]), c, "central", V0=v0)
    assert r["transbordo_cm"][0] == pytest.approx(20.0, abs=1e-6)


def test_satura_no_topo_da_curva():
    c = _canal(vazao_m3s=1e-9)
    r = K.simular_canal(np.zeros(2), np.array([3.0, 3.0]), c, "central", V0=10_000.0)
    assert r["n_fora_da_curva"] == 2 and r["z_m"][-1] == pytest.approx(2.0)


def test_saida_cai_com_a_mare_pela_carga():
    c = _canal(vazao_m3s=1.0)
    v0 = float(np.interp(0.5, c.z_curva_m, c.v_curva_m3))           # z = 1,5 antes da saída
    r = K.simular_canal(np.zeros(1), np.array([1.25]), c, "central", V0=v0)
    assert r["saida_m3s"][0] == pytest.approx(1.0 * math.sqrt((1.5 - 1.25) / (1.5 - 1.0)))


def test_manning_retangular():
    a, p = 13.5 * 2.3, 13.5 + 2 * 2.3
    esperado = (1 / 0.025) * a * (a / p) ** (2 / 3) * math.sqrt(1e-4)
    c = _canal(vazao_m3s=None, largura_m=13.5, profundidade_m=2.3, declividade=1e-4, n_central=0.025, n_pessimista=0.025)
    assert K.capacidade_m3s(c, "central") == pytest.approx(esperado)


def test_pessimista_pela_razao_de_n():
    assert K.capacidade_m3s(_canal(), "pessimista") == pytest.approx(1.0 * 0.015 / 0.050)


def test_carregar_ibura_e_derby_e_nada_para_cin():
    assert K.carregar("AV_RECIFE_IBURA").comporta == "PRESUMIDA"
    assert K.carregar("AGAMENON_DERBY").vazao_m3s is None
    assert K.carregar("CIN_UFPE") is None


# ---- emenda 4: bombas com fonte, uma bomba parada na rodada pessimista ----

def test_bomba_por_cenario():
    c = _canal(bomba_m3s=3.0, bomba_pessimista_m3s=2.0)
    assert K.bomba_m3s(c, "central") == 3.0
    assert K.bomba_m3s(c, "pessimista") == 2.0
    assert K.bomba_m3s(_canal(bomba_m3s=3.0), "pessimista") == 3.0      # sem a pessimista: igual à central
    assert K.bomba_m3s(_canal(bomba_m3s=None), "central") == 0.0


def test_bomba_esvazia_com_comporta_fechada():
    c = _canal(vazao_m3s=1e-9, bomba_m3s=3.0, bomba_pessimista_m3s=2.0, area_bacia_m2=1_000_000.0)
    P, M = np.array([10.0]), np.array([3.0])                            # maré acima de tudo: só a bomba tira água
    assert K.simular_canal(P, M, c, "central")["saida_m3s"][0] == pytest.approx(3.0, rel=1e-6)
    assert K.simular_canal(P, M, c, "pessimista")["saida_m3s"][0] == pytest.approx(2.0, rel=1e-6)


def test_carregar_le_bomba_pessimista(tmp_path):
    import json
    p = dict(canal="X", z_curva_m=[0.0, 1.0], v_curva_m3=[0.0, 10.0], cota_rua_mdt_m=1.0, margem_mdt_m=1.0,
             base_mdt_m=0.0, area_bacia_m2=1.0, vazao_m3s=1.0, largura_m=1.0, profundidade_m=1.0, declividade=0.01,
             n_central=0.015, n_pessimista=0.05, comporta="CADASTRO", bomba_m3s=6.0, bomba_pessimista_m3s=5.0,
             n_bombas=6, fonte_bomba="Silva Junior (2019)", motivo_off=None)
    f = tmp_path / "c.json"
    f.write_text(json.dumps({"pontos": {"S": p}}), encoding="utf-8")
    c = K.carregar("S", f)
    assert (c.bomba_m3s, c.bomba_pessimista_m3s, c.n_bombas, c.fonte_bomba) == (6.0, 5.0, 6, "Silva Junior (2019)")
