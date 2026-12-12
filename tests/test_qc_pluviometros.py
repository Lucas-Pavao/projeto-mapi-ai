"""Testes das regras do QC dos pluviômetros (onda 20, fase 4), com dados sintéticos."""
import numpy as np
import pandas as pd

from mapi_ai.rain import qc_pluviometros as Q

T0 = int(pd.Timestamp("2024-03-01T00:00:00Z").timestamp())
# Quatro estações: A no centro, B e C a ~2 km, D a ~4 km; E a ~30 km (fora de todos os raios).
EST = pd.DataFrame([
    ("CEMADEN_PED", "A", "A", -8.10, -34.95, "A"),
    ("CEMADEN_PED", "B", "B", -8.10, -34.932, "B"),
    ("CEMADEN_PED", "C", "C", -8.118, -34.95, "C"),
    ("CEMADEN_PED", "D", "D", -8.10, -34.914, "D"),
    ("CEMADEN_PED", "E", "E", -8.37, -34.95, "E"),
    ("CEMADEN", "A", "[CEMADEN] A", -8.10, -34.95, "A"),
], columns=["source", "station_id", "name", "lat", "lon", "canonical_id"])
EST["km_ibura"] = 1.0


def serie(sid, horas, mm_por_hora=None, passo=600, fonte="CEMADEN_PED", ini=T0):
    """Blocos de `passo` s cobrindo `horas` horas; mm_por_hora: dict hora -> mm, espalhado nos blocos da hora."""
    mm_por_hora = mm_por_hora or {}
    n = 3600 // passo
    linhas = []
    for h in range(horas):
        for k in range(n):
            fim = ini + h * 3600 + (k + 1) * passo
            linhas.append((fonte, sid, fim - (passo if fonte != "CEMADEN" else 0), fim, mm_por_hora.get(h, 0.0) / n))
    return linhas


def roda(linhas):
    obs = pd.DataFrame(linhas, columns=["source", "station_id", "ini", "fim", "value"])
    r, e = Q.preparar(obs, EST)
    flags, f, mensal = Q.aplicar(r, e)
    return r, flags, f, mensal


def tem(flags, f, sid, regra, fonte="CEMADEN_PED"):
    m = (flags.source == fonte) & (flags.station_id == sid)
    return f.loc[m.values, regra]


def test_serie_limpa_fica_ok():
    linhas = []
    for s in "ABCD":
        linhas += serie(s, 48, {5: 8.0, 6: 4.0})
    r, flags, f, _ = roda(linhas)
    assert (flags.nivel == "OK").all()


def test_limite_de_10min_e_de_60min():
    linhas = serie("A", 3) + serie("B", 3) + serie("C", 3)
    linhas.append(("CEMADEN_PED", "D", T0, T0 + 600, 40.0))                 # 40 mm em 10 min
    linhas += [("CEMADEN_PED", "E", T0 + k * 600, T0 + (k + 1) * 600, 20.0) for k in range(6)]  # 120 mm na hora
    r, flags, f, _ = roda(linhas)
    assert tem(flags, f, "D", "LIMITE_10MIN").all()
    assert not tem(flags, f, "E", "LIMITE_10MIN").any()
    assert tem(flags, f, "E", "LIMITE_60MIN").all()
    assert set(flags.nivel[(flags.station_id == "E")]) == {"ERRO"}


def test_teto_v55_pela_taxa_do_bloco():
    linhas = serie("A", 2) + [("CEMADEN_PED", "D", T0, T0 + 600, 55.0)]      # 330 mm/h de taxa
    r, flags, f, _ = roda(linhas)
    assert tem(flags, f, "D", "TETO_V55").all()


def test_intervalo_longo_marca_a_primeira_leitura_depois_da_lacuna():
    linhas = serie("A", 2) + serie("A", 2, ini=T0 + 4 * 3600)                # 2 h sem dado entre os trechos
    r, flags, f, _ = roda(linhas)
    m = tem(flags, f, "A", "INTERVALO_LONGO")
    assert m.sum() == 1
    assert r.fim[m[m].index].iloc[0] == T0 + 4 * 3600 + 600


def test_duplicada_so_na_coleta_ao_vivo_com_ped_na_hora():
    linhas = serie("A", 2) + serie("A", 3, fonte="CEMADEN")
    r, flags, f, _ = roda(linhas)
    d = tem(flags, f, "A", "DUPLICADA", fonte="CEMADEN")
    assert d.sum() == 12                      # as 2 horas que a PED cobre; a 3ª hora fica
    assert not tem(flags, f, "A", "DUPLICADA").any()


def test_valor_repetido_trava_a_partir_de_36_leituras():
    rep = [("CEMADEN_PED", "A", T0 + k * 600, T0 + (k + 1) * 600, 0.2) for k in range(36)]
    curto = [("CEMADEN_PED", "B", T0 + k * 600, T0 + (k + 1) * 600, 0.2) for k in range(35)]
    r, flags, f, _ = roda(rep + curto)
    assert tem(flags, f, "A", "ACUMULADO_TRAVADO").all()
    assert not tem(flags, f, "B", "ACUMULADO_TRAVADO").any()


def test_dia_em_zero_com_vizinhas_molhadas():
    linhas = serie("A", 48) + serie("B", 48, {3: 15.0, 4: 10.0}) + serie("C", 48, {3: 12.0, 5: 12.0})
    r, flags, f, _ = roda(linhas)
    a = tem(flags, f, "A", "ACUMULADO_TRAVADO")
    dia_a = r.dia[a.index]
    assert a[dia_a == dia_a.min()].all()      # o 1º dia (chuva nas vizinhas) trava
    assert not a[dia_a > dia_a.min()].any()   # o 2º dia (seco em todas) não


def test_pico_isolado_e_vizinho_incoerente():
    linhas = serie("A", 6, {2: 15.0, 4: 12.0}) + serie("B", 6, {4: 12.0}) + serie("C", 6, {4: 11.0}) + serie("D", 6)
    r, flags, f, _ = roda(linhas)
    a_pico = tem(flags, f, "A", "PICO_ISOLADO")
    assert a_pico[r.hora[a_pico.index] == T0 + 3 * 3600].all() and a_pico.sum() == 6
    seca = tem(flags, f, "D", "VIZINHO_INCOERENTE")          # D seca, com A, B e C (a até 6 km) molhadas
    assert seca[r.hora[seca.index] == T0 + 5 * 3600].all() and seca.sum() == 6
    assert not tem(flags, f, "B", "PICO_ISOLADO").any()       # B tem C molhada a ~3 km


def _mes(sid, ano_mes, fator, horas_chuva=(10, 30, 50)):
    ini = int(pd.Timestamp(f"{ano_mes}-01T00:00:00Z").timestamp())
    fim = int((pd.Timestamp(f"{ano_mes}-01T00:00:00Z") + pd.offsets.MonthBegin(1)).timestamp())
    n = (fim - ini) // 3600
    return serie(sid, n, {h: 10.0 * fator for h in horas_chuva}, passo=3600, ini=ini)


def test_entupimento_precisa_de_dois_meses_seguidos():
    linhas = []
    for m, fa in [("2024-01", 0.55), ("2024-02", 0.55), ("2024-03", 1.0), ("2024-04", 0.55), ("2024-05", 1.0)]:
        linhas += _mes("A", m, fa)
        for s in "BCD":
            linhas += _mes(s, m, 1.0)
    r, flags, f, mensal = roda(linhas)
    a = tem(flags, f, "A", "ENTUPIMENTO")
    meses = r.mes[a.index]
    assert a[meses.isin(["2024-01", "2024-02"])].all()
    assert not a[meses.isin(["2024-03", "2024-04", "2024-05"])].any()   # abril sozinho não basta
    # razão 0,55 não é UNDERCATCH (< 0,5): a checagem mensal da API não reprova esses meses
    assert not tem(flags, f, "A", "MES_UNDERCATCH").any()


def test_checagem_mensal_espelha_a_api():
    linhas = []
    for s, fa in [("A", 0.0), ("B", 1.0), ("C", 1.0), ("D", 3.0)]:
        linhas += _mes(s, "2024-01", fa)
    r, flags, f, mensal = roda(linhas)
    st = mensal.set_index("sid")
    assert st.loc["CEMADEN_PED:A", "motivos"] == "STUCK_ZERO"
    assert st.loc["CEMADEN_PED:D", "motivos"] == "OVERCATCH"
    assert st.loc["CEMADEN_PED:B", "status"] == "PASS"
    assert st.loc["CEMADEN_PED:E", "status"] == "UNCHECKED" if "CEMADEN_PED:E" in st.index else True


def test_cobertura_parcial_nao_vale_para_coleta_ao_vivo():
    ini = int(pd.Timestamp("2024-01-01T00:00:00Z").timestamp())
    # PED com 1 bloco de 10 min por hora (cobertura 1/6) e a coleta ao vivo no mesmo esquema
    ped = [("CEMADEN_PED", "B", ini + h * 3600 + 3000, ini + h * 3600 + 3600, 0.0) for h in range(744)]
    viva = [("CEMADEN", "A", ini + h * 3600 + 3600, ini + h * 3600 + 3600, 0.0) for h in range(744)]
    r, flags, f, mensal = roda(ped + viva)
    st = mensal.set_index("sid")
    assert "PARTIAL_COVERAGE" in st.loc["CEMADEN_PED:B", "motivos"]
    assert "PARTIAL_COVERAGE" not in st.loc["CEMADEN:A", "motivos"]
