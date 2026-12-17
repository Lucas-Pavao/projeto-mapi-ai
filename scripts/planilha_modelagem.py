#!/usr/bin/env python3
"""
Dados da nova planilha da modelagem da galeria (SPN no Mercury), um CSV por aba e um .xlsx com as 8 abas.

Método (escrito antes de rodar): projeto-mapi-api/docs/estudos/planilha-modelagem/METODO.md.
Contas puras e testes: mapi_ai/planilha_modelagem.py e tests/test_planilha_modelagem.py.

Uso, da raiz do projeto-mapi-ai, com a pilha no ar:
    .venv/bin/python scripts/planilha_modelagem.py [--data-extracao AAAA-MM-DD] [--sem-xlsx]

Lê o mapi_db só com SELECT (docker exec mapi-db psql, transação READ ONLY, \\copy ... TO STDOUT). Nenhuma credencial
passa por aqui. Grava em reports/planilha_modelagem/. Hora em UTC.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from mapi_ai import planilha_modelagem as PM  # noqa: E402

API = ROOT.parent / "projeto-mapi-api"
FRONT = ROOT.parent / "projeto-mapi-front"
OUT = ROOT / "reports" / "planilha_modelagem"
QC_FLAGS = ROOT / "data" / "qc_pluviometros" / "flags.csv.gz"
QC_ENTRADA = ROOT / "data" / "qc_pluviometros" / "entrada_leituras.csv.gz"
QC_SHA = {"flags": "52097b5321daeb08e66c0652feb6ee41c30525202beba72334c809bc7f0e57b4",
          "entrada": "5bc9770c22675f35ad7a19e4ce113690ac7f19ffb974a9aee515c3ac83e1a9d9"}
QC_ATE = pd.Timestamp("2026-12-12T00:00:00Z")

INICIO = pd.Timestamp("2021-09-01T00:00:00Z")     # horas com fim em (INICIO, FIM]
FIM = pd.Timestamp("2026-12-01T00:00:00Z")        # último mês completo: novembro de 2026
MARE_INICIO = pd.Timestamp("2021-10-01T00:00:00Z")
TZ = "America/Recife"
CITACAO = "DADOS DA REDE OBSERVACIONAL DO CEMADEN/MCTIC"
NIVEIS_OK = ("OK", "INFO")
NORMAL_INMET = 2155.5     # ADR 0037 (INMET 1991-2020)
NORMAL_APAC = 1831.6      # docs/extratos/apac-climatologia.md, microrregião do Recife
VARIANTES = {"principal": ("MAIS_PROXIMA", True), "a_sem_qc": ("MAIS_PROXIMA", False), "b_maximo": ("MAXIMO", True)}

# Hipóteses e escolhas (METODO.md, seção 5 e 6)
C_HIP, C_REF = 0.85, 0.86
T_ARM_HIP = 0.5
C_E_HIP = 0.6
NIVEL_MEDIO_NR = 1.28          # tide_tables.mean_level (2026), hipótese para todos os anos
DELTA_NR_MDT = 0.821           # ADR 0009, emenda 1
VIES_MDT = -0.369              # ADR 0009 / referencia-vertical.md:101, só sensibilidade
# Soleira (fundo do tubo de saída) no MDT: projeto-mapi-api AlertaProperties.Refluxo (linhas 143-145)
SOLEIRA_MDT = {"AV_RECIFE_IBURA": (-0.72, "PV 31398 (Z − VLHFUNDO), AlertaProperties.java:143"),
               "MASCARENHAS_IMBIRIBEIRA": (0.638, "CG 88084, AlertaProperties.java:145"),
               "AGAMENON_DERBY": (-1.03, "CG 9878, AlertaProperties.java:144")}
AREA_IDF_TR = (2, 5, 10)
AREA_IDF_T = (10, 60)


# ----------------------------------------------------------------------------------------------------------------------
# Banco (só leitura)
# ----------------------------------------------------------------------------------------------------------------------
def psql(sql: str, timeout_ms: int = 600000) -> pd.DataFrame:
    linha = " ".join(sql.split())
    if not re.match(r"(?is)^\s*(select|with)\b", linha):
        raise ValueError("só SELECT")
    opts = f"-c default_transaction_read_only=on -c statement_timeout={timeout_ms}"
    cmd = ["docker", "exec", "-e", f"PGOPTIONS={opts}", "mapi-db", "psql", "-U", "mapi_user", "-d", "mapi_db",
           "-v", "ON_ERROR_STOP=1", "-c", f"\\copy ({linha}) TO STDOUT WITH CSV HEADER"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return pd.read_csv(io.BytesIO(out), dtype=str, keep_default_na=False, na_values=[""])


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def commit(repo: Path) -> str:
    h = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    sujo = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                          capture_output=True, text=True).stdout.strip()
    return h + ("+alteracoes-nao-commitadas" if sujo else "")


# ----------------------------------------------------------------------------------------------------------------------
# Extração
# ----------------------------------------------------------------------------------------------------------------------
def extrair():
    pts = psql("SELECT id, slug, name, latitude, longitude FROM flood_points WHERE active ORDER BY id")
    viz = psql("SELECT flood_point_id, slug, canonical_id, name, km FROM point_rain_neighbors_v WHERE km <= 5 "
               "ORDER BY flood_point_id, km, canonical_id")
    viz["km"] = viz.km.astype(float)
    ids = sorted(viz.canonical_id.unique())
    lista = ",".join(f"'{i}'" for i in ids)
    ini = (INICIO - pd.Timedelta("3h")).isoformat()
    fim = (FIM + pd.Timedelta("1h")).isoformat()
    bl = psql(f"SELECT canonical_id, source, station_id, extract(epoch FROM ts_utc) AS ts, "
              f"extract(epoch FROM interval_start_utc) AS ini, value FROM canonical_rain_block_v "
              f"WHERE canonical_id IN ({lista}) AND ts_utc > '{ini}' AND ts_utc <= '{fim}' "
              f"ORDER BY canonical_id, ts_utc, source, station_id")
    bl["ts_s"] = bl.ts.astype(float).round().astype("int64")
    bl["ts"] = pd.to_datetime(bl.ts_s, unit="s", utc=True)
    bl["ini"] = pd.to_datetime(bl.ini.astype(float), unit="s", utc=True)
    bl["mm"] = bl.value.astype(float)
    bl["anterior"] = bl.groupby("canonical_id").ts.shift(1)
    bl["minutos"] = PM.minutos_do_bloco(bl.ts, bl.ini, bl.anterior)
    mare = psql("SELECT source, extract(epoch FROM ts_utc) AS ts, value FROM observation_current "
                "WHERE variable = 'tide_height' AND source IN ('DHN_TABUA_PE02', 'TABUAMARE_PE02') ORDER BY ts_utc, source")
    mare["ts"] = pd.to_datetime(mare.ts.astype(float).round().astype("int64"), unit="s", utc=True)
    mare["h"] = mare.value.astype(float)
    terreno = psql("SELECT fp.slug, pt.id AS pt_id, pt.street_elevation_m, pt.depression_depth_m, pt.contributing_area_m2, "
                   "pt.bottom_elevation_m FROM point_terrain pt JOIN flood_points fp ON fp.id = pt.flood_point_id "
                   "WHERE pt.run_id = 3 ORDER BY fp.id")
    curva = psql("SELECT fp.slug, c.above_bottom_cm, c.elevation_m, c.cumulative_volume_m3 FROM point_terrain_curve c "
                 "JOIN point_terrain pt ON pt.id = c.point_terrain_id JOIN flood_points fp ON fp.id = pt.flood_point_id "
                 "WHERE pt.run_id = 3 ORDER BY fp.id, c.above_bottom_cm")
    limpeza = psql("SELECT source_year, max_demand_date, rows_read, ingested_at FROM drainage_cleaning_coverage ORDER BY 1")
    ckan = psql("SELECT o.id, o.occurred_from, (o.occurred_from AT TIME ZONE 'America/Recife')::date AS dia, "
                "o.geocode_level, f.slug, ST_DistanceSphere(ST_MakePoint(o.geocoded_lon, o.geocoded_lat), "
                "ST_MakePoint(f.longitude, f.latitude)) AS m FROM flood_occurrence o CROSS JOIN flood_points f "
                "WHERE o.event_type = 'ALAGAMENTO' AND o.geocoded_lat IS NOT NULL AND f.active ORDER BY o.id, f.id")
    ckan["m"] = ckan.m.astype(float)
    return {"pontos": pts, "vizinhas": viz, "blocos": bl, "mare": mare, "terreno": terreno, "curva": curva,
            "limpeza": limpeza, "ckan": ckan}


def niveis_qc(bl: pd.DataFrame) -> pd.Series:
    """Nível do QC por bloco: o do arquivo de flags; OK se está na entrada e não nas flags; SEM_QC se não está na entrada."""
    for nome, p in (("flags", QC_FLAGS), ("entrada", QC_ENTRADA)):
        if not p.exists():
            sys.exit(f"falta {p} (QC da onda 20); veja o README do relatório")
        if sha256(p) != QC_SHA[nome]:
            sys.exit(f"SHA-256 de {p} não confere com o manifesto do QC")
    chave = bl[["source", "station_id", "ts_s"]].rename(columns={"ts_s": "fim"})
    est = set(zip(chave.source, chave.station_id))
    fl = pd.read_csv(QC_FLAGS, dtype={"station_id": str}, usecols=["source", "station_id", "fim", "nivel"])
    fl = fl[[(a, b) in est for a, b in zip(fl.source, fl.station_id)]]
    en = pd.read_csv(QC_ENTRADA, dtype={"station_id": str}, usecols=["source", "station_id", "fim"])
    en = en[[(a, b) in est for a, b in zip(en.source, en.station_id)]].drop_duplicates()
    en["na_entrada"] = True
    m = chave.merge(fl.drop_duplicates(["source", "station_id", "fim"]), how="left", on=["source", "station_id", "fim"])
    m = m.merge(en, how="left", on=["source", "station_id", "fim"])
    nivel = m.nivel.where(m.nivel.notna(), np.where(m.na_entrada.fillna(False), "OK", "SEM_QC"))
    return pd.Series(nivel.to_numpy(), index=bl.index)


# ----------------------------------------------------------------------------------------------------------------------
# Aba 2 e 3
# ----------------------------------------------------------------------------------------------------------------------
def series_do_ponto(slug, viz, bl):
    v = viz[viz.slug == slug][["canonical_id", "km"]]
    b = bl.merge(v, on="canonical_id")
    fins = pd.date_range(INICIO + pd.Timedelta("1h"), FIM, freq="h")
    out = {}
    for var, (metodo, usa_qc) in VARIANTES.items():
        bb = b.assign(aceito=b.nivel.isin(NIVEIS_OK) if usa_qc else True)
        passos = PM.compor_passos(bb[["canonical_id", "km", "ts", "minutos", "mm", "aceito"]], metodo)
        h = PM.horas(passos, fins)
        h["classe"] = PM.classe(h.mm.to_numpy())
        out[var] = (passos, h)
    return out, b


def resumo_classes(slug, var, h):
    cls = h.classe.to_numpy()
    val = h.valida.to_numpy()
    nval = int(val.sum())
    anos = nval / PM.HORAS_ANO
    ep = PM.episodios(cls)
    N, T, H = PM.transicoes(cls)
    linhas = []
    for c in PM.CLASSES:
        x = h.mm[h.classe == c].to_numpy()
        e = ep[ep.classe == c]
        comp = e[~e.censurado]
        entradas = int(N[c].sum() - N.loc[c, c])
        linhas.append({
            "ponto": slug, "variante": var, "classe": c, "horas": int(len(x)),
            "fracao_tempo": len(x) / nval if nval else np.nan,
            "media_mm_h": float(x.mean()) if len(x) else np.nan,
            "mediana_mm_h": float(np.median(x)) if len(x) else np.nan,
            "p90_mm_h": float(np.percentile(x, 90)) if len(x) else np.nan,
            "permanencia_media_h": float(comp.horas.mean()) if len(comp) else np.nan,
            "permanencia_media_todos_h": float(e.horas.mean()) if len(e) else np.nan,
            "episodios_completos": int(len(comp)), "episodios_censurados": int(e.censurado.sum()),
            "entradas": entradas, "entradas_por_ano": entradas / anos if anos else np.nan,
            "total_mm_ano": float(x.sum()) / anos if anos else np.nan,
            "horas_validas": nval, "anos_validos": anos})
    tot = float(h.mm[h.valida].sum()) / anos if anos else np.nan
    linhas.append({"ponto": slug, "variante": var, "classe": "TOTAL", "horas": nval, "fracao_tempo": 1.0,
                   "media_mm_h": float(h.mm[h.valida].mean()), "total_mm_ano": tot, "horas_validas": nval,
                   "anos_validos": anos, "normal_inmet_mm": NORMAL_INMET, "normal_apac_mm": NORMAL_APAC,
                   "razao_inmet": tot / NORMAL_INMET, "razao_apac": tot / NORMAL_APAC})
    return linhas


def transicoes_ponto(slug, var, h, fr_aba2):
    cls = h.classe.to_numpy()
    N, T, H = PM.transicoes(cls)
    Q = PM.matriz_q(N, T)
    pi = PM.estacionaria(Q)
    tr, est = [], []
    for i in PM.CLASSES:
        for j in PM.CLASSES:
            if i == j:
                continue
            n = int(N.loc[i, j])
            tr.append({"ponto": slug, "variante": var, "de": i, "para": j, "N_ij": n, "T_i_h": int(T[i]),
                       "horas_classe_i": int(H[i]), "q_ij_por_h": (n / T[i]) if T[i] else np.nan,
                       "atraso_h": (T[i] / n) if n else np.nan, "instavel": n < 5})
        saida = -Q.loc[i, i]
        est.append({"ponto": slug, "variante": var, "classe": i, "pi_cadeia": float(pi[i]),
                    "fracao_aba2": fr_aba2[i], "diferenca_pp": 100 * (float(pi[i]) - fr_aba2[i]),
                    "permanencia_cadeia_h": (1 / saida) if saida > 0 else np.nan})
    return tr, est


def cobertura(slug, var, h, b):
    linhas = []
    hh = h.assign(ano=h.index.year)
    for ano, g in hh.groupby("ano"):
        v = g[g.valida]
        mistas = v.estacao.str.startswith("MISTA", na=False)
        longas = v.passos_longos > 0
        linhas.append({"ponto": slug, "variante": var, "ano_utc": int(ano), "horas": len(g), "horas_validas": len(v),
                       "fracao_valida": len(v) / len(g), "horas_mistas": int(mistas.sum()),
                       "horas_com_passo_de_bloco_longo": int(longas.sum()),
                       "horas_com_chuva_de_bloco_longo": int((v.mm_de_bloco_longo > 0).sum()),
                       "mm_de_bloco_longo": float(v.mm_de_bloco_longo.sum()),
                       "mm_total": float(v.mm.sum()),
                       "horas_entre_0_e_0_2_mm": int(((v.mm > 0) & (v.mm < 0.2)).sum()),
                       "horas_entre_5_e_5_03_mm": int(((v.mm >= 5.0) & (v.mm < 5.03)).sum())})
    return linhas


def qc_mensal(slug, b, h_principal, h_sem_qc):
    bb = b[(b.ts > INICIO) & (b.ts <= FIM)].copy()
    bb["mes"] = bb.ts.dt.strftime("%Y-%m")
    t = bb.pivot_table(index="mes", columns="nivel", values="mm", aggfunc="size", fill_value=0)
    for c in ("OK", "INFO", "SUSPEITA", "FORA_DO_ALVO", "ERRO", "SEM_QC"):
        if c not in t:
            t[c] = 0
    t = t[["OK", "INFO", "SUSPEITA", "FORA_DO_ALVO", "ERRO", "SEM_QC"]]
    t.columns = ["leituras_" + c for c in t.columns]
    mes_h = h_principal.index.strftime("%Y-%m")
    t["horas_validas_com_qc"] = h_principal.valida.groupby(mes_h).sum().reindex(t.index).fillna(0).astype(int)
    t["horas_validas_sem_qc"] = h_sem_qc.valida.groupby(mes_h).sum().reindex(t.index).fillna(0).astype(int)
    t = t.reset_index().rename(columns={"index": "mes"})
    t.insert(0, "ponto", slug)
    return t


# ----------------------------------------------------------------------------------------------------------------------
# Aba 4 — base por ponto
# ----------------------------------------------------------------------------------------------------------------------
def _interp_curva(curva, slug, z):
    c = curva[curva.slug == slug]
    zz = c.elevation_m.astype(float).to_numpy()
    vv = c.cumulative_volume_m3.astype(float).to_numpy()
    if not len(zz) or z > zz.max():
        return np.nan
    return float(np.interp(z, zz, vv))


def base_por_ponto(pontos, terreno, curva, aba2):
    ficha = pd.read_csv(API / "docs/terreno/ficha/ficha.csv")
    cap = json.loads((ROOT / "data/capacidade/capacidade_efetiva.json").read_text())["pontos"]
    capm = json.loads((ROOT / "data/capacidade/captacao_montante.json").read_text())["pontos"]
    capta = json.loads((API / "docs/terreno/captacao/captacao.json").read_text())["pontos"]
    cpp = pd.read_csv(API / "scripts/capacidade-galeria/capacidade_por_ponto.csv").set_index("ponto")
    ter = terreno.set_index("slug")
    linhas = []
    for slug in pontos.slug:
        f = ficha[ficha.slug == slug].iloc[0]
        r = {"ponto": slug}
        for col in ficha.columns:
            if col not in ("slug",):
                r["ficha_" + col] = f[col]
        t = ter.loc[slug]
        rua_db = float(t.street_elevation_m)
        r.update({"ar_cota_rua_m": rua_db, "ar_prof_depressao_m": float(t.depression_depth_m),
                  "ar_area_contribuicao_m2": float(t.contributing_area_m2), "ar_fundo_m": float(t.bottom_elevation_m),
                  "ar_vol_ate_rua_m3": _interp_curva(curva, slug, rua_db),
                  "ar_vol_ate_rua_15cm_m3": _interp_curva(curva, slug, rua_db + 0.15)})
        trava = f.get("area_ponto_m2_motivo") == "TRAVA_AREA"
        if trava:
            r["A_m2"], r["A_regra"] = float(f.area_5m_m2), "ficha area_5m_m2 (area_ponto_m2 com TRAVA_AREA; FICHA-DO-LUGAR.md seção 7)"
        else:
            r["A_m2"], r["A_regra"] = float(f.area_ponto_m2), "ficha area_ponto_m2"
        r["A_alt_montante_50m_m2"] = float(f.area_montante_50m_m2)
        r["A_alt_regra_A_m2"] = capta.get(slug, {}).get("area_qualquer_via_m2")
        if not trava and pd.notna(f.vol_15cm_m3):
            r["V_dep_m3"], r["V_dep_regra"] = float(f.vol_15cm_m3), "ficha vol_15cm_m3 (até rua + 0,15 m)"
        elif pd.notna(r["ar_vol_ate_rua_15cm_m3"]):
            r["V_dep_m3"], r["V_dep_regra"] = r["ar_vol_ate_rua_15cm_m3"], ("curva do terrain_run 3 em rua + 0,15 m "
                                                                            "(ficha travada)")
        else:
            r["V_dep_m3"], r["V_dep_regra"] = np.nan, ("[pendente: rua + 0,15 m acima do topo da curva do terrain_run 3; "
                                                       "viria de levantamento de campo da depressão]")
        # Q_cap
        if slug in cap:
            c = cap[slug]
            r.update({"Q_min_m3s": c["q_min_m3s"], "Q_max_m3s": c["q_max_m3s"], "Q_base": c["base"],
                      "Q_fonte": "projeto-mapi-ai data/capacidade/capacidade_efetiva.json (ADR 0032)",
                      "Q_min_assoreado_m3s": c.get("q_min_assoreado_m3s")})
        elif slug in capm and capm[slug].get("bocas"):
            bocas = capm[slug]["bocas"]
            r.update({"Q_min_m3s": round(sum(x["q_min_m3s"] for x in bocas), 6),
                      "Q_max_m3s": round(sum(x["q_max_m3s"] for x in bocas), 6),
                      "Q_base": f"ESIG: entrada de {len(bocas)} bocas a montante, cano sem dado (limite superior)",
                      "Q_fonte": "projeto-mapi-ai data/capacidade/captacao_montante.json (soma das bocas)",
                      "Q_min_assoreado_m3s": None})
        if slug in cpp.index:
            x = cpp.loc[slug]
            r.update({"esig_q_entrada_m3s": x.q_entrada_m3s, "esig_q_entrada_L0_6_m3s": x["q_entrada_m3s_L0.6"],
                      "esig_q_entrada_L1_5_m3s": x["q_entrada_m3s_L1.5"], "esig_q_cano_m3s": x.q_cano_m3s,
                      "esig_motivo_sem_dado": x.motivo_sem_dado})
        r["Q_cap_m3s"] = r.get("Q_max_m3s")
        r["Q_cap_regra"] = "padrão = Q_max da faixa (ponta do ALERTA, ADR 0032); editável"
        for tr in AREA_IDF_TR:
            for tm in AREA_IDF_T:
                i = PM.idf_silva_araujo(tr, tm)
                r[f"idf_TR{tr}_{tm}min_mm_h"] = i
                r[f"idf_TR{tr}_{tm}min_Q_m3s"] = C_HIP * i * r["A_m2"] / 3.6e6
        r.update({"C": C_HIP, "C_tipo": "HIPOTESE (prompt; MapBiomas não existe no projeto)", "C_ref_parametros": C_REF,
                  "t_arm_h": T_ARM_HIP, "t_arm_tipo": "HIPOTESE (prompt)"})
        a2 = aba2[(aba2.ponto == slug) & (aba2.variante == "principal")].set_index("classe")
        for c in PM.CLASSES:
            r[f"I_{c}_mm_h"] = float(a2.loc[c, "media_mm_h"]) if pd.notna(a2.loc[c, "media_mm_h"]) else 0.0
        q = r.get("Q_cap_m3s")
        r["Q_cap_mm_h_equiv"] = q * 3.6e6 / r["A_m2"] if q else np.nan
        r["Q_min_mm_h_equiv"] = r["Q_min_m3s"] * 3.6e6 / r["A_m2"] if r.get("Q_min_m3s") else np.nan
        r["Q_max_mm_h_equiv"] = r["Q_max_m3s"] * 3.6e6 / r["A_m2"] if r.get("Q_max_m3s") else np.nan
        vdep = r["V_dep_m3"] if pd.notna(r["V_dep_m3"]) else 0.0
        if q:
            for c in PM.CLASSES:
                tx = PM.taxas(r["C"], r[f"I_{c}_mm_h"], r["A_m2"], q, vdep, r["t_arm_h"])
                r["v_ficha_m3"], r["mu_por_h"] = tx["v_ficha_m3"], tx["mu_h"]
                r[f"lambda_{c}_por_h"], r[f"rho_{c}"] = tx["lambda_h"], tx["rho"]
        linhas.append(r)
    return pd.DataFrame(linhas)


# ----------------------------------------------------------------------------------------------------------------------
# Aba 5 — módulos
# ----------------------------------------------------------------------------------------------------------------------
def _linha(mod, ponto, par, valor, unidade, tipo, fonte):
    return {"modulo": mod, "ponto": ponto, "parametro": par, "valor": valor, "unidade": unidade, "tipo": tipo,
            "fonte": fonte}


def modulos(pontos, limpeza, mare_ext):
    L = []
    par = json.loads((API / "docs/extratos/emlurb-156/entupimento/parametros.json").read_text())
    f156 = "projeto-mapi-api docs/extratos/emlurb-156/entupimento/parametros.json (emenda 1, bairro oficial)"
    for slug in pontos.slug:
        p = par["pontos"].get(slug)
        if slug == "JABOATAO_CENTRO":
            L.append(_linha("entupimento_156", slug, "λ_re", "não se aplica", "", "REGISTRO", "ponto fora do Recife (a 156 é da EMLURB)"))
            continue
        lam = p.get("lambda_re_por_dia_ponto")
        lam = float(lam) if lam not in ("", None) else None
        L += [
            _linha("entupimento_156", slug, "bairro_oficial", p["bairro"], "", "MEDIDA", f156),
            _linha("entupimento_156", slug, "limpezas_casadas", p["limpezas_ponto"], "contagem", "MEDIDA", f156),
            _linha("entupimento_156", slug, "λ_re", lam if lam else "[pendente: sem limpeza casada no ponto]", "1/dia",
                   "MEDIDA" if lam else "PENDENTE", f156),
            _linha("entupimento_156", slug, "tempo_medio_livre_1_sobre_λ_re", 24 / lam if lam else "[pendente]", "h",
                   "MEDIDA" if lam else "PENDENTE", f156 + "; 24/λ_re"),
            _linha("entupimento_156", slug, "D_E", p["dias_entupida_media"], "dias", "MEDIDA",
                   f156 + f" (fonte do D_E: {p['dias_entupida_fonte']})"),
            _linha("entupimento_156", slug, "D_E_h", float(p["dias_entupida_media"]) * 24, "h", "MEDIDA", f156 + "; × 24"),
            _linha("entupimento_156", slug, "π_E_permanente", p["pi_entupida_permanente"] or "[pendente: sem λ_re]", "adim.",
                   "MEDIDA" if p["pi_entupida_permanente"] != "" else "PENDENTE", f156),
            _linha("entupimento_156", slug, "ultima_limpeza_conhecida", p["ultima_limpeza_conhecida_ponto"] or "[nenhuma]", "data",
                   "MEDIDA", f156 + f"; conhecida no fim da cobertura: {p['limpeza_conhecida_no_fim_da_cobertura']}")]
    L.append(_linha("entupimento_156", "TODOS", "c_E (fração da capacidade com a galeria entupida)", C_E_HIP, "adim.", "HIPOTESE",
                    "f_E = 0,6: área de 20 cm de sedimento num tubo de 0,6 m (PRE-REGISTRO-FISICA-CANAIS.md, emenda 2); editável"))
    anos = sorted(limpeza.source_year.astype(int).tolist())
    completa = len(anos) > 1 and min(anos) <= 2012
    L.append(_linha("entupimento_156", "TODOS", "carga_completa_da_156_no_banco", "sim" if completa else "não", "",
                    "MEDIDA", f"drainage_cleaning_coverage: anos carregados {anos} (consulta só leitura)"))
    # bombas e comportas
    bc = pd.read_csv(API / "docs/extratos/bombas-comportas.csv")
    fb = "projeto-mapi-api docs/extratos/bombas-comportas.csv"
    for _, r in bc.iterrows():
        L += [_linha("bombas_comportas", r.slug, "n_bombas", int(r.n_bombas), "contagem", "MEDIDA", f"{fb}; {r.fonte_bomba}"),
              _linha("bombas_comportas", r.slug, "vazao_total_bombas", r.bomba_m3s, "m³/s", "MEDIDA", f"{fb}; {r.fonte_bomba}"),
              _linha("bombas_comportas", r.slug, "vazao_por_bomba", r.bomba_m3s / r.n_bombas, "m³/s", "MEDIDA",
                     f"{fb}; total ÷ n_bombas"),
              _linha("bombas_comportas", r.slug, "vazao_pessimista_N-1", r.bomba_pessimista_m3s, "m³/s", "HIPOTESE",
                     f"{fb}; uma bomba parada (escolha do bombas-comportas.md)"),
              _linha("bombas_comportas", r.slug, "comporta",
                     ("sim: " + r.fonte_comporta) if isinstance(r.fonte_comporta, str) else "presumida pela cota, sem fonte",
                     "", "MEDIDA" if isinstance(r.fonte_comporta, str) else "HIPOTESE", fb),
              _linha("bombas_comportas", r.slug, "MTTF_bomba", "[pendente: pedido 12]", "h", "PENDENTE",
                     "docs/pedidos/12-lai-emlurb-operacao-bombas-av-recife.md"),
              _linha("bombas_comportas", r.slug, "MTTR_bomba", "[pendente: pedido 12]", "h", "PENDENTE",
                     "docs/pedidos/12-lai-emlurb-operacao-bombas-av-recife.md")]
    # canal (Ibura)
    cj = json.loads((API / "docs/terreno/canais/canal_ponto.json").read_text())["pontos"]["AV_RECIFE_IBURA"]
    tr = pd.read_csv(API / "docs/terreno/canais/canais_trechos.csv")
    a = tr[(tr.codigo_canal == cj["codigo"]) & (tr.trecho == cj["trecho_ao_lado"])].iloc[0]
    fc, ft = "docs/terreno/canais/canal_ponto.json", "docs/terreno/canais/canais_trechos.csv"
    prof = a.profundidade_cadastro_m if pd.notna(a.profundidade_cadastro_m) else cj["profundidade_m"]
    v_i = a.largura_m * prof * a.comprimento_m
    v_ii = (a.margem_mdt_p50_m - a.leito_mdt_p50_m) * a.largura_m * a.comprimento_m
    z = cj["margem_mdt_m"] - cj["base_mdt_m"]
    v_iii = float(np.interp(z, cj["z_curva_m"], cj["v_curva_m3"]))
    sol = SOLEIRA_MDT["AV_RECIFE_IBURA"][0]
    L += [_linha("canal", "AV_RECIFE_IBURA", "area_bacia_regra_D", cj["area_bacia_m2"] / 1e6, "km²", "MEDIDA", fc + " (Fase 13, regra D)"),
          _linha("canal", "AV_RECIFE_IBURA", "trecho_ao_lado", f"{cj['canal']}, trecho {cj['trecho_ao_lado']}, {a.comprimento_m} m",
                 "", "MEDIDA", ft),
          _linha("canal", "AV_RECIFE_IBURA", "volume_trecho_secao_cadastro (i)", v_i, "m³", "MEDIDA",
                 f"{ft}: largura {a.largura_m} m × profundidade {prof} m "
                 f"({'trecho' if pd.notna(a.profundidade_cadastro_m) else 'média do canal; o trecho não tem'}) × {a.comprimento_m} m"),
          _linha("canal", "AV_RECIFE_IBURA", "volume_trecho_MDT_acima_da_agua_2016 (ii)", v_ii, "m³", "MEDIDA",
                 f"{ft}: (margem p50 {a.margem_mdt_p50_m} − leito p50 {a.leito_mdt_p50_m}) × {a.largura_m} × {a.comprimento_m}; "
                 "o LiDAR vê a água do voo, não o fundo"),
          _linha("canal", "AV_RECIFE_IBURA", "volume_corredor_50m_ate_a_margem (iii)", v_iii, "m³", "REGISTRO",
                 f"{fc}: curva do corredor (todos os trechos) em z = margem − base = {z:.3f} m"),
          _linha("canal", "AV_RECIFE_IBURA", "vazao_projeto_canal", cj["vazao_m3s"], "m³/s", "MEDIDA", fc + " (VAZAO do cadastro)"),
          _linha("canal", "AV_RECIFE_IBURA", "soleira_saida_galeria_MDT", sol, "m (MDT)", "MEDIDA", SOLEIRA_MDT["AV_RECIFE_IBURA"][1]),
          _linha("canal", "AV_RECIFE_IBURA", "soleira_saida_galeria_NR", sol + DELTA_NR_MDT, "m (NR)", "MEDIDA", "soleira_MDT + 0,821 (ADR 0009)"),
          _linha("canal", "AV_RECIFE_IBURA", "margem_canal_MDT", cj["margem_mdt_m"], "m (MDT)", "MEDIDA", fc),
          _linha("canal", "AV_RECIFE_IBURA", "margem_canal_NR", cj["margem_mdt_m"] + DELTA_NR_MDT, "m (NR)", "MEDIDA", fc + " + 0,821"),
          _linha("canal", "AV_RECIFE_IBURA", "cota_rua_MDT", cj["cota_rua_mdt_m"], "m (MDT)", "MEDIDA", fc),
          _linha("canal", "AV_RECIFE_IBURA", "base_canal_agua_2016_MDT", cj["base_mdt_m"], "m (MDT)", "MEDIDA", fc),
          _linha("canal", "AV_RECIFE_IBURA", "h_trava (margem − soleira)", cj["margem_mdt_m"] - sol, "m", "MEDIDA",
                 "altura de água no canal acima da soleira até a margem (definição do METODO.md, seção 6)")]
    return pd.DataFrame(L)


def mare_fases(mare: pd.DataFrame):
    ext = mare.drop_duplicates("ts").sort_values("ts")
    te = pd.DatetimeIndex(ext.ts)
    he = ext.h.to_numpy()
    grade = pd.date_range(MARE_INICIO, FIM, freq="10min", inclusive="left")
    h = PM.mare_cosseno(te, he, grade)
    # tipo do extremo e ciclos (baixa-mar a baixa-mar)
    alto = np.zeros(len(he), bool)
    alto[1:-1] = (he[1:-1] > he[:-2]) & (he[1:-1] > he[2:])
    baixo = np.zeros(len(he), bool)
    baixo[1:-1] = (he[1:-1] < he[:-2]) & (he[1:-1] < he[2:])
    ib = np.where(baixo)[0]
    ciclos = []
    for a, b in zip(ib[:-1], ib[1:]):
        meio = [k for k in range(a + 1, b) if alto[k]]
        if len(meio) != 1 or (te[b] - te[a]) > pd.Timedelta("16h"):
            continue
        amp = he[meio[0]] - (he[a] + he[b]) / 2
        ciclos.append((te[a], te[b], amp))
    cic = pd.DataFrame(ciclos, columns=["ini", "fim", "amplitude"])
    med = float(cic.amplitude.median())
    cic["recorte"] = np.where(cic.amplitude >= med, "sizigia", "quadratura")
    rec = np.full(len(grade), None, dtype=object)
    ci = pd.DatetimeIndex(cic.ini).as_unit("ns").asi8
    cf = pd.DatetimeIndex(cic.fim).as_unit("ns").asi8
    gg = grade.as_unit("ns").asi8
    pos = np.searchsorted(ci, gg, side="right") - 1
    dentro = (pos >= 0) & (gg < cf[np.clip(pos, 0, None)])
    rec[dentro] = cic.recorte.to_numpy()[pos[dentro]]
    subindo = np.r_[np.diff(h) > 0, False]
    linhas_f, linhas_r = [], []
    for slug, (sol_mdt, fonte) in SOLEIRA_MDT.items():
        for cen, vies in (("central", 0.0), ("vies_mdt_-0.369", VIES_MDT)):
            sol_nr = sol_mdt - vies + DELTA_NR_MDT
            lo, hi = min(sol_nr, NIVEL_MEDIO_NR), sol_nr
            fases = PM.fases_mare(h, subindo, lo, hi)
            for recorte in ("todos", "sizigia", "quadratura"):
                sel = np.ones(len(h), bool) if recorte == "todos" else (rec == recorte)
                hv = ~np.isnan(h) & sel
                frac = float((h[hv] >= hi).mean())
                linhas_r.append({"ponto": slug, "cenario": cen, "recorte": recorte, "soleira_mdt_m": sol_mdt,
                                 "soleira_nr_m": round(sol_nr, 3), "lo_nr_m": round(lo, 3), "hi_nr_m": round(hi, 3),
                                 "passos_10min_validos": int(hv.sum()), "fracao_tempo_acima_soleira": frac,
                                 "fonte_soleira": fonte})
                f2 = np.where(sel, fases, None)
                ep = PM.duracoes(f2, 1 / 6)
                for fase in ("BAIXA", "ENCHENDO", "ALTA", "VAZANDO"):
                    e = ep[(ep.classe == fase) & ~ep.censurado]
                    linhas_f.append({"ponto": slug, "cenario": cen, "recorte": recorte, "fase": fase,
                                     "duracao_media_h": float(e.duracao_h.mean()) if len(e) else np.nan,
                                     "sequencias_completas": int(len(e)),
                                     "fracao_tempo": float((fases[hv] == fase).mean())})
    meta = {"extremos": int(len(te)), "primeiro_extremo": str(te.min()), "ultimo_extremo": str(te.max()),
            "ciclos": int(len(cic)), "amplitude_mediana_m": med, "passos_10min": int(len(grade)),
            "passos_com_valor": int((~np.isnan(h)).sum())}
    return pd.DataFrame(linhas_r), pd.DataFrame(linhas_f), meta, te, he, alto


# ----------------------------------------------------------------------------------------------------------------------
# Aba 6 — varredura
# ----------------------------------------------------------------------------------------------------------------------
def varredura(base: pd.DataFrame):
    L = []
    for _, r in base.iterrows():
        if pd.isna(r.get("Q_min_m3s")):
            continue
        for k, q in enumerate(PM.grade_q(float(r.Q_min_m3s), float(r.Q_max_m3s))):
            pos = "piso" if k == 0 else ("teto" if k == 5 else f"meio_{k}")
            for c in PM.CLASSES:
                i = r[f"I_{c}_mm_h"]
                rho = r.C * i * r.A_m2 / (3.6e6 * q)
                L.append({"ponto": r.ponto, "posicao": pos, "Q_cap_m3s": q, "Q_cap_mm_h_equiv": q * 3.6e6 / r.A_m2,
                          "classe": c, "I_mm_h": i, "C": r.C, "A_m2": r.A_m2, "rho": rho, "P_cheia_K5": PM.p_cheia(rho)})
    return pd.DataFrame(L)


# ----------------------------------------------------------------------------------------------------------------------
# Aba 7 — validação
# ----------------------------------------------------------------------------------------------------------------------
def catalogo_ibura():
    txt = (API / "docs/estudos/ibura-v0/CATALOGO-EVENTOS-IBURA.md").read_text(encoding="utf-8")
    L = []
    for ln in txt.splitlines():
        m = re.match(r"^\|\s*(\d{2})/(\d{2})/(\d{4})([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|", ln)
        if m:
            d, mo, a, extra, periodo, local, conf = m.groups()
            L.append({"data_local": f"{a}-{mo}-{d}", "periodo": periodo.strip(), "local": local.strip(),
                      "confiabilidade": (conf.strip() + (" " + extra.strip() if extra.strip() else "")).strip()})
    return pd.DataFrame(L)


def dias_do_ponto(slug, passos, h, te_ext, he_ext, alto):
    """Métricas de cada dia local do período (METODO.md, seção 8)."""
    grade = pd.date_range(INICIO + pd.Timedelta("10min"), FIM, freq="10min")
    p = passos.mm.reindex(grade)
    m60 = p.rolling(6, min_periods=6).sum()
    hh = h.mm.where(h.valida)
    m6h = hh.rolling(6, min_periods=6).sum()
    dia_p = (grade - pd.Timedelta("1ns")).tz_convert(TZ).date
    dia_h = (h.index - pd.Timedelta("1ns")).tz_convert(TZ).date
    df60 = pd.DataFrame({"v": m60.to_numpy(), "t": grade, "d": dia_p}).dropna(subset=["v"])
    i60 = df60.groupby("d").v.idxmax()
    max60 = df60.loc[i60].set_index("d")
    g = pd.DataFrame({"mm": hh.to_numpy(), "m6": m6h.to_numpy(), "cls": h.classe.to_numpy(), "d": dia_h})
    por = g.groupby("d").agg(tot24=("mm", lambda s: s.sum() if s.notna().all() and len(s) == 24 else np.nan),
                             horas_validas=("mm", lambda s: int(s.notna().sum())), max6h=("m6", "max"),
                             mod_forte=("cls", lambda s: int(pd.Series(s).isin(["MODERADA", "FORTE"]).sum())))
    por["horas_mod_forte_24h_antes"] = por.mod_forte.shift(1)
    por["horas_validas_dia_anterior"] = por.horas_validas.shift(1)
    por = por.drop(columns="mod_forte")
    por["max60_mm"] = max60.v.reindex(por.index)
    por["max60_fim_utc"] = max60.t.reindex(por.index)
    # preamares
    pt = te_ext[alto]
    ph = he_ext[alto]
    pre_proxima_t, pre_proxima_h, pre_max_dia = [], [], []
    dia_pre = (pt).tz_convert(TZ).date
    pre_dia = pd.Series(ph, index=dia_pre).groupby(level=0).max()
    for d, t in zip(por.index, por.max60_fim_utc):
        if pd.isna(t):
            pre_proxima_t.append(pd.NaT)
            pre_proxima_h.append(np.nan)
        else:
            k = int(np.argmin(np.abs((pt - t).total_seconds())))
            pre_proxima_t.append(pt[k])
            pre_proxima_h.append(ph[k])
        pre_max_dia.append(pre_dia.get(d, np.nan))
    por["preamar_proxima_utc"] = pre_proxima_t
    por["preamar_proxima_nr_m"] = pre_proxima_h
    por["preamar_max_dia_nr_m"] = pre_max_dia
    por = por.reset_index().rename(columns={"d": "dia_local"})
    por.insert(0, "ponto", slug)
    return por[["ponto", "dia_local", "max60_mm", "max60_fim_utc", "max6h", "tot24", "horas_validas",
                "horas_mod_forte_24h_antes", "horas_validas_dia_anterior", "preamar_proxima_utc", "preamar_proxima_nr_m",
                "preamar_max_dia_nr_m"]].rename(columns={"max6h": "max6h_mm", "tot24": "tot24_mm"})


def validacao(ckan, todos):
    c = ckan[ckan.m <= 2000].copy()
    c["dia_local"] = pd.to_datetime(c.dia).dt.date
    c = c[(pd.to_datetime(c.dia).dt.year >= 2021) & (pd.to_datetime(c.dia).dt.year <= 2024)]
    resumo = []
    for slug, g in c.groupby("slug"):
        for ano, gg in g.groupby(pd.to_datetime(g.dia).dt.year):
            resumo.append({"ponto": slug, "ano": int(ano), "dias_distintos": gg.dia_local.nunique(),
                           "ocorrencias": int(gg.id.nunique()),
                           "ocorrencias_logradouro": int(gg[gg.geocode_level == "STREET"].id.nunique()),
                           "ocorrencias_bairro": int(gg[gg.geocode_level == "NEIGHBORHOOD"].id.nunique())})
    resumo = pd.DataFrame(resumo, columns=["ponto", "ano", "dias_distintos", "ocorrencias", "ocorrencias_logradouro",
                                           "ocorrencias_bairro"])
    grade = pd.MultiIndex.from_product([sorted(ckan.slug.unique()), range(2021, 2025)], names=["ponto", "ano"])
    resumo = resumo.set_index(["ponto", "ano"]).reindex(grade, fill_value=0).reset_index()
    resumo["observacao"] = np.where(resumo.ponto == "JABOATAO_CENTRO", "CKAN do Recife: Jaboatão fica fora da base", "")
    rep = c.groupby("dia_local").slug.apply(lambda s: "+".join(sorted(set(s)))).reset_index()
    rep = rep[rep.slug.str.contains(r"\+")].rename(columns={"slug": "pontos"})
    cat = catalogo_ibura()
    ev = [{"ponto": s, "dia_local": d, "origem": "CKAN_2km", "confiabilidade": "", "periodo": "", "local": ""}
          for s, d in sorted(set(zip(c.slug, c.dia_local)))]
    ev += [{"ponto": "AV_RECIFE_IBURA", "dia_local": pd.Timestamp(r.data_local).date(), "origem": "CATALOGO_IBURA",
            "confiabilidade": r.confiabilidade, "periodo": r.periodo, "local": r.local} for _, r in cat.iterrows()]
    ev = pd.DataFrame(ev)
    met = ["max60_mm", "max6h_mm", "tot24_mm", "horas_mod_forte_24h_antes", "preamar_max_dia_nr_m"]
    v = ev.merge(todos, on=["ponto", "dia_local"], how="left")
    for m in met:
        pct = []
        for _, r in v.iterrows():
            dist = todos.loc[todos.ponto == r.ponto, m].dropna().to_numpy()
            pct.append(float((dist <= r[m]).mean()) if pd.notna(r[m]) and len(dist) else np.nan)
        v[f"pct_{m}"] = pct
    v["fora_da_serie"] = v.dia_local.astype(str) < "2021-09-01"
    return v, resumo, rep


def resultados_mercury():
    L = [("P(galeria cheia)", "P{#CAPACIDADE_LIVRE=0}", "adim.", ""),
         ("horas por ano com a galeria cheia", "P{#CAPACIDADE_LIVRE=0} * 8760", "h/ano", ""),
         ("COA (capacidade ociosa média)", "E{#CAPACIDADE_LIVRE}/5", "adim.", ""),
         ("horas alagadas por ano", "P{#RUA_ALAGADA>0} * 8760", "h/ano", "nome do lugar da rua a conferir no modelo"),
         ("alagamentos por ano", "vazão (throughput) das transições de transbordo * 8760", "eventos/ano",
          "somar as transições que levam a rua de 0 para > 0; conferir a sintaxe no Mercury"),
         ("duração média do alagamento", "(horas alagadas por ano) / (alagamentos por ano)", "h", ""),
         ("disponibilidade das bombas", "P{#BOMBAS_OK>=2}", "adim.", "Ibura: 3 bombas; Derby: 6 (ajustar o limiar)"),
         ("P(galeria livre de entupimento)", "P{#GALERIA_ENTUPIDA=0}", "adim.", "")]
    return pd.DataFrame(L, columns=["metrica", "expressao", "unidade", "observacao"]).assign(valor="")


# ----------------------------------------------------------------------------------------------------------------------
# Gravação
# ----------------------------------------------------------------------------------------------------------------------
def gravar(df: pd.DataFrame, nome: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / nome
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    txt = df.to_csv(index=False, lineterminator="\n", float_format="%.6g")
    if nome.endswith(".gz"):
        with open(p, "wb") as fh:
            with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
                gz.write(txt.encode("utf-8"))
    else:
        p.write_text(txt, encoding="utf-8")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-extracao", default=dt.date.today().isoformat())
    ap.add_argument("--sem-xlsx", action="store_true")
    args = ap.parse_args()

    x = extrair()
    bl = x["blocos"]
    bl["nivel"] = niveis_qc(bl)
    pontos = x["pontos"]
    aba2, cob, qc, trs, est, estac, serie, todos = [], [], [], [], [], [], [], []
    passos_pp, horas_pp = {}, {}
    for slug in pontos.slug:
        sv, b = series_do_ponto(slug, x["vizinhas"], bl)
        for var, (passos, h) in sv.items():
            linhas = resumo_classes(slug, var, h)
            aba2 += linhas
            fr = {l["classe"]: l["fracao_tempo"] for l in linhas if l["classe"] != "TOTAL"}
            t, e = transicoes_ponto(slug, var, h, fr)
            trs += t
            est += e
            cob += cobertura(slug, var, h, b)
        passos, h = sv["principal"]
        passos_pp[slug], horas_pp[slug] = passos, h
        qc.append(qc_mensal(slug, b, h, sv["a_sem_qc"][1]))
        v = h[h.valida]
        km = x["vizinhas"][x["vizinhas"].slug == slug].set_index("canonical_id").km
        vc = v.estacao.value_counts()
        for e_id, n in vc.items():
            estac.append({"ponto": slug, "estacao": e_id, "km": km.get(e_id, np.nan), "horas": int(n),
                          "fracao": n / len(v)})
        s = pd.DataFrame({"t_fim_utc": h.index, "ponto": slug, "mm": h.mm, "classe": h.classe, "estacao": h.estacao,
                          "passos_longos": h.passos_longos, "mm_de_bloco_longo": h.mm_de_bloco_longo, "mm_sem_qc": sv["a_sem_qc"][1].mm.to_numpy(),
                          "mm_maximo": sv["b_maximo"][1].mm.to_numpy()})
        serie.append(s)
    aba2 = pd.DataFrame(aba2)
    mare_r, mare_f, mare_meta, te, he, alto = mare_fases(x["mare"])
    for slug in pontos.slug:
        todos.append(dias_do_ponto(slug, passos_pp[slug], horas_pp[slug], te, he, alto))
    todos = pd.concat(todos, ignore_index=True)
    val, ck_res, ck_rep = validacao(x["ckan"], todos)
    base = base_por_ponto(pontos, x["terreno"], x["curva"], aba2)
    mods = modulos(pontos, x["limpeza"], x["mare"])
    varr = varredura(base)
    merc = resultados_mercury()

    arquivos = {}
    def g(df, nome):
        arquivos[nome] = gravar(df, nome)
    g(aba2, "aba2_chuva_por_hora.csv")
    g(pd.DataFrame(cob), "aba2_cobertura_por_ano.csv")
    g(pd.concat(qc, ignore_index=True), "aba2_qc_por_mes.csv")
    g(pd.DataFrame(estac), "aba2_estacao_da_hora.csv")
    g(pd.concat(serie, ignore_index=True), "aba2_serie_horaria.csv.gz")
    g(pd.DataFrame(trs), "aba3_transicoes.csv")
    g(pd.DataFrame(est), "aba3_estacionaria.csv")
    g(base, "aba4_base_por_ponto.csv")
    g(mods, "aba5_modulos.csv")
    g(mare_r, "aba5_mare_acima_soleira.csv")
    g(mare_f, "aba5_mare_fases.csv")
    g(varr, "aba6_varredura.csv")
    g(val, "aba7_validacao.csv")
    g(ck_res, "aba7_ckan_dias_por_ano.csv")
    g(ck_rep, "aba7_ckan_dias_repetidos.csv")
    g(todos, "aba7_todos_os_dias.csv.gz")
    g(merc, "aba8_resultados_mercury.csv")

    entradas = {
        "qc_flags.csv.gz": QC_SHA["flags"], "qc_entrada_leituras.csv.gz": QC_SHA["entrada"],
        "api:docs/terreno/ficha/ficha.csv": sha256(API / "docs/terreno/ficha/ficha.csv"),
        "ia:data/capacidade/capacidade_efetiva.json": sha256(ROOT / "data/capacidade/capacidade_efetiva.json"),
        "ia:data/capacidade/captacao_montante.json": sha256(ROOT / "data/capacidade/captacao_montante.json"),
        "api:docs/terreno/captacao/captacao.json": sha256(API / "docs/terreno/captacao/captacao.json"),
        "api:scripts/capacidade-galeria/capacidade_por_ponto.csv": sha256(API / "scripts/capacidade-galeria/capacidade_por_ponto.csv"),
        "api:docs/extratos/emlurb-156/entupimento/parametros.json": sha256(API / "docs/extratos/emlurb-156/entupimento/parametros.json"),
        "api:docs/extratos/bombas-comportas.csv": sha256(API / "docs/extratos/bombas-comportas.csv"),
        "api:docs/terreno/canais/canal_ponto.json": sha256(API / "docs/terreno/canais/canal_ponto.json"),
        "api:docs/terreno/canais/canais_trechos.csv": sha256(API / "docs/terreno/canais/canais_trechos.csv"),
        "api:docs/estudos/ibura-v0/CATALOGO-EVENTOS-IBURA.md": sha256(API / "docs/estudos/ibura-v0/CATALOGO-EVENTOS-IBURA.md")}
    banco = {"blocos_de_chuva": int(len(bl)), "estacoes_canonicas": int(bl.canonical_id.nunique()),
             "blocos_por_nivel_qc": {k: int(v) for k, v in bl.nivel.value_counts().sort_index().items()},
             "extremos_de_mare": mare_meta, "ocorrencias_ckan_alagamento": int(x["ckan"].id.nunique()),
             "terrain_run": 3}
    commits = {"api": commit(API), "ia": commit(ROOT), "front": commit(FRONT)}
    como = como_usar(args.data_extracao, commits, arquivos)
    g(como, "aba1_como_usar.csv")
    man = {"gerado_por": "scripts/planilha_modelagem.py", "metodo": "projeto-mapi-api docs/estudos/planilha-modelagem/METODO.md",
           "data_extracao": args.data_extracao, "commits": commits, "periodo_chuva_utc": [str(INICIO), str(FIM)],
           "periodo_mare_utc": [str(MARE_INICIO), str(FIM)], "citacao": CITACAO, "hora": "UTC",
           "entradas_sha256": entradas, "banco": banco,
           "saidas_sha256": {n: sha256(p) for n, p in sorted(arquivos.items())}}
    if not args.sem_xlsx:
        import planilha_modelagem_xlsx as XL
        XL.montar(OUT, OUT / "planilha_modelagem.xlsx")
        man["saidas_sha256"]["planilha_modelagem.xlsx"] = sha256(OUT / "planilha_modelagem.xlsx")
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    (OUT / "README.md").write_text(readme(man), encoding="utf-8")
    print(json.dumps(man["saidas_sha256"], indent=1))


def readme(man: dict) -> str:
    shas = "\n".join(f"| `{n}` | `{h}` |" for n, h in sorted(man["saidas_sha256"].items()))
    ent = "\n".join(f"| `{n}` | `{h[:16]}…` |" for n, h in sorted(man["entradas_sha256"].items()))
    c = man["commits"]
    return f"""# Planilha da modelagem da galeria (SPN no Mercury)

Gerado por `scripts/planilha_modelagem.py` (contas em `mapi_ai/planilha_modelagem.py`, testes em
`tests/test_planilha_modelagem.py`). Método escrito antes de rodar: `projeto-mapi-api/docs/estudos/planilha-modelagem/METODO.md`.

- Data da extração: {man["data_extracao"]}. Commits: api `{c["api"]}`, ia `{c["ia"]}`, front `{c["front"]}`.
- **Hora em UTC** em todos os arquivos; dia local (America/Recife) só nas colunas `dia_local`.
- Chuva: {man["periodo_chuva_utc"][0]} a {man["periodo_chuva_utc"][1]} (horas com fim nesse intervalo).
- {CITACAO}.
- Banco: `mapi_db`, só `SELECT` numa transação `READ ONLY` (`docker exec mapi-db psql`). Nenhuma credencial é lida.

## Como rodar

```
cd projeto-mapi-ai
.venv/bin/python -m pip install openpyxl          # só para o .xlsx
.venv/bin/python scripts/planilha_modelagem.py --data-extracao AAAA-MM-DD
.venv/bin/python -m pytest -q tests/test_planilha_modelagem.py
```

Precisa da pilha no ar e de `data/qc_pluviometros/entrada_leituras.csv.gz` (fora do git; SHA-256 conferido pelo
script). Duas execuções seguidas com o mesmo banco e a mesma data dão os mesmos SHA-256, inclusive o do `.xlsx`.
O `.xlsx` sai sem valores em cache: Excel, LibreOffice ou Google Planilhas calculam as fórmulas ao abrir.

## Arquivos por aba

| Aba | Arquivo(s) | O que tem |
|---|---|---|
| 1. Como usar | `aba1_como_usar.csv` | fontes, data, commits, SHA-256, regras em uma linha |
| 2. Chuva por hora | `aba2_chuva_por_hora.csv`, `aba2_cobertura_por_ano.csv`, `aba2_qc_por_mes.csv`, `aba2_estacao_da_hora.csv`, `aba2_serie_horaria.csv.gz` | classes por ponto (principal, sem QC, máximo), cobertura, QC, estação, série |
| 3. Transições | `aba3_transicoes.csv`, `aba3_estacionaria.csv` | N_ij, T_i, q_ij, atraso; estacionário × fração medida |
| 4. Base por ponto | `aba4_base_por_ponto.csv` | ficha, terreno no ar, áreas, V_dep, faixa de Q_cap, IDF, C, t_arm, λ, μ, ρ |
| 5. Módulos | `aba5_modulos.csv`, `aba5_mare_acima_soleira.csv`, `aba5_mare_fases.csv` | 156, bombas e comportas, canal do Ibura, maré |
| 6. Varredura | `aba6_varredura.csv` | ρ e P(cheia) em 6 valores de Q_cap por ponto |
| 7. Validação | `aba7_validacao.csv`, `aba7_ckan_dias_por_ano.csv`, `aba7_ckan_dias_repetidos.csv`, `aba7_todos_os_dias.csv.gz` | só conferência |
| 8. Resultados Mercury | `aba8_resultados_mercury.csv` | molde vazio |
| todas | `planilha_modelagem.xlsx` | as 8 abas; fórmulas vivas na Base por ponto e na Varredura |

## Regras (resumo do METODO.md)

- Chuva do ponto: estação válida mais próxima a cada 10 min (ADR 0037), de `canonical_rain_block_v` a até 5 km; bloco
  espalhado por igual nos passos que cobre; bloco sem tamanho ou maior que 60 min sai; hora só com os 6 passos.
- QC (ADR 0041): entram `OK` e `INFO`. Sensibilidades: (a) sem QC; (b) máximo entre as estações (ADR 0022).
- Classes: SECA = 0; FRACA (0; 5); MODERADA [5; 25,15); FORTE ≥ 25,15 mm/h.
- Transições entre horas válidas seguidas; q_ij = N_ij / T_i; atraso = T_i / N_ij; N < 5 = instável.
- Taxas: v_ficha = (V_dep + Q·3600·t_arm)/5; λ = C·I·A/v_ficha; μ = Q·3600/v_ficha; ρ = λ/μ; P(cheia) =
  ρ⁵(1 − ρ)/(1 − ρ⁶).
- Hipóteses marcadas: C = 0,85; t_arm = 0,5 h; c_E = 0,6; nível médio 1,28 m NR para as fases da maré.
- Rótulos (CKAN e catálogo) só na aba 7.

## Pendências

- MTTF e MTTR das bombas: `[pendente: pedido 12]`.
- V_dep do Derby: `[pendente]` (rua + 0,15 m acima do topo da curva do terreno; o `.xlsx` usa 0, e ρ não depende dele).
- λ_re no CIn: sem limpeza casada na 156. Jaboatão: fora da 156 e do CKAN do Recife.
- Fração impermeável (MapBiomas): não existe no projeto; C fica como hipótese.

## Entradas (SHA-256)

| Entrada | SHA-256 |
|---|---|
{ent}

## Saídas (SHA-256)

| Arquivo | SHA-256 |
|---|---|
{shas}
"""


def como_usar(data, commits, arquivos):
    L = [("geral", "o que é", "dados da nova planilha da modelagem da galeria em rede de Petri estocástica (Mercury)"),
         ("geral", "método", "projeto-mapi-api docs/estudos/planilha-modelagem/METODO.md (escrito antes de rodar)"),
         ("geral", "data da extração", data),
         ("geral", "hora", "todas as horas em UTC; dia local (America/Recife) só nas colunas dia_local"),
         ("geral", "citação", CITACAO + " (abas 2, 3, 4, 6 e 7)"),
         ("geral", "banco", "mapi_db, só SELECT, transação READ ONLY"),
         ("commits", "projeto-mapi-api", commits["api"]), ("commits", "projeto-mapi-ai", commits["ia"]),
         ("commits", "projeto-mapi-front", commits["front"]),
         ("regra", "Chuva por hora", "estação válida mais próxima a cada 10 min (ADR 0037), QC OK/INFO (ADR 0041), hora só com 6 passos; "
                                     "classes SECA 0, FRACA (0;5), MODERADA [5;25,15), FORTE >= 25,15 mm/h; 01/09/2021 a 30/11/2026"),
         ("regra", "Transições", "q_ij = N_ij/T_i entre horas válidas seguidas; atraso = T_i/N_ij; N < 5 instável"),
         ("regra", "Base por ponto", "ficha do lugar e faixa de Q_cap; λ = C·I·A/v_ficha, μ = Q·3600/v_ficha, ρ = λ/μ (fórmulas vivas no .xlsx)"),
         ("regra", "Módulos", "156 (emenda 1), bombas e comportas (literatura), maré (tábua DHN no banco, cosseno), canal do Ibura"),
         ("regra", "Varredura", "ρ por classe em 6 valores de Q_cap; P(cheia) = ρ^5(1−ρ)/(1−ρ^6), K = 5"),
         ("regra", "Validação", "só conferência: CKAN a 2 km (2021–2024) e catálogo de Ibura contra a chuva da aba 2"),
         ("regra", "Resultados Mercury", "molde, sem valores"),
         ("edição", "células amarelas", "Q_cap, t_arm, C, A, V_dep (aba Base por ponto) e c_E (aba Módulos)")]
    for n, p in sorted(arquivos.items()):
        L.append(("sha256", n, sha256(p)))
    return pd.DataFrame(L, columns=["secao", "item", "valor"])


if __name__ == "__main__":
    main()
