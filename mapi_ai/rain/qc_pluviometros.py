"""
Onda 20, fase 4: controle de qualidade dos pluviômetros, por leitura. Nada é apagado: cada leitura ganha flags e um
nível (OK < INFO < SUSPEITA < FORA_DO_ALVO < ERRO). As flags descrevem o dado e servem ao ALVO do rain_v2 (fase 6).
Não servem de filtro de entrada num instante t: as regras mensais e diárias olham o mês e o dia inteiros.

Regras que já existiam na API (mesmos limiares, reimplementadas aqui para valer no histórico inteiro):
  PICO_ISOLADO    RainSpatialCheck (ADRs 0022 e 0028): hora com >= 10 mm, >= 2 vizinhas a 6 km informando, todas < 1 mm.
  MES_<motivo>    StationMonthChecker (ADR 0022): PARTIAL_COVERAGE, STUCK_ZERO, UNDERCATCH, OVERCATCH no mês.
  TETO_V55        V55: taxa do bloco (janela mínima de 10 min) ou total da hora acima de 300 mm/h.
  A quarentena da ingestão (bloco > 60 min, qualificador suspeito, fora da faixa) não chega a observation_current:
  entra só na contagem do relatório.

Regras novas (ADRs 0041 a 0047 do projeto-mapi-api):
  ACUMULADO_TRAVADO   o mesmo valor positivo em >= 36 leituras seguidas, ou o dia inteiro em zero com as vizinhas
                      molhadas (ADR 0042).
  INTERVALO_LONGO     primeira leitura depois de mais de 60 min sem dado (ADR 0043).
  DUPLICADA           leitura da coleta ao vivo numa hora que a PED da mesma estação já cobre (ADR 0044).
  LIMITE_10MIN        taxa acima de 37,4 mm em 10 min; LIMITE_60MIN: hora acima de 109,3 mm (ADR 0045).
  VIZINHO_INCOERENTE  hora seca (< 1 mm) com >= 2 vizinhas a 6 km informando, todas com >= 10 mm (ADR 0046).
  ENTUPIMENTO         razão estação/vizinhas < 0,6 em 2 meses seguidos ou mais: o período sai do alvo (ADR 0047).

Uso:
  python -m mapi_ai.rain.qc_pluviometros --ate 2026-12-12T00:00:00Z      # lê o banco, grava flags e relatório
  python -m mapi_ai.rain.qc_pluviometros --calibrar                       # refaz a conta dos limites físicos
Lê o mapi_db só com SELECT (docker exec mapi-db psql). Grava em data/qc_pluviometros/ e reports/qc_pluviometros/.
"""
import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "qc_pluviometros"
REPORTS = ROOT / "reports" / "qc_pluviometros"
VERSAO = "qc-pluv-1"

IBURA = (-8.12, -34.94)
RAIO_RELATORIO_KM = 40.0
RAIO_DADOS_KM = 50.0                       # vizinhas de quem está na borda dos 40 km
FONTES = ("CEMADEN_PED", "CEMADEN", "ANA_SOAP")

# --- regras existentes (limiares copiados da API) ---
PICO_MM, PICO_KM, PICO_SECA_MM, PICO_MIN_VIZ = 10.0, 6.0, 1.0, 2          # RainSpatialCheck
MES_RAIO_KM, MES_COB_MIN, MES_VIZ_MIN_MM, MES_MIN_VIZ = 10.0, 0.80, 20.0, 2   # StationMonthChecker.Rules.defaults()
MES_TRAVADO_MM, MES_RAZAO_MIN, MES_RAZAO_MAX = 1.0, 0.5, 2.0
TETO_MM_H = 300.0                                                           # variable_catalog.max_value (V55)

# --- regras novas ---
TRAVADO_REPETIDAS = 36                     # leituras seguidas com o mesmo valor positivo (ADR 0042)
TRAVADO_DIA_EST_MM, TRAVADO_DIA_VIZ_MM, TRAVADO_DIA_COB = 1.0, 20.0, 0.8
INTERVALO_MAX_MIN = 60.0                   # ADR 0043
LIM_10MIN_MM, LIM_60MIN_MM = 37.4, 109.3   # ADR 0045: 1,5 x o maior valor confirmado por vizinha até 2025 (--calibrar)
LIM_FATOR, LIM_APOIO = 1.5, 0.5
INCOER_KM, INCOER_SECA_MM, INCOER_MOLHADA_MM, INCOER_MIN_VIZ = 6.0, 1.0, 10.0, 2   # ADR 0046
ENTUP_RAZAO, ENTUP_MESES = 0.6, 2          # ADR 0047

NIVEIS = ["OK", "INFO", "SUSPEITA", "FORA_DO_ALVO", "ERRO"]
NIVEL_DA_REGRA = {
    "INTERVALO_LONGO": "INFO", "DUPLICADA": "INFO",
    "PICO_ISOLADO": "SUSPEITA", "ACUMULADO_TRAVADO": "SUSPEITA", "VIZINHO_INCOERENTE": "SUSPEITA",
    "ENTUPIMENTO": "FORA_DO_ALVO", "MES_PARTIAL_COVERAGE": "FORA_DO_ALVO", "MES_STUCK_ZERO": "FORA_DO_ALVO",
    "MES_UNDERCATCH": "FORA_DO_ALVO", "MES_OVERCATCH": "FORA_DO_ALVO",
    "LIMITE_10MIN": "ERRO", "LIMITE_60MIN": "ERRO", "TETO_V55": "ERRO",
}
REGRAS = list(NIVEL_DA_REGRA)


# ----------------------------------------------------------------------------------------------------------------------
# Entrada
# ----------------------------------------------------------------------------------------------------------------------
def _psql(sql: str) -> pd.DataFrame:
    cmd = ["docker", "exec", "-i", "mapi-db", "psql", "-U", "mapi_user", "-d", "mapi_db", "-v", "ON_ERROR_STOP=1",
           "-c", f"\\copy ({sql}) TO STDOUT WITH CSV HEADER"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return pd.read_csv(io.BytesIO(out), dtype={"station_id": str, "canonical_id": str})


def _km_sql(lat: str, lon: str) -> str:
    return (f"6371*2*asin(sqrt(sin(radians({lat}-({IBURA[0]}))/2)^2+cos(radians({IBURA[0]}))*cos(radians({lat}))"
            f"*sin(radians({lon}-({IBURA[1]}))/2)^2))")


def ler_banco(ate: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Leituras (fonte, estação, início e fim em epoch s, valor), estações e contagem da quarentena, até `ate`."""
    fontes = ",".join(f"'{f}'" for f in FONTES)
    est = _psql(f"""SELECT s.source, s.station_id, s.name, s.lat, s.lon, a.canonical_id, {_km_sql('s.lat', 's.lon')} AS km_ibura
                    FROM station s LEFT JOIN station_alias a ON a.source = s.source AND a.station_id = s.station_id
                    WHERE s.source IN ({fontes}) AND s.lat IS NOT NULL AND {_km_sql('s.lat', 's.lon')} <= {RAIO_DADOS_KM}""")
    obs = _psql(f"""SELECT o.source, o.station_id, extract(epoch FROM o.interval_start_utc)::bigint AS ini,
                           extract(epoch FROM o.ts_utc)::bigint AS fim, o.value
                    FROM observation_current o JOIN station s ON s.source = o.source AND s.station_id = o.station_id
                    WHERE o.variable = 'precipitation' AND o.value IS NOT NULL AND o.source IN ({fontes})
                      AND o.ts_utc <= '{ate}' AND {_km_sql('s.lat', 's.lon')} <= {RAIO_DADOS_KM}""")
    qua = _psql(f"""SELECT r.source, r.station_id, q.reason, count(*) AS n
                    FROM ingestion_quarantine q JOIN raw_observation r ON r.id = q.raw_id AND r.ingested_at = q.raw_ingested_at
                    WHERE r.source IN ({fontes}) AND q.quarantined_at <= '{ate}' GROUP BY 1, 2, 3""")
    return obs, est, qua


def preparar(obs: pd.DataFrame, est: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Acrescenta sid, estação canônica, duração do bloco, hora (fim em (h-1h, h]), lacuna antes e mês."""
    e = est.copy()
    e["sid"] = e.source + ":" + e.station_id
    e["canon"] = e.canonical_id.where(e.canonical_id.notna(), e.sid)
    r = obs.copy()
    r["sid"] = r.source + ":" + r.station_id
    r = r[r.sid.isin(e.sid)].sort_values(["sid", "fim"]).reset_index(drop=True)
    r["canon"] = r.sid.map(e.set_index("sid").canon)
    r["dur"] = (r.fim - r.ini) / 60.0
    r["hora"] = ((r.fim - 1) // 3600 + 1) * 3600
    r["lacuna"] = (r.ini - r.groupby("sid").fim.shift()) / 60.0
    r["mes"] = pd.to_datetime(r.fim - 1, unit="s", utc=True).dt.strftime("%Y-%m")
    r["dia"] = (r.fim - 1) // 86400
    return r, e


def horas(r: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chuva e minutos cobertos por hora x série (sid), na regra da API (soma dos blocos com fim na hora).
    Coleta ao vivo não tem duração de bloco: cobertura NaN (ADR 0028)."""
    mm = r.groupby(["hora", "sid"]).value.sum().unstack()
    cob = r.assign(c=r.dur.where(r.source != "CEMADEN")).groupby(["hora", "sid"]).c.sum(min_count=1).unstack()
    idx = np.arange(mm.index.min(), mm.index.max() + 1, 3600)
    return mm.reindex(idx), cob.reindex(idx).clip(upper=60).reindex(columns=mm.columns)


def horas_canonicas(mm: pd.DataFrame, e: pd.DataFrame) -> pd.DataFrame:
    """Uma série por estação canônica: a PED quando informa a hora, senão a coleta ao vivo (como canonical_rain_hourly_v)."""
    cols = {}
    canon = e.set_index("sid").canon
    for c, sids in canon[canon.index.isin(mm.columns)].groupby(canon).groups.items():
        sids = sorted(sids, key=lambda s: (not s.startswith("CEMADEN_PED:"), s))
        v = mm[sids[0]].copy()
        for s in sids[1:]:
            v = v.fillna(mm[s])
        cols[c] = v
    return pd.DataFrame(cols)


def distancias(e: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Distância (km) série x canônica. Posição da canônica: a da PED, senão a da primeira série."""
    pos = e.sort_values("sid", key=lambda s: ~s.str.startswith("CEMADEN_PED:")).drop_duplicates("canon").set_index("canon")
    s = e.set_index("sid")
    la1, lo1 = np.radians(s.lat.values)[:, None], np.radians(s.lon.values)[:, None]
    la2, lo2 = np.radians(pos.lat.values)[None, :], np.radians(pos.lon.values)[None, :]
    d = 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))
    return pd.DataFrame(d, index=s.index, columns=pos.index), s.canon


def vizinhas(sid: str, km: float, dist: pd.DataFrame, canon: pd.Series, hc: pd.DataFrame) -> list:
    d = dist.loc[sid]
    return [c for c in d.index[(d <= km)] if c != canon[sid] and c in hc.columns]


# ----------------------------------------------------------------------------------------------------------------------
# Regras por leitura e por hora. Cada uma devolve um vetor booleano alinhado com r (True = a leitura ganha a flag).
# ----------------------------------------------------------------------------------------------------------------------
def regra_limites(r: pd.DataFrame) -> dict:
    taxa10 = r.value * 10.0 / np.maximum(r.dur, 10.0)
    h = r.groupby(["sid", "hora"]).value.transform("sum")          # = mm na hora da leitura
    return {"LIMITE_10MIN": (taxa10 > LIM_10MIN_MM).values,
            "LIMITE_60MIN": (h > LIM_60MIN_MM).values,
            "TETO_V55": ((taxa10 * 6.0 > TETO_MM_H) | (h > TETO_MM_H)).values}


def regra_intervalo(r: pd.DataFrame) -> np.ndarray:
    return (r.lacuna > INTERVALO_MAX_MIN).values


def regra_duplicada(r: pd.DataFrame) -> np.ndarray:
    """Coleta ao vivo numa hora em que a PED da mesma estação canônica tem leitura (a view canônica já a descarta)."""
    ped = set(zip(r.canon[r.source == "CEMADEN_PED"], r.hora[r.source == "CEMADEN_PED"]))
    return np.array([s == "CEMADEN" and (c, h) in ped for s, c, h in zip(r.source, r.canon, r.hora)])


def regra_repetido(r: pd.DataFrame, n_min: int = TRAVADO_REPETIDAS) -> np.ndarray:
    """O mesmo valor positivo em n_min leituras seguidas, sem lacuna entre elas."""
    v = r.value.round(4)
    g = r.sid
    novo = (v != v.groupby(g).shift()) | (r.lacuna.fillna(0) != 0) | (g != g.shift())
    corrida = novo.cumsum()
    tam = corrida.map(corrida.value_counts())
    return ((v > 0) & (tam >= n_min)).values


def hora_flags(mm: pd.DataFrame, hc: pd.DataFrame, dist: pd.DataFrame, canon: pd.Series) -> dict:
    """PICO_ISOLADO e VIZINHO_INCOERENTE por hora x série (True = a hora da série ganha a flag)."""
    pico = pd.DataFrame(False, index=mm.index, columns=mm.columns)
    seca = pd.DataFrame(False, index=mm.index, columns=mm.columns)
    for s in mm.columns:
        v = mm[s]
        nb = vizinhas(s, PICO_KM, dist, canon, hc)
        if nb:
            n = hc[nb]
            rep = n.notna().sum(axis=1)
            pico[s] = (v >= PICO_MM) & (rep >= PICO_MIN_VIZ) & ~(n >= PICO_SECA_MM).any(axis=1)
        nb = vizinhas(s, INCOER_KM, dist, canon, hc)
        if nb:
            n = hc[nb]
            rep = n.notna().sum(axis=1)
            seca[s] = v.notna() & (v < INCOER_SECA_MM) & (rep >= INCOER_MIN_VIZ) & (n.fillna(np.inf).min(axis=1) >= INCOER_MOLHADA_MM)
    return {"PICO_ISOLADO": pico, "VIZINHO_INCOERENTE": seca}


def dia_travado(mm: pd.DataFrame, hc: pd.DataFrame, dist: pd.DataFrame, canon: pd.Series) -> pd.DataFrame:
    """Dia (UTC) em zero com as vizinhas molhadas: soma da estação nas horas em comum com cada vizinha; conta a vizinha
    com >= 20 mm nessas horas; >= 2 vizinhas, mediana da estação < 1 mm e >= 80% das horas do dia com leitura."""
    dia = (mm.index.values - 1) // 86400
    out = {}
    for s in mm.columns:
        nb = vizinhas(s, MES_RAIO_KM, dist, canon, hc)
        v = mm[s]
        if len(nb) < MES_MIN_VIZ:
            out[s] = pd.Series(False, index=np.unique(dia))
            continue
        tem = v.notna().values[:, None] & hc[nb].notna().values
        S = pd.DataFrame(np.where(tem, v.values[:, None], 0.0), columns=nb).groupby(dia).sum()
        N = pd.DataFrame(np.where(tem, hc[nb].values, 0.0), columns=nb).groupby(dia).sum()
        ok = N >= TRAVADO_DIA_VIZ_MM
        smed = S.where(ok).median(axis=1)
        cob = v.notna().groupby(dia).sum() / 24.0
        out[s] = (ok.sum(axis=1) >= MES_MIN_VIZ) & (smed < TRAVADO_DIA_EST_MM) & (cob.values >= TRAVADO_DIA_COB)
    return pd.DataFrame(out)


def checagem_mensal(mm: pd.DataFrame, cob: pd.DataFrame, hc: pd.DataFrame, dist: pd.DataFrame, canon: pd.Series,
                    ao_vivo: set) -> pd.DataFrame:
    """StationMonthChecker por série e mês (UTC). Devolve sid, mes, status, motivos, n_viz, razao (mediana)."""
    mes = pd.to_datetime(mm.index.values - 1, unit="s", utc=True).strftime("%Y-%m")
    grupos = [(m, idx.values) for m, idx in pd.Series(np.arange(len(mm)), index=mes).groupby(level=0)]
    linhas = []
    for s in mm.columns:
        nb = vizinhas(s, MES_RAIO_KM, dist, canon, hc)
        for m, idx in grupos:
            v = mm[s].values[idx]
            tem = ~np.isnan(v)
            if not tem.any():
                continue
            c = cob[s].values[idx]
            coberto = np.nansum(np.where(tem, c, np.nan))
            cob_horas = min(1.0, coberto / (tem.sum() * 60.0))
            razoes, comum_s = [], []
            for o in nb:
                w = hc[o].values[idx]
                k = tem & ~np.isnan(w)
                nn = w[k].sum()
                if nn < MES_VIZ_MIN_MM:
                    continue
                razoes.append(v[k].sum() / nn)
                comum_s.append(v[k].sum())
            motivos = []
            if s not in ao_vivo and cob_horas < MES_COB_MIN:
                motivos.append("PARTIAL_COVERAGE")
            rmed = float(np.median(razoes)) if razoes else np.nan
            if len(razoes) >= MES_MIN_VIZ:
                if np.median(comum_s) < MES_TRAVADO_MM:
                    motivos.append("STUCK_ZERO")
                elif rmed < MES_RAZAO_MIN:
                    motivos.append("UNDERCATCH")
                if rmed > MES_RAZAO_MAX:
                    motivos.append("OVERCATCH")
            status = "FAIL" if motivos else ("UNCHECKED" if len(razoes) < MES_MIN_VIZ else "PASS")
            linhas.append(dict(sid=s, mes=m, status=status, motivos="|".join(motivos), n_viz=len(razoes), razao=rmed))
    return pd.DataFrame(linhas)


def entupimento(mensal: pd.DataFrame) -> pd.DataFrame:
    """Meses em sequência (>= ENTUP_MESES seguidos) com razão < ENTUP_RAZAO e >= 2 vizinhas. Devolve sid, mes."""
    m = mensal[(mensal.n_viz >= MES_MIN_VIZ) & (mensal.razao < ENTUP_RAZAO)].copy()
    if m.empty:
        return m[["sid", "mes"]]
    m["k"] = pd.PeriodIndex(m.mes, freq="M").astype("int64")
    m = m.sort_values(["sid", "k"])
    m["bloco"] = ((m.k - m.groupby("sid").k.shift()) != 1).cumsum()
    tam = m.groupby("bloco").k.transform("size")
    return m[tam >= ENTUP_MESES][["sid", "mes"]]


# ----------------------------------------------------------------------------------------------------------------------
# Junta tudo
# ----------------------------------------------------------------------------------------------------------------------
def aplicar(r: pd.DataFrame, e: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Leituras com flags e nível; matriz booleana leitura x regra; checagem mensal."""
    mm, cob = horas(r)
    hc = horas_canonicas(mm, e)
    dist, canon = distancias(e)
    f = pd.DataFrame(index=r.index)
    for k, v in regra_limites(r).items():
        f[k] = v
    f["INTERVALO_LONGO"] = regra_intervalo(r)
    f["DUPLICADA"] = regra_duplicada(r)
    hf = hora_flags(mm, hc, dist, canon)
    for k, tab in hf.items():
        st = tab.stack()
        marc = set(st[st].index)
        f[k] = [(h, s) in marc for h, s in zip(r.hora, r.sid)]
    dt = dia_travado(mm, hc, dist, canon).stack()
    dias = set(dt[dt].index)
    repetido = regra_repetido(r)
    dia_zero = np.array([(d, s) in dias for d, s in zip(r.dia, r.sid)])
    f["ACUMULADO_TRAVADO"] = repetido | dia_zero
    ao_vivo = set(r.sid[r.source == "CEMADEN"])
    mensal = checagem_mensal(mm, cob, hc, dist, canon, ao_vivo)
    falhas = mensal[mensal.status == "FAIL"]
    for motivo in ["PARTIAL_COVERAGE", "STUCK_ZERO", "UNDERCATCH", "OVERCATCH"]:
        marc = set(zip(falhas.sid[falhas.motivos.str.contains(motivo)], falhas.mes[falhas.motivos.str.contains(motivo)]))
        f[f"MES_{motivo}"] = [(s, m) in marc for s, m in zip(r.sid, r.mes)]
    ent = entupimento(mensal)
    marc = set(zip(ent.sid, ent.mes))
    f["ENTUPIMENTO"] = [(s, m) in marc for s, m in zip(r.sid, r.mes)]
    f = f[REGRAS]
    f.attrs["detalhe"] = {"ACUMULADO_TRAVADO_valor_repetido": int(repetido.sum()), "ACUMULADO_TRAVADO_dia_em_zero": int(dia_zero.sum()),
                          "dias_em_zero": int(len(dias)), "meses_entupimento": int(len(entupimento(mensal))),
                          "ENTUPIMENTO_sem_MES": int((f.ENTUPIMENTO & ~f.filter(like="MES_").any(axis=1)).sum())}
    nivel = np.zeros(len(r), dtype=int)
    for k in REGRAS:
        nivel = np.maximum(nivel, np.where(f[k].values, NIVEIS.index(NIVEL_DA_REGRA[k]), 0))
    out = r[["source", "station_id", "ini", "fim", "value"]].copy()
    out["flags"] = ["|".join(k for k, b in zip(REGRAS, row) if b) for row in f.values]
    out["nivel"] = [NIVEIS[i] for i in nivel]
    return out, f, mensal


def relatorio(flags: pd.DataFrame, f: pd.DataFrame, r: pd.DataFrame, e: pd.DataFrame, mensal: pd.DataFrame,
              qua: pd.DataFrame, ent: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por série a até 40 km de Ibura."""
    por = r.groupby("sid").indices
    linhas = []
    for x in e[e.km_ibura <= RAIO_RELATORIO_KM].sort_values("km_ibura").itertuples():
        ix = por.get(x.sid, np.array([], dtype=int))
        fl, ff, rr = flags.iloc[ix], f.iloc[ix], r.iloc[ix]
        q = qua[(qua.source == x.source) & (qua.station_id == x.station_id)]
        d = dict(fonte=x.source, estacao=x.station_id, nome=x.name, km_ibura=round(x.km_ibura, 1), leituras=len(ix),
                 primeira=pd.to_datetime(rr.fim.min(), unit="s", utc=True).date() if len(ix) else None,
                 ultima=pd.to_datetime(rr.fim.max(), unit="s", utc=True).date() if len(ix) else None,
                 horas_sem_dado=int(round(rr.lacuna[rr.lacuna > INTERVALO_MAX_MIN].sum() / 60.0)),
                 quarentena=int(q.n.sum()))
        for n in NIVEIS:
            d[f"pct_{n}"] = round(100.0 * (fl.nivel == n).mean(), 2) if len(ix) else np.nan
        for k in REGRAS:
            d[k] = int(ff[k].sum())
        ms = mensal[mensal.sid == x.sid]
        d["meses"] = len(ms)
        d["meses_fail"] = int((ms.status == "FAIL").sum())
        d["meses_entupimento"] = int((ent.sid == x.sid).sum())
        linhas.append(d)
    return pd.DataFrame(linhas)


def calibrar(r: pd.DataFrame, e: pd.DataFrame, ate: str = "2026-01-01T00:00:00Z") -> dict:
    """Limites físicos (ADR 0045): maior bloco de até 10 min e maior hora, até 2025, com uma vizinha a 6 km que marcou
    na mesma hora pelo menos 50% da hora da estação; limite = 1,5 x esse valor."""
    r = r[r.fim <= pd.Timestamp(ate).timestamp()]
    mm, _ = horas(r)
    hc = horas_canonicas(mm, e)
    dist, canon = distancias(e)
    def apoio(s, h):
        nb = vizinhas(s, PICO_KM, dist, canon, hc)
        return bool(nb) and h in hc.index and (hc.loc[h, nb] >= LIM_APOIO * mm.loc[h, s]).any()
    b = r[(r.dur > 0) & (r.dur <= 10)].sort_values("value", ascending=False)
    b10 = next(x for x in b.itertuples() if apoio(x.sid, x.hora))
    st = mm.stack().sort_values(ascending=False)
    h60 = next(((h, s), v) for (h, s), v in st.items() if apoio(s, h))
    return dict(max_10min=dict(sid=b10.sid, fim=str(pd.to_datetime(b10.fim, unit="s", utc=True)), mm=b10.value),
                max_60min=dict(sid=h60[0][1], hora_fim=str(pd.to_datetime(h60[0][0], unit="s", utc=True)), mm=h60[1]),
                lim_10min=round(LIM_FATOR * b10.value, 1), lim_60min=round(LIM_FATOR * h60[1], 1))


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ate", default=pd.Timestamp.now(tz="UTC").floor("D").isoformat())
    ap.add_argument("--calibrar", action="store_true")
    a = ap.parse_args()
    obs, est, qua = ler_banco(a.ate)
    r, e = preparar(obs, est)
    if a.calibrar:
        print(json.dumps(calibrar(r, e), indent=2, default=str))
        return
    DATA.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    ent_p = DATA / "entrada_leituras.csv.gz"           # não versionada (grande); o manifesto guarda o sha256
    obs.sort_values(["source", "station_id", "fim"]).to_csv(ent_p, index=False, compression={"method": "gzip", "mtime": 0})
    flags, f, mensal = aplicar(r, e)
    marcadas = flags[flags.nivel != "OK"]
    fp = DATA / "flags.csv.gz"
    marcadas.to_csv(fp, index=False, compression={"method": "gzip", "mtime": 0})
    mp = DATA / "checagem_mensal.csv"
    mensal.to_csv(mp, index=False)
    ent = entupimento(mensal)
    rel = relatorio(flags, f, r, e, mensal, qua, ent)
    rp = REPORTS / "estacoes.csv"
    rel.to_csv(rp, index=False)
    qp = REPORTS / "quarentena.csv"
    qua.to_csv(qp, index=False)
    man = dict(versao=VERSAO, ate=a.ate, leituras=len(flags), por_nivel=flags.nivel.value_counts().to_dict(),
               por_regra={k: int(f[k].sum()) for k in REGRAS}, detalhe=f.attrs["detalhe"],
               meses_por_status=mensal.status.value_counts().to_dict(),
               nota="leitura ausente de flags.csv.gz tem nível OK e nenhuma flag",
               arquivos={p.name: sha256(p) for p in [ent_p, fp, mp, rp, qp]})
    (DATA / "manifesto.json").write_text(json.dumps(man, indent=2, ensure_ascii=False))
    print(json.dumps({k: man[k] for k in ["leituras", "por_nivel", "por_regra", "detalhe", "meses_por_status"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
