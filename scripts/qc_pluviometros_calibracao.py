"""
Números que sustentam os limiares das regras novas do QC dos pluviômetros (ADRs 0042 a 0047 do projeto-mapi-api).
Só dados com fim até 2025-12-31 (o ano de teste do rain_v2, 2026, fica de fora da escolha dos limiares).

Uso: PYTHONPATH=. python scripts/qc_pluviometros_calibracao.py   (lê data/qc_pluviometros/entrada_leituras.csv.gz e o banco)
Grava reports/qc_pluviometros/calibracao.json.
"""
import json

import numpy as np
import pandas as pd

from mapi_ai.rain import qc_pluviometros as Q

CORTE = pd.Timestamp("2026-01-01T00:00:00Z").timestamp()
AMOSTRA, SEMENTE = 400, 1


def main():
    obs = pd.read_csv(Q.DATA / "entrada_leituras.csv.gz", dtype={"station_id": str})
    _, est, _ = Q.ler_banco("2026-12-12T00:00:00Z")
    r, e = Q.preparar(obs[obs.fim <= CORTE], est)
    mm, cob = Q.horas(r)
    hc = Q.horas_canonicas(mm, e)
    dist, canon = Q.distancias(e)
    out = {"corte": "2025-12-31", "leituras": len(r)}

    # sobreposição de blocos dentro da mesma série
    out["blocos_sobrepostos"] = int((r.lacuna < 0).sum())

    # ADR 0042: corridas do mesmo valor positivo e o que as vizinhas (10 km) marcaram no período da corrida
    v = r.value.round(4)
    novo = (v != v.groupby(r.sid).shift()) | (r.lacuna.fillna(0) != 0) | (r.sid != r.sid.shift())
    c = r.assign(v=v, corr=novo.cumsum())[v > 0].groupby(["sid", "corr"]).agg(
        n=("v", "size"), v=("v", "first"), ini=("ini", "min"), fim=("fim", "max"), h0=("hora", "min"), h1=("hora", "max")).reset_index()

    def razao(row):
        nb = Q.vizinhas(row.sid, Q.MES_RAIO_KM, dist, canon, hc)
        w = hc.loc[row.h0:row.h1, nb].dropna(axis=1, how="all")
        st = mm.loc[row.h0:row.h1, row.sid].sum()
        return np.nan if w.shape[1] < 2 else float(np.median(w.sum()) / max(st, 1e-9))
    corridas = {}
    for k in [3, 6, 12, 36]:
        sub = c[c.n >= k]
        amostra = sub.sample(min(len(sub), AMOSTRA), random_state=SEMENTE)
        rz = amostra.apply(razao, axis=1).dropna()
        corridas[f">={k}"] = dict(corridas=int(len(sub)), amostra_com_vizinhas=int(len(rz)),
                                  vizinhas_abaixo_de_20pct=round(float((rz < 0.2).mean()), 3))
    out["corridas_valor_repetido"] = corridas
    top = c.nlargest(3, "n")
    out["maiores_corridas"] = [dict(sid=x.sid, leituras=int(x.n), valor=x.v,
                                    de=str(pd.to_datetime(x.ini, unit="s", utc=True)), ate=str(pd.to_datetime(x.fim, unit="s", utc=True)),
                                    estacao_mm=round(float(mm.loc[x.h0:x.h1, x.sid].sum()), 1),
                                    vizinhas_mm=[round(float(t), 1) for t in hc.loc[x.h0:x.h1, Q.vizinhas(x.sid, Q.MES_RAIO_KM, dist, canon, hc)].dropna(axis=1, how="all").sum()])
                               for x in top.itertuples()]

    # ADR 0043: a primeira leitura depois de > 60 min sem dado
    apos = r[r.lacuna > Q.INTERVALO_MAX_MIN]

    def rz_hora(s, h):
        nb = Q.vizinhas(s, Q.PICO_KM, dist, canon, hc)
        n = hc.loc[h, nb].dropna() if nb else pd.Series(dtype=float)
        return np.nan if len(n) < 2 or n.median() < 1 else mm.loc[h, s] / n.median()
    a = apos[apos.value > 0].sample(min(3000, int((apos.value > 0).sum())), random_state=SEMENTE)
    b = r[r.value > 0].sample(3000, random_state=SEMENTE)
    ra = np.array([rz_hora(s, h) for s, h in zip(a.sid, a.hora)]); ra = ra[~np.isnan(ra)]
    rb = np.array([rz_hora(s, h) for s, h in zip(b.sid, b.hora)]); rb = rb[~np.isnan(rb)]
    out["depois_da_lacuna"] = dict(leituras=int(len(apos)), por_fonte=apos.source.value_counts().to_dict(),
                                   fracao_com_chuva=round(float((apos.value > 0).mean()), 3),
                                   fracao_com_chuva_geral=round(float((r.value > 0).mean()), 3),
                                   razao_vizinhas_mediana=round(float(np.median(ra)), 2), n=int(len(ra)),
                                   razao_vizinhas_mediana_geral=round(float(np.median(rb)), 2), n_geral=int(len(rb)))

    # ADR 0044: séries da mesma fonte a menos de 200 m
    pos = e.set_index("sid")
    pares = []
    for i, s1 in enumerate(mm.columns):
        for s2 in mm.columns[i + 1:]:
            if s1.split(":")[0] != s2.split(":")[0] or canon[s1] == canon[s2]:
                continue
            d = Q.distancias(e.loc[e.sid.isin([s1, s2])])[0].loc[s1, canon[s2]]
            if d < 0.2:
                k = mm[s1].notna() & mm[s2].notna()
                pares.append(dict(a=s1, b=s2, metros=round(d * 1000), horas_em_comum=int(k.sum()),
                                  horas_iguais=int((k & (mm[s1].round(2) == mm[s2].round(2))).sum()),
                                  horas_com_chuva_em_comum=int((k & ((mm[s1] > 0) | (mm[s2] > 0))).sum()),
                                  horas_com_chuva_iguais=int((k & ((mm[s1] > 0) | (mm[s2] > 0)) & (mm[s1].round(2) == mm[s2].round(2))).sum())))
    out["pares_a_menos_de_200m"] = pares

    # ADR 0045: limites físicos, quantis e os maiores valores sem apoio de vizinha
    out["limites"] = Q.calibrar(r, e)
    st = mm.stack()
    out["quantis_hora_mm"] = {str(q): round(float(st.quantile(q)), 1) for q in [0.999, 0.9999]}
    taxa = (r.value * 10.0 / np.maximum(r.dur, 10.0))
    sem_apoio = []
    for i in taxa.sort_values(ascending=False).index[:40]:
        x = r.loc[i]
        nb = Q.vizinhas(x.sid, Q.PICO_KM, dist, canon, hc)
        n = hc.loc[x.hora, nb].dropna() if nb else pd.Series(dtype=float)
        if not (n >= Q.LIM_APOIO * mm.loc[x.hora, x.sid]).any():
            sem_apoio.append(dict(sid=x.sid, fim=str(pd.to_datetime(x.fim, unit="s", utc=True)), mm=round(float(x.value), 2),
                                  taxa_10min=round(float(taxa[i]), 2), vizinhas_6km=int(len(n)),
                                  max_vizinha_hora=None if n.empty else round(float(n.max()), 1)))
        if len(sem_apoio) == 5:
            break
    out["maiores_taxas_sem_apoio"] = sem_apoio

    # ADR 0046: horas secas entre vizinhas molhadas e picos isolados (regra existente), por série
    hf = Q.hora_flags(mm, hc, dist, canon)
    out["horas_seca_entre_molhadas"] = int(hf["VIZINHO_INCOERENTE"].values.sum())
    out["horas_pico_isolado"] = int(hf["PICO_ISOLADO"].values.sum())

    # ADR 0047: meses com razão < 0,6 (sozinhos e em sequência) e < 0,5 (UNDERCATCH)
    mensal = Q.checagem_mensal(mm, cob, hc, dist, canon, set(r.sid[r.source == "CEMADEN"]))
    ok = mensal[mensal.n_viz >= Q.MES_MIN_VIZ]
    out["meses"] = dict(com_razao=int(len(ok)), razao_abaixo_de_0_6=int((ok.razao < Q.ENTUP_RAZAO).sum()),
                        razao_abaixo_de_0_5=int((ok.razao < Q.MES_RAZAO_MIN).sum()),
                        em_sequencia_de_2_ou_mais=int(len(Q.entupimento(mensal))))
    p = Q.REPORTS / "calibracao.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
