"""
Acumulado da modelagem da galeria: janelas móveis, eventos, controle de alarme falso e contexto de cada alagamento.

Método: projeto-mapi-api/docs/estudos/planilha-modelagem/METODO-ACUMULADO.md (commitado antes de rodar).
Lê o mapi_db só com SELECT (transação READ ONLY), pelo mesmo `extrair()` da planilha. Grava em
projeto-mapi-api/docs/extratos/planilha-modelagem/acumulado/.

Uso:  .venv/bin/python scripts/planilha_acumulado.py           # roda tudo e grava SHA256SUMS.txt
      .venv/bin/python scripts/planilha_acumulado.py --so-sha  # só refaz o SHA256SUMS.txt (depois do RESULTADOS.md)

DADOS DA REDE OBSERVACIONAL DO CEMADEN/MCTIC.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import planilha_modelagem as PL  # noqa: E402
from mapi_ai import acumulado as AC  # noqa: E402
from mapi_ai import planilha_modelagem as PM  # noqa: E402

SAIDA = PL.API / "docs" / "extratos" / "planilha-modelagem" / "acumulado"
CITACAO = PL.CITACAO
JANELAS = (1, 3, 6, 12, 24, 48, 72)
NS = (3, 6, 12)
N_CENTRAL = 6
VERSOES_DIA = ("calendario", "operacional")
CONTROLE = (dt.date(2023, 1, 1), dt.date(2024, 6, 30))
XS = (10, 20, 30, 40, 50)
YS = (30, 50, 75, 100, 150)
HORA_PERIODO = {"manhã": 9, "tarde": 15, "madrugada": 3}
BOMBAS_PENDENTE = "[pendente: pedido 12 à EMLURB]"
BOMBAS_SEM_ESTACAO = ("[pendente: sem estação de bombeamento no cadastro do MAPi (docs/extratos/bombas-comportas.md); "
                      "o pedido 12 é só da Av. Recife]")
BOMBAS_CASO = {("AV_RECIFE_IBURA", "2022-07-11"):
               "pane nas 3 bombas (catálogo do Ibura: citada pela imprensa; fonte primária não aberta)"}
PONTOS_COM_BOMBA = ("AV_RECIFE_IBURA", "AGAMENON_DERBY")


def gravar(df: pd.DataFrame, nome: str) -> Path:
    SAIDA.mkdir(parents=True, exist_ok=True)
    p = SAIDA / nome
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["citacao"] = CITACAO
    txt = df.to_csv(index=False, lineterminator="\n", float_format="%.4f")
    if nome.endswith(".gz"):
        with open(p, "wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
            gz.write(txt.encode("utf-8"))
    else:
        p.write_text(txt, encoding="utf-8")
    return p


def sha256sums():
    linhas = []
    for p in sorted(SAIDA.iterdir()):
        if p.name != "SHA256SUMS.txt" and p.is_file():
            linhas.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
    (SAIDA / "SHA256SUMS.txt").write_text("\n".join(linhas) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------------------
def serie_do_ponto(slug, viz, bl):
    """Passos de 10 min da série principal (mais próxima, QC OK/INFO) e as horas do período."""
    v = viz[viz.slug == slug][["canonical_id", "km"]]
    b = bl.merge(v, on="canonical_id")
    b = b.assign(aceito=b.nivel.isin(PL.NIVEIS_OK))
    passos = PM.compor_passos(b[["canonical_id", "km", "ts", "minutos", "mm", "aceito"]], "MAIS_PROXIMA")
    passos = passos[(passos.index > PL.INICIO) & (passos.index <= PL.FIM)]
    fins = pd.date_range(PL.INICIO + pd.Timedelta("1h"), PL.FIM, freq="h")
    h = AC.horas_de_passos(passos.mm, fins)
    return passos, h


def janelas_hora(h):
    jan, frac = {}, {}
    for L in (*JANELAS, 120, 168):
        jan[L], frac[L] = AC.janela(h, L)
    return jan, frac


def eventos_do_ponto(slug, h):
    mm = np.where(h.n == 6, h.mm, np.nan)
    linhas, cum = [], {}
    for n in NS:
        e = AC.eventos(mm, n)
        cum[n] = AC.acumulado_em_curso(mm, e, n)
        e = e.copy()
        e["inicio_utc"] = h.index[e.i_ini.astype(int)] - pd.Timedelta("1h")
        e["fim_utc"] = h.index[e.i_fim.astype(int)]
        e["duracao_h"] = e.i_fim - e.i_ini + 1
        ultimo = len(h) - 1
        e["toca_borda"] = (e.i_ini == 0) | (ultimo - e.i_fim < n)
        e.insert(0, "N_h_secas", n)
        e.insert(0, "ponto", slug)
        e["evento_id"] = [f"{slug}-N{n}-{t:%Y%m%dT%H}" for t in e.inicio_utc]
        linhas.append(e)
        cum[(n, "ev")] = e
    ev = pd.concat(linhas, ignore_index=True)
    return mm, ev, cum


def dias_do_ponto(slug, h, jan, cum, versao):
    fins = h.index
    d = AC.dia_de(fins, versao)
    df = pd.DataFrame({"d": d, "n": h.n.to_numpy(), "i": np.arange(len(h))})
    g = df.groupby("d", sort=True)
    linhas = []
    for dia, gg in g:
        if len(gg) != 24:          # dia incompleto na borda da série
            continue
        i0, i1 = int(gg.i.iloc[0]), int(gg.i.iloc[-1])
        frac = gg.n.sum() / 144.0
        ok = frac >= AC.VALIDADE - 1e-12
        r = {"ponto": slug, "versao": versao, "dia_local": dia,
             "inicio_utc": fins[i0] - pd.Timedelta("1h"), "fim_utc": fins[i1], "frac_valida_dia": frac}
        for L in (3, 6, 12):
            r[f"max{L}h_mm"] = float(np.nanmax(jan[L].iloc[i0:i1 + 1].to_numpy())) if ok and jan[L].iloc[i0:i1 + 1].notna().any() else np.nan
        for L in (24, 48, 72):
            r[f"acum{L}h_mm"] = jan[L].iat[i1]
            r[f"frac_valida_acum{L}h"] = cum["frac"][L].iat[i1]
        for nome, L in (("ant3d_mm", 72), ("ant5d_mm", 120), ("ant7d_mm", 168)):
            r[nome] = jan[L].iat[i0 - 1] if i0 > 0 else np.nan
            r[f"frac_valida_{nome[:5]}"] = cum["frac"][L].iat[i0 - 1] if i0 > 0 else np.nan
        for n in NS:
            r[f"evento_N{n}_mm"] = float(cum[n][i0:i1 + 1].max()) if ok else np.nan
        linhas.append(r)
    return pd.DataFrame(linhas)


# ----------------------------------------------------------------------------------------------------------------------
def alagamentos(ckan):
    """As 53 linhas da aba 7 (mesma ordem): CKAN a 2 km (2021–2024) e o catálogo do Ibura."""
    c = ckan[ckan.m <= 2000].copy()
    c["dia_local"] = pd.to_datetime(c.dia).dt.date
    c = c[(pd.to_datetime(c.dia).dt.year >= 2021) & (pd.to_datetime(c.dia).dt.year <= 2024)]
    ev = [{"ponto": s, "dia_local": d, "origem": "CKAN_2km", "confiabilidade": "", "periodo": "", "local": ""}
          for s, d in sorted(set(zip(c.slug, c.dia_local)))]
    cat = PL.catalogo_ibura()
    ev += [{"ponto": "AV_RECIFE_IBURA", "dia_local": pd.Timestamp(r.data_local).date(), "origem": "CATALOGO_IBURA",
            "confiabilidade": r.confiabilidade, "periodo": r.periodo, "local": r.local} for _, r in cat.iterrows()]
    ev = pd.DataFrame(ev)
    horas, trefs = [], []
    for _, r in ev.iterrows():
        hh = next((v for k, v in HORA_PERIODO.items() if r.periodo.lower().startswith(k)), None)
        horas.append(hh)
        base = pd.Timestamp(r.dia_local).tz_localize(AC.TZ)
        trefs.append((base + pd.Timedelta(hours=hh)).tz_convert("UTC") if hh is not None else pd.NaT)
    ev["hora_ref_local"] = [f"{x:02d}:00" if x is not None else "" for x in horas]
    ev["t_ref_utc"] = pd.to_datetime(pd.Series(trefs, dtype="datetime64[ns, UTC]"))
    ev["tem_hora"] = ev.t_ref_utc.notna()
    fim_dia = [(pd.Timestamp(d).tz_localize(AC.TZ) + pd.Timedelta("1D")).tz_convert("UTC") for d in ev.dia_local]
    ev["t_ref_ou_fim_dia_utc"] = ev.t_ref_utc.where(ev.tem_hora, pd.Series(fim_dia, index=ev.index))
    ev["dia_operacional"] = [AC.dia_de(pd.DatetimeIndex([t]), "operacional")[0] if pd.notna(t) else d
                             for t, d in zip(ev.t_ref_utc, ev.dia_local)]
    ev["dia_operacional_semhora_d-1"] = [o if th else d - dt.timedelta(days=1)
                                        for o, th, d in zip(ev.dia_operacional, ev.tem_hora, ev.dia_local)]
    return ev


def evento_da_referencia(ev_n: pd.DataFrame, mm: np.ndarray, fins: pd.DatetimeIndex, t_ref):
    """Evento que contém t_ref ou o último que terminou antes. Devolve dict (vazio se não houver)."""
    antes = ev_n[ev_n.inicio_utc < t_ref]
    if antes.empty:
        return {}
    e = antes.iloc[-1]
    i_ref = int(np.searchsorted(fins.as_unit("ns").asi8, t_ref.value, side="right")) - 1   # última hora com fim <= t_ref
    a, b = int(e.i_ini), int(e.i_fim)
    acum = float(np.nansum(mm[a:min(b, i_ref) + 1])) if i_ref >= a else 0.0
    continua = e.fim_utc > t_ref
    aberto = continua or (t_ref - e.fim_utc) < pd.Timedelta(hours=int(e.N_h_secas))
    return {"evento_aberto_na_ref": bool(aberto), "evento_id": e.evento_id, "evento_inicio_utc": e.inicio_utc, "evento_fim_utc": e.fim_utc,
            "acum_evento_ate_ref_mm": acum, "horas_desde_inicio": (t_ref - e.inicio_utc) / pd.Timedelta("1h"),
            "horas_desde_fim": np.nan if continua else (t_ref - e.fim_utc) / pd.Timedelta("1h"),
            "total_evento_mm": e.total_mm, "evento_continua_depois": bool(continua),
            "horas_invalidas_evento": int(e.horas_invalidas)}


def max60_do_dia(passos, dia):
    grade = pd.date_range(PL.INICIO + pd.Timedelta("10min"), PL.FIM, freq="10min")
    m60 = passos.mm.reindex(grade).rolling(6, min_periods=6).sum()
    d = AC.dia_de(grade, "calendario")
    s = m60[d == dia].dropna()
    return s.idxmax() if len(s) else pd.NaT


# ----------------------------------------------------------------------------------------------------------------------
def controle(dias: pd.DataFrame, ev: pd.DataFrame, slug: str) -> list[dict]:
    linhas = []
    versoes = {"calendario": ("calendario", "dia_local"), "operacional": ("operacional", "dia_operacional"),
               "operacional_semhora_d-1": ("operacional", "dia_operacional_semhora_d-1")}
    for nome, (vdia, col) in versoes.items():
        d = dias[(dias.versao == vdia) & (dias.dia_local >= CONTROLE[0]) & (dias.dia_local <= CONTROLE[1])]
        d = d.sort_values("dia_local").reset_index(drop=True)
        alag_dias = set(ev.loc[ev.ponto == slug, col])
        alagou = d.dia_local.isin(alag_dias).to_numpy()
        m = {"R3": d.max3h_mm.to_numpy(), "R6": d.max6h_mm.to_numpy(), "EV": d[f"evento_N{N_CENTRAL}_mm"].to_numpy(),
             "A48": d.acum48h_mm.to_numpy()}

        def linha(regra, alerta, valido, x=np.nan, y=np.nan, z=np.nan, obs=""):
            c = AC.contar(alerta[valido], alagou[valido])
            return {"ponto": slug, "versao": nome, "regra": regra, "X_mm": x, "Y_mm": y, "Z_mm": z,
                    "dias_validos": int(valido.sum()), "alagamentos": int(alagou[valido].sum()),
                    "alagamentos_sem_valor": int((alagou & ~valido).sum()), **c, "obs": obs}

        def ge(v, t):
            return np.nan_to_num(v, nan=-np.inf) >= t

        for x in XS:
            for r in ("R3", "R6"):
                linhas.append(linha(r, ge(m[r], x), ~np.isnan(m[r]), x=x))
        for y in YS:
            linhas.append(linha("EV", ge(m["EV"], y), ~np.isnan(m["EV"]), y=y))
            linhas.append(linha("A48", ge(m["A48"], y), ~np.isnan(m["A48"]), z=y))
        for x in XS:
            for y in YS:
                v = ~np.isnan(m["R6"]) & ~np.isnan(m["EV"])
                linhas.append(linha("R6|EV", ge(m["R6"], x) | ge(m["EV"], y), v, x=x, y=y))
                v = ~np.isnan(m["R6"]) & ~np.isnan(m["A48"])
                linhas.append(linha("R6|A48", ge(m["R6"], x) | ge(m["A48"], y), v, x=x, z=y))
        # pareado: mesmo número de alertas que R6 >= X, nos dias válidos para as duas métricas
        for x in XS:
            for alvo, col_lim in (("EV", "Y_mm"), ("A48", "Z_mm")):
                v = ~np.isnan(m["R6"]) & ~np.isnan(m[alvo])
                base = linha("R6", ge(m["R6"], x), v, x=x)
                k = base["alertas"]
                lim = AC.limiar_pareado(m[alvo][v], k)
                par = linha(f"{alvo}_pareado_R6", ge(m[alvo], lim), v, x=x,
                            **({"y": lim} if alvo == "EV" else {"z": lim}))
                sep_pod = not AC.sobrepoe((base["POD_ic95_inf"], base["POD_ic95_sup"]),
                                          (par["POD_ic95_inf"], par["POD_ic95_sup"]))
                sep_far = not AC.sobrepoe((base["FAR_ic95_inf"], base["FAR_ic95_sup"]),
                                          (par["FAR_ic95_inf"], par["FAR_ic95_sup"]))
                base["regra"] = f"R6_base_do_pareamento_{alvo}"
                base["obs"] = "R6 nos mesmos dias válidos do pareamento"
                par["obs"] = (f"limiar = {k}º maior valor; R6 POD {base['POD']:.2f} × {par['POD']:.2f}, FAR "
                              f"{base['FAR']:.2f} × {par['FAR']:.2f}; faixas de 95% "
                              + ("se separam" if (sep_pod or sep_far) else "se sobrepõem: não dá para separar"))
                par["separa_do_R6"] = bool(sep_pod or sep_far)
                base["separa_do_R6"] = np.nan
                linhas += [base, par]
    return linhas


# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-sha", action="store_true")
    args = ap.parse_args()
    if args.so_sha:
        sha256sums()
        return
    x = PL.extrair()
    bl = x["blocos"]
    bl["nivel"] = PL.niveis_qc(bl)
    ev = alagamentos(x["ckan"])
    mare = x["mare"].drop_duplicates("ts").sort_values("ts")
    te = pd.DatetimeIndex(mare.ts)
    he = mare.h.to_numpy()
    alto = np.zeros(len(he), bool)
    alto[1:-1] = (he[1:-1] > he[:-2]) & (he[1:-1] > he[2:])
    pt, ph = te[alto], he[alto]
    pre_dia = pd.Series(ph, index=AC.dia_de(pt + pd.Timedelta("1ns"), "calendario")).groupby(level=0).max()

    jan_out, ev_out, dias_out, ctrl, ev_alag, ctx = [], [], [], [], [], []
    for slug in x["pontos"].slug:
        passos, h = serie_do_ponto(slug, x["vizinhas"], bl)
        jan, frac = janelas_hora(h)
        t = pd.DataFrame({"ponto": slug, "t_fim_utc": h.index})
        for L in JANELAS:
            t[f"soma_{L}h_mm"] = jan[L].to_numpy()
        for L in JANELAS:
            t[f"frac_valida_{L}h"] = frac[L].to_numpy()
        jan_out.append(t)
        mm, eventos, cum = eventos_do_ponto(slug, h)
        cum["frac"] = frac
        ev_out.append(eventos)
        dias = pd.concat([dias_do_ponto(slug, h, jan, cum, v) for v in VERSOES_DIA], ignore_index=True)
        # A.3 e marcação de validação nas linhas de alagamento
        e_p = ev[ev.ponto == slug]
        for c in ("validacao_alagamento", "validacao_t_ref_utc"):
            dias[c] = ""
        for L in (3, 6, 12, 24, 48):
            dias[f"validacao_ate_ref_{L}h_mm"] = np.nan
        for _, r in e_p.iterrows():
            for v, col in (("calendario", "dia_local"), ("operacional", "dia_operacional")):
                k = dias.index[(dias.versao == v) & (dias.dia_local == r[col])]
                if len(k) == 0:
                    continue
                k = k[0]
                dias.at[k, "validacao_alagamento"] = "+".join(filter(None, [dias.at[k, "validacao_alagamento"],
                                                                            r.origem]))
                if r.tem_hora:
                    dias.at[k, "validacao_t_ref_utc"] = r.t_ref_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
                    i = h.index.get_indexer([r.t_ref_utc])[0]
                    for L in (3, 6, 12, 24, 48):
                        dias.at[k, f"validacao_ate_ref_{L}h_mm"] = jan[L].iat[i] if i >= 0 else np.nan
        dias_out.append(dias)
        if slug != "JABOATAO_CENTRO":
            ctrl += controle(dias, ev, slug)
        # B.3, B.4 e D
        cal = dias[dias.versao == "calendario"].set_index("dia_local")
        op = dias[dias.versao == "operacional"].set_index("dia_local")
        for j, r in e_p.iterrows():
            tref = r.t_ref_ou_fim_dia_utc
            na_serie = PL.INICIO < tref <= PL.FIM
            for n in NS:
                e = evento_da_referencia(cum[(n, "ev")], mm, h.index, tref) if na_serie else {}
                ev_alag.append({"ordem": j, "ponto": slug, "dia_local": r.dia_local, "origem": r.origem,
                                "periodo": r.periodo, "hora_ref_local": r.hora_ref_local,
                                "referencia_utc": tref, "referencia": "hora do período" if r.tem_hora else "fim do dia local",
                                "N_h_secas": n, **e,
                                **{k: cal[k].get(r.dia_local, np.nan) for k in ("ant3d_mm", "ant5d_mm", "ant7d_mm")},
                                "fora_da_serie": not na_serie})
            e6 = evento_da_referencia(cum[(N_CENTRAL, "ev")], mm, h.index, tref) if na_serie else {}
            linha = {"ordem": j, "ponto": slug, "dia_local": r.dia_local, "origem": r.origem,
                     "confiabilidade": r.confiabilidade, "periodo": r.periodo, "local": r.local,
                     "fora_periodo_ckan": r.origem == "CATALOGO_IBURA" and r.dia_local.year not in (2023, 2024),
                     "fonte_manual": (f"catálogo do Ibura (docs/estudos/ibura-v0/CATALOGO-EVENTOS-IBURA.md): "
                                      f"{r.confiabilidade}") if r.origem == "CATALOGO_IBURA" and r.dia_local.year not in (2023, 2024) else "",
                     "hora_ref_local": r.hora_ref_local, "t_ref_utc": r.t_ref_utc, "fora_da_serie": not na_serie}
            for pre, tab, dia in (("cal", cal, r.dia_local), ("op", op, r.dia_operacional)):
                linha[f"{pre}_dia"] = dia
                for k in ("max3h_mm", "max6h_mm", "max12h_mm", "acum24h_mm", "acum48h_mm", "acum72h_mm",
                          "evento_N6_mm"):
                    linha[f"{pre}_{k}"] = tab[k].get(dia, np.nan)
            i = h.index.get_indexer([r.t_ref_utc])[0] if r.tem_hora else -1
            for L in (3, 6, 12, 24, 48):
                linha[f"ate_ref_{L}h_mm"] = jan[L].iat[i] if i >= 0 else np.nan
            linha.update({"evento_N6_acum_ate_ref_mm": e6.get("acum_evento_ate_ref_mm", np.nan),
                          "evento_N6_horas_desde_inicio": e6.get("horas_desde_inicio", np.nan),
                          "evento_N6_total_mm": e6.get("total_evento_mm", np.nan),
                          "ref_do_evento": "hora do período" if r.tem_hora else "fim do dia local"})
            for k in ("ant3d_mm", "ant5d_mm", "ant7d_mm"):
                linha[k] = cal[k].get(r.dia_local, np.nan)
            # maré
            linha["preamar_max_dia_nr_m"] = pre_dia.get(r.dia_local, np.nan)
            if r.tem_hora:
                tr, ref = r.t_ref_utc, "hora do período"
            else:
                tr, ref = (max60_do_dia(passos, r.dia_local) if na_serie else pd.NaT), "fim da maior soma de 60 min do dia"
            dist = np.abs((pt - tr).total_seconds()) if pd.notna(tr) and len(pt) else np.array([np.inf])
            if dist.min() <= 12 * 3600:
                k = int(np.argmin(dist))
                linha.update({"preamar_proxima_utc": pt[k], "preamar_proxima_nr_m": ph[k], "referencia_preamar": ref})
            else:
                linha.update({"preamar_proxima_utc": pd.NaT, "preamar_proxima_nr_m": np.nan,
                              "referencia_preamar": "[pendente: fora da série de chuva ou sem preamar na tábua a até 12 h]"})
            linha["bombas"] = BOMBAS_CASO.get((slug, str(r.dia_local)),
                                              BOMBAS_PENDENTE if slug in PONTOS_COM_BOMBA else BOMBAS_SEM_ESTACAO)
            ctx.append(linha)

    gravar(pd.concat(jan_out, ignore_index=True), "janelas_por_hora.csv.gz")
    gravar(pd.concat(dias_out, ignore_index=True), "acumulado_por_dia.csv")
    eventos = pd.concat(ev_out, ignore_index=True)
    eventos = eventos[["ponto", "N_h_secas", "evento_id", "inicio_utc", "fim_utc", "duracao_h", "total_mm", "max1h_mm",
                       "max6h_mm", "horas_moderada", "horas_forte", "horas_invalidas", "toca_borda"]]
    gravar(eventos, "eventos.csv")
    gravar(pd.DataFrame(ev_alag).sort_values(["ordem", "N_h_secas"]).drop(columns="ordem"), "eventos_dos_alagamentos.csv")
    gravar(pd.DataFrame(ctrl), "controle_limiares.csv")
    gravar(pd.DataFrame(ctx).sort_values("ordem").drop(columns="ordem"), "contexto_alagamentos.csv")
    sha256sums()
    print({"commits": {"api": PL.commit(PL.API), "ia": PL.commit(PL.ROOT)}, "saida": str(SAIDA)})


if __name__ == "__main__":
    main()
