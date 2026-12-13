"""
Fase 6 do rain_v2: as bases avaliadas por janela, no treino e na calibração. O teste (2026) não é lido.

A climatologia é ajustada no treino; no treino ela é avaliada dentro da amostra (otimista), e isso vai escrito na
saída. A calibração (01/10 a 31/12/2025) é fora da amostra para todas as bases.

Uso: python -m mapi_ai.rain_v2.avaliar_bases   (precisa de data/rain_v2/rotulos_<ponto>.csv.gz; o IFS e os modelos
     entram se os arquivos de scripts/rain_v2_extrair_previsoes.sh existirem)
Saída: reports/rain_v2/bases.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from mapi_ai.rain_v2 import bases as B
from mapi_ai.rain_v2 import config as C
from mapi_ai.rain_v2 import metricas as M

NIVEIS = (0.1, 0.5, 0.9)
# Modelos ao vivo da V42 (application.yml da api, mapi.open-meteo-models.live): ecmwf_ifs, ecmwf_ifs025,
# dwd_icon_global_native e best_match. Lidos do arquivo extraído, não desta lista.


def carregar() -> pd.DataFrame:
    d = pd.read_csv(C.DATA_DIR / f"rotulos_{C.PONTO}.csv.gz")
    d["t"] = pd.to_datetime(d.t, utc=True)
    if not set(d.bloco.unique()) <= set(C.BLOCOS_ABERTOS):
        raise PermissionError("o arquivo de rótulos tem linhas do teste")
    return d


def previsoes(d: pd.DataFrame) -> tuple[dict, dict]:
    clim = B.climatologia_ajustar(d[d.bloco == "treino"])
    prev = {"persistencia": B.persistencia(d), "climatologia": B.climatologia(d, clim), "rain_v3": B.rain_v3(d)}
    notas = {}
    ifs = B.carregar_rodadas(C.IFS_SINGLE_RUN, "ecmwf_ifs", "single_run")
    if ifs is None or ifs.empty:
        notas["ifs"] = f"sem {C.IFS_SINGLE_RUN.relative_to(C.ROOT)}: rodar scripts/rain_v2_extrair_previsoes.sh no mapi-db"
    else:
        prev["ifs"] = B.numerica(d, ifs)
    modelos = sorted(pd.read_csv(C.OM_MODELOS, usecols=["model"]).model.unique()) if C.OM_MODELOS.exists() else []
    if not modelos:
        notas["modelos_v42"] = "sem o arquivo extraído; a V42 só grava rodadas ao vivo desde 11/2026 (fora do treino e da calibração)"
    for m in modelos:
        r = B.carregar_rodadas(C.OM_MODELOS, m, "run")
        r = r[r.issued_before_utc < C.BLOCOS["teste"][0]] if r is not None else r
        if r is None or r.empty:
            notas[f"modelo_{m}"] = "sem rodada publicada no treino nem na calibração"
            continue
        prev[f"modelo_{m}"] = B.numerica(d, r)
    return prev, notas


def _limiar_aviso(base: str) -> float:
    if base == "rain_v3":
        return float(json.loads(C.RAIN_V3_REGRAS.read_text())["L_liga"])
    return 0.5


def metricas_janela(d: pd.DataFrame, p: pd.DataFrame, ref: pd.DataFrame, pers: pd.DataFrame, k: int,
                    base: str) -> dict:
    y = d[f"y_soma_{k}"].to_numpy(float)
    dias = M.dias(d.t)
    Q = np.column_stack([p[f"{B.NQ[a]}_{k}"].to_numpy(float) for a in NIVEIS])
    tem_q = ~np.isnan(Q).all(axis=1)
    out = {"n_com_previsao": int((tem_q & ~np.isnan(y)).sum())}
    if tem_q.any():
        Qs = M.ordenar_quantis(Q) if not np.isnan(Q).any(axis=1)[tem_q].any() else Q
        if not np.isnan(Qs[tem_q]).any():
            perda = M.pinball_medio(y, Qs, NIVEIS)
            Qp = np.column_stack([pers[f"{B.NQ[a]}_{k}"].to_numpy(float) for a in NIVEIS])
            perda_p = M.pinball_medio(y, Qp, NIVEIS)
            out["pinball"] = M.bootstrap_media(perda, dias, C.N_BOOT, C.SEED)
            out["crps"] = M.bootstrap_media(M.crps_quantis(y, Qs, NIVEIS), dias, C.N_BOOT, C.SEED)
            out["ganho_pinball_sobre_persistencia"] = M.bootstrap_ganho(perda_p, perda, dias, C.N_BOOT, C.SEED)
            out["cobertura_p10_p90"] = M.cobertura(y, Qs[:, 0], Qs[:, 2])
            forte = d[f"y_forte_60min_{k}"].to_numpy(float) == 1
            out["cobertura_p10_p90_forte"] = M.cobertura(y[forte], Qs[forte, 0], Qs[forte, 2]) if forte.any() else None
            out["n_forte"] = int(forte.sum())
        q50 = Q[:, 1]
        out["pinball_p50"] = M.bootstrap_media(M.pinball(y, q50, 0.5), dias, C.N_BOOT, C.SEED)
    lim = _limiar_aviso(base)
    out["limiares"] = {}
    for n in C.LIMIARES:
        e = d[f"y_{n}_{k}"].to_numpy(float)
        pr = p[f"p_{n}_{k}"].to_numpy(float)
        ok = ~np.isnan(e) & ~np.isnan(pr)
        if not ok.any():
            continue
        tab = M.contingencia(pr, e, lim)
        out["limiares"][n] = {
            "n": int(ok.sum()), "positivos": int(e[ok].sum()), "prevalencia": float(e[ok].mean()),
            "brier": M.brier(pr, e),
            "bss_contra_climatologia": M.bootstrap_bss(pr, e, ref[f"p_{n}_{k}"].to_numpy(float), dias, C.N_BOOT, C.SEED),
            "limiar_de_aviso": lim, "tabela": tab, **M.escores(tab),
            "confiabilidade": M.confiabilidade(pr, e, C.CONF_BINS),
        }
    return out


def _finito(v: float):
    """-inf (mediana caiu num evento perdido) vira o texto 'evento perdido', para o JSON ficar válido."""
    return "evento perdido" if v == -np.inf else v


def antecedencia_forte(d: pd.DataFrame, p: pd.DataFrame, base: str) -> dict | None:
    """
    Janela 0-1 h. Evento = chuva forte (>= 25,15 mm em 60 min) agrupada a 6 h; T = fim do primeiro período forte
    (t + 1 h da primeira emissão cuja janela 0 é forte). Aviso = p_forte_60min_0 >= limiar, emitido em [T - 60 min, T].
    """
    e = d.y_forte_60min_0.to_numpy(float) == 1
    pr = p.p_forte_60min_0.to_numpy(float)
    if np.isnan(pr).all():
        return None
    T = d.t[e] + pd.Timedelta(hours=1)
    ev = M.eventos(T, C.EVENTO_SEPARACAO)
    if ev.empty:
        return {"eventos": 0}
    aviso = np.nan_to_num(pr, nan=0.0) >= _limiar_aviso(base)
    a = M.antecedencia(d.t, aviso, ev.inicio, pd.Timedelta(hours=1))
    return {"eventos": int(len(a)), "avisados": int(a.antecedencia_min.notna().sum()),
            "antecedencia_mediana_min": _finito(M.antecedencia_mediana(a.antecedencia_min)),
            "por_evento": [{"fim_do_primeiro_periodo_forte": str(r.inicio),
                            "antecedencia_min": None if np.isnan(r.antecedencia_min) else float(r.antecedencia_min)}
                           for r in a.itertuples()]}


def run() -> dict:
    d = carregar()
    prev, notas = previsoes(d)
    out = {"ponto": C.PONTO, "blocos": {b: [str(x) for x in C.BLOCOS[b]] for b in C.BLOCOS_ABERTOS},
           "notas": {**notas,
                     "climatologia_no_treino": "ajustada no próprio treino: no treino é dentro da amostra (otimista)",
                     "persistencia_as_of": "supõe que a leitura da PED de t já tinha chegado em t (o arquivo não tem "
                                           "instante de chegada); favorece a persistência",
                     "rain_v3": "só janela 0-1 h, só emissões de hora cheia, só P50 e FORTE; previsões fora da amostra "
                                "(bloco4 do OOF até 03/07/2024, modelo final depois)",
                     "limiar_de_aviso": "0,5 para as bases de valor único e a climatologia; L_liga do rain_v3 "
                                        "(reports/rain_v3/regras_alerta.json) para o rain_v3"},
           "resultado": {}}
    for bl in C.BLOCOS_ABERTOS:
        m = (d.bloco == bl).to_numpy()
        db = d[m].reset_index(drop=True)
        pb = {n: p[m].reset_index(drop=True) for n, p in prev.items()}
        res = {"linhas": int(m.sum()), "eventos_forte": int(len(M.eventos(db.t[db.y_forte_60min_0 == 1], C.EVENTO_SEPARACAO)))}
        for n, p in pb.items():
            res[n] = {f"janela_{k}": metricas_janela(db, p, pb["climatologia"], pb["persistencia"], k, n) for k in C.JANELAS}
            res[n]["antecedencia_forte_0_1h"] = antecedencia_forte(db, p, n)
        out["resultado"][bl] = res
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.REPORTS_DIR / "bases.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    return out


if __name__ == "__main__":
    r = run()
    for bl, res in r["resultado"].items():
        print(bl, res["linhas"], "eventos FORTE:", res["eventos_forte"])
        for n, v in res.items():
            if not isinstance(v, dict):
                continue
            j0 = v["janela_0"]
            print(f"  {n:14s} pinball={j0.get('pinball', ('-',))[0]} ganho={j0.get('ganho_pinball_sobre_persistencia')}"
                  f" cob={j0.get('cobertura_p10_p90')}")
