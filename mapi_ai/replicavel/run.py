"""
Etapas 4 e 5 da onda 19: dataset ponto-dia, modelo conjunto e o teste de deixar um ponto de fora.
Pré-registro: projeto-mapi-api/docs/PRE-REGISTRO-MODELO-REPLICAVEL.md. Uso: python -m mapi_ai.replicavel.run
Saídas: reports/replicavel/{RELATORIO.md (escrito à mão a partir do json), replicavel.json, dataset_replicavel.csv},
models/replicavel/{coeficientes.json, metadata.json}.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta as Beta
from sklearn.metrics import average_precision_score

from mapi_ai import calibracao as CB
from mapi_ai import fatores_5anos as F5
from mapi_ai.rain import config as RC
from mapi_ai.replicavel import gatilho as G
from mapi_ai.replicavel.modelo import ENTRADAS, Hierarquico, matriz

SERIE = RC.ROOT / "data" / "chuva_ponto" / "MAIS_PROXIMA"
DADOS = RC.ROOT / "data" / "replicavel"
OUT = RC.ROOT / "reports" / "replicavel"
MOD = RC.ROOT / "models" / "replicavel"
SLUGS = ("AV_RECIFE_IBURA", "MASCARENHAS_IMBIRIBEIRA", "AGAMENON_DERBY", "CIN_UFPE", "JABOATAO_CENTRO")
COM_ROTULO = SLUGS[:4]
DELTA_NR, SAIDA_MIN = 0.821, -2.0
REGRA_MM, R60_MM = 25.0, 25.15
N_BOOT, SEED = 1000, 42
TAUS = (1.0, 0.5, 2.0)


def ocorrencias():
    occ = pd.read_csv(CB.OCC)
    occ["dia"] = pd.to_datetime(occ.occurred_from, utc=True).dt.tz_convert("America/Recife").dt.date
    pts = {r["slug"]: (float(r["latitude"]), float(r["longitude"])) for r in csv.DictReader(open(CB.PONTOS_CSV, encoding="utf-8"))}
    perto = {s: {i for i, (a, b) in enumerate(zip(occ.geocoded_lat, occ.geocoded_lon)) if CB.km(la, lo, a, b) <= CB.RAIO_KM}
             for s, (la, lo) in pts.items()}
    return occ, perto


def dataset() -> pd.DataFrame:
    occ, perto = ocorrencias()
    ficha = pd.read_csv(DADOS / "ficha_pontos.csv").set_index("slug")
    susc = json.load(open(RC.ROOT / "reports" / "suscetibilidade" / "suscetibilidade.json"))["suscetibilidade_pontos"]
    linhas = []
    for slug in SLUGS:
        s = pd.read_csv(SERIE / f"serie10min_{slug}.csv.gz", parse_dates=["slot_end_utc"])
        ini = pd.Timestamp(CB.INICIO, tz="America/Recife").tz_convert("UTC") - pd.Timedelta(hours=78)
        fim = (pd.Timestamp(CB.FIM, tz="America/Recife") + pd.Timedelta(days=1)).tz_convert("UTC") + pd.Timedelta(hours=6)
        s = s[(s.slot_end_utc > ini) & (s.slot_end_utc <= fim)][["slot_end_utc", "mm"]]
        d = G.por_dia(s)
        d = d[(d.dia >= CB.INICIO) & (d.dia <= CB.FIM)]
        idx = s.set_index("slot_end_utc").asfreq("10min").index
        mare, _ = F5.tide_10min(idx)
        fwd = pd.Series(mare, index=idx).rolling(36, min_periods=36).max().shift(-36)
        cota = float(ficha.loc[slug, "cota_rua_m"])
        for r in d.itertuples():
            m = fwd.get(r.t_estrela)
            if m is None or pd.isna(m):
                continue
            ids = sorted(i for i in perto[slug] if occ.dia.iloc[i] == r.dia)
            linhas.append({"slug": slug, "dia": r.dia, "chuva_6h_mm": r.chuva_6h_mm, "chuva_1h_max_mm": r.chuva_1h_max_mm,
                           "chuva_3h_max_mm": r.chuva_3h_max_mm, "chuva_24h_mm": r.chuva_24h_mm,
                           "pico_30min_mm": r.pico_30min_mm, "pico_60min_mm": r.pico_60min_mm,
                           "mare_max_prox_6h_nr_m": round(float(m), 3), "cota_rua_m": cota,
                           "saida_m": round(max(SAIDA_MIN, float(m) - (cota + DELTA_NR)), 3),
                           "suscetibilidade": susc[slug], "y": int(bool(ids)), "ocorrencias": " ".join(map(str, ids)),
                           "regra_6h": int(r.chuva_6h_mm >= REGRA_MM), "r60": int(r.pico_60min_mm >= R60_MM)})
    return pd.DataFrame(linhas)


def rotulo_sem(d: pd.DataFrame, fora: str, perto: dict) -> np.ndarray:
    """Rótulo de treino sem as ocorrências a <= 2 km do ponto de fora (decisão 1 do ponto A)."""
    tira = perto[fora]
    return np.array([int(any(int(i) not in tira for i in str(o).split())) if str(o) not in ("", "nan") else 0
                     for o in d.ocorrencias])


def cp(k, n):
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else Beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else Beta.ppf(0.975, k + 1, n - k)
    return [round(float(lo), 3), round(float(hi), 3)]


def contagem(flag, y, meses) -> dict:
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
    pod = tp / (tp + fn) if tp + fn else None
    pofd = fp / (fp + tn) if fp + tn else None
    return {"acertos": tp, "falsos": fp, "perdidos": fn, "pod": None if pod is None else round(pod, 3), "pod_ic95": cp(tp, tp + fn),
            "far": round(fp / (tp + fp), 3) if tp + fp else None, "far_ic95": cp(fp, tp + fp),
            "csi": round(tp / (tp + fp + fn), 3) if tp + fp + fn else None,
            "peirce": None if pod is None or pofd is None else round(pod - pofd, 3),
            "falsos_por_ponto_mes": round(fp / meses, 3)}


def peirce(flag, y):
    if y.sum() == 0 or (y == 0).sum() == 0:
        return np.nan
    return flag[y == 1].mean() - flag[y == 0].mean()


def lopo(d: pd.DataFrame, perto: dict, tau: float, rng) -> dict:
    X = matriz(d.chuva_6h_mm, d.suscetibilidade, d.saida_m)
    out = {}
    for fora in SLUGS:
        tr, te = (d.slug != fora).to_numpy(), (d.slug == fora).to_numpy()
        ytr = rotulo_sem(d[tr], fora, perto)
        m = Hierarquico(tau).fit(X[tr], ytr, d.slug.to_numpy()[tr])
        ptr = m.predict(X[tr], d.slug.to_numpy()[tr])
        frac = d.regra_6h.to_numpy()[tr].mean()
        thr = float(np.quantile(ptr, 1 - frac))
        p = m.predict_novo(X[te])
        flag = p >= thr
        y = d.y.to_numpy()[te]
        meses = d[te].dia.nunique() / 30.44
        bl = {"regra_6h": d.regra_6h.to_numpy()[te].astype(bool), "r60": d.r60.to_numpy()[te].astype(bool),
              "nunca": np.zeros(te.sum(), bool)}
        r = {"limiar": round(thr, 4), "ponto_dias": int(te.sum()), "positivos": int(y.sum()), "meses": round(meses, 1),
             "modelo": contagem(flag, y, meses), "coef_treino": m.coeficientes(),
             "pr_auc": round(float(average_precision_score(y, p)), 3) if y.sum() else None,
             "linhas_de_base": {k: contagem(v, y, meses) for k, v in bl.items()}}
        if y.sum():
            dias = d[te].dia.to_numpy()
            ud = np.unique(dias)
            idx = {k: np.flatnonzero(dias == k) for k in ud}
            dif = []
            for _ in range(N_BOOT):
                sel = np.concatenate([idx[k] for k in rng.choice(ud, len(ud))])
                v = peirce(flag[sel], y[sel]) - peirce(bl["regra_6h"][sel], y[sel])
                if not np.isnan(v):
                    dif.append(v)
            r["dif_peirce_vs_regra"] = {"dif": round(float(peirce(flag, y) - peirce(bl["regra_6h"], y)), 3),
                                        "ic95": [round(float(np.quantile(dif, q)), 3) for q in (0.025, 0.975)]}
        out[fora] = r
    return out


def ebm_lopo(d, perto) -> dict:
    from interpret.glassbox import ExplainableBoostingClassifier
    X = pd.DataFrame({"chuva_6h_mm": d.chuva_6h_mm, "suscetibilidade": d.suscetibilidade, "saida_m": d.saida_m})
    out = {}
    for fora in SLUGS:
        tr, te = (d.slug != fora).to_numpy(), (d.slug == fora).to_numpy()
        e = ExplainableBoostingClassifier(interactions=1, random_state=SEED).fit(X[tr], rotulo_sem(d[tr], fora, perto))
        ptr = e.predict_proba(X[tr])[:, 1]
        thr = float(np.quantile(ptr, 1 - d.regra_6h.to_numpy()[tr].mean()))
        p = e.predict_proba(X[te])[:, 1]
        y = d.y.to_numpy()[te]
        out[fora] = {**contagem(p >= thr, y, d[te].dia.nunique() / 30.44),
                     "pr_auc": round(float(average_precision_score(y, p)), 3) if y.sum() else None}
    return out


def criterio(r: dict) -> dict:
    por = {}
    for s in COM_ROTULO:
        x = r[s]
        ok_p = "dif_peirce_vs_regra" in x and x["dif_peirce_vs_regra"]["ic95"][1] >= 0
        fr = x["linhas_de_base"]["regra_6h"]["falsos_por_ponto_mes"]
        ok_f = x["modelo"]["falsos_por_ponto_mes"] <= 1.5 * fr
        por[s] = {"peirce_nao_abaixo": bool(ok_p), "falsos_ate_1_5x": bool(ok_f), "passa": bool(ok_p and ok_f)}
    j = r["JABOATAO_CENTRO"]
    jf = j["modelo"]["falsos_por_ponto_mes"] <= 1.5 * j["linhas_de_base"]["regra_6h"]["falsos_por_ponto_mes"]
    n = sum(v["passa"] for v in por.values())
    return {"por_ponto": por, "jaboatao_falsos_ate_1_5x": bool(jf), "pontos_com_rotulo_que_passam": n,
            "passou": bool(n >= 3 and jf)}


def commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=RC.ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "desconhecido"


def run() -> dict:
    for p in (OUT, MOD):
        p.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    d = dataset()
    d.to_csv(OUT / "dataset_replicavel.csv", index=False, lineterminator="\n")
    sha = hashlib.sha256((OUT / "dataset_replicavel.csv").read_bytes()).hexdigest()
    _, perto = ocorrencias()
    res = {"pre_registro": "projeto-mapi-api/docs/PRE-REGISTRO-MODELO-REPLICAVEL.md", "dataset_sha256": sha,
           "ponto_dias": int(len(d)), "positivos": int(d.y.sum()), "positivos_por_ponto": d.groupby("slug").y.sum().astype(int).to_dict(),
           "suscetibilidade_pontos": d.groupby("slug").suscetibilidade.first().to_dict(),
           "saida_media_por_ponto": d.groupby("slug").saida_m.mean().round(3).to_dict(), "lopo": {}}
    for tau in TAUS:
        res["lopo"][f"tau_{tau:g}"] = lopo(d, perto, tau, rng)
    res["criterio"] = criterio(res["lopo"]["tau_1"])
    res["criterio_sensibilidade"] = {k: criterio(v)["passou"] for k, v in res["lopo"].items()}
    res["ebm_lopo"] = ebm_lopo(d, perto)
    m = Hierarquico(1.0).fit(matriz(d.chuva_6h_mm, d.suscetibilidade, d.saida_m), d.y.to_numpy(), d.slug.to_numpy())
    res["modelo_final"] = m.coeficientes()
    meta = {"model_version": "replicavel_v0", "training_data": "REAL_LABEL_DEFESA_CIVIL", "dataset_sha256": sha,
            "entradas": list(ENTRADAS), "commit": commit(), "seed": SEED, "tau": 1.0,
            "periodo": [str(CB.INICIO), str(CB.FIM)], "python": sys.version.split()[0],
            "limiar_nota": "limiar de operação = quantil que marca a fração da regra de 6 h no treino",
            "limiar_final": float(np.quantile(m.predict(matriz(d.chuva_6h_mm, d.suscetibilidade, d.saida_m), d.slug.to_numpy()),
                                              1 - d.regra_6h.mean())),
            "criterio_passou": res["criterio"]["passou"]}
    json.dump(m.coeficientes(), open(MOD / "coeficientes.json", "w"), indent=1)
    json.dump(meta, open(MOD / "metadata.json", "w"), indent=1)
    (OUT / "replicavel.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ("ponto_dias", "positivos", "positivos_por_ponto", "suscetibilidade_pontos",
                                        "criterio", "criterio_sensibilidade", "modelo_final")}, indent=1, ensure_ascii=False))
