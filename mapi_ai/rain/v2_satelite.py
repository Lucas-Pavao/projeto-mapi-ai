"""
rain_v2, só para comparação (onda 16, Fase 6.2; ADR 0033): o rain_v1 mais as entradas do satélite sobre o mar.
Regras fixadas antes de rodar em projeto-mapi-api/docs/PRE-REGISTRO-RAIN-V2-SATELITE.md (commit 01add65 da api).
Não vai para o ar: o RRQPE legado foi aposentado pela NOAA em 02/11/2026.

Uso: python -m mapi_ai.rain.v2_satelite [treinar|avaliar|explicar|conferir|criterios|tudo]
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta

from mapi_ai.rain import config as C
from mapi_ai.rain import dataset as D
from mapi_ai.rain import evaluate as EV
from mapi_ai.rain import explain as EX
from mapi_ai.rain import features as F
from mapi_ai.rain import models as M
from mapi_ai.satelite import entradas as E

MODELS_V2 = list(C.MODELS) + ["gb_rede_sat", "gb_rede_om_sat"]
SAT_MODELS = ("gb_rede_sat", "gb_rede_om_sat")
MODELS_DIR = C.ROOT / "models" / "v4" / "rain_v2"
REPORTS_DIR = C.ROOT / "reports" / "v4" / "rain_v2"
PRED = C.DATA_DIR / "predictions_v2.pkl.gz"
CAIXAS = C.ROOT / "data" / "satelite" / "rrqpe_caixas.csv.gz"
CRITERIO_B_MIN_EVENTOS = 3
CRITERIO_B_FALSOS_MAX = 2.0


def make(name):
    if name == "gb_rede_sat":
        return M.GB(name, F.BASE_FEATURES + E.SAT_FEATURES)
    if name == "gb_rede_om_sat":
        return M.GB(name, F.ALL_FEATURES + E.SAT_FEATURES)
    return M.make(name)


def dataset() -> pd.DataFrame:
    """Dataset do rain_v1 sem mudança, com as entradas do satélite (iguais para os 5 pontos) coladas pelo instante t."""
    df = D.load()
    sat = E.entradas_satelite(E.carregar_caixas(CAIXAS), pd.DatetimeIndex(df.t.unique()))
    out = df.merge(sat, left_on="t", right_index=True, how="left", validate="many_to_one")
    assert len(out) == len(df) and (out.t.to_numpy() == df.t.to_numpy()).all()       # mesma ordem: o iloc[::3] não muda
    return out


def treinar():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = dataset()
    train = df[df.part == "train"].iloc[::C.TRAIN_STEP]
    held = df[df.part.isin(["valid", "test"])]
    preds = {}
    for name in MODELS_V2:
        m = make(name).fit(train)
        joblib.dump(m, MODELS_DIR / f"{name}.joblib", compress=3)
        preds[name] = m.predict(held)
        print(name, "ok", flush=True)
    keep = ["slug", "t", "part", "raining", "p_10", "p_60"] + [c for c in held if c[:2] in ("y_", "ev") or c[:5] == "peak_"]
    pd.to_pickle({"rows": held[keep], "pred": preds}, PRED)
    sat_ausente = {p: float(df.loc[df.part == p, "sat_C1_frac"].isna().mean()) for p in ("train", "valid", "test")}
    info = {"train_rows": len(train), "train_from": str(train.t.min()), "train_to": str(train.t.max()),
            "fracao_sem_satelite_C1": sat_ausente,
            "best_iteration": {n: {f"{k}_{h}h": int(m.best_iteration)
                                   for (k, h), m in joblib.load(MODELS_DIR / f"{n}.joblib").models.items()}
                               for n in ("gb_rede", "gb_rede_om") + SAT_MODELS}}
    (MODELS_DIR / "train_info.json").write_text(json.dumps(info, indent=2))
    return info


def avaliar():
    return EV.run(models=MODELS_V2, pred_path=PRED, reports_dir=REPORTS_DIR)


def clopper_pearson(k: int, n: int, a: float = 0.05) -> list[float]:
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return [lo, hi]


def criterios() -> dict:
    """Critérios A e B do pré-registro, lidos de evaluation.json."""
    ev = json.loads((REPORTS_DIR / "evaluation.json").read_text())
    out = {"A": {}, "B": {}}
    for h in C.HORIZONS:
        H = ev["horizons"][f"{h}h"]
        out["A"][f"{h}h"] = {"escolhido": H["escolhido"], "satelite_ajuda": H["escolhido"] in SAT_MODELS}
        linha = {}
        for m in ("gb_rede_om", "gb_rede_om_sat"):
            e = H["teste"][m]["FORTE"]["eventos"]
            n = e["eventos"]
            k = int(round(e["avisados_antes_do_inicio_da_chuva_pct"] * n / 100))
            linha[m] = {"eventos": n, "avisados": e["detectados"], "avisados_antes_da_chuva": k,
                        "avisados_antes_da_chuva_ic95": clopper_pearson(k, n),
                        "avisados_ic95": clopper_pearson(e["detectados"], n),
                        "falsos_por_evento": e["falsos_por_evento"],
                        "antecedencia_mediana_min": e["antecedencia_mediana_min"],
                        "antecedencia_ic95": e["antecedencia_ic95"],
                        "ainda_nao_chove": H["teste"][m]["FORTE"]["ainda_nao_chove"]}
        s, b = linha["gb_rede_om_sat"], linha["gb_rede_om"]
        linha["satelite_ajuda"] = bool(s["avisados_antes_da_chuva"] >= CRITERIO_B_MIN_EVENTOS
                                       and s["falsos_por_evento"] <= CRITERIO_B_FALSOS_MAX * b["falsos_por_evento"])
        out["B"][f"{h}h"] = linha
    out["A_passa"] = any(v["satelite_ajuda"] for v in out["A"].values())
    out["B_passa"] = any(v["satelite_ajuda"] for v in out["B"].values())
    (REPORTS_DIR / "criterios.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out


def _grupo(f):
    return "satelite" if f in E.SAT_FEATURES else EX.group(f)


def explicar(n: int = 20000) -> dict:
    """TreeSHAP como no rain_v1 (validação, 20 mil linhas, semente 42), para o gb_rede_om_sat em todos os horizontes."""
    df = dataset()
    v = df[df.part == "valid"].sample(n, random_state=C.SEED)
    m = joblib.load(MODELS_DIR / "gb_rede_om_sat.joblib")
    out = {"modelo": "gb_rede_om_sat", "amostra": f"validação, {n} linhas, semente {C.SEED}",
           "metodo": "contribuições de árvore do XGBoost (pred_contribs), média do módulo", "horizons": {}}
    for h in C.HORIZONS:
        res = {}
        for regime, mask in (("todas", np.ones(len(v), bool)), ("ainda_nao_chove", ~v.raining.to_numpy())):
            X = v.loc[mask, m.features]
            cq = EX.contribs(m.models[("q", h)], X)
            q80 = cq[:, 1, :].mean(axis=0) if cq.ndim == 3 else cq.mean(axis=0)
            cf = EX.contribs(m.models[("FORTE", h)], X).mean(axis=0)
            r = {}
            for label, vals in (("quantil_80_mm", q80), ("prob_FORTE_logit", cf)):
                s = pd.Series(vals, index=m.features)
                g = s.groupby([_grupo(f) for f in m.features]).sum()
                r[label] = {"por_grupo_pct": (100 * g / g.sum()).round(1).to_dict(),
                            "satelite_top": s[E.SAT_FEATURES].sort_values(ascending=False).head(4).round(4).to_dict()}
            res[regime] = r
        out["horizons"][f"{h}h"] = res
    (REPORTS_DIR / "shap_satelite.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out


def conferir() -> dict:
    """GOES-16 x GOES-19 nos mesmos meses do ano e fração ausente por ano (não escolhe nada)."""
    c = E.carregar_caixas(CAIXAS)
    t = pd.to_datetime(c.t_varredura, utc=True)
    c["mes"], c["ano"] = t.dt.month, t.dt.year
    por_mes = (c.groupby(["mes", "satelite"]).agg(imagens=("C1_frac_gt1", "size"),
                                                  frac_media=("C1_frac_gt1", "mean"),
                                                  com_chuva_pct=("C1_frac_gt1", lambda s: 100 * (s > 0).mean()),
                                                  ausente_pct=("C1_frac_gt1", lambda s: 100 * s.isna().mean()))
               .round(4).reset_index())
    esperado = c.groupby("ano").t_varredura.size()
    por_ano = pd.DataFrame({"imagens": esperado,
                            "C1_ausente_pct": c.groupby("ano").C1_frac_gt1.apply(lambda s: 100 * s.isna().mean()).round(2)})
    out = {"por_mes_e_satelite": por_mes.to_dict(orient="records"), "por_ano": por_ano.reset_index().to_dict(orient="records"),
           "imagens": int(len(c)), "primeira": str(t.min()), "ultima": str(t.max())}
    (REPORTS_DIR / "conferencia_satelite.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    passo = sys.argv[1] if len(sys.argv) > 1 else "tudo"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if passo in ("treinar", "tudo"):
        print(json.dumps(treinar(), indent=1))
    if passo in ("avaliar", "tudo"):
        avaliar()
    if passo in ("criterios", "avaliar", "tudo"):
        print(json.dumps(criterios(), indent=1, ensure_ascii=False))
    if passo in ("explicar", "tudo"):
        o = explicar()
        for h, r in o["horizons"].items():
            print(h, {k: r[k]["quantil_80_mm"]["por_grupo_pct"].get("satelite") for k in r},
                  {k: r[k]["prob_FORTE_logit"]["por_grupo_pct"].get("satelite") for k in r})
    if passo in ("conferir", "tudo"):
        print(json.dumps(conferir()["por_ano"], indent=1))
