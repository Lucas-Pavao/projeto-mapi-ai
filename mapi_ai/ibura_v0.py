"""
"Ibura v0": índice chuva × maré com a maré prevista à frente (onda 18). Pré-registro escrito antes:
projeto-mapi-api/docs/PRE-REGISTRO-IBURA-V0.md. Ajuste e diagnóstico dentro da amostra de calibração, não validação.

Unidade ponto-dia, 01/09/2021 a 25/06/2024, série MAIS_PROXIMA (ADR 0037). Positivo = registro da Defesa Civil a até 2 km.
Uso: python -m mapi_ai.ibura_v0
"""
from __future__ import annotations

import csv
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mapi_ai import calibracao as CB
from mapi_ai import fatores_5anos as F5
from mapi_ai import indice as IX
from mapi_ai.rain import config as RC

OUT = RC.ROOT / "reports" / "ibura_v0"
SERIE = RC.ROOT / "data" / "chuva_ponto" / "MAIS_PROXIMA"
SLUGS = IX.SLUGS
IBURA = "AV_RECIFE_IBURA"
N_BOOT = 1000
REGRA_MM = 25.0
MARE_SO_MARE_M = 1.86       # 24/04/2026, notícia (não conferida); seção 5 do pré-registro
SECO_MM = 5.0
FEATS_A = ["chuva_6h_mm", "mare_max_prox_6h_m", "chuva_72h_mm"]
FEATS_REF = ["chuva_6h_mm", "max_30min_mm", "mare_nr_m"]
PASSO = {"chuva_6h_mm": 10.0, "chuva_72h_mm": 10.0, "mare_max_prox_6h_m": 0.5, "max_30min_mm": 10.0, "mare_nr_m": 0.5}


def dataset() -> tuple[pd.DataFrame, dict]:
    occ = pd.read_csv(CB.OCC)
    occ["day"] = pd.to_datetime(occ.occurred_from, utc=True).dt.tz_convert("America/Recife").dt.date
    pts = {r["slug"]: (float(r["latitude"]), float(r["longitude"])) for r in csv.DictReader(open(CB.PONTOS_CSV, encoding="utf-8"))}
    rows, so_mare = [], {}
    ini = pd.Timestamp(CB.INICIO, tz="America/Recife").tz_convert("UTC")
    fim = (pd.Timestamp(CB.FIM, tz="America/Recife") + pd.Timedelta(days=1)).tz_convert("UTC")
    for slug in SLUGS:
        lat, lon = pts[slug]
        pos = {d for d, a, b in zip(occ.day, occ.geocoded_lat, occ.geocoded_lon) if CB.km(lat, lon, a, b) <= CB.RAIO_KM}
        s = pd.read_csv(SERIE / f"serie10min_{slug}.csv.gz", parse_dates=["slot_end_utc"])
        s = s[(s.slot_end_utc > ini - pd.Timedelta(hours=78)) & (s.slot_end_utc <= fim + pd.Timedelta(hours=6))]
        s = s.set_index("slot_end_utc").asfreq("10min").reset_index()   # lacuna vira NaN, sem deslocar janelas
        mm = s.mm
        r6 = mm.rolling(36, min_periods=36).sum()
        r30 = mm.rolling(3, min_periods=3).sum()
        r72 = mm.rolling(432, min_periods=432).sum()
        mare, _ = F5.tide_10min(pd.DatetimeIndex(s.slot_end_utc))
        mare = pd.Series(mare)
        # maior maré em (t, t + 6 h]: janela para trás de 36 passos lida 36 passos à frente
        mare_fwd = mare.rolling(36, min_periods=36).max().shift(-36)
        day = (s.slot_end_utc - pd.Timedelta(minutes=10)).dt.tz_convert("America/Recife").dt.date
        df = pd.DataFrame({"day": day, "mm": mm, "r6": r6, "r30": r30, "r72": r72, "mare": mare, "mare_fwd": mare_fwd})
        df = df[(df.day >= CB.INICIO) & (df.day <= CB.FIM)]
        n_dias, n_so_mare = 0, 0
        for d, g in df.groupby("day"):
            if len(g) != 144 or g.mm.isna().any() or g.r6.isna().any():
                continue
            i = g.r6.idxmax()
            if np.isnan(g.r72.loc[i]) or np.isnan(g.mare_fwd.loc[i]) or np.isnan(g.mare.loc[i]):
                continue
            n_dias += 1
            seco = float(g.r6.max()) < SECO_MM
            if seco and float(g.mare.max()) >= MARE_SO_MARE_M:
                n_so_mare += 1
            rows.append({"slug": slug, "day": d, "chuva_6h_mm": float(g.r6.max()), "max_30min_mm": float(g.r30.max()),
                         "mare_nr_m": float(g.mare.loc[i]), "mare_max_prox_6h_m": float(g.mare_fwd.loc[i]),
                         "chuva_72h_mm": float(g.r72.loc[i]), "y": int(d in pos)})
        so_mare[slug] = {"dias_calculaveis": n_dias, "dias_secos_com_preamar_ge_limiar": n_so_mare,
                         "por_ano": round(n_so_mare / max(1, n_dias) * 365.25, 1)}
    return pd.DataFrame(rows), so_mare


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def com_interacao(d: pd.DataFrame) -> pd.DataFrame:
    x = d[FEATS_A].copy()
    x["chuva6h_x_mare"] = d.chuva_6h_mm * d.mare_max_prox_6h_m
    return x


def oof(X, y, groups) -> np.ndarray:
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        p[te] = logit().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
    return p


def clim_oof(y, groups) -> np.ndarray:
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups):
        p[te] = y[tr].mean()
    return p


def _boot_idx(groups, rng):
    ud = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ud}
    for _ in range(N_BOOT):
        yield np.concatenate([idx[g] for g in rng.choice(ud, len(ud))])


def metricas(score, y, groups, rng, p_brier, p_clim) -> dict:
    bs, bc = brier_score_loss(y, p_brier), brier_score_loss(y, p_clim)
    out = {"auc": float(roc_auc_score(y, score)), "pr_auc": float(average_precision_score(y, score)),
           "brier": float(bs), "bss": float(1 - bs / bc)}
    b = {k: [] for k in out}
    for sel in _boot_idx(groups, rng):
        if y[sel].min() == y[sel].max():
            continue
        b["auc"].append(roc_auc_score(y[sel], score[sel]))
        b["pr_auc"].append(average_precision_score(y[sel], score[sel]))
        b["brier"].append(brier_score_loss(y[sel], p_brier[sel]))
        b["bss"].append(1 - brier_score_loss(y[sel], p_brier[sel]) / brier_score_loss(y[sel], p_clim[sel]))
    res = {k: round(v, 4) for k, v in out.items()}
    for k, v in b.items():
        res[f"{k}_ic95"] = [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]
    return res


def dif_pr_auc(a, b, y, groups, rng) -> dict:
    v = []
    for sel in _boot_idx(groups, rng):
        if y[sel].min() == y[sel].max():
            continue
        v.append(average_precision_score(y[sel], a[sel]) - average_precision_score(y[sel], b[sel]))
    return {"dif": round(float(average_precision_score(y, a) - average_precision_score(y, b)), 4),
            "ic95": [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]}


def operacao(score, y, n, anos_total, mask_ibura, anos_ibura) -> dict:
    flag = np.zeros(len(y), bool)
    flag[np.argsort(-score, kind="stable")[:n]] = True
    tp = int((flag & (y == 1)).sum())
    ti = int((flag & (y == 1) & mask_ibura).sum())
    return {"marcados": int(n), "acertos": tp, "pod": round(tp / max(1, int(y.sum())), 3),
            "falsos_por_ponto_ano": round(float((flag & (y == 0)).sum()) / anos_total, 2),
            "ibura": {"acertos": ti, "positivos": int((y[mask_ibura]).sum()),
                      "falsos_por_ano": round(float((flag & (y == 0) & mask_ibura).sum()) / anos_ibura, 2)}}


def razoes(X, y, groups, rng, feats) -> dict:
    lg = logit().fit(X, y)
    beta = lg.named_steps["logisticregression"].coef_[0] / lg.named_steps["standardscaler"].scale_
    boots = []
    for sel in _boot_idx(groups, rng):
        if y[sel].min() == y[sel].max():
            continue
        m = logit().fit(X.iloc[sel], y[sel])
        boots.append(m.named_steps["logisticregression"].coef_[0] / m.named_steps["standardscaler"].scale_)
    boots = np.array(boots)
    out = {}
    for i, f in enumerate(feats):
        if f not in PASSO:
            continue
        p = PASSO[f]
        out[f] = {"por": p, "razao": round(float(np.exp(beta[i] * p)), 3),
                  "ic95": [round(float(np.exp(np.quantile(boots[:, i] * p, 0.025))), 3),
                           round(float(np.exp(np.quantile(boots[:, i] * p, 0.975))), 3)]}
    return out


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RC.SEED)
    d, so_mare = dataset()
    y, groups = d.y.to_numpy(), d.day.astype(str).to_numpy()
    anos_total = d.groupby("slug").day.nunique().sum() / 365.25
    mask_ib = (d.slug == IBURA).to_numpy()
    anos_ib = d[mask_ib].day.nunique() / 365.25
    regra = (d.chuva_6h_mm >= REGRA_MM).to_numpy()
    n_regra = int(regra.sum())
    p_clim = clim_oof(y, groups)
    XA, XB, XR = d[FEATS_A], com_interacao(d), d[FEATS_REF]
    p = {"v0_A": oof(XA, y, groups), "v0_B": oof(XB, y, groups), "ref_adr0031_serie_nova": oof(XR, y, groups)}
    res = {"pre_registro": "projeto-mapi-api/docs/PRE-REGISTRO-IBURA-V0.md", "serie": "MAIS_PROXIMA",
           "natureza": "ajuste dentro da amostra de calibração; não é validação", "on_screen": False,
           "dados": {"ponto_dias": int(len(d)), "positivos": int(y.sum()), "dias": int(d.day.nunique()),
                     "positivos_por_ponto": d.groupby("slug").y.sum().astype(int).to_dict(),
                     "ponto_anos": round(float(anos_total), 2), "anos_ibura": round(float(anos_ib), 2),
                     "positivos_chuva6h_min_mm": round(float(d[d.y == 1].chuva_6h_mm.min()), 1)},
           "fora_da_dobra": {}}
    tp = int((regra & (y == 1)).sum())
    res["fora_da_dobra"]["regra_6h_ge_25mm"] = {
        **metricas(d.chuva_6h_mm.to_numpy(), y, groups, rng, regra.astype(float), p_clim),
        "operacao": {"marcados": n_regra, "acertos": tp, "pod": round(tp / max(1, int(y.sum())), 3),
                     "falsos_por_ponto_ano": round(float((regra & (y == 0)).sum()) / anos_total, 2),
                     "ibura": {"acertos": int((regra & (y == 1) & mask_ib).sum()), "positivos": int(y[mask_ib].sum()),
                               "falsos_por_ano": round(float((regra & (y == 0) & mask_ib).sum()) / anos_ib, 2)}}}
    for nome, pp in p.items():
        res["fora_da_dobra"][nome] = {**metricas(pp, y, groups, rng, pp, p_clim),
                                      "operacao": operacao(pp, y, n_regra, anos_total, mask_ib, anos_ib),
                                      "confiabilidade": IX.confiabilidade(pp, y)}
    res["dif_pr_auc_v0A_menos_regra"] = dif_pr_auc(p["v0_A"], d.chuva_6h_mm.to_numpy(), y, groups, rng)
    res["so_ibura_fora_da_dobra"] = {
        nome: {"auc": round(float(roc_auc_score(y[mask_ib], s[mask_ib])), 4),
               "pr_auc": round(float(average_precision_score(y[mask_ib], s[mask_ib])), 4)}
        for nome, s in {"regra_6h_ge_25mm": d.chuva_6h_mm.to_numpy(), **p}.items()}
    res["razao_de_chances_v0_A"] = razoes(XA, y, groups, rng, FEATS_A)
    res["razao_de_chances_ref"] = razoes(XR, y, groups, rng, FEATS_REF)
    ic = res["razao_de_chances_v0_A"]["mare_max_prox_6h_m"]["ic95"]
    dif = res["dif_pr_auc_v0A_menos_regra"]["ic95"]
    res["leitura_pre_registrada"] = {"mare_tem_efeito": bool(ic[0] > 1), "v0_melhora_a_regra": bool(dif[0] > 0)}
    res["ramo_mare_bombas_descritivo"] = {"limiar_m": MARE_SO_MARE_M, "seco_chuva6h_lt_mm": SECO_MM, "por_ponto": so_mare,
                                          "aviso": "exposição de um alerta só de maré; sem rótulo para dizer se acerta"}
    res["curva"] = _curva(XA, y, d)
    _figuras(res)
    (OUT / "ibura_v0.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    return res


def _curva(XA, y, d) -> dict:
    m = logit().fit(XA, y)
    r72 = float(d.chuva_72h_mm.median())
    xs = np.arange(0, 161, 5.0)
    out = {"chuva_72h_mm_fixa": round(r72, 1), "chuva_6h_mm": xs.tolist()}
    for mare in (1.0, 1.5, 2.0):
        X = pd.DataFrame({"chuva_6h_mm": xs, "mare_max_prox_6h_m": mare, "chuva_72h_mm": np.maximum(r72, xs)})
        out[f"mare_{mare:.1f}"] = [round(float(v), 4) for v in m.predict_proba(X[FEATS_A])[:, 1]]
    return out


def _figuras(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = res["curva"]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for k, cor in (("mare_1.0", "#0d9488"), ("mare_1.5", "#d97706"), ("mare_2.0", "#b91c1c")):
        ax.plot(c["chuva_6h_mm"], c[k], label=f"maré máx. nas próximas 6 h = {k[5:]} m", color=cor)
    ax.axvline(REGRA_MM, color="k", lw=0.8, ls="--")
    ax.set_xlabel("chuva medida em 6 h (mm)")
    ax.set_ylabel("P(registro da Defesa Civil no dia)")
    ax.set_title("v0-A, ajuste dentro da amostra (não validado)\nmaré: razão 0,70 por 0,5 m, IC95 0,28–2,07 (sem efeito)", fontsize=8)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "curva_chuva_mare.png", dpi=120)
    fig, ax = plt.subplots(figsize=(4.2, 4))
    for nome in ("v0_A", "v0_B"):
        cf = [b for b in res["fora_da_dobra"][nome]["confiabilidade"] if b["n"] > 0]
        ax.plot([b["prevista"] for b in cf], [b["observada"] for b in cf], marker="o", label=nome)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("probabilidade prevista (fora da dobra)")
    ax.set_ylabel("fração observada")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "confiabilidade.png", dpi=110)


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ("dados", "leitura_pre_registrada", "dif_pr_auc_v0A_menos_regra",
                                        "so_ibura_fora_da_dobra", "razao_de_chances_v0_A")}, indent=1, ensure_ascii=False))
