"""
Suscetibilidade do lugar com muitos lugares (onda 19, etapa 3; projeto-mapi-api/docs/PRE-REGISTRO-SUSCETIBILIDADE.md,
escrito antes). Com < 60 lugares positivos a etapa é DESCRITIVA (seção 3): AUC de cada descritor do MDT sozinho, positivos
(lugares citados pela CTTU na imprensa) contra comparação (sorteados na malha do OSM), com blocos espaciais de 2 km.

Entradas: data/replicavel/ficha_etapa3.csv (ficha dos lugares) e data/replicavel/ficha_pontos.csv (ficha dos 5 pontos),
copiadas de projeto-mapi-api/docs/terreno/ficha/. Uso: python -m mapi_ai.replicavel.suscetibilidade
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.metrics import roc_auc_score

from mapi_ai.rain import config as RC

DADOS = RC.ROOT / "data" / "replicavel"
OUT = RC.ROOT / "reports" / "suscetibilidade"
BLOCO_M = 2000.0
N_BOOT = 1000
SEED = 42
MIN_POSITIVOS_MODELO = 60
DESCRITORES = {
    "prof_depressao_m": lambda d: d.prof_depressao_m,
    "hand_m": lambda d: d.hand_m,
    "rua_menos_preamar_m": lambda d: d.rua_menos_preamar_m,
    "declividade_pct_50m": lambda d: d.declividade_pct_50m,
    "log_area_5m": lambda d: np.log10(d.area_5m_m2 + 1),
    "log_area_montante_50m": lambda d: np.log10(d.area_montante_50m_m2 + 1),
}


def blocos(d: pd.DataFrame) -> np.ndarray:
    x, y = Transformer.from_crs(4326, 31985, always_xy=True).transform(d.longitude.to_numpy(), d.latitude.to_numpy())
    return (np.floor(np.asarray(x) / BLOCO_M).astype(np.int64) * 100000 + np.floor(np.asarray(y) / BLOCO_M).astype(np.int64))


def auc_sentido(y, x) -> tuple[float, int]:
    a = roc_auc_score(y, x)
    return (a, 1) if a >= 0.5 else (1 - a, -1)


def auc_fora_do_bloco(y, x, b) -> float:
    """Sentido escolhido sem o bloco; o bloco é pontuado com ele; AUC das notas juntas."""
    nota = np.empty(len(x))
    for k in np.unique(b):
        m = b == k
        if len(np.unique(y[~m])) < 2:
            nota[m] = x[m]
            continue
        _, s = auc_sentido(y[~m], x[~m])
        nota[m] = s * x[m]
    return float(roc_auc_score(y, nota))


def ic_bloco(y, x, b, sentido, rng) -> list[float]:
    ub = np.unique(b)
    idx = {k: np.flatnonzero(b == k) for k in ub}
    v = []
    for _ in range(N_BOOT):
        sel = np.concatenate([idx[k] for k in rng.choice(ub, len(ub))])
        if len(np.unique(y[sel])) == 2:
            v.append(roc_auc_score(y[sel], sentido * x[sel]))
    return [round(float(np.quantile(v, 0.025)), 3), round(float(np.quantile(v, 0.975)), 3)]


def percentil(valor, referencia, sentido) -> float | None:
    if valor is None or pd.isna(valor):
        return None
    r = np.sort(sentido * np.asarray(referencia, float))
    return round(float(np.searchsorted(r, sentido * valor, side="right") / len(r)), 4)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    f = pd.read_csv(DADOS / "ficha_etapa3.csv")
    f["y"] = f.slug.str.startswith("POS_").astype(int)
    f["bloco"] = blocos(f)
    n_pos = int(f.y.sum())
    res = {"pre_registro": "projeto-mapi-api/docs/PRE-REGISTRO-SUSCETIBILIDADE.md",
           "entradas": {"ficha_etapa3.csv": sha(DADOS / "ficha_etapa3.csv"), "ficha_pontos.csv": sha(DADOS / "ficha_pontos.csv")},
           "positivos": n_pos, "comparacao": int((f.y == 0).sum()), "blocos": int(f.bloco.nunique()),
           "modo": "DESCRITIVO" if n_pos < MIN_POSITIVOS_MODELO else "MODELO", "descritores": {}}
    for nome, fn in DESCRITORES.items():
        x = fn(f).astype(float)
        ok = x.notna().to_numpy()
        y, xv, b = f.y.to_numpy()[ok], x.to_numpy()[ok], f.bloco.to_numpy()[ok]
        a, s = auc_sentido(y, xv)
        res["descritores"][nome] = {
            "n": int(ok.sum()), "positivos": int(y.sum()), "auc": round(a, 3), "sentido": s,
            "ic95_bloco": ic_bloco(y, xv, b, s, rng), "auc_fora_do_bloco": round(auc_fora_do_bloco(y, xv, b), 3),
            "mediana_positivos": round(float(np.median(xv[y == 1])), 3),
            "mediana_comparacao": round(float(np.median(xv[y == 0])), 3)}
    venc = max(res["descritores"], key=lambda k: res["descritores"][k]["auc_fora_do_bloco"])
    v = res["descritores"][venc]
    valido = v["ic95_bloco"][0] > 0.5
    res["vencedor"] = {"descritor": venc, "sentido": v["sentido"], "auc_fora_do_bloco": v["auc_fora_do_bloco"],
                       "ic95_bloco": v["ic95_bloco"], "usado_na_etapa4": bool(valido)}
    comp = DESCRITORES[venc](f[f.y == 0]).dropna().to_numpy(float)
    pts = pd.read_csv(DADOS / "ficha_pontos.csv")
    res["suscetibilidade_pontos"] = {
        r.slug: (percentil(DESCRITORES[venc](pd.DataFrame([r])).iloc[0], comp, v["sentido"]) if valido else 0.5)
        for r in pts.itertuples()}
    res["referencia_percentil"] = {"descritor": venc, "sentido": v["sentido"],
                                   "valores_comparacao": [round(float(c), 4) for c in np.sort(comp)]}
    _figura(f, res)
    (OUT / "suscetibilidade.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def _figura(f, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 3, figsize=(11, 6))
    for ax, (nome, fn) in zip(axs.ravel(), DESCRITORES.items()):
        x = fn(f)
        ax.hist([x[f.y == 0].dropna(), x[f.y == 1].dropna()], bins=20, density=True,
                label=["comparação (OSM)", "citados (CTTU)"], color=["#9ca3af", "#b91c1c"])
        d = res["descritores"][nome]
        ax.set_title(f"{nome}\nAUC fora do bloco {d['auc_fora_do_bloco']:.2f}".replace(".", ","), fontsize=9)
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "descritores.png", dpi=110)


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ("positivos", "comparacao", "blocos", "modo", "vencedor", "suscetibilidade_pontos")},
                     ensure_ascii=False, indent=1))
    for k, v in r["descritores"].items():
        print(k, v)
