"""
Treino do rain_v2 (fase 8), pelo pré-registro aprovado: projeto-mapi-api/docs/PRE-REGISTRO-RAIN-V2.md (api f94f81f).

- Um LightGBM por janela e por saída: três quantis (P10, P50, P90) e um classificador por limiar.
- Calibração isotônica nas previsões fora do bloco: o treino é cortado em 4 blocos contíguos, com folga de 4 h. Cada
  bloco é previsto por um modelo ajustado nos outros três.
- O modelo final é ajustado no treino inteiro. Os quantis são ordenados depois da predição.
- Hiperparâmetros fixos (LGB abaixo), sem busca. Semente 42. Treino com uma emissão a cada 30 min.
- Limiar de aviso: o de maior CSI nas previsões fora do bloco, já calibradas.
- O teste não é lido aqui.

Uso: python -m mapi_ai.rain_v2.treino   (precisa de data/rain_v2/ifs_single_run.csv.gz; sem ele, recusa)
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess

import joblib
import numpy as np
import pandas as pd

from mapi_ai.rain import features as F
from mapi_ai.rain_v2 import bases as B
from mapi_ai.rain_v2 import config as C
from mapi_ai.rain_v2 import metricas as M
from mapi_ai.rain_v2 import rotulos as R

MODELS_DIR = C.ROOT / "models" / "rain_v2"
LGB = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, random_state=C.SEED, n_jobs=8, verbose=-1)
K_BLOCOS = 4
PASSO_TREINO = 3                                   # 1 emissão a cada 30 min
IFS_QUEBRA = pd.Timestamp("2024-11-12T00:00:00Z")  # antes: hindcast do 49r1 (V57)
BASE = [f for f in F.BASE_FEATURES]


def entradas(d: pd.DataFrame, ifs: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Entradas por janela, todas como estavam em t (seção 2 do pré-registro)."""
    pts = pd.read_csv(C.POINTS).set_index("slug")
    lat, lon = float(pts.loc[C.PONTO, "latitude"]), float(pts.loc[C.PONTO, "longitude"])
    leit = R.carregar_leituras()
    leit = leit[(leit.ts > d.t.min() - F.LOOKBACK) & (leit.ts <= d.t.max())]
    est = pd.read_csv(C.STATIONS, dtype={"station_id": str})
    x = F.features_at(leit[["station_id", "ts", "mm"]], est, lat, lon, d.t, metodo=C.METODO)[BASE].reset_index(drop=True)
    out = {}
    for k in C.JANELAS:
        s, idade = B.janela_numerica(d.t, ifs, k)
        xk = x.copy()
        xk["ifs_soma"] = s
        xk["ifs_idade_h"] = idade
        xk["ifs_disponivel"] = (~np.isnan(s)).astype(float)
        xk["ifs_hindcast"] = (d.t.reset_index(drop=True) < IFS_QUEBRA).astype(float)
        out[k] = xk
    return out


def _lgb(objetivo: str, alpha: float | None = None):
    import lightgbm as lgb
    if objetivo == "quantil":
        return lgb.LGBMRegressor(objective="quantile", alpha=alpha, **LGB)
    return lgb.LGBMClassifier(objective="binary", **LGB)


def blocos(t: pd.Series) -> np.ndarray:
    """Bloco (0 a 3) de cada emissão, contíguo no tempo; -1 na folga de 4 h antes de cada corte."""
    t = pd.to_datetime(t, utc=True).reset_index(drop=True)
    cortes = pd.date_range(t.min(), t.max(), periods=K_BLOCOS + 1)
    b = np.searchsorted(cortes[1:-1].to_numpy(), t.to_numpy(), side="right")
    for c in cortes[1:-1]:
        b[((t > c - C.HORIZONTE) & (t <= c)).to_numpy()] = -1
    return b


def _ajustar_prever(X, y, X_prev, objetivo, alpha=None):
    ok = ~np.isnan(y)
    if objetivo == "binario" and len(np.unique(y[ok])) < 2:
        return np.full(len(X_prev), float(np.nanmean(y[ok])) if ok.any() else np.nan), None
    m = _lgb(objetivo, alpha).fit(X[ok], y[ok])
    p = m.predict(X_prev) if objetivo == "quantil" else m.predict_proba(X_prev)[:, 1]
    return p, m


def limiar_csi(p, e) -> float:
    p, e = np.asarray(p, float), np.asarray(e, float)
    ok = ~np.isnan(p) & ~np.isnan(e)
    cand = np.unique(np.quantile(p[ok], np.linspace(0.5, 0.9999, 400))) if ok.any() else np.array([0.5])
    csi = [M.escores(M.contingencia(p, e, c))["csi"] for c in cand]
    csi = np.nan_to_num(np.array(csi), nan=-1)
    return float(cand[int(np.argmax(csi))])


def treinar(d: pd.DataFrame, X: dict) -> dict:
    from sklearn.isotonic import IsotonicRegression
    if set(d.bloco.unique()) != {"treino"}:
        raise ValueError("o treino recebe só linhas do treino")
    b = blocos(d.t)
    sub = np.zeros(len(d), bool); sub[::PASSO_TREINO] = True
    modelos, oof = {}, {}
    for k in C.JANELAS:
        Xk = X[k].to_numpy(float)
        alvos = {f"q{int(a * 100)}": ("quantil", a, d[f"y_soma_{k}"].to_numpy(float)) for a in C.QUANTIS}
        alvos.update({f"p_{n}": ("binario", None, d[f"y_{n}_{k}"].to_numpy(float)) for n in C.LIMIARES})
        for nome, (obj, a, y) in alvos.items():
            o = np.full(len(d), np.nan)
            for j in range(K_BLOCOS):
                fit = sub & (b != j) & (b >= 0)
                prev = b == j
                o[prev], _ = _ajustar_prever(Xk[fit], y[fit], Xk[prev], obj, a)
            _, final = _ajustar_prever(Xk[sub], y[sub], Xk[:1], obj, a)
            modelos[(k, nome)] = final
            oof[(k, nome)] = o
        for n in C.LIMIARES:
            e, p = d[f"y_{n}_{k}"].to_numpy(float), oof[(k, f"p_{n}")]
            ok = ~np.isnan(e) & ~np.isnan(p)
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p[ok], e[ok]) if ok.any() else None
            modelos[(k, f"iso_{n}")] = iso
            pc = np.where(np.isnan(p), np.nan, iso.predict(np.nan_to_num(p)) if iso is not None else p)
            oof[(k, f"pc_{n}")] = pc
            modelos[(k, f"limiar_{n}")] = limiar_csi(pc, e)
    return {"modelos": modelos, "oof": oof, "blocos": b}


def prever(art: dict, X: dict) -> pd.DataFrame:
    out = {}
    for k in C.JANELAS:
        Xk = X[k].to_numpy(float)
        Q = np.column_stack([art["modelos"][(k, f"q{int(a * 100)}")].predict(Xk) for a in C.QUANTIS])
        Q = M.ordenar_quantis(np.clip(Q, 0, None))
        for i, a in enumerate(C.QUANTIS):
            out[f"q{int(a * 100)}_{k}"] = Q[:, i]
        for n in C.LIMIARES:
            m, iso = art["modelos"][(k, f"p_{n}")], art["modelos"][(k, f"iso_{n}")]
            p = m.predict_proba(Xk)[:, 1] if m is not None else np.zeros(len(Xk))
            out[f"p_{n}_{k}"] = iso.predict(p) if iso is not None else p
    return pd.DataFrame(out)


def sha256(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    import lightgbm
    import sklearn
    if not C.IFS_SINGLE_RUN.exists():
        raise SystemExit(f"falta {C.IFS_SINGLE_RUN}: rode scripts/rain_v2_extrair_previsoes.sh no mapi-db")
    rot = C.DATA_DIR / f"rotulos_{C.PONTO}.csv.gz"
    todos = pd.read_csv(rot)
    todos["t"] = pd.to_datetime(todos.t, utc=True)
    d = todos[todos.bloco == "treino"].reset_index(drop=True)
    conf = todos[todos.bloco == "calibracao"].reset_index(drop=True)   # out–dez/2025: só conferência (decisão de 13/12)
    ifs = B.carregar_rodadas(C.IFS_SINGLE_RUN, "ecmwf_ifs", "single_run")
    X = entradas(d, ifs)
    art = treinar(d, X)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"modelos": art["modelos"]}, MODELS_DIR / "rain_v2.joblib")
    oof = pd.DataFrame({f"{n}_{k}": v for (k, n), v in art["oof"].items()})
    oof.insert(0, "t", d.t.dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    oof["bloco_oof"] = art["blocos"]
    oof.to_csv(MODELS_DIR / "oof_treino.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    # previsões para a avaliação: treino = fora do bloco (calibradas, quantis ordenados); conferência = modelo final
    cols = {}
    for k in C.JANELAS:
        Q = np.column_stack([art["oof"][(k, f"q{int(a * 100)}")] for a in C.QUANTIS])
        Q = np.where(np.isnan(Q).any(axis=1, keepdims=True), np.nan, M.ordenar_quantis(np.clip(np.nan_to_num(Q), 0, None)))
        for i, a in enumerate(C.QUANTIS):
            cols[f"q{int(a * 100)}_{k}"] = Q[:, i]
        for n in C.LIMIARES:
            cols[f"p_{n}_{k}"] = art["oof"][(k, f"pc_{n}")]
    p_tr = pd.DataFrame(cols)
    p_tr.insert(0, "t", d.t)
    p_cf = prever(art, entradas(conf, ifs))
    p_cf.insert(0, "t", conf.t)
    prev = pd.concat([p_tr, p_cf], ignore_index=True)
    prev["t"] = prev.t.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    prev.to_csv(MODELS_DIR / "previsoes.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=C.ROOT).stdout.strip()
    meta = {"versao": "rain_v2", "ponto": C.PONTO, "pre_registro": "projeto-mapi-api/docs/PRE-REGISTRO-RAIN-V2.md (api f94f81f)",
            "commit": commit, "semente": C.SEED, "lgb": LGB, "k_blocos": K_BLOCOS, "passo_treino": PASSO_TREINO,
            "entradas": list(X[0].columns), "janelas": list(C.JANELAS), "quantis": list(C.QUANTIS),
            "limiares": {n: list(v) for n, v in C.LIMIARES.items()},
            "limiar_de_aviso": {f"{n}_{k}": art["modelos"][(k, f"limiar_{n}")] for k in C.JANELAS for n in C.LIMIARES},
            "treino": [str(d.t.min()), str(d.t.max())], "linhas_treino": int(len(d)),
            "sha256": {"rotulos": sha256(rot), "ifs": sha256(C.IFS_SINGLE_RUN), "leituras": sha256(C.READINGS),
                       "qc_flags": sha256(C.QC_FLAGS)},
            "versoes": {"python": platform.python_version(), "lightgbm": lightgbm.__version__, "scikit-learn": sklearn.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__}}
    (MODELS_DIR / "metadata.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(meta["limiar_de_aviso"], indent=1))


if __name__ == "__main__":
    main()
