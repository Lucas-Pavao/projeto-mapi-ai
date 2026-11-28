"""
Intervalo conforme (CQR, Romano, Patterson e Candès, 2019) do rain_v1, de um lado só (onda 16, Fase 9.3).
Regras fixadas antes de rodar em projeto-mapi-api/docs/PRE-REGISTRO-CQR-RAIN-V1.md (commit 4db67a0 da api).
Calibração = validação do rain_v1; teste lido uma vez. Nada é retreinado e nada muda no serviço.
Uso: python -m mapi_ai.rain.cqr
"""
import json
import math

import numpy as np
import pandas as pd

from mapi_ai.rain import config as C
from mapi_ai.rain.train import PRED

OUT = C.ROOT / "reports" / "cqr"
NIVEIS = {"q95": 0.05, "q80": 0.20}
N_BOOT = 1000
RNG = np.random.default_rng(C.SEED)


def q_hat(scores: np.ndarray, alpha: float) -> float:
    """O ceil((n + 1)(1 - alpha))-ésimo menor escore; +inf quando n é pequeno demais para a garantia."""
    s = np.sort(scores[~np.isnan(scores)])
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if k > n else float(s[k - 1])


def ajustar(q: np.ndarray, qh: float) -> np.ndarray:
    return np.maximum(0.0, q + qh)


def cobertura_ic(y: np.ndarray, lim: np.ndarray, dias: np.ndarray, n_boot: int = N_BOOT) -> dict:
    ok = ~np.isnan(y) & ~np.isnan(lim)
    if ok.sum() == 0:
        return {"n": 0, "cobertura": None, "ic95": None, "largura_mm": None}
    d = pd.DataFrame({"c": (y[ok] <= lim[ok]).astype(float), "b": dias[ok]}).groupby("b").c.agg(["sum", "count"])
    s, c = d["sum"].to_numpy(), d["count"].to_numpy()
    idx = RNG.integers(0, len(s), size=(n_boot, len(s)))
    v = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    return {"n": int(ok.sum()), "dias": int(len(s)), "cobertura": round(float(s.sum() / c.sum()), 4),
            "ic95": [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)],
            "largura_mm": round(float(np.mean(lim[ok])), 3)}


def recortes(rows: pd.DataFrame, h: int) -> dict:
    y = rows[f"y_{h}h"].to_numpy()
    p60 = rows.p_60.to_numpy()
    return {"todas": np.ones(len(rows), bool),
            "ja_chove_forte": np.nan_to_num(p60, nan=-1) >= C.THRESHOLDS["FORTE"],
            "ja_chove": np.nan_to_num(p60, nan=-1) >= C.THRESHOLDS["MEDIA"],
            "diagnostico_choveu_forte_depois": np.nan_to_num(y, nan=-1) >= C.THRESHOLDS["FORTE"]}


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    sel = json.loads((C.REPORTS_DIR / "selection.json").read_text())["horizons"]
    blob = pd.read_pickle(PRED)
    rows = blob["rows"].reset_index(drop=True)
    V, T = (rows.part == "valid").to_numpy(), (rows.part == "test").to_numpy()
    rv, rt = rows[V].reset_index(drop=True), rows[T].reset_index(drop=True)
    dias_t = rt.t.dt.floor("D").astype("int64").to_numpy()
    out = {"metodo": "CQR de um lado (Romano, Patterson e Candès, 2019): limite = max(0, q + Q), Q = ceil((n+1)(1-a))-ésimo "
                     "menor de y - q na calibração", "calibracao": "validação do rain_v1", "teste": "teste do rain_v1",
           "pre_registro": "projeto-mapi-api/docs/PRE-REGISTRO-CQR-RAIN-V1.md", "attribution": C.ATTRIBUTION, "horizons": {}}
    for h in C.HORIZONS:
        m = sel[f"{h}h"]["escolhido"]
        pv, pt = blob["pred"][m][V].reset_index(drop=True), blob["pred"][m][T].reset_index(drop=True)
        yv, yt = rv[f"y_{h}h"].to_numpy(), rt[f"y_{h}h"].to_numpy()
        H = {"modelo": m}
        cortes = recortes(rt, h)
        for qn, a in NIVEIS.items():
            qv, qt = pv[f"{qn}_{h}h"].to_numpy(), pt[f"{qn}_{h}h"].to_numpy()
            qh = q_hat(yv - qv, a)
            adj = ajustar(qt, qh)
            H[qn] = {"alvo": 1 - a, "Q_mm": round(qh, 4), "n_calibracao": int((~np.isnan(yv - qv)).sum()),
                     "recortes": {k: {"original": cobertura_ic(yt[mk], qt[mk], dias_t[mk]),
                                      "ajustado": cobertura_ic(yt[mk], adj[mk], dias_t[mk])} for k, mk in cortes.items()}}
        out["horizons"][f"{h}h"] = H
    (OUT / "cqr.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    o = run()
    for h, H in o["horizons"].items():
        for qn in NIVEIS:
            r = H[qn]
            print(h, H["modelo"], qn, "Q", r["Q_mm"], {k: (v["original"]["cobertura"], v["ajustado"]["cobertura"], v["original"]["n"],
                                                           v["original"]["largura_mm"], v["ajustado"]["largura_mm"])
                                                       for k, v in r["recortes"].items()})
