"""
Raio da chuva do ponto no treino do rain (onda 19; projeto-mapi-api/docs/PRE-REGISTRO-RAIO-RAIN.md, escrito antes).

Compara R5 (rain_v1), R3 (rain_r3), R2 (rain_r2) e R0 (rain_v3) contra a MESMA régua: o alvo da estação mais próxima
(colunas y_*, ev_FORTE_* das linhas do rain_v3), nas mesmas linhas (ponto, instante). Só comparação; nada vai ao ar.
Uso: python -m mapi_ai.rain.raio
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from mapi_ai.rain import config as C

OUT = C.ROOT / "reports" / "rain_raio"
VARS = {"R5": "rain", "R3": "rain_r3", "R2": "rain_r2", "R0": "rain_v3"}
MODELOS = ("gb_rede_om", "gb_rede")
H = (1, 3, 6)
QS = (0.5, 0.8, 0.95)
N_BOOT = 1000


def _load(pasta: str):
    b = pd.read_pickle(C.ROOT / "data" / pasta / "predictions.pkl.gz")
    rows = b["rows"][["slug", "t", "part"]].reset_index(drop=True)
    return rows, {m: b["pred"][m].reset_index(drop=True) for m in MODELOS if m in b["pred"]}


def _key(rows: pd.DataFrame) -> pd.Index:
    return pd.MultiIndex.from_arrays([rows.slug, pd.to_datetime(rows.t, utc=True)])


def regua() -> pd.DataFrame:
    b = pd.read_pickle(C.ROOT / "data" / "rain_v3" / "predictions.pkl.gz")
    r = b["rows"].reset_index(drop=True)
    cols = [f"y_{h}h" for h in H] + ["ev_FORTE_1h"]
    out = r[["slug", "t", "part"] + cols].copy()
    out.index = _key(out)
    return out


def pinball(y: np.ndarray, q: np.ndarray, a: float) -> np.ndarray:
    d = y - q
    return np.maximum(a * d, (a - 1) * d)


def perdas(ref: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    """Pinball médio (3 quantis) por linha, média de 1, 3 e 6 h."""
    tot = np.zeros(len(ref))
    for h in H:
        y = ref[f"y_{h}h"].to_numpy(float)
        tot += np.mean([pinball(y, pred[f"q{int(a * 100)}_{h}h"].to_numpy(float), a) for a in QS], axis=0)
    return tot / len(H)


def limiar_csi(p: np.ndarray, ev: np.ndarray) -> float:
    cands = np.unique(np.quantile(p[p > 0], np.linspace(0.5, 0.9995, 300))) if (p > 0).any() else np.array([0.5])
    best, thr = -1.0, float(cands[0])
    for c in cands:
        f = p >= c
        tp, fp, fn = (f & ev).sum(), (f & ~ev).sum(), (~f & ev).sum()
        csi = tp / max(1, tp + fp + fn)
        if csi > best:
            best, thr = csi, float(c)
    return thr


def contagem(p, ev, thr) -> dict:
    f = p >= thr
    tp, fp, fn = int((f & ev).sum()), int((f & ~ev).sum()), int((~f & ev).sum())
    return {"limiar": round(thr, 4), "pod": round(tp / max(1, tp + fn), 3), "far": round(fp / max(1, tp + fp), 3),
            "csi": round(tp / max(1, tp + fp + fn), 3), "acertos": tp, "falsos": fp, "perdidos": fn}


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED)
    ref = regua()
    preds = {}
    for nome, pasta in VARS.items():
        rows, pr = _load(pasta)
        k = _key(rows)
        preds[nome] = {m: df.set_axis(k).loc[~k.duplicated()] for m, df in pr.items()}
    comum = ref.index
    for nome in preds:
        comum = comum.intersection(preds[nome]["gb_rede_om"].index)
    ref = ref.loc[comum]
    ok = ref[[f"y_{h}h" for h in H]].notna().all(axis=1) & ref.ev_FORTE_1h.notna()
    ref = ref[ok]
    teste, valid = (ref.part == "test").to_numpy(), (ref.part == "valid").to_numpy()
    dia = pd.to_datetime(ref.t, utc=True).dt.tz_convert("America/Recife").dt.date.to_numpy()
    dias_t = np.unique(dia[teste])
    idx_dia = {d: np.flatnonzero(teste & (dia == d)) for d in dias_t}
    ev = ref.ev_FORTE_1h.astype(bool).to_numpy()
    res = {"pre_registro": "projeto-mapi-api/docs/PRE-REGISTRO-RAIO-RAIN.md", "regua": "MAIS_PROXIMA (linhas do rain_v3)",
           "linhas_teste": int(teste.sum()), "linhas_valid": int(valid.sum()), "dias_teste": int(len(dias_t)),
           "linhas_teste_forte_1h": int(ev[teste].sum()), "modelos": {}}
    boot_sel = [np.concatenate([idx_dia[d] for d in rng.choice(dias_t, len(dias_t))]) for _ in range(N_BOOT)]
    for m in MODELOS:
        bloco, loss, pf = {}, {}, {}
        for nome in VARS:
            if m not in preds[nome]:
                continue
            p = preds[nome][m].loc[ref.index]
            loss[nome] = perdas(ref, p)
            pf[nome] = p["pFORTE_1h"].to_numpy(float)
        for nome in loss:
            thr = limiar_csi(pf[nome][valid], ev[valid])
            bloco[nome] = {"pinball_teste": round(float(loss[nome][teste].mean()), 4),
                           "pr_auc_forte_1h": round(float(average_precision_score(ev[teste], pf[nome][teste])), 4),
                           "aviso_forte_1h_teste": contagem(pf[nome][teste], ev[teste], thr)}
        for nome in loss:
            if nome == "R5":
                continue
            dl, dp = [], []
            for sel in boot_sel:
                dl.append(loss[nome][sel].mean() - loss["R5"][sel].mean())
                if ev[sel].any():
                    dp.append(average_precision_score(ev[sel], pf[nome][sel]) - average_precision_score(ev[sel], pf["R5"][sel]))
            bloco[nome]["dif_pinball_vs_R5"] = {"dif": round(float(loss[nome][teste].mean() - loss["R5"][teste].mean()), 4),
                                                "ic95": [round(float(np.quantile(dl, q)), 4) for q in (0.025, 0.975)]}
            bloco[nome]["dif_pr_auc_vs_R5"] = {"dif": round(bloco[nome]["pr_auc_forte_1h"] - bloco["R5"]["pr_auc_forte_1h"], 4),
                                               "ic95": [round(float(np.quantile(dp, q)), 4) for q in (0.025, 0.975)]}
        por_ponto = {}
        for slug in sorted(ref.slug.unique()):
            mk = teste & (ref.slug == slug).to_numpy()
            por_ponto[slug] = {nome: {"pinball": round(float(loss[nome][mk].mean()), 4),
                                      "pr_auc_forte_1h": (round(float(average_precision_score(ev[mk], pf[nome][mk])), 4)
                                                          if ev[mk].any() else None)} for nome in loss}
            por_ponto[slug]["linhas_forte_1h"] = int(ev[mk].sum())
        bloco["por_ponto"] = por_ponto
        res["modelos"][m] = bloco
    res["decisao"] = decisao(res["modelos"]["gb_rede_om"])
    (OUT / "raio.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def decisao(b: dict) -> dict:
    melhora = [n for n in ("R3", "R2", "R0") if n in b and b[n]["dif_pinball_vs_R5"]["ic95"][1] < 0]
    if not melhora:
        return {"vencedora": "R5", "motivo": "nenhuma variante melhora o pinball com IC todo abaixo de 0 (empate fica com a R5)"}
    v = min(melhora, key=lambda n: b[n]["pinball_teste"])
    custo = b[v]["dif_pr_auc_vs_R5"]["ic95"][1] < 0
    return {"vencedora": v, "melhoram": melhora,
            "motivo": "troca com custo: piora a PR-AUC de chuva forte; volta ao Lucas" if custo else "melhora sem custo"}


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: r[k] for k in ("linhas_teste", "dias_teste", "linhas_teste_forte_1h", "decisao")}, ensure_ascii=False))
