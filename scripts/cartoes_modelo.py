"""
Cartões estáticos da página Modelo (onda 16, Fase 8.6), gerados dos relatórios, nunca digitados:
- rain_v1_confiabilidade.json: diagrama de confiabilidade das probabilidades de evento do rain_v1 no TESTE, pelo modelo
  escolhido em cada horizonte (reports/v4/rain/selection.json; previsões em data/rain/predictions.pkl.gz);
- modelo_card.json: o cartão da tela Modelo (prompt do front de 01/12/2026), montado em scripts/modelo_card.py;
- indice_card.json: coeficientes da logística e curvas do EBM da Fase 5 (reports/indice/indice.json), curvas reduzidas a
  ~60 pontos por entrada.
Uso: python scripts/cartoes_modelo.py <pasta de saída> [pasta do projeto-mapi-api]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BINS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0001]


def confiabilidade() -> dict:
    sel = json.loads((ROOT / "reports/v4/rain/selection.json").read_text())
    blob = pd.read_pickle(ROOT / "data/rain/predictions.pkl.gz")
    rows = blob["rows"].reset_index(drop=True)
    test = (rows.part == "test").to_numpy()
    out = {"source": "projeto-mapi-ai/reports/v4/rain (teste do rain_v1, 2025-07-31 a 2026-10-31)", "bins": BINS[:-1] + [1.0],
           "horizons": {}}
    for h in (1, 3, 6):
        chosen = sel["horizons"][f"{h}h"]["escolhido"]
        pred = blob["pred"][chosen].reset_index(drop=True)
        H = {"model": chosen, "events": {}}
        for k in ("MEDIA", "FORTE"):
            e = rows.loc[test, f"ev_{k}_{h}h"].to_numpy(dtype=float)
            p = pred.loc[test, f"p{k}_{h}h"].to_numpy(dtype=float)
            ok = ~np.isnan(e) & ~np.isnan(p)
            e, p = e[ok], p[ok]
            b = np.digitize(p, BINS) - 1
            pts = []
            for i in range(len(BINS) - 1):
                m = b == i
                if m.sum() == 0:
                    continue
                pts.append({"meanP": round(float(p[m].mean()), 4), "observed": round(float(e[m].mean()), 4),
                            "n": int(m.sum()), "events": int(e[m].sum())})
            H["events"][k] = {"n": int(len(e)), "prevalence": round(float(e.mean()), 5),
                              "brier": round(float(np.mean((p - e) ** 2)), 5), "points": pts}
        out["horizons"][f"{h}h"] = H
    return out


def indice() -> dict:
    d = json.loads((ROOT / "reports/indice/indice.json").read_text())
    curvas, interacoes = {}, {}
    for f, c in d["ebm_curvas"].items():
        if c.get("x") is None:            # interação em par: só a importância (a superfície não entra no cartão)
            interacoes[f] = {"importance": round(float(c["importancia"]), 4)}
            continue
        x, s = np.asarray(c["x"], float), np.asarray(c["score"], float)
        mid = (x[:-1] + x[1:]) / 2 if len(x) == len(s) + 1 else x[:len(s)]
        idx = np.unique(np.linspace(0, len(s) - 1, min(60, len(s))).round().astype(int))
        curvas[f] = {"importance": round(float(c["importancia"]), 4),
                     "x": [round(float(v), 3) for v in mid[idx]], "score": [round(float(v), 4) for v in s[idx]]}
    ff = d["fora_da_dobra"]
    return {"source": "projeto-mapi-ai/reports/indice/indice.json (onda 16, Fase 5; ADR 0031)", "adr": d["adr"],
            "onScreen": d["on_screen"], "orientador": d["orientador"], "data": d["dados"],
            "models": {k: {"auc": v["auc"], "aucIc95": v["auc_ic95"], "brier": v["brier"], "pod": v["operacao"]["pod"],
                           "hits": v["operacao"]["acertos"], "flagged": v["operacao"]["marcados"],
                           "falsePerPointMonth": v["operacao"]["falsos_por_ponto_mes"]} for k, v in ff.items()},
            "oddsRatios": {k: {"per": v["por"], "ratio": v["razao"], "ic95": v["ic95"], "text": v["texto"]}
                           for k, v in d["logistica_razao_de_chances"].items()},
            "ebmCurves": curvas, "ebmInteractions": interacoes}


if __name__ == "__main__":
    dst = Path(sys.argv[1])
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "rain_v1_confiabilidade.json").write_text(json.dumps(confiabilidade(), indent=1, ensure_ascii=False) + "\n")
    (dst / "indice_card.json").write_text(json.dumps(indice(), indent=1, ensure_ascii=False) + "\n")
    from modelo_card import modelo_card  # mesma pasta (scripts/)
    api = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT.parent / "projeto-mapi-api"
    (dst / "modelo_card.json").write_text(json.dumps(modelo_card(dst, api), indent=1, ensure_ascii=False) + "\n")
    print("ok", dst)
