"""
Diagnóstico da conferência do radar (30/11/2026), depois da regra escrita em `conferencia.py`, e por isso exploratório:
1) deslocamento de pixel que melhor separa blocos molhados de secos (POD − POFD, cor da legenda ≥ 0,5 mm/h, máximo da janela);
2) o cinza 200,200,200 aparece mais em bloco molhado que em seco?
Uso: python -m mapi_ai.radar.diagnostico  (grava reports/radar/diagnostico.json)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from PIL import Image

from mapi_ai.radar import campo as CA
from mapi_ai.radar import conferencia as CF
from mapi_ai.radar import legenda as LG

R = 20


def run() -> dict:
    est = pd.read_csv(CF.ESTACOES, parse_dates=["ts_utc", "interval_start_utc"])
    est = est[est.source == "CEMADEN_PED"].copy()
    est["dur"] = (est.ts_utc - est.interval_start_utc).dt.total_seconds() / 60
    est = est[(est.dur >= 10) & (est.dur <= 60)]
    wet, dry = est[est.value >= CF.LIMIAR_MM], est[est.value < CF.LIMIAR_MM].sample(2000, random_state=1)
    cache = {}

    def img(t):
        if t not in cache:
            p = CF._arquivo(t)
            cache[t] = np.asarray(Image.open(p).convert("RGBA")) if p.exists() else None
        return cache[t]

    def janelas(df):
        for x in df.itertuples():
            li, co = CA.pixel_de(x.lat, x.lon)
            ims = [img(t) for t in CF.instantes(x.interval_start_utc, x.ts_utc)]
            if ims and all(a is not None for a in ims):
                yield [a[li - R:li + R + 1, co - R:co + R + 1] for a in ims]

    def cor(w):
        vis = w[..., 3] > 0
        out = np.zeros(w.shape[:2], bool)
        for rgb, (lo, _) in LG.CORES.items():
            if lo >= 0.5:
                out |= vis & (w[..., 0] == rgb[0]) & (w[..., 1] == rgb[1]) & (w[..., 2] == rgb[2])
        return out

    def cinza(w):
        return (w[..., 3] > 0) & (w[..., 0] == 200) & (w[..., 1] == 200) & (w[..., 2] == 200)

    def frac(df, f):
        acc, n = np.zeros((2 * R + 1, 2 * R + 1)), 0
        for ws in janelas(df):
            if ws[0].shape[:2] != (2 * R + 1, 2 * R + 1):
                continue
            acc += np.any([f(w) for w in ws], axis=0); n += 1
        return acc / n, n

    pw, nw = frac(wet, cor); pdr, nd = frac(dry, cor)
    gw, _ = frac(wet, cinza); gd, _ = frac(dry, cinza)
    s = pw - pdr
    i, j = np.unravel_index(np.argmax(s), s.shape)
    res = {"blocos_molhados": nw, "blocos_secos_amostra": nd,
           "pixel_calculado": {"pod": round(float(pw[R, R]), 3), "pofd": round(float(pdr[R, R]), 3)},
           "melhor_deslocamento": {"linhas_para_o_sul": int(i - R), "colunas_para_o_leste": int(j - R),
                                   "pod": round(float(pw[i, j]), 3), "pofd": round(float(pdr[i, j]), 3)},
           "cinza_no_pixel": {"molhados": round(float(gw[R, R]), 3), "secos": round(float(gd[R, R]), 3)},
           "linear_vs_mercator_linhas_em_-8,1": round((CA.NORTE + 8.1) / (CA.NORTE - CA.SUL) * CA.N - CA.pixel_de(-8.1, -34.93)[0], 2)}
    CF.OUT.mkdir(parents=True, exist_ok=True)
    (CF.OUT / "diagnostico.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(res)
    return res


if __name__ == "__main__":
    run()
