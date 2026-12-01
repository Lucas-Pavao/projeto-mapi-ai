"""
Diagnóstico, parte EXPLORATÓRIA (fora das regras escritas antes; achado de depois de ver):
1) presença de eco (cor diferente de transparente e de cinza) no pixel e num raio de 3 px, no CAPPI e no Acum1h, nos blocos de
   10 min molhados e numa amostra de 500 blocos secos de 60 min;
2) acerto e razão de volume com o máximo do raio de 3 px (cerca de 2 km), em tudo e na 2ª metade da regra a.
Uso: python -m mapi_ai.radar.diagnostico_exploratorio  (grava reports/radar/diagnostico_exploratorio.json)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from PIL import Image

from mapi_ai.radar import campo as CA
from mapi_ai.radar import conferencia as CF
from mapi_ai.radar import legenda as LG


def _arq(t, prod):
    return CA.RADAR_DIR / f"{t:%Y/%m/%d}" / f"{t:%Y%m%d%H%M}.{prod}_trans.png"


def _val(a):
    v = np.zeros(a.shape[:2])
    for rgb in LG.CORES:
        v[(a[..., 3] > 0) & (a[..., 0] == rgb[0]) & (a[..., 1] == rgb[1]) & (a[..., 2] == rgb[2])] = LG.valor(rgb)
    return v


def run() -> dict:
    est = pd.read_csv(CF.ESTACOES, parse_dates=["ts_utc", "interval_start_utc"])
    est = est[est.source == "CEMADEN_PED"].copy()
    est["dur"] = (est.ts_utc - est.interval_start_utc).dt.total_seconds() / 60
    b10 = est[est.dur == 10]
    wet, dry = b10[b10.value >= CF.LIMIAR_MM], est[(est.dur == 60) & (est.value == 0)].sample(500, random_state=1)

    def presenca(df, prod, r):
        hit = n = 0
        for x in df.itertuples():
            p = _arq(CF.instantes(x.ts_utc - pd.Timedelta(minutes=10), x.ts_utc)[0], prod)
            if not p.exists():
                continue
            a = np.asarray(Image.open(p).convert("RGBA")); li, co = CA.pixel_de(x.lat, x.lon)
            w = a[li - r:li + r + 1, co - r:co + r + 1]
            cinza = (w[..., 0] == 200) & (w[..., 1] == 200) & (w[..., 2] == 200)
            n += 1; hit += bool(((w[..., 3] > 0) & ~cinza).any())
        return {"com_eco": hit, "n": n}

    res = {"aviso": "exploratório, depois de ver; não confirmatório", "presenca": {}}
    for prod in ("cappi1km", "Acum1h"):
        for r in (0, 3):
            res["presenca"][f"{prod}_raio_{r}px"] = {"molhados_10min": presenca(wet, prod, r), "secos_60min": presenca(dry, prod, r)}
    rows = []
    for x in b10.itertuples():
        p = CF._arquivo(CF.instantes(x.interval_start_utc, x.ts_utc)[0])
        if not p.exists():
            continue
        v = _val(np.asarray(Image.open(p).convert("RGBA"))); li, co = CA.pixel_de(x.lat, x.lon)
        rows.append((x.ts_utc, x.value, v[li, co] * 10 / 60, v[li - 3:li + 4, co - 3:co + 4].max() * 10 / 60))
    d = pd.DataFrame(rows, columns=["t", "pl", "px", "r3"])
    corte = d[d.pl >= CF.LIMIAR_MM].t.median()
    res["metricas"] = {}
    for nome, s in (("tudo", d), ("segunda_metade", d[d.t > corte])):
        for col in ("px", "r3"):
            m = CF.metricas(s[col], s.pl)
            res["metricas"][f"{nome}_{col}"] = {k: m[k] for k in ("n", "acerto", "pod", "far", "razao_volume_molhados")}
    (CF.OUT / "diagnostico_exploratorio.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    return res


if __name__ == "__main__":
    run()
