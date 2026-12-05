"""
Escada de antecedência nos eventos datados de Ibura / Av. Recife (onda 18; PRE-REGISTRO-IBURA-V0, plano até 08/12).

Para cada evento do catálogo de notícias (projeto-mapi-api/docs/CATALOGO-EVENTOS-IBURA.md), com uma hora de referência
tirada do período citado (manhã = 09:00, tarde = 15:00, dia = 12:00, madrugada = 03:00, hora local), mede na série MAIS_PROXIMA
de Ibura e na tábua DHN:
- chuva em 24 h e em 6 h antes da referência;
- primeira vez, nas 36 h antes, em que a chuva de 6 h passou de 25 mm e a de 60 min de 25,15 mm (R60);
- preamares da tábua de 12 h antes a 6 h depois da referência.
Descritivo: as horas de referência são aproximadas e os eventos vêm de notícia (não conferidos aqui).
Uso: python -m mapi_ai.ibura_escada
"""
from __future__ import annotations

import json

import pandas as pd

from mapi_ai import fatores_5anos as F5
from mapi_ai.rain import config as RC

OUT = RC.ROOT / "reports" / "ibura_v0"
SERIE = RC.ROOT / "data" / "chuva_ponto" / "MAIS_PROXIMA" / "serie10min_AV_RECIFE_IBURA.csv.gz"
TZ = "America/Recife"

# (data, hora de referência local, período citado, fonte resumida, confiabilidade do catálogo)
EVENTOS = [
    ("2022-05-25", "15:00", "tarde", "Folha PE", "verificado na fonte do relatório"),
    ("2022-05-28", "12:00", "dia", "APAC/Cemaden (chuva extrema)", "verificado na fonte do relatório"),
    ("2022-07-11", "09:00", "manhã", "notícia; pane nas 3 bombas", "verificado na fonte do relatório"),
    ("2025-02-06", "09:00", "manhã", "Folha PE", "verificado na fonte do relatório"),
    ("2025-05-15", "12:00", "dia", "Prefeitura", "verificado na fonte do relatório"),
    ("2026-04-24", "10:06", "manhã", "agregador", "parcialmente verificado"),
    ("2026-06-26", "12:00", "sem período", "agregador, ano inferido", "incerto"),
    ("2026-07-23", "03:00", "madrugada", "agregador, ano inferido", "incerto"),
]


def _preamares() -> pd.DataFrame:
    fr = []
    for y in range(2021, 2027):
        d = pd.read_csv(F5.TIDE_DIR / f"dhn-pe02-{y}.csv", comment="#", header=None, names=["data", "hora", "h"])
        fr.append(d)
    d = pd.concat(fr)
    d["t"] = pd.to_datetime(d.data + " " + d.hora).dt.tz_localize("Etc/GMT+3")
    d = d.sort_values("t").reset_index(drop=True)
    # preamar = extremo maior que os vizinhos
    alta = (d.h > d.h.shift(1)) & (d.h > d.h.shift(-1))
    return d[alta][["t", "h"]]


def run() -> list[dict]:
    s = pd.read_csv(SERIE, parse_dates=["slot_end_utc"]).set_index("slot_end_utc").asfreq("10min")
    r60 = s.mm.rolling(6, min_periods=6).sum()
    r6 = s.mm.rolling(36, min_periods=36).sum()
    pre = _preamares()
    mx = pre.groupby(pre.t.dt.date).h.max()
    q50 = float(mx.median())
    out = []
    for dia, hora, periodo, fonte, conf in EVENTOS:
        ref = pd.Timestamp(f"{dia} {hora}").tz_localize(TZ)
        ref_u = ref.tz_convert("UTC")
        w36 = (s.index > ref_u - pd.Timedelta(hours=36)) & (s.index <= ref_u)
        w24 = (s.index > ref_u - pd.Timedelta(hours=24)) & (s.index <= ref_u)
        w6 = (s.index > ref_u - pd.Timedelta(hours=6)) & (s.index <= ref_u)

        def primeira(serie, lim):
            t = serie[w36][serie[w36] >= lim].index.min()
            return None if pd.isna(t) else {"hora_local": t.tz_convert(TZ).strftime("%d/%m %H:%M"),
                                            "antes_da_ref_h": round((ref_u - t).total_seconds() / 3600, 1)}

        pm = pre[(pre.t >= ref - pd.Timedelta(hours=12)) & (pre.t <= ref + pd.Timedelta(hours=6))]
        out.append({
            "data": dia, "ref_local": hora, "periodo": periodo, "fonte": fonte, "confiabilidade": conf,
            "chuva_24h_mm": round(float(s.mm[w24].sum()), 1), "nulos_24h": int(s.mm[w24].isna().sum()),
            "chuva_6h_mm": round(float(s.mm[w6].sum()), 1),
            "max_6h_nas_36h_mm": round(float(r6[w36].max()), 1),
            "max_60min_nas_36h_mm": round(float(r60[w36].max()), 1),
            "primeira_6h_ge_25": primeira(r6, 25.0),
            "primeira_r60_ge_25_15": primeira(r60, 25.15),
            "preamares": [{"hora_local": t.strftime("%d/%m %H:%M"), "h_m": float(h)} for t, h in zip(pm.t, pm.h)],
        })
    res = {"serie": "MAIS_PROXIMA (Ibura)", "mediana_preamar_diaria_max_m": round(q50, 2),
           "fracao_dias_preamar_ge_1_86": round(float((mx >= 1.86).mean()), 3), "eventos": out}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "escada.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, ensure_ascii=False))
