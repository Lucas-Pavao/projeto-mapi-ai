"""
Fase 0, item 1 — série horária de Ibura (AV_RECIFE_IBURA) pela MAIS_PROXIMA, com o QC da onda 20.

Mesmo método do rótulo do rain_v2 (`mapi_ai.rain_v2.rotulos`): estações PED a até 5 km em ordem de distância
(`mapi_ai.rain.features.station_geometry`), grade de 10 min com e sem as leituras tiradas pelo QC (`_grades`,
usar_qc=True) e, em cada janela de 60 min, a primeira estação válida dá a soma e o máximo de 10 min (`_janela_ponto`).
Janela sem estação válida = NaN (hora faltando nunca vira zero).

Saídas (analysis/chuva-acumulada/saida/):
- serie_hora.csv.gz: uma linha por hora cheia (t = fim da hora, UTC): mm, max10, estacao.
- serie_movel60.csv.gz: a mesma janela de 60 min, mas terminando a cada 10 min (janela móvel da R60).
"""
from __future__ import annotations

import json

import pandas as pd

import comum as K  # noqa: E402  (ajusta o sys.path)
from mapi_ai.rain import features as F
from mapi_ai.rain_v2 import config as C
from mapi_ai.rain_v2 import rotulos as R


def montar():
    pts = pd.read_csv(C.POINTS).set_index("slug")
    lat, lon = float(pts.loc[K.PONTO, "latitude"]), float(pts.loc[K.PONTO, "longitude"])
    est = pd.read_csv(C.STATIONS, dtype={"station_id": str})
    geo = F.station_geometry(est, lat, lon)
    perto = list(geo.station_id[geo.near])
    leit = R.carregar_leituras()
    fim = leit.ts.max().floor("h")
    leit = leit[(leit.ts > K.INICIO - F.LOOKBACK) & (leit.ts <= fim)]
    m, valida, ruim = R._grades(leit, perto, K.INICIO - F.LOOKBACK, fim, usar_qc=True)
    horas = pd.date_range(K.INICIO + pd.Timedelta("1h"), fim, freq="h")
    slots = pd.date_range(K.INICIO + pd.Timedelta("1h"), fim, freq="10min")
    h = R._janela_ponto(m, valida, ruim, horas)
    s = R._janela_ponto(m, valida, ruim, slots)
    meta = {"ponto": K.PONTO, "lat": lat, "lon": lon,
            "estacoes_ate_5km": [{"station_id": r.station_id, "nome": r["name"], "km": round(r.km, 3)}
                                 for _, r in geo[geo.near].iterrows()],
            "primeira_hora": str(horas[0]), "ultima_hora": str(horas[-1]), "ultima_leitura": str(leit.ts.max()),
            "entradas": {"leituras": K.sha256(C.READINGS), "qc_flags": K.sha256(C.QC_FLAGS)}}
    return h, s, meta


def _fmt(df):
    out = df.reset_index().rename(columns={"index": "t", "soma": "mm"})
    out["t"] = out.t.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return out[["t", "mm", "max10", "estacao"]]


def main():
    h, s, meta = montar()
    K.gravar(_fmt(h), "serie_hora.csv.gz", float_format="%.6g")
    K.gravar(_fmt(s), "serie_movel60.csv.gz", float_format="%.6g")
    n = len(h)
    validas = int(h.soma.notna().sum())
    meta.update({"horas": n, "horas_validas": validas, "fracao_valida": round(validas / n, 4),
                 "anos_validos": round(validas / K.HORAS_ANO, 3),
                 "estacao_pct": (h.estacao.value_counts(normalize=True) * 100).round(1).to_dict()})
    K.gravar_texto(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", "serie_hora.json")
    print(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
