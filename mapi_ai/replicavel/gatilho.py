"""
Gatilho de chuva, igual para todos os pontos (onda 19, etapa 2; projeto-mapi-api/docs/PRE-REGISTRO-MODELO-REPLICAVEL.md).

Entrada: a série de 10 min do ponto pela estação mais próxima (ADR 0037), colunas slot_end_utc (fim do passo, UTC) e mm.
Nada aqui depende do nome do ponto. Duas versões:
- "agora": só chuva medida (comparável com a regra de 6 h e a R60);
- "previsão": a medida mais a prevista pelo rain_v3 (mesma série; reports/rain_raio). Só na sombra; não entra no treino de
  2021-2024, porque não há previsão fora da amostra para esse período.
"""
from __future__ import annotations

import pandas as pd

PASSOS = {"1h": 6, "3h": 18, "6h": 36, "24h": 144, "72h": 432}
TZ = "America/Recife"


def janelas(serie: pd.DataFrame) -> pd.DataFrame:
    """Acumulados para trás em cada passo de 10 min (NaN se falta algum passo na janela)."""
    s = serie.set_index("slot_end_utc").mm.asfreq("10min")
    out = pd.DataFrame({f"chuva_{k}_mm": s.rolling(n, min_periods=n).sum() for k, n in PASSOS.items()})
    out["pico_30min_mm"] = s.rolling(3, min_periods=3).sum()
    out["pico_60min_mm"] = out["chuva_1h_mm"]
    out["mm"] = s
    return out


def por_dia(serie: pd.DataFrame) -> pd.DataFrame:
    """Um registro por dia local com série completa (144 passos): o instante t* (fim da janela de 6 h de maior chuva),
    a chuva de 6 h nele e os máximos do dia de 1 h, 3 h, 30 min e 60 min; a chuva de 24 h e 72 h terminando em t*."""
    j = janelas(serie)
    j["dia"] = (j.index - pd.Timedelta(minutes=10)).tz_convert(TZ).date
    linhas = []
    for d, g in j.groupby("dia"):
        if len(g) != 144 or g.mm.isna().any() or g.chuva_6h_mm.isna().any():
            continue
        t = g.chuva_6h_mm.idxmax()
        linhas.append({"dia": d, "t_estrela": t, "chuva_6h_mm": float(g.chuva_6h_mm.max()),
                       "chuva_1h_max_mm": float(g.chuva_1h_mm.max()), "chuva_3h_max_mm": float(g.chuva_3h_mm.max()),
                       "pico_30min_mm": float(g.pico_30min_mm.max()), "pico_60min_mm": float(g.pico_60min_mm.max()),
                       "chuva_24h_mm": float(g.chuva_24h_mm.loc[t]) if pd.notna(g.chuva_24h_mm.loc[t]) else None,
                       "chuva_72h_mm": float(g.chuva_72h_mm.loc[t]) if pd.notna(g.chuva_72h_mm.loc[t]) else None})
    return pd.DataFrame(linhas)


def agora(janela_10min: pd.DataFrame) -> dict:
    """Gatilho "agora" no último passo da série (uso ao vivo): acumulados medidos."""
    j = janelas(janela_10min).iloc[-1]
    return {k: (None if pd.isna(j[k]) else float(j[k])) for k in
            ("chuva_1h_mm", "chuva_3h_mm", "chuva_6h_mm", "chuva_24h_mm", "pico_30min_mm", "pico_60min_mm")}


def previsao(agora_: dict, rain_v3: dict | None) -> dict:
    """Gatilho "previsão": soma a q50/q95 do rain_v3 (1, 3 e 6 h) à medida. rain_v3 = {"q50_1h": .., "q95_6h": .., ...}."""
    out = dict(agora_)
    for h in (1, 3, 6):
        for q in ("q50", "q95"):
            v = None if rain_v3 is None else rain_v3.get(f"{q}_{h}h")
            out[f"prev_{q}_{h}h_mm"] = v
    return out
