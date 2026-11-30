"""
Entradas do satélite para o rain_v2 (onda 16, Fase 6.2), como fixadas em projeto-mapi-api/docs/PRE-REGISTRO-RAIN-V2-SATELITE.md
(seção 2), antes de olhar o histórico:

- no instante t vale a imagem cujo arquivo foi criado até t (campo _c do nome);
- por caixa Cn: sat_Cn_frac e sat_Cn_p90 da imagem mais recente; sat_Cn_frac_max60 = maior frac entre as imagens criadas
  em (t - 60 min, t];
- sat_idade_min = idade da imagem mais recente;
- sem imagem criada nos últimos 30 min: todas ausentes; caixa com mais de 50% dos pixels sem dado: a caixa fica ausente.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

CAIXAS = ("C1", "C2", "C3")
SAT_FEATURES = [f"sat_{c}_{k}" for c in CAIXAS for k in ("frac", "p90", "frac_max60")] + ["sat_idade_min"]
IDADE_MAX = pd.Timedelta(minutes=30)
JANELA_MAX = pd.Timedelta(minutes=60)
SEM_DADO_MAX = 0.5


def criado_em(arquivo: str) -> pd.Timestamp:
    """Hora de criação do arquivo do ABI (campo _cAAAADDDHHMMSSd do nome), em UTC."""
    a, d, hh, mm, ss, dec = re.search(r"_c(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)", arquivo).groups()
    return (pd.Timestamp(f"{a}-01-01T{hh}:{mm}:{ss}Z") + pd.Timedelta(days=int(d) - 1)
            + pd.Timedelta(milliseconds=100 * int(dec)))


def carregar_caixas(caminho) -> pd.DataFrame:
    """CSV do extrator -> uma linha por imagem, ordenada pela criação, com as caixas sujas já ausentes."""
    return preparar_caixas(pd.read_csv(caminho))


def preparar_caixas(c: pd.DataFrame) -> pd.DataFrame:
    c = c.drop_duplicates("t_varredura").copy()
    c["t_criado"] = c.arquivo.map(criado_em)
    for cx in CAIXAS:
        suja = ~(c[f"{cx}_frac_sem_dado"] <= SEM_DADO_MAX)      # NaN conta como suja
        c.loc[suja, [f"{cx}_frac_gt1", f"{cx}_p90_mm_h"]] = np.nan
    return c.sort_values("t_criado").reset_index(drop=True)


def entradas_satelite(caixas: pd.DataFrame, times) -> pd.DataFrame:
    """Entradas SAT_FEATURES nos instantes `times` (UTC); índice = times."""
    times = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    tc = caixas.t_criado.to_numpy(dtype="datetime64[ns]")
    tt = times.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")
    hi = np.searchsorted(tc, tt, side="right")                 # imagens [0, hi) foram criadas até t
    lo = np.searchsorted(tc, tt - JANELA_MAX.to_timedelta64(), side="right")
    ult = hi - 1
    tem = ult >= 0
    idade = np.full(len(tt), np.nan)
    idade[tem] = (tt[tem] - tc[ult[tem]]) / np.timedelta64(1, "m")
    fresca = tem & (idade <= IDADE_MAX / pd.Timedelta(minutes=1))
    out = pd.DataFrame(index=times)
    janela = int((hi - lo).max()) if len(tt) else 0           # maior número de imagens numa janela de 60 min
    for cx in CAIXAS:
        frac = caixas[f"{cx}_frac_gt1"].to_numpy(dtype=float)
        p90 = caixas[f"{cx}_p90_mm_h"].to_numpy(dtype=float)
        f_ult = np.full(len(tt), np.nan)
        p_ult = np.full(len(tt), np.nan)
        f_ult[fresca] = frac[ult[fresca]]
        p_ult[fresca] = p90[ult[fresca]]
        mx = np.full(len(tt), np.nan)
        for k in range(janela):
            i = hi - 1 - k
            ok = fresca & (i >= lo) & (i >= 0)
            v = np.where(ok, frac[np.clip(i, 0, None)], np.nan)
            mx = np.fmax(mx, v)
        out[f"sat_{cx}_frac"] = f_ult
        out[f"sat_{cx}_p90"] = p_ult
        out[f"sat_{cx}_frac_max60"] = mx
    out["sat_idade_min"] = np.where(fresca, idade, np.nan)
    return out[SAT_FEATURES]
