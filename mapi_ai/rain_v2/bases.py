"""
Bases de comparação do rain_v2 (fase 6.2 do plano), todas nas mesmas linhas (emissão t x janela k).

Cada base devolve, por janela k: q10_k, q50_k, q90_k (mm na janela) e p_<limiar>_k (probabilidade de cada limiar).
Coluna ausente = a base não dá aquela saída (NaN); a métrica correspondente fica de fora para ela.

- persistencia: a chuva do ponto na última hora (t - 1 h, t], sem QC, repetida em todas as janelas. Valor único: os
  três quantis iguais; probabilidade 0 ou 1 (o limiar de 10 min usa o maior 10 min da última hora).
- climatologia: por mês e hora local do início da janela, ajustada SÓ no treino: quantis empíricos e frequência de cada
  limiar entre as janelas de 1 h do treino.
- ifs: ECMWF IFS 9 km, Single Runs (V57 da api), a última rodada publicada até t (issued_before_utc <= t). Horas do
  modelo que cruzam a janela entram pela fração de tempo dentro dela. Valor único; probabilidade 0 ou 1; o limiar de
  10 min não se aplica (o modelo é horário).
- modelo_<nome>: o mesmo para cada modelo da V42 (produto 'run'). Só existe a partir de 11/2026: não cobre o treino nem
  a calibração; fica implementado para a fase 8.
- rain_v3: as previsões fora da amostra do rain_v3 (data/rain_v3/rain_forecast_oof.csv.gz), só na janela 0-1 h e só
  nas emissões de hora cheia (é o que o arquivo tem). Dá P50 (q50_1h) e a probabilidade de FORTE (pFORTE_1h, pico
  horário >= 25,15 mm em (t, t+1 h], que na janela de 1 h é o acumulado da janela). O alvo dele é a mais próxima SEM o
  QC da fase 4; aqui ele é medido contra o alvo do rain_v2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mapi_ai.rain_v2 import config as C

NQ = {0.1: "q10", 0.5: "q50", 0.9: "q90"}


def _local(t: pd.Series) -> pd.Series:
    return pd.to_datetime(t, utc=True).dt.tz_convert("America/Recife")


def persistencia(d: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    for k in C.JANELAS:
        for q in NQ.values():
            out[f"{q}_{k}"] = d.obs_soma_60
        for nome, (col, lim) in C.LIMIARES.items():
            v = d.obs_max10_60 if col == "max10" else d.obs_soma_60
            out[f"p_{nome}_{k}"] = (v >= lim).astype(float).where(v.notna())
    return out


def _chave(t: pd.Series, k: int) -> pd.MultiIndex:
    loc = _local(t + pd.Timedelta(hours=k))
    return pd.MultiIndex.from_arrays([loc.dt.month.to_numpy(), loc.dt.hour.to_numpy()], names=["mes", "hora"])


def climatologia_ajustar(treino: pd.DataFrame) -> pd.DataFrame:
    """Tabela (mês, hora local do início da janela) -> quantis e frequências, com as janelas de 1 h do treino."""
    if set(treino.bloco.unique()) - {"treino"}:
        raise ValueError("a climatologia só pode ser ajustada no treino")
    partes = []
    for k in C.JANELAS:
        x = pd.DataFrame({"soma": treino[f"y_soma_{k}"].to_numpy(),
                          **{n: treino[f"y_{n}_{k}"].to_numpy() for n in C.LIMIARES}},
                         index=_chave(treino.t, k))
        partes.append(x)
    x = pd.concat(partes).dropna(subset=["soma"])
    g = x.groupby(level=["mes", "hora"])
    tab = pd.DataFrame({q: g.soma.quantile(a) for a, q in NQ.items()})
    for n in C.LIMIARES:
        tab[f"p_{n}"] = g[n].mean()
    tab["n"] = g.size()
    return tab


def climatologia(d: pd.DataFrame, tab: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    for k in C.JANELAS:
        r = tab.reindex(_chave(d.t, k))
        for q in NQ.values():
            out[f"{q}_{k}"] = r[q].to_numpy()
        for n in C.LIMIARES:
            out[f"p_{n}_{k}"] = r[f"p_{n}"].to_numpy()
    return out


# ------------------------------------------------------------------------------------------------- previsão numérica
def carregar_rodadas(path, modelo: str, produto: str, slug: str = C.PONTO) -> pd.DataFrame | None:
    """Linhas (issued_before_utc, run_init_utc, hour_end_utc, precip_mm) de um modelo e produto; None sem o arquivo."""
    if not path.exists():
        return None
    r = pd.read_csv(path)
    r = r[(r.slug == slug) & (r.model == modelo) & (r["product"] == produto)].copy()
    for c in ("issued_before_utc", "run_init_utc", "hour_end_utc"):
        r[c] = pd.to_datetime(r[c], utc=True)
    return r


def janela_numerica(t: pd.Series, rod: pd.DataFrame, k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Soma prevista em (t + k h, t + (k + 1) h] pela última rodada publicada até t, e a idade dessa rodada (h).
    Cada hora do modelo (h_fim - 1 h, h_fim] entra pela fração do tempo dela dentro da janela. Hora faltando = NaN.
    """
    t = pd.to_datetime(t, utc=True).reset_index(drop=True)
    pub = np.sort(rod.issued_before_utc.unique())
    i = np.searchsorted(pub, t.to_numpy(), side="right") - 1
    tem = i >= 0
    pub_t = pd.Series(pd.NaT, index=t.index, dtype="datetime64[ns, UTC]")
    pub_t[tem] = pd.to_datetime(pub[i[tem]], utc=True)
    ini_run = rod.drop_duplicates("issued_before_utc").set_index("issued_before_utc").run_init_utc
    run_t = pub_t.map(ini_run)
    val = rod.set_index(["issued_before_utc", "hour_end_utc"]).precip_mm
    val = val[~val.index.duplicated()]
    a = t + pd.Timedelta(hours=k)
    h1 = a.dt.ceil("h")                                     # primeira hora do modelo que termina depois de a
    soma = np.zeros(len(t))
    falta = ~tem.copy()
    for j in range(2):                                      # a janela de 1 h cruza no máximo 2 horas do modelo
        he = h1 + pd.Timedelta(hours=j)
        frac = ((np.minimum(he, a + pd.Timedelta(hours=1)) - np.maximum(he - pd.Timedelta(hours=1), a))
                .dt.total_seconds().clip(lower=0) / 3600).to_numpy()
        v = val.reindex(pd.MultiIndex.from_arrays([pub_t, he])).to_numpy(float)
        usa = frac > 0
        falta |= usa & np.isnan(v)
        soma += np.where(usa, np.nan_to_num(v) * frac, 0.0)
    idade = ((t - run_t).dt.total_seconds() / 3600).to_numpy()
    return np.where(falta, np.nan, np.clip(soma, 0, None)), idade


def numerica(d: pd.DataFrame, rod: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    for k in C.JANELAS:
        s, idade = janela_numerica(d.t, rod, k)
        for q in NQ.values():
            out[f"{q}_{k}"] = s
        for n, (col, lim) in C.LIMIARES.items():
            out[f"p_{n}_{k}"] = np.where(np.isnan(s), np.nan, (s >= lim).astype(float)) if col == "soma" else np.nan
        out[f"idade_h_{k}"] = idade
    return out


def rain_v3(d: pd.DataFrame, slug: str = C.PONTO) -> pd.DataFrame:
    o = pd.read_csv(C.RAIN_V3_OOF)
    o = o[o.slug == slug]
    o["t"] = pd.to_datetime(o.t, utc=True)
    r = o.set_index("t").reindex(pd.to_datetime(d.t, utc=True))
    out = pd.DataFrame(index=d.index)
    for k in C.JANELAS:
        for q in NQ.values():
            out[f"{q}_{k}"] = np.nan
        for n in C.LIMIARES:
            out[f"p_{n}_{k}"] = np.nan
    out["q50_0"] = r.q50_1h.to_numpy()
    out["p_forte_60min_0"] = r.pFORTE_1h.to_numpy()
    return out
