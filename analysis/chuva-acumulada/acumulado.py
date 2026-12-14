"""
Fase 0, item 4 — o acumulado do evento como aviso.

1. Para X em 20, 30, 40, 50 e 60 mm: eventos por ano que chegam a X (acumulado do evento >= X), fração desses que
   chega a 80 mm e horas entre a hora em que o acumulado passa X e a hora em que passa 80 (mediana, P25 e P75).
   80 mm é descritivo: saiu de olhar os 5 dias de alagamento (circular). Não é decisão.
2. Chuva das 4 h seguintes (soma das horas válidas de t+1 a t+4), nas horas válidas de dentro de evento (da primeira
   à última hora molhada), por faixa do acumulado do evento até t: 0-10, 10-30, 30-60 e >= 60 mm.

Uso: python analysis/chuva-acumulada/acumulado.py [gap ...]   (padrão: 3).
Saídas: saida/acumulado_gap<gap>.csv e saida/proximas4h_gap<gap>.csv.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import comum as K
import eventos as E

XS = (20, 30, 40, 50, 60)
Y = 80
FAIXAS = ((0, 10), (10, 30), (30, 60), (60, np.inf))


def horas_do_evento(s: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por hora de dentro de evento: id do evento, posição, acumulado até a hora (inclusive)."""
    mm = np.nan_to_num(s.mm.to_numpy(), nan=0.0)
    partes = []
    for k, e in enumerate(ev.itertuples()):
        ii = np.arange(e.ini_i, e.fim_i + 1)
        partes.append(pd.DataFrame({"evento": k, "i": ii, "acum": np.cumsum(mm[ii])}))
    return pd.concat(partes, ignore_index=True)


def tabela_acumulado(s, ev, he, anos, xs=XS, y=Y) -> pd.DataFrame:
    linhas = []
    cruza = {}
    for lim in set(xs) | {y}:
        c = he[he.acum >= lim - 1e-9].groupby("evento").i.min()
        cruza[lim] = c
    for x in xs:
        cx = cruza[x]
        cy = cruza[y].reindex(cx.index)
        chega = cy.notna()
        dh = (cy[chega] - cx[chega]).astype(float)
        linhas.append({"x_mm": x, "eventos": len(cx), "eventos_ano": len(cx) / anos,
                       "chegam_y": int(chega.sum()), "frac_chega_y": chega.mean() if len(cx) else np.nan,
                       "h_ate_y_p25": dh.quantile(0.25), "h_ate_y_mediana": dh.median(), "h_ate_y_p75": dh.quantile(0.75)})
    return pd.DataFrame(linhas)


def tabela_proximas4h(s, he, anos, faixas=FAIXAS) -> pd.DataFrame:
    """
    Só horas válidas de dentro de evento. Chuva das 4 h seguintes = soma das horas válidas entre t+1 e t+4 (ao menos
    uma válida; é a definição que reproduz os números de referência do Lucas). A variante estrita (as 4 válidas) vai
    nas colunas *_estrito.
    """
    rev = s.mm[::-1]
    prox = rev.rolling(4, min_periods=1).sum()[::-1].shift(-1).to_numpy()
    prox_estrito = rev.rolling(4, min_periods=4).sum()[::-1].shift(-1).to_numpy()
    valida = s.mm.notna().to_numpy()
    he = he[valida[he.i]]
    he = he.assign(prox4=prox[he.i], prox4_estrito=prox_estrito[he.i])
    linhas = []
    for lo, hi in faixas:
        h = he[(he.acum >= lo) & (he.acum < hi)]
        v, ve = h.prox4.dropna(), h.prox4_estrito.dropna()
        linhas.append({"faixa_mm": f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">={lo:g}",
                       "horas": len(h), "horas_ano": len(h) / anos,
                       "p50_mm": v.quantile(0.5), "p90_mm": v.quantile(0.9),
                       "horas_estrito": len(ve), "p50_mm_estrito": ve.quantile(0.5), "p90_mm_estrito": ve.quantile(0.9)})
    return pd.DataFrame(linhas)


def main(gaps):
    s = K.ler_serie_hora()
    anos = s.mm.notna().sum() / K.HORAS_ANO
    for g in gaps:
        ev = E.detectar(s, g)
        he = horas_do_evento(s, ev)
        ta = tabela_acumulado(s, ev, he, anos)
        tp = tabela_proximas4h(s, he, anos)
        K.gravar(ta, f"acumulado_gap{g}.csv", float_format="%.4f")
        K.gravar(tp, f"proximas4h_gap{g}.csv", float_format="%.4f")
        print(f"gap={g} h\n{ta.round(2).to_string(index=False)}\n{tp.round(2).to_string(index=False)}")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [3])
