"""
Fase 0, item 5 — dias por ano em que cada regra liga e quantos dos 5 dias de alagamento ela pega.

Regras (todas sobre a série do ponto, MAIS_PROXIMA com QC):
- R60_hora_cheia: alguma hora cheia >= 25,15 mm.
- R60_movel: alguma janela de 60 min, em passos de 10 min, >= 25,15 mm (serie_movel60).
- 6h_25mm: soma das 6 horas cheias que terminam em t >= 25 mm (horas inválidas fora da soma).
- evento_X: o acumulado do evento passou de X mm (X = 40, 50, 60, 80). A regra fica ligada da hora em que o acumulado
  passa X até o fim do evento.

Dia local (America/Recife) de uma hora = dia local do FIM da hora (t). É a convenção que reproduz os números de
referência; com o início da hora, evento_40mm sobe de 84 para 88 dias e evento_80mm de 37 para 38. Dias por ano = dias com a regra ligada / anos válidos.
"Pega" um dia de alagamento D se liga em D ou em D-1. Os 5 dias (comum.DIAS_ALAGAMENTO) são CONFERÊNCIA CIRCULAR:
o limiar de 80 mm saiu deles.

Uso: python analysis/chuva-acumulada/regras.py [gap ...]   (padrão: 3). Saída: saida/regras_gap<gap>.csv.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import comum as K
import eventos as E
import acumulado as A

R60_MM = 25.15
SEIS_H_MM = 25.0
EVENTO_XS = (40, 50, 60, 80)


def dia_local(t: pd.Series) -> pd.Series:
    return t.dt.tz_convert(K.RECIFE).dt.date


def ligadas(s: pd.DataFrame, mov: pd.DataFrame, ev: pd.DataFrame, evento_xs=EVENTO_XS) -> dict:
    """Nome da regra -> conjunto de dias locais em que ela liga."""
    out = {}
    out["R60_hora_cheia"] = set(dia_local(s.t[s.mm >= R60_MM]))
    out["R60_movel"] = set(dia_local(mov.t[mov.mm >= R60_MM]))
    seis = s.mm.rolling(6, min_periods=1).sum()
    out["6h_25mm"] = set(dia_local(s.t[seis >= SEIS_H_MM]))
    he = A.horas_do_evento(s, ev)
    for x in evento_xs:
        h = he[he.acum >= x - 1e-9]
        out[f"evento_{x}mm"] = set(dia_local(s.t.iloc[h.i.to_numpy()]))
    return out


def tabela(dias: dict, anos: float) -> pd.DataFrame:
    alag = [pd.Timestamp(d).date() for d in K.DIAS_ALAGAMENTO]
    linhas = []
    for nome, ds in dias.items():
        pega = [d for d in alag if d in ds or (pd.Timestamp(d) - pd.Timedelta("1D")).date() in ds]
        linhas.append({"regra": nome, "dias": len(ds), "dias_ano": len(ds) / anos,
                       "alagamentos_pegos_de_5": len(pega), "pegos": ";".join(str(d) for d in pega),
                       "conferencia": "circular"})
    return pd.DataFrame(linhas)


def main(gaps):
    s, mov = K.ler_serie_hora(), K.ler_movel60()
    anos = s.mm.notna().sum() / K.HORAS_ANO
    for g in gaps:
        ev = E.detectar(s, g)
        t = tabela(ligadas(s, mov, ev), anos)
        K.gravar(t, f"regras_gap{g}.csv", float_format="%.4f")
        print(f"gap={g} h\n{t.round(2).to_string(index=False)}")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [3])
