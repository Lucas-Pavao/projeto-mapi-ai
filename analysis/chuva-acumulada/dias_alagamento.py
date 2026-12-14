"""
Fase 0, item 6 — a chuva nos 5 dias de alagamento verificados (CONFERÊNCIA, circular).

Para cada dia D: janela das 24 h que terminam em D 15:00 UTC (horas com fim em (D-1 15:00, D 15:00]).
- total_24h: soma das horas válidas;
- pico_horario: maior hora cheia;
- max_movel_60: maior janela de 60 min em passos de 10 min que termina dentro da janela;
- max_10min: maior intervalo de 10 min (da estação que deu cada hora);
- horas_ge_5mm: horas cheias com 5 mm ou mais;
- horas_invalidas e estações usadas, para auditoria;
- *_25h: as mesmas medidas na janela de 25 h, com as horas que terminam de D-1 15:00 a D 15:00, as duas pontas incluídas.
  É a janela de onde saíram os números de referência do pedido (06/02/2025: 128,6 mm, pico 8,4 e 10 min 1,6). O número
  a citar é o de 24 h.

Saída: saida/dias_alagamento.csv.
"""
from __future__ import annotations

import pandas as pd

import comum as K


def tabela(s: pd.DataFrame, mov: pd.DataFrame, dias=K.DIAS_ALAGAMENTO) -> pd.DataFrame:
    linhas = []
    for d in dias:
        fim = pd.Timestamp(f"{d}T15:00:00Z")
        ini = fim - pd.Timedelta("24h")
        h = s[(s.t > ini) & (s.t <= fim)]
        m = mov[(mov.t > ini) & (mov.t <= fim)]
        h25 = s[(s.t >= ini) & (s.t <= fim)]
        m25 = mov[(mov.t > ini - pd.Timedelta("1h")) & (mov.t <= fim)]
        linhas.append({"dia": d, "total_24h": h.mm.sum(), "pico_horario": h.mm.max(), "max_movel_60": m.mm.max(),
                       "max_10min": h.max10.max(), "horas_ge_5mm": int((h.mm >= 5).sum()),
                       "horas_invalidas": int(h.mm.isna().sum()),
                       "estacoes": ";".join(sorted(h.estacao.dropna().unique())), "conferencia": "circular",
                       "total_25h": h25.mm.sum(), "pico_horario_25h": h25.mm.max(), "max_movel_60_25h": m25.mm.max(),
                       "max_10min_25h": h25.max10.max()})
    return pd.DataFrame(linhas)


def main():
    t = tabela(K.ler_serie_hora(), K.ler_movel60())
    K.gravar(t, "dias_alagamento.csv", float_format="%.2f")
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
