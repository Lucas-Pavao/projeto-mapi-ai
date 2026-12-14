"""
Fase 1 — sensibilidade do intervalo seco (3, 6 e 12 h): itens 3 a 5 da fase 0 lado a lado, e o teste do ADR 0017.

Teste do ADR 0017 (api, "Condições que reabririam a decisão"): se a taxa de chegada (eventos por ano) muda mais de 30%
entre 3 h e 12 h, o intervalo precisa de justificativa física (tempo de esvaziamento da galeria e do canal).
Mudança = (taxa com 3 h − taxa com 12 h) / taxa com 3 h. A taxa sai com dois mínimos: sem mínimo (só >= 0,2 mm, como na
fase 0) e com o mínimo do ADR 0017 (1,0 mm).

Não escolhe o intervalo. Saídas: saida/sensibilidade_intervalo_seco.csv (uma linha por número, uma coluna por intervalo)
e saida/teste_adr0017.json.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

import comum as K
import eventos as E

LIMITE_ADR = 0.30


def intervalo_antes(ev: pd.DataFrame) -> pd.Series:
    """Horas não molhadas entre o fim do evento anterior e o início deste (sem conferir lacuna)."""
    return (ev.ini_i - ev.fim_i.shift() - 1).dropna()


def linha(s, g, anos) -> dict:
    ev = E.detectar(s, g)
    ev1 = ev[ev.total_mm >= 1.0]
    o = {"eventos_ano_min0_2": len(ev) / anos, "eventos_ano_min1": len(ev1) / anos,
         "duracao_media_h_min1": ev1.duracao_h.mean(), "seco_antes_medio_h_min1": intervalo_antes(ev1).mean(),
         "total_medio_mm_min1": ev1.total_mm.mean()}
    for k, v in E.resumo(ev, anos).items():
        if k not in ("eventos", "eventos_ano"):
            o[f"ev_{k}"] = v
    a = pd.read_csv(K.SAIDA / f"acumulado_gap{g}.csv").set_index("x_mm")
    for x in a.index:
        o[f"acum_X{x}_eventos_ano"] = a.loc[x, "eventos_ano"]
        o[f"acum_X{x}_frac_chega_80"] = a.loc[x, "frac_chega_y"]
        o[f"acum_X{x}_h_ate_80_mediana"] = a.loc[x, "h_ate_y_mediana"]
    p = pd.read_csv(K.SAIDA / f"proximas4h_gap{g}.csv").set_index("faixa_mm")
    for f in p.index:
        o[f"prox4h_{f}_horas_ano"] = p.loc[f, "horas_ano"]
        o[f"prox4h_{f}_p50"] = p.loc[f, "p50_mm"]
        o[f"prox4h_{f}_p90"] = p.loc[f, "p90_mm"]
    r = pd.read_csv(K.SAIDA / f"regras_gap{g}.csv").set_index("regra")
    for nome in r.index:
        o[f"regra_{nome}_dias_ano"] = r.loc[nome, "dias_ano"]
        o[f"regra_{nome}_pegos_de_5"] = r.loc[nome, "alagamentos_pegos_de_5"]
    return o


def main(gaps=(3, 6, 12)):
    s = K.ler_serie_hora()
    anos = s.mm.notna().sum() / K.HORAS_ANO
    cols = {f"gap_{g}h": linha(s, g, anos) for g in gaps}
    t = pd.DataFrame(cols)
    t.index.name = "numero"
    t = t.reset_index()
    K.gravar(t, "sensibilidade_intervalo_seco.csv", float_format="%.4f")
    teste = {}
    for m in ("eventos_ano_min0_2", "eventos_ano_min1"):
        a, b = cols["gap_3h"][m], cols["gap_12h"][m]
        mud = (a - b) / a
        teste[m] = {"gap_3h": round(a, 2), "gap_6h": round(cols["gap_6h"][m], 2), "gap_12h": round(b, 2),
                    "mudanca_3h_para_12h": round(mud, 3), "passa_de_30pct": bool(abs(mud) > LIMITE_ADR)}
    teste["regra"] = ("ADR 0017: mudança da taxa de chegada entre 3 h e 12 h > 30% exige justificativa física do "
                      "intervalo seco (tempo de esvaziamento da galeria e do canal).")
    K.gravar_texto(json.dumps(teste, indent=1, ensure_ascii=False) + "\n", "teste_adr0017.json")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(t.round(2).to_string(index=False))
    print(json.dumps(teste, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(tuple(int(a) for a in sys.argv[1:]) or (3, 6, 12))
