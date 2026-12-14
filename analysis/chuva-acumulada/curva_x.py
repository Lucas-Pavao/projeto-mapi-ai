"""
Onda 21, fase 4 — insumos da emenda 2027 (R-ACUM). Nada aqui usa rótulo.

1. curva_x.csv: dias por ano em que a R-ACUM liga ("acumulado do evento >= X"), para X de 20 a 150 mm e intervalo seco
   de 3, 6 e 12 h. Com a frequência-alvo k x N_rel (dias por ano com relato em Ibura), o X sai desta curva.
2. controles_negativos.csv: dias locais com 15 a 40 mm no ponto (as 24 horas válidas; regra dos controles negativos da
   validação, seção 3) e em quantos deles a R-ACUM liga.
4. d1_partes.csv: a regra de decisão D1 ("R60 móvel ou R-ACUM", decisão do Lucas de 14/12/2026), com intervalo seco de
   6 h: dias por ano em que liga só a R60, só a R-ACUM, as duas e a união; fração dos controles negativos em cada parte;
   e, nos 5 dias de alagamento (CIRCULAR, dia D ou D-1), quais partes ligam. É descrição: não escolhe X.
3. janela_x_dias_alagamento.csv: nos 5 dias de alagamento (CONFERÊNCIA CIRCULAR), o evento com mais chuva na janela de
   24 h do dia e a hora UTC (fim da hora) em que o acumulado dele passa X. Só mostra o atraso estrutural da regra; não escolhe X.

Mesmas convenções de regras.py (dia local = dia do fim da hora; liga da hora que cruza X até o fim do evento).
Uso: python analysis/chuva-acumulada/curva_x.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import comum as K
import eventos as E
import acumulado as A
from regras import dia_local

GAPS = (3, 6, 12)
XS = tuple(range(20, 155, 5))
XS_CONTROLE = (20, 30, 40, 50, 60, 80, 90)
XS_D1 = (40, 60, 80, 90)
GAP_D1 = 6
XS_JANELA = (30, 40, 50, 60, 80)


def dias_liga(s, he, x) -> set:
    h = he[he.acum >= x - 1e-9]
    return set(dia_local(s.t.iloc[h.i.to_numpy()]))


def dias_controle(s) -> pd.DataFrame:
    d = pd.DataFrame({"dia": dia_local(s.t), "mm": s.mm})
    g = d.groupby("dia").agg(validas=("mm", "count"), horas=("mm", "size"), mm=("mm", "sum"))
    g = g[(g.validas == 24) & (g.horas == 24)]
    return g[(g.mm >= 15) & (g.mm <= 40)]


def main():
    s = K.ler_serie_hora()
    anos = s.mm.notna().sum() / K.HORAS_ANO
    ctrl = dias_controle(s)
    alag = [pd.Timestamp(d).date() for d in K.DIAS_ALAGAMENTO]
    curva, cont, jan = [], [], []
    for g in GAPS:
        ev = E.detectar(s, g)
        he = A.horas_do_evento(s, ev)
        for x in XS:
            ds = dias_liga(s, he, x)
            curva.append({"gap_h": g, "x_mm": x, "dias": len(ds), "dias_ano": len(ds) / anos})
        for x in XS_CONTROLE:
            ds = dias_liga(s, he, x)
            n = int(sum(d in ds for d in ctrl.index))
            cont.append({"gap_h": g, "x_mm": x, "dias_controle": len(ctrl), "controle_por_ano": len(ctrl) / anos,
                         "liga_no_controle": n, "fracao": n / len(ctrl)})
        # janela: o evento com mais chuva dentro da janela de 24 h do dia D (horas com fim em (D-1 15h, D 15h] UTC,
        # a mesma de dias_alagamento.py); hora UTC em que o acumulado dele passa X
        mm0 = np.nan_to_num(s.mm.to_numpy(), nan=0.0)
        for d in alag:
            fim = pd.Timestamp(d).tz_localize("UTC") + pd.Timedelta("15h")
            dentro = ((s.t > fim - pd.Timedelta("24h")) & (s.t <= fim)).to_numpy()
            soma = {k: mm0[e.ini_i:e.fim_i + 1][dentro[e.ini_i:e.fim_i + 1]].sum() for k, e in enumerate(ev.itertuples())
                    if dentro[e.ini_i:e.fim_i + 1].any()}
            if not soma:
                continue
            k = max(soma, key=soma.get)
            e = ev.iloc[k]
            hk = he[he.evento == k]
            linha = {"gap_h": g, "dia": str(d), "inicio_evento": e.inicio, "fim_evento": e.fim,
                     "total_mm": round(e.total_mm, 2), "conferencia": "circular"}
            for x in XS_JANELA:
                c = hk[hk.acum >= x - 1e-9]
                linha[f"cruza_{x}mm"] = s.t.iat[int(c.i.iat[0])] if len(c) else None
            jan.append(linha)
    mov = K.ler_movel60()
    r60 = set(dia_local(mov.t[mov.mm >= 25.15]))
    n = int(sum(d in r60 for d in ctrl.index))
    cont.append({"gap_h": "-", "x_mm": "R60_movel", "dias_controle": len(ctrl), "controle_por_ano": len(ctrl) / anos,
                 "liga_no_controle": n, "fracao": n / len(ctrl)})
    # D1: partes da união R60 móvel ou R-ACUM (G = 6 h)
    he6 = A.horas_do_evento(s, E.detectar(s, GAP_D1))
    d1 = []
    cset = set(ctrl.index)
    for x in XS_D1:
        ra = dias_liga(s, he6, x)
        partes = {"so_r60": r60 - ra, "so_racum": ra - r60, "as_duas": r60 & ra, "uniao": r60 | ra}
        linha = {"gap_h": GAP_D1, "x_mm": x}
        for nome, ds in partes.items():
            linha[f"{nome}_dias_ano"] = len(ds) / anos
            linha[f"{nome}_frac_controle"] = len(ds & cset) / len(ctrl)
        for nome, ds in (("r60", r60), ("racum", ra)):
            linha[f"alag_{nome}"] = ";".join(str(d) for d in alag if d in ds or (d - pd.Timedelta(days=1)) in ds)
        linha["conferencia_alag"] = "circular"
        d1.append(linha)
    K.gravar(pd.DataFrame(d1), "d1_partes.csv", float_format="%.4f")
    print(pd.DataFrame(d1).round(3).to_string(index=False))
    K.gravar(pd.DataFrame(curva), "curva_x.csv", float_format="%.4f")
    K.gravar(pd.DataFrame(cont), "controles_negativos.csv", float_format="%.4f")
    K.gravar(pd.DataFrame(jan), "janela_x_dias_alagamento.csv")
    c = pd.DataFrame(curva)
    print(c.pivot(index="x_mm", columns="gap_h", values="dias_ano").round(2).to_string())
    print(pd.DataFrame(cont).round(3).to_string(index=False))
    print(pd.DataFrame(jan).to_string(index=False))


if __name__ == "__main__":
    main()
