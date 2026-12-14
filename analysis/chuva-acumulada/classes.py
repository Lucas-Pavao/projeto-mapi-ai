"""
Fase 0, item 2 — classe de cada hora válida, episódios e matriz de transição.

- Classe: seco < 0,2 mm; fraca [0,2; 5); média [5; 25,15); forte >= 25,15 (comum.CORTES).
- Episódio: horas seguidas, todas válidas, na mesma classe. Hora inválida fecha o episódio.
- Transição: só entre duas horas válidas consecutivas (t e t + 1 h).
- Por ano = contagem / anos válidos (horas válidas / 8 766).

Saídas: classes.csv (uma linha por classe), transicoes.csv (contagem e probabilidade, de → para).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import comum as K


def episodios(s: pd.DataFrame) -> pd.DataFrame:
    """Episódios: classe, início, número de horas."""
    c = s["classe"].fillna("")
    hora = s.t.diff().ne(pd.Timedelta("1h"))
    novo = c.ne(c.shift()) | c.eq("") | hora
    g = novo.cumsum()
    ep = s[c.ne("")].groupby(g[c.ne("")]).agg(classe=("classe", "first"), inicio=("t", "first"), horas=("t", "size"))
    return ep.reset_index(drop=True)


def tabela_classes(s: pd.DataFrame, ep: pd.DataFrame, anos: float) -> pd.DataFrame:
    linhas = []
    for c in K.CLASSES:
        h = s[s.classe == c]
        d = ep[ep.classe == c].horas
        linhas.append({
            "classe": c,
            "horas": len(h), "horas_ano": len(h) / anos,
            "episodios": len(d), "episodios_ano": len(d) / anos,
            "duracao_media_h": d.mean(), "duracao_mediana_h": d.median(), "duracao_p90_h": d.quantile(0.9),
            "duracao_cv": d.std(ddof=0) / d.mean(),
            "mm_h_medio": h.mm.mean(), "mm_h_p90": h.mm.quantile(0.9),
            "max10_medio": h.max10.mean(), "max10_p90": h.max10.quantile(0.9),
        })
    return pd.DataFrame(linhas)


def transicoes(s: pd.DataFrame) -> pd.DataFrame:
    a, b = s.classe, s.classe.shift(-1)
    ok = a.notna() & b.notna() & (s.t.shift(-1) - s.t).eq(pd.Timedelta("1h"))
    cont = pd.crosstab(a[ok], b[ok]).reindex(index=K.CLASSES, columns=K.CLASSES, fill_value=0)
    prob = cont.div(cont.sum(axis=1), axis=0)
    out = []
    for de in K.CLASSES:
        for para in K.CLASSES:
            out.append({"de": de, "para": para, "contagem": int(cont.loc[de, para]), "probabilidade": prob.loc[de, para]})
    return pd.DataFrame(out)


def main():
    s = K.ler_serie_hora()
    s["classe"] = K.classe(s.mm)
    anos = s.mm.notna().sum() / K.HORAS_ANO
    ep = episodios(s)
    tc = tabela_classes(s, ep, anos)
    tr = transicoes(s)
    K.gravar(tc, "classes.csv", float_format="%.4f")
    K.gravar(tr, "transicoes.csv", float_format="%.4f")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(f"anos válidos: {anos:.3f}")
        print(tc.round(3).to_string(index=False))
        print(tr.pivot(index="de", columns="para", values="probabilidade").loc[list(K.CLASSES), list(K.CLASSES)]
              .round(4).to_string())


if __name__ == "__main__":
    main()
