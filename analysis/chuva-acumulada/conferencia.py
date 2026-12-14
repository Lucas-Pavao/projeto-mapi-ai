"""
Fase 0 — confere os números obtidos contra os números de referência do Lucas (prompt da onda 21, 14/12/2026; dado até
16/11/2026). Lê as saídas dos itens 1 a 6 (rode `rodar_tudo.py` antes) e grava saida/conferencia_fase0.csv com
referência, obtido e diferença relativa. Diferença acima de 5% sai marcada para explicação.
"""
from __future__ import annotations

import json

import pandas as pd

import comum as K
import eventos as E

REF = {
    # série
    ("serie", "fracao_valida_pct"): 95.8, ("serie", "anos_validos"): 4.99,
    ("serie", "pct_areias"): 72, ("serie", "pct_imbiribeira"): 17, ("serie", "pct_lagoa_encantada"): 8,
    # classes: horas/ano; episódios/ano; duração média; mm/h médio e P90; CV
    ("classes", "seco_horas_ano"): 7616, ("classes", "seco_episodios_ano"): 535, ("classes", "seco_duracao_media_h"): 14.2,
    ("classes", "fraca_horas_ano"): 1043, ("classes", "fraca_episodios_ano"): 553, ("classes", "fraca_duracao_media_h"): 1.9,
    ("classes", "fraca_mm_h_medio"): 1.1, ("classes", "fraca_mm_h_p90"): 2.8,
    ("classes", "media_horas_ano"): 104, ("classes", "media_episodios_ano"): 72, ("classes", "media_duracao_media_h"): 1.4,
    ("classes", "media_mm_h_medio"): 8.9, ("classes", "media_mm_h_p90"): 15.0,
    ("classes", "forte_horas_ano"): 3.0, ("classes", "forte_episodios_ano"): 2.8, ("classes", "forte_duracao_media_h"): 1.1,
    ("classes", "forte_mm_h_medio"): 31.6, ("classes", "forte_mm_h_p90"): 37.5,
    ("classes", "seco_duracao_cv"): 2.0, ("classes", "fraca_duracao_cv"): 1.67, ("classes", "media_duracao_cv"): 0.74,
    # transições
    **{("transicoes", f"{a}->{b}"): v for a, linha in {
        "seco": (0.931, 0.066, 0.003, 0.0001), "fraca": (0.484, 0.471, 0.044, 0.001),
        "media": (0.188, 0.491, 0.306, 0.016), "forte": (0.0, 0.333, 0.600, 0.067)}.items()
       for b, v in zip(K.CLASSES, linha)},
    # eventos
    ("eventos", "ev80_ano"): 4.0, ("eventos", "ev80_duracao_media_h"): 41, ("eventos", "ev80_frac_inicio_fraca"): 0.85,
    ("eventos", "ev80_frac_com_forte"): 0.40, ("eventos", "com_forte"): 14, ("eventos", "com_forte_inicio_fraca"): 11,
    ("eventos", "com_forte_mediana_h_ate_pico"): 14, ("eventos", "com_forte_mediana_mm_antes_pico"): 40,
    # acumulado
    **{("acumulado", f"X{x}_{c}"): v for x, (a, b, m) in {
        20: (24.9, 0.16, 9), 30: (14.0, 0.29, 7), 40: (11.6, 0.34, 6), 50: (7.6, 0.53, 4), 60: (5.8, 0.69, 2)}.items()
       for c, v in (("eventos_ano", a), ("frac_chega_y", b), ("h_ate_y_mediana", m))},
    # próximas 4 h
    **{("proximas4h", f"{f}_{c}"): v for f, (h, p50, p90) in {
        "0-10": (986, 0.8, 7.9), "10-30": (233, 2.8, 16.7), "30-60": (85, 4.4, 27.3), ">=60": (110, 2.6, 18.7)}.items()
       for c, v in (("horas_ano", h), ("p50_mm", p50), ("p90_mm", p90))},
    # regras
    ("regras", "6h_25mm_dias_ano"): 15.6, ("regras", "6h_25mm_pegos"): 5,
    ("regras", "evento_40mm_dias_ano"): 16.8, ("regras", "evento_40mm_pegos"): 5,
    ("regras", "evento_50mm_dias_ano"): 12.4, ("regras", "evento_50mm_pegos"): 5,
    ("regras", "evento_60mm_dias_ano"): 10.0, ("regras", "evento_60mm_pegos"): 5,
    ("regras", "evento_80mm_dias_ano"): 7.4, ("regras", "evento_80mm_pegos"): 5,
    ("regras", "R60_hora_cheia_dias_ano"): 2.84,
    ("regras", "R60_movel_pegos"): 2,
    # dias de alagamento: 24 h; pico horário; móvel 60; máximo 10 min
    **{("dias", f"{d}_{c}"): v for d, vals in {
        "2022-05-25": (151.6, 18.0, 24.8, 12.4), "2022-05-28": (214.8, 30.8, 43.8, 12.0),
        "2025-02-06": (128.6, 8.4, 8.4, 1.6), "2025-05-15": (80.3, 11.8, 11.8, 3.0),
        "2026-04-24": (94.8, 22.6, 34.8, 10.6)}.items()
       for c, v in zip(("total_24h", "pico_horario", "max_movel_60", "max_10min"), vals)},
}


def obtidos() -> dict:
    o = {}
    meta = json.loads((K.SAIDA / "serie_hora.json").read_text())
    o[("serie", "fracao_valida_pct")] = meta["fracao_valida"] * 100
    o[("serie", "anos_validos")] = meta["anos_validos"]
    pct = meta["estacao_pct"]
    o[("serie", "pct_areias")], o[("serie", "pct_imbiribeira")] = pct["261160621A"], pct["261160609A"]
    o[("serie", "pct_lagoa_encantada")] = pct["261160606G"]
    c = pd.read_csv(K.SAIDA / "classes.csv").set_index("classe")
    for cl in K.CLASSES:
        for col in ("horas_ano", "episodios_ano", "duracao_media_h", "mm_h_medio", "mm_h_p90", "duracao_cv"):
            o[("classes", f"{cl}_{col}")] = c.loc[cl, col]
    t = pd.read_csv(K.SAIDA / "transicoes.csv")
    for r in t.itertuples():
        o[("transicoes", f"{r.de}->{r.para}")] = r.probabilidade
    s = K.ler_serie_hora()
    anos = s.mm.notna().sum() / K.HORAS_ANO
    for k, v in E.resumo(E.detectar(s, 3), anos).items():
        o[("eventos", k)] = v
    a = pd.read_csv(K.SAIDA / "acumulado_gap3.csv").set_index("x_mm")
    for x in a.index:
        for col in ("eventos_ano", "frac_chega_y", "h_ate_y_mediana"):
            o[("acumulado", f"X{x}_{col}")] = a.loc[x, col]
    p = pd.read_csv(K.SAIDA / "proximas4h_gap3.csv").set_index("faixa_mm")
    for f in p.index:
        for col in ("horas_ano", "p50_mm", "p90_mm"):
            o[("proximas4h", f"{f}_{col}")] = p.loc[f, col]
    rg = pd.read_csv(K.SAIDA / "regras_gap3.csv").set_index("regra")
    for r in rg.index:
        o[("regras", f"{r}_dias_ano")] = rg.loc[r, "dias_ano"]
        o[("regras", f"{r}_pegos")] = rg.loc[r, "alagamentos_pegos_de_5"]
    d = pd.read_csv(K.SAIDA / "dias_alagamento.csv").set_index("dia")
    for dia in d.index:
        for col in ("total_24h", "pico_horario", "max_movel_60", "max_10min"):
            o[("dias", f"{dia}_{col}")] = d.loc[dia, col]
    return o


def main():
    o = obtidos()
    linhas = []
    for (grupo, nome), ref in REF.items():
        v = float(o.get((grupo, nome), float("nan")))
        dif = (v - ref) / ref * 100 if ref else (0.0 if abs(v) < 5e-4 else float("inf"))
        linhas.append({"grupo": grupo, "numero": nome, "referencia": ref, "obtido": round(v, 4),
                       "dif_pct": round(dif, 1), "acima_5pct": abs(dif) > 5})
    t = pd.DataFrame(linhas)
    K.gravar(t, "conferencia_fase0.csv")
    print(t.to_string(index=False))
    print(f"\n{len(t)} números; {int(t.acima_5pct.sum())} acima de 5%")


if __name__ == "__main__":
    main()
