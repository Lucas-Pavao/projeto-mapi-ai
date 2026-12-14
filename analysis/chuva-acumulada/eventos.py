"""
Fase 0, item 3 — eventos de chuva na série horária de Ibura.

- Hora molhada: >= 0,2 mm. Hora inválida (NaN) ou seca não é molhada.
- Evento: horas molhadas. Começa outro evento quando duas horas molhadas seguidas ficam mais de `gap` horas separadas
  (fim a fim), isto é, com `gap` ou mais horas não molhadas entre elas (secas ou inválidas). É a regra do
  `RainEventDetector` da api com dryGapHours = gap, sem mínimo de mm.
- Por evento: início e fim (fim da primeira e da última hora molhada, UTC), total, duração (horas da primeira à última
  hora molhada, inclusive), pico horário, classe da primeira hora, horas até o pico (índice do pico menos o do início),
  mm antes do pico (soma das horas do evento antes da hora de pico), horas inválidas dentro do evento e se teve hora forte.

Uso: python analysis/chuva-acumulada/eventos.py [gap ...]   (padrão: 3). Grava saida/eventos_gap<gap>.csv.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import comum as K


def detectar(s: pd.DataFrame, gap: int = 3) -> pd.DataFrame:
    """Uma linha por evento. `s`: série horária contígua com t (fim da hora) e mm (NaN = inválida)."""
    mm = s.mm.to_numpy()
    molhada = np.nan_to_num(mm, nan=0.0) >= K.MOLHADA_MM
    idx = np.flatnonzero(molhada)
    if len(idx) == 0:
        return pd.DataFrame()
    quebra = np.diff(idx) > gap
    grupo = np.concatenate([[0], np.cumsum(quebra)])
    linhas = []
    for g in np.unique(grupo):
        ii = idx[grupo == g]
        a, b = ii[0], ii[-1]
        v = mm[a:b + 1]
        vz = np.nan_to_num(v, nan=0.0)
        p = int(np.argmax(vz))
        linhas.append({
            "ini_i": a, "fim_i": b,
            "inicio": s.t.iat[a], "fim": s.t.iat[b],
            "total_mm": float(vz.sum()),
            "duracao_h": int(b - a + 1),
            "pico_mm_h": float(vz[p]),
            "classe_inicio": K.classe(pd.Series([vz[0]])).iat[0],
            "horas_ate_pico": p,
            "mm_antes_pico": float(vz[:p].sum()),
            "horas_invalidas": int(np.isnan(v).sum()),
            "tem_forte": bool((vz >= K.CORTES[2]).any()),
        })
    return pd.DataFrame(linhas)


def resumo(ev: pd.DataFrame, anos: float) -> dict:
    g80 = ev[ev.total_mm >= 80]
    fortes = ev[ev.tem_forte]
    return {
        "eventos": len(ev), "eventos_ano": len(ev) / anos,
        "ev80": len(g80), "ev80_ano": len(g80) / anos,
        "ev80_duracao_media_h": g80.duracao_h.mean(),
        "ev80_frac_inicio_fraca": (g80.classe_inicio == "fraca").mean(),
        "ev80_frac_com_forte": g80.tem_forte.mean(),
        "com_forte": len(fortes), "com_forte_inicio_fraca": int((fortes.classe_inicio == "fraca").sum()),
        "com_forte_mediana_h_ate_pico": fortes.horas_ate_pico.median(),
        "com_forte_mediana_mm_antes_pico": fortes.mm_antes_pico.median(),
    }


def main(gaps):
    s = K.ler_serie_hora()
    anos = s.mm.notna().sum() / K.HORAS_ANO
    for g in gaps:
        ev = detectar(s, g)
        out = ev.drop(columns=["ini_i", "fim_i"]).copy()
        for c in ("inicio", "fim"):
            out[c] = out[c].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        K.gravar(out, f"eventos_gap{g}.csv", float_format="%.3f")
        print(f"gap={g} h:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in resumo(ev, anos).items()})


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [3])
