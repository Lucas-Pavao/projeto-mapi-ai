"""
Contas puras do acumulado da modelagem da galeria (METODO-ACUMULADO.md, na api).

Janelas móveis com validade de 90% dos passos de 10 min, eventos por intervalo seco (regra do RainEventDetector da api),
acumulado do evento em curso, dia do calendário e dia operacional (07h–07h), POD/FAR com Clopper–Pearson e limiar pareado.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta

PASSOS_HORA = 6
VALIDADE = 0.9
TZ = "America/Recife"
CORTE_MODERADA = 5.0
CORTE_FORTE = 25.15


def horas_de_passos(passos_mm: pd.Series, fins_hora: pd.DatetimeIndex) -> pd.DataFrame:
    """
    `passos_mm`: mm por passo de 10 min, indexado pelo fim do passo; só os passos válidos aparecem (NaN também é lacuna).
    Devolve, por hora com fim em H: `mm` (soma dos passos válidos em (H − 1 h, H]) e `n` (quantos passos válidos, 0 a 6).
    """
    grade = pd.date_range(fins_hora.min() - pd.Timedelta("50min"), fins_hora.max(), freq="10min")
    p = passos_mm.reindex(grade)
    n = len(fins_hora)
    if len(p) != n * PASSOS_HORA:
        raise ValueError("fins_hora precisa ser horário e contínuo")
    v = p.to_numpy(dtype=float).reshape(n, PASSOS_HORA)
    tem = ~np.isnan(v)
    return pd.DataFrame({"mm": np.where(tem, v, 0.0).sum(axis=1), "n": tem.sum(axis=1)}, index=fins_hora)


def janela(h: pd.DataFrame, horas: int) -> tuple[pd.Series, pd.Series]:
    """
    Soma móvel de `horas` horas que termina em cada hora. Vale se >= 90% dos 6·horas passos forem válidos; o valor é a
    soma dos passos válidos, sem reescalar. Devolve (valor, fração válida).
    """
    s = h.mm.rolling(horas, min_periods=1).sum()
    frac = h.n.rolling(horas, min_periods=1).sum() / (PASSOS_HORA * horas)    # no começo da série faltam passos
    return s.where(frac >= VALIDADE - 1e-12), frac


def dia_de(t: pd.DatetimeIndex, versao: str) -> np.ndarray:
    """
    Dia local a que pertence o instante t (fim de hora: usa t − 1 ns).
    `calendario`: 00h–24h locais. `operacional`: 07h de D a 07h de D+1, rotulado pela data de início (D).
    """
    loc = (pd.DatetimeIndex(t) - pd.Timedelta("1ns")).tz_convert(TZ)
    if versao == "calendario":
        return np.asarray(loc.date)
    if versao == "operacional":
        return np.asarray((loc - pd.Timedelta("7h")).date)
    raise ValueError(versao)


def eventos(mm: np.ndarray, n_seco: int) -> pd.DataFrame:
    """
    Eventos numa série horária contígua. `mm`: NaN = hora inválida. Hora molhada: válida e > 0 mm.
    Novo evento quando há `n_seco` ou mais horas não molhadas (secas ou inválidas) entre duas molhadas.
    Devolve i_ini, i_fim (índices da primeira e da última hora molhada), total, max1h, max6h, horas_moderada,
    horas_forte, horas_invalidas.
    """
    mm = np.asarray(mm, dtype=float)
    molhada = np.nan_to_num(mm, nan=0.0) > 0
    idx = np.flatnonzero(molhada)
    cols = ["i_ini", "i_fim", "total_mm", "max1h_mm", "max6h_mm", "horas_moderada", "horas_forte", "horas_invalidas"]
    if len(idx) == 0:
        return pd.DataFrame(columns=cols)
    quebra = (np.diff(idx) - 1) >= n_seco
    ini = idx[np.r_[True, quebra]]
    fim = idx[np.r_[quebra, True]]
    linhas = []
    for a, b in zip(ini, fim):
        v = mm[a:b + 1]
        vz = np.nan_to_num(v, nan=0.0)
        m6 = pd.Series(vz).rolling(6, min_periods=1).sum().max()
        linhas.append((a, b, float(vz.sum()), float(vz.max()), float(m6),
                       int(((vz >= CORTE_MODERADA) & (vz < CORTE_FORTE)).sum()), int((vz >= CORTE_FORTE).sum()),
                       int(np.isnan(v).sum())))
    return pd.DataFrame(linhas, columns=cols)


def acumulado_em_curso(mm: np.ndarray, ev: pd.DataFrame, n_seco: int) -> np.ndarray:
    """
    Por hora: soma das horas do evento, do início até a hora. Depois da última hora molhada o evento segue aberto, com o
    total, até completar `n_seco` horas não molhadas (como `RainTableCalculator.currentEvent`); depois disso, 0.
    """
    mm = np.nan_to_num(np.asarray(mm, dtype=float), nan=0.0)
    out = np.zeros(len(mm))
    for a, b in zip(ev.i_ini, ev.i_fim):
        a, b = int(a), int(b)
        out[a:b + 1] = np.cumsum(mm[a:b + 1])
        out[b + 1:min(b + n_seco, len(mm))] = out[b]
    return out


def clopper_pearson(k: int, n: int, alfa: float = 0.05) -> tuple[float, float]:
    """Faixa exata de 95% para a proporção k/n. n = 0 → (nan, nan)."""
    if n == 0:
        return (np.nan, np.nan)
    lo = 0.0 if k == 0 else float(beta.ppf(alfa / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alfa / 2, k + 1, n - k))
    return lo, hi


def contar(alerta: np.ndarray, alagou: np.ndarray) -> dict:
    """Tabela de contingência do dia, com POD, FAR e as faixas de Clopper–Pearson."""
    alerta = np.asarray(alerta, bool)
    alagou = np.asarray(alagou, bool)
    ac = int((alerta & alagou).sum())
    fa = int((alerta & ~alagou).sum())
    pe = int((~alerta & alagou).sum())
    na = ac + fa
    nl = ac + pe
    pod_lo, pod_hi = clopper_pearson(ac, nl)
    far_lo, far_hi = clopper_pearson(fa, na)
    return {"alertas": na, "acertos": ac, "falsos": fa, "perdidos": pe,
            "POD": ac / nl if nl else np.nan, "POD_ic95_inf": pod_lo, "POD_ic95_sup": pod_hi,
            "FAR": fa / na if na else np.nan, "FAR_ic95_inf": far_lo, "FAR_ic95_sup": far_hi}


def sobrepoe(a: tuple[float, float], b: tuple[float, float]) -> bool:
    """As duas faixas se tocam? Faixa com NaN conta como sobreposta (não dá para separar)."""
    if any(np.isnan(x) for x in (*a, *b)):
        return True
    return not (a[1] < b[0] or b[1] < a[0])


def limiar_pareado(valores: np.ndarray, k: int) -> float:
    """O k-ésimo maior valor (o limiar '>=' que dá k alertas, ou alguns a mais em empate). k = 0 → +inf."""
    v = np.sort(np.asarray(valores, dtype=float)[~np.isnan(valores)])[::-1]
    if k <= 0 or len(v) == 0:
        return float("inf")
    return float(v[min(k, len(v)) - 1])


def faixa(v: float, cortes) -> str:
    """Rótulo da faixa de v nos cortes (ex.: 10, 20, ... → '<10', '10-20', ..., '>=50')."""
    if v is None or np.isnan(v):
        return ""
    c = list(cortes)
    if v < c[0]:
        return f"<{c[0]:g}"
    for a, b in zip(c[:-1], c[1:]):
        if v < b:
            return f"{a:g}-{b:g}"
    return f">={c[-1]:g}"
