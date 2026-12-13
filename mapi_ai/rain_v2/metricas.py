"""
Métricas por janela do rain_v2 (fase 6.3 do plano). Funções puras sobre arrays; NaN no alvo ou na previsão tira a
linha da conta. Testes em tests/test_rain_v2_metricas.py.

- pinball e CRPS para os quantis;
- Brier e BSS contra uma referência (a climatologia);
- POD, FAR, CSI e SEDI num limiar de probabilidade;
- diagrama de confiabilidade;
- antecedência do primeiro aviso nos eventos;
- IC 95% por bootstrap em blocos de dias.

Referências: SEDI de Ferro e Stephenson (2011), Weather and Forecasting 26(5):699-713, eq. 2. CRPS por quantis:
CRPS = 2 x integral do pinball em [0, 1] (Gneiting e Raftery 2007, eq. 22 em diante); com poucos quantis a média dos
pinballs vezes 2 é uma aproximação, e é a mesma para todos os modelos comparados (todos dão P10, P50 e P90). Para uma
previsão de valor único (todos os quantis iguais) ela dá exatamente o erro absoluto, que é o CRPS dessa previsão.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _ok(*arrs) -> np.ndarray:
    m = np.ones(len(arrs[0]), bool)
    for a in arrs:
        m &= ~np.isnan(np.asarray(a, float))
    return m


# ------------------------------------------------------------------------------------------------- quantis
def pinball(y, q, a: float) -> np.ndarray:
    """Perda de quantil por linha (NaN onde falta)."""
    d = np.asarray(y, float) - np.asarray(q, float)
    return np.maximum(a * d, (a - 1) * d)


def pinball_medio(y, Q: np.ndarray, niveis) -> np.ndarray:
    """Média dos pinballs dos níveis, por linha. Q: linhas x níveis."""
    Q = np.asarray(Q, float)
    return np.mean([pinball(y, Q[:, i], a) for i, a in enumerate(niveis)], axis=0)


def crps_quantis(y, Q: np.ndarray, niveis) -> np.ndarray:
    """CRPS aproximado por 2 x pinball médio, por linha (ver docstring do módulo)."""
    return 2.0 * pinball_medio(y, Q, niveis)


def ordenar_quantis(Q: np.ndarray) -> np.ndarray:
    """Quantis ordenados depois da predição (plano, fase 7): evita P10 > P50."""
    return np.sort(np.asarray(Q, float), axis=1)


def cobertura(y, lo, hi) -> float:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    ok = _ok(y, lo, hi)
    return float(((y[ok] >= lo[ok]) & (y[ok] <= hi[ok])).mean()) if ok.any() else float("nan")


# ------------------------------------------------------------------------------------------------- probabilidade
def brier(p, e) -> float:
    p, e = np.asarray(p, float), np.asarray(e, float)
    ok = _ok(p, e)
    return float(np.mean((p[ok] - e[ok]) ** 2)) if ok.any() else float("nan")


def bss(p, e, p_ref) -> float:
    """1 - Brier / Brier da referência, nas mesmas linhas."""
    p, e, r = np.asarray(p, float), np.asarray(e, float), np.asarray(p_ref, float)
    ok = _ok(p, e, r)
    br = brier(r[ok], e[ok])
    return float(1.0 - brier(p[ok], e[ok]) / br) if br > 0 else float("nan")


def contingencia(p, e, limiar: float) -> dict:
    """Tabela 2 x 2 com aviso = p >= limiar."""
    p, e = np.asarray(p, float), np.asarray(e, float)
    ok = _ok(p, e)
    a, o = p[ok] >= limiar, e[ok] >= 0.5
    return {"acertos": int((a & o).sum()), "falsos": int((a & ~o).sum()), "perdidos": int((~a & o).sum()),
            "negativos": int((~a & ~o).sum())}


def escores(t: dict) -> dict:
    """POD, FAR (razão de falsos alarmes), CSI e SEDI. SEDI fica NaN se H ou F é 0 ou 1 (log indefinido)."""
    h, f, m, n = t["acertos"], t["falsos"], t["perdidos"], t["negativos"]
    pod = h / (h + m) if h + m else float("nan")
    far = f / (h + f) if h + f else float("nan")
    csi = h / (h + f + m) if h + f + m else float("nan")
    F = f / (f + n) if f + n else float("nan")
    if np.isnan(pod) or np.isnan(F) or pod in (0.0, 1.0) or F in (0.0, 1.0):
        sedi = float("nan")
    else:
        lF, lH, l1F, l1H = np.log(F), np.log(pod), np.log(1 - F), np.log(1 - pod)
        sedi = float((lF - lH - l1F + l1H) / (lF + lH + l1F + l1H))
    return {"pod": pod, "far": far, "csi": csi, "taxa_falso_alarme": F, "sedi": sedi}


def confiabilidade(p, e, bins: int = 10) -> list[dict]:
    """Diagrama de confiabilidade: faixas iguais em [0, 1]; por faixa, n, p média e frequência observada."""
    p, e = np.asarray(p, float), np.asarray(e, float)
    ok = _ok(p, e)
    p, e = p[ok], e[ok]
    k = np.clip((p * bins).astype(int), 0, bins - 1)
    out = []
    for i in range(bins):
        s = k == i
        out.append({"faixa": [i / bins, (i + 1) / bins], "n": int(s.sum()),
                    "p_media": float(p[s].mean()) if s.any() else None,
                    "frequencia": float(e[s].mean()) if s.any() else None})
    return out


# ------------------------------------------------------------------------------------------------- eventos
def eventos(inicio: pd.Series, separacao: pd.Timedelta) -> pd.DataFrame:
    """
    Agrupa instantes de início de período com chuva forte (ordenados) em eventos: dois inícios a menos de `separacao`
    um do outro são o mesmo evento. Devolve o início de cada evento (o primeiro período forte).
    """
    s = pd.Series(pd.to_datetime(inicio, utc=True)).sort_values().reset_index(drop=True)
    if s.empty:
        return pd.DataFrame({"inicio": pd.Series([], dtype="datetime64[ns, UTC]")})
    novo = s.diff().isna() | (s.diff() >= separacao)
    return pd.DataFrame({"inicio": s[novo].reset_index(drop=True)})


def antecedencia(t: pd.Series, aviso: np.ndarray, inicio_eventos: pd.Series, busca: pd.Timedelta) -> pd.DataFrame:
    """
    Para cada evento com início T, o primeiro aviso emitido em [T - busca, T]: antecedência = T - t_aviso, em min.
    Sem aviso nessa faixa, o evento é perdido (antecedência NaN). `t` são as emissões e `aviso` o booleano de cada uma.
    """
    t = pd.to_datetime(pd.Series(t), utc=True).dt.as_unit("ns").reset_index(drop=True)
    av = np.asarray(aviso, bool)
    ta = np.sort(t[av].astype("int64").to_numpy())
    b = int(pd.Timedelta(busca).value)
    rows = []
    for T in pd.to_datetime(pd.Series(inicio_eventos), utc=True).dt.as_unit("ns"):
        i = np.searchsorted(ta, T.value - b, side="left")
        if i < len(ta) and ta[i] <= T.value:
            ti = pd.Timestamp(int(ta[i]), unit="ns", tz="UTC")
            rows.append({"inicio": T, "primeiro_aviso": ti, "antecedencia_min": (T - ti).total_seconds() / 60})
        else:
            rows.append({"inicio": T, "primeiro_aviso": pd.NaT, "antecedencia_min": np.nan})
    return pd.DataFrame(rows)


def antecedencia_mediana(lead_min) -> float:
    """Mediana com o evento perdido contado como a pior antecedência possível (-inf): perder evento puxa a mediana."""
    v = np.asarray(lead_min, float)
    if not len(v):
        return float("nan")
    return float(np.median(np.where(np.isnan(v), -np.inf, v)))


# ------------------------------------------------------------------------------------------------- bootstrap
def dias(t) -> np.ndarray:
    return pd.to_datetime(pd.Series(t), utc=True).dt.floor("D").astype("int64").to_numpy()


def bootstrap_media(perda, blocos, n: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Média e IC 95% de uma perda por linha, reamostrando blocos de dia inteiros."""
    perda = np.asarray(perda, float)
    ok = ~np.isnan(perda)
    g = pd.DataFrame({"v": perda[ok], "b": np.asarray(blocos)[ok]}).groupby("b").v.agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    if not len(s):
        return float("nan"), float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, len(s), size=(n, len(s)))
    v = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    return float(s.sum() / c.sum()), float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def bootstrap_ganho(perda_base, perda_modelo, blocos, n: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """
    Ganho relativo 1 - perda_modelo / perda_base (ex.: ganho de pinball sobre a persistência), com IC 95% por blocos de
    dia, pareado (as mesmas linhas nos dois). Positivo = o modelo erra menos.
    """
    a, b = np.asarray(perda_base, float), np.asarray(perda_modelo, float)
    ok = ~np.isnan(a) & ~np.isnan(b)
    g = pd.DataFrame({"a": a[ok], "b": b[ok], "k": np.asarray(blocos)[ok]}).groupby("k")[["a", "b"]].sum()
    sa, sb = g.a.to_numpy(), g.b.to_numpy()
    if not len(sa) or sa.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, len(sa), size=(n, len(sa)))
    A, B = sa[idx].sum(axis=1), sb[idx].sum(axis=1)
    v = 1.0 - B / np.where(A > 0, A, np.nan)
    return float(1.0 - sb.sum() / sa.sum()), float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))


def bootstrap_bss(p, e, p_ref, blocos, n: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """BSS com IC 95% por blocos de dia."""
    p, e, r = (np.asarray(x, float) for x in (p, e, p_ref))
    ok = _ok(p, e, r)
    return bootstrap_ganho((r[ok] - e[ok]) ** 2, (p[ok] - e[ok]) ** 2, np.asarray(blocos)[ok], n, seed)
