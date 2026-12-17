"""
Contas puras da planilha da modelagem da galeria (SPN no Mercury). Sem banco e sem arquivo: o script
`scripts/planilha_modelagem.py` lê o banco e chama estas funções.

Método: projeto-mapi-api/docs/estudos/planilha-modelagem/METODO.md (escrito antes de rodar).

- Série de 10 min do ponto: como o `PointRain10MinComposer` da api (ADR 0037), bloco espalhado por igual nos passos de
  10 min que ele cobre; bloco sem tamanho ou com mais de 60 min sai.
- Hora válida só com os 6 passos com valor; hora rotulada pelo fim, UTC.
- Classes: SECA = 0; FRACA (0; 5); MODERADA [5; 25,15); FORTE >= 25,15 mm/h.
- Transições entre horas válidas seguidas; lacuna quebra a sequência.
- Fila M/M/1/K com K = 5.
- Maré: interpolação por cosseno entre extremos (CosineTideInterpolator da api).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

PASSO = pd.Timedelta("10min")
PASSOS_HORA = 6
MAX_BLOCO_MIN = 60
CLASSES = ("SECA", "FRACA", "MODERADA", "FORTE")
CORTE_MODERADA = 5.0
CORTE_FORTE = 25.15
HORAS_ANO = 8766.0
K_FILA = 5
DECIMAIS = 4


# ----------------------------------------------------------------------------------------------------------------------
# Série de 10 min e horas
# ----------------------------------------------------------------------------------------------------------------------
def minutos_do_bloco(ts: pd.Series, inicio: pd.Series, anterior: pd.Series) -> pd.Series:
    """Tamanho do bloco (min): início declarado se for antes do fim; senão a leitura anterior. NaN se desconhecido ou <= 0."""
    ts = pd.to_datetime(ts, utc=True)
    ini = pd.to_datetime(inicio, utc=True)
    ant = pd.to_datetime(anterior, utc=True)
    usa_ini = ini.notna() & (ini < ts)
    comeco = ini.where(usa_ini, ant)
    m = (ts - comeco).dt.total_seconds() / 60.0
    m = np.floor(m)          # Duration.toMinutes() trunca
    return m.where(m > 0)


def compor_passos(blocos: pd.DataFrame, metodo: str = "MAIS_PROXIMA") -> pd.DataFrame:
    """
    Passos de 10 min do ponto. `blocos`: canonical_id, km, ts (UTC, fim do bloco), minutos, mm, aceito (bool).
    Devolve um DataFrame indexado pelo fim do passo: mm, estacao, km, longo (bloco > 10 min), mm_longo (parte do mm
    que veio de bloco > 10 min), n_estacoes.
    Só aparecem os passos cobertos por alguma estação (o resto é lacuna).
    """
    b = blocos[blocos.aceito & blocos.minutos.notna() & (blocos.minutos <= MAX_BLOCO_MIN)].reset_index(drop=True)
    if b.empty:
        return pd.DataFrame(columns=["mm", "estacao", "km", "longo", "mm_longo", "n_estacoes"])
    b["fim"] = pd.to_datetime(b.ts, utc=True).dt.ceil(PASSO)
    b["n"] = np.maximum(1, np.ceil(b.minutos / 10.0)).astype(int)
    b["por"] = b.mm / b.n
    b["longo"] = b.minutos > 10
    b["por_longo"] = np.where(b.longo, b.por, 0.0)
    rep = b.loc[b.index.repeat(b.n)].copy()
    rep["k"] = rep.groupby(level=0).cumcount()
    rep["passo"] = rep.fim - rep.k * PASSO
    g = rep.groupby(["passo", "canonical_id"], sort=True).agg(mm=("por", "sum"), longo=("longo", "max"), km=("km", "min"),
                                                           mm_longo=("por_longo", "sum"))
    g = g.reset_index()
    n_est = g.groupby("passo").canonical_id.size()
    if metodo == "MAIS_PROXIMA":
        g = g.sort_values(["passo", "km", "canonical_id"])
    elif metodo == "MAXIMO":
        g = g.sort_values(["passo", "mm", "canonical_id"], ascending=[True, False, True])
    else:
        raise ValueError(f"método desconhecido: {metodo}")
    esc = g.drop_duplicates("passo", keep="first").set_index("passo")
    out = esc.rename(columns={"canonical_id": "estacao"})[["mm", "estacao", "km", "longo", "mm_longo"]]
    out["n_estacoes"] = n_est.reindex(out.index).to_numpy()
    out.index.name = "fim"
    return out


def horas(passos: pd.DataFrame, fins_hora: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Hora com fim em H = soma dos 6 passos com fim em (H - 1 h, H]. Válida só com os 6 passos. Estação: a única, ou
    `MISTA:a+b` (ordem de aparição). `passos_longos`: passos com bloco > 10 min na hora.
    """
    grade = pd.date_range(fins_hora.min() - pd.Timedelta("50min"), fins_hora.max(), freq=PASSO)
    p = passos.reindex(grade)
    tem = p.mm.notna().to_numpy()
    mm = p.mm.fillna(0.0).to_numpy()
    longo = p.longo.fillna(False).astype(bool).to_numpy()
    mm_longo = p.mm_longo.fillna(0.0).to_numpy()
    est = p.estacao.to_numpy()
    n = len(fins_hora)
    m6 = mm.reshape(n, PASSOS_HORA) if len(mm) == n * PASSOS_HORA else None
    if m6 is None:
        raise ValueError("fins_hora precisa ser horário e contínuo")
    t6 = tem.reshape(n, PASSOS_HORA)
    l6 = longo.reshape(n, PASSOS_HORA)
    ml6 = mm_longo.reshape(n, PASSOS_HORA)
    e6 = est.reshape(n, PASSOS_HORA)
    valida = t6.all(axis=1)
    soma = np.where(valida, np.round(m6.sum(axis=1), DECIMAIS), np.nan)
    estacao = []
    for ok, linha in zip(valida, e6):
        if not ok:
            estacao.append(None)
            continue
        vistos = list(dict.fromkeys(linha))
        estacao.append(vistos[0] if len(vistos) == 1 else "MISTA:" + "+".join(vistos))
    return pd.DataFrame({"mm": soma, "valida": valida, "estacao": estacao,
                         "passos_longos": np.where(valida, l6.sum(axis=1), 0),
                         "mm_de_bloco_longo": np.where(valida, np.round(ml6.sum(axis=1), DECIMAIS), np.nan),
                         "passos_com_valor": t6.sum(axis=1)}, index=fins_hora)


def classe(mm) -> np.ndarray:
    """Classe da hora; NaN fica None (hora inválida nunca vira seca)."""
    v = np.asarray(mm, dtype=float)
    out = np.full(v.shape, None, dtype=object)
    ok = ~np.isnan(v)
    lab = np.select([v <= 0.0, v < CORTE_MODERADA, v < CORTE_FORTE], list(CLASSES[:3]), CLASSES[3])
    out[ok] = lab[ok]
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Episódios, transições e cadeia
# ----------------------------------------------------------------------------------------------------------------------
def episodios(cls: np.ndarray) -> pd.DataFrame:
    """
    Sequências máximas de horas válidas seguidas na mesma classe (a série é horária e contínua; None = lacuna).
    `censurado`: encosta em lacuna ou na borda.
    """
    linhas = []
    n = len(cls)
    i = 0
    while i < n:
        if cls[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < n and cls[j + 1] == cls[i]:
            j += 1
        antes_ok = i > 0 and cls[i - 1] is not None
        depois_ok = j + 1 < n and cls[j + 1] is not None
        linhas.append((cls[i], j - i + 1, not (antes_ok and depois_ok)))
        i = j + 1
    return pd.DataFrame(linhas, columns=["classe", "horas", "censurado"])


def transicoes(cls: np.ndarray) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    (N, T, H): N[i, j] = trocas i -> j entre horas válidas seguidas (diagonal = permanências); T[i] = horas na classe i
    com a hora seguinte válida; H[i] = horas na classe i.
    """
    a = pd.Series(cls[:-1])
    b = pd.Series(cls[1:])
    par = a.notna() & b.notna()
    N = pd.crosstab(a[par], b[par]).reindex(index=list(CLASSES), columns=list(CLASSES), fill_value=0)
    T = N.sum(axis=1)
    H = pd.Series(cls).value_counts().reindex(list(CLASSES), fill_value=0)
    return N, T, H


def matriz_q(N: pd.DataFrame, T: pd.Series) -> pd.DataFrame:
    """Taxas q_ij = N_ij / T_i (1/h) fora da diagonal; diagonal = -soma da linha."""
    q = N.astype(float).div(T.replace(0, np.nan), axis=0).fillna(0.0).to_numpy(copy=True)
    np.fill_diagonal(q, 0.0)
    np.fill_diagonal(q, -q.sum(axis=1))
    return pd.DataFrame(q, index=N.index, columns=N.columns)


def estacionaria(Q: pd.DataFrame) -> pd.Series:
    """pi com pi Q = 0 e soma 1 (mínimos quadrados)."""
    q = Q.to_numpy()
    A = np.vstack([q.T, np.ones(q.shape[0])])
    rhs = np.zeros(q.shape[0] + 1)
    rhs[-1] = 1.0
    pi, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    return pd.Series(pi, index=Q.index)


# ----------------------------------------------------------------------------------------------------------------------
# Fila e taxas
# ----------------------------------------------------------------------------------------------------------------------
def p_cheia(rho: float, k: int = K_FILA) -> float:
    """P(sistema cheio) na M/M/1/K: rho^K (1 - rho) / (1 - rho^(K+1)); rho = 1 -> 1/(K+1)."""
    if rho is None or (isinstance(rho, float) and math.isnan(rho)):
        return float("nan")
    if abs(rho - 1.0) < 1e-9:
        return 1.0 / (k + 1)
    return float(rho ** k * (1.0 - rho) / (1.0 - rho ** (k + 1)))


def v_ficha(v_dep_m3: float, q_cap_m3s: float, t_arm_h: float, k: int = K_FILA) -> float:
    """Volume de uma ficha (m3): (depressão + Q_cap * t_arm) / K."""
    return (v_dep_m3 + q_cap_m3s * 3600.0 * t_arm_h) / k


def taxas(c: float, i_mm_h: float, area_m2: float, q_cap_m3s: float, v_dep_m3: float, t_arm_h: float) -> dict:
    """lambda = C I A / v_ficha (fichas/h); mu = Q_cap 3600 / v_ficha (fichas/h); rho = lambda / mu."""
    v = v_ficha(v_dep_m3, q_cap_m3s, t_arm_h)
    lam = c * (i_mm_h / 1000.0) * area_m2 / v
    mu = q_cap_m3s * 3600.0 / v
    return {"v_ficha_m3": v, "lambda_h": lam, "mu_h": mu, "rho": lam / mu}


def idf_silva_araujo(tr_anos: float, t_min: float) -> float:
    """Silva e Araújo (2013), Eq. 16: I = 1380,2176 TR^0,19369 / (t + 22)^0,78201 (mm/h)."""
    return 1380.2176 * tr_anos ** 0.19369 / (t_min + 22.0) ** 0.78201


def grade_q(q_min: float, q_max: float, n_meio: int = 4) -> list[float]:
    """Piso, teto e n_meio valores igualmente espaçados entre eles."""
    return [float(x) for x in np.linspace(q_min, q_max, n_meio + 2)]


# ----------------------------------------------------------------------------------------------------------------------
# Maré
# ----------------------------------------------------------------------------------------------------------------------
def mare_cosseno(t_ext: pd.DatetimeIndex, h_ext: np.ndarray, grade: pd.DatetimeIndex,
                 lacuna: pd.Timedelta = pd.Timedelta("9h")) -> np.ndarray:
    """h(t) = h0 + (h1 - h0)(1 - cos(pi x))/2 entre extremos seguidos; fora ou em lacuna > `lacuna`: NaN."""
    te = pd.DatetimeIndex(t_ext).as_unit("ns").asi8     # pandas 3 pode guardar em us: tudo em ns
    tg = pd.DatetimeIndex(grade).as_unit("ns").asi8
    h_ext = np.asarray(h_ext, dtype=float)
    i = np.searchsorted(te, tg, side="right") - 1
    out = np.full(len(tg), np.nan)
    ok = (i >= 0) & (i + 1 < len(te))
    exato = (i >= 0) & (i < len(te)) & (te[np.clip(i, 0, len(te) - 1)] == tg)
    a, b = np.clip(i, 0, len(te) - 1), np.clip(i + 1, 0, len(te) - 1)
    span = (te[b] - te[a]).astype(float)
    ok &= span > 0
    ok &= span <= lacuna.value
    x = np.where(ok, (tg - te[a]) / np.where(span > 0, span, 1.0), 0.0)
    val = h_ext[a] + (h_ext[b] - h_ext[a]) * (1.0 - np.cos(np.pi * x)) / 2.0
    out[ok] = val[ok]
    out[exato] = h_ext[a][exato]
    return out


def fases_mare(h: np.ndarray, subindo: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """ALTA (h >= hi), BAIXA (h < lo), ENCHENDO / VAZANDO (lo <= h < hi, subindo / descendo). NaN -> None."""
    out = np.full(len(h), None, dtype=object)
    ok = ~np.isnan(h)
    alta = ok & (h >= hi)
    baixa = ok & (h < lo)
    meio = ok & ~alta & ~baixa
    out[alta] = "ALTA"
    out[baixa] = "BAIXA"
    out[meio & subindo] = "ENCHENDO"
    out[meio & ~subindo] = "VAZANDO"
    return out


def duracoes(rotulos: np.ndarray, passo_h: float) -> pd.DataFrame:
    """Sequências contínuas do mesmo rótulo (None = lacuna), com a duração em horas e se encostam em lacuna ou borda."""
    ep = episodios(rotulos)
    ep["duracao_h"] = ep.horas * passo_h
    return ep
