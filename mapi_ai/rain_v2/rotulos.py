"""
Rótulos do rain_v2 (fase 6.1 do plano): para cada emissão t (a cada 10 min) e janela k (0-1, 1-2, 2-3 e 3-4 h), a
chuva medida no ponto em (t + k h, t + (k + 1) h].

Série do ponto: estação mais próxima válida (MAIS_PROXIMA, ADR 0037 da api), entre as PED a até 5 km, a mesma
geometria do rain_v1/v3 (`mapi_ai/rain/features.py`). Uma estação vale para a janela se:
  1. tem leitura em (e - 70 min, e] no início e no fim da janela (regra de validade de `features.grid`);
  2. nenhuma leitura dela dentro da janela tem nível SUSPEITA, FORA_DO_ALVO ou ERRO no QC da fase 4
     (`data/qc_pluviometros/flags.csv.gz`; ADRs 0041 a 0047 da api). INFO continua valendo.
Na janela, a primeira estação válida em ordem de distância dá o acumulado E o máximo de 10 min (a mesma estação para
os dois). Nenhuma válida: NaN (lacuna não vira zero).

O QC olha o mês e o dia inteiros, por isso só limpa o ALVO. A ENTRADA da persistência (`observado_ate`) usa as leituras
sem o QC, como estariam em t. As leituras da PED não têm instante de chegada no arquivo: a persistência supõe que a
leitura de t já estava lá em t, o que favorece a base (registrado no relatório).

Uso: python -m mapi_ai.rain_v2.rotulos   (grava data/rain_v2/rotulos_<ponto>.csv.gz, só treino e calibração)
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from mapi_ai.rain import features as F
from mapi_ai.rain_v2 import config as C

SLOTS_H = 6   # 10 min x 6 = 1 h


def carregar_leituras() -> pd.DataFrame:
    """Leituras da PED (station_id, ts UTC, mm) com a coluna `fora` = True se o QC da fase 4 tira a leitura do alvo."""
    r = pd.read_csv(C.READINGS, header=None, names=["station_id", "epoch", "mm"], dtype={"station_id": str})
    q = pd.read_csv(C.QC_FLAGS, dtype={"station_id": str})
    q = q[(q.source == "CEMADEN_PED") & q.nivel.isin(C.QC_FORA)]
    fora = set(zip(q.station_id, q.fim.astype("int64")))
    r["fora"] = [(s, e) in fora for s, e in zip(r.station_id, r.epoch.astype("int64"))]
    r["ts"] = pd.to_datetime(r.epoch, unit="s", utc=True)
    return r[["station_id", "ts", "mm", "fora"]]


def _grades(leituras: pd.DataFrame, ids: list, ini: pd.Timestamp, fim: pd.Timestamp, usar_qc: bool):
    """Valor (só leituras aceitas), validade (todas as leituras) e marca de leitura fora, em grade de 10 min."""
    _, valida = F.grid(leituras, ids, ini, fim)
    if usar_qc:
        boas = leituras[~leituras.fora]
        m, _ = F.grid(boas, ids, ini, fim)
        fora = leituras[leituras.fora]
        ruim = (F.grid(fora, ids, ini, fim)[0].notna() if len(fora)
                else pd.DataFrame(False, index=valida.index, columns=ids))
    else:
        m, _ = F.grid(leituras, ids, ini, fim)
        ruim = pd.DataFrame(False, index=m.index, columns=m.columns)
    return m.reindex(valida.index), valida, ruim.reindex(valida.index, fill_value=False)


def _janela_ponto(m: pd.DataFrame, valida: pd.DataFrame, ruim: pd.DataFrame, fins: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Janela de 1 h que termina em cada instante de `fins`: acumulado, máximo de 10 min e estação usada, pela mais próxima
    válida (colunas de `m` já em ordem de distância).
    """
    v = m.fillna(0.0)
    soma = v.rolling(SLOTS_H, min_periods=SLOTS_H).sum().round(F.SUM_DECIMALS)
    mx = v.rolling(SLOTS_H, min_periods=SLOTS_H).max()
    tem_ruim = ruim.astype(float).rolling(SLOTS_H, min_periods=1).max().astype(bool)
    ok = valida & valida.shift(SLOTS_H, fill_value=False) & ~tem_ruim
    soma, mx, ok = (x.reindex(fins) for x in (soma, mx, ok))
    okv = ok.fillna(False).to_numpy(bool)
    tem = okv.any(axis=1)
    j = okv.argmax(axis=1)
    lin = np.arange(len(fins))
    out = pd.DataFrame(index=fins)
    out["soma"] = np.where(tem, soma.to_numpy()[lin, j], np.nan)
    out["max10"] = np.where(tem, mx.to_numpy()[lin, j], np.nan)
    out["estacao"] = np.where(tem, np.asarray(m.columns)[j], None)
    return out


def rotulos(leituras: pd.DataFrame, estacoes: pd.DataFrame, lat: float, lon: float, tempos) -> pd.DataFrame:
    """Uma linha por emissão t; colunas y_soma_k, y_max10_k, y_<limiar>_k e estacao_k para k em C.JANELAS."""
    tempos = pd.DatetimeIndex(pd.to_datetime(tempos, utc=True))
    geo = F.station_geometry(estacoes, lat, lon)
    perto = list(geo.station_id[geo.near])
    out = pd.DataFrame(index=tempos)
    if not perto:
        raise ValueError("nenhuma estação a até 5 km do ponto")
    m, valida, ruim = _grades(leituras, perto, tempos.min() - F.LOOKBACK, tempos.max() + C.HORIZONTE, usar_qc=True)
    for k in C.JANELAS:
        fins = tempos + pd.Timedelta(hours=k + 1)
        j = _janela_ponto(m, valida, ruim, fins)
        out[f"y_soma_{k}"] = j.soma.to_numpy()
        out[f"y_max10_{k}"] = j.max10.to_numpy()
        out[f"estacao_{k}"] = j.estacao.to_numpy()
        for nome, (col, lim) in C.LIMIARES.items():
            v = out[f"y_{col}_{k}"]
            out[f"y_{nome}_{k}"] = (v >= lim).astype(float).where(v.notna())
    return out


def observado_ate(leituras: pd.DataFrame, estacoes: pd.DataFrame, lat: float, lon: float, tempos) -> pd.DataFrame:
    """Chuva do ponto na hora (t - 1 h, t], sem o QC (entrada as-of da persistência): soma e máximo de 10 min."""
    tempos = pd.DatetimeIndex(pd.to_datetime(tempos, utc=True))
    geo = F.station_geometry(estacoes, lat, lon)
    perto = list(geo.station_id[geo.near])
    m, valida, ruim = _grades(leituras[leituras.ts <= tempos.max()], perto, tempos.min() - F.LOOKBACK, tempos.max(),
                              usar_qc=False)
    j = _janela_ponto(m, valida, ruim, tempos)
    return pd.DataFrame({"obs_soma_60": j.soma.to_numpy(), "obs_max10_60": j.max10.to_numpy()}, index=tempos)


def linhas(ponto: str = C.PONTO, blocos=C.BLOCOS_ABERTOS, abrir_teste: bool = False) -> pd.DataFrame:
    """
    Emissões a cada 10 min dos blocos pedidos, com rótulos e a observação até t. O teste é recusado, a não ser com
    abrir_teste=True, que só `mapi_ai.rain_v2.teste` passa (abertura única decidida pelo Lucas em 14/12/2026).
    """
    fechados = set(blocos) - set(C.BLOCOS_ABERTOS) - ({"teste"} if abrir_teste else set())
    if fechados:
        raise PermissionError(f"bloco fechado até o ok do Lucas (fase 8): {sorted(fechados)}")
    pts = pd.read_csv(C.POINTS).set_index("slug")
    lat, lon = float(pts.loc[ponto, "latitude"]), float(pts.loc[ponto, "longitude"])
    ini = min(C.BLOCOS[b][0] for b in blocos)
    fim = max(C.BLOCOS[b][1] for b in blocos) - C.HORIZONTE
    tempos = pd.date_range(ini, fim, freq=F.SLOT)
    leit = carregar_leituras()
    leit = leit[(leit.ts > ini - F.LOOKBACK) & (leit.ts <= fim + C.HORIZONTE)]
    est = pd.read_csv(C.STATIONS, dtype={"station_id": str})
    df = pd.concat([observado_ate(leit, est, lat, lon, tempos), rotulos(leit, est, lat, lon, tempos)], axis=1)
    df.insert(0, "t", tempos)
    df.insert(0, "slug", ponto)
    df["bloco"] = C.bloco(df.t).to_numpy()
    df = df[df.bloco.isin(blocos)].reset_index(drop=True)
    local = df.t.dt.tz_convert("America/Recife")
    df["mes"] = local.dt.month
    return df


def sha256(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = linhas()
    out = C.DATA_DIR / f"rotulos_{C.PONTO}.csv.gz"
    df.assign(t=df.t.dt.strftime("%Y-%m-%dT%H:%M:%SZ")).to_csv(out, index=False,
                                                                compression={"method": "gzip", "mtime": 0})
    resumo = {"ponto": C.PONTO, "linhas": int(len(df)), "por_bloco": df.bloco.value_counts().to_dict(),
              "entradas": {"leituras": sha256(C.READINGS), "qc_flags": sha256(C.QC_FLAGS)},
              "saida": {"arquivo": str(out.relative_to(C.ROOT)), "sha256": sha256(out)}}
    for k in C.JANELAS:
        resumo[f"janela_{k}"] = {
            "alvo_valido": float(df[f"y_soma_{k}"].notna().mean()),
            **{f"positivos_{n}": {b: int(df.loc[df.bloco == b, f"y_{n}_{k}"].sum()) for b in C.BLOCOS_ABERTOS}
               for n in C.LIMIARES}}
    print(json.dumps(resumo, indent=1, ensure_ascii=False, default=str))
    return df, resumo


if __name__ == "__main__":
    main()
