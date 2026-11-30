"""
Onda 16, Fase 15: checagem sem rótulo do portão de Ibura (projeto-mapi-api/docs/superpowers/plans/2026-11-30-fase15-etapa-chuva.md,
Task 5). Não escolhe nada e não usa dia com relato.

Balde da Fase 13 (criterio_fase13.Config: A captação, B carga, D canal com bomba) rodado de forma contínua sobre a chuva
**medida** do ponto, com a própria chuva medida como projeção de 6 h (seção 4.6 do pedido da Fase 15): um passo fica em ALERTA
se a lâmina passa de 15 cm em algum passo de [t, t + 6 h]. Lacuna de chuva ou de maré zera o balde e não conta.

Para cada série (MAXIMO, a de hoje; MAIS_PROXIMA e IDW, ADR 0037) e para C_ef nas pontas da faixa do cadastro (0,0837 e
0,3346 m³/s) e no teto do cano (0,896 m³/s): dias de ALERTA por ano no cenário central contra os dias de chuva forte da mesma
série. Na série MAIS_PROXIMA, também os choques do pessimista, um por vez (entupimento −40%, maré +0,3 m, uma bomba parada,
sem comporta), e o Δ do datum ±0,37 m.

Uso: python -m mapi_ai.flood.checagem_fase15
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd

from mapi_ai import bucket10 as B10
from mapi_ai import canal as K
from mapi_ai import fatores_5anos as F5
from mapi_ai.flood import capacidade as CAP
from mapi_ai.flood import config as FC
from mapi_ai.flood import criterio_fase13 as CF
from mapi_ai.flood import reconstrucao as RE
from mapi_ai.rain import config as RC

OUT = RC.ROOT / "reports" / "fase15"
SERIES = {"MAXIMO": RC.ROOT / "data" / "chuva_ponto" / "MAXIMO", "MAIS_PROXIMA": RC.ROOT / "data" / "chuva_ponto" / "MAIS_PROXIMA",
          "IDW": RC.ROOT / "data" / "chuva_ponto" / "IDW"}
SLUG = "AV_RECIFE_IBURA"
PONTOS = ("AV_RECIFE_IBURA", "CIN_UFPE", "AGAMENON_DERBY", "JABOATAO_CENTRO", "MASCARENHAS_IMBIRIBEIRA")
C_EF_M3S = (0.0837, 0.3346, 0.896)        # faixa das 3 bocas (capacidade_efetiva.json) e teto do cano de 0,6 m
PASSOS_6H = 36
REGRAS = {"A (hoje)": "A", "A+B": "AB", "A+D": "AD"}   # com canal, a saída do ponto segue o nível do canal (B não muda nada)
F_ENTUPIDA = 0.6                           # 20 cm de sedimento num tubo de 0,6 m (Silva et al., 2020)
RESIDUO_M = 0.3                            # resíduo meteorológico da maré (ADR 0009, emenda 1)
DELTA_ERRO_M = 0.37                        # viés do MDT contra RRNN (ADR 0009)


def simula_continuo(cfg, mm, mare) -> np.ndarray:
    """Lâmina (mm acima da rua) por passo e por C_ef (colunas = tamanho de cfg.q). Lacuna zera o balde e fica NaN."""
    mm = np.asarray(mm, float); mare = np.asarray(mare, float)
    M = int(np.size(getattr(cfg, "q", 0.0)))
    V, Vc = np.zeros(M), np.zeros(M)
    out = np.full((len(mm), M), np.nan)
    for k in range(len(mm)):
        if np.isnan(mm[k]) or np.isnan(mare[k]):
            V, Vc = np.zeros(M), np.zeros(M)
            continue
        V, Vc, zc = cfg.step(V, Vc, mm[k:k + 1], mare[k:k + 1])
        V = np.broadcast_to(V, (M,)).astype(float); Vc = np.broadcast_to(Vc, (M,)).astype(float)
        out[k] = cfg.sheet_mm(V, np.zeros(M) if zc is None else zc)
    return out


def alerta_medido(lam, passos: int = PASSOS_6H) -> np.ndarray:
    """ALERTA no passo t se a lâmina passa de 15 cm em algum passo de [t, t + passos]; passo sem dado nunca fica em ALERTA."""
    lam = np.asarray(lam, float)
    fwd = pd.DataFrame(lam[::-1]).rolling(passos + 1, min_periods=1).max().to_numpy()[::-1]
    return (fwd >= FC.HCRIT_CM * 10.0) & ~np.isnan(lam)


def dias_por_ano(alerta, lam, idx) -> np.ndarray:
    """Dias de Recife com ALERTA por ano de passos calculados, por coluna."""
    dia = pd.DatetimeIndex(idx).tz_convert(CF.TZ).date
    out = []
    for j in range(alerta.shape[1]):
        anos = (~np.isnan(lam[:, j])).sum() / (144 * 365.25)
        out.append(pd.Index(dia[alerta[:, j]]).nunique() / anos if anos > 0 else np.nan)
    return np.array(out)


def resumo_serie(s: pd.Series, dia: str = "2023-02-06") -> dict:
    """Total por ano, dias de chuva forte por ano (CF.dias_forte_por_ano) e o total de um dia de Recife."""
    anos = float(s.notna().sum() / (144 * 365.25))
    d = pd.DatetimeIndex(s.index).tz_convert(CF.TZ).date
    return {"anos_com_dado": anos, "total_mm_ano": float(s.sum() / anos) if anos else float("nan"),
            "dias_FORTE_ano": CF.dias_forte_por_ano(s), "dia_mm": float(s[d == pd.Timestamp(dia).date()].sum())}


def le_serie(slug: str, metodo: str) -> pd.Series:
    s = pd.read_csv(SERIES[metodo] / f"serie10min_{slug}.csv.gz", parse_dates=["slot_end_utc"]).set_index("slot_end_utc")
    return s.mm.astype(float)


def _config(regras: str, canal=None, bomba: str = "central", f_q: float = 1.0):
    t = [x for x in json.loads((RE.SERIES / "terreno.json").read_text()) if x["slug"] == SLUG][0]
    ter = B10.Terreno(float(t["area_m2"]), np.asarray(t["z"], float), np.asarray(t["v"], float), float(t["rua_rel_m"]))
    canal = K.carregar(SLUG) if canal is None else canal
    cfg = CF.Config(SLUG, ter, set(regras), "hi", CAP.faixa(SLUG), CAP.captacao(SLUG), canal)
    cfg.q = np.array(C_EF_M3S) * 600.0 * f_q
    if cfg.canal is not None:
        cfg.bomba_canal = K.bomba_m3s(cfg.canal, bomba) * 600.0
    return cfg


def _roda(cfg, mm, mare, idx) -> list:
    lam = simula_continuo(cfg, mm, mare)
    return [round(float(x), 2) for x in dias_por_ano(alerta_medido(lam), lam, idx)]


def run() -> dict:
    res = {"metodo": __doc__.strip(), "c_ef_m3s": C_EF_M3S, "series": {}, "choques_MAIS_PROXIMA": {}, "delta_MAIS_PROXIMA": {},
           "resumo_5_pontos": {}}
    for metodo, pasta in SERIES.items():
        for slug in PONTOS:
            if (pasta / f"serie10min_{slug}.csv.gz").exists():
                res["resumo_5_pontos"].setdefault(slug, {})[metodo] = {k: round(v, 2) for k, v in resumo_serie(le_serie(slug, metodo)).items()}
    base = {}
    for metodo, pasta in SERIES.items():
        if not (pasta / f"serie10min_{SLUG}.csv.gz").exists():
            continue
        s = le_serie(SLUG, metodo)
        idx = pd.DatetimeIndex(s.index)
        mare_nr, _ = F5.tide_10min(idx)
        mare = np.asarray(mare_nr, float) - F5.DELTA
        mm = s.to_numpy()
        base[metodo] = (mm, mare, idx)
        rs = resumo_serie(s)
        r = {"dias_FORTE_ano": round(rs["dias_FORTE_ano"], 2), "anos_com_dado": round(rs["anos_com_dado"], 2),
             "total_mm_ano": round(rs["total_mm_ano"], 1), "dia_2023_02_06_mm": round(rs["dia_mm"], 1), "dias_ALERTA_ano": {}}
        for nome, regras in REGRAS.items():
            r["dias_ALERTA_ano"][nome] = _roda(_config(regras), mm, mare, idx)
            print(metodo, nome, "FORTE", r["dias_FORTE_ano"], "ALERTA/ano por C_ef", r["dias_ALERTA_ano"][nome], flush=True)
        res["series"][metodo] = r
    if "MAIS_PROXIMA" in base:
        mm, mare, idx = base["MAIS_PROXIMA"]
        k0 = K.carregar(SLUG)
        for nome, regras in REGRAS.items():
            ch = {"entupimento_-40%": _roda(_config(regras, f_q=F_ENTUPIDA), mm, mare, idx)}
            if "B" in regras or "D" in regras:
                ch["mare_+0,3_m"] = _roda(_config(regras), mm, mare + RESIDUO_M, idx)
            if "D" in regras:
                ch["uma_bomba_parada"] = _roda(_config(regras, bomba="pessimista"), mm, mare, idx)
                ch["sem_comporta"] = _roda(_config(regras, canal=dataclasses.replace(k0, comporta=None)), mm, mare, idx)
            pior = {c: max(v[j] for v in ch.values()) for j, c in enumerate(C_EF_M3S)}
            res["choques_MAIS_PROXIMA"][nome] = {"choques": ch, "pessimista_dias_ano_por_C_ef": list(pior.values()),
                                                 "choque_de_maior_efeito_por_C_ef": [max(ch, key=lambda c: ch[c][j])
                                                                                     for j in range(len(C_EF_M3S))]}
            print("MAIS_PROXIMA", nome, "choques", ch, flush=True)
            if "B" in regras or "D" in regras:
                res["delta_MAIS_PROXIMA"][nome] = {f"{d:+.2f}": _roda(_config(regras), mm, mare - d, idx)
                                                  for d in (-DELTA_ERRO_M, DELTA_ERRO_M)}
                print("MAIS_PROXIMA", nome, "Δ", res["delta_MAIS_PROXIMA"][nome], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "checagem_ibura.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    return res


if __name__ == "__main__":
    run()
