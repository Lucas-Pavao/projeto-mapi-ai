"""
Conferência física da legenda inferida do CAPPI contra os pluviômetros (bloco R1 do prompt do radar). Sem rótulo de
alagamento. Regras escritas antes de calcular (30/11/2026):

- Unidade: cada bloco da PED com duração conhecida de 10 a 60 min, janela (início, fim]. Em tempo seco a PED manda blocos de
  60 min; blocos de 10 min são raros, por isso a comparação não é só "nos mesmos 10 min".
- Radar: as imagens com instante (minuto terminado em 5) dentro da janela; cada uma vale 10 min. Acumulado = Σ mm/h × 10/60,
  com o meio da classe (e os limites inferior e superior relatados). O bloco só entra se todas as imagens esperadas existem e
  o pixel da estação tem valor em todas.
- Chove: ≥ 0,2 mm na janela (uma basculada), no radar (meio da classe) e no pluviômetro.
- Medidas: acerto e acerto balanceado de chove/não chove, POD, FAR, CSI, Spearman e razão de volume (radar ÷ pluviômetro)
  nos pares em que algum dos dois chove.
- Orientação leste-oeste: as duas são calculadas; fica a de maior acerto (o extrato deixou pendente).
- PARE se o acerto ficar abaixo de 0,7 ou a razão de volume fora de 0,1 a 10 (ordem de grandeza): a legenda pode estar
  trocada.

Uso: python -m mapi_ai.radar.conferencia
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from PIL import Image

from mapi_ai.radar import campo as CA
from mapi_ai.radar import legenda as LG
from mapi_ai.rain import config as RC

OUT = RC.ROOT / "reports" / "radar"
ESTACOES = RC.ROOT / "data" / "radar" / "estacoes_10min.csv.gz"
LIMIAR_MM = 0.2
PASSO = pd.Timedelta(minutes=10)


def instantes(inicio: pd.Timestamp, fim: pd.Timestamp) -> list[pd.Timestamp]:
    """Instantes das imagens (minuto terminado em 5) em (início, fim]."""
    t = inicio.floor("10min") + pd.Timedelta(minutes=5)
    if t <= inicio:
        t += PASSO
    out = []
    while t <= fim:
        out.append(t)
        t += PASSO
    return out


def acumulado(mm_h) -> float:
    return float(np.sum(np.asarray(mm_h, float)) * 10.0 / 60.0)


def metricas(radar_mm, pluv_mm, limiar: float = LIMIAR_MM) -> dict:
    r, p = np.asarray(radar_mm, float), np.asarray(pluv_mm, float)
    rc, pc = r >= limiar, p >= limiar
    a, b, c, d = int((rc & pc).sum()), int((rc & ~pc).sum()), int((~rc & pc).sum()), int((~rc & ~pc).sum())
    n = len(r)
    molh = rc | pc
    rho = float(pd.Series(r).corr(pd.Series(p), method="spearman")) if n > 2 else float("nan")
    rho_m = float(pd.Series(r[molh]).corr(pd.Series(p[molh]), method="spearman")) if molh.sum() > 2 else float("nan")
    tpr = a / (a + c) if a + c else float("nan")
    tnr = d / (d + b) if d + b else float("nan")
    return {"n": n, "molhados": int(molh.sum()), "acertos": a, "falsos": b, "perdidos": c, "secos": d,
            "acerto": (a + d) / n if n else float("nan"), "acerto_balanceado": (tpr + tnr) / 2,
            "pod": tpr, "far": b / (a + b) if a + b else float("nan"), "csi": a / (a + b + c) if a + b + c else float("nan"),
            "spearman": rho, "spearman_molhados": rho_m,
            "razao_volume_molhados": float(r[molh].sum() / p[molh].sum()) if p[molh].sum() > 0 else float("nan")}


def deve_parar(m: dict) -> bool:
    v = m["razao_volume_molhados"]
    return bool(m["acerto"] < 0.7 or not (0.1 <= v <= 10.0))


def _arquivo(t: pd.Timestamp):
    return CA.RADAR_DIR / f"{t:%Y/%m/%d}" / f"{t:%Y%m%d%H%M}.cappi1km_trans.png"


def _mascara(arquivos) -> np.ndarray:
    cont = []
    for p in arquivos:
        a = np.asarray(Image.open(p).getchannel("A"))
        cont.append(int((a > 0).sum()))
    limpas = [arquivos[i] for i in np.argsort(cont, kind="stable")[:20]]
    return CA.mascara_fixa([np.asarray(Image.open(p).convert("RGBA")) for p in limpas])


def run(deslocamento_linhas: int = 0, saida: str = "conferencia_pluviometros.json") -> dict:
    """deslocamento_linhas: sensibilidade exploratória (o pixel N linhas ao sul); a regra é 0."""
    est = pd.read_csv(ESTACOES, parse_dates=["ts_utc", "interval_start_utc"])
    est = est[est.source == "CEMADEN_PED"].copy()
    est["dur"] = (est.ts_utc - est.interval_start_utc).dt.total_seconds() / 60
    est = est[(est.dur >= 10) & (est.dur <= 60)]
    arquivos = sorted(CA.RADAR_DIR.glob("2026/11/*/*.cappi1km_trans.png"))
    mascara = _mascara(arquivos)
    pos = {o: {r.canonical_id: (lambda lc: (lc[0] + deslocamento_linhas, lc[1]))(CA.pixel_de(r.lat, r.lon, o))
               for r in est.drop_duplicates("canonical_id").itertuples()}
           for o in CA.ORIENTACOES}
    alcance = CA.dentro_do_alcance()
    # valor (lo, hi) de cada estação em cada imagem, nas duas orientações
    valores = {o: {} for o in CA.ORIENTACOES}
    for p in arquivos:
        t = pd.Timestamp(p.name[:12], tz="UTC")
        a = np.asarray(Image.open(p).convert("RGBA"))
        for o in CA.ORIENTACOES:
            for sid, (li, co) in pos[o].items():
                if not (0 <= li < CA.N and 0 <= co < CA.N) or not alcance[li, co] or mascara[li, co]:
                    continue
                px = a[li, co]
                if px[3] == 0:
                    valores[o][(sid, t)] = (0.0, 0.0)
                else:
                    c = LG.classe(px)
                    if c is not None:
                        valores[o][(sid, t)] = c
    res = {"metodo": __doc__.strip(), "deslocamento_linhas": deslocamento_linhas, "legenda": LG.VERSAO, "legenda_inferida": LG.INFERIDA, "imagens": len(arquivos),
           "estacoes": int(est.canonical_id.nunique()), "pixels_mascara_fixa": int(mascara.sum()), "orientacoes": {}}
    for o in CA.ORIENTACOES:
        linhas = []
        for r in est.itertuples():
            ts = instantes(r.interval_start_utc, r.ts_utc)
            v = [valores[o].get((r.canonical_id, t)) for t in ts]
            if not ts or any(x is None for x in v):
                continue
            lo = acumulado([x[0] for x in v]); hi = acumulado([x[1] for x in v])
            linhas.append((r.canonical_id, r.ts_utc, r.dur, r.value, lo, hi, (lo + hi) / 2))
        df = pd.DataFrame(linhas, columns=["estacao", "fim", "dur", "pluv_mm", "radar_lo", "radar_hi", "radar_mid"])
        m = metricas(df.radar_mid, df.pluv_mm)
        m["razao_volume_molhados_lo"] = metricas(df.radar_lo, df.pluv_mm)["razao_volume_molhados"]
        m["razao_volume_molhados_hi"] = metricas(df.radar_hi, df.pluv_mm)["razao_volume_molhados"]
        so10 = df[df.dur == 10]
        m["blocos_de_10_min"] = metricas(so10.radar_mid, so10.pluv_mm) if len(so10) > 5 else {"n": int(len(so10))}
        # viés por classe: blocos molhados no pluviômetro, mm/h médio do radar contra o do pluviômetro
        w = df[df.pluv_mm >= LIMIAR_MM].copy()
        w["pluv_mm_h"] = w.pluv_mm / (w.dur / 60); w["radar_mm_h"] = w.radar_mid / (w.dur / 60)
        bins = [0, 0.5, 2, 5, 15, 43, 1000]
        w["faixa_pluv"] = pd.cut(w.pluv_mm_h, bins, right=False).astype(str)
        m["vies_por_faixa_do_pluviometro"] = {k: {"n": int(len(g)), "pluv_mm_h_mediana": round(float(g.pluv_mm_h.median()), 2),
                                                  "radar_mm_h_mediana": round(float(g.radar_mm_h.median()), 2)}
                                              for k, g in w.groupby("faixa_pluv")}
        m["pare"] = deve_parar(m)
        res["orientacoes"][o] = m
        print(o, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items() if not isinstance(v, dict)}, flush=True)
    melhor = max(CA.ORIENTACOES, key=lambda o: res["orientacoes"][o]["acerto"])
    res["orientacao_escolhida"] = melhor
    res["pare"] = res["orientacoes"][melhor]["pare"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / saida).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    return res


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        run(int(sys.argv[1]), f"conferencia_pluviometros_desloc{sys.argv[1]}.json")
    else:
        run()
