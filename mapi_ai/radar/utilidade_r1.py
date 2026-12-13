"""
Radar da APAC, R1.5: teste de utilidade (onda 20). Regras em projeto-mapi-api/docs/PRE-REGISTRO-RADAR-R1-UTILIDADE.md,
aprovado pelo Lucas e commitado em 2026-12-13 (api 86897f6) antes de qualquer conta. Este módulo só implementa o texto.

Uso (no computador com o mapi-db e o volume radar-apac):
  python -m mapi_ai.radar.utilidade_r1 extrair   # blocos da PED do banco -> data/radar/utilidade_r1_blocos.csv.gz
  python -m mapi_ai.radar.utilidade_r1 rodar     # -> reports/radar/utilidade_r1.json
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image

from mapi_ai.radar import campo as CA
from mapi_ai.radar import legenda as LG
from mapi_ai.rain import config as RC

INICIO = pd.Timestamp("2026-11-12T18:25:00Z")
FIM = pd.Timestamp("2026-12-14T00:00:00Z")
BLOCOS = RC.ROOT / "data" / "radar" / "utilidade_r1_blocos.csv.gz"
QC_FLAGS = RC.ROOT / "data" / "qc_pluviometros" / "flags.csv.gz"
OUT = RC.ROOT / "reports" / "radar" / "utilidade_r1.json"
CHOVE_MM = 0.2
LIM_MMH = 5.0
LIM_PLUV_MM = LIM_MMH * 10 / 60                      # 0,833 mm em 10 min
SEPARACAO = pd.Timedelta(hours=6)
MARGEM = pd.Timedelta(hours=1)
MASCARA_SECA_FRAC = 0.20
FAIXAS_KM = ((0, 100), (100, 175), (175, 250))
N_BOOT, SEED = 1000, 42
MIN_PARES, MIN_EVENTOS = 30, 5
CRITERIO = {"spearman_min": 0.4, "pod_min": 0.5, "far_max": 0.5}
CINZA = (200, 200, 200)


# ------------------------------------------------------------------------------------------------- dados
def extrair():
    sql = f"""SELECT b.canonical_id, b.station_id, s.lat, s.lon, b.interval_start_utc, b.ts_utc, b.value
              FROM canonical_rain_block_v b JOIN station s ON s.source = b.source AND s.station_id = b.station_id
              WHERE b.source = 'CEMADEN_PED' AND b.ts_utc > '{INICIO}' AND b.ts_utc <= '{FIM}' AND s.lat IS NOT NULL"""
    cmd = ["docker", "exec", "-i", "mapi-db", "psql", "-U", "mapi_user", "-d", "mapi_db", "-v", "ON_ERROR_STOP=1",
           "-c", f"\\copy ({sql}) TO STDOUT WITH CSV HEADER"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    df = pd.read_csv(io.BytesIO(out), dtype={"canonical_id": str, "station_id": str})
    BLOCOS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(BLOCOS, index=False, compression={"method": "gzip", "mtime": 0})
    print(len(df), "blocos;", hashlib.sha256(BLOCOS.read_bytes()).hexdigest())


def km_radar(lat, lon) -> np.ndarray:
    p1, p2 = np.radians(CA.RADAR_LAT), np.radians(np.asarray(lat, float))
    dl = np.radians(np.asarray(lon, float) - CA.RADAR_LON)
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))


def intervalos(blocos: pd.DataFrame, fora: set | None = None) -> pd.DataFrame:
    """
    Pré-registro, seção 1: bloco de 10 min fica; seco (0 mm) de 20 a 60 min vira 0 mm em cada 10 min; molhado de mais de
    10 min sai. `fora`: (station_id, epoch do fim) com nível SUSPEITA ou pior no QC da fase 4 -> sai.
    Saída: estacao, lat, lon, fim (UTC, fim do intervalo de 10 min), mm.
    """
    b = blocos.copy()
    b["ts_utc"] = pd.to_datetime(b.ts_utc, utc=True)
    b["interval_start_utc"] = pd.to_datetime(b.interval_start_utc, utc=True)
    b["dur"] = (b.ts_utc - b.interval_start_utc).dt.total_seconds() / 60
    if fora:
        ep = (b.ts_utc - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)
        b = b[[(s, int(e)) not in fora for s, e in zip(b.station_id, ep)]]
    dez = b[b.dur == 10]
    seco = b[(b.dur > 10) & (b.dur <= 60) & (b.value == 0)]
    partes = [dez.assign(fim=dez.ts_utc, mm=dez.value)]
    for k in range(6):
        s = seco[seco.dur > 10 * k]
        partes.append(s.assign(fim=s.ts_utc - pd.Timedelta(minutes=10 * k), mm=0.0))
    out = pd.concat(partes)[["canonical_id", "lat", "lon", "fim", "mm"]].rename(columns={"canonical_id": "estacao"})
    return out.drop_duplicates(["estacao", "fim"]).sort_values(["fim", "estacao"]).reset_index(drop=True)


def eventos(iv: pd.DataFrame) -> pd.DataFrame:
    """Sequências de intervalos com alguma estação >= 0,2 mm, separadas por 6 h sem nenhuma; janela com 1 h de margem."""
    t = np.sort(iv.fim[iv.mm >= CHOVE_MM].unique())
    if not len(t):
        return pd.DataFrame(columns=["evento", "ini", "fim"])
    t = pd.to_datetime(pd.Series(t), utc=True)
    novo = t.diff().isna() | (t.diff() >= SEPARACAO)
    g = novo.cumsum()
    ev = t.groupby(g).agg(["min", "max"])
    return pd.DataFrame({"evento": np.arange(len(ev)), "ini": (ev["min"] - pd.Timedelta(minutes=10) - MARGEM).to_numpy(),
                         "fim": (ev["max"] + MARGEM).to_numpy()})


def no_evento(fim: pd.Series, ev: pd.DataFrame) -> np.ndarray:
    """Número do evento de cada intervalo (fim em (ini, fim] do evento), ou -1."""
    out = np.full(len(fim), -1)
    f = pd.to_datetime(fim, utc=True)
    for r in ev.itertuples():
        out[((f > r.ini) & (f <= r.fim)).to_numpy()] = r.evento
    return out


def dias_secos(iv: pd.DataFrame) -> set:
    """Dias (UTC) sem nenhum intervalo >= 0,2 mm nas estações do alcance."""
    dia = (iv.fim - pd.Timedelta(microseconds=1)).dt.floor("D")
    molhados = set(dia[iv.mm >= CHOVE_MM])
    return set(dia) - molhados


def imagem_do_intervalo(fim: pd.Timestamp) -> pd.Timestamp:
    """Instante da imagem (minuto terminado em 5) dentro de (fim - 10 min, fim]."""
    return fim - pd.Timedelta(minutes=5)


# ------------------------------------------------------------------------------------------------- leitura
def leitura(lo: np.ndarray, cinza: np.ndarray, li: int, co: int) -> tuple[float, float, bool]:
    """(pixel, máximo 3 x 3) em mm/h e se o pixel é cinza. NaN = sem valor (o 3 x 3 é NaN só se os 9 forem)."""
    px = float(lo[li, co])
    viz = lo[max(li - 1, 0):li + 2, max(co - 1, 0):co + 2]
    m = float(np.nanmax(viz)) if np.isfinite(viz).any() else float("nan")
    return px, m, bool(cinza[li, co])


def metricas(radar_mmh, pluv_mm, ev, rng_seed: int = SEED, n_boot: int = N_BOOT) -> dict:
    r, p, e = np.asarray(radar_mmh, float), np.asarray(pluv_mm, float), np.asarray(ev)
    ok = ~np.isnan(r) & ~np.isnan(p)
    r, p, e = r[ok], p[ok], e[ok]
    rc, pc = r >= LIM_MMH, p >= LIM_PLUV_MM
    a, f, m = int((rc & pc).sum()), int((rc & ~pc).sum()), int((~rc & pc).sum())
    rmm = r * 10 / 60
    molh = (rmm >= CHOVE_MM) | (p >= CHOVE_MM)
    rho = float(pd.Series(r).corr(pd.Series(p), method="spearman")) if len(r) > 2 else float("nan")
    evs = np.unique(e)
    rng = np.random.default_rng(rng_seed)
    idx_ev = {k: np.flatnonzero(e == k) for k in evs}
    boot = []
    for _ in range(n_boot if len(evs) > 1 else 0):
        sel = np.concatenate([idx_ev[k] for k in rng.choice(evs, len(evs))])
        if len(sel) > 2:
            boot.append(pd.Series(r[sel]).corr(pd.Series(p[sel]), method="spearman"))
    boot = np.array([b for b in boot if np.isfinite(b)])
    return {"pares": int(len(r)), "eventos": int(len(evs)), "pares_pluv_5mmh": int(pc.sum()),
            "eventos_com_pluv_5mmh": int(len(np.unique(e[pc]))), "acertos": a, "falsos": f, "perdidos": m,
            "spearman": rho, "spearman_ic95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
            if len(boot) else [float("nan"), float("nan")],
            "pod": a / (a + m) if a + m else float("nan"), "far": f / (a + f) if a + f else float("nan"),
            "razao_volume": float(rmm[molh].sum() / p[molh].sum()) if p[molh].sum() > 0 else float("nan")}


def veredito(m: dict) -> str:
    if m["pares_pluv_5mmh"] < MIN_PARES or m["eventos_com_pluv_5mmh"] < MIN_EVENTOS:
        return "INCONCLUSIVO"
    ok = (m["spearman"] >= CRITERIO["spearman_min"] and m["spearman_ic95"][0] > 0
          and m["pod"] >= CRITERIO["pod_min"] and m["far"] <= CRITERIO["far_max"])
    return "PASSA" if ok else "NAO_PASSA"


# ------------------------------------------------------------------------------------------------- rodada
def _arquivo(t: pd.Timestamp):
    return CA.RADAR_DIR / f"{t:%Y/%m/%d}" / f"{t:%Y%m%d%H%M}.cappi1km_trans.png"


def rodar() -> dict:
    blocos = pd.read_csv(BLOCOS, dtype={"canonical_id": str, "station_id": str})
    q = pd.read_csv(QC_FLAGS, dtype={"station_id": str})
    q = q[(q.source == "CEMADEN_PED") & q.nivel.isin(["SUSPEITA", "FORA_DO_ALVO", "ERRO"])]
    fora = set(zip(q.station_id, q.fim.astype("int64")))
    iv = intervalos(blocos, fora)
    iv = iv[km_radar(iv.lat, iv.lon) <= CA.RAIO_KM].reset_index(drop=True)
    ev = eventos(iv)
    iv["evento"] = no_evento(iv.fim, ev)
    secos = dias_secos(iv)
    arquivos = sorted(p for p in CA.RADAR_DIR.glob("20*/*/*/*.cappi1km_trans.png")
                      if INICIO <= pd.Timestamp(p.name[:12], tz="UTC") <= FIM)
    # 1ª passada: máscaras (só o canal alfa)
    cont, vis_seco, n_seco = [], np.zeros((CA.N, CA.N)), 0
    for p in arquivos:
        a = np.asarray(Image.open(p).getchannel("A")) > 0
        cont.append(int(a.sum()))
        if pd.Timestamp(p.name[:8], tz="UTC") in secos:
            vis_seco += a
            n_seco += 1
    limpas = [arquivos[i] for i in np.argsort(cont, kind="stable")[:20]]
    masc16 = CA.mascara_fixa([np.asarray(Image.open(p).convert("RGBA")) for p in limpas])
    masc_seca = (vis_seco / n_seco > MASCARA_SECA_FRAC) if n_seco else np.zeros((CA.N, CA.N), bool)
    # 2ª passada: leitura nos intervalos dentro de eventos
    alvo = iv[iv.evento >= 0].copy()
    est = alvo.drop_duplicates("estacao").set_index("estacao")
    pos = {s: CA.pixel_de(r.lat, r.lon) for s, r in est.iterrows()}
    alvo["img"] = alvo.fim.map(imagem_do_intervalo)
    por_img = {t: g for t, g in alvo.groupby("img")}
    lin = []
    existentes = {pd.Timestamp(p.name[:12], tz="UTC"): p for p in arquivos}
    for t, g in por_img.items():
        p = existentes.get(t)
        if p is None:
            continue
        a = np.asarray(Image.open(p).convert("RGBA"))
        cinza = (a[..., 3] > 0) & (a[..., 0] == CINZA[0]) & (a[..., 1] == CINZA[1]) & (a[..., 2] == CINZA[2])
        c_s = CA.campo_de_array(a, mascara=masc_seca).lo
        c_16 = CA.campo_de_array(a, mascara=masc16).lo
        for r in g.itertuples():
            li, co = pos[r.estacao]
            if not (0 <= li < CA.N and 0 <= co < CA.N):
                continue
            px, m3, gr = leitura(c_s, cinza, li, co)
            px16, m16, _ = leitura(c_16, cinza, li, co)
            lin.append((r.estacao, r.fim, r.evento, r.mm, r.lat, r.lon, px, m3, px16, m16, gr))
    d = pd.DataFrame(lin, columns=["estacao", "fim", "evento", "pluv_mm", "lat", "lon", "pixel", "viz3", "pixel_m16",
                                   "viz3_m16", "cinza"])
    d["km"] = km_radar(d.lat, d.lon)
    res = {"pre_registro": "projeto-mapi-api/docs/PRE-REGISTRO-RADAR-R1-UTILIDADE.md (api 86897f6)",
           "legenda": LG.VERSAO, "legenda_inferida": LG.INFERIDA, "periodo": [str(INICIO), str(FIM)],
           "blocos_sha256": hashlib.sha256(BLOCOS.read_bytes()).hexdigest(), "imagens": len(arquivos),
           "intervalos": int(len(iv)), "eventos": int(len(ev)), "dias_secos": len(secos), "imagens_dias_secos": n_seco,
           "pixels_mascara_onda16": int(masc16.sum()), "pixels_mascara_dias_secos": int(masc_seca.sum()),
           "pares_lidos": int(len(d)), "pares_em_cinza": int(d.cinza.sum()),
           "pares_sem_valor": {"viz3": int(d.viz3.isna().sum()), "pixel": int(d.pixel.isna().sum())}}
    res["criterio_3x3_mascara_seca"] = metricas(d.viz3, d.pluv_mm, d.evento)
    res["veredito"] = veredito(res["criterio_3x3_mascara_seca"])
    res["relato"] = {"pixel_mascara_seca": metricas(d.pixel, d.pluv_mm, d.evento),
                     "3x3_mascara_onda16": metricas(d.viz3_m16, d.pluv_mm, d.evento),
                     "pixel_mascara_onda16": metricas(d.pixel_m16, d.pluv_mm, d.evento),
                     "3x3_por_faixa_km": {f"{a}-{b}": metricas(d.viz3[(d.km > a) & (d.km <= b)], d.pluv_mm[(d.km > a) & (d.km <= b)],
                                                               d.evento[(d.km > a) & (d.km <= b)]) for a, b in FAIXAS_KM}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({k: res[k] for k in ("imagens", "eventos", "pares_lidos", "veredito")}, ensure_ascii=False))
    print(json.dumps(res["criterio_3x3_mascara_seca"], indent=1))
    return res


if __name__ == "__main__":
    {"extrair": extrair, "rodar": rodar}[sys.argv[1] if len(sys.argv) > 1 else "rodar"]()
