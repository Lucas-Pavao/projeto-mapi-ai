"""
Diagnóstico b e c (reports/radar/DIAGNOSTICO.md, regras escritas antes).
b1: a imagem com mais pixels ≥ 25 mm/h a até 30 km do Recife, com as estações sobrepostas (posição calculada e escolhida em a).
b2: o arquivo gravado é a mesma imagem que o servidor do painel entrega? (SHA-256 de imagens recentes) e a imagem sobre a
    linha de costa do Recife (bairros.geojson), na extensão do painel.
c:  em que tipo de pixel cai a chuva medida nos blocos de 10 min (cor da legenda, transparente, cinza, outra cor, máscara);
    e se a máscara apagou eco.
Uso: python -m mapi_ai.radar.diagnostico_visual
"""
from __future__ import annotations

import hashlib
import json
import urllib.request

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from mapi_ai.radar import campo as CA
from mapi_ai.radar import conferencia as CF
from mapi_ai.radar import legenda as LG
from mapi_ai.rain import config as RC

FIG = CF.OUT / "figuras"
RECIFE = (-8.063, -34.871)          # Marco Zero
BAIRROS = RC.ROOT.parent / "fontes" / "recife-bairros" / "bairros.geojson"
PONTOS = {"Derby": (-8.054324, -34.896875), "CIn": (-8.05531, -34.95116), "Ibura": (-8.107984, -34.927161),
          "Jaboatão": (-8.111854, -35.013919), "Mascarenhas": (-8.107134, -34.911454)}
SERVIDOR = "https://barramento2.apac.pe.gov.br/imagens_radar/"


def _dist_km(lat, lon, la0, lo0):
    p1, p2 = np.radians(la0), np.radians(lat)
    return 2 * 6371 * np.arcsin(np.sqrt(np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon - lo0) / 2) ** 2))


def _valores(a: np.ndarray) -> np.ndarray:
    v = np.full(a.shape[:2], np.nan)
    v[a[..., 3] == 0] = 0.0
    for rgb in LG.CORES:
        m = (a[..., 3] > 0) & (a[..., 0] == rgb[0]) & (a[..., 1] == rgb[1]) & (a[..., 2] == rgb[2])
        v[m] = LG.valor(rgb)
    return v


def _contorno():
    g = json.loads(BAIRROS.read_text())
    linhas = []
    for f in g["features"]:
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            for anel in poly:
                linhas.append(np.array(anel))
    return linhas


def _px(lat, lon, dl=0, dc=0):
    li, co = CA.pixel_de(lat, lon)
    return li + dl, co + dc


def _figura(a, titulo, arquivo, estacoes=None, deslocamentos=((0, 0),), janela=70):
    l0, c0 = CA.pixel_de(*RECIFE)
    sl = (slice(l0 - janela, l0 + janela), slice(c0 - janela, c0 + janela))
    fig, axs = plt.subplots(1, len(deslocamentos), figsize=(7 * len(deslocamentos), 7), squeeze=False)
    for ax, (dl, dc) in zip(axs[0], deslocamentos):
        ax.set_facecolor("#f4f4f4")
        ax.imshow(a[sl], extent=(c0 - janela, c0 + janela, l0 + janela, l0 - janela), interpolation="nearest")
        for ln in _contorno():
            pts = np.array([CA.pixel_de(la, lo) for lo, la in ln[:, :2]])
            ax.plot(pts[:, 1] + 0.5, pts[:, 0] + 0.5, color="black", lw=0.3, alpha=0.6)
        for nome, (la, lo) in PONTOS.items():
            li, co = _px(la, lo)
            ax.plot(co + 0.5, li + 0.5, marker="*", color="black", ms=9)
            ax.annotate(nome, (co + 1.5, li), fontsize=7)
        if estacoes is not None:
            for r in estacoes.itertuples():
                li, co = _px(r.lat, r.lon, dl, dc)
                cor = "#888888" if pd.isna(r.mm) else ("#d00000" if r.mm >= 2 else "#ff9000" if r.mm >= 0.2 else "#ffffff")
                ax.plot(co + 0.5, li + 0.5, marker="o", ms=8, mfc=cor, mec="black")
        ax.set_xlim(c0 - janela, c0 + janela); ax.set_ylim(l0 + janela, l0 - janela)
        ax.set_title(f"{titulo}\nestações em ({dl:+d} linhas, {dc:+d} colunas)" if estacoes is not None else titulo, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.text(0.01, 0.01, "Legenda inferida, não validado. Contorno: bairros do Recife. Estação: branco < 0,2 mm; laranja 0,2–2; "
             "vermelho ≥ 2 mm em 10 min; cinza = sem bloco de 10 min.", fontsize=7)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / arquivo, dpi=110, bbox_inches="tight")
    plt.close(fig)


def run() -> dict:
    res = {"regras": "reports/radar/DIAGNOSTICO.md, seções b e c", "legenda": LG.VERSAO}
    arqs = sorted(CA.RADAR_DIR.glob("2026/11/*/*.cappi1km_trans.png"))
    lat, lon = CA._grade_latlon()
    perto = _dist_km(lat, lon, *RECIFE) <= 30
    mascara = CF._mascara(arqs)
    est = pd.read_csv(CF.ESTACOES, parse_dates=["ts_utc", "interval_start_utc"])
    est = est[est.source == "CEMADEN_PED"].copy()
    est["dur"] = (est.ts_utc - est.interval_start_utc).dt.total_seconds() / 60
    b10 = est[est.dur == 10]
    coords = est.drop_duplicates("canonical_id")[["canonical_id", "lat", "lon"]]

    # ---- b1 + parte de c (eco na máscara)
    melhor, n_melhor = None, -1
    mascara_com_cor = np.zeros(mascara.shape, int)
    n_eco_perto = 0
    for p in arqs:
        a = np.asarray(Image.open(p).convert("RGBA"))
        v = _valores(a)
        n = int(np.nansum((v >= 25) & perto))
        if n > n_melhor:
            melhor, n_melhor = p, n
        if np.nansum((v > 0) & perto) > 0:
            n_eco_perto += 1
            mascara_com_cor += mascara & ~np.isnan(v) & (v > 0)
    t = pd.Timestamp(melhor.name[:12], tz="UTC")
    blocos = b10[(b10.interval_start_utc < t) & (b10.ts_utc >= t)][["canonical_id", "value"]].rename(columns={"value": "mm"})
    estac = coords.merge(blocos, on="canonical_id", how="left")
    estac = estac[_dist_km(estac.lat.to_numpy(), estac.lon.to_numpy(), *RECIFE) <= 40]
    esc = json.loads((CF.OUT / "diagnostico_grade.json").read_text())["escolhido"]
    a = np.asarray(Image.open(melhor).convert("RGBA"))
    _figura(a, f"CAPPI 1 km {t:%d/%m %Hh%M} UTC (mais pixels ≥ 25 mm/h a 30 km do Recife: {n_melhor})",
            f"estacoes_sobre_radar_{t:%Y%m%d%H%M}.png", estac, ((0, 0), (esc["dl"], esc["dc"])))
    res["b1"] = {"imagem": melhor.name, "pixels_25mm_30km": n_melhor, "estacoes_no_quadro": int(len(estac)),
                 "estacoes_com_bloco_10min": int(estac.mm.notna().sum()),
                 "estacoes_com_chuva_0_2": int((estac.mm >= 0.2).sum()),
                 "figura": f"figuras/estacoes_sobre_radar_{t:%Y%m%d%H%M}.png"}

    # ---- b2: gravado = servidor do painel?
    rows = []
    recentes = sorted(arqs)[-36:]
    for p in recentes[::6]:
        try:
            with urllib.request.urlopen(SERVIDOR + p.name, timeout=30) as r:
                srv = hashlib.sha256(r.read()).hexdigest()
        except Exception as e:  # noqa: BLE001
            srv = f"erro: {type(e).__name__}"
        rows.append({"arquivo": p.name, "sha_gravado": hashlib.sha256(p.read_bytes()).hexdigest(), "sha_servidor": srv})
    res["b2_sha"] = rows
    res["b2_iguais"] = sum(r["sha_gravado"] == r["sha_servidor"] for r in rows)
    # imagem recente com mais eco perto da costa, sobre o contorno
    cand = []
    for p in recentes:
        v = _valores(np.asarray(Image.open(p).convert("RGBA")))
        cand.append((int(np.nansum((v > 0) & perto)), p))
    n_eco, p_cost = max(cand)
    _figura(np.asarray(Image.open(p_cost).convert("RGBA")),
            f"Gravado {p_cost.name[:12]} sobre os bairros do Recife, na extensão do painel ({n_eco} px com eco a 30 km)",
            f"gravado_x_painel_{p_cost.name[:12]}.png")
    res["b2_figura"] = {"imagem": p_cost.name, "pixels_eco_30km": n_eco, "figura": f"figuras/gravado_x_painel_{p_cost.name[:12]}.png"}

    # ---- c: onde cai a chuva medida
    alcance = CA.dentro_do_alcance()
    cats = {}
    for r in b10[b10.value >= CF.LIMIAR_MM].itertuples():
        ts = CF.instantes(r.interval_start_utc, r.ts_utc)
        if not ts or not CF._arquivo(ts[0]).exists():
            k = "sem imagem"
        else:
            li, co = CA.pixel_de(r.lat, r.lon)
            px = np.asarray(Image.open(CF._arquivo(ts[0])).convert("RGBA"))[li, co]
            if not alcance[li, co]:
                k = "fora do alcance"
            elif mascara[li, co]:
                k = "máscara fixa"
            elif px[3] == 0:
                k = "transparente (0)"
            elif tuple(px[:3]) == (200, 200, 200):
                k = "cinza 200,200,200"
            elif LG.classe(px) is not None:
                k = "cor da legenda"
            else:
                k = "outra cor fora da legenda"
        c = cats.setdefault(k, {"blocos": 0, "mm": 0.0})
        c["blocos"] += 1; c["mm"] = round(c["mm"] + float(r.value), 1)
    tot = sum(c["blocos"] for c in cats.values())
    res["c_categorias"] = cats
    frac_mascara = cats.get("máscara fixa", {"blocos": 0})["blocos"] / tot if tot else 0.0
    frac_px = (mascara_com_cor / max(n_eco_perto, 1))
    res["c_mascara"] = {"pixels_mascara": int(mascara.sum()), "frac_blocos_molhados_na_mascara": round(frac_mascara, 3),
                        "imagens_com_eco_30km": n_eco_perto,
                        "pixels_mascara_com_cor_em_mais_de_5pct": int((frac_px > 0.05).sum()),
                        "mascara_apagou_eco": bool(frac_mascara > 0.10 or (frac_px > 0.05).any())}
    (CF.OUT / "diagnostico_visual.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "b2_sha"}, indent=1, ensure_ascii=False, default=str))
    print("b2 iguais:", res["b2_iguais"], "de", len(rows))
    return res


if __name__ == "__main__":
    run()
