"""
Diagnóstico a (reports/radar/DIAGNOSTICO.md, regras escritas antes): atraso de −180 a +180 min e deslocamento de ±10 px.
A escolha é pelo acerto chove / não chove na 1ª metade cronológica dos blocos de 10 min; a medida é feita uma vez na 2ª.
Uso: python -m mapi_ai.radar.diagnostico_grade
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from PIL import Image

from mapi_ai.radar import campo as CA
from mapi_ai.radar import conferencia as CF
from mapi_ai.radar import legenda as LG

R = 10
ATRASOS = list(range(-180, 181, 10))
LIMIAR = CF.LIMIAR_MM
MIN_COBERTURA = 0.8


def _lut():
    lut = np.full(1 << 24, np.nan, np.float32)
    for rgb in LG.CORES:
        lut[(rgb[0] << 16) | (rgb[1] << 8) | rgb[2]] = LG.valor(rgb)
    return lut


def _cubo(estacoes: dict, mascara: np.ndarray):
    """valor (mm/h) por imagem e janela 21×21 de cada estação; NaN = sem valor (cor fora da legenda, máscara, fora do alcance)."""
    arqs = sorted(CA.RADAR_DIR.glob("2026/11/*/*.cappi1km_trans.png"))
    tempos = [pd.Timestamp(p.name[:12], tz="UTC") for p in arqs]
    lut = _lut()
    fora = ~CA.dentro_do_alcance() | mascara
    cubo = {s: np.full((len(arqs), 2 * R + 1, 2 * R + 1), np.nan, np.float32) for s in estacoes}
    for i, p in enumerate(arqs):
        a = np.asarray(Image.open(p).convert("RGBA")).astype(np.int64)
        v = np.where(a[..., 3] > 0, lut[(a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]], 0.0).astype(np.float32)
        v[fora] = np.nan
        for s, (li, co) in estacoes.items():
            if R <= li < CA.N - R and R <= co < CA.N - R:
                cubo[s][i] = v[li - R:li + R + 1, co - R:co + R + 1]
    return {t: i for i, t in enumerate(tempos)}, cubo


def _metricas(r_mm: np.ndarray, p_mm: np.ndarray) -> dict:
    m = CF.metricas(r_mm, p_mm, LIMIAR)
    return {k: m[k] for k in ("n", "acertos", "falsos", "perdidos", "secos", "acerto", "acerto_balanceado", "pod", "far",
                              "razao_volume_molhados")}


def run() -> dict:
    est = pd.read_csv(CF.ESTACOES, parse_dates=["ts_utc", "interval_start_utc"])
    est = est[est.source == "CEMADEN_PED"].copy()
    est["dur"] = (est.ts_utc - est.interval_start_utc).dt.total_seconds() / 60
    b = est[est.dur == 10].reset_index(drop=True)
    alcance = CA.dentro_do_alcance()
    pos = {r.canonical_id: CA.pixel_de(r.lat, r.lon) for r in b.drop_duplicates("canonical_id").itertuples()}
    pos = {s: lc for s, lc in pos.items() if alcance[lc]}
    b = b[b.canonical_id.isin(pos)].reset_index(drop=True)
    arqs = sorted(CA.RADAR_DIR.glob("2026/11/*/*.cappi1km_trans.png"))
    mascara = CF._mascara(arqs)
    idx, cubo = _cubo(pos, mascara)

    def radar(lag: int) -> np.ndarray:
        """[bloco, 21, 21] em mm no bloco (mm/h × 10/60); NaN = sem imagem ou sem valor."""
        out = np.full((len(b), 2 * R + 1, 2 * R + 1), np.nan, np.float32)
        for k, r in enumerate(b.itertuples()):
            t = r.ts_utc - pd.Timedelta(minutes=5) + pd.Timedelta(minutes=lag)   # imagem com instante em (início, fim]
            i = idx.get(t)
            if i is not None:
                out[k] = cubo[r.canonical_id][i]
        return out * 10.0 / 60.0

    pl = b.value.to_numpy(float)
    r0 = radar(0)[:, R, R]
    uso = (pl >= LIMIAR) | (np.nan_to_num(r0, nan=0.0) >= LIMIAR)
    b, pl = b[uso].reset_index(drop=True), pl[uso]
    corte = b.ts_utc.median()
    h1, h2 = (b.ts_utc <= corte).to_numpy(), (b.ts_utc > corte).to_numpy()

    grade = []
    cache = {}
    for lag in ATRASOS:
        rv = radar(lag) if lag not in cache else cache[lag]   # b já filtrado
        cache[lag] = rv
        for dl in range(-R, R + 1):
            for dc in range(-R, R + 1):
                v = rv[h1, dl + R, dc + R]
                ok = ~np.isnan(v)
                cob = float(ok.mean()) if len(v) else 0.0
                ac = float(((v[ok] >= LIMIAR) == (pl[h1][ok] >= LIMIAR)).mean()) if ok.any() else float("nan")
                grade.append({"atraso_min": lag, "dl": dl, "dc": dc, "cobertura": round(cob, 3), "acerto_1a": ac})
    cands = [g for g in grade if g["cobertura"] >= MIN_COBERTURA and not np.isnan(g["acerto_1a"])]
    cands.sort(key=lambda g: (-g["acerto_1a"], abs(g["atraso_min"]), abs(g["dl"]) + abs(g["dc"]), g["atraso_min"], g["dl"], g["dc"]))
    esc = cands[0]

    def medir(lag, dl, dc, mask):
        v = cache[lag][mask, dl + R, dc + R]
        ok = ~np.isnan(v)
        m = _metricas(v[ok], pl[mask][ok])
        m["cobertura"] = round(float(ok.mean()), 3)
        return m

    ref0 = next(g for g in grade if g["atraso_min"] == 0 and g["dl"] == 0 and g["dc"] == 0)
    res = {"regras": "reports/radar/DIAGNOSTICO.md, seção a", "blocos": int(len(b)), "blocos_1a_metade": int(h1.sum()),
           "blocos_2a_metade": int(h2.sum()), "corte_utc": str(corte), "estacoes": int(b.canonical_id.nunique()),
           "candidatos": len(grade), "candidatos_validos": len(cands),
           "escolhido": esc, "referencia_0_0_0_1a_metade": ref0,
           "segunda_metade_escolhido": medir(esc["atraso_min"], esc["dl"], esc["dc"], h2),
           "segunda_metade_referencia_0_0_0": medir(0, 0, 0, h2),
           "top10_1a_metade": cands[:10],
           "melhor_acerto_por_atraso_1a": {lag: max((g["acerto_1a"] for g in cands if g["atraso_min"] == lag), default=None)
                                           for lag in ATRASOS},
           "grade": grade}
    CF.OUT.mkdir(parents=True, exist_ok=True)
    (CF.OUT / "diagnostico_grade.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    print({k: v for k, v in res.items() if k not in ("grade", "melhor_acerto_por_atraso_1a")})
    print("melhor por atraso:", res["melhor_acerto_por_atraso_1a"])
    return res


if __name__ == "__main__":
    run()
