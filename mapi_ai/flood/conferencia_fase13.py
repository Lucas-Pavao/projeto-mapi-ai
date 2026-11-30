"""
Conferência da Fase 13 (seção 6 do pré-registro; não escolhe nada): nível máximo de cada ponto nos dias do catálogo do
ADR 0034 (13 com relato da Defesa Civil a até 2 km e 200 sem relato), com as regras de hoje e com as adotadas em 29/11 (segunda rodada, emenda 4).
Pelo motor da reconstrução (criterio_fase13.py), que dá a mesma conta da reprodução ao vivo; o dia é o de Recife.
Uso: python -m mapi_ai.flood.conferencia_fase13
"""
from __future__ import annotations

import json
from collections import Counter

import joblib
import pandas as pd

from mapi_ai.flood import criterio_fase13 as CF
from mapi_ai.flood import reconstrucao as RE
from mapi_ai.rain import config as RC
from mapi_ai.rain import dataset as RD
from mapi_ai.rain import perfil as PF

CATALOGO = CF.OUT / "catalogo_adr0034_2026-11-29.json"
# modos no ar desde 29/11 (application.yml): Ibura só C (A fica de fora por decisão; B e D em INFO)
# Segunda rodada (emenda 4 do pré-registro): Ibura A e Mascarenhas B por decisão do Lucas; bombas e bacia nova no Derby.
ADOTADAS = {"AV_RECIFE_IBURA": ("A", "C"), "CIN_UFPE": ("A", "C"), "AGAMENON_DERBY": ("A", "B", "C", "D"),
            "JABOATAO_CENTRO": ("C",), "MASCARENHAS_IMBIRIBEIRA": ("B",)}
ORD = {"ALERTA": 2, "ATENCAO": 1, "SEM_ALERTA": 0}


def nivel_do_dia(t, alerta, atencao) -> dict:
    dia = pd.to_datetime(t, utc=True).dt.tz_convert(CF.TZ).dt.date
    df = pd.DataFrame({"dia": dia, "n": [2 if a else 1 if b else 0 for a, b in zip(alerta, atencao)]})
    inv = {v: k for k, v in ORD.items()}
    return {d: inv[int(n)] for d, n in df.groupby("dia").n.max().items()}


def run() -> dict:
    cat = json.loads(CATALOGO.read_text())
    ds = RD.load(); ds = ds[ds.part != "guard"].reset_index(drop=True)
    terr = {t["slug"]: t for t in json.loads((RE.SERIES / "terreno.json").read_text()) if t["z"]}
    ds = ds[ds.slug.isin(terr)].reset_index(drop=True)
    pred = {n: joblib.load(RC.MODELS_DIR / f"{n}.joblib").predict(ds) for n in sorted(set(RE.CHOSEN.values()))}
    pk = PF.predict_peak(joblib.load(PF.MODEL_PATH)["models"], ds)
    niveis = {}
    for slug, t in terr.items():
        pt = CF.Ponto(slug, t, ds, ds.index[ds.slug == slug], pred, pk)
        niveis[slug] = {k: nivel_do_dia(*pt.flags(r)) for k, r in (("hoje", ()), ("adotadas", ADOTADAS[slug]))}
    linhas, resumo = [], Counter()
    for e in cat:
        if e["tipo"] == "REPRISE":
            continue
        dia = pd.Timestamp(e["dia"]).date()
        for p in e["pontos"]:
            s = p["slug"]
            if s not in niveis:
                continue
            a, b = niveis[s]["hoje"].get(dia, "SEM_DADO"), niveis[s]["adotadas"].get(dia, "SEM_DADO")
            linhas.append({"tipo": e["tipo"], "dia": str(dia), "slug": s, "hoje": a, "adotadas": b,
                           "relato_mais_perto_m": p.get("relatoMaisPertoM")})
            resumo[(e["tipo"], s, "hoje", a)] += 1
            resumo[(e["tipo"], s, "adotadas", b)] += 1
    tab = {}
    for (tipo, s, regra, nv), n in resumo.items():
        tab.setdefault(tipo, {}).setdefault(s, {}).setdefault(regra, {})[nv] = n
    out = {"metodo": __doc__.strip(), "adotadas": ADOTADAS, "resumo": tab, "linhas": linhas}
    (CF.OUT / "conferencia.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    o = run()
    for tipo, pts in o["resumo"].items():
        for s, r in pts.items():
            print(tipo, s, "hoje", dict(r.get("hoje", {})), "| adotadas", dict(r.get("adotadas", {})))
