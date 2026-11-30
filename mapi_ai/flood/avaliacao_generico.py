"""
Onda 16, Fase 14: avaliação do balde genérico (projeto-mapi-api/docs/PRE-REGISTRO-BALDE-GENERICO.md, seções 4 a 6).

- Etapa 1: em Ibura, para cada i_eq da grade, os dias por ano de ALERTA e de ALERTA ou ATENÇÃO na reconstrução e o Peirce por
  dia nos dias do catálogo do ADR 0034. Escolhe o i_eq de maior Peirce entre os que cumprem ALERTA <= FORTE e ALERTA ou
  ATENÇÃO <= 2 × FORTE (empate: o maior). Nenhum cumpre: None, e a etapa para.
- Etapa 2: o mesmo i_eq nos 5 pontos, contra o modelo de hoje (regras no ar desde 29/11) e a regra só de chuva, nos dias em
  que os três têm nível; Peirce por ponto e somado, com IC 95% por bootstrap de dias do catálogo (separado por tipo,
  B = 2000, semente 20261130), e o critério da seção 6.

Uso: python -m mapi_ai.flood.avaliacao_generico etapa1 | diagnostico1 | etapa2 --i-eq N
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from mapi_ai.flood import capacidade as CAP
from mapi_ai.flood import conferencia_fase13 as CONF
from mapi_ai.flood import criterio_fase13 as CF
from mapi_ai.flood import generico as G
from mapi_ai.rain import config as RC

OUT = RC.ROOT / "reports" / "generico"
N_BOOT = 2000
SEMENTE = 20261130
CALIBRACAO = "AV_RECIFE_IBURA"


# ---------- dias e medidas ----------
def dias_catalogo(cat: list, slug: str) -> tuple[set, set]:
    """(dias com relato, dias sem relato) do ponto no catálogo; REPRISE fica de fora."""
    com, sem = set(), set()
    for e in cat:
        if e["tipo"] == "REPRISE" or not any(p["slug"] == slug for p in e["pontos"]):
            continue
        (com if e["tipo"] == "COM_RELATO" else sem).add(date.fromisoformat(e["dia"]))
    return com, sem


def dias_avaliados(niveis: dict, com: set, sem: set) -> tuple[set, set]:
    """Tira dos dois conjuntos os dias sem nível calculado (fora do numerador e do denominador)."""
    return {d for d in com if d in niveis}, {d for d in sem if d in niveis}


def _medidas(acertos: int, n_com: int, falsos: int, n_sem: int) -> dict:
    pod = acertos / n_com if n_com else None
    pofd = falsos / n_sem if n_sem else None
    return {"pod": pod, "pofd": pofd, "peirce": None if pod is None or pofd is None else pod - pofd,
            "acertos": acertos, "falsos": falsos, "n_com": n_com, "n_sem": n_sem}


def peirce(alerta: set, com: set, sem: set) -> dict:
    return _medidas(len(alerta & com), len(com), len(alerta & sem), len(sem))


def linhas_avaliacao(cat: list, slug: str, por_modelo: dict) -> list:
    """Uma linha por dia do catálogo do ponto em que todos os modelos têm nível: {tipo, dia, slug, <modelo>: nível}."""
    out = []
    for e in cat:
        if e["tipo"] == "REPRISE" or not any(p["slug"] == slug for p in e["pontos"]):
            continue
        d = date.fromisoformat(e["dia"])
        if all(d in niv for niv in por_modelo.values()):
            out.append({"tipo": e["tipo"], "dia": e["dia"], "slug": slug, **{m: niv[d] for m, niv in por_modelo.items()}})
    return out


def peirce_linhas(linhas: list, modelo: str, slugs: set) -> dict:
    """Peirce somado (contagens somadas antes da razão) sobre os pontos-dia de `slugs`."""
    ls = [x for x in linhas if x["slug"] in slugs]
    com = [x[modelo] == "ALERTA" for x in ls if x["tipo"] == "COM_RELATO"]
    sem = [x[modelo] == "ALERTA" for x in ls if x["tipo"] != "COM_RELATO"]
    return _medidas(sum(com), len(com), sum(sem), len(sem))


def regra_so_chuva(serie: pd.Series) -> dict:
    """ALERTA no dia de Recife com soma móvel de 60 min >= 25,15 mm na série do ponto; SEM_ALERTA se o dia tem dado e não
    teve; dia sem nenhum valor fica de fora."""
    s = serie.astype(float)
    df = pd.DataFrame({"dia": s.index.tz_convert(CF.TZ).date, "tem": s.notna().to_numpy(),
                       "forte": (s.rolling(6, min_periods=6).sum() >= CF.FORTE_60MIN_MM).to_numpy()})
    g = df.groupby("dia").agg(tem=("tem", "any"), forte=("forte", "any"))
    return {d: ("ALERTA" if f else "SEM_ALERTA") for d, t, f in zip(g.index, g.tem, g.forte) if t}


def escolhe_i_eq(linhas: list, forte: float) -> int | None:
    """Maior Peirce entre os i_eq com ALERTA/ano <= FORTE/ano e ALERTA ou ATENÇÃO/ano <= 2 × FORTE/ano; empate: o maior."""
    ok = [x for x in linhas if x["dias_ALERTA_ano"] <= forte and x["dias_ALERTA_ou_ATENCAO_ano"] <= 2 * forte
          and x["peirce"] is not None]
    if not ok:
        return None
    return max(ok, key=lambda x: (round(x["peirce"], 12), x["i_eq"]))["i_eq"]


# ---------- bootstrap ----------
def _boot(linhas: list, modelos: tuple, slugs: set, n: int, semente: int) -> np.ndarray | None:
    """Peirce somado de cada modelo em n réplicas: dias do catálogo sorteados com reposição, separados por tipo; cada dia
    leva todos os seus pontos. Réplica sem dia com relato é descartada. None se não há dia com relato."""
    por_dia = defaultdict(list)
    for x in linhas:
        if x["slug"] in slugs:
            por_dia[(x["tipo"] == "COM_RELATO", x["dia"])].append(x)
    com = [v for (c, _), v in sorted(por_dia.items()) if c]
    sem = [v for (c, _), v in sorted(por_dia.items()) if not c]
    if not com or not sem:
        return None
    n_c = np.array([len(v) for v in com]); n_s = np.array([len(v) for v in sem])
    a_c = np.array([[sum(x[m] == "ALERTA" for x in v) for m in modelos] for v in com])
    a_s = np.array([[sum(x[m] == "ALERTA" for x in v) for m in modelos] for v in sem])
    rng = np.random.default_rng(semente)
    out = []
    for _ in range(n):
        ic = rng.integers(0, len(com), len(com)); is_ = rng.integers(0, len(sem), len(sem))
        out.append(a_c[ic].sum(axis=0) / n_c[ic].sum() - a_s[is_].sum(axis=0) / n_s[is_].sum())
    return np.array(out)


def _ic(v) -> tuple:
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def ic_peirce(linhas: list, modelo: str, slugs: set, n: int = N_BOOT, semente: int = SEMENTE) -> tuple:
    b = _boot(linhas, (modelo,), slugs, n, semente)
    return (None, None) if b is None else _ic(b[:, 0])


def ic_diferenca(linhas: list, a: str, b: str, slugs: set, n: int = N_BOOT, semente: int = SEMENTE) -> tuple:
    """IC do Peirce de a menos o de b, nas mesmas réplicas."""
    r = _boot(linhas, (a, b), slugs, n, semente)
    return (None, None) if r is None else _ic(r[:, 0] - r[:, 1])


# ---------- etapas ----------
def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _hashes(slugs) -> dict:
    from mapi_ai.flood import reconstrucao as RE
    h = {"generico_json": _sha(G.GENERICO_JSON), "captacao_montante": _sha(CAP.CAPTACAO),
         "terreno_json": _sha(RE.SERIES / "terreno.json"), "catalogo": _sha(CONF.CATALOGO),
         **{f"serie10min_{s}": _sha(RE.SERIES / f"serie10min_{s}.csv.gz") for s in slugs}}
    try:
        h["git_ia"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=RC.ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return h


def _carrega():
    import joblib
    from mapi_ai.flood import reconstrucao as RE
    from mapi_ai.rain import dataset as RD
    from mapi_ai.rain import perfil as PF
    ds = RD.load(); ds = ds[ds.part != "guard"].reset_index(drop=True)
    terr = {t["slug"]: t for t in json.loads((RE.SERIES / "terreno.json").read_text()) if t["z"]}
    ds = ds[ds.slug.isin(terr)].reset_index(drop=True)
    pred = {n: joblib.load(RC.MODELS_DIR / f"{n}.joblib").predict(ds) for n in sorted(set(RE.CHOSEN.values()))}
    pk = PF.predict_peak(joblib.load(PF.MODEL_PATH)["models"], ds)
    return ds, terr, pred, pk


def _reconstrucao(alerta, atencao, t, anos) -> dict:
    return {"dias_ALERTA_ano": CF.dias_por_ano(alerta, t, anos),
            "dias_ALERTA_ou_ATENCAO_ano": CF.dias_por_ano(alerta | atencao, t, anos),
            "horas_ALERTA": float(alerta.sum()) / 6, "horas_ATENCAO": float(atencao.sum()) / 6}


def _params(prm: G.ParamsGenerico) -> dict:
    return {k: getattr(prm, k) for k in prm.__dataclass_fields__}


def etapa1(slug: str = CALIBRACAO, com_mare: bool | None = None) -> dict:
    """Sem com_mare, segue G.MARE_NO_NUCLEO (emenda 1: sem maré) e grava etapa1_emenda1.json; a primeira rodada, com maré,
    fica em etapa1.json."""
    com_mare = G.MARE_NO_NUCLEO if com_mare is None else com_mare
    cat = json.loads(CONF.CATALOGO.read_text())
    ds, terr, pred, pk = _carrega()
    pt = CF.Ponto(slug, terr[slug], ds, ds.index[ds.slug == slug], pred, pk)
    prm = G.carregar(slug, float(terr[slug]["area_m2"]), com_mare=com_mare)
    forte = CF.dias_forte_por_ano(pt.serie)
    com0, sem0 = dias_catalogo(cat, slug)
    linhas = []
    for i in G.GRADE_I_EQ:
        t, al, at = G.flags(pt, prm, i)
        niv = CONF.nivel_do_dia(t, al, at)
        com, sem = dias_avaliados(niv, com0, sem0)
        p = peirce({d for d, v in niv.items() if v == "ALERTA"}, com, sem)
        rec = _reconstrucao(al, at, t, pt.anos)
        linhas.append({"i_eq": i, **p, **rec, "passa_1": rec["dias_ALERTA_ano"] <= forte,
                       "passa_2": rec["dias_ALERTA_ou_ATENCAO_ano"] <= 2 * forte,
                       "dias_ATENCAO_catalogo": {"com": sum(niv[d] == "ATENCAO" for d in com),
                                                 "sem": sum(niv[d] == "ATENCAO" for d in sem)}})
        print(i, "mm/h | ALERTA/ano", round(rec["dias_ALERTA_ano"], 2), "| ALERTA ou ATENÇÃO/ano",
              round(rec["dias_ALERTA_ou_ATENCAO_ano"], 2), "| Peirce", p["peirce"], f"({p['acertos']}/{p['n_com']},",
              f"{p['falsos']}/{p['n_sem']})", flush=True)
    escolhido = escolhe_i_eq(linhas, forte)
    res = {"metodo": __doc__.strip(), "pre_registro": "projeto-mapi-api/docs/PRE-REGISTRO-BALDE-GENERICO.md, seção 4",
           "emenda": None if com_mare else "emenda 1: maré fora do núcleo", "slug": slug, "params": _params(prm),
           "anos_calculados": pt.anos, "dias_FORTE_ano": forte,
           "dias_catalogo": {"com": len(com0), "sem": len(sem0)}, "grade": linhas, "i_eq_escolhido": escolhido,
           "hashes": _hashes([slug])}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("etapa1.json" if com_mare else "etapa1_emenda1.json")).write_text(json.dumps(res, indent=1, ensure_ascii=False,
                                                                                     default=str))
    print("FORTE/ano", round(forte, 2), "-> i_eq escolhido:", escolhido, flush=True)
    return res


def volume_para_lamina(ter, cm: float) -> float:
    """Volume (m³) da depressão do ponto quando a água fica `cm` acima da rua."""
    return float(np.interp(ter.rua_rel_m + cm / 100.0, ter.z_curva_m, ter.v_curva_m3))


def resumo_fator(f) -> dict:
    f = np.asarray(f, dtype=float)
    return {"f_menor_0_5": float((f < 0.5).mean()), "f_zero": float((f == 0).mean())}


def diagnostico1(slug: str = CALIBRACAO, grade=G.GRADE_I_EQ) -> dict:
    """Depois da parada da etapa 1, só com a reconstrução (nenhum dia do catálogo): dias por ano com e sem o fator de maré,
    o volume da depressão até 15 cm acima da rua e a fração do tempo com a saída afogada. Não escolhe nada."""
    import dataclasses
    ds, terr, pred, pk = _carrega()
    pt = CF.Ponto(slug, terr[slug], ds, ds.index[ds.slug == slug], pred, pk)
    prm = G.carregar(slug, float(terr[slug]["area_m2"]), com_mare=True)
    sem_mare = dataclasses.replace(prm, mare_entra=False, motivo="DIAGNOSTICO_SEM_MARE")
    linhas = []
    for i in grade:
        r = {"i_eq": i}
        for nome, p in (("com_mare", prm), ("sem_mare", sem_mare)):
            t, al, at = G.flags(pt, p, i)
            r[nome] = _reconstrucao(al, at, t, pt.anos)
        linhas.append(r)
        print(i, "mm/h | com maré", round(r["com_mare"]["dias_ALERTA_ano"], 2), round(r["com_mare"]["dias_ALERTA_ou_ATENCAO_ano"], 2),
              "| sem maré", round(r["sem_mare"]["dias_ALERTA_ano"], 2), round(r["sem_mare"]["dias_ALERTA_ou_ATENCAO_ano"], 2), flush=True)
    res = {"metodo": diagnostico1.__doc__.strip(), "slug": slug, "params": _params(prm), "anos_calculados": pt.anos,
           "dias_FORTE_ano": CF.dias_forte_por_ano(pt.serie),
           "volume_ate_15cm_acima_da_rua_m3": volume_para_lamina(pt.ter, 15.0),
           "entrada_por_mm_m3": CF.C_ESC * prm.area_m2 / 1000.0,
           "saida": resumo_fator(G.fator(prm, pt.mare[pt.pos[pt.idx]])), "grade": linhas, "hashes": _hashes([slug])}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diagnostico_etapa1.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    return res


MODELOS = ("generico", "hoje", "so_chuva")


def criterio(peirce_somado: dict, dias_por_ponto: dict) -> dict:
    """Seção 6 do pré-registro: as três condições juntas, com os valores pontuais."""
    g, h, c = (peirce_somado[m]["peirce"] for m in MODELOS)
    n_ok = sum(1 for v in dias_por_ponto.values() if v["dias_ALERTA_ano"] <= v["dias_FORTE_ano"])
    c1, c2, c3 = g >= h, g > c, n_ok >= 4
    return {"1_generico_ge_hoje": bool(c1), "2_generico_gt_so_chuva": bool(c2),
            "3_alerta_le_forte_em_4_de_5": bool(c3), "pontos_alerta_le_forte": n_ok, "passa": bool(c1 and c2 and c3)}


def etapa2(i_eq: int) -> dict:
    cat = json.loads(CONF.CATALOGO.read_text())
    ds, terr, pred, pk = _carrega()
    linhas, pontos = [], {}
    for slug in terr:
        pt = CF.Ponto(slug, terr[slug], ds, ds.index[ds.slug == slug], pred, pk)
        prm = G.carregar(slug, float(terr[slug]["area_m2"]))
        t, al, at = G.flags(pt, prm, i_eq)
        th, alh, ath = pt.flags(CONF.ADOTADAS[slug])
        niv = {"generico": CONF.nivel_do_dia(t, al, at), "hoje": CONF.nivel_do_dia(th, alh, ath),
               "so_chuva": regra_so_chuva(pt.serie)}
        ls = linhas_avaliacao(cat, slug, niv)
        linhas += ls
        forte = CF.dias_forte_por_ano(pt.serie)
        pontos[slug] = {"params": _params(prm), "anos_calculados": pt.anos, "dias_FORTE_ano": forte,
                        "generico": _reconstrucao(al, at, t, pt.anos), "hoje": _reconstrucao(alh, ath, th, pt.anos),
                        "regras_hoje": list(CONF.ADOTADAS[slug]),
                        "catalogo": {m: {**peirce_linhas(ls, m, {slug}), "ic95": ic_peirce(ls, m, {slug})} for m in MODELOS}}
        print(slug, "| ALERTA/ano genérico", round(pontos[slug]["generico"]["dias_ALERTA_ano"], 2), "FORTE/ano",
              round(forte, 2), "|", {m: pontos[slug]["catalogo"][m]["peirce"] for m in MODELOS}, flush=True)
    todos, transf = set(pontos), set(pontos) - {CALIBRACAO}
    somado = {nome: {m: {**peirce_linhas(linhas, m, s), "ic95": ic_peirce(linhas, m, s)} for m in MODELOS}
              for nome, s in (("5_pontos", todos), ("4_transferidos", transf))}
    dif = {nome: {"generico_menos_hoje": ic_diferenca(linhas, "generico", "hoje", s),
                  "generico_menos_so_chuva": ic_diferenca(linhas, "generico", "so_chuva", s)}
           for nome, s in (("5_pontos", todos), ("4_transferidos", transf))}
    crit = criterio(somado["5_pontos"],
                    {s: {"dias_ALERTA_ano": p["generico"]["dias_ALERTA_ano"], "dias_FORTE_ano": p["dias_FORTE_ano"]}
                     for s, p in pontos.items()})
    res = {"metodo": __doc__.strip(), "pre_registro": "projeto-mapi-api/docs/PRE-REGISTRO-BALDE-GENERICO.md, seções 5 e 6",
           "i_eq": i_eq, "bootstrap": {"n": N_BOOT, "semente": SEMENTE}, "pontos": pontos, "somado": somado,
           "ic95_diferencas": dif, "criterio": crit, "linhas": linhas, "hashes": _hashes(sorted(pontos))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "etapa2.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    print("somado (5 pontos):", {m: somado["5_pontos"][m]["peirce"] for m in MODELOS}, "| critério:", crit, flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=("etapa1", "diagnostico1", "etapa2"))
    ap.add_argument("--i-eq", type=int)
    a = ap.parse_args()
    if a.etapa == "etapa1":
        etapa1()
    elif a.etapa == "diagnostico1":
        diagnostico1()
    else:
        if a.i_eq not in G.GRADE_I_EQ:
            ap.error("--i-eq precisa ser um valor da grade e vir da emenda 1 do pré-registro")
        etapa2(a.i_eq)
