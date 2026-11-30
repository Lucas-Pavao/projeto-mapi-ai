"""
Onda 16, Fase 13: o alerta único reconstruído nos 5,17 anos com as regras pré-registradas em
projeto-mapi-api/docs/PRE-REGISTRO-FISICA-CANAIS.md (A captação, B carga, C assoreamento, D canal) e o critério de adoção:
uma regra entra em NIVEL num ponto se, com as regras do ponto juntas, os dias com ALERTA por ano não passam dos dias por ano
com chuva FORTE no ponto (soma móvel de 60 min >= 25,15 mm). Se não passar, sai a regra que mais aumenta os dias com ALERTA
sozinha, e repete. Nada aqui é comparado com dia de alagamento.

Mesma máquina de reconstrucao.py (estado = 24 h medidas antes de t, começando vazio; janela com lacuna = sem cálculo; chuva
prevista do rain_v1 com o pico do rain_v1p no passo do meio; ALERTA com Q_max no q50, ATENÇÃO com Q_min no q95), vetorizada
sobre as linhas, com o canal (canal.py) e a captação (bucket10.Captacao) passo a passo. Uso: python -m mapi_ai.flood.criterio_fase13
"""
from __future__ import annotations

import json
from itertools import combinations

import joblib
import numpy as np
import pandas as pd

from mapi_ai import bucket10 as B10
from mapi_ai import canal as K
from mapi_ai import fatores_5anos as F5
from mapi_ai.flood import capacidade as CAP
from mapi_ai.flood import config as FC
from mapi_ai.flood import reconstrucao as RE
from mapi_ai.rain import config as RC
from mapi_ai.rain import dataset as RD
from mapi_ai.rain import perfil as PF

OUT = RC.ROOT / "reports" / "fase13"
FORTE_60MIN_MM = 25.15
C_ESC = 0.86
F_E = 0.6
PROB_ON = 0.5
TZ = "America/Recife"
# point_terrain.street_elevation_m do terrain_run 3 (raio de 3 m), consulta de 2026-11-29: a cota que a API manda ao vivo
RUA_MDT = {"AV_RECIFE_IBURA": 1.31, "CIN_UFPE": 7.679, "AGAMENON_DERBY": 2.43, "JABOATAO_CENTRO": 41.61,
           "MASCARENHAS_IMBIRIBEIRA": 2.18}
# AlertaProperties.Refluxo: soleira no MDT, diâmetro e modo de hoje (Ibura INFO desde a Fase 3; Derby em revisão)
SAIDA = {"AV_RECIFE_IBURA": (-0.72, 0.6, "INFO"), "AGAMENON_DERBY": (-1.03, 0.4, "NIVEL"),
         "MASCARENHAS_IMBIRIBEIRA": (0.638, 0.6, "NIVEL")}
# P(galeria entupida) no regime permanente da emenda 1 da 156 (resposta ao vivo de 29/11; Derby: PROGRESSO O16-F1b)
P_E = {"AV_RECIFE_IBURA": 0.4407, "MASCARENHAS_IMBIRIBEIRA": 0.5955, "AGAMENON_DERBY": 0.387}
REGRAS = ("A", "B", "C", "D")


# ---------- funções do critério ----------
def dias_forte_por_ano(serie: pd.Series) -> float:
    """Dias (Recife) com soma móvel de 60 min >= 25,15 mm, por ano de série válida (passos de 10 min não nulos)."""
    s = serie.astype(float)
    forte = s.rolling(6, min_periods=6).sum() >= FORTE_60MIN_MM
    dias = pd.Index(s.index[forte.to_numpy()].tz_convert(TZ).date).nunique()
    anos = s.notna().sum() / (144 * 365.25)
    return float(dias / anos) if anos > 0 else float("nan")


def dias_por_ano(flag: np.ndarray, t: pd.Series, anos: float) -> float:
    on = np.asarray(flag, bool)
    if not on.any():
        return 0.0
    return float(pd.Index(pd.to_datetime(t[on], utc=True).dt.tz_convert(TZ).dt.date).nunique() / anos)


# Emenda 4 do pré-registro: regras que não saem pelo critério. Ibura A e Mascarenhas B por decisão do Lucas (29/11, "pode
# aplicar tudo"); Ibura C porque já passou na primeira rodada.
FIXAS = {"AV_RECIFE_IBURA": ("A", "C"), "MASCARENHAS_IMBIRIBEIRA": ("B",)}


def caminho_do_criterio(aplicaveis, fixas, dias, forte):
    """Seção 5 do pré-registro: começa com todas as regras aplicáveis; enquanto os dias com ALERTA por ano passarem dos
    dias de chuva FORTE, sai a regra (não fixa) que mais aumenta os dias com ALERTA na rodada isolada. dias(regras) devolve
    os dias com ALERTA por ano. Devolve (regras que ficam, caminho)."""
    ativas, hist, hoje = list(aplicaveis), [], dias(())
    while ativas:
        n = dias(tuple(ativas))
        ok = adota(n, forte)
        passo = {"regras": "".join(sorted(ativas)), "dias_ALERTA_ano": n, "passa": ok}
        if fixas:
            passo["fixas"] = sorted(fixas)
        hist.append(passo)
        removiveis = [r for r in ativas if r not in fixas]
        if ok or not removiveis:
            break
        ativas.remove(max(removiveis, key=lambda x: dias((x,)) - hoje))
    return ativas, hist


def adota(dias_alerta_ano: float, dias_forte_ano: float) -> bool:
    return bool(dias_alerta_ano <= dias_forte_ano)


# ---------- motor vetorizado ----------
def ponto_step(V, P, f, area, bocas, cano_step, q_step, C=C_ESC):
    """Um passo do balde do ponto para um vetor de linhas (mesma conta de bucket10.simular_passos com Captacao)."""
    qin = C * P * area / 1000.0
    capt = np.zeros_like(P)
    for a_i, q_i in bocas:
        capt = capt + np.minimum(q_i, C * P * a_i / 1000.0)
    cap = q_step if cano_step is None else np.minimum(q_step, np.maximum(0.0, cano_step - capt))
    v = V + np.maximum(0.0, qin - capt)
    return np.maximum(0.0, v - np.minimum(cap * f, v))


def canal_step(Vc, P, mare, c: K.Canal, cap_step, C=C_ESC, bomba_step=None):
    """Um passo do canal (mesma conta de canal.simular_canal) para um vetor de linhas. Devolve (V, z)."""
    zc, vc, b = c.z_curva_m, c.v_curva_m3, c.base_mdt_m
    v = Vc + C * P * c.area_bacia_m2 / 1000.0
    z = b + np.interp(v, vc, zc)
    den = np.maximum(z - b, 1e-12)
    fat = np.where(z > b, np.sqrt(np.clip((z - np.maximum(mare, b)) / den, 0.0, 1.0)), 0.0)
    bomba = (c.bomba_m3s or 0.0) * 600.0 if bomba_step is None else bomba_step
    v = v - np.minimum(v, cap_step * fat + bomba)
    if not c.comporta:
        v = np.maximum(v, np.where(mare > b, np.interp(np.maximum(mare - b, 0.0), zc, vc), 0.0))
    return v, b + np.interp(v, vc, zc)


class Config:
    """Um ponto numa ponta da capacidade com um conjunto de regras ligadas."""

    def __init__(self, slug, ter, regras, ponta, fx, cx, canal, f_state=1.0):
        self.slug, self.ter, self.r = slug, ter, set(regras)
        hi = ponta == "hi"
        p0 = B10.Params10()
        if fx is None:
            q = p0.q_passo_m3(ter.area_m2)
        else:
            q = (fx.q_max_m3s if hi else fx.q_min_m3s) * 600.0
            if "C" in self.r and not hi and fx.q_min_assoreado_m3s and self.slug not in P_E:
                q = fx.q_min_assoreado_m3s * 600.0
        self.q = q * f_state
        self.area, self.bocas, self.cano = ter.area_m2, (), None
        if "A" in self.r and cx is not None:
            cap = cx[0] if hi else cx[1]
            self.area = cap.area_m2
            self.bocas = tuple((a, q_i * 600.0) for a, q_i in cap.bocas)
            self.cano = None if cap.cano_m3s is None else cap.cano_m3s * 600.0 * f_state
        self.canal = canal if "D" in self.r else None
        self.cap_canal = None if self.canal is None else K.capacidade_m3s(canal, "central" if hi else "pessimista") * 600.0
        self.bomba_canal = None if self.canal is None else K.bomba_m3s(canal, "central" if hi else "pessimista") * 600.0
        s = SAIDA.get(slug)
        self.sill, self.diam, self.modo_hoje = (None, None, "OFF") if s is None else s
        self.rua = RUA_MDT[slug]

    def fator(self, mare_mdt, z_canal):
        if self.sill is None:
            return np.ones_like(mare_mdt)
        if self.canal is not None:
            return B10.fator_carga(z_canal, self.sill, self.rua)
        if "B" in self.r:
            return B10.fator_carga(mare_mdt, self.sill, self.rua)
        if self.modo_hoje == "NIVEL":
            return B10.fator_refluxo(mare_mdt + F5.DELTA, self.sill + F5.DELTA, self.diam)
        return np.ones_like(mare_mdt)

    def sheet_mm(self, V, zc):
        z = np.interp(V, self.ter.v_curva_m3, self.ter.z_curva_m)
        h = np.where(V > 0, 1000.0 * np.maximum(0.0, z - self.ter.rua_rel_m), 0.0)
        if self.canal is not None:
            h = np.maximum(h, 1000.0 * np.maximum(0.0, zc - self.rua))
        return h

    def step(self, V, Vc, P, mare):
        zc = None
        if self.canal is not None:
            Vc, zc = canal_step(Vc, P, mare, self.canal, self.cap_canal, bomba_step=self.bomba_canal)
        f = self.fator(mare, zc)
        V = ponto_step(V, P, f, self.area, self.bocas, self.cano, self.q)
        return V, Vc, zc


def estado(cfg: Config, mm, mare, rows_ok_idx):
    """Volumes do ponto e do canal em t, a partir de 24 h antes, vazios."""
    V = np.zeros(len(rows_ok_idx)); Vc = np.zeros(len(rows_ok_idx)); zc = None
    for k in range(RE.WINDOW):
        j = rows_ok_idx - RE.WINDOW + 1 + k
        V, Vc, zc = cfg.step(V, Vc, mm[j], mare[j])
    if zc is None:
        zc = np.zeros(len(rows_ok_idx))
    return V, Vc, zc


def projeta(cfg: Config, V0, Vc0, zc0, acc, peak, h, mare, pos):
    n = h * 6
    acc = np.maximum(acc, 0.0)
    if peak is None:
        pk, rest, mid = acc / n, acc / n, -1
    else:
        pk = np.minimum(np.maximum(peak, 0.0), acc)
        rest, mid = (acc - pk) / (n - 1), (n - 1) // 2
    V, Vc, zc = V0.copy(), Vc0.copy(), zc0.copy()
    hmax = cfg.sheet_mm(V, zc)
    L = len(mare)
    for k in range(n):
        P = pk if k == mid else rest
        V, Vc, zc2 = cfg.step(V, Vc, P, mare[np.minimum(pos + k + 1, L - 1)])
        zc = zc if zc2 is None else zc2
        hmax = np.maximum(hmax, cfg.sheet_mm(V, zc))
    return hmax / 10.0


class Ponto:
    def __init__(self, slug, t, ds, g, pred, pk):
        self.slug = slug
        self.ter = B10.Terreno(float(t["area_m2"]), np.asarray(t["z"], float), np.asarray(t["v"], float), float(t["rua_rel_m"]))
        self.rows = ds.loc[g, ["t", "part"]].reset_index(drop=True)
        s = pd.read_csv(RE.SERIES / f"serie10min_{slug}.csv.gz", parse_dates=["slot_end_utc"]).set_index("slot_end_utc")
        self.serie = s.mm.astype(float)
        mm = s.mm.to_numpy(dtype=float)
        mare_nr, _ = F5.tide_10min(pd.DatetimeIndex(s.index))
        self.mare = mare_nr - F5.DELTA
        self.mm = np.where(np.isnan(self.mare), np.nan, mm)
        self.pos = s.index.get_indexer(self.rows.t)
        okpos = self.pos >= 0
        gaps = pd.Series(np.isnan(self.mm).astype(int)).rolling(RE.WINDOW, min_periods=RE.WINDOW).sum().to_numpy() == 0
        self.ok = np.zeros(len(self.rows), bool)
        self.ok[okpos] = gaps[self.pos[okpos]]
        self.idx = np.flatnonzero(self.ok)
        self.pr = {h: pred[RE.CHOSEN[h]].loc[g].reset_index(drop=True) for h in FC.HORIZONS}
        self.pk = pk.loc[g].reset_index(drop=True)
        self.fx, self.cx, self.canal = CAP.faixa(slug), CAP.captacao(slug), K.carregar(slug)
        self.anos = len(self.idx) / (144 * 365.25)

    def aplicaveis(self):
        out = []
        if self.cx is not None and abs(self.cx[2]["area_qualquer_via_m2"] - self.ter.area_m2) > 1.0 or (
                self.cx is not None and self.cx[2].get("bocas")):
            out.append("A")
        if self.slug in SAIDA:
            out.append("B")
        if self.slug in P_E or (self.fx is not None and self.fx.q_min_assoreado_m3s):
            out.append("C")
        if self.canal is not None and not self.canal.motivo_off:
            out.append("D")
        return out

    def _nivel(self, cfg: Config, sc: str):
        mm_r, pos = self.mm, self.pos[self.idx]
        V0, Vc0, zc0 = estado(cfg, self.mm, self.mare, pos)
        lig = np.zeros(len(self.idx), bool)
        for h in FC.HORIZONS:
            acc = self.pr[h][f"{sc}_{h}h"].to_numpy()[self.idx]
            peak = self.pk[f"pk_{sc}_{h}h"].to_numpy()[self.idx]
            ok = ~np.isnan(acc)
            cm = np.zeros(len(self.idx))
            cm[ok] = projeta(cfg, V0[ok], Vc0[ok], zc0[ok], acc[ok], peak[ok], h, self.mare, pos[ok])
            lig |= cm >= FC.HCRIT_CM
        return lig

    def flags(self, regras):
        """(t, ALERTA, ATENÇÃO) por linha calculada, com as regras dadas (a mesma conta de rodada)."""
        r = set(regras)
        hi = self._nivel(Config(self.slug, self.ter, r, "hi", self.fx, self.cx, self.canal), "q50")
        if "C" in r and self.slug in P_E:
            clog = self._nivel(Config(self.slug, self.ter, r, "hi", self.fx, self.cx, self.canal, f_state=F_E), "q50")
            pe = P_E[self.slug]
            hi = ((1 - pe) * hi + pe * clog) >= PROB_ON
        lo = self._nivel(Config(self.slug, self.ter, r, "lo", self.fx, self.cx, self.canal), "q95")
        return self.rows.t.iloc[self.idx].reset_index(drop=True), hi, lo & ~hi

    def rodada(self, regras) -> dict:
        r = set(regras)
        hi = self._nivel(Config(self.slug, self.ter, r, "hi", self.fx, self.cx, self.canal), "q50")
        if "C" in r and self.slug in P_E:
            clog = self._nivel(Config(self.slug, self.ter, r, "hi", self.fx, self.cx, self.canal, f_state=F_E), "q50")
            pe = P_E[self.slug]
            hi = ((1 - pe) * hi + pe * clog) >= PROB_ON
        lo = self._nivel(Config(self.slug, self.ter, r, "lo", self.fx, self.cx, self.canal), "q95")
        alerta = hi
        atencao = lo & ~alerta
        t = self.rows.t.iloc[self.idx].reset_index(drop=True)
        meses = self.anos * 12
        lig = alerta | atencao
        return {"regras": "".join(sorted(r)) or "hoje", "dias_ALERTA_ano": round(dias_por_ano(alerta, t, self.anos), 2),
                "dias_ALERTA_ou_ATENCAO_ano": round(dias_por_ano(lig, t, self.anos), 2),
                "horas_ALERTA": round(float(alerta.sum()) / 6, 1), "horas_ATENCAO": round(float(atencao.sum()) / 6, 1),
                "episodios_ALERTA_ponto_mes": round(RE.episodes(alerta, t) / meses, 2),
                "episodios_ALERTA_ou_ATENCAO_ponto_mes": round(RE.episodes(lig, t) / meses, 2),
                "fracao_do_tempo_ligado_pct": round(100 * float(lig.mean()), 2)}


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    ds = RD.load()
    ds = ds[ds.part != "guard"].reset_index(drop=True)
    terr = {t["slug"]: t for t in json.loads((RE.SERIES / "terreno.json").read_text()) if t["z"]}
    ds = ds[ds.slug.isin(terr)].reset_index(drop=True)
    pred = {n: joblib.load(RC.MODELS_DIR / f"{n}.joblib").predict(ds) for n in sorted(set(RE.CHOSEN.values()))}
    pk = PF.predict_peak(joblib.load(PF.MODEL_PATH)["models"], ds)
    res = {"metodo": __doc__.strip(), "pre_registro": "projeto-mapi-api/docs/PRE-REGISTRO-FISICA-CANAIS.md",
           "constantes": {"forte_60min_mm": FORTE_60MIN_MM, "f_E": F_E, "prob_on": PROB_ON, "rua_mdt_m": RUA_MDT,
                          "saida": SAIDA, "p_E": P_E}, "pontos": {}}
    for slug, t in terr.items():
        g = ds.index[ds.slug == slug]
        pt = Ponto(slug, t, ds, g, pred, pk)
        forte = dias_forte_por_ano(pt.serie)
        apl = pt.aplicaveis()
        rod = {"hoje": pt.rodada(())}
        for r in apl:
            rod[r] = pt.rodada((r,))
        def dias(regras, pt=pt, rod=rod):
            chave = "".join(sorted(regras)) or "hoje"
            if chave not in rod:
                rod[chave] = pt.rodada(regras)
            return rod[chave]["dias_ALERTA_ano"]

        fixas = tuple(r for r in FIXAS.get(slug, ()) if r in apl)
        ativas, historico = caminho_do_criterio(apl, fixas, dias, forte)
        res["pontos"][slug] = {"status_terreno": t["status"], "anos_calculados": round(pt.anos, 2),
                               "dias_FORTE_ano": round(forte, 2), "regras_aplicaveis": apl, "rodadas": rod,
                               "caminho_do_criterio": historico, "adotadas": sorted(ativas), "fixas_emenda4": list(fixas),
                               "ficam_INFO": sorted(set(apl) - set(ativas))}
        print(slug, "FORTE/ano", round(forte, 2), "| hoje", rod["hoje"]["dias_ALERTA_ano"], "| adotadas", sorted(ativas),
              "| caminho", historico, flush=True)
    (OUT / "resultado.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    return res


if __name__ == "__main__":
    run()
