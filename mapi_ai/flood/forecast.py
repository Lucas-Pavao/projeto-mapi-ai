"""
Alerta de alagamento por regressão (Etapa 1): um único caminho.

1. chuva prevista pelo rain_v1 em (t, t+1h], (t, t+3h], (t, t+6h] (quantis q50 e q95);
2. balde M1a a 10 min partindo do estado do fim da série MEDIDA do ponto (como em /v1/bucket/point10), uma vez por
   cenário e horizonte, com o acumulado previsto espalhado por igual nos passos (declarado em config.DISTRIBUTION);
3. lâmina máxima de cada horizonte, em cm;
4. regra fixa (config.RULE): ALERTA (q50 >= 15 cm), ATENCAO (só q95 >= 15 cm), SEM_ALERTA.

Fatores por ponto (ADR 0030, alerta único): refluxo de maré a cada passo da série e do horizonte e limpeza (Central 156),
cada um em OFF / INFO / NIVEL, com a contribuição devolvida em explanation.factors (mapi_ai/flood/fatores.py).

Falta de dado devolve SEM_DADO com motivo (config.REASONS), nunca SEM_ALERTA e nunca chuva zero.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from mapi_ai import bucket10 as B10
from mapi_ai import canal as K
from mapi_ai.feature_engineering import MissingFeaturesError
from mapi_ai.flood import config as C
from mapi_ai.flood import explain as X
from mapi_ai.flood import capacidade as CAP
from mapi_ai.flood import fatores as FT
from mapi_ai.rain import config as RC
from mapi_ai.version import code_version

ORDER = {"ALERTA": 0, "ATENCAO": 1, "SEM_ALERTA": 2}


def _iso(t: pd.Timestamp) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def model_versions(rain_meta: dict | None) -> dict:
    return {"flood": C.VERSION,
            "rain": {"version": (rain_meta or {}).get("model_version", RC.MODEL_VERSION),
                     "training_data": (rain_meta or {}).get("training_data", "MEASURED"),
                     "target": (rain_meta or {}).get("target", "MEASURED")},
            "bucket": {"version": B10.VERSION, "training_data": "NONE_PHYSICAL", "calibrated": False}}


def _base(rain_meta, issued_at=None) -> dict:
    cv = code_version()
    return {"version": C.VERSION, "model_versions": model_versions(rain_meta), "code_version": cv["commit"],
            "code_dirty": cv["dirty"], "issued_at": issued_at, "hcrit_cm": C.HCRIT_CM, "rule": C.RULE,
            "rule_text": C.RULE_TEXT, "distribution": C.DISTRIBUTION, "sheet_max": C.SHEET_MAX,
            "experimental": True, "experimental_note": C.EXPERIMENTAL_NOTE, "validated": False,
            "attribution": RC.ATTRIBUTION}


def sem_dado(reason: str, detail: str | None = None, rain_meta: dict | None = None, **extra) -> dict:
    out = _base(rain_meta, extra.pop("issued_at", None))
    out.update({"level": "SEM_DADO", "reason": reason, "reason_text": C.REASONS[reason], "reason_detail": detail,
                "worst_horizon_hours": None, "horizons": [], "explanation": None, "sources": [], "missing_inputs": []})
    out.update(extra)
    return out


def forecast_point(*, latitude: float, longitude: float, readings: list, rain_10min_mm: list | None,
                   terrain: B10.Terreno | None, terrain_status: str = "OK", open_meteo: list | None = None,
                   issued_at: str | None = None, rain_model=None, now: str | None = None,
                   tr_anos: float = 5.0, te_min: float = 10.0, slug: str | None = None,
                   refluxo: FT.Refluxo | None = None, limpeza: FT.Limpeza | None = None,
                   area_regra: str = "VIA_CITADA", canal_mode: str = "OFF") -> dict:
    meta = getattr(rain_model, "meta", None)
    extra = {"slug": slug}
    if terrain_status == "EM_REVISAO":
        return sem_dado("TERRENO_EM_REVISAO", "área de contribuição do ponto em revisão", meta, **extra)
    if terrain is None or terrain_status == "SEM_TERRENO":
        return sem_dado("SEM_TERRENO", "o ponto não tem terreno (curva cota-volume) carregado", meta, **extra)
    if not rain_10min_mm:
        return sem_dado("CHUVA_AUSENTE", "série de chuva medida do ponto vazia", meta, **extra)
    gaps = [i for i, v in enumerate(rain_10min_mm) if v is None or not np.isfinite(v)]
    if gaps:
        return sem_dado("SERIE_INCOMPLETA", f"{len(gaps)} passo(s) de 10 min sem leitura na série do ponto "
                        f"(o mais recente a {(len(rain_10min_mm) - 1 - gaps[-1]) * 10} min de agora)", meta, **extra)

    faixa = CAP.faixa(slug)
    p_min, p_max = CAP.params(faixa, tr_anos, te_min)
    observed = np.asarray(rain_10min_mm, dtype=float)
    ref = FT.prepare_refluxo(refluxo, len(observed))
    limp = FT.prepare_limpeza(limpeza)
    if ref["status"] == "SEM_DADO" and ref["mode"] == "NIVEL":
        return sem_dado("MARE_AUSENTE", ref["reason_detail"], meta, **extra)
    ref_on = ref["status"] == "OK" and ref["mode"] == "NIVEL"
    f_obs = ref["f_obs"] if ref_on else None
    f_fut = ref["f_fut"] if ref_on else None

    # Fase 13 (projeto-mapi-api/docs/PRE-REGISTRO-FISICA-CANAIS.md): captação (regra A), ponta mínima assoreada e galeria
    # entupida só na ponta máxima (regra C, emenda 2), canal ao lado do ponto (regra D)
    cx = CAP.captacao(slug) if area_regra == "QUALQUER_VIA_CAPTACAO" else None
    terr_max = terrain if cx is None else replace(terrain, captacao=cx[0])
    terr_min = terrain if cx is None else replace(terrain, captacao=cx[1])
    if (limpeza is not None and limpeza.mode == "NIVEL" and limp["status"] == "SEM_DADO" and faixa is not None
            and faixa.q_min_assoreado_m3s):
        p_min = p_min.com(q_cap_m3s=float(faixa.q_min_assoreado_m3s))
    limp_min = limp
    if limp["status"] == "OK" and limp["f_e"] > 0 and faixa is not None and str(faixa.base).startswith("ESIG"):
        limp_min = {**limp, "f_e": 1.0}       # a ponta mínima do cadastro já tem os 20 cm de sedimento
    can = _prepare_canal(canal_mode, slug, refluxo, len(observed))
    if can["status"] == "SEM_DADO" and canal_mode == "NIVEL":
        return sem_dado("MARE_AUSENTE", can["reason_detail"], meta, **extra)
    canal_aplica = can["status"] == "OK" and canal_mode == "NIVEL"
    run_max, run_min = can.get("run_max"), can.get("run_min")
    c_obs_max = run_max.obs(observed) if run_max is not None else None
    c_obs_min = run_min.obs(observed) if run_min is not None else None
    fo_max = (run_max.fator(c_obs_max["z_m"]) if canal_aplica else None)
    fo_min = (run_min.fator(c_obs_min["z_m"]) if canal_aplica else None)

    # estado de agora com a galeria no melhor estado com fonte (Q_max) e no pior (Q_min)
    obs = B10.simular_passos(observed, terr_max, p_max, f_passo=fo_max if fo_max is not None else f_obs)
    obs_min = B10.simular_passos(observed, terr_min, p_min, f_passo=fo_min if fo_min is not None else f_obs)
    V_end = float(obs["V_m3"][-1])
    h_now_cm = round(float(obs["h_mm"][-1]) / 10.0, 2)
    h_now_cm_min = round(float(obs_min["h_mm"][-1]) / 10.0, 2)
    if canal_aplica:
        h_now_cm = round(max(h_now_cm, float(c_obs_max["transbordo_cm"][-1])), 2)
        h_now_cm_min = round(max(h_now_cm_min, float(c_obs_min["transbordo_cm"][-1])), 2)
    extra.update({"h_now_cm": h_now_cm, "h_now_cm_qmin": h_now_cm_min,
                  "rain_now_10min_mm": float(observed[-1]),
                  "rain_last_60min_measured_mm": round(float(observed[-6:].sum()), 2)})

    if rain_model is None:
        return sem_dado("PREVISAO_INDISPONIVEL", "modelo de previsão de chuva não carregado", meta, **extra)
    try:
        rain, x = rain_model.forecast_with_inputs(latitude, longitude, readings, open_meteo, issued_at, now)
    except MissingFeaturesError:
        return sem_dado("CHUVA_AUSENTE", "nenhuma estação com leitura válida a até 5 km do ponto", meta, **extra)
    except Exception as e:  # rain_v1 quebrado conta como fora do ar, nunca como "sem alerta"
        return sem_dado("PREVISAO_INDISPONIVEL", f"falha no rain_v1: {type(e).__name__}", meta, **extra)

    try:
        peaks = rain_model.peaks(x) if hasattr(rain_model, "peaks") else None
    except Exception:
        peaks = None   # sem o pico, o acumulado vai por igual (declarado em explanation.profile)
    perfil = CAP.Perfil(peaks)
    t = pd.Timestamp(rain["issued_at"])
    scen = {s: {h["horizon_hours"]: float(h["quantiles_mm"][s]) for h in rain["horizons"]} for s in C.SCENARIOS}
    ev_max = FT.evaluate(observed, scen, terr_max, p_max, f_obs, f_fut, limp, perfil, canal=run_max, canal_aplica=canal_aplica)
    ev_min = (ev_max if p_min == p_max and cx is None and run_max is None and limp_min is limp
              else FT.evaluate(observed, scen, terr_min, p_min, f_obs, f_fut, limp_min, perfil, canal=run_min,
                               canal_aplica=canal_aplica))
    horizons = []
    for h in C.HORIZONS:
        # regra do pré-registro da capacidade: ALERTA com Q_max no q50; ATENÇÃO com Q_min no q95
        lvl = ("ALERTA" if ev_max["levels"][h] == "ALERTA"
               else "ATENCAO" if ev_min["levels"][h] in ("ALERTA", "ATENCAO") else "SEM_ALERTA")
        horizons.append({"hours": h, "level": lvl, "rain_q50_mm": round(scen["q50"][h], 2),
                         "rain_q95_mm": round(scen["q95"][h], 2),
                         "sheet_q50_cm": round(ev_max["free"]["sheets"]["q50"][h], 1),
                         "sheet_q95_cm": round(ev_min["free"]["sheets"]["q95"][h], 1),
                         "sheet_q50_cm_qmin": round(ev_min["free"]["sheets"]["q50"][h], 1),
                         "sheet_q95_cm_qmax": round(ev_max["free"]["sheets"]["q95"][h], 1),
                         "peak10_q50_mm": None if not peaks else round(min(peaks["q50"][h], scen["q50"][h]), 2),
                         "peak10_q95_mm": None if not peaks else round(min(peaks["q95"][h], scen["q95"][h]), 2),
                         "valid_from": _iso(t), "valid_until": _iso(t + pd.Timedelta(hours=h))})
    worst = min(horizons, key=lambda r: (ORDER[r["level"]], r["hours"] if r["level"] != "SEM_ALERTA" else -r["hours"]))
    level, wh = worst["level"], worst["hours"]
    scenario = "q95" if level == "ATENCAO" else "q50"
    p_srv, ev_srv, obs_srv = (p_min, ev_min, obs_min) if scenario == "q95" else (p_max, ev_max, obs)
    terr_srv, run_srv, c_obs_srv = (terr_min, run_min, c_obs_min) if scenario == "q95" else (terr_max, run_max, c_obs_max)
    V_srv = float(obs_srv["V_m3"][-1])

    # decomposição: 3 h medidas + o horizonte servido previsto, no cenário e na ponta da capacidade servidos
    n = int(wh * 60 / C.DT_MIN)
    serie = perfil.serie(scen[scenario][wh], wh, scenario)
    f_proj = None if f_fut is None else f_fut[:n]
    if canal_aplica:
        fcf = run_srv.fator(run_srv.fut(serie, float(c_obs_srv["V_m3"][-1]))["z_m"])
        f_proj = fcf if fcf is not None else f_proj
    proj = B10.simular_passos(serie, terr_srv, p_srv, V0=V_srv, f_passo=f_proj)
    tide = ref.get("tide")
    k0 = max(0, len(observed) - C.DECOMP_HISTORY_STEPS)
    decomposition = []
    for i in range(k0, len(observed)):
        m = (i - (len(observed) - 1)) * int(C.DT_MIN)
        decomposition.append(_step(t, m, "medido", observed[i], obs_srv, i, None if tide is None else tide[i]))
    for i in range(n):
        decomposition.append(_step(t, (i + 1) * int(C.DT_MIN), "previsto", serie[i], proj, i,
                                   None if tide is None else tide[len(observed) + i]))

    model = rain_model.models[rain_model.chosen[wh]]
    area = terr_max.captacao.area_m2 if terr_max.captacao is not None else terrain.area_m2
    cap = {"base": faixa.base if faixa else "capacidade de projeto: IDF de Silva e Araújo (2013), Te 10 min",
           "q_min_m3s": round(p_min.q_passo_m3(area) / (p_min.dt_min * 60), 4),
           "q_max_m3s": round(p_max.q_passo_m3(area) / (p_max.dt_min * 60), 4),
           "kappa_calibrado": faixa.kappa if faixa else None,
           "rule": "ALERTA: lâmina q50 com Q_max >= 15 cm; ATENÇÃO: lâmina q95 com Q_min >= 15 cm"}
    cap["i_eq_min_mm_h"] = round(cap["q_min_m3s"] / (p_max.C * area) * 3.6e6, 1)
    cap["i_eq_max_mm_h"] = round(cap["q_max_m3s"] / (p_max.C * area) * 3.6e6, 1)
    cf = X.counterfactual_mm(V_end, h_now_cm, scen["q50"][1], terr_max, p_max, f_fut=f_fut, perfil=perfil)
    explanation = {
        "served_scenario": scenario, "served_horizon_hours": wh,
        "served_capacity": "q_min" if scenario == "q95" else "q_max",
        "shap": X.local_shap(model, x, wh, scenario),
        "counterfactual": cf,
        "tornado": X.tornado_pm20(observed, terr_max, p_max, scen["q50"][1] + (cf["extra_mm"] if cf.get("extra_mm") is not None
                                                                              else C.CF_MAX_MM), f_obs, f_fut, perfil,
                                  alcanca_limiar=cf.get("extra_mm") is not None),
        "sensitivity": X.sensitivity(observed, terr_max, scen, wh, scenario, level, f_obs=f_obs, f_fut=f_fut, perfil=perfil,
                                     q_range=None if faixa is None else (cap["q_min_m3s"], cap["q_max_m3s"])),
        "decomposition": decomposition,
        "capacity_m3_h": round(float(obs_srv["capacity_m3_h"]), 2),
        "capacity": cap,
        "profile": {"method": perfil.metodo, "model": "rain_v1p" if peaks else None},
        "initial_state": {"volume_m3": round(V_end, 2), "h_now_cm": h_now_cm, "steps_measured": int(len(observed)),
                          "n_fora_da_curva": int(obs["n_fora_da_curva"])},
        "factors": {"refluxo": FT.refluxo_block(refluxo, ref, observed, scen, terrain, p_srv, limp, t, (scenario, wh), perfil),
                    "limpeza": FT.limpeza_block(limpeza, limp, ev_srv, (scenario, wh)), "rule": C.FACTOR_NOTE,
                    "canal": _canal_block(canal_mode, can, canal_aplica, c_obs_max, ev_max, ev_min),
                    "captacao": _captacao_block(area_regra, cx, terrain)},
    }
    out = _base(meta, rain["issued_at"])
    out.update(extra)
    out.update({"level": level, "worst_horizon_hours": wh, "reason": None, "reason_text": None, "reason_detail": None,
                "horizons": horizons, "explanation": explanation, "sources": rain["sources"],
                "missing_inputs": rain["missing_inputs"], "latest_reading_utc": rain["latest_reading_utc"],
                "latest_reading_age_minutes": rain["latest_reading_age_minutes"],
                "stations_valid_near": rain["stations_valid_near"], "bucket_params": {
                    "C": p_max.C, "tr_anos": p_max.tr_anos, "te_min": p_max.te_min, "i_cap_mm_h": round(p_max.i_cap_mm_h, 2),
                    "f": 1.0, "q_cap_min_m3s": cap["q_min_m3s"], "q_cap_max_m3s": cap["q_max_m3s"]}})
    return out


def _step(t: pd.Timestamp, minutes: int, kind: str, rain_mm: float, sim: dict, i: int, tide_nr_m=None) -> dict:
    return {"t": _iso(t + pd.Timedelta(minutes=minutes)), "minutes_from_now": minutes, "kind": kind,
            "rain_mm": round(float(rain_mm), 3), "inflow_m3_h": round(float(sim["inflow_m3_h"][i]), 3),
            "outflow_m3_h": round(float(sim["outflow_m3_h"][i]), 3),
            "capacity_m3_h": round(float(sim["capacity_m3_h"]), 3),
            "capacity_step_m3_h": round(float(sim["capacity_step_m3_h"][i]), 3),
            "outflow_factor": round(float(sim["outflow_factor"][i]), 4),
            "tide_nr_m": None if tide_nr_m is None else round(float(tide_nr_m), 3),
            "volume_m3": round(float(sim["V_m3"][i]), 3), "sheet_cm": round(float(sim["h_mm"][i]) / 10.0, 2)}


def _prepare_canal(mode: str, slug: str | None, r: FT.Refluxo | None, n_obs: int) -> dict:
    """Canal ao lado do ponto (regra D): DESLIGADO, NAO_SE_APLICA (sem canal a <= 50 m ou sem seção), SEM_DADO (maré
    ausente) ou OK com as duas rodadas (central para o ALERTA, pessimista para a ATENÇÃO)."""
    if mode == "OFF":
        return {"status": "DESLIGADO", "reason": "fator desligado na configuração"}
    c = K.carregar(slug)
    if c is None:
        return {"status": "NAO_SE_APLICA", "reason": "nenhum canal do cadastro a até 50 m do ponto"}
    if c.motivo_off:
        return {"status": "NAO_SE_APLICA", "reason": f"canal sem dado de capacidade ({c.motivo_off})", "canal": c}
    need = n_obs + C.HORIZON_STEPS
    tide = None if r is None else r.tide_nr_m
    if (tide is None or r.delta_m is None or len(tide) != need
            or any(v is None or not np.isfinite(v) for v in tide)):
        ok = 0 if tide is None else sum(1 for v in tide if v is not None and np.isfinite(v))
        return {"status": "SEM_DADO", "reason": "MARE_AUSENTE", "canal": c,
                "reason_detail": f"maré prevista ausente em {need - ok} de {need} passos (canal ao lado do ponto)"}
    mare = np.asarray(tide, dtype=float) - float(r.delta_m) + float(r.mdt_bias_m)
    mk = lambda cen: FT.CanalRun(c, cen, mare, n_obs, r.sill_mdt_m, r.street_mdt_m)
    return {"status": "OK", "reason": None, "canal": c, "run_max": mk("central"), "run_min": mk("pessimista")}


def _canal_block(mode: str, can: dict, aplica: bool, c_obs: dict | None, ev_max: dict, ev_min: dict) -> dict:
    c = can.get("canal")
    out = {"mode": mode, "status": can["status"], "applied_to_level": aplica, "reason": can.get("reason"),
           "canal": None if c is None else c.nome}
    if can["status"] != "OK":
        return out
    ov = {"q50": {h: round(ev_max["free"]["canal_overflow"]["q50"][h], 1) for h in C.HORIZONS},
          "q95": {h: round(ev_min["free"]["canal_overflow"]["q95"][h], 1) for h in C.HORIZONS}}
    agora = float(c_obs["z_m"][-1])
    out.update({"comporta": c.comporta, "bomba_m3s": K.bomba_m3s(c, "central"),
                "bomba_pessimist_m3s": K.bomba_m3s(c, "pessimista"), "n_bombas": c.n_bombas, "bomba_fonte": c.fonte_bomba,
                "basin_m2": c.area_bacia_m2,
                "basin_touches_window_edge": c.bacia_toca_borda,
                "capacity_central_m3s": round(K.capacidade_m3s(c, "central"), 3),
                "capacity_pessimist_m3s": round(K.capacidade_m3s(c, "pessimista"), 3),
                "level_now_mdt_m": round(agora, 3), "bank_mdt_m": c.margem_mdt_m, "street_mdt_m": c.cota_rua_mdt_m,
                "overflow_now_cm": round(float(c_obs["transbordo_cm"][-1]), 1), "overflow_cm": ov})
    pior = max(ov["q50"].values())
    txt = (f"o {c.nome} transborda até {pior:.1f} cm acima da rua no cenário provável" if pior > 0
           else f"o {c.nome} fica abaixo da rua no cenário provável (agora {c.cota_rua_mdt_m - agora:.2f} m abaixo)")
    if not aplica:
        txt += " (só informa: não muda o nível)"
    if K.bomba_m3s(c, "central") > 0:
        txt += (f"; {c.n_bombas} bombas ({K.bomba_m3s(c, 'central'):.1f} m³/s; "
                f"{K.bomba_m3s(c, 'pessimista'):.1f} m³/s na ATENÇÃO, uma parada), fonte: {c.fonte_bomba}")
    elif c.comporta:
        txt += "; bomba sem cadastro contada como zero"
    out["text"] = txt
    return out


def _captacao_block(area_regra: str, cx, terrain) -> dict:
    if area_regra != "QUALQUER_VIA_CAPTACAO":
        return {"area_regra": area_regra, "status": "DESLIGADO", "applied_to_level": False}
    if cx is None:
        return {"area_regra": area_regra, "status": "NAO_SE_APLICA", "applied_to_level": False,
                "reason": "ponto sem área por qualquer via no cadastro da captação"}
    reg = cx[2]
    return {"area_regra": area_regra, "status": "OK", "applied_to_level": True, "area_m2": reg["area_qualquer_via_m2"],
            "area_via_citada_m2": terrain.area_m2, "upstream_inlets": len(reg.get("bocas", [])),
            "text": f"chega ao ponto a água de {reg['area_qualquer_via_m2']:,.0f} m² por qualquer via".replace(",", ".")
                    + (f", menos o que {len(reg['bocas'])} boca(s) de lobo a montante captam" if reg.get("bocas") else "")}
