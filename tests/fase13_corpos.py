"""Pedidos de referência da Fase 13: as respostas com o código de antes ficam em tests/fixtures/fase13_v2_respostas.json."""
from tests.test_flood_forecast import T, body
from mapi_ai.flood import config as FC

N = 36


def corpos() -> dict:
    mare = [1.0 + 0.6 * ((i % 37) / 36.0) for i in range(N + FC.HORIZON_STEPS)]
    return {
        "seco": body(0.0, now=T.isoformat()),
        "chuva": body(3.0, series=[3.0] * N, now=T.isoformat()),
        "refluxo_nivel": body(3.0, series=[3.0] * N, now=T.isoformat(), refluxo_mode="NIVEL", tide_nr_m=mare,
                              outlet_sill_mdt_m=0.638, outlet_diameter_m=0.6, delta_m=0.821),
        "limpeza_info": body(3.0, series=[3.0] * N, now=T.isoformat(), limpeza_mode="INFO", clog_regime="PERMANENTE",
                             lambda_re_per_day=0.02, mean_clogged_days=30.0, f_clogged=0.0),
        "forte": body(30.0, series=[0.0] * 30 + [30.0] * 6, now=T.isoformat()),
        "forte_refluxo_limpeza": body(30.0, series=[0.0] * 30 + [30.0] * 6, now=T.isoformat(), refluxo_mode="NIVEL",
                                      tide_nr_m=mare, outlet_sill_mdt_m=0.638, outlet_diameter_m=0.6, delta_m=0.821,
                                      limpeza_mode="NIVEL", clog_regime="PERMANENTE", lambda_re_per_day=0.02,
                                      mean_clogged_days=30.0, f_clogged=0.0),
    }
