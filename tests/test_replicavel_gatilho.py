import numpy as np
import pandas as pd

from mapi_ai.replicavel import gatilho as G


def _serie(mm, antes=36):
    """Dia local completo precedido de 6 h secas (a janela de 6 h precisa delas)."""
    mm = np.r_[np.zeros(antes), mm]
    t = pd.date_range(pd.Timestamp("2024-05-01T03:10:00Z") - pd.Timedelta(minutes=10 * antes), periods=len(mm), freq="10min")
    return pd.DataFrame({"slot_end_utc": t, "mm": mm})


def test_dia_completo_tem_chuva_6h_e_picos():
    mm = np.zeros(144); mm[60:66] = 5.0                     # 30 mm em 1 h
    d = G.por_dia(_serie(mm))
    assert len(d) == 1
    r = d.iloc[0]
    assert r.chuva_6h_mm == 30.0 and r.pico_60min_mm == 30.0 and r.pico_30min_mm == 15.0


def test_dia_com_lacuna_sai():
    mm = np.zeros(144); mm[10] = np.nan
    assert G.por_dia(_serie(mm)).empty


def test_agora_e_previsao_nao_dependem_de_nome():
    mm = np.r_[np.zeros(150), np.full(6, 2.0)]
    a = G.agora(_serie(mm))
    assert a["chuva_1h_mm"] == 12.0
    p = G.previsao(a, {"q50_1h": 1.0})
    assert p["prev_q50_1h_mm"] == 1.0 and p["prev_q95_6h_mm"] is None
