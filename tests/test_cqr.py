"""CQR de um lado (Fase 9.3): o quantil conforme e a garantia na média com dados trocáveis."""
import numpy as np

from mapi_ai.rain import cqr


def test_q_hat_e_o_ceil_n_mais_1():
    s = np.arange(1, 20, dtype=float)                 # n = 19; ceil(20 * 0,95) = 19
    assert cqr.q_hat(s, 0.05) == 19.0
    assert cqr.q_hat(np.arange(1, 10, dtype=float), 0.05) == float("inf")   # n = 9: sem garantia possível
    assert cqr.q_hat(np.array([1.0, np.nan, 2.0, 3.0]), 0.5) == 2.0


def test_garantia_na_media_com_dados_trocaveis():
    rng = np.random.default_rng(1)
    y = rng.gamma(0.5, 3.0, 40000)
    q = np.full_like(y, 1.0)                           # quantil ruim de propósito
    cal, tes = slice(0, 20000), slice(20000, None)
    lim = cqr.ajustar(q[tes], cqr.q_hat(y[cal] - q[cal], 0.05))
    assert 0.94 <= np.mean(y[tes] <= lim) <= 0.96


def test_limite_nunca_negativo():
    assert (cqr.ajustar(np.array([0.1, 2.0]), -1.0) == np.array([0.0, 1.0])).all()
