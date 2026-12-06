import numpy as np

from mapi_ai.replicavel.modelo import Hierarquico, matriz


def _dados(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    g = rng.choice(["A", "B", "C"], n)
    chuva = rng.gamma(0.5, 10, n)
    susc = np.where(g == "A", 0.9, np.where(g == "B", 0.5, 0.2))
    X = matriz(chuva, susc, np.full(n, -1.0))
    z = -6 + 0.8 * X[:, 0] + 1.5 * X[:, 1]
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return X, y, g


def test_ajuste_recupera_sinal_da_chuva_e_da_interacao():
    X, y, g = _dados()
    m = Hierarquico(1.0).fit(X, y, g)
    assert m.convergiu and m.beta[0] > 0.3 and m.beta[1] > 0


def test_ponto_novo_usa_so_a_parte_comum_e_a_ficha():
    X, y, g = _dados()
    m = Hierarquico(1.0).fit(X, y, g)
    x = matriz([60.0, 60.0], [0.9, 0.2], [-1.0, -1.0])
    p = m.predict_novo(x)
    assert p[0] > p[1]                                       # mesma chuva pesa mais no lugar mais suscetível
    assert np.allclose(p, m.predict(x, ["NOVO", "NOVO"]))  # grupo desconhecido = u 0


def test_prior_puxa_intercepto_de_grupo_para_zero():
    X, y, g = _dados()
    forte = Hierarquico(0.05).fit(X, y, g)
    assert max(abs(v) for v in forte.u.values()) < 0.2
