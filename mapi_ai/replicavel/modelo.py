"""
Modelo replicável gatilho × lugar × saída (onda 19, etapas 4 e 5; projeto-mapi-api/docs/PRE-REGISTRO-MODELO-REPLICAVEL.md,
escrito antes de treinar).

logit P = α + u_ponto + β1·(chuva_6h/10) + β2·(chuva_6h/10)·(susc − 0,5) + β3·saida_m
u ~ N(0, τ²) com τ fixo (1; sensibilidade 0,5 e 2); β ~ N(0, 2,5²); α ~ N(0, 10²). Máximo a posteriori (L-BFGS).
Ponto novo: u = 0 (parte comum) + a ficha dele.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

ENTRADAS = ("chuva_6h_10mm", "chuva_x_susc", "saida_m")
SD_BETA, SD_ALFA = 2.5, 10.0


def matriz(chuva_6h_mm, susc, saida_m) -> np.ndarray:
    c = np.asarray(chuva_6h_mm, float) / 10.0
    return np.c_[c, c * (np.asarray(susc, float) - 0.5), np.asarray(saida_m, float)]


class Hierarquico:
    def __init__(self, tau: float = 1.0):
        self.tau = tau
        self.alfa = 0.0
        self.beta = np.zeros(len(ENTRADAS))
        self.u: dict[str, float] = {}

    def fit(self, X: np.ndarray, y: np.ndarray, grupos: np.ndarray) -> "Hierarquico":
        nomes = sorted(set(grupos))
        gi = np.searchsorted(nomes, grupos)
        G, K = len(nomes), X.shape[1]

        def f(th):
            a, b, u = th[0], th[1:1 + K], th[1 + K:]
            z = a + X @ b + u[gi]
            p = 1 / (1 + np.exp(-z))
            ll = np.sum(y * z - np.logaddexp(0, z))
            lp = a * a / (2 * SD_ALFA ** 2) + np.sum(b * b) / (2 * SD_BETA ** 2) + np.sum(u * u) / (2 * self.tau ** 2)
            r = y - p
            ga = -r.sum() + a / SD_ALFA ** 2
            gb = -(X.T @ r) + b / SD_BETA ** 2
            gu = -np.bincount(gi, weights=r, minlength=G) + u / self.tau ** 2
            return -ll + lp, np.r_[ga, gb, gu]

        th0 = np.zeros(1 + K + G)
        th0[0] = np.log((y.mean() + 1e-6) / (1 - y.mean() + 1e-6))
        r = minimize(f, th0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        self.alfa, self.beta = float(r.x[0]), r.x[1:1 + K].copy()
        self.u = {n: float(v) for n, v in zip(nomes, r.x[1 + K:])}
        self.convergiu = bool(r.success)
        return self

    def predict(self, X: np.ndarray, grupos=None) -> np.ndarray:
        u = 0.0 if grupos is None else np.array([self.u.get(g, 0.0) for g in grupos])
        return 1 / (1 + np.exp(-(self.alfa + X @ self.beta + u)))

    def predict_novo(self, X: np.ndarray) -> np.ndarray:
        """Ponto novo: só a parte comum (u = 0) e a ficha (que já está em X)."""
        return self.predict(X, None)

    def coeficientes(self) -> dict:
        return {"alfa": round(self.alfa, 4), **{n: round(float(b), 4) for n, b in zip(ENTRADAS, self.beta)},
                "u_ponto": {k: round(v, 4) for k, v in self.u.items()}, "tau": self.tau}
