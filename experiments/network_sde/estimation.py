"""
Graph selection utilities and reference weighted regression for tests.

The training loop uses autodifferentiation. Only the one-off adaptive
LASSO selection needs these sufficient statistics at runtime.

Each row has D regressors. Column i of row i contains -X_i, so that the
coefficient on the diagonal is mu_i. All other columns contain f(X_j).
"""
from typing import NamedTuple

import numpy as np

from experiments.network_sde.model import Parameters, interaction, volatility


class Statistics(NamedTuple):
    gram: np.ndarray
    cross: np.ndarray
    square: np.ndarray
    count: int


def sufficient_statistics(paths, h, drift, diffusion, clip):
    """
    Sum complete-data Euler sufficient statistics over smoothing draws.

    paths:   (batch, 1 + (T-1) * mesh_num, D)
    h:       Mesh step, not the interval between observations

    For row i, the weighted residual sum of squares is
        square[i] - 2 * cross[i] @ beta + beta @ gram[i] @ beta.
    """
    D = paths.shape[-1]
    xs = paths[:, :-1].reshape(-1, D)
    dx = np.diff(paths, axis=1).reshape(-1, D)
    scales = volatility(xs, diffusion, clip)
    features = interaction(xs, drift)

    gram = np.empty((D, D, D))
    cross = np.empty((D, D))
    square = np.empty(D)

    for i in range(D):
        design = features.copy()
        design[:, i] = -xs[:, i]
        design /= scales[:, i, None]
        response = dx[:, i] / scales[:, i]
        gram[i] = h * (design.T @ design)
        cross[i] = design.T @ response
        square[i] = (response @ response) / h

    return Statistics(gram, cross, square, len(xs))


def combine_statistics(total, batch):
    if total is None:
        return batch
    return Statistics(*(a + b for a, b in zip(total, batch)))


def mean_statistics(total, draws):
    """Average over Monte Carlo draws, retaining the physical observation horizon."""
    return Statistics(
        total.gram / draws,
        total.cross / draws,
        total.square / draws,
        total.count // draws,
    )


def split_coefficients(beta):
    mu = np.diag(beta).copy()
    B = beta.copy()
    np.fill_diagonal(B, 0.)
    return mu, B


def fit_parameters(stats, adjacency, drift, h):
    """
    Unpenalised M-step on a fixed support, including each node's volatility.
    Enforce positive mean reversion and a resolved Euler step. A linear
    network requiring rescaling is flagged in the saved diagnostics.
    """
    D = len(adjacency)
    beta = np.zeros((D, D))
    condition = np.empty(D)
    mu_max = min(10., .95 / h)
    for i in range(D):
        idx = np.r_[i, np.flatnonzero(adjacency[i])]
        gram = stats.gram[i][np.ix_(idx, idx)]
        cross = stats.cross[i, idx]
        condition[i] = np.linalg.cond(gram)
        if not np.isfinite(condition[i]) or condition[i] > 1.e12:
            raise ValueError(f"Singular drift regression at node {i}. Increase T or the E-step budget.")

        row = np.linalg.solve(gram, cross)
        constrained_mu = np.clip(row[0], .05, mu_max)
        if constrained_mu != row[0]:
            row[0] = constrained_mu
            if len(idx) > 1:
                rhs = cross[1:] - gram[1:, 0] * row[0]
                row[1:] = np.linalg.solve(gram[1:, 1:], rhs)
        beta[i, idx] = row

    mu, B = split_coefficients(beta)
    factor = 1.
    if drift == "linear":
        norm_B = np.linalg.norm(B, ord=2)
        if norm_B > .98 * mu.min():
            factor = .98 * mu.min() / norm_B
            B *= factor
            beta = B + np.diag(mu)

    residual = stats.square - 2 * np.sum(stats.cross * beta, axis=1)
    residual += np.einsum("ij,ijk,ik->i", beta, stats.gram, beta)
    alpha = np.sqrt(np.clip(residual / stats.count, .05**2, 5.**2))

    theta = Parameters(mu, B, alpha)
    return theta, condition, factor


def adaptive_lasso(stats, pilot, h, fraction, power, tol=1.e-8, max_iter=5000):
    """
    Adaptive LASSO on the expected complete-data drift loss. Hold alpha
    at its pilot estimate. Leave the self-drift unpenalised.

    lambda_max is computed at the optimal diagonal-only fit. The weights
    remain fixed throughout coordinate descent.
    """
    D = len(pilot.mu)
    H = stats.gram / pilot.alpha[:, None, None]**2
    score = stats.cross / pilot.alpha[:, None]**2
    weights = np.maximum(np.abs(pilot.B), 1.e-8)**(-power)
    np.fill_diagonal(weights, 0.)

    nodes = np.arange(D)
    mu_max = min(10., .95 / h)
    diag = np.diag(score) / H[nodes, nodes, nodes]
    beta = np.diag(np.clip(diag, .05, mu_max))
    residual = score - np.einsum("ijk,ik->ij", H, beta)
    edges = ~np.eye(D, dtype=bool)
    lambda_max = np.max(np.abs(residual[edges]) / weights[edges])
    penalty = fraction * lambda_max

    # Update one column at a time, across all D separate regressions.
    for iteration in range(max_iter):
        previous = beta.copy()
        for j in range(D):
            curvature = H[:, j, j]
            partial = score[:, j] - np.sum(H[:, j, :] * beta, axis=1)
            partial += curvature * beta[:, j]
            shrunk = np.maximum(np.abs(partial) - penalty * weights[:, j], 0.)
            beta[:, j] = np.sign(partial) * shrunk / curvature
            beta[j, j] = np.clip(beta[j, j], .05, mu_max)

        if np.max(np.abs(previous - beta)) <= tol * (1. + np.max(np.abs(beta))):
            break
    else:
        raise RuntimeError("Adaptive LASSO did not converge. Inspect the regression condition numbers.")

    _, B = split_coefficients(beta)
    A = np.abs(B) > 1.e-9
    return A, dict(
        B_lasso=B,
        lasso_weights=weights,
        penalty=penalty,
        lambda_max=lambda_max,
        lasso_sweeps=iteration + 1,
    )


def graph_metrics(A, estimated):
    """Directed support recovery. Do not include the diagonal in true negatives."""
    mask = ~np.eye(len(A), dtype=bool)
    tp = int(np.sum(A & estimated & mask))
    fp = int(np.sum(~A & estimated & mask))
    fn = int(np.sum(A & ~estimated & mask))

    return dict(
        tp=tp, fp=fp, fn=fn,
        precision=tp / max(tp + fp, 1),
        recall=tp / max(tp + fn, 1),
        f1=2 * tp / max(2 * tp + fp + fn, 1),
        hamming=fp + fn,
        exact=bool(fp + fn == 0),
    )
