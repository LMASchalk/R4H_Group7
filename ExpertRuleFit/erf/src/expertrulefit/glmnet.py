"""R glmnet 5.2's binomial elastic-net path and ``cv.glmnet``, as called by ERF."""
from __future__ import annotations

import warnings

import numpy as np

FDEV = 1e-5
DEVMAX = 0.999
MNLAM = 5
BIG = 9.9e35
PMIN = 1e-9


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class FirstLambdaError(RuntimeError):
    pass


def _separating_unpenalised(X, y, pf):
    """Unpenalised 0/1 columns whose covered or uncovered rows all have one class."""
    out = []
    for j in np.where(pf == 0)[0]:
        x = X[:, j]
        if not np.all((x == 0) | (x == 1)) or x.min() == x.max():
            continue
        for part in (x == 1, x == 0):
            if part.any() and len(np.unique(y[part])) == 1:
                out.append(j)
                break
    return out


def glmnet_binomial(X, y, alpha: float, penalty_factor, nlambda: int = 100, lambda_min_ratio: float | None = None,
                    thresh: float = 1e-7, maxit: int = 100000):
    """glmnet(family = "binomial", standardize = FALSE), giving unpenalised columns that separate the classes the standard penalty when the first lambda does not converge."""
    try:
        return _glmnet_binomial(X, y, alpha, penalty_factor, nlambda, lambda_min_ratio, thresh, maxit)
    except FirstLambdaError:
        X = np.asarray(X, dtype=float)
        pf = np.maximum(0.0, np.asarray(penalty_factor, float))
        sep = _separating_unpenalised(X, np.asarray(y, float), pf)
        if not sep:
            raise
        pf = pf.copy()
        pf[sep] = 1.0
        warnings.warn(f"glmnet: first lambda did not converge; {len(sep)} unpenalised column(s) "
                      f"separating the classes now penalised (columns {[int(j) + 1 for j in sep]})")
        fit = glmnet_binomial(X, y, alpha, pf, nlambda, lambda_min_ratio, thresh, maxit)
        fit["demoted"] = sorted(int(j) for j in set(sep) | set(fit["demoted"]))
        return fit


def _glmnet_binomial(X, y, alpha, penalty_factor, nlambda, lambda_min_ratio, thresh, maxit):
    from ._lognet import lognet_path

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    pf = np.maximum(0.0, np.asarray(penalty_factor, float))
    vp = pf * p / pf.sum()
    if lambda_min_ratio is None:
        lambda_min_ratio = 0.01 if n < p else 1e-4
    ju = np.array([np.any(X[:, j] != X[0, j]) for j in range(p)], dtype=np.int64)
    w = np.full(n, 1.0)
    w = w / w.sum()
    xm = np.where(ju == 1, w @ X, 0.0)
    XT = np.ascontiguousarray((X - xm).T)
    lmu, a0, b, dev, alm, jerr, nlp = lognet_path(
        XT, y, w, ju, vp, float(alpha), float(lambda_min_ratio), int(nlambda),
        np.zeros(nlambda), thresh, maxit, PMIN, MNLAM, FDEV, DEVMAX, BIG)
    if jerr == -1:
        # glmnet: maxit reached, solutions for larger lambdas returned
        warnings.warn(f"glmnet: maxit reached at lambda #{lmu + 1}; path truncated to {lmu} values")
        if lmu == 0:
            raise FirstLambdaError("glmnet: maxit reached at the first lambda")
    elif jerr != 0:
        raise RuntimeError(f"lognet_path error {jerr}")
    a0 = a0[:lmu] - xm @ b[:, :lmu]
    lam = alm[:lmu].copy()
    if len(lam) > 2:
        ll = np.log(lam)
        lam[0] = np.exp(2 * ll[1] - ll[2])
    beta = b[:, :lmu]
    return dict(lambda_=lam, a0=a0, beta=beta, demoted=[])


def lambda_interp(lam: np.ndarray, s: np.ndarray):
    """glmnet:::lambda.interp."""
    s = np.atleast_1d(np.asarray(s, float))
    if len(lam) == 1:
        n = len(s)
        return np.zeros(n, int), np.zeros(n, int), np.ones(n)
    k = len(lam)
    sfrac = (lam[0] - s) / (lam[0] - lam[k - 1])
    lamf = (lam[0] - lam) / (lam[0] - lam[k - 1])
    sfrac = np.clip(sfrac, lamf.min(), lamf.max())
    coord = np.interp(sfrac, lamf, np.arange(1, k + 1))
    left = np.floor(coord).astype(int)
    right = np.ceil(coord).astype(int)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = (sfrac - lamf[right - 1]) / (lamf[left - 1] - lamf[right - 1])
    frac[left == right] = 1.0
    frac[np.abs(lamf[left - 1] - lamf[right - 1]) < np.finfo(float).eps] = 1.0
    return left - 1, right - 1, frac


def coef_at(fit, s):
    lam = fit["lambda_"]
    left, right, frac = lambda_interp(lam, s)
    a0 = fit["a0"][left] * frac + fit["a0"][right] * (1 - frac)
    beta = fit["beta"][:, left] * frac + fit["beta"][:, right] * (1 - frac)
    return a0, beta


def cv_glmnet_binomial(X, y, alpha: float, penalty_factor, rng: np.random.Generator, nfolds: int = 10):
    """cv.glmnet(family = "binomial", type.measure = "deviance", grouped = TRUE)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n = len(y)
    foldid = rng.permutation(np.resize(np.arange(1, nfolds + 1), n))
    full = glmnet_binomial(X, y, alpha, penalty_factor)
    lam = full["lambda_"]
    predmat = np.full((n, len(lam)), np.nan)
    fold_demoted = []
    for i in range(1, nfolds + 1):
        test = foldid == i
        fit_i = glmnet_binomial(X[~test], y[~test], alpha, penalty_factor)
        fold_demoted.append(fit_i["demoted"])
        a0, beta = coef_at(fit_i, lam)
        predmat[test] = X[test] @ beta + a0
    pm = np.clip(_sigmoid(predmat), 1e-5, 1 - 1e-5)
    cvraw = -2 * (y[:, None] * np.log(pm) + (1 - y[:, None]) * np.log(1 - pm))
    # grouped: per-fold means, weights = fold sizes
    folds = np.arange(1, nfolds + 1)
    cvob = np.vstack([cvraw[foldid == i].mean(axis=0) for i in folds])
    wi = np.array([(foldid == i).sum() for i in folds], float)
    cvm = (cvob * wi[:, None]).sum(axis=0) / wi.sum()
    cvsd = np.sqrt(((cvob - cvm) ** 2 * wi[:, None]).sum(axis=0) / wi.sum() / (nfolds - 1))
    cvmin = cvm.min()
    idmin = int(np.where(lam == lam[cvm <= cvmin].max())[0][0])
    return dict(lambda_1se=lam[cvm <= (cvm + cvsd)[idmin]].max(), glmnet_fit=full, fold_demoted=fold_demoted)
