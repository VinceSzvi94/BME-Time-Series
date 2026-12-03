"""Helper functions for the BME Time Series BVAR homework (Student_data_2026).

Python port of the Koop & Korobilis (2009) MATLAB BVAR toolbox in ``all_matlab/``
(BVAR_FULL.m, prior_hyper.m, impulse.m), plus the statistical tests, the
recursive-forecast exercise, tables and figures used by ``bvar_hw.ipynb``.

Conventions (as in the MATLAB code)
-----------------------------------
* The VAR is written in rows:  Y = X @ ALPHA + E,  E_t ~ N(0, SIGMA).
* X = [1, y_t, y_{t-1}, ..., y_{t-p+1}] (constant, then lag 1 of all variables,
  then lag 2, ...), and the left-hand side is y_{t+h}.  h = 1 is the ordinary
  VAR(p); h > 1 gives the *direct* h-step forecasting regression.
* ALPHA is K x M (K = 1 + M p), alpha = vec(ALPHA) in column-major order.
"""
from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import linalg, stats

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
VARS = ["GDP", "CPI", "Unrate", "Baserate", "SP500"]
FOCUS = ["GDP", "CPI", "Unrate"]
PRIORS = {1: "Jeffreys", 2: "Minnesota", 3: "Normal-Wishart", 4: "Indep. N-W"}
HORIZONS = {1: "1Q", 4: "1Y", 8: "2Y"}

# Default hyperparameters: identical to prior_hyper.m
MINN = dict(a_bar_1=0.5, a_bar_2=0.5, a_bar_3=100.0, own_mean=0.9)
NW = dict(V_scale=10.0, v_extra=1, S_scale=1.0)

# Categorical palette (fixed order) + line styles as secondary encoding
COLORS = {1: "#257de0", 2: "#f47230", 3: "#00b894", 4: "#f2a600"}
STYLES = {1: "-", 2: "--", 3: "-.", 4: ":"}
MARKERS = {1: "o", 2: "s", 3: "D", 4: "^"}
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlesize": 9,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.6,
})


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_raw(path) -> pd.DataFrame:
    """Sheet 'raw': levels before transformation, quarterly PeriodIndex.

    Columns (Excel): B dates, C GDP, F CPI, I unemployment rate, L policy rate,
    O S&P 500. The 2026Q4 row (NaN for the macro series) is dropped.
    """
    df = pd.read_excel(path, sheet_name="raw", header=None)
    d = df.iloc[2:, [1, 2, 5, 8, 11, 14]].copy()
    d.columns = ["date"] + VARS
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d[VARS] = d[VARS].apply(pd.to_numeric, errors="coerce")
    d = d.dropna()
    d.index = pd.PeriodIndex(d.pop("date"), freq="Q", name="quarter")
    return d.astype(float)


def load_input(path) -> pd.DataFrame:
    """Sheet 'input': the transformed series used in the VAR."""
    d = pd.read_excel(path, sheet_name="input")
    d.columns = ["date"] + VARS
    d = d.dropna()
    d.index = pd.PeriodIndex(pd.to_datetime(d.pop("date")), freq="Q", name="quarter")
    return d.astype(float)


# ---------------------------------------------------------------------------
# Part 1: descriptive statistics, unit roots, cointegration
# ---------------------------------------------------------------------------
def descriptives(df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for c in df:
        x = df[c].dropna().values
        jb = stats.jarque_bera(x)
        rows[c] = {"N": len(x), "Mean": x.mean(), "Std. dev.": x.std(ddof=1),
                   "Min": x.min(), "Max": x.max(),
                   "Skewness": stats.skew(x),
                   "Kurtosis": stats.kurtosis(x, fisher=False),
                   "Excess kurt.": stats.kurtosis(x, fisher=True),
                   "Jarque-Bera": jb.statistic, "JB p-value": jb.pvalue}
    return pd.DataFrame(rows).T


def unit_root_table(df: pd.DataFrame, trend: dict, alpha: float = 0.05) -> pd.DataFrame:
    """ADF (lags by BIC), Phillips-Perron and KPSS for each column.

    trend maps column -> 'c' (constant) or 'ct' (constant + linear trend).
    """
    from arch.unitroot import PhillipsPerron
    from statsmodels.tools.sm_exceptions import InterpolationWarning
    from statsmodels.tsa.stattools import adfuller, kpss

    rows = {}
    for c in df:
        x = df[c].dropna().values
        tr = trend.get(c, "c")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InterpolationWarning)
            warnings.simplefilter("ignore", FutureWarning)
            adf = adfuller(x, regression=tr, autolag="BIC")
            pp = PhillipsPerron(x, trend=tr)
            kp = kpss(x, regression=tr, nlags="auto")
        unit_root = adf[1] > alpha and pp.pvalue > alpha
        stationary_kpss = kp[1] > alpha
        if unit_root and not stationary_kpss:
            verdict = "unit root"
        elif not unit_root and stationary_kpss:
            verdict = "stationary"
        else:
            verdict = "mixed"
        rows[c] = {"Det.": tr, "ADF stat": adf[0], "ADF p": adf[1], "ADF lags": adf[2],
                   "PP stat": pp.stat, "PP p": pp.pvalue,
                   "KPSS stat": kp[0], "KPSS p": kp[1], "Verdict (5%)": verdict}
    return pd.DataFrame(rows).T


def var_lag_selection(df: pd.DataFrame, maxlags: int = 8) -> pd.DataFrame:
    from statsmodels.tsa.api import VAR
    sel = VAR(df.values).select_order(maxlags=maxlags)
    return pd.DataFrame({k: [v] for k, v in sel.selected_orders.items()}, index=["selected p"])


def johansen_table(df: pd.DataFrame, k_ar_diff: int, det_order: int = 0) -> pd.DataFrame:
    """Johansen trace and max-eigenvalue tests (critical values 90/95/99%)."""
    from statsmodels.tsa.vector_ar.vecm import coint_johansen
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        res = coint_johansen(df.values, det_order, k_ar_diff)
    m = df.shape[1]
    out = pd.DataFrame({
        "H0": [f"r <= {r}" for r in range(m)],
        "Eigenvalue": np.real(res.eig),
        "Trace": res.lr1, "Trace cv 5%": res.cvt[:, 1],
        "Trace reject": res.lr1 > res.cvt[:, 1],
        "Max-eig": res.lr2, "Max-eig cv 5%": res.cvm[:, 1],
        "Max-eig reject": res.lr2 > res.cvm[:, 1],
    }).set_index("H0")
    return out


def johansen_rank(tab: pd.DataFrame, col: str = "Trace reject") -> int:
    """Cointegration rank: number of sequential rejections starting at r <= 0."""
    r = 0
    for rej in tab[col]:
        if not rej:
            break
        r += 1
    return r


# ---------------------------------------------------------------------------
# BVAR core
# ---------------------------------------------------------------------------
def regressor_names(p: int, names=VARS) -> list[str]:
    return ["const"] + [f"{v}(-{l})" for l in range(1, p + 1) for v in names]


def build_xy(Y: np.ndarray, p: int, h: int = 1):
    """Direct-forecast regression y_{t+h} = [1, y_t, ..., y_{t-p+1}] ALPHA + e."""
    T = Y.shape[0]
    rows = np.arange(p - 1, T - h)
    X = np.column_stack([np.ones(len(rows))] + [Y[rows - l] for l in range(p)])
    return X, Y[rows + h]


def x_forecast(Y: np.ndarray, p: int) -> np.ndarray:
    """Regressor row at the forecast origin (last observation of Y)."""
    return np.concatenate([[1.0]] + [Y[-1 - l] for l in range(p)])


def _ols(X, Y):
    XtX = X.T @ X
    A = linalg.solve(XtX, X.T @ Y, assume_a="pos")
    E = Y - X @ A
    return XtX, A, E.T @ E


def _iw(df, scale, size, rng):
    """Inverse-Wishart draws, same as MATLAB inv(wish(inv(S), v))."""
    d = stats.invwishart.rvs(df=df, scale=scale, size=size, random_state=rng)
    return d.reshape(size, *scale.shape) if size > 1 else d


def _matrix_normal(Amean, V, Sig_draws, rng):
    """vec(ALPHA) ~ N(vec(Amean), SIGMA kron V), vectorised over SIGMA draws."""
    n = Sig_draws.shape[0]
    K, M = Amean.shape
    Lv = linalg.cholesky(V, lower=True)
    Ls = np.linalg.cholesky(Sig_draws)
    Z = rng.standard_normal((n, K, M))
    return Amean + Lv @ Z @ np.swapaxes(Ls, 1, 2)


def minnesota_hyper(Y, X, p, h=1, **kw):
    """Prior mean/variance of prior_hyper.m (prior = 2), with constant.

    SIGMA is fixed at the residual variances of univariate (direct h-step) AR(p)
    regressions. prior_hyper.m always uses 1-step ARs; for the direct h > 1
    regressions that would understate the h-step error variance.
    """
    hp = {**MINN, **kw}
    M = Y.shape[1]
    K = X.shape[1]
    # residual variances of univariate AR(p) models
    s2 = np.empty(M)
    for i in range(M):
        Xi, yi = build_xy(Y[:, [i]], p, h)
        _, a, sse = _ols(Xi, yi)
        s2[i] = sse[0, 0] / len(yi)
    A0 = np.zeros((K, M))
    A0[1:M + 1, :] = hp["own_mean"] * np.eye(M)
    V = np.zeros((K, M))
    for i in range(M):                       # equation
        V[0, i] = hp["a_bar_3"] * s2[i]
        for j in range(1, K):                # regressor
            lag = (j - 1) // M + 1
            var = (j - 1) % M
            if var == i:
                V[j, i] = hp["a_bar_1"] / lag**2
            else:
                V[j, i] = hp["a_bar_2"] * s2[i] / (lag**2 * s2[var])
    return A0, V, np.diag(s2)


def posterior(Ydata, prior, p=4, h=1, nsave=10_000, nburn=2_000, rng=None,
              mean_only=False, minn=None, nw=None):
    """Posterior of (ALPHA, SIGMA) for prior 1-4.

    Returns dict with A_mean (K x M) and, unless mean_only, ALPHA (n,K,M) and
    SIGMA (n,M,M) draws. For priors 1-3 the posterior mean is analytic.
    """
    rng = np.random.default_rng(rng)
    nw = {**NW, **(nw or {})}
    X, Y = build_xy(Ydata, p, h)
    T, K = X.shape
    M = Y.shape[1]
    XtX, A_ols, SSE = _ols(X, Y)

    if prior == 1:  # Jeffreys / diffuse
        A_mean = A_ols
        if mean_only:
            return {"A_mean": A_mean}
        S = _iw(T - K, SSE, nsave, rng)
        A = _matrix_normal(A_ols, linalg.inv(XtX), S, rng)

    elif prior == 2:  # Minnesota, SIGMA fixed at diag(AR residual variances)
        A0, V, Sfix = minnesota_hyper(Ydata, X, p, h, **(minn or {}))
        A_mean = np.empty((K, M))
        chols = []
        for i in range(M):
            Vp = linalg.inv(np.diag(1 / V[:, i]) + XtX / Sfix[i, i])
            A_mean[:, i] = Vp @ (A0[:, i] / V[:, i] + X.T @ Y[:, i] / Sfix[i, i])
            chols.append(linalg.cholesky(Vp, lower=True))
        if mean_only:
            return {"A_mean": A_mean}
        Z = rng.standard_normal((nsave, K, M))
        A = A_mean + np.stack([chols[i] @ Z[:, :, i].T for i in range(M)], axis=2).transpose(1, 0, 2)
        S = np.broadcast_to(Sfix, (nsave, M, M)).copy()

    elif prior == 3:  # natural conjugate Normal-Wishart
        A0 = np.zeros((K, M))
        V0inv = np.eye(K) / nw["V_scale"]
        v0 = M + nw["v_extra"]
        S0 = nw["S_scale"] * np.eye(M)
        Vp = linalg.inv(V0inv + XtX)
        A_mean = Vp @ (V0inv @ A0 + XtX @ A_ols)
        if mean_only:
            return {"A_mean": A_mean}
        Sp = (SSE + S0 + A_ols.T @ XtX @ A_ols + A0.T @ V0inv @ A0
              - A_mean.T @ (V0inv + XtX) @ A_mean)
        Sp = (Sp + Sp.T) / 2
        S = _iw(T + v0, Sp, nsave, rng)
        A = _matrix_normal(A_mean, Vp, S, rng)

    elif prior == 4:  # independent Normal-Wishart, Gibbs sampler
        n = K * M
        V0inv = np.eye(n) / nw["V_scale"]        # FIX: MATLAB used V_prior as a precision
        a0 = np.zeros(n)
        v0 = M + nw["v_extra"]
        S0 = nw["S_scale"] * np.eye(M)
        XtY = X.T @ Y
        Sig = SSE / (T - K)
        A = np.empty((nsave, K, M))
        S = np.empty((nsave, M, M))
        for it in range(nburn + nsave):
            Sinv = linalg.inv(Sig)
            P = V0inv + np.kron(Sinv, XtX)        # = V0^-1 + Z'(Sig^-1 kron I)Z
            b = V0inv @ a0 + (XtY @ Sinv).ravel(order="F")
            L = linalg.cholesky(P, lower=True)
            mean = linalg.cho_solve((L, True), b)
            alpha = mean + linalg.solve_triangular(L.T, rng.standard_normal(n), lower=False)
            Alph = alpha.reshape(K, M, order="F")
            E = Y - X @ Alph
            Sig = stats.invwishart.rvs(df=T + v0, scale=S0 + E.T @ E, random_state=rng)
            if it >= nburn:
                A[it - nburn] = Alph
                S[it - nburn] = Sig
        A_mean = A.mean(0)
        if mean_only:
            return {"A_mean": A_mean}
    else:
        raise ValueError("prior must be 1-4")
    return {"A_mean": A_mean, "ALPHA": A, "SIGMA": S, "T": T, "K": K}


def impulse_responses(ALPHA, SIGMA, p, nstep=24, unit_shock=True):
    """Cholesky impulse responses, vectorised over draws.

    Returns array (n, nstep, M, M): [draw, horizon, responding variable, shock].
    Horizon 0 is the impact response. With unit_shock the Cholesky columns are
    scaled to have a 1 on the diagonal (a 1-unit shock, as in BVAR_FULL.m);
    otherwise shocks are one standard deviation.

    Note: impulse.m expects coefficient blocks as (equation x variable); the
    blocks of ALPHA are (regressor x equation), so they are transposed here.
    """
    ALPHA = np.asarray(ALPHA)
    SIGMA = np.asarray(SIGMA)
    if ALPHA.ndim == 2:
        ALPHA, SIGMA = ALPHA[None], SIGMA[None]
    n, K, M = ALPHA.shape
    B = ALPHA[:, 1:, :].reshape(n, p, M, M).swapaxes(2, 3)   # (n, lag, eq, var)
    L = np.linalg.cholesky(SIGMA)
    if unit_shock:
        L = L / np.diagonal(L, axis1=1, axis2=2)[:, None, :]
    Phi = np.zeros((n, nstep, M, M))
    Phi[:, 0] = np.eye(M)
    for s in range(1, nstep):
        for l in range(1, min(p, s) + 1):
            Phi[:, s] += B[:, l - 1] @ Phi[:, s - l]
    return Phi @ L[:, None]


def bvar_run(Ydata, prior, p=4, h=1, nsave=10_000, nburn=2_000, repfor=50,
             origins=None, irf=False, nstep=24, irf_q=(0.10, 0.50, 0.90),
             seed=0, minn=None, nw=None):
    """Estimate one BVAR and summarise parameters, forecasts and IRFs.

    origins: dict name -> data array whose last p rows form the forecast origin
             (default: {'own': Ydata}).  Forecast = h quarters after the origin.
    """
    rng = np.random.default_rng(seed)
    post = posterior(Ydata, prior, p, h, nsave, nburn, rng, minn=minn, nw=nw)
    A, S = post["ALPHA"], post["SIGMA"]
    q = np.quantile(A, [0.05, 0.95], axis=0)
    out = {"prior": prior, "h": h, "p": p, "T": post["T"],
           "A_mean": A.mean(0), "A_sd": A.std(0), "A_q05": q[0], "A_q95": q[1],
           "S_mean": S.mean(0), "S_sd": S.std(0), "fc": {}}

    Ls = np.linalg.cholesky(S)
    for name, Yo in (origins or {"own": Ydata}).items():
        mu = x_forecast(np.asarray(Yo), p) @ A                       # (n, M)
        eps = rng.standard_normal((A.shape[0], repfor, mu.shape[1])) @ np.swapaxes(Ls, 1, 2)
        draws = (mu[:, None, :] + eps).reshape(-1, mu.shape[1])
        qq = np.quantile(draws, [0.05, 0.5, 0.95], axis=0)
        out["fc"][name] = {"mean": draws.mean(0), "sd": draws.std(0),
                           "q05": qq[0], "q50": qq[1], "q95": qq[2]}

    if irf:
        R = impulse_responses(A, S, p, nstep)
        out["irf_q"] = np.quantile(R, irf_q, axis=0)                 # (3, nstep, M, M)
        out["irf_cum_q"] = np.quantile(R.cumsum(axis=1), irf_q, axis=0)
    return out


# ---------------------------------------------------------------------------
# Recursive (expanding window) forecasts
# ---------------------------------------------------------------------------
def recursive_forecasts(Y, prior, start=50, horizons=(1, 4, 8), p=4,
                        nsave=2_000, nburn=500, seed=0):
    """Point forecasts (posterior predictive mean) from expanding windows.

    The first window is observations 1..start; the h-step forecast from a window
    ending at obs t targets obs t+h. Returns {h: array (T, M)} with NaN where no
    forecast exists.
    """
    Y = np.asarray(Y)
    T, M = Y.shape
    rng = np.random.default_rng(seed)
    out = {h: np.full((T, M), np.nan) for h in horizons}
    for t in range(start, T):
        for h in horizons:
            target = t + h - 1
            if target >= T:
                continue
            post = posterior(Y[:t], prior, p, h, nsave, nburn, rng, mean_only=True)
            out[h][target] = x_forecast(Y[:t], p) @ post["A_mean"]
    return out


def random_walk_forecasts(Y, start=50, horizons=(1, 4, 8)):
    """No-change benchmark: forecast of y_{t+h} is the last observed y_t."""
    Y = np.asarray(Y)
    T, M = Y.shape
    out = {h: np.full((T, M), np.nan) for h in horizons}
    for t in range(start, T):
        for h in horizons:
            if t + h - 1 < T:
                out[h][t + h - 1] = Y[t - 1]
    return out


def rmse_table(Y, fcs: dict, index, mask=None, cols=FOCUS) -> pd.DataFrame:
    """RMSE by (model) x (horizon, variable). fcs: {model_name: {h: (T,M)}}."""
    Y = np.asarray(Y)
    ci = [VARS.index(c) for c in cols]
    res = {}
    for name, f in fcs.items():
        row = {}
        for h, F in f.items():
            ok = ~np.isnan(F[:, 0])
            if mask is not None:
                ok &= mask
            err = F[ok][:, ci] - Y[ok][:, ci]
            for j, c in enumerate(cols):
                row[(HORIZONS.get(h, f"h={h}"), c)] = np.sqrt(np.mean(err[:, j] ** 2))
            row[(HORIZONS.get(h, f"h={h}"), "N")] = ok.sum()
        res[name] = row
    df = pd.DataFrame(res).T
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def fmt_ci(m, lo, hi, d=2):
    return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def coef_table(results: dict, eqs=FOCUS, regs=None, p=4) -> pd.DataFrame:
    """Posterior mean [5%, 95%] for selected coefficients; results: {prior: res}."""
    names = regressor_names(p)
    regs = regs or ["const"] + [f"{v}(-1)" for v in VARS]
    rows = {}
    for eq in eqs:
        i = VARS.index(eq)
        for r in regs:
            j = names.index(r)
            rows[(eq, r)] = {PRIORS[k]: fmt_ci(res["A_mean"][j, i], res["A_q05"][j, i],
                                                res["A_q95"][j, i])
                             for k, res in results.items()}
    df = pd.DataFrame(rows).T
    df.index.names = ["Equation", "Regressor"]
    return df


def coef_long(results: dict, sample: str, p=4) -> pd.DataFrame:
    """All coefficients in long format (for the Excel appendix)."""
    names = regressor_names(p)
    recs = []
    for k, res in results.items():
        for i, eq in enumerate(VARS):
            for j, r in enumerate(names):
                recs.append({"Sample": sample, "Prior": PRIORS[k], "Equation": eq,
                             "Regressor": r, "Mean": res["A_mean"][j, i],
                             "Std": res["A_sd"][j, i], "q05": res["A_q05"][j, i],
                             "q95": res["A_q95"][j, i]})
    return pd.DataFrame(recs)


def sigma_table(res_by_sample: dict) -> pd.DataFrame:
    """Posterior mean residual std. dev. per variable; {sample: {prior: res}}."""
    rows = {}
    for smp, rs in res_by_sample.items():
        for k, res in rs.items():
            rows[(smp, PRIORS[k])] = np.sqrt(np.diag(res["S_mean"]))
    return pd.DataFrame(rows, index=VARS).T


def forecast_table(runs: dict, origin: str, target_labels: dict, actual=None,
                   cols=VARS) -> pd.DataFrame:
    """runs: {(prior, h): res}. Cells: mean [5%, 95%]."""
    priors = sorted({k for k, _ in runs})
    hs = sorted({h for _, h in runs})
    rows = {}
    for h in hs:
        for c in cols:
            i = VARS.index(c)
            row = {}
            for k in priors:
                f = runs[(k, h)]["fc"][origin]
                row[PRIORS[k]] = fmt_ci(f["mean"][i], f["q05"][i], f["q95"][i])
            if actual is not None:
                a = actual.get(h)
                row["Actual"] = f"{a[i]:.2f}" if a is not None else "n/a"
            rows[(f"{HORIZONS[h]} ({target_labels[h]})", c)] = row
    df = pd.DataFrame(rows).T
    df.index.names = ["Horizon (target)", "Variable"]
    return df


def irf_table(res_by_prior: dict, horizons=(0, 4, 8, 12, 20), cols=FOCUS, cum_var=None):
    """Median IRF at selected horizons, with an asterisk if the 80% band excludes 0."""
    rows = {}
    for shock in cols:
        for resp in cols:
            s, r = VARS.index(shock), VARS.index(resp)
            for k, res in res_by_prior.items():
                Q = res["irf_cum_q"] if resp == cum_var else res["irf_q"]
                row = {}
                for hh in horizons:
                    lo, med, hi = Q[0, hh, r, s], Q[1, hh, r, s], Q[2, hh, r, s]
                    star = "*" if (lo > 0 or hi < 0) else ""
                    row[f"h={hh}"] = f"{med:.2f}{star}"
                rows[(f"{shock} shock", resp, PRIORS[k])] = row
    df = pd.DataFrame(rows).T
    df.index.names = ["Shock", "Response", "Prior"]
    return df


def style_ci_table(df):
    return df.style.set_properties(**{"text-align": "right", "font-size": "9pt"})


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_panel(df: pd.DataFrame, title: str, shade=None):
    """Small multiples of all series (one panel each, own y-axis)."""
    n = df.shape[1]
    fig, axes = plt.subplots(1, n, figsize=(13, 2.4))
    x = df.index.to_timestamp()
    for ax, c in zip(axes, df):
        ax.plot(x, df[c], color=COLORS[1], lw=1.4)
        if shade is not None:
            ax.axvspan(*[pd.Period(s, "Q").to_timestamp() for s in shade], color=GRID, lw=0)
        ax.set_title(c, color=INK)
        ax.tick_params(axis="x", labelrotation=0)
        ax.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator(10))
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    return fig


def plot_coef_forest(res_by_sample: dict, coefs: list[tuple[str, str]]):
    """Posterior mean and 90% interval of selected coefficients, by prior & sample."""
    names = regressor_names(4)
    samples = list(res_by_sample)
    fig, axes = plt.subplots(1, len(coefs), figsize=(13, 3.2), sharey=True)
    for ax, (eq, reg) in zip(axes, coefs):
        i, j = VARS.index(eq), names.index(reg)
        y = 0
        ticks, labels = [], []
        for s_i, smp in enumerate(samples):
            for k, res in res_by_sample[smp].items():
                m, lo, hi = res["A_mean"][j, i], res["A_q05"][j, i], res["A_q95"][j, i]
                fill = COLORS[k] if s_i == 0 else "white"
                ax.plot([lo, hi], [y, y], color=COLORS[k], lw=2, solid_capstyle="round")
                ax.plot(m, y, marker=MARKERS[k], ms=7, mfc=fill, mec=COLORS[k], mew=1.5)
                ticks.append(y)
                labels.append(f"{PRIORS[k]} · {smp}")
                y -= 1
            y -= 0.6
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(f"{eq} eq.: {reg}", color=INK)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ticks, labels)
    fig.suptitle("Selected coefficients: posterior mean and 90% interval "
                 "(filled = first sample, hollow = second)", x=0.01, ha="left",
                 fontsize=10, color=INK)
    fig.tight_layout()
    return fig


def plot_irf_grid(res, cols=FOCUS, title="", cum_var=None):
    """3x3 grid: row = responding variable, column = shock. Median + 80% band."""
    m = len(cols)
    fig, axes = plt.subplots(m, m, figsize=(10, 7.5), sharex=True)
    k = res["prior"]
    for r_i, resp in enumerate(cols):
        for s_i, shock in enumerate(cols):
            ax = axes[r_i, s_i]
            Q = res["irf_cum_q"] if resp == cum_var else res["irf_q"]
            r, s = VARS.index(resp), VARS.index(shock)
            hz = np.arange(Q.shape[1])
            ax.fill_between(hz, Q[0, :, r, s], Q[2, :, r, s], color=COLORS[k], alpha=0.18, lw=0)
            ax.plot(hz, Q[1, :, r, s], color=COLORS[k], lw=2)
            ax.axhline(0, color=INK2, lw=0.8)
            lab = f"{resp} (cumulated)" if resp == cum_var else resp
            ax.set_title(f"{lab} ← {shock} shock", color=INK)
            if r_i == m - 1:
                ax.set_xlabel("quarters after shock")
            ax.set_xticks(range(0, Q.shape[1] + 1, 4))
    fig.suptitle(title or f"Impulse responses – {PRIORS[k]} prior (median, 10–90% band)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    return fig


def plot_irf_overlay(res_by_prior: dict, cols=FOCUS, title="", cum_var=None):
    """Median IRFs of all priors in one 3x3 grid."""
    m = len(cols)
    fig, axes = plt.subplots(m, m, figsize=(10, 7.5), sharex=True)
    for r_i, resp in enumerate(cols):
        for s_i, shock in enumerate(cols):
            ax = axes[r_i, s_i]
            r, s = VARS.index(resp), VARS.index(shock)
            for k, res in res_by_prior.items():
                Q = res["irf_cum_q"] if resp == cum_var else res["irf_q"]
                ax.plot(np.arange(Q.shape[1]), Q[1, :, r, s], color=COLORS[k],
                        ls=STYLES[k], lw=2, label=PRIORS[k])
            ax.axhline(0, color=INK2, lw=0.8)
            lab = f"{resp} (cumulated)" if resp == cum_var else resp
            ax.set_title(f"{lab} ← {shock} shock", color=INK)
            if r_i == m - 1:
                ax.set_xlabel("quarters after shock")
            ax.set_xticks(range(0, 25, 4))
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle(title or "Median impulse responses across priors", x=0.01, ha="left",
                 fontsize=10, color=INK)
    fig.tight_layout()
    return fig


def plot_forecasts(hist: pd.DataFrame, runs: dict, origin: str, origin_q: pd.Period,
                   cols=FOCUS, actual: pd.DataFrame | None = None, n_hist=24, title=""):
    """History plus direct forecasts (mean and 90% interval) at h = 1, 4, 8."""
    fig, axes = plt.subplots(1, len(cols), figsize=(13, 3.2))
    priors = sorted({k for k, _ in runs})
    hs = sorted({h for _, h in runs})
    for ax, c in zip(axes, cols):
        i = VARS.index(c)
        hh = hist[c].loc[:origin_q].iloc[-n_hist:]
        ax.plot(hh.index.to_timestamp(), hh.values, color=INK, lw=1.4, label="observed")
        if actual is not None:
            aa = actual[c].loc[origin_q:origin_q + max(hs)]
            ax.plot(aa.index.to_timestamp(), aa.values, color=INK, lw=1.4, ls=":",
                    label="realised")
        for n_k, k in enumerate(priors):
            for h in hs:
                f = runs[(k, h)]["fc"][origin]
                tq = (origin_q + h).to_timestamp() + pd.Timedelta(days=28 * (n_k - 1.5))
                ax.plot([tq, tq], [f["q05"][i], f["q95"][i]], color=COLORS[k], lw=1.6)
                ax.plot(tq, f["mean"][i], marker=MARKERS[k], color=COLORS[k], ms=6, ls="",
                        label=PRIORS[k] if h == hs[0] else None)
        ax.axvline(origin_q.to_timestamp(), color=INK2, lw=0.8, ls="--")
        ax.set_title(c, color=INK)
    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    return fig


def plot_recursive(Y: pd.DataFrame, fcs: dict, h=1, cols=FOCUS, start=None, title=""):
    """Observed series vs recursive h-step forecasts of each prior."""
    fig, axes = plt.subplots(len(cols), 1, figsize=(12, 7.5), sharex=True)
    x = Y.index.to_timestamp()
    for ax, c in zip(axes, cols):
        i = VARS.index(c)
        sl = slice(start, None)
        ax.plot(x[sl], Y[c].values[sl], color=INK, lw=1.8, label="observed")
        for k, f in fcs.items():
            ax.plot(x[sl], f[h][sl, i], color=COLORS[k], ls=STYLES[k], lw=1.4, label=PRIORS[k])
        ax.set_title(c, color=INK, loc="left")
    axes[0].legend(ncol=5, fontsize=8, loc="upper left")
    fig.suptitle(title or f"Recursive {h}-step-ahead forecasts vs observed values",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    return fig


def plot_cum_sq_error(Y: pd.DataFrame, fcs: dict, h=1, cols=FOCUS, bench=None):
    """Cumulative squared forecast error relative to a benchmark model."""
    fig, axes = plt.subplots(1, len(cols), figsize=(13, 3.0))
    x = Y.index.to_timestamp()
    for ax, c in zip(axes, cols):
        i = VARS.index(c)
        for k, f in fcs.items():
            e = (f[h][:, i] - Y[c].values) ** 2
            ok = ~np.isnan(e)
            ax.plot(x[ok], np.cumsum(e[ok]), color=COLORS[k], ls=STYLES[k], lw=1.6,
                    label=PRIORS[k])
        ax.set_title(f"{c}: cumulative squared error (h={h})", color=INK)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------
def cached(name: str, fn, force=False, cache_dir="output/cache"):
    path = Path(cache_dir) / f"{name}.pkl"
    if path.exists() and not force:
        with open(path, "rb") as f:
            return pickle.load(f)
    res = fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(res, f)
    return res
