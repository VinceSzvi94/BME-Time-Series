# BVAR Homework – Implementation Plan

Data: `data/Student_data_2026.xlsx` · Code base: `all_matlab/` (Koop & Korobilis 2009 BVAR toolbox)

## 0. What we are working with

| Sheet | Content | Span |
|---|---|---|
| `raw` | Levels: US GDP (USD bn), CPI, unemployment rate (%), policy rate (%), S&P 500 | 1986Q1–2026Q3 (163 obs; 2026Q4 row is NaN → drop) |
| `input` | GDP = 4-quarter log growth ×100 · CPI = q/q log change ×100 · Unrate = q/q **log change of the rate** ×100 · Baserate = **level** · S&P500 = q/q log return ×100 | 1987Q1–2026Q3 (159 obs; last row is blank → drop) |

Excel dates are serial numbers (e.g. 31823 = 1987-02-15). Convert them to quarter labels for all tables and plots.

**Things to keep in mind (and mention in the report)**
- GDP in `input` is year-on-year growth. Overlapping windows add MA(3) autocorrelation, and the "1-year-ahead" GDP forecast is close to an identity.
- Baserate enters the VAR in levels and is probably I(1). The part 1 tests on the raw series will show this; mention it when discussing the VAR results.
- Unemployment is a % change of the rate, not the rate itself. To read forecasts and IRFs in percentage points, convert back using the last level from `raw` (optional but nice).

## 1. Setup: Python notebook + one helper module

**Structure**
- `bvar_hw.ipynb`: the report. Markdown text, short calls into the module, tables (pandas DataFrames) and figures. Each section matches one homework part.
- `bvar_hw.py`: all functions. The notebook should contain no loops longer than a few lines; it calls `bvar_hw.something(...)` and shows the result.
- `all_matlab/`: kept untouched as the reference implementation. The Python port follows it equation by equation.

**Environment** (`myenv` already has numpy, pandas, jupyter and ipykernel). Install:
`pip install scipy statsmodels arch matplotlib openpyxl nbconvert`
`arch` provides the Phillips–Perron test, which statsmodels lacks; openpyxl lets pandas read the xlsx.

**PDF export:** `jupyter nbconvert --to pdf bvar_hw.ipynb` needs a LaTeX install (`texlive-xetex`). Alternatively, `--to webpdf` (`pip install nbconvert[webpdf]` + `playwright install chromium`) avoids LaTeX. To keep the PDF readable, keep code cells short and give every table and figure a markdown caption.

**`bvar_hw.py` layout** (one file, in sections):

```python
# --- data ---------------------------------------------------------------
load_raw(path) -> DataFrame (levels, quarterly PeriodIndex)
load_input(path) -> DataFrame (5 transformed series)
# --- part 1: tests ------------------------------------------------------
descriptives(df), unit_root_table(df, spec), johansen_table(df, det_order, k_ar_diff)
# --- BVAR core (port of BVAR_FULL.m + prior_hyper.m) -------------------
mlag(Y, p), build_xy(Y, p, h, holdout)
prior_minnesota(...), prior_nw(...), prior_inw(...)
sample_posterior(X, Y, prior, nsave, nburn, rng) -> ALPHA_draws, SIGMA_draws
bvar_run(Y, prior, p=4, h=1, holdout=False, nsave=10000, nburn=2000, repfor=50, ihor=24, irf=False, seed=0)
    -> dict: ALPHA_mean/std/q05/q95, SIGMA_mean/std, pred draws + summary, irf draws
# --- IRF ---------------------------------------------------------------
impulse(B, shock, nstep)            # port of impulse.m (Sims), swappable for the deck-3 code
# --- evaluation & output -------------------------------------------------
recursive_forecasts(Y, prior, start=50, h=1, ...), rmse_table(...)
coef_table(res, names), forecast_table(...), plot_irf_grid(...), plot_irf_overlay(...)
```

**Porting notes, including issues in the original MATLAB code**
1. **Generalise to M = 5.** Store IRFs as an array `(nsave, M, M, ihor)` and build plots in loops over variable names; the MATLAB code hard-codes 3 variables.
2. **`holdout` switch.** `holdout=True` mimics MATLAB (the last obs is kept for evaluation). `holdout=False` uses all data and forecasts beyond the sample end, which part 2 needs.
3. **Fix the prior-4 bug.** `BVAR_FULL.m` uses `V_prior` as if it were a precision: `inv(V_prior + Z'*VARIANCE*Z)`. Use `inv(inv(V_prior) + ...)`, as `BVAR_GIBBS.m` line 278 has it. Mention this fix in the notebook.
4. **Efficient prior 4:** use `kron(inv(SIGMA), X'X)` and `vec(X'Y inv(SIGMA))` instead of building the T·M × T·M matrix.
5. **Wishart draws:** MATLAB `inv(wish(inv(S), v))` ≡ `scipy.stats.invwishart(df=v, scale=S)`. Check this parametrisation once by comparing the sample mean with `S/(v−M−1)`.
6. **Column order:** MATLAB `alpha = vec(ALPHA)` is column-major, so use `ALPHA.flatten(order='F')` / `reshape(..., order='F')` everywhere.
7. **Seed:** use `np.random.default_rng(seed)` passed down to every function, so results reproduce. They will not be bit-identical to MATLAB, which is fine.
8. **Cache heavy results.** `bvar_run` and the recursive exercise save to `output/cache/*.npz` (or pickle), keyed by prior, sample and h. Re-running the notebook for the PDF then takes seconds. Add a `FORCE_RERUN` flag at the top of the notebook.

**Validation (do this before the homework runs)**
- Jeffreys posterior mean ≈ OLS `A_OLS`.
- Normal-Wishart posterior mean = the analytic `A_post` formula.
- If MATLAB is available somewhere, run `BVAR_FULL.m` on `Yraw.dat` (priors 1–3, h=1) and check that the Python posterior means and IRF medians agree to 2 decimals. If not, compare with the Koop–Korobilis (2009) paper's illustration.

Model settings: p = 4 lags (quarterly; check with AIC/BIC as a sanity check), constant = 1, Cholesky ordering GDP → CPI → Unrate → Baserate → S&P500 (slow → fast; same as the sheet order), keep the code's prior hyperparameters unless told otherwise. The Minnesota prior mean of 0.9 on the own first lag assumes random-walk-like series. Our data are mostly growth rates, so mention it, or optionally run a robustness check with 0.

## 2. Part 1 – Statistics and tests on the `raw` sheet (levels, before transformation)

Notebook section 1 (functions in `bvar_hw.py`):

| Table | Content |
|---|---|
| 1a Descriptives | mean, std, skewness, kurtosis (say whether raw or excess), min, max, N, optional Jarque–Bera |
| 1b Unit roots (levels) | ADF (constant + trend for GDP, CPI, S&P; constant only for Unrate and Baserate; lags by BIC), PP, KPSS (null = stationary). Report statistic, p-value and lags |
| 1c Unit roots (first differences) | Same tests on Δ of each series, to establish the order of integration (I(1) vs I(0)) |
| 1d Cointegration | Johansen trace and max-eigenvalue tests on (log GDP, log CPI, Unrate, Baserate, log S&P). VAR lag = selected p − 1 in differences; deterministic case "constant in CE + linear trend in data". Report the rank r. Supplement: Engle–Granger on economically motivated pairs (e.g. GDP–S&P) |

Use logs for GDP, CPI and S&P, and state this choice. Also run the descriptives on the original untransformed values, as the assignment asks. Tools: `statsmodels.tsa.stattools.adfuller` (`autolag='BIC'`), `kpss`, `arch.unitroot.PhillipsPerron`, `statsmodels.tsa.vector_ar.vecm.coint_johansen` (`det_order=1`, `k_ar_diff=p−1`), `statsmodels.tsa.stattools.coint` (Engle–Granger), `scipy.stats.skew/kurtosis`. Note that `scipy.stats.kurtosis` returns *excess* kurtosis by default, and `coint_johansen` gives only 90/95/99% critical values, not p-values.
Expected story: all series are I(1) in levels, and there are probably 1–2 cointegrating relations. That motivates why the VAR is estimated on the transformed (`input`) data.

## 3. Part 2 – Estimation with 4 priors × 2 samples

Samples: **Full** = 1987Q1–2026Q3. **Pre-Covid** = 1987Q1–2020Q1 (include 2020Q1, as "until 2020 Q1" reads; mention that 2020Q1 already had the first Covid effects).

Runs: 4 priors × 2 samples × horizons h ∈ {1, 4, 8}. The code makes *direct* forecasts, so each horizon is its own regression of Y(t+h) on Y(t..t−p+1): 24 runs in total. Draws: nsave = 10000, nburn = 2000 (prior 4 only).

Notebook section 2 (loop over priors × samples × h, calling `bvar_run`; results cached) → tables:

| Table | Content |
|---|---|
| 2a Parameters (h=1 model) | Posterior mean and error bound (5–95% quantiles, or ±1 sd; state which) for each coefficient. There are 105 coefficients per run, so the main text shows only the constant and lag-1 coefficients of the GDP, CPI and Unrate equations. Full tables go in an appendix / Excel |
| 2b Σ | Posterior mean of residual std devs and correlations |
| 2c Forecasts | For h = 1Q, 4Q (1Y) and 8Q (2Y): predictive mean and 5–95% band for all 5 variables (at minimum GDP, CPI, Unrate) |
| 2d Pre-Covid vs Full (per prior) | Coefficient changes, change in Σ (Covid outliers widen it), forecast comparison |
| 2e Across priors (per sample) | Side-by-side columns: Jeffreys / Minnesota / N-W / Ind. N-W |

Forecast origins:
- **Full sample:** forecast from 2026Q3 to 2026Q4 / 2027Q3 / 2028Q3. These are true future values, with no actuals to compare.
- **Pre-Covid:** forecast from 2020Q1 to 2020Q2 / 2021Q1 / 2022Q1. Compare with the realised values, which makes a strong discussion point about the Covid shock.

Things to discuss: shrinkage (Minnesota and N-W pull coefficients toward the prior, so their bands are narrower than Jeffreys); prior 2 holds Σ fixed; the Covid sample inflates Σ and changes the dynamics.

## 4. Part 3 – Recursive (expanding-window) RMSE

Notebook section 3, using `bvar_hw.recursive_forecasts` (cached):
```python
for prior in (1, 2, 3, 4):
    for t in range(50, T):              # first window = obs 1..50 (1987Q1–1999Q2)
        res = bvar_run(Y[:t], prior, h=1, holdout=False, ...)
        yhat[t] = res["pred_mean"][[GDP, CPI, UNRATE]]
    rmse[prior] = sqrt(mean((yhat - Y[50:, cols])**2, axis=0))
```
Optional: run the 4 priors in parallel with `concurrent.futures.ProcessPoolExecutor`; each worker gets its own seed.
- That is about 109 windows × 4 priors. Use fewer draws here (nsave 2000, nburn 500 for prior 4, repfor 1–10). For priors 1–3 the predictive mean can be computed from the analytic posterior mean, which is fast.
- The VAR keeps all 5 variables; only GDP, CPI and Unrate are evaluated.
- Optional: also evaluate h = 4 and 8 (direct models), which matches the forecast horizons in part 2.

Tables and graphs:
- **3a:** RMSE by prior × variable, plus relative RMSE vs Jeffreys (or vs an AR/random-walk benchmark).
- **3b:** Same, split into pre-Covid windows vs the windows covering 2020–21. A few Covid quarters dominate the RMSE, so show it with and without them.
- **Figure:** actual vs recursive 1-step forecasts per variable, and cumulative squared-error plots per prior.

## 5. Part 4 – Impulse responses

- Use the h = 1 model (direct models with h > 1 are not the VAR dynamics), full sample. Optionally also pre-Covid.
- 3×3 grid: responses of GDP, CPI and Unrate to shocks in GDP, CPI and Unrate, with the median and the 10/90% (or 16/84%) bands, horizon 24 quarters. That is one figure per prior, plus one overlay figure with the medians of all 4 priors per panel.
- Identification: Cholesky, recursive ordering as in §1. The code normalises shocks to **unit size** (`inv(d)*chol(SIGMA)'`), not one standard deviation, so state which you use.
- Unemployment is a growth rate, so also show the **cumulated** Unrate response to read it as a level effect.
- **Use the "third deck of codes" IRF code once it is shared.** It is not in this folder yet; until then use `impulse.m` and the block in `BVAR_FULL.m`. Keep the IRF code behind a function interface so it can be swapped.
- For each prior, discuss: sign and persistence, whether the bands include 0, Okun's-law (GDP↔Unrate) and Phillips-curve (Unrate↔CPI) consistency, and how prior tightness changes the band width.

## 6. Deliverables and folder layout

```
BME-Time-Series/
  all_matlab/            original MATLAB toolbox (reference, untouched)
  data/                  Student_data_2026.xlsx
  bvar_hw.py             all functions
  bvar_hw.ipynb          the report: text + calls + tables + figures
  output/cache/          cached posterior draws / recursive forecasts (.npz / .pkl)
  output/tables/         optional: full coefficient tables as .xlsx (appendix)
  output/figures/        optional: IRF PNGs
  bvar_hw.pdf            exported notebook
```

Notebook outline: 0 Setup & data (transformations, plots of the raw and input series) → 1 Descriptives, unit roots and cointegration → 2 Priors & settings (including the prior-4 bug fix) → 3 Estimates & forecasts (full vs pre-Covid, across priors) → 4 Recursive RMSE → 5 IRFs → 6 Overall evaluation (which prior forecasts best, how sensitive the results are to the prior, Covid effects, limitations: Baserate in levels, YoY GDP, Cholesky ordering).

In the notebook, put `%load_ext autoreload` + `%autoreload 2` at the top, so edits to `bvar_hw.py` are picked up without restarting the kernel.

## 7. Order of work and checks

1. Install packages; write the `bvar_hw.py` data loaders and BVAR core.
2. **Validate** the core (see §1: OLS check, analytic N-W check, optionally the MATLAB comparison on `Yraw.dat`).
3. Part 1 (independent of the BVAR).
4. Part 2, one prior at a time, caching results.
5. Part 4, which reuses the part 2 h=1 runs (with `irf=True`).
6. Part 3. This is the longest run, so run it last with reduced draws and cache it.
7. Write the markdown interpretation, then export to PDF.

## 8. Open decisions

- **MATLAB vs Python:** the homework says "run the code", meaning the course's MATLAB code. Using a faithful Python port should be fine if the notebook says so and shows the validation. Check with the instructor if unsure.
- Error-bound convention (5–95% vs 16–84% vs ±1 sd), and whether 2020Q1 belongs to the pre-Covid sample. Confirm with the instructor if possible.
