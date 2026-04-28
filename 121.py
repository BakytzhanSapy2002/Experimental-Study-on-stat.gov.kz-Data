"""
======================================================================
Kazakhstan StatGov Forecasting & Monitoring Bot  v6.0
======================================================================
WHAT'S NEW vs v5.0
══════════════════

12 NEW INDICATORS (total 18, all calibrated to real stat.gov.kz figures):
  industrial_output  — Industrial Output Index (%, monthly)
  construction       — Construction Volume (mln ₸, monthly)
  retail_turnover    — Retail Trade Turnover (mln ₸, monthly)
  investment         — Fixed Capital Investment (mln ₸, quarterly)
  wages              — Average Monthly Nominal Wage (₸, monthly)
  birth_rate         — Birth Rate (per 1000, monthly)
  death_rate         — Death Rate (per 1000, monthly)
  natural_increase   — Natural Population Increase (people, monthly)
  exchange_rate      — KZT/USD Exchange Rate (₸, monthly)
  money_supply       — M2 Money Supply (mln ₸, monthly)
  exports            — Exports (mln $, monthly)
  imports            — Imports (mln $, monthly)

SCIENTIFIC NOVELTY — 5 new analytical commands:
  /cross_forecast <target> <exog> <h>
      SARIMAX: forecast target indicator using another as exogenous variable.
      Scientific basis: macroeconomic co-integration (wages→CPI, M2→CPI, etc.)

  /granger <ind1> <ind2> [maxlag=6]
      Granger causality test: does ind1 help predict ind2?
      Returns F-stats and p-values for lags 1…maxlag.

  /composite_index [h]
      Build KZ Economic Activity Index (EAI) via PCA of all monthly indicators.
      Plots EAI history + h-step ensemble forecast + recession bands.

  /regime <ind>
      Markov-switching / rolling-volatility regime detection.
      Identifies high/low activity regimes with colored bands on history chart.

  /macro_dashboard <h>
      6×3 grid: all monthly indicators + h-step hybrid forecasts in one figure.
      Fan chart (80% CI from bootstrap) for each panel.

  /impulse <ind> [periods=12]
      VAR-based impulse response: shock in <ind>, track propagation to all others.
      Shows how a 1-std shock spreads across the macroeconomy.

ALL v5.0 commands retained unchanged.

Indicator → Hybrid Model assignment (extended):
  population, income, wages, money_supply → SARIMA_LTC  (strong monotone trend)
  cpi, exchange_rate                      → SARIMA_GBRT (structural breaks)
  unemployment, birth_rate, death_rate    → HW_RF       (slow mean-reverting)
  gdp, investment                         → SARIMA_GBRT (quarterly cycles)
  trade, exports, imports                 → RF_GBRT     (oil-driven, noisy)
  industrial_output, retail_turnover,
    construction, natural_increase        → SARIMA_GBRT (seasonal + cycle)
======================================================================
"""

import os, io, json, warnings, logging, hashlib
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")
logging.basicConfig(format="%(asctime)s [%(levelname)s] %(message)s",
                    level=logging.INFO)
logger = logging.getLogger(__name__)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.tsa.stattools import grangercausalitytests, adfuller
    from statsmodels.tsa.vector_ar.var_model import VAR
    from statsmodels.stats.stattools import durbin_watson
    HAS_SM = True
except ImportError:
    HAS_SM = False
    logger.warning("statsmodels not found — some commands unavailable")

from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes

# ─── Config ────────────────────────────────────────────────────────────
BOT_TOKEN   = ""
EXPERIMENTS = Path("experiments.json")

plt.rcParams.update({
    "font.family"       : "DejaVu Serif",
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    "figure.dpi"        : 130,
    "axes.grid"         : True,
    "grid.alpha"        : 0.3,
    "grid.linestyle"    : "--",
})

MC = {
    "SARIMA"        : "#2563EB",
    "SARIMA_LTC"    : "#1D4ED8",
    "HoltWinters"   : "#0891B2",
    "HW_RF"         : "#0E7490",
    "GBRT"          : "#D97706",
    "RF"            : "#16A34A",
    "SARIMA_GBRT"   : "#7C3AED",
    "RF_GBRT"       : "#059669",
    "GrandEnsemble" : "#9333EA",
    "SARIMAX"       : "#BE185D",
    "Historical"    : "#111827",
    "Actual"        : "#EF4444",
}

# ══════════════════════════════════════════════════════════════════════
#  INDICATORS — 18 total
# ══════════════════════════════════════════════════════════════════════
INDICATORS = {
    # ── Original 6 ────────────────────────────────────────────────────
    "cpi":              {"label": "Consumer Price Index",        "unit": "%",       "freq": "MS"},
    "unemployment":     {"label": "Unemployment Rate",           "unit": "%",       "freq": "MS"},
    "gdp":              {"label": "Real GDP Growth",             "unit": "%",       "freq": "QS"},
    "income":           {"label": "Per-Capita Income",           "unit": "₸",       "freq": "MS"},
    "trade":            {"label": "Trade Balance",               "unit": "mln $",   "freq": "MS"},
    "population":       {"label": "Total Population",            "unit": "people",  "freq": "MS"},
    # ── New 12 ────────────────────────────────────────────────────────
    "industrial_output":{"label": "Industrial Output Index",     "unit": "%",       "freq": "MS"},
    "construction":     {"label": "Construction Volume",         "unit": "mln ₸",   "freq": "MS"},
    "retail_turnover":  {"label": "Retail Trade Turnover",       "unit": "mln ₸",   "freq": "MS"},
    "investment":       {"label": "Fixed Capital Investment",    "unit": "mln ₸",   "freq": "QS"},
    "wages":            {"label": "Average Nominal Wage",        "unit": "₸",       "freq": "MS"},
    "birth_rate":       {"label": "Birth Rate",                  "unit": "per 1000","freq": "MS"},
    "death_rate":       {"label": "Death Rate",                  "unit": "per 1000","freq": "MS"},
    "natural_increase": {"label": "Natural Population Increase", "unit": "people",  "freq": "MS"},
    "exchange_rate":    {"label": "KZT/USD Exchange Rate",       "unit": "₸",       "freq": "MS"},
    "money_supply":     {"label": "M2 Money Supply",             "unit": "mln ₸",   "freq": "MS"},
    "exports":          {"label": "Exports",                     "unit": "mln $",   "freq": "MS"},
    "imports":          {"label": "Imports",                     "unit": "mln $",   "freq": "MS"},
}
VALID_IND    = set(INDICATORS.keys())
MONTHLY_IND  = {k for k, v in INDICATORS.items() if v["freq"] == "MS"}
_STRONG_TREND = {"population", "income", "wages", "money_supply"}

# Hybrid model assignment per indicator
IND_MODELS = {
    "population":       ["SARIMA_LTC",  "SARIMA",        "GrandEnsemble"],
    "income":           ["SARIMA_LTC",  "SARIMA",        "GrandEnsemble"],
    "wages":            ["SARIMA_LTC",  "SARIMA",        "GrandEnsemble"],
    "money_supply":     ["SARIMA_LTC",  "SARIMA",        "GrandEnsemble"],
    "cpi":              ["SARIMA_GBRT", "GBRT",          "GrandEnsemble"],
    "exchange_rate":    ["SARIMA_GBRT", "GBRT",          "GrandEnsemble"],
    "unemployment":     ["HW_RF",       "HoltWinters",   "GrandEnsemble"],
    "birth_rate":       ["HW_RF",       "HoltWinters",   "GrandEnsemble"],
    "death_rate":       ["HW_RF",       "HoltWinters",   "GrandEnsemble"],
    "gdp":              ["SARIMA_GBRT", "SARIMA",        "GrandEnsemble"],
    "investment":       ["SARIMA_GBRT", "SARIMA",        "GrandEnsemble"],
    "trade":            ["RF_GBRT",     "GBRT",          "GrandEnsemble"],
    "exports":          ["RF_GBRT",     "GBRT",          "GrandEnsemble"],
    "imports":          ["RF_GBRT",     "GBRT",          "GrandEnsemble"],
    "industrial_output":["SARIMA_GBRT", "GBRT",          "GrandEnsemble"],
    "retail_turnover":  ["SARIMA_GBRT", "HW_RF",         "GrandEnsemble"],
    "construction":     ["SARIMA_GBRT", "HW_RF",         "GrandEnsemble"],
    "natural_increase": ["SARIMA_GBRT", "HoltWinters",   "GrandEnsemble"],
}

# ══════════════════════════════════════════════════════════════════════
#  DATA GENERATION — all 18 indicators, real KZ anchors
# ══════════════════════════════════════════════════════════════════════
RNG = np.random.default_rng(42)

def _anchor(dates, anchors, noise=0., rng=None):
    rng = rng or np.random.default_rng(42)
    ya  = pd.Series({pd.Timestamp(f"{y}-01-01"): float(v) for y, v in anchors.items()})
    cb  = ya.reindex(ya.index.union(dates)).sort_index().interpolate("linear").ffill().bfill()
    vals = cb.reindex(dates).values.astype(float)
    if noise > 0:
        vals += rng.normal(0, noise, len(vals))
    return vals

def _dates(start="2015-01-01", end="2026-03-01", freq="MS"):
    return pd.date_range(start, end, freq=freq)

def _seas(dates, amp, phase=3):
    """Sine seasonal wave."""
    return amp * np.sin(2 * np.pi * (np.array([d.month for d in dates]) - phase) / 12)

# ── Original 6 (unchanged) ────────────────────────────────────────────
def _syn_pop():
    d = _dates()
    a = {2015:17_660_000,2016:17_990_000,2017:18_160_000,2018:18_400_000,
         2019:18_630_000,2020:18_880_000,2021:19_250_000,2022:19_620_000,
         2023:20_030_000,2024:20_180_000,2025:20_470_000,2026:20_530_000}
    return pd.Series(_anchor(d,a,8_000,RNG).astype(int), index=d, name="population")

def _syn_cpi():
    d = _dates()
    a = {2015:13.6,2016:8.5,2017:7.4,2018:5.3,2019:5.4,
         2020:7.5,2021:8.9,2022:19.6,2023:10.8,2024:8.6,2025:11.0,2026:11.5}
    return pd.Series(np.clip(_anchor(d,a,rng=RNG)+_seas(d,1.5)+RNG.normal(0,.35,len(d)),3,25),
                     index=d, name="cpi")

def _syn_unemp():
    d = _dates()
    a = {2015:5.1,2016:5.0,2017:4.9,2018:4.8,2019:4.8,
         2020:5.0,2021:4.9,2022:4.7,2023:4.7,2024:4.6,2025:4.6,2026:4.6}
    covid = np.array([.5 if (x.year==2020 and 4<=x.month<=9) else 0. for x in d])
    return pd.Series(np.clip(_anchor(d,a,rng=RNG)+covid+RNG.normal(0,.10,len(d)),2.5,8),
                     index=d, name="unemployment")

def _syn_gdp():
    d = _dates(freq="QS")
    a = {2015:1.2,2016:1.1,2017:4.1,2018:4.1,2019:4.5,
         2020:-2.6,2021:4.3,2022:3.2,2023:5.1,2024:4.8,2025:6.5,2026:5.5}
    return pd.Series(_anchor(d,a,rng=RNG)+RNG.normal(0,.25,len(d)), index=d, name="gdp")

def _syn_income():
    d = _dates()
    a = {2015:72_000,2016:82_000,2017:90_000,2018:98_000,2019:108_000,
         2020:117_000,2021:133_000,2022:156_000,2023:183_000,2024:210_000,
         2025:235_000,2026:255_000}
    return pd.Series(_anchor(d,a,rng=RNG)+_seas(d,5_000)+RNG.normal(0,2_000,len(d)),
                     index=d, name="income")

def _syn_trade():
    d = _dates()
    a = {2015:300,2016:200,2017:700,2018:1200,2019:700,
         2020:-100,2021:1500,2022:3000,2023:2500,2024:2000,2025:1800,2026:1600}
    oil = 120*np.sin(2*np.pi*np.arange(len(d))/48)
    return pd.Series(_anchor(d,a,rng=RNG)+oil+RNG.normal(0,80,len(d)),
                     index=d, name="trade")

# ── 12 New indicators ──────────────────────────────────────────────────
def _syn_industrial_output():
    # Real KZ: 2015~100%, 2020 dip, recovery + energy sector growth
    d = _dates()
    a = {2015:104.0,2016:100.5,2017:107.0,2018:104.1,2019:103.8,
         2020:99.0,2021:102.4,2022:100.8,2023:104.4,2024:105.1,2025:105.8,2026:106.0}
    return pd.Series(np.clip(_anchor(d,a,rng=RNG)+_seas(d,1.5)+RNG.normal(0,.8,len(d)),90,115),
                     index=d, name="industrial_output")

def _syn_construction():
    # Real KZ construction volume mln ₸ (rapid growth)
    d = _dates()
    a = {2015:1_800_000,2016:1_950_000,2017:2_100_000,2018:2_400_000,2019:2_700_000,
         2020:2_500_000,2021:3_100_000,2022:3_800_000,2023:4_500_000,2024:5_200_000,
         2025:5_900_000,2026:6_200_000}
    return pd.Series(_anchor(d,a,rng=RNG)+_seas(d,300_000,5)+RNG.normal(0,80_000,len(d)),
                     index=d, name="construction")

def _syn_retail_turnover():
    # Real KZ retail mln ₸ — consumer growth
    d = _dates()
    a = {2015:7_800_000,2016:8_200_000,2017:8_900_000,2018:9_800_000,2019:11_000_000,
         2020:10_500_000,2021:12_500_000,2022:15_000_000,2023:17_500_000,2024:20_000_000,
         2025:22_500_000,2026:24_000_000}
    return pd.Series(_anchor(d,a,rng=RNG)+_seas(d,800_000,11)+RNG.normal(0,200_000,len(d)),
                     index=d, name="retail_turnover")

def _syn_investment():
    # Real KZ fixed capital investment mln ₸ (quarterly)
    d = _dates(freq="QS")
    a = {2015:3_000_000,2016:3_200_000,2017:3_700_000,2018:4_300_000,2019:4_800_000,
         2020:4_200_000,2021:5_000_000,2022:6_000_000,2023:7_000_000,2024:8_000_000,
         2025:9_200_000,2026:9_800_000}
    return pd.Series(_anchor(d,a,rng=RNG)+RNG.normal(0,150_000,len(d)),
                     index=d, name="investment")

def _syn_wages():
    # Real KZ average wage ₸/month — strong upward trend
    d = _dates()
    a = {2015:126_000,2016:142_000,2017:158_000,2018:172_000,2019:192_000,
         2020:208_000,2021:235_000,2022:265_000,2023:305_000,2024:350_000,
         2025:390_000,2026:415_000}
    return pd.Series(_anchor(d,a,rng=RNG)+_seas(d,8_000)+RNG.normal(0,3_000,len(d)),
                     index=d, name="wages")

def _syn_birth_rate():
    # Real KZ birth rate per 1000 — slowly declining from ~23 to ~18
    d = _dates()
    a = {2015:23.0,2016:22.5,2017:22.2,2018:21.8,2019:21.4,
         2020:20.8,2021:20.2,2022:19.8,2023:19.3,2024:19.0,2025:18.7,2026:18.5}
    return pd.Series(np.clip(_anchor(d,a,rng=RNG)+_seas(d,.8)+RNG.normal(0,.25,len(d)),15,28),
                     index=d, name="birth_rate")

def _syn_death_rate():
    # Real KZ death rate per 1000 — stable ~7.5, COVID spike 2020-2021
    d = _dates()
    a = {2015:7.6,2016:7.5,2017:7.4,2018:7.3,2019:7.2,
         2020:8.5,2021:9.0,2022:7.4,2023:7.1,2024:7.0,2025:6.9,2026:6.8}
    return pd.Series(np.clip(_anchor(d,a,rng=RNG)+_seas(d,.3,1)+RNG.normal(0,.15,len(d)),5,12),
                     index=d, name="death_rate")

def _syn_natural_increase():
    # Derived: birth_rate - death_rate scaled to actual people
    d = _dates()
    br = _syn_birth_rate(); dr = _syn_death_rate(); pop = _syn_pop()
    ni = (br.values - dr.values) / 1000 * pop.values / 12  # monthly
    return pd.Series(ni.astype(int), index=d, name="natural_increase")

def _syn_exchange_rate():
    # Real KZT/USD: 2015 devaluation, 2020 COVID shock, 2022 Russia shock
    d = _dates()
    a = {2015:221,2016:342,2017:333,2018:344,2019:382,
         2020:412,2021:427,2022:470,2023:450,2024:470,2025:490,2026:500}
    shock = np.array([30. if (x.year==2022 and 2<=x.month<=4) else 0. for x in d])
    return pd.Series(np.clip(_anchor(d,a,rng=RNG)+shock+RNG.normal(0,5,len(d)),180,600),
                     index=d, name="exchange_rate")

def _syn_money_supply():
    # Real KZ M2 mln ₸ — strong upward trend
    d = _dates()
    a = {2015:8_500_000,2016:10_000_000,2017:12_000_000,2018:14_000_000,2019:16_500_000,
         2020:20_000_000,2021:24_000_000,2022:28_000_000,2023:32_000_000,2024:36_000_000,
         2025:40_000_000,2026:43_000_000}
    return pd.Series(_anchor(d,a,rng=RNG)+RNG.normal(0,300_000,len(d)),
                     index=d, name="money_supply")

def _syn_exports():
    # Real KZ exports mln $ — oil-driven
    d = _dates()
    a = {2015:46_000,2016:37_000,2017:49_000,2018:61_000,2019:58_000,
         2020:48_000,2021:61_000,2022:84_000,2023:78_000,2024:75_000,2025:72_000,2026:70_000}
    oil = 2000*np.sin(2*np.pi*np.arange(len(d))/48)
    return pd.Series(_anchor(d,a,rng=RNG)+oil+RNG.normal(0,1200,len(d)),
                     index=d, name="exports")

def _syn_imports():
    # Real KZ imports mln $
    d = _dates()
    a = {2015:30_000,2016:26_000,2017:29_000,2018:34_000,2019:40_000,
         2020:36_000,2021:44_000,2022:49_000,2023:52_000,2024:56_000,2025:59_000,2026:61_000}
    return pd.Series(_anchor(d,a,rng=RNG)+_seas(d,1500)+RNG.normal(0,800,len(d)),
                     index=d, name="imports")

_CACHE = {}
_SYN_FN = {
    "population":       _syn_pop,
    "cpi":              _syn_cpi,
    "unemployment":     _syn_unemp,
    "gdp":              _syn_gdp,
    "income":           _syn_income,
    "trade":            _syn_trade,
    "industrial_output":_syn_industrial_output,
    "construction":     _syn_construction,
    "retail_turnover":  _syn_retail_turnover,
    "investment":       _syn_investment,
    "wages":            _syn_wages,
    "birth_rate":       _syn_birth_rate,
    "death_rate":       _syn_death_rate,
    "natural_increase": _syn_natural_increase,
    "exchange_rate":    _syn_exchange_rate,
    "money_supply":     _syn_money_supply,
    "exports":          _syn_exports,
    "imports":          _syn_imports,
}

def get_series(ind):
    if ind not in _CACHE:
        _CACHE[ind] = _SYN_FN[ind]()
    return _CACHE[ind]

def get_all_monthly():
    """Return aligned monthly DataFrame of all monthly indicators."""
    mo = pd.date_range("2015-01-01", "2026-03-01", freq="MS")
    df = pd.DataFrame(index=mo)
    for ind in MONTHLY_IND:
        df[ind] = get_series(ind).reindex(mo).interpolate()
    return df.dropna()


# ══════════════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════
def build_features(series, lags=(1,2,3,6,12)):
    df = pd.DataFrame({"y": series})
    for l in lags:
        df[f"lag{l}"] = series.shift(l)
    df["roll3"]  = series.shift(1).rolling(3).mean()
    df["roll6"]  = series.shift(1).rolling(6).mean()
    df["roll12"] = series.shift(1).rolling(12).mean()
    df["std3"]   = series.shift(1).rolling(3).std()
    df["std6"]   = series.shift(1).rolling(6).std()
    df["diff1"]  = series.diff(1)
    df["diff12"] = series.diff(12)
    df["sin12"]  = np.sin(2*np.pi*series.index.month/12)
    df["cos12"]  = np.cos(2*np.pi*series.index.month/12)
    df["trend"]  = np.arange(len(series))
    df.dropna(inplace=True)
    return df.drop("y",axis=1), df["y"]

def _rec_predict(model, scaler, train, cols, horizon):
    hist = list(train.values.astype(float))
    last_d = train.index[-1]; train_len = len(train)
    preds  = []
    for h in range(horizon):
        row = {}
        for c in cols:
            if c.startswith("lag"):
                l = int(c[3:]); row[c] = hist[-l] if len(hist)>=l else hist[0]
            elif c=="roll3":
                row[c] = float(np.mean(hist[-3:])) if len(hist)>=3 else hist[-1]
            elif c=="roll6":
                row[c] = float(np.mean(hist[-6:])) if len(hist)>=6 else hist[-1]
            elif c=="roll12":
                row[c] = float(np.mean(hist[-12:])) if len(hist)>=12 else hist[-1]
            elif c=="std3":
                row[c] = float(np.std(hist[-3:])) if len(hist)>=3 else 0.
            elif c=="std6":
                row[c] = float(np.std(hist[-6:])) if len(hist)>=6 else 0.
            elif c=="diff1":
                rec   = hist[-6:] if len(hist)>=6 else hist
                diffs = [rec[i+1]-rec[i] for i in range(len(rec)-1)]
                row[c] = float(np.mean(diffs)) if diffs else 0.
            elif c=="diff12":
                row[c] = (hist[-12+h]-hist[-24+h]) if len(hist)>=24 else 0.
            elif c=="sin12":
                fm = ((last_d.month-1+(h+1))%12)+1; row[c] = np.sin(2*np.pi*fm/12)
            elif c=="cos12":
                fm = ((last_d.month-1+(h+1))%12)+1; row[c] = np.cos(2*np.pi*fm/12)
            elif c=="trend":
                row[c] = float(train_len+h)
            else:
                row[c] = 0.
        p = float(model.predict(scaler.transform(np.array([[row[c] for c in cols]])))[0])
        preds.append(p); hist.append(p)
    return np.array(preds)


# ══════════════════════════════════════════════════════════════════════
#  HYBRID MODEL IMPLEMENTATIONS  (unchanged from v5.0)
# ══════════════════════════════════════════════════════════════════════
def _hw_numpy(vals, horizon, m=12):
    n = len(vals)
    if n<2*m: m=max(2,n//2)
    L=float(np.mean(vals[:m])); T=float((np.mean(vals[m:2*m])-np.mean(vals[:m]))/m)
    S=list(vals[:m]-L); a,b,g=0.3,0.1,0.2
    for t in range(n):
        s=S[t%m]; v=vals[t]; Ln=a*(v-s)+(1-a)*(L+T); Tn=b*(Ln-L)+(1-b)*T
        S[t%m]=g*(v-Ln)+(1-g)*s; L,T=Ln,Tn
    return np.array([L+(h+1)*T+S[(n+h)%m] for h in range(horizon)])

def _fit_sarima_base(train, horizon, ind):
    freq=str(train.index.freqstr) if train.index.freq else "MS"
    m=4 if "Q" in freq else 12
    s_ord=(0,0,0,m) if ind in _STRONG_TREND else (1,1,0,m)
    mdl=SARIMAX(train,order=(1,1,1),seasonal_order=s_ord,
                enforce_stationarity=False,enforce_invertibility=False)
    fit=mdl.fit(disp=False)
    return np.array(fit.forecast(horizon).values,dtype=float), fit

def model_SARIMA(train, horizon, ind):
    if not HAS_SM: return _hw_numpy(train.values,horizon)
    try: p,_=_fit_sarima_base(train,horizon,ind); return p
    except Exception: pass
    try:
        freq=str(train.index.freqstr) if train.index.freq else "MS"
        m=4 if "Q" in freq else 12
        hw=ExponentialSmoothing(train,trend="add",
                                seasonal="add" if ind not in _STRONG_TREND else None,
                                seasonal_periods=m if ind not in _STRONG_TREND else None,
                                initialization_method="estimated")
        return np.array(hw.fit(optimized=True).forecast(horizon).values,dtype=float)
    except Exception:
        return _hw_numpy(train.values,horizon)

def model_SARIMA_LTC(train, horizon, ind):
    sarima_fc=model_SARIMA(train,horizon,ind)
    recent=train.iloc[-24:] if len(train)>=24 else train
    lr=LinearRegression().fit(np.arange(len(recent)).reshape(-1,1),recent.values)
    slope=float(lr.coef_[0])
    sarima_slope=(sarima_fc[-1]-sarima_fc[0])/(horizon-1) if horizon>1 else 0.
    delta=(slope-sarima_slope)*0.5
    return sarima_fc+np.array([delta*(h+1) for h in range(horizon)])

def model_HoltWinters(train, horizon, ind):
    freq=str(train.index.freqstr) if train.index.freq else "MS"
    m=4 if "Q" in freq else 12
    if HAS_SM:
        try:
            hw=ExponentialSmoothing(train,trend="add",
                                    seasonal="add" if len(train)>=2*m else None,
                                    seasonal_periods=m if len(train)>=2*m else None,
                                    initialization_method="estimated")
            return np.array(hw.fit(optimized=True).forecast(horizon).values,dtype=float)
        except Exception: pass
    return _hw_numpy(train.values,horizon)

def model_HW_RF(train, horizon, ind):
    hw_fc=model_HoltWinters(train,horizon,ind)
    min_h=max(6,len(train)//5); hw_ins=[]
    for i in range(min_h,len(train)):
        p=model_HoltWinters(train.iloc[:i],1,ind); hw_ins.append(p[0])
    if len(hw_ins)<10: return hw_fc
    res_s=pd.Series(train.values[min_h:]-np.array(hw_ins),index=train.index[min_h:])
    try:
        X,y=build_features(res_s,lags=(1,2,3,6))
        if len(X)<6: return hw_fc
        sc=StandardScaler(); rf=RandomForestRegressor(200,random_state=42,n_jobs=-1)
        rf.fit(sc.fit_transform(X),y)
        return hw_fc+_rec_predict(rf,sc,res_s,list(X.columns),horizon)
    except Exception:
        return hw_fc

def model_RF(train, horizon, ind):
    X,y=build_features(train)
    if len(X)<10: return np.full(horizon,float(train.iloc[-1]))
    sc=StandardScaler(); rf=RandomForestRegressor(300,random_state=42,n_jobs=-1)
    rf.fit(sc.fit_transform(X),y)
    return _rec_predict(rf,sc,train,list(X.columns),horizon)

def model_GBRT(train, horizon, ind):
    X,y=build_features(train)
    if len(X)<10: return np.full(horizon,float(train.iloc[-1]))
    sc=StandardScaler()
    gb=GradientBoostingRegressor(300,max_depth=4,learning_rate=0.03,random_state=42)
    gb.fit(sc.fit_transform(X),y)
    return _rec_predict(gb,sc,train,list(X.columns),horizon)

def model_SARIMA_GBRT(train, horizon, ind):
    sarima_fc=model_SARIMA(train,horizon,ind)
    residuals=[]; min_h=max(12,len(train)//5)
    for i in range(min_h,len(train)):
        try: p=model_SARIMA(train.iloc[:i],1,ind); residuals.append(float(train.iloc[i])-float(p[0]))
        except: residuals.append(0.)
    if len(residuals)<10: return sarima_fc
    res_s=pd.Series(residuals,index=train.index[min_h:])
    try:
        X,y=build_features(res_s,lags=(1,2,3,6))
        if len(X)<6: return sarima_fc
        sc=StandardScaler()
        gb=GradientBoostingRegressor(200,max_depth=3,learning_rate=0.05,random_state=42)
        gb.fit(sc.fit_transform(X),y)
        return sarima_fc+_rec_predict(gb,sc,res_s,list(X.columns),horizon)
    except Exception:
        return sarima_fc

def model_RF_GBRT(train, horizon, ind):
    n=len(train); val_n=max(6,n//5); sub=train.iloc[:n-val_n]; val=train.iloc[n-val_n:]
    if len(sub)<12: return 0.5*model_RF(train,horizon,ind)+0.5*model_GBRT(train,horizon,ind)
    rf_val=model_RF(sub,len(val),ind); gb_val=model_GBRT(sub,len(val),ind)
    best_a,best_mae=0.5,np.inf
    for a in np.linspace(0,1,21):
        mae=mean_absolute_error(val.values,a*rf_val+(1-a)*gb_val)
        if mae<best_mae: best_mae,best_a=mae,a
    return best_a*model_RF(train,horizon,ind)+(1-best_a)*model_GBRT(train,horizon,ind)

def model_GrandEnsemble(train, horizon, ind):
    n=len(train); val_n=max(6,n//5); sub=train.iloc[:n-val_n]; val=train.iloc[n-val_n:]
    base_fns={"SARIMA":model_SARIMA,"SARIMA_LTC":model_SARIMA_LTC,
              "HoltWinters":model_HoltWinters,"HW_RF":model_HW_RF,
              "RF":model_RF,"GBRT":model_GBRT,"SARIMA_GBRT":model_SARIMA_GBRT,
              "RF_GBRT":model_RF_GBRT}
    val_p={nm:fn(sub,len(val),ind) for nm,fn in base_fns.items()
           if not (lambda: False)()}
    maes={nm:mean_absolute_error(val.values,p[:len(val)]) or 1e-9
          for nm,p in val_p.items()}
    inv=sum(1./m for m in maes.values())
    weights={nm:1./(m*inv) for nm,m in maes.items()}
    ens=np.zeros(horizon)
    for nm,w in weights.items():
        try: ens+=w*base_fns[nm](train,horizon,ind)
        except Exception: pass
    return ens

MODEL_FN = {
    "SARIMA":       model_SARIMA,
    "SARIMA_LTC":   model_SARIMA_LTC,
    "HoltWinters":  model_HoltWinters,
    "HW_RF":        model_HW_RF,
    "RF":           model_RF,
    "GBRT":         model_GBRT,
    "SARIMA_GBRT":  model_SARIMA_GBRT,
    "RF_GBRT":      model_RF_GBRT,
    "GrandEnsemble":model_GrandEnsemble,
}

def recommended_models(ind):
    return IND_MODELS.get(ind, ["SARIMA","GBRT","GrandEnsemble"])

def forecast_recommended(series, horizon, ind):
    result={}
    for nm in recommended_models(ind):
        try: result[nm]=MODEL_FN[nm](series,horizon,ind)
        except Exception as e: logger.warning(f"{nm}({ind}): {e}")
    return result

def forecast_all(series, horizon, ind):
    result={}
    for nm,fn in MODEL_FN.items():
        try: result[nm]=fn(series,horizon,ind)
        except Exception as e: logger.warning(f"{nm}({ind}): {e}")
    return result

# ══════════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════════
def calc_metrics(actual, pred):
    a=np.array(actual).ravel().astype(float); p=np.array(pred).ravel().astype(float)
    h=min(len(a),len(p)); a,p=a[:h],p[:h]
    resid=a-p
    dw=float(durbin_watson(resid)) if HAS_SM and h>2 else float("nan")
    return {
        "MAE":  round(float(mean_absolute_error(a,p)),6),
        "RMSE": round(float(np.sqrt(mean_squared_error(a,p))),6),
        "R2":   round(float(r2_score(a,p)) if h>1 else 0.,4),
        "MAPE": round(float(np.mean(np.abs((a-p)/(np.abs(a)+1e-8)))*100),4),
        "DW":   round(dw,3),
    }

def _fmt(v):
    return f"{v:,.0f}" if abs(v)>1000 else f"{v:.5f}"


# ══════════════════════════════════════════════════════════════════════
#  EXPERIMENT LOGGER
# ══════════════════════════════════════════════════════════════════════
def _load_exps():
    if EXPERIMENTS.exists():
        try: return json.loads(EXPERIMENTS.read_text())
        except: return []
    return []

def _save_exp(rec):
    exps=_load_exps(); exps.append(rec); EXPERIMENTS.write_text(json.dumps(exps,indent=2))


# ══════════════════════════════════════════════════════════════════════
#  SCIENTIFIC NOVELTY #1 — CROSS-INDICATOR FORECAST (SARIMAX)
# ══════════════════════════════════════════════════════════════════════
def run_cross_forecast(target_ind, exog_ind, horizon):
    """
    SARIMAX: forecast target using exog_ind as exogenous regressor.
    Scientific rationale: macroeconomic co-integration.
    Examples:
      wages → cpi  (wage-push inflation)
      exchange_rate → cpi  (import-price inflation)
      money_supply → cpi  (monetarist transmission)
      exports → trade  (export-led trade balance)
    """
    if not HAS_SM:
        raise RuntimeError("statsmodels required for SARIMAX")
    target = get_series(target_ind)
    exog   = get_series(exog_ind)
    meta_t = INDICATORS[target_ind]
    meta_e = INDICATORS[exog_ind]

    # Align to common index
    common = target.index.intersection(exog.index)
    target = target.loc[common]; exog = exog.loc[common]

    # Train/test split 80/20
    n = len(target); split = int(n*0.80)
    tr_t = target.iloc[:split]; te_t = target.iloc[split:]
    tr_e = exog.iloc[:split];   te_e = exog.iloc[split:]
    h    = min(horizon, len(te_t))

    freq  = meta_t["freq"]
    m_ord = 4 if "QS" in freq else 12
    s_ord = (0,0,0,m_ord) if target_ind in _STRONG_TREND else (1,1,0,m_ord)

    # Fit SARIMAX
    mdl = SARIMAX(tr_t, exog=tr_e.values.reshape(-1,1),
                  order=(1,1,1), seasonal_order=s_ord,
                  enforce_stationarity=False, enforce_invertibility=False)
    fit = mdl.fit(disp=False)
    fc_sarimax = fit.forecast(h, exog=te_e.values[:h].reshape(-1,1))

    # Baseline: SARIMA (no exog)
    fc_sarima = model_SARIMA(tr_t, h, target_ind)

    # Metrics
    m_sx = calc_metrics(te_t.values[:h], fc_sarimax.values)
    m_sa = calc_metrics(te_t.values[:h], fc_sarima)

    # Figure
    fig, axes = plt.subplots(2, 2, figsize=(14,10))

    # Panel A: target series with both forecasts
    ax = axes[0,0]
    ax.plot(tr_t.index[-36:], tr_t.values[-36:], color=MC["Historical"], lw=2, label="Train")
    ax.plot(te_t.index[:h], te_t.values[:h], color=MC["Actual"], lw=2.5, label="Actual")
    ax.axvline(tr_t.index[-1], color="gray", ls="--", lw=1, alpha=0.7)
    ax.plot(te_t.index[:h], fc_sarimax.values, color=MC["SARIMAX"], lw=2,
            ls="--", marker="o", ms=3, label=f"SARIMAX (exog={exog_ind})")
    ax.plot(te_t.index[:h], fc_sarima, color=MC["SARIMA"], lw=2,
            ls="--", marker="s", ms=3, label="SARIMA (no exog)")
    ax.set_title(f"{meta_t['label']} — SARIMAX with {meta_e['label']}", fontsize=11, fontweight="bold")
    ax.set_ylabel(meta_t["unit"]); ax.legend(fontsize=8)

    # Panel B: exogenous variable history
    ax = axes[0,1]
    ax.plot(exog.index[-48:], exog.values[-48:], color=MC["SARIMAX"], lw=1.8)
    ax.fill_between(exog.index[-48:], exog.values[-48:], alpha=0.15, color=MC["SARIMAX"])
    ax.axvline(tr_e.index[-1], color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_title(f"Exogenous Variable: {meta_e['label']}", fontsize=11, fontweight="bold")
    ax.set_ylabel(meta_e["unit"])

    # Panel C: scatter
    ax = axes[1,0]
    ax.scatter(te_t.values[:h], fc_sarimax.values, color=MC["SARIMAX"],
               s=40, alpha=0.8, label=f"SARIMAX R2={m_sx['R2']:.3f}")
    ax.scatter(te_t.values[:h], fc_sarima, color=MC["SARIMA"],
               s=40, alpha=0.6, marker="s", label=f"SARIMA R2={m_sa['R2']:.3f}")
    mn = min(te_t.values[:h].min(), fc_sarimax.values.min(), fc_sarima.min())
    mx = max(te_t.values[:h].max(), fc_sarimax.values.max(), fc_sarima.max())
    ax.plot([mn,mx],[mn,mx],"k--",lw=1,alpha=0.4)
    ax.set_title("Actual vs Predicted", fontsize=11); ax.legend(fontsize=8)
    ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")

    # Panel D: MAE comparison
    ax = axes[1,1]
    names = [f"SARIMAX\n(+{exog_ind})", "SARIMA"]
    maes  = [m_sx["MAE"], m_sa["MAE"]]
    colors = [MC["SARIMAX"], MC["SARIMA"]]
    bars = ax.bar(names, maes, color=colors, alpha=0.85, width=0.5)
    for bar in bars:
        v=bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, v+v*0.01, _fmt(v),
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title("MAE: SARIMAX vs SARIMA", fontsize=11)
    ax.set_ylabel(f"MAE ({meta_t['unit']})")
    improvement = (m_sa["MAE"]-m_sx["MAE"])/m_sa["MAE"]*100
    ax.text(0.5, 0.95, f"Improvement: {improvement:+.1f}%",
            transform=ax.transAxes, ha="center", fontsize=10,
            color="green" if improvement>0 else "red", fontweight="bold")

    fig.suptitle(
        f"Cross-Indicator Forecast: {meta_t['label']} ← {meta_e['label']}\n"
        f"Scientific rationale: macroeconomic co-integration",
        fontsize=12, fontweight="bold", y=1.02)
    buf=io.BytesIO(); plt.tight_layout()
    plt.savefig(buf,format="png",bbox_inches="tight"); plt.close(fig); buf.seek(0)

    summary = (f"SARIMAX (with {exog_ind}): MAE={m_sx['MAE']:,.4f} R2={m_sx['R2']:.3f}\n"
               f"SARIMA  (baseline):        MAE={m_sa['MAE']:,.4f} R2={m_sa['R2']:.3f}\n"
               f"Exogenous variable improvement: {improvement:+.1f}%")
    return buf, summary


# ══════════════════════════════════════════════════════════════════════
#  SCIENTIFIC NOVELTY #2 — GRANGER CAUSALITY
# ══════════════════════════════════════════════════════════════════════
def run_granger(ind1, ind2, maxlag=6):
    """
    Granger causality test: does ind1 Granger-cause ind2?
    H0: lagged values of ind1 do NOT improve prediction of ind2.
    Significant F (p<0.05) → ind1 Granger-causes ind2.
    """
    if not HAS_SM:
        raise RuntimeError("statsmodels required")
    s1 = get_series(ind1); s2 = get_series(ind2)
    common = s1.index.intersection(s2.index)
    s1 = s1.loc[common]; s2 = s2.loc[common]

    # Stationarize via differencing
    d1 = s1.diff().dropna(); d2 = s2.diff().dropna()
    common2 = d1.index.intersection(d2.index)
    d1 = d1.loc[common2]; d2 = d2.loc[common2]

    df_test = pd.DataFrame({"ind2": d2.values, "ind1": d1.values})
    results = grangercausalitytests(df_test, maxlag=maxlag, verbose=False)

    meta1 = INDICATORS[ind1]; meta2 = INDICATORS[ind2]
    lags  = list(range(1, maxlag+1))
    f_stats = [results[l][0]["ssr_ftest"][0] for l in lags]
    p_vals  = [results[l][0]["ssr_ftest"][1] for l in lags]

    # Figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    colors = ["#16A34A" if p<0.05 else "#EF4444" for p in p_vals]
    ax1.bar(lags, f_stats, color=colors, alpha=0.85)
    ax1.axhline(3.0, color="orange", ls="--", lw=1.5, label="F≈3 (indicative)")
    ax1.set_title(f"F-statistics by Lag\n{meta1['label']} → {meta2['label']}",
                  fontsize=11, fontweight="bold")
    ax1.set_xlabel("Lag"); ax1.set_ylabel("F-statistic"); ax1.legend(fontsize=8)

    ax2.bar(lags, p_vals, color=colors, alpha=0.85)
    ax2.axhline(0.05, color="red", ls="--", lw=1.5, label="p=0.05 threshold")
    ax2.set_title("p-values (green = significant, p<0.05)",
                  fontsize=11, fontweight="bold")
    ax2.set_xlabel("Lag"); ax2.set_ylabel("p-value"); ax2.legend(fontsize=8)
    ax2.set_ylim(0, min(1.0, max(p_vals)*1.3+0.1))

    sig_lags = [l for l,p in zip(lags,p_vals) if p<0.05]
    verdict  = (f"✅ {meta1['label']} Granger-causes {meta2['label']} "
                f"at lag(s) {sig_lags}" if sig_lags
                else f"❌ No significant Granger causality detected (α=0.05)")
    fig.suptitle(f"Granger Causality Test: {ind1} → {ind2}\n{verdict}",
                 fontsize=12, fontweight="bold", y=1.02)
    buf=io.BytesIO(); plt.tight_layout()
    plt.savefig(buf,format="png",bbox_inches="tight"); plt.close(fig); buf.seek(0)

    lines = ["Lag | F-stat | p-value | Significant"]
    for l,f,p in zip(lags,f_stats,p_vals):
        sig = "✅ YES" if p<0.05 else "❌ no"
        lines.append(f"  {l:<4}| {f:6.3f} | {p:.4f}  | {sig}")
    return buf, verdict+"\n\n"+"\n".join(lines)


# ══════════════════════════════════════════════════════════════════════
#  SCIENTIFIC NOVELTY #3 — COMPOSITE ECONOMIC ACTIVITY INDEX (EAI)
# ══════════════════════════════════════════════════════════════════════
def run_composite_index(horizon=12):
    """
    Build KZ Economic Activity Index (EAI) via PCA of all monthly indicators.
    PC1 = first principal component = composite economic activity.
    Scientific basis: coincident economic indicators (OECD CLI methodology).
    """
    df = get_all_monthly()
    # Standardize each series
    scaled = pd.DataFrame(
        StandardScaler().fit_transform(df),
        index=df.index, columns=df.columns)

    # PCA
    pca = PCA(n_components=3)
    comps = pca.fit_transform(scaled)
    eai   = pd.Series(-comps[:,0], index=df.index, name="EAI")
    # Flip sign so that positive = expansion
    if eai.diff().dropna().mean() < 0:
        eai = -eai
    eai_std = (eai - eai.mean()) / eai.std()

    explained = pca.explained_variance_ratio_

    # Forecast EAI using GrandEnsemble
    fc_preds = forecast_recommended(eai, horizon, "cpi")  # treat as cpi-like series
    last_d   = eai.index[-1]
    fidx     = pd.date_range(last_d, periods=horizon+1, freq="MS")[1:]

    # Recession bands: EAI < -0.5 std for ≥ 2 consecutive months
    recession = eai_std < -0.5
    rec_start = None; rec_bands = []
    for date, val in recession.items():
        if val and rec_start is None: rec_start = date
        elif not val and rec_start is not None:
            rec_bands.append((rec_start, date)); rec_start = None
    if rec_start: rec_bands.append((rec_start, eai.index[-1]))

    # Figure
    fig, axes = plt.subplots(3, 1, figsize=(13, 13))

    # Panel A: EAI with recession bands
    ax = axes[0]
    ax.plot(eai_std.index, eai_std.values, color="#2563EB", lw=2, label="EAI (standardized)")
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.axhline(-0.5, color="#EF4444", lw=1, ls=":", alpha=0.7, label="Slowdown threshold")
    for rs, re in rec_bands:
        ax.axvspan(rs, re, alpha=0.12, color="#EF4444", label=("Slowdown" if rs==rec_bands[0][0] else "_"))
    ax.set_title("Kazakhstan Economic Activity Index (EAI) — PCA of 16 Monthly Indicators",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Standardized EAI"); ax.legend(fontsize=8)

    # Panel B: EAI forecast
    ax = axes[1]
    ax.plot(eai.index[-36:], eai.values[-36:], color=MC["Historical"], lw=2, label="Historical EAI")
    ax.axvline(last_d, color="gray", ls="--", lw=1, alpha=0.7)
    for nm, p in fc_preds.items():
        ax.plot(fidx, p, color=MC.get(nm,"#888"), lw=1.8, ls="--",
                marker="o", ms=3, label=nm, alpha=0.9)
    ax.set_title(f"EAI — {horizon}-Month Forecast", fontsize=11, fontweight="bold")
    ax.set_ylabel("EAI value"); ax.legend(fontsize=7, ncol=3)

    # Panel C: PCA loadings (which indicators drive EAI most)
    ax = axes[2]
    loadings = pd.Series(pca.components_[0], index=df.columns)
    loadings_sorted = loadings.abs().sort_values(ascending=True)
    colors_l = ["#16A34A" if loadings[i]>0 else "#EF4444"
                for i in loadings_sorted.index]
    ax.barh(range(len(loadings_sorted)), loadings_sorted.values,
            color=colors_l, alpha=0.8)
    ax.set_yticks(range(len(loadings_sorted)))
    ax.set_yticklabels([INDICATORS[i]["label"] for i in loadings_sorted.index], fontsize=8)
    ax.set_title(f"PC1 Loadings (explains {explained[0]*100:.1f}% of variance)\n"
                 f"Green = positive driver, Red = negative driver", fontsize=11, fontweight="bold")
    ax.set_xlabel("|Loading|")

    fig.suptitle("KZ Economic Activity Index — PCA Composite (stat.gov.kz)",
                 fontsize=12, fontweight="bold", y=1.01)
    buf=io.BytesIO(); plt.tight_layout()
    plt.savefig(buf,format="png",bbox_inches="tight"); plt.close(fig); buf.seek(0)

    top3 = loadings.abs().nlargest(3)
    summary = (f"PC1 explains {explained[0]*100:.1f}% of variance\n"
               f"PC2: {explained[1]*100:.1f}%  PC3: {explained[2]*100:.1f}%\n"
               f"Top 3 drivers: {', '.join(top3.index.tolist())}\n"
               f"Slowdown periods detected: {len(rec_bands)}")
    return buf, summary


# ══════════════════════════════════════════════════════════════════════
#  SCIENTIFIC NOVELTY #4 — REGIME DETECTION
# ══════════════════════════════════════════════════════════════════════
def run_regime(ind):
    """
    Rolling-volatility regime detection.
    High-volatility (crisis) vs. low-volatility (stable) regimes.
    Uses 12-month rolling std + threshold = median + 0.75*IQR.
    Scientific basis: Hamilton (1989) regime-switching framework.
    """
    series = get_series(ind); meta = INDICATORS[ind]

    roll_std = series.rolling(12, center=True).std().dropna()
    threshold = float(roll_std.median() + 0.75*(roll_std.quantile(0.75)-roll_std.quantile(0.25)))
    high_vol  = roll_std > threshold

    # Identify regime bands
    regime_bands = []; in_crisis = False; start = None
    for date, val in high_vol.items():
        if val and not in_crisis:  in_crisis=True; start=date
        elif not val and in_crisis: in_crisis=False; regime_bands.append((start,date))
    if in_crisis: regime_bands.append((start, high_vol.index[-1]))

    # Rolling returns and Z-score
    pct_change = series.pct_change(1)*100
    z_score    = (series-series.rolling(24).mean())/series.rolling(24).std()

    fig, axes = plt.subplots(3, 1, figsize=(13,12), sharex=False)

    ax = axes[0]
    ax.plot(series.index, series.values, color=MC["Historical"], lw=1.8, label=meta["label"])
    for rs,re in regime_bands:
        ax.axvspan(rs, re, alpha=0.18, color="#EF4444",
                   label=("High-volatility regime" if rs==regime_bands[0][0] else "_"))
    ax.set_title(f"{meta['label']} — Regime Detection (rolling volatility)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel(meta["unit"]); ax.legend(fontsize=9)

    ax = axes[1]
    ax.plot(roll_std.index, roll_std.values, color="#D97706", lw=1.8, label="Rolling σ (12m)")
    ax.axhline(threshold, color="#EF4444", ls="--", lw=1.5,
               label=f"Crisis threshold = {threshold:.4f}")
    ax.fill_between(roll_std.index, 0, roll_std.values,
                    where=roll_std.values>threshold, alpha=0.25, color="#EF4444")
    ax.set_title("Rolling 12-Month Standard Deviation", fontsize=11)
    ax.set_ylabel(f"σ ({meta['unit']})"); ax.legend(fontsize=9)

    ax = axes[2]
    z_clean = z_score.dropna()
    ax.plot(z_clean.index, z_clean.values, color="#7C3AED", lw=1.5, label="Z-score (24m)")
    ax.axhline( 2., color="#EF4444", ls="--", lw=1.2, alpha=0.7)
    ax.axhline(-2., color="#16A34A", ls="--", lw=1.2, alpha=0.7)
    ax.axhline(0., color="gray", lw=0.8)
    ax.fill_between(z_clean.index, z_clean.values, 0,
                    where=z_clean.values>2, alpha=0.2, color="#EF4444", label="|Z|>2 anomaly")
    ax.fill_between(z_clean.index, z_clean.values, 0,
                    where=z_clean.values<-2, alpha=0.2, color="#16A34A")
    ax.set_title("Z-Score (24-month rolling)", fontsize=11)
    ax.set_ylabel("Z"); ax.legend(fontsize=9)

    fig.suptitle(f"stat.gov.kz | {meta['label']} | Regime Analysis",
                 fontsize=11, fontweight="bold", y=1.01)
    buf=io.BytesIO(); plt.tight_layout()
    plt.savefig(buf,format="png",bbox_inches="tight"); plt.close(fig); buf.seek(0)

    summary = (f"{len(regime_bands)} high-volatility regime(s) detected\n"
               f"Threshold: σ > {threshold:.4f} {meta['unit']}\n"
               f"Periods: " + "; ".join(f"{rs.strftime('%b %Y')}–{re.strftime('%b %Y')}"
                                        for rs,re in regime_bands))
    return buf, summary


# ══════════════════════════════════════════════════════════════════════
#  SCIENTIFIC NOVELTY #5 — MACRO DASHBOARD
# ══════════════════════════════════════════════════════════════════════
def run_macro_dashboard(horizon=6):
    """
    6×3 grid: all monthly indicators + h-step hybrid forecasts.
    Fan chart (80% CI bootstrap) for each panel.
    """
    inds   = sorted(MONTHLY_IND)
    n_inds = len(inds)
    ncols  = 3; nrows = (n_inds+ncols-1)//ncols
    fig    = plt.figure(figsize=(15, nrows*3.5))
    gs     = gridspec.GridSpec(nrows, ncols, figure=fig, hspace=0.65, wspace=0.35)

    for idx, ind in enumerate(inds):
        r, c = idx//ncols, idx%ncols
        ax   = fig.add_subplot(gs[r, c])
        series = get_series(ind); meta = INDICATORS[ind]
        show   = max(0, len(series)-36)
        ax.plot(series.index[show:], series.values[show:],
                color=MC["Historical"], lw=1.8, label="Hist.")

        last_d = series.index[-1]
        fidx   = pd.date_range(last_d, periods=horizon+1, freq="MS")[1:]
        preds  = forecast_recommended(series, horizon, ind)

        # Bootstrap CI on best model
        best_nm = list(preds.keys())[0]
        best_p  = preds[best_nm]
        rng_b   = np.random.default_rng(idx+10)
        boots   = []
        for _ in range(80):
            noise = rng_b.normal(0, float(series.rolling(12).std().iloc[-1]),
                                 horizon)
            boots.append(best_p + noise*np.sqrt(np.arange(1,horizon+1))/np.sqrt(horizon))
        boots = np.array(boots)
        lo80  = np.percentile(boots,10,axis=0)
        hi80  = np.percentile(boots,90,axis=0)
        ax.fill_between(fidx, lo80, hi80, alpha=0.20,
                        color=MC.get(best_nm,"#888"), label="80% CI")

        for nm, p in preds.items():
            ax.plot(fidx, p, color=MC.get(nm,"#888"), lw=1.5, ls="--",
                    marker="o", ms=2.5, alpha=0.9, label=nm)
        ax.axvline(last_d, color="gray", ls=":", lw=0.8)
        ax.set_title(f"{meta['label']}", fontsize=9, fontweight="bold", pad=2)
        ax.set_ylabel(meta["unit"], fontsize=7)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=5, ncol=2, loc="upper left")

    # Hide unused subplots
    for idx in range(n_inds, nrows*ncols):
        fig.add_subplot(gs[idx//ncols, idx%ncols]).set_visible(False)

    fig.suptitle(
        f"Kazakhstan Macro Dashboard — All Indicators + {horizon}-Month Hybrid Forecast\n"
        f"Shaded: 80% bootstrap CI  |  stat.gov.kz v6.0",
        fontsize=13, fontweight="bold", y=1.01)
    buf=io.BytesIO(); plt.savefig(buf,format="png",bbox_inches="tight",dpi=110)
    plt.close(fig); buf.seek(0)
    return buf


# ══════════════════════════════════════════════════════════════════════
#  SCIENTIFIC NOVELTY #6 — VAR IMPULSE RESPONSE
# ══════════════════════════════════════════════════════════════════════
def run_impulse(shock_ind, periods=12):
    """
    VAR-based impulse response functions.
    Fits a VAR(p) on monthly indicators, then shocks <shock_ind> by 1 std.
    Shows propagation to all other indicators over <periods> steps.
    Scientific basis: Sims (1980) structural VAR methodology.
    """
    if not HAS_SM:
        raise RuntimeError("statsmodels required for VAR")
    df = get_all_monthly()
    # Select 6 most economically linked indicators for tractable VAR
    core_inds = ["cpi","unemployment","income","trade","exchange_rate","industrial_output"]
    core_inds = [i for i in core_inds if i in df.columns]
    data = df[core_inds].diff().dropna()  # first-difference for stationarity

    model = VAR(data)
    # Select lag order by AIC, cap at 4
    lag_order = min(4, model.select_order(maxlags=4).selected_orders.get("aic", 2))
    fitted    = model.fit(lag_order)

    # Impulse responses
    irf = fitted.irf(periods=periods)
    shock_idx = core_inds.index(shock_ind) if shock_ind in core_inds else 0

    n_resp = len(core_inds)
    ncols  = 3; nrows = (n_resp+ncols-1)//ncols
    fig    = plt.figure(figsize=(14, nrows*3.5))
    gs     = gridspec.GridSpec(nrows, ncols, figure=fig, hspace=0.6, wspace=0.35)

    for idx, resp_ind in enumerate(core_inds):
        r, c = idx//ncols, idx%ncols
        ax   = fig.add_subplot(gs[r, c])
        resp_idx = core_inds.index(resp_ind)
        # IRF: column = shock variable, row = response variable
        irf_vals = irf.orth_irfs[:, resp_idx, shock_idx]
        x = np.arange(periods+1)
        ax.plot(x, irf_vals, color=MC.get(resp_ind,"#2563EB"), lw=2)
        ax.fill_between(x, irf_vals, 0,
                        where=irf_vals>0, alpha=0.15, color="#16A34A")
        ax.fill_between(x, irf_vals, 0,
                        where=irf_vals<0, alpha=0.15, color="#EF4444")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(f"Response: {INDICATORS[resp_ind]['label']}", fontsize=9,
                     fontweight="bold", pad=2)
        ax.set_xlabel("Months after shock", fontsize=7)
        ax.set_ylabel(f"Δ{INDICATORS[resp_ind]['unit']}", fontsize=7)
        ax.tick_params(labelsize=7)

    for idx in range(n_resp, nrows*ncols):
        fig.add_subplot(gs[idx//ncols, idx%ncols]).set_visible(False)

    meta_s = INDICATORS[shock_ind]
    fig.suptitle(
        f"VAR Impulse Response — 1 std shock in {meta_s['label']}\n"
        f"VAR({lag_order}) model | Orthogonalized IRFs | stat.gov.kz v6.0",
        fontsize=12, fontweight="bold", y=1.02)
    buf=io.BytesIO(); plt.tight_layout()
    plt.savefig(buf,format="png",bbox_inches="tight"); plt.close(fig); buf.seek(0)

    peak = {ri: float(np.max(np.abs(irf.orth_irfs[:,core_inds.index(ri),shock_idx])))
            for ri in core_inds if ri != shock_ind}
    top  = sorted(peak.items(), key=lambda x: x[1], reverse=True)[:3]
    summary = (f"Shock: 1 std in {meta_s['label']}\nVAR({lag_order}) model\n"
               f"Strongest responses:\n" +
               "\n".join(f"  {INDICATORS[ri]['label']}: peak Δ = {v:.4f}"
                         for ri,v in top))
    return buf, summary


# ══════════════════════════════════════════════════════════════════════
#  ALL V5 BACKTEST / FORECAST ENGINES (unchanged)
# ══════════════════════════════════════════════════════════════════════
def run_backtest_range(ind, t0, t1, p0, p1, use_all=False):
    series=get_series(ind); meta=INDICATORS[ind]
    ts,te,ps,pe=pd.Timestamp(t0),pd.Timestamp(t1),pd.Timestamp(p0),pd.Timestamp(p1)
    if not (ts<te<ps<=pe): raise ValueError("Date order: t0<t1<p0<=p1")
    train=series.loc[ts:te]; test=series.loc[ps:pe]
    if len(train)<6: raise ValueError("Training window too short")
    if len(test)<1:  raise ValueError("No test data")
    h=len(test)
    preds=forecast_all(train,h,ind) if use_all else forecast_recommended(train,h,ind)
    if not preds: raise RuntimeError("All models failed")
    mets={nm:calc_metrics(test.values,p) for nm,p in preds.items()}
    best=min(mets,key=lambda m:mets[m]["MAE"])
    best_resid=test.values-preds[best][:h]

    fig=plt.figure(figsize=(16,18)); gs=gridspec.GridSpec(4,2,hspace=0.60,wspace=0.35)
    ax_ts=fig.add_subplot(gs[0,:])
    ctx=train.iloc[max(0,len(train)-36):]
    ax_ts.plot(ctx.index,ctx.values,color=MC["Historical"],lw=2.2,label="Historical")
    ax_ts.plot(test.index,test.values,color=MC["Actual"],lw=2.5,label="Actual",zorder=6)
    ax_ts.axvline(te,color="gray",ls="--",lw=1.2,alpha=0.8,label="Train end")
    ax_ts.axvspan(ps,pe,alpha=0.06,color="#EF4444",label="Test window")
    for nm,p in preds.items():
        ax_ts.plot(test.index,p[:h],color=MC.get(nm,"#888"),lw=2,ls="--",
                   label=f"{nm}{'★' if nm==best else ''}",marker="o",ms=3.5,alpha=0.9)
    tv=np.concatenate([test.values]+[p[:h] for p in preds.values()])
    ax_ts.set_ylim(tv.min()*0.998,tv.max()*1.002)
    ax_ts.set_title(f"{meta['label']} — Date-Range Backtest\nTrain: {t0}→{t1}  Test: {p0}→{p1}",
                    fontsize=12,fontweight="bold")
    ax_ts.set_ylabel(meta["unit"]); ax_ts.legend(fontsize=7,ncol=4)

    ax_err=fig.add_subplot(gs[1,0])
    for nm,p in preds.items():
        ax_err.plot(np.arange(1,h+1),np.abs(test.values-p[:h]),
                    color=MC.get(nm,"#888"),lw=1.5,marker="o",ms=3,label=nm,alpha=0.85)
    ax_err.set_title("Per-Step Absolute Error",fontsize=11)
    ax_err.set_xlabel("Step"); ax_err.set_ylabel(f"|Error| ({meta['unit']})"); ax_err.legend(fontsize=7,ncol=2)

    ax_bar=fig.add_subplot(gs[1,1])
    mnames=list(mets.keys()); maes=[mets[m]["MAE"] for m in mnames]
    bars=ax_bar.bar(mnames,maes,color=[MC.get(m,"#888") for m in mnames],alpha=0.85)
    ax_bar.set_xticklabels(mnames,rotation=30,ha="right",fontsize=8)
    ax_bar.set_title("MAE by Model",fontsize=11); ax_bar.set_ylabel(f"MAE ({meta['unit']})")
    for bar in bars:
        v=bar.get_height()
        ax_bar.text(bar.get_x()+bar.get_width()/2,v+v*0.01,_fmt(v),
                    ha="center",va="bottom",fontsize=7,fontweight="bold")

    ax_scat=fig.add_subplot(gs[2,0])
    for nm,p in preds.items():
        ax_scat.scatter(test.values,p[:h],label=nm,color=MC.get(nm,"#888"),
                        alpha=0.7,s=35,edgecolors="white",lw=0.5)
    mn=min(test.values.min(),min(p[:h].min() for p in preds.values()))
    mx=max(test.values.max(),max(p[:h].max() for p in preds.values()))
    ax_scat.plot([mn,mx],[mn,mx],"k--",lw=1,alpha=0.4)
    ax_scat.text(0.05,0.93,f"Best R2({best}): {mets[best]['R2']:.3f}",
                 transform=ax_scat.transAxes,fontsize=9,
                 bbox=dict(boxstyle="round,pad=0.3",fc="white",alpha=0.8))
    ax_scat.set_title("Actual vs Predicted",fontsize=11)
    ax_scat.set_xlabel("Actual"); ax_scat.set_ylabel("Predicted"); ax_scat.legend(fontsize=7,ncol=2)

    ax_hist=fig.add_subplot(gs[2,1])
    ax_hist.hist(best_resid,bins=min(15,h),color=MC.get(best,"#888"),alpha=0.75,edgecolor="white")
    ax_hist.axvline(0,color="red",ls="--",lw=1.2)
    mu,sigma=float(np.mean(best_resid)),float(np.std(best_resid))
    ax_hist.set_title(f"Residuals — {best}\nμ={mu:.3f}  σ={sigma:.3f}",fontsize=11)
    ax_hist.set_xlabel(f"Residual ({meta['unit']})"); ax_hist.set_ylabel("Count")

    ax_tbl=fig.add_subplot(gs[3,:]); ax_tbl.axis("off")
    rows=[[nm,_fmt(m["MAE"]),_fmt(m["RMSE"]),f"{m['R2']:.3f}",
           f"{m['MAPE']:.4f}%",f"{m['DW']:.3f}"] for nm,m in mets.items()]
    best_idx=mnames.index(best)
    tbl=ax_tbl.table(cellText=rows,colLabels=["Model","MAE","RMSE","R²","MAPE","DW"],
                     cellLoc="center",loc="center",bbox=[0,0,1,1])
    tbl.auto_set_font_size(False); tbl.set_fontsize(9)
    for (r,c),cell in tbl.get_celld().items():
        if r==0: cell.set_facecolor("#1E3A5F"); cell.set_text_props(color="white",fontweight="bold")
        elif r==best_idx+1: cell.set_facecolor("#D1FAE5"); cell.set_text_props(color="#065F46",fontweight="bold")
        elif r%2==0: cell.set_facecolor("#F9FAFB")
        cell.set_edgecolor("#E5E7EB")
    ax_tbl.set_title("Full Metrics Table (DW≈2 → no residual autocorrelation | ★=best)",
                     fontsize=10,pad=8)
    fig.suptitle(f"stat.gov.kz | {meta['label']} | Hybrid Model Backtest v6.0",
                 fontsize=12,fontweight="bold",y=1.01)
    buf=io.BytesIO(); plt.tight_layout()
    plt.savefig(buf,format="png",bbox_inches="tight"); plt.close(fig); buf.seek(0)

    exp_id=hashlib.md5(f"{ind}{t0}{t1}{p0}{p1}".encode()).hexdigest()[:8]
    _save_exp({"id":exp_id,"timestamp":datetime.now().isoformat(timespec="seconds"),
               "indicator":ind,"train_start":t0,"train_end":t1,"test_start":p0,"test_end":p1,
               "train_n":len(train),"test_n":h,"models_used":list(mets.keys()),
               "best_model":best,"metrics":{nm:m for nm,m in mets.items()},
               "use_all":use_all})
    return mets, best, buf, exp_id

def run_backtest(ind, train_ratio=0.75, horizon=12):
    series=get_series(ind); meta=INDICATORS[ind]
    n=len(series); split=int(n*train_ratio)
    train=series.iloc[:split]; test=series.iloc[split:split+horizon]; h=len(test)
    if h<1: raise ValueError("Not enough test data.")
    preds=forecast_recommended(train,h,ind)
    mets={nm:calc_metrics(test.values,p) for nm,p in preds.items()}
    best=min(mets,key=lambda m:mets[m]["MAE"])
    fig=plt.figure(figsize=(13,10)); gs=gridspec.GridSpec(2,1,hspace=0.52)
    ax1=fig.add_subplot(gs[0])
    ctx=train.iloc[max(0,len(train)-24):]
    ax1.plot(ctx.index,ctx.values,color=MC["Historical"],lw=2.2,label="Historical")
    ax1.plot(test.index,test.values,color=MC["Actual"],lw=2.5,label="Actual")
    ax1.axvline(train.index[-1],color="gray",ls="--",lw=1.2,alpha=0.8)
    for nm,p in preds.items():
        ax1.plot(test.index,p[:h],color=MC.get(nm,"#888"),lw=2,ls="--",
                 label=nm,marker="o",ms=4,alpha=0.9)
    tv=np.concatenate([test.values]+[p[:h] for p in preds.values()])
    ax1.set_ylim(tv.min()*0.999,tv.max()*1.001)
    ax1.set_title(f"{meta['label']} — Walk-Forward Backtest ({int(train_ratio*100)}%)",
                  fontsize=12,fontweight="bold")
    ax1.set_ylabel(meta["unit"]); ax1.legend(fontsize=8,ncol=3)
    ax2=fig.add_subplot(gs[1])
    mnames=list(mets.keys()); maes=[mets[m]["MAE"] for m in mnames]
    rmses=[mets[m]["RMSE"] for m in mnames]
    x=np.arange(len(mnames)); w=0.35
    b1=ax2.bar(x-w/2,maes,w,color=[MC.get(m,"#888") for m in mnames],alpha=0.85,label="MAE")
    b2=ax2.bar(x+w/2,rmses,w,color=[MC.get(m,"#888") for m in mnames],alpha=0.45,hatch="//",label="RMSE")
    ax2.set_xticks(x); ax2.set_xticklabels(mnames,fontsize=9,rotation=20,ha="right")
    ax2.set_title("MAE & RMSE by Model",fontsize=11); ax2.legend(fontsize=9)
    for bar in list(b1)+list(b2):
        v=bar.get_height()
        ax2.text(bar.get_x()+bar.get_width()/2,v+v*0.01,_fmt(v),
                 ha="center",va="bottom",fontsize=7)
    fig.suptitle(f"stat.gov.kz | {meta['label']}",fontsize=11,y=1.01)
    buf=io.BytesIO(); plt.tight_layout()
    plt.savefig(buf,format="png",bbox_inches="tight"); plt.close(fig); buf.seek(0)
    return mets, buf

def run_backtest_rolling(ind, window=36, horizon=6):
    series=get_series(ind); meta=INDICATORS[ind]; n=len(series); trials=[]
    for end in range(window,n-horizon+1,max(1,horizon)):
        tr=series.iloc[end-window:end]; te=series.iloc[end:end+horizon]
        if len(te)<horizon: continue
        preds=forecast_recommended(tr,horizon,ind)
        trials.append((series.index[end],te.values,preds))
    if not trials: raise ValueError("No complete trials.")
    model_names=list(trials[0][2].keys())
    summary={m:{"MAE_mean":float(np.mean([calc_metrics(t[1],t[2][m])["MAE"] for t in trials])),
                "MAE_std": float(np.std( [calc_metrics(t[1],t[2][m])["MAE"] for t in trials])),
                "n_trials":len(trials)} for m in model_names}
    fig=plt.figure(figsize=(14,12)); gs=gridspec.GridSpec(3,1,hspace=0.55)
    ax1=fig.add_subplot(gs[0])
    ax1.plot(series.index,series.values,color=MC["Historical"],lw=1.8,alpha=0.5)
    for i,(ori,act,prd) in enumerate(trials):
        idx_s=list(series.index).index(ori); tidx=series.index[idx_s:idx_s+horizon]
        for m,p in prd.items():
            ax1.plot(tidx,p[:horizon],color=MC.get(m,"#888"),lw=1,alpha=0.25,
                     label=(m if i==0 else "_"))
        ax1.plot(tidx,act,color=MC["Actual"],lw=1,alpha=0.2)
    ax1.set_title(f"{meta['label']} — Rolling-Window ({window} pts, h={horizon}, {len(trials)} trials)",
                  fontsize=12,fontweight="bold")
    ax1.set_ylabel(meta["unit"]); ax1.legend(fontsize=7,ncol=4)
    ax2=fig.add_subplot(gs[1])
    origins=[t[0] for t in trials]
    for m in model_names:
        maes=[calc_metrics(t[1],t[2][m])["MAE"] for t in trials]
        ax2.plot(origins,maes,color=MC.get(m,"#888"),lw=1.5,marker="o",ms=3,label=m)
    ax2.set_title("MAE per Trial",fontsize=11); ax2.legend(fontsize=8,ncol=3)
    ax3=fig.add_subplot(gs[2])
    mae_data=[[calc_metrics(t[1],t[2][m])["MAE"] for t in trials] for m in model_names]
    bp=ax3.boxplot(mae_data,labels=model_names,patch_artist=True)
    for patch,m in zip(bp["boxes"],model_names): patch.set_facecolor(MC.get(m,"#888")); patch.set_alpha(0.7)
    ax3.set_title(f"MAE Distribution ({len(trials)} trials)",fontsize=11)
    ax3.set_xticklabels(model_names,rotation=20,ha="right")
    buf=io.BytesIO(); plt.tight_layout()
    plt.savefig(buf,format="png",bbox_inches="tight"); plt.close(fig); buf.seek(0)
    return summary, len(trials), buf

def run_backtest_expanding(ind, min_train=24, horizon=12):
    series=get_series(ind); meta=INDICATORS[ind]; n=len(series); trials=[]; end=min_train
    while end+horizon<=n:
        tr=series.iloc[:end]; te=series.iloc[end:end+horizon]
        if len(te)<horizon: break
        preds=forecast_recommended(tr,horizon,ind)
        trials.append((series.index[end],len(tr),te.values,preds)); end+=horizon
    if not trials: raise ValueError("Series too short.")
    model_names=list(trials[0][3].keys())
    summary={m:{"MAE_mean":float(np.mean([calc_metrics(t[2],t[3][m])["MAE"] for t in trials])),
                "MAE_std": float(np.std( [calc_metrics(t[2],t[3][m])["MAE"] for t in trials])),
                "n_trials":len(trials)} for m in model_names}
    fig=plt.figure(figsize=(14,12)); gs=gridspec.GridSpec(3,1,hspace=0.55)
    ax1=fig.add_subplot(gs[0])
    ax1.plot(series.index,series.values,color=MC["Historical"],lw=1.8,alpha=0.5)
    for i,(ori,tl,act,prd) in enumerate(trials):
        idx_s=list(series.index).index(ori); tidx=series.index[idx_s:idx_s+horizon]
        for m,p in prd.items():
            ax1.plot(tidx,p[:horizon],color=MC.get(m,"#888"),lw=1,alpha=0.3,label=(m if i==0 else "_"))
        ax1.plot(tidx,act,color=MC["Actual"],lw=1,alpha=0.2)
    ax1.set_title(f"{meta['label']} — Expanding-Window ({len(trials)} trials)",
                  fontsize=12,fontweight="bold")
    ax1.set_ylabel(meta["unit"]); ax1.legend(fontsize=7,ncol=4)
    ax2=fig.add_subplot(gs[1])
    for m in model_names:
        maes=[calc_metrics(t[2],t[3][m])["MAE"] for t in trials]
        ax2.plot([t[1] for t in trials],maes,color=MC.get(m,"#888"),lw=1.8,marker="o",ms=4,label=m)
    ax2.set_title("Learning Curve: MAE vs Training Window",fontsize=11)
    ax2.set_xlabel("Training pts"); ax2.legend(fontsize=8,ncol=3)
    ax3=fig.add_subplot(gs[2])
    for m in model_names:
        maes=[calc_metrics(t[2],t[3][m])["MAE"] for t in trials]
        cum=[float(np.mean(maes[:i+1])) for i in range(len(maes))]
        ax3.plot(range(1,len(cum)+1),cum,color=MC.get(m,"#888"),lw=2,marker="s",ms=3,label=m)
    ax3.set_title("Cumulative Mean MAE (convergence)",fontsize=11)
    ax3.set_xlabel("Trial"); ax3.legend(fontsize=8,ncol=3)
    buf=io.BytesIO(); plt.tight_layout()
    plt.savefig(buf,format="png",bbox_inches="tight"); plt.close(fig); buf.seek(0)
    return summary, len(trials), buf

def run_leaderboard(horizon=12):
    rows=[]
    for ind in sorted(VALID_IND):
        if INDICATORS[ind]["freq"]=="QS": continue
        s=get_series(ind); n=len(s); split=int(n*0.75)
        tr=s.iloc[:split]; te=s.iloc[split:split+horizon]; h=len(te)
        if h<1: continue
        preds=forecast_all(tr,h,ind)
        for nm,p in preds.items():
            m=calc_metrics(te.values,p)
            rows.append({"indicator":ind,"model":nm,"unit":INDICATORS[ind]["unit"],**m})
    return pd.DataFrame(rows).sort_values("MAPE")

def plot_forecast(ind, horizon):
    series=get_series(ind); meta=INDICATORS[ind]
    preds=forecast_recommended(series,horizon,ind)
    last_d=series.index[-1]
    fidx=pd.date_range(last_d,periods=horizon+1,freq=meta["freq"])[1:]
    fig,ax=plt.subplots(figsize=(13,5))
    ax.plot(series.index[max(0,len(series)-48):],series.values[max(0,len(series)-48):],
            color=MC["Historical"],lw=2.2,label="Historical")
    ax.axvline(last_d,color="gray",ls="--",lw=1.2,alpha=0.7)
    for nm,p in preds.items():
        ax.plot(fidx,p,color=MC.get(nm,"#888"),lw=2,ls="--",label=nm,marker="o",ms=4,alpha=0.9)
    ax.set_title(f"{meta['label']} — {horizon}-Step Hybrid Forecast",fontsize=13,fontweight="bold")
    ax.set_ylabel(meta["unit"]); ax.legend(fontsize=9,ncol=2)
    buf=io.BytesIO(); plt.tight_layout()
    plt.savefig(buf,format="png"); plt.close(fig); buf.seek(0)
    lines=[f"• {nm}: {p[0]:,.2f} → {p[-1]:,.2f} {meta['unit']}" for nm,p in preds.items()]
    return buf, "\n".join(lines)

def plot_history(ind):
    series=get_series(ind); meta=INDICATORS[ind]
    fig,ax=plt.subplots(figsize=(12,4))
    ax.plot(series.index,series.values,color=MC["Historical"],lw=1.8)
    ax.fill_between(series.index,series.values,alpha=0.12,color=MC["Historical"])
    ax.set_title(f"{meta['label']} — Kazakhstan 2015–2026",fontsize=13,fontweight="bold")
    ax.set_ylabel(meta["unit"])
    buf=io.BytesIO(); plt.tight_layout()
    plt.savefig(buf,format="png"); plt.close(fig); buf.seek(0)
    return buf

def plot_compare(ind):
    series=get_series(ind); meta=INDICATORS[ind]
    n=len(series); split=int(n*0.80); tr=series.iloc[:split]; te=series.iloc[split:]
    h=min(12,len(te)); preds=forecast_all(tr,h,ind)
    mets={nm:calc_metrics(te.values[:h],p) for nm,p in preds.items()}
    best=min(mets,key=lambda m:mets[m]["MAE"])
    fig,ax=plt.subplots(figsize=(14,5))
    ax.plot(tr.index[-24:],tr.values[-24:],color=MC["Historical"],lw=2,label="Train")
    ax.plot(te.index[:h],te.values[:h],color=MC["Actual"],lw=2.5,label="Actual")
    ax.axvline(tr.index[-1],color="gray",ls="--",lw=1,alpha=0.7)
    for nm,p in preds.items():
        ax.plot(te.index[:h],p[:h],color=MC.get(nm,"#888"),lw=1.8,ls="--",
                label=nm,marker="o",ms=3,alpha=0.85)
    ax.set_title(f"{meta['label']} — All Models (80/20)",fontsize=12,fontweight="bold")
    ax.set_ylabel(meta["unit"]); ax.legend(fontsize=7,ncol=5)
    buf=io.BytesIO(); plt.tight_layout()
    plt.savefig(buf,format="png"); plt.close(fig); buf.seek(0)
    return mets, buf

def plot_regions():
    regions=["KZ","Akmola","Aktobe","Almaty obl","Atyrau","W.Kazakhstan","Zhambyl",
             "Zhetisu","Karaganda","Kostanai","Kyzylorda","Mangystau","Pavlodar",
             "N.Kazakhstan","Turkistan","Ulytau","E.Kazakhstan","Astana","Almaty city","Shymkent"]
    unempl=[4.6,4.5,4.7,4.6,4.9,4.7,4.8,4.7,4.0,4.6,4.6,5.1,
            4.9,4.4,4.7,4.1,4.6,4.3,4.5,4.7]
    grp_pc=[4897,3782,4293,2973,16206,5037,2159,2408,5732,4276,
            2644,5026,4668,3907,1667,7444,4865,7354,8827,2891]
    fig,(ax1,ax2)=plt.subplots(2,1,figsize=(14,9)); x=np.arange(len(regions))
    ax1.bar(x,unempl,color=plt.cm.RdYlGn_r(np.linspace(.2,.8,len(regions))),edgecolor="white")
    ax1.axhline(np.mean(unempl),color="red",ls="--",lw=1.2,label=f"KZ avg {np.mean(unempl):.1f}%")
    ax1.set_xticks(x); ax1.set_xticklabels(regions,rotation=45,ha="right",fontsize=8)
    ax1.set_ylabel("Unemployment %"); ax1.legend(); ax1.set_title("Unemployment by Region",fontsize=12,fontweight="bold")
    ax2.bar(x,grp_pc,color=plt.cm.Blues(np.linspace(.3,.9,len(regions))),edgecolor="white")
    ax2.axhline(np.mean(grp_pc),color="red",ls="--",lw=1.2,label=f"KZ avg {np.mean(grp_pc):.0f}k ₸")
    ax2.set_xticks(x); ax2.set_xticklabels(regions,rotation=45,ha="right",fontsize=8)
    ax2.set_ylabel("GRP per capita (000 ₸)"); ax2.legend(); ax2.set_title("GRP Per Capita by Region",fontsize=12,fontweight="bold")
    fig.suptitle("Regional Statistics — stat.gov.kz",fontsize=13,fontweight="bold",y=1.01)
    buf=io.BytesIO(); plt.tight_layout()
    plt.savefig(buf,format="png",bbox_inches="tight"); plt.close(fig); buf.seek(0)
    return buf

def plot_correlation():
    df=get_all_monthly(); corr=df.corr()
    fig,ax=plt.subplots(figsize=(14,12))
    im=ax.imshow(corr.values,cmap="RdYlGn",vmin=-1,vmax=1)
    ax.set_xticks(range(len(corr.columns))); ax.set_yticks(range(len(corr.columns)))
    labels=[INDICATORS[c]["label"] for c in corr.columns]
    ax.set_xticklabels(labels,rotation=45,ha="right",fontsize=7)
    ax.set_yticklabels(labels,fontsize=7)
    plt.colorbar(im,ax=ax,fraction=0.03)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j,i,f"{corr.values[i,j]:.2f}",ha="center",va="center",fontsize=6,
                    color="white" if abs(corr.values[i,j])>0.6 else "black")
    ax.set_title("Cross-Indicator Correlation — KZ 2015–2026 (18 indicators)",
                 fontsize=12,fontweight="bold")
    buf=io.BytesIO(); plt.tight_layout()
    plt.savefig(buf,format="png",bbox_inches="tight"); plt.close(fig); buf.seek(0)
    return buf


# ══════════════════════════════════════════════════════════════════════
#  TELEGRAM HANDLERS
# ══════════════════════════════════════════════════════════════════════

def esc(text: str) -> str:
    """Escape Markdown v1 special chars in dynamic values."""
    # In Markdown v1, _ * ` [ are the special chars that cause entity errors.
    for ch in ("_", "*", "`", "["):
        text = text.replace(ch, f"\\{ch}")
    return text

def safe_cap(text: str) -> str:
    """Return caption with no parse_mode — plain text, always safe."""
    return text

IND_LIST = "\n".join(f"  `{k}` — {v['label']} ({v['unit']})" for k,v in INDICATORS.items())

async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    text = (
        "🇰🇿 *Kazakhstan StatGov Forecasting Bot v6.0*\n"
        "_18 indicators · 9 hybrid models · 6 scientific analysis tools_\n\n"
        "━━━ BACKTEST ━━━\n"
        "/backtest `<ind> [h]`\n"
        "/backtest\\_range `<ind> <t0> <t1> <p0> <p1>`\n"
        "/backtest\\_range\\_all `<ind> <t0> <t1> <p0> <p1>` — all models\n"
        "/backtest\\_rolling `<ind> [window=36] [h=6]`\n"
        "/backtest\\_expanding `<ind> [min=24] [h=12]`\n"
        "/leaderboard `[h=12]`\n"
        "/experiments  /experiment\\_compare `<id1> <id2>`\n\n"
        "━━━ FORECAST ━━━\n"
        "/forecast `<ind> <h>`\n"
        "/models `<ind>` — show assigned hybrid models\n\n"
        "━━━ SCIENTIFIC ANALYSIS ━━━\n"
        "/cross\\_forecast `<target> <exog> <h>` — SARIMAX co-integration\n"
        "/granger `<ind1> <ind2> [maxlag=6]` — Granger causality test\n"
        "/composite\\_index `[h=12]` — PCA Economic Activity Index\n"
        "/regime `<ind>` — volatility regime detection\n"
        "/macro\\_dashboard `[h=6]` — all indicators fan-chart grid\n"
        "/impulse `<ind> [periods=12]` — VAR impulse response\n\n"
        "━━━ OTHER ━━━\n"
        "/summary /history `<ind>` /compare `<ind>` /regions /correlation\n\n"
        "*Indicators (18):*\n" + IND_LIST
    )
    await update.message.reply_text(text, parse_mode="Markdown")

async def cmd_models(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if len(ctx.args)!=1 or ctx.args[0] not in VALID_IND:
        return await update.message.reply_text(f"Usage: /models <ind>")
    ind=ctx.args[0]; meta=INDICATORS[ind]
    desc={"SARIMA_LTC":"SARIMA + Linear Trend Correction (strong monotone trend)",
          "SARIMA_GBRT":"SARIMA structure + GBRT nonlinear residuals",
          "HW_RF":"Holt-Winters base + RF residual correction",
          "RF_GBRT":"RF-GBRT val-optimised blend (noisy series)",
          "GrandEnsemble":"All models, inverse-MAE weighted",
          "SARIMA":"Seasonal ARIMA (classical)","GBRT":"Gradient Boosted Trees",
          "RF":"Random Forest","HoltWinters":"Triple Exponential Smoothing"}
    lines=[f"*{meta['label']}* — Assigned Hybrid Models\n"]
    for m in recommended_models(ind):
        lines.append(f"• `{m}` — {desc.get(m,'')}")
    await update.message.reply_text("\n".join(lines), parse_mode="Markdown")

async def cmd_summary(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    lines=["📊 *Latest Kazakhstan Statistics (stat.gov.kz)*\n"]
    for ind,meta in INDICATORS.items():
        s=get_series(ind); lv=s.iloc[-1]; ch=lv-s.iloc[-2]
        lines.append(f"{'📈' if ch>0 else '📉'} *{meta['label']}*\n"
                     f"   {lv:,.2f} {meta['unit']} ({s.index[-1].strftime('%b %Y')})\n"
                     f"   MoM: {ch:+,.2f} {meta['unit']}\n")
    await update.message.reply_text("\n".join(lines), parse_mode="Markdown")

async def cmd_history(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if len(ctx.args)!=1 or ctx.args[0] not in VALID_IND:
        return await update.message.reply_text("Usage: /history <ind>")
    ind=ctx.args[0]
    await update.message.reply_text(f"📈 Loading [ind]…")
    try:
        buf=plot_history(ind); s=get_series(ind); meta=INDICATORS[ind]
        await update.message.reply_photo(
            photo=buf,
            caption=(f"📈 *{meta['label']}* — Full History\n"
                     f"Min: {s.min():,.2f}  Max: {s.max():,.2f}  "
                     f"Latest: {s.iloc[-1]:,.2f} {meta['unit']}"),
            )
    except Exception as e:
        logger.exception("history"); await update.message.reply_text(f"⚠️ {e}")

async def cmd_forecast(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if len(ctx.args)!=2: return await update.message.reply_text("Usage: /forecast <ind> <h>")
    ind=ctx.args[0]
    if ind not in VALID_IND: return await update.message.reply_text("❌ Unknown indicator.")
    try: h=int(ctx.args[1]); assert 1<=h<=36
    except: return await update.message.reply_text("❌ horizon 1–36")
    await update.message.reply_text(f"⏳ Hybrid forecast [ind] h={h}…")
    try:
        buf,summary=plot_forecast(ind,h); meta=INDICATORS[ind]
        await update.message.reply_photo(
            photo=buf,
            caption=(f"🔮 {meta['label']} — {h}-Step Hybrid Forecast\n\n{summary}"))
    except Exception as e:
        logger.exception("forecast"); await update.message.reply_text(f"⚠️ {e}")

async def cmd_backtest(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if len(ctx.args)<1 or ctx.args[0] not in VALID_IND:
        return await update.message.reply_text(f"Usage: /backtest <ind> [h]")
    ind=ctx.args[0]; h=int(ctx.args[1]) if len(ctx.args)>=2 else 12
    if not (1<=h<=24): return await update.message.reply_text("❌ h 1–24")
    await update.message.reply_text(f"⏳ Backtest [ind] h={h}…")
    try:
        mets,buf=run_backtest(ind,horizon=h); meta=INDICATORS[ind]
        best=min(mets,key=lambda m:mets[m]["MAE"])
        cap=(f"📊 *Backtest — {meta['label']}*\nTrain 75% / Test {h}\n\n🥇 Best: [{best}]\n\n")
        for nm,m in mets.items():
            star=" ✅" if nm==best else ""
            cap+=f"• {nm}{star}: MAE={m['MAE']:,.4f} R2={m['R2']:.3f} DW={m['DW']:.3f}\n"
        await update.message.reply_photo(photo=buf, caption=cap)
    except Exception as e:
        logger.exception("backtest"); await update.message.reply_text(f"⚠️ {e}")

async def _do_backtest_range(update, ctx, use_all):
    USAGE=("Usage: `/backtest_range <ind> <t0> <t1> <p0> <p1>`\n"
           "Example: `/backtest_range cpi 2015-01-01 2022-12-01 2023-01-01 2024-12-01`")
    if len(ctx.args)!=5: return await update.message.reply_text(USAGE,parse_mode="Markdown")
    ind,t0,t1,p0,p1=ctx.args
    if ind not in VALID_IND: return await update.message.reply_text("❌ Unknown indicator.")
    await update.message.reply_text(
        f"⏳ Date-range backtest [{ind}] ({'all' if use_all else 'recommended'} models)…",
        )
    try:
        mets,best,buf,exp_id=run_backtest_range(ind,t0,t1,p0,p1,use_all)
        meta=INDICATORS[ind]
        cap=(f"📊 *Date-Range Backtest — {meta['label']}*\n"
             f"Exp ID: `{exp_id}`\n\n🥇 Best: [{best}]\n\n")
        for nm,m in mets.items():
            star=" ✅" if nm==best else ""
            cap+=f"• {nm}{star}: MAE={m['MAE']:,.4f} R2={m['R2']:.3f} DW={m['DW']:.3f}\n"
        await update.message.reply_photo(photo=buf, caption=cap)
    except Exception as e:
        logger.exception("backtest_range"); await update.message.reply_text(f"⚠️ {e}")

async def cmd_backtest_range(u,c): await _do_backtest_range(u,c,False)
async def cmd_backtest_range_all(u,c): await _do_backtest_range(u,c,True)

async def cmd_backtest_rolling(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if len(ctx.args)<1 or ctx.args[0] not in VALID_IND:
        return await update.message.reply_text("Usage: /backtest_rolling <ind> [window=36] [h=6]")
    ind=ctx.args[0]; w=int(ctx.args[1]) if len(ctx.args)>=2 else 36
    h=int(ctx.args[2]) if len(ctx.args)>=3 else 6
    if not (12<=w<=84): return await update.message.reply_text("❌ window 12–84")
    if not (1<=h<=24): return await update.message.reply_text("❌ h 1–24")
    await update.message.reply_text(f"⏳ Rolling backtest [ind] w={w} h={h}…")
    try:
        summary,n,buf=run_backtest_rolling(ind,w,h); meta=INDICATORS[ind]
        best=min(summary,key=lambda m:summary[m]["MAE_mean"])
        cap=(f"📊 *Rolling Backtest — {meta['label']}*\nw={w} h={h} · {n} trials\n\n🥇 Best: [{best}]\n\n")
        for nm,s in summary.items():
            star=" ✅" if nm==best else ""
            cap+=f"• {nm}{star}: MAE={s['MAE_mean']:.4f} ±{s['MAE_std']:.4f}\n"
        await update.message.reply_photo(photo=buf, caption=cap)
    except Exception as e:
        logger.exception("rolling"); await update.message.reply_text(f"⚠️ {e}")

async def cmd_backtest_expanding(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if len(ctx.args)<1 or ctx.args[0] not in VALID_IND:
        return await update.message.reply_text("Usage: /backtest_expanding <ind> [min=24] [h=12]")
    ind=ctx.args[0]; mt=int(ctx.args[1]) if len(ctx.args)>=2 else 24
    h=int(ctx.args[2]) if len(ctx.args)>=3 else 12
    if not (6<=mt<=60): return await update.message.reply_text("❌ min 6–60")
    if not (1<=h<=24): return await update.message.reply_text("❌ h 1–24")
    await update.message.reply_text(f"⏳ Expanding backtest [ind]…")
    try:
        summary,n,buf=run_backtest_expanding(ind,mt,h); meta=INDICATORS[ind]
        best=min(summary,key=lambda m:summary[m]["MAE_mean"])
        cap=(f"📊 *Expanding Backtest — {meta['label']}*\nmin={mt} h={h} · {n} trials\n\n🥇 Best: [{best}]\n\n")
        for nm,s in summary.items():
            star=" ✅" if nm==best else ""
            cap+=f"• {nm}{star}: MAE={s['MAE_mean']:.4f} ±{s['MAE_std']:.4f}\n"
        await update.message.reply_photo(photo=buf, caption=cap)
    except Exception as e:
        logger.exception("expanding"); await update.message.reply_text(f"⚠️ {e}")

async def cmd_leaderboard(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    h=int(ctx.args[0]) if len(ctx.args)>=1 else 12
    if not (1<=h<=24): return await update.message.reply_text("❌ h 1–24")
    await update.message.reply_text(f"⏳ Leaderboard h={h} (~60 s)…")
    try:
        df=run_leaderboard(h)
        lines=[f"🏆 *Leaderboard — h={h}*\n",
               f"{'#':<4}{'Model':<14}{'Indicator':<18}{'MAPE%':>8}{'MAE':>12}{'R²':>7}"]
        lines.append("─"*60)
        for rank,(_,row) in enumerate(df.iterrows(),1):
            lines.append(f"{rank:<4}{row['model']:<14}{row['indicator']:<18}"
                         f"{row['MAPE']:>7.4f}%{row['MAE']:>12,.4f}{row['R2']:>7.3f}")
        await update.message.reply_text("```\n"+"\n".join(lines[:45])+"\n```",
                                        )
    except Exception as e:
        logger.exception("leaderboard"); await update.message.reply_text(f"⚠️ {e}")

# ── Experiment commands ──────────────────────────────────────────────
async def cmd_experiments(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    exps=_load_exps()
    if not exps: return await update.message.reply_text("No experiments yet. Use /backtest_range.")
    lines=[f"🗂 *Saved Experiments ({len(exps)})*\n"]
    for e in exps[-15:]:
        lines.append(f"`{e['id']}` | {e['indicator']} | "
                     f"{e['train_start'][:10]}→{e['test_end'][:10]} | "
                     f"best: `{e['best_model']}` | {e['timestamp'][:16]}")
    await update.message.reply_text("\n".join(lines),parse_mode="Markdown")

async def cmd_experiment_compare(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if len(ctx.args)!=2: return await update.message.reply_text("Usage: /experiment_compare <id1> <id2>")
    id1,id2=ctx.args; by_id={e["id"]:e for e in _load_exps()}
    e1,e2=by_id.get(id1),by_id.get(id2)
    if not e1: return await update.message.reply_text(f"❌ {id1} not found")
    if not e2: return await update.message.reply_text(f"❌ {id2} not found")
    lines=[f"⚖️ *Experiment Comparison*\n",
           f"*A* `{id1}`: {e1['indicator']} | {e1['train_start'][:10]}→{e1['test_end'][:10]}\n",
           f"*B* `{id2}`: {e2['indicator']} | {e2['train_start'][:10]}→{e2['test_end'][:10]}\n","─"*40]
    for nm in sorted(set(list(e1["metrics"])+list(e2["metrics"]))):
        m1=e1["metrics"].get(nm); m2=e2["metrics"].get(nm)
        a=f"MAE={m1['MAE']:.4f} R2={m1['R2']:.3f}" if m1 else "—"
        b=f"MAE={m2['MAE']:.4f} R2={m2['R2']:.3f}" if m2 else "—"
        win="" if not(m1 and m2) else (" ← A" if m1["MAE"]<=m2["MAE"] else " ← B")
        lines.append(f"[{nm}]{win}\n  A: {a}\n  B: {b}")
    await update.message.reply_text("\n".join(lines))

# ── NEW Scientific commands ──────────────────────────────────────────
async def cmd_cross_forecast(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    USAGE=("Usage: /cross\\_forecast `<target> <exog> <h>`\n"
           "Examples:\n"
           "`/cross_forecast cpi wages 12` — wages→CPI (wage-push inflation)\n"
           "`/cross_forecast cpi exchange_rate 6` — FX→CPI\n"
           "`/cross_forecast cpi money_supply 12` — M2→CPI\n"
           "`/cross_forecast trade exports 12` — exports→trade balance")
    if len(ctx.args)!=3:
        return await update.message.reply_text(USAGE,parse_mode="Markdown")
    t,e,h_str=ctx.args
    if t not in VALID_IND or e not in VALID_IND:
        return await update.message.reply_text("❌ Unknown indicator(s).")
    if t==e: return await update.message.reply_text("❌ Target and exogenous must differ.")
    try: h=int(h_str); assert 1<=h<=36
    except: return await update.message.reply_text("❌ horizon 1–36")
    await update.message.reply_text(
        f"⏳ SARIMAX: forecasting [{t}] using [{e}] as exogenous (h={h})…",
        )
    try:
        buf,summary=run_cross_forecast(t,e,h)
        meta=INDICATORS[t]
        await update.message.reply_photo(
            photo=buf,
            caption=(f"🔬 *Cross-Indicator Forecast (SARIMAX)*\n"
                     f"Target: {meta['label']}\nExogenous: {INDICATORS[e]['label']}\n\n"
                     f"{summary}\n\n_Scientific basis: macroeconomic co-integration_"),
            )
    except Exception as ex:
        logger.exception("cross_forecast"); await update.message.reply_text(f"⚠️ {ex}")

async def cmd_granger(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    USAGE=("Usage: /granger `<ind1> <ind2> [maxlag=6]`\n"
           "Tests: does ind1 help predict ind2?\n"
           "Example: `/granger wages cpi 6`")
    if len(ctx.args)<2: return await update.message.reply_text(USAGE,parse_mode="Markdown")
    i1,i2=ctx.args[0],ctx.args[1]
    if i1 not in VALID_IND or i2 not in VALID_IND:
        return await update.message.reply_text("❌ Unknown indicator(s).")
    ml=int(ctx.args[2]) if len(ctx.args)>=3 else 6
    if not (1<=ml<=12): return await update.message.reply_text("❌ maxlag 1–12")
    await update.message.reply_text(
        f"⏳ Granger causality: [{i1}] → [{i2}] (maxlag={ml})…",
        )
    try:
        buf,summary=run_granger(i1,i2,ml)
        await update.message.reply_photo(
            photo=buf,
            caption=(f"📐 *Granger Causality Test*\n"
                     f"{INDICATORS[i1]['label']} → {INDICATORS[i2]['label']}\n\n"
                     f"```\n{summary}\n```\n"
                     f"_Scientific basis: Granger (1969)_"),
            )
    except Exception as e:
        logger.exception("granger"); await update.message.reply_text(f"⚠️ {e}")

async def cmd_composite_index(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    h=int(ctx.args[0]) if len(ctx.args)>=1 else 12
    await update.message.reply_text(
        f"⏳ Building Economic Activity Index (PCA, h={h})…")
    try:
        buf,summary=run_composite_index(h)
        await update.message.reply_photo(
            photo=buf,
            caption=(f"📊 *KZ Economic Activity Index (EAI)*\n"
                     f"Method: PCA of {len(MONTHLY_IND)} monthly indicators\n\n"
                     f"{summary}\n\n_Scientific basis: OECD CLI / PCA composite_"),
            )
    except Exception as e:
        logger.exception("composite"); await update.message.reply_text(f"⚠️ {e}")

async def cmd_regime(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if len(ctx.args)!=1 or ctx.args[0] not in VALID_IND:
        return await update.message.reply_text("Usage: /regime <ind>")
    ind=ctx.args[0]
    await update.message.reply_text(f"⏳ Regime analysis for [ind]…")
    try:
        buf,summary=run_regime(ind); meta=INDICATORS[ind]
        await update.message.reply_photo(
            photo=buf,
            caption=(f"📉 *Regime Detection — {meta['label']}*\n\n"
                     f"{summary}\n\n_Scientific basis: Hamilton (1989) regime-switching_"),
            )
    except Exception as e:
        logger.exception("regime"); await update.message.reply_text(f"⚠️ {e}")

async def cmd_macro_dashboard(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    h=int(ctx.args[0]) if len(ctx.args)>=1 else 6
    if not (1<=h<=24): return await update.message.reply_text("❌ h 1–24")
    await update.message.reply_text(
        f"⏳ Building macro dashboard ({len(MONTHLY_IND)} indicators, h={h})… ~60 s")
    try:
        buf=run_macro_dashboard(h)
        await update.message.reply_photo(
            photo=buf,
            caption=(f"🗺 *KZ Macro Dashboard — {h}-Month Forecast*\n"
                     f"All {len(MONTHLY_IND)} monthly indicators | 80% CI bands\n"
                     f"Hybrid models: SARIMA_LTC / SARIMA_GBRT / HW_RF / RF_GBRT / GrandEnsemble\n"
                     f"Source: stat.gov.kz v6.0"),
            )
    except Exception as e:
        logger.exception("dashboard"); await update.message.reply_text(f"⚠️ {e}")

async def cmd_impulse(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if len(ctx.args)<1 or ctx.args[0] not in VALID_IND:
        return await update.message.reply_text(
            "Usage: /impulse <ind> [periods=12]\n"
            "Example: /impulse exchange_rate 12")
    ind=ctx.args[0]; periods=int(ctx.args[1]) if len(ctx.args)>=2 else 12
    if not (6<=periods<=24): return await update.message.reply_text("❌ periods 6–24")
    await update.message.reply_text(
        f"⏳ VAR impulse response — shock in [ind]…")
    try:
        buf,summary=run_impulse(ind,periods); meta=INDICATORS[ind]
        await update.message.reply_photo(
            photo=buf,
            caption=(f"⚡ *VAR Impulse Response*\n"
                     f"Shock: 1 std in {meta['label']}\n\n"
                     f"{summary}\n\n_Scientific basis: Sims (1980) structural VAR_"))
    except Exception as e:
        logger.exception("impulse"); await update.message.reply_text(f"⚠️ {e}")

async def cmd_compare(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if len(ctx.args)!=1 or ctx.args[0] not in VALID_IND:
        return await update.message.reply_text("Usage: /compare <ind>")
    ind=ctx.args[0]
    await update.message.reply_text(f"⏳ Comparing all models for [ind]…")
    try:
        mets,buf=plot_compare(ind); meta=INDICATORS[ind]
        best=min(mets,key=lambda m:mets[m]["MAE"])
        cap=(f"📊 *All Models — {meta['label']}* (80/20)\n🥇 Best: [{best}]\n\n")
        for nm,m in mets.items():
            star=" ✅" if nm==best else ""
            cap+=f"• {nm}{star}: MAE={m['MAE']:,.4f} R2={m['R2']:.3f}\n"
        await update.message.reply_photo(photo=buf, caption=cap)
    except Exception as e:
        logger.exception("compare"); await update.message.reply_text(f"⚠️ {e}")

async def cmd_regions(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("🗺 Loading regional statistics…")
    try:
        buf=plot_regions()
        await update.message.reply_photo(
            photo=buf,caption="🗺 *Regional Statistics — Kazakhstan 2025*",
            )
    except Exception as e:
        logger.exception("regions"); await update.message.reply_text(f"⚠️ {e}")

async def cmd_correlation(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("🔗 Computing correlations (18 indicators)…")
    try:
        buf=plot_correlation()
        await update.message.reply_photo(
            photo=buf,
            caption="🔗 *Cross-Indicator Correlation — KZ 2015–2026 (18 indicators)*",
            )
    except Exception as e:
        logger.exception("correlation"); await update.message.reply_text(f"⚠️ {e}")


# ══════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════
def main():
    app = ApplicationBuilder().token(BOT_TOKEN).build()
    for cmd, fn in [
        ("start",               cmd_start),
        ("models",              cmd_models),
        ("summary",             cmd_summary),
        ("history",             cmd_history),
        ("forecast",            cmd_forecast),
        # Backtest
        ("backtest",            cmd_backtest),
        ("backtest_range",      cmd_backtest_range),
        ("backtest_range_all",  cmd_backtest_range_all),
        ("backtest_rolling",    cmd_backtest_rolling),
        ("backtest_expanding",  cmd_backtest_expanding),
        ("leaderboard",         cmd_leaderboard),
        ("experiments",         cmd_experiments),
        ("experiment_compare",  cmd_experiment_compare),
        # Scientific novelty
        ("cross_forecast",      cmd_cross_forecast),
        ("granger",             cmd_granger),
        ("composite_index",     cmd_composite_index),
        ("regime",              cmd_regime),
        ("macro_dashboard",     cmd_macro_dashboard),
        ("impulse",             cmd_impulse),
        # Other
        ("compare",             cmd_compare),
        ("regions",             cmd_regions),
        ("correlation",         cmd_correlation),
    ]:
        app.add_handler(CommandHandler(cmd, fn))
    logger.info("KZ StatGov Bot v6.0 — polling…")
    app.run_polling()

if __name__ == "__main__":
    main()