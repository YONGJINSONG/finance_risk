"""
실시간 시스템 리스크 파이프라인
SRR (GNN) + PMC (SHAP+Borda) 통합

──────────────────────────────────────────────
실제 사용 시 설정:
  1. FRED_API_KEY  = "your_key"   (https://fred.stlouisfed.org/docs/api/api_key.html)
  2. yfinance 는 키 없이 사용 가능
  3. python realtime_pipeline.py --live   ← 실제 API 사용
  4. python realtime_pipeline.py          ← 시뮬레이션 모드
──────────────────────────────────────────────
"""

import warnings, argparse, time, sys
warnings.filterwarnings("ignore")

from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, global_mean_pool, global_max_pool
from sklearn.preprocessing import StandardScaler
import joblib
from finance_risk_config import DEFAULT_MODE, FRED_API_KEY, LOGS_DIR, MODELS_DIR, PLOTS_DIR

# ─────────────────────────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────────────────────────

TICKERS = {
    "JPM":  "BANK",   "BAC":  "BANK",   "GS":   "BANK",
    "WFC":  "BANK",   "C":    "BANK",   "AAPL": "TECH",
    "MSFT": "TECH",   "NVDA": "TECH",   "XOM":  "ENERGY",
    "CVX":  "ENERGY", "JNJ":  "HEALTH", "PFE":  "HEALTH",
    "AMZN": "CONSUMER","WMT": "CONSUMER","SPY":  "INDEX",
}
TICKER_LIST = list(TICKERS.keys())
N_NODES     = len(TICKER_LIST)

# FRED 시리즈 ID
FRED_SERIES = {
    "vix":           "VIXCLS",         # VIX 공포 지수
    "ted_spread":    "TEDRATE",        # TED 스프레드
    "yield_2y":      "DGS2",           # 2년 국채 금리
    "yield_10y":     "DGS10",          # 10년 국채 금리
    "yield_3m":      "DTB3",           # 3개월 T-Bill
    "credit_hy":     "BAMLH0A0HYM2",   # 하이일드 스프레드
    "credit_ig":     "BAMLC0A0CM",     # 투자등급 스프레드
    "m2_level":      "M2SL",           # M2 통화량 레벨
    "real_gdp":      "GDPC1",          # 실질 GDP 레벨
    "unemp":         "UNRATE",         # 실업률
    "cpi":           "CPIAUCSL",       # CPI
    "stress":        "STLFSI4",        # St. Louis Fed stress index
}

PMC_FEATURES = [
    "vix_level", "vix_slope", "equity_return_1m",
    "equity_volatility_realized", "cross_sector_correlation",
    "credit_spread_ig", "credit_spread_hy", "cds_sovereign",
    "libor_ois_spread", "ted_spread", "yield_curve_2s10s",
    "yield_curve_3m10y", "real_gdp_growth_yoy", "unemployment_rate_delta",
    "inflation_cpi", "bank_tier1_ratio", "bank_tier1_delta",
    "interbank_volume_delta", "m2_growth", "loan_deposit_ratio",
    "news_sentiment_entropy", "financial_stress_index",
    "sovereign_debt_gdp", "current_account_balance", "fx_reserve_delta",
]


# ─────────────────────────────────────────────────────────────────
# 1. 데이터 수집 레이어  (실제 API ↔ 시뮬레이션 자동 전환)
# ─────────────────────────────────────────────────────────────────

class DataFetcher:
    """
    실제 모드 : yfinance + FRED API
    시뮬레이션 : 현실적 노이즈가 포함된 합성 데이터
    ──────────────────────────────────────────────────
    실제 사용 예:
        fetcher = DataFetcher(live=True, fred_key="abc123")
        prices, returns = fetcher.get_prices(lookback_days=90)
        macro = fetcher.get_macro()
    """

    def __init__(self, live: bool = False, fred_key: str = ""):
        self.live     = live
        self.fred_key = fred_key
        self._rng     = np.random.default_rng(int(time.time()) % 10000)
        self._sim_state = self._init_sim_state()
        self._warnings: list[str] = []
        self._macro_cache: dict[str, float] | None = None
        self._macro_cache_ts = 0.0
        self._macro_cache_ttl_sec = 300.0

        if live:
            self._check_deps()

    def clear_warnings(self):
        self._warnings = []

    def add_warning(self, message: str):
        if message and message not in self._warnings:
            self._warnings.append(message)

    def consume_warnings(self) -> list[str]:
        warnings = list(self._warnings)
        self._warnings = []
        return warnings

    def _check_deps(self):
        try:
            import yfinance, fredapi
        except ImportError:
            print("[Warning] yfinance / fredapi 미설치. 시뮬레이션 모드로 전환.")
            self.live = False

    @staticmethod
    def _latest_value(series: pd.Series, default: float = 0.0) -> float:
        if series is None or len(series) == 0:
            return default
        return float(series.iloc[-1])

    @staticmethod
    def _yoy_percent(series: pd.Series, periods: int, default: float = 0.0) -> float:
        if series is None or len(series) <= periods:
            return default
        base = float(series.iloc[-periods - 1])
        latest = float(series.iloc[-1])
        if abs(base) < 1e-9:
            return default
        return ((latest / base) - 1.0) * 100.0

    @staticmethod
    def _to_bps(value: float) -> float:
        raw = float(value)
        return raw * 100.0 if abs(raw) < 50 else raw

    def _estimate_stress_index(self, macro: dict) -> float:
        vix_component = np.clip(float(macro.get("vix", 20.0)) / 40.0, 0.0, 2.0)
        hy_component = np.clip(self._to_bps(macro.get("credit_hy", 400.0)) / 1000.0, 0.0, 2.0)
        ted_component = np.clip(float(macro.get("ted_spread", 25.0)) / 100.0, 0.0, 2.0)
        return float(np.mean([vix_component, hy_component, ted_component]))

    def _series_latest_or_fallback(
        self,
        raw_series: dict[str, pd.Series],
        name: str,
        fallback: dict[str, float],
        default: float,
    ) -> float:
        series = raw_series.get(name)
        if series is not None and len(series) > 0:
            return self._latest_value(series, default)
        return float(fallback.get(name, default))

    def _series_yoy_or_fallback(
        self,
        raw_series: dict[str, pd.Series],
        name: str,
        periods: int,
        fallback: dict[str, float],
        default: float,
    ) -> float:
        series = raw_series.get(name)
        if series is not None and len(series) > periods:
            return self._yoy_percent(series, periods=periods, default=default)
        return float(fallback.get(name, default))

    def _normalize_live_macro(
        self,
        raw_series: dict[str, pd.Series],
        fallback: dict[str, float] | None = None,
    ) -> dict:
        fallback_values = fallback or self._sim_macro()
        macro = {
            "vix": self._series_latest_or_fallback(raw_series, "vix", fallback_values, 20.0),
            "ted_spread": self._series_latest_or_fallback(raw_series, "ted_spread", fallback_values, 25.0),
            "yield_2y": self._series_latest_or_fallback(raw_series, "yield_2y", fallback_values, 4.5),
            "yield_10y": self._series_latest_or_fallback(raw_series, "yield_10y", fallback_values, 4.3),
            "yield_3m": self._series_latest_or_fallback(raw_series, "yield_3m", fallback_values, 5.0),
            "credit_hy": self._to_bps(
                self._series_latest_or_fallback(raw_series, "credit_hy", fallback_values, 4.5)
            ),
            "credit_ig": self._to_bps(
                self._series_latest_or_fallback(raw_series, "credit_ig", fallback_values, 1.2)
            ),
            "m2_growth": self._series_yoy_or_fallback(raw_series, "m2_level", 12, fallback_values, 3.0),
            "real_gdp_growth_yoy": self._series_yoy_or_fallback(raw_series, "real_gdp", 4, fallback_values, 2.0),
            "unemp": self._series_latest_or_fallback(raw_series, "unemp", fallback_values, 4.0),
            "cpi": self._series_latest_or_fallback(raw_series, "cpi", fallback_values, 3.0),
            "stress": self._series_latest_or_fallback(raw_series, "stress", fallback_values, np.nan),
        }
        if not np.isfinite(macro["stress"]):
            macro["stress"] = self._estimate_stress_index(macro)
        return macro

    # ── 시뮬레이션 상태 초기화 ────────────────────────────────────
    def _init_sim_state(self) -> dict:
        """현재 시장 상태 (랜덤 초기화)"""
        return {
            "vix":        self._rng.uniform(15, 35),
            "spread_hy":  self._rng.uniform(300, 600),
            "spread_ig":  self._rng.uniform(80,  200),
            "yield_2y":   self._rng.uniform(3.5, 5.2),
            "yield_10y":  self._rng.uniform(3.8, 5.0),
            "yield_3m":   self._rng.uniform(3.5, 5.3),
            "ted":        self._rng.uniform(15,  60),
            "m2_gr":      self._rng.uniform(-2,  6),
            "unemp":      self._rng.uniform(3.5, 5.0),
            "cpi":        self._rng.uniform(2.5, 4.5),
            "stress":     self._rng.uniform(0.2, 0.7),
        }

    def _drift_state(self):
        """매 틱마다 상태를 랜덤 워크로 업데이트"""
        s = self._sim_state
        s["vix"]       = np.clip(s["vix"]       + self._rng.normal(0, 1.2),   10, 80)
        s["spread_hy"] = np.clip(s["spread_hy"] + self._rng.normal(0, 20),   200, 2000)
        s["spread_ig"] = np.clip(s["spread_ig"] + self._rng.normal(0, 5),     50,  500)
        s["yield_2y"]  = np.clip(s["yield_2y"]  + self._rng.normal(0, 0.05),  0,   8)
        s["yield_10y"] = np.clip(s["yield_10y"] + self._rng.normal(0, 0.03),  0,   8)
        s["yield_3m"]  = np.clip(s["yield_3m"]  + self._rng.normal(0, 0.05),  0,   8)
        s["ted"]       = np.clip(s["ted"]        + self._rng.normal(0, 3),    10, 400)
        s["stress"]    = np.clip(s["stress"]     + self._rng.normal(0, 0.03),  0,   1)

    # ── 주가 데이터 ───────────────────────────────────────────────
    def get_prices(self, lookback_days: int = 90) -> tuple:
        """
        Returns:
            prices  : pd.DataFrame (days × tickers)
            returns : pd.DataFrame (일별 수익률)
        """
        if self.live:
            return self._fetch_prices_live(lookback_days)
        return self._sim_prices(lookback_days)

    def _fetch_prices_live(self, lookback_days):
        """실제 yfinance 데이터"""
        import yfinance as yf
        end   = datetime.today()
        start = end - timedelta(days=lookback_days + 10)
        fallback_prices, fallback_returns = self._sim_prices(lookback_days)

        try:
            downloaded = yf.download(
                TICKER_LIST,
                start=start,
                end=end,
                progress=False,
                auto_adjust=False,
            )
        except Exception as exc:
            self.add_warning(
                f"Live price download failed ({exc}); synthetic supplement applied."
            )
            return fallback_prices, fallback_returns

        if isinstance(downloaded.columns, pd.MultiIndex):
            if "Close" in downloaded.columns.get_level_values(0):
                raw = downloaded["Close"]
            else:
                raw = downloaded.xs("Close", axis=1, level=0, drop_level=True)
        else:
            raw = downloaded.get("Close", downloaded)

        if isinstance(raw, pd.Series):
            raw = raw.to_frame()

        raw = raw.reindex(columns=TICKER_LIST)
        raw = raw.apply(pd.to_numeric, errors="coerce")
        raw = raw.dropna(axis=0, how="all").dropna(axis=1, how="all")

        if raw.empty:
            self.add_warning("Live price data was empty; synthetic supplement applied.")
            return fallback_prices, fallback_returns

        raw.index = pd.to_datetime(raw.index).tz_localize(None)
        raw = raw[~raw.index.duplicated(keep="last")].sort_index().ffill()

        missing_tickers = [ticker for ticker in TICKER_LIST if ticker not in raw.columns]
        sparse_tickers = [
            ticker for ticker in raw.columns if raw[ticker].dropna().shape[0] < 30
        ]

        live_prices = raw.reindex(columns=TICKER_LIST)
        live_prices = live_prices.reindex(fallback_prices.index).ffill()

        combined_prices = fallback_prices.copy()
        combined_prices.update(live_prices)
        combined_prices = combined_prices.reindex(columns=TICKER_LIST)

        combined_returns = (
            combined_prices.pct_change()
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )
        if len(combined_returns) > 1:
            combined_returns = combined_returns.iloc[1:]

        if raw.shape[0] < 63 or missing_tickers or sparse_tickers:
            details = []
            if raw.shape[0] < 63:
                details.append(f"{raw.shape[0]} live rows")
            if missing_tickers:
                details.append(f"missing tickers: {', '.join(missing_tickers[:4])}")
            if sparse_tickers:
                details.append(f"sparse tickers: {', '.join(sparse_tickers[:4])}")
            suffix = f" ({'; '.join(details)})" if details else ""
            self.add_warning(
                f"Live data degraded, sanitized fallback applied{suffix}."
            )

        return combined_prices, combined_returns

    def _sim_prices(self, lookback_days: int) -> tuple:
        """합성 가격 (GBM 기반)"""
        self._drift_state()
        s     = self._sim_state
        n     = lookback_days
        dates = pd.date_range(end=datetime.today(), periods=n, freq="B")

        # 변동성은 VIX에서 추정
        annual_vol = s["vix"] / 100
        daily_vol  = annual_vol / np.sqrt(252)

        price_df = {}
        for ticker in TICKER_LIST:
            # 섹터별 베이스 수익률
            sector = TICKERS[ticker]
            base_drift = {"BANK": -0.0002, "TECH": 0.0003,
                          "ENERGY": 0.0001, "HEALTH": 0.0001,
                          "CONSUMER": 0.0002, "INDEX": 0.0001}[sector]
            shocks = self._rng.normal(base_drift, daily_vol, n)
            # 시장 공통 요인 + 개별 요인
            mkt    = self._rng.normal(0, daily_vol * 0.6, n)
            idio   = self._rng.normal(0, daily_vol * 0.4, n)
            r      = shocks * 0.3 + mkt * 0.5 + idio * 0.2
            p      = 100 * np.exp(np.cumsum(r))
            price_df[ticker] = p

        prices  = pd.DataFrame(price_df, index=dates)
        returns = prices.pct_change().dropna()
        return prices, returns

    # ── 거시경제 데이터 ───────────────────────────────────────────
    def get_macro(self) -> dict:
        """
        Returns: dict of macro indicators
        실제 모드: FRED API 호출
        시뮬레이션: _sim_state 기반
        """
        if self.live and self.fred_key and self.fred_key != "YOUR_FRED_API_KEY":
            if (
                self._macro_cache is not None
                and (time.time() - self._macro_cache_ts) < self._macro_cache_ttl_sec
            ):
                return dict(self._macro_cache)
            return self._fetch_macro_live()
        return self._sim_macro()

    def _fetch_macro_live(self) -> dict:
        """실제 FRED API"""
        from fredapi import Fred
        fred  = Fred(api_key=self.fred_key)
        raw_series: dict[str, pd.Series] = {}
        failed_series: list[str] = []
        had_cache = self._macro_cache is not None
        fallback = self._macro_cache or self._sim_macro()
        for name, sid in FRED_SERIES.items():
            last_error = None
            for attempt in range(3):
                try:
                    raw_series[name] = fred.get_series(sid).dropna()
                    last_error = None
                    break
                except Exception as e:
                    last_error = e
                    if attempt < 2:
                        time.sleep(0.6 * (attempt + 1))
            if last_error is not None:
                print(f"  [FRED 오류] {sid}: {last_error}")
                raw_series[name] = pd.Series(dtype=float)
                failed_series.append(sid)

        macro = self._normalize_live_macro(raw_series, fallback=fallback)
        self._macro_cache = dict(macro)
        self._macro_cache_ts = time.time()

        if failed_series:
            source = "cached fallback" if had_cache else "synthetic fallback"
            self.add_warning(
                f"FRED partial failure for {', '.join(failed_series[:3])}; using {source} values."
            )
        return macro

    def _sim_macro(self) -> dict:
        """합성 거시 지표"""
        s = self._sim_state
        return {
            "vix":       s["vix"],
            "ted_spread":s["ted"],
            "yield_2y":  s["yield_2y"],
            "yield_10y": s["yield_10y"],
            "yield_3m":  s["yield_3m"],
            "credit_hy": s["spread_hy"],
            "credit_ig": s["spread_ig"],
            "m2_growth": s["m2_gr"],
            "real_gdp_growth_yoy": 2.0 + s["m2_gr"] * 0.2,
            "unemp":     s["unemp"],
            "cpi":       s["cpi"],
            "stress":    s["stress"],
        }

    # ── 노드 피처 계산 (가격 → 통계) ─────────────────────────────
    def compute_node_features(self,
                               returns: pd.DataFrame,
                               macro: dict) -> np.ndarray:
        """
        N_NODES × 8 노드 피처 행렬 계산
        [return_1m, vol_30d, momentum_3m, volume_zscore,
         skewness, max_drawdown, beta_market, cds_proxy]
        """
        safe_returns = returns.copy()
        if safe_returns.empty:
            safe_returns = pd.DataFrame(0.0, index=range(63), columns=TICKER_LIST)
        else:
            safe_returns = safe_returns.reindex(columns=TICKER_LIST)
            safe_returns = safe_returns.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        feats = []
        mkt   = safe_returns["SPY"] if "SPY" in safe_returns.columns else safe_returns.mean(axis=1)
        beta_denom = float(np.nan_to_num(mkt.var(), nan=1.0, posinf=1.0, neginf=1.0))
        if abs(beta_denom) < 1e-9:
            beta_denom = 1.0

        for ticker in TICKER_LIST:
            r = safe_returns[ticker] if ticker in safe_returns.columns else pd.Series(0.0, index=safe_returns.index)
            beta = float(
                np.nan_to_num(
                    r.cov(mkt) / (beta_denom + 1e-9),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
            )
            cumr = (1 + r).cumprod()
            dd   = float(
                np.nan_to_num(
                    (cumr / cumr.cummax() - 1).min(),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
            )
            cds  = (macro.get("credit_hy", 400) *
                    (1.5 if TICKERS[ticker] == "BANK" else 1.0))

            feats.append([
                float(np.nan_to_num(r.tail(21).sum(), nan=0.0, posinf=0.0, neginf=0.0)),              # return_1m
                float(np.nan_to_num(r.tail(30).std() * np.sqrt(252), nan=0.0, posinf=0.0, neginf=0.0)),# vol_30d
                float(np.nan_to_num(r.tail(63).sum(), nan=0.0, posinf=0.0, neginf=0.0)),              # momentum_3m
                float(np.nan_to_num((r.tail(5).mean() /
                       (r.std() + 1e-9)), nan=0.0, posinf=0.0, neginf=0.0)),             # volume_zscore (proxy)
                float(np.nan_to_num(r.skew(), nan=0.0, posinf=0.0, neginf=0.0)),                       # skewness
                dd,                                    # max_drawdown
                beta,                                  # beta_market
                float(np.nan_to_num(cds, nan=0.0, posinf=0.0, neginf=0.0)),                                   # cds_proxy
            ])

        return np.nan_to_num(np.array(feats, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    # ── PMC 피처 벡터 계산 ────────────────────────────────────────
    def compute_pmc_features(self,
                              returns: pd.DataFrame,
                              macro: dict,
                              corr_matrix: np.ndarray) -> pd.DataFrame:
        """25개 PMC 피처를 한 행으로 반환"""
        safe_returns = returns.copy()
        if safe_returns.empty:
            safe_returns = pd.DataFrame(0.0, index=range(63), columns=TICKER_LIST)
        else:
            safe_returns = safe_returns.reindex(columns=TICKER_LIST)
            safe_returns = safe_returns.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        y2  = macro.get("yield_2y",  4.5)
        y10 = macro.get("yield_10y", 4.3)
        y3m = macro.get("yield_3m",  5.0)
        vix = macro.get("vix",       20.0)
        real_gdp_growth = macro.get(
            "real_gdp_growth_yoy",
            2.0 + macro.get("m2_growth", 3.0) * 0.2,
        )
        stress_index = macro.get("stress", self._estimate_stress_index(macro))

        safe_corr = np.asarray(corr_matrix, dtype=np.float32)
        if safe_corr.shape != (N_NODES, N_NODES):
            safe_corr = np.zeros((N_NODES, N_NODES), dtype=np.float32)
        safe_corr = np.nan_to_num(safe_corr, nan=0.0, posinf=0.0, neginf=0.0)

        upper = safe_corr[np.triu_indices(N_NODES, k=1)]
        cross_corr = float(np.mean(np.abs(upper))) if upper.size else 0.0

        # 안정 기준 대비 VIX 기울기
        vix_slope = (vix - 18) / 18

        row = {
            "vix_level":               vix,
            "vix_slope":               vix_slope,
            "equity_return_1m":        float(safe_returns.tail(21).mean().mean() * 100),
            "equity_volatility_realized": float(safe_returns.tail(30).std().mean() * np.sqrt(252) * 100),
            "cross_sector_correlation": cross_corr,
            "credit_spread_ig":        macro.get("credit_ig",  120.0),
            "credit_spread_hy":        macro.get("credit_hy",  450.0),
            "cds_sovereign":           macro.get("cds_sovereign", 50.0),
            "libor_ois_spread":        macro.get("ted_spread", 25.0) * 0.6,
            "ted_spread":              macro.get("ted_spread", 25.0),
            "yield_curve_2s10s":       y10 - y2,
            "yield_curve_3m10y":       y10 - y3m,
            "real_gdp_growth_yoy":     real_gdp_growth,
            "unemployment_rate_delta": macro.get("unemp", 4.0) - 4.0,
            "inflation_cpi":           macro.get("cpi", 3.0),
            "bank_tier1_ratio":        12.5 - cross_corr * 3,
            "bank_tier1_delta":        -cross_corr * 0.5,
            "interbank_volume_delta":  -macro.get("ted_spread", 25) * 0.1,
            "m2_growth":               macro.get("m2_growth", 3.0),
            "loan_deposit_ratio":      75 + cross_corr * 15,
            "news_sentiment_entropy":  0.8 + vix / 80,
            "financial_stress_index":  stress_index,
            "sovereign_debt_gdp":      95.0,
            "current_account_balance": -2.0,
            "fx_reserve_delta":         1.0,
        }
        return (
            pd.DataFrame([row])[PMC_FEATURES]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .astype(float)
        )


# ─────────────────────────────────────────────────────────────────
# 2. SRR GNN 모델 (srr_gnn_training.py와 동일 구조)
# ─────────────────────────────────────────────────────────────────

class SRRModel(nn.Module):
    def __init__(self, in_ch=8, hidden=64, out_ch=2, dropout=0.35):
        super().__init__()
        self.conv1 = SAGEConv(in_ch, hidden)
        self.conv2 = SAGEConv(hidden, hidden)
        self.conv3 = SAGEConv(hidden, hidden // 2)
        self.bn1   = nn.BatchNorm1d(hidden)
        self.bn2   = nn.BatchNorm1d(hidden)
        self.bn3   = nn.BatchNorm1d(hidden // 2)
        self.drop  = nn.Dropout(dropout)
        pool_dim   = (hidden // 2) * 2
        self.classifier = nn.Sequential(
            nn.Linear(pool_dim, 32), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(32, out_ch))

    def encode(self, x, edge_index):
        x = self.drop(F.relu(self.bn1(self.conv1(x, edge_index))))
        x = self.drop(F.relu(self.bn2(self.conv2(x, edge_index))))
        return F.relu(self.bn3(self.conv3(x, edge_index)))

    def forward(self, x, edge_index, batch=None):
        h = self.encode(x, edge_index)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        g = torch.cat([global_mean_pool(h, batch),
                       global_max_pool(h, batch)], dim=1)
        return self.classifier(g)

    @torch.no_grad()
    def node_risk(self, x, edge_index):
        self.eval()
        h = self.encode(x, edge_index)
        s = h.norm(dim=1).cpu().numpy()
        return (s - s.min()) / (s.max() - s.min() + 1e-8)

# ─────────────────────────────────────────────────────────────────
# 3. 그래프 변환 유틸리티
# ─────────────────────────────────────────────────────────────────

class GraphBuilder:
    def __init__(self, n=N_NODES, corr_thresh=0.45):
        self.n = n
        self.thresh = corr_thresh
        self.scaler = StandardScaler()

    def build(self, node_feats: np.ndarray, corr: np.ndarray):
        """node_feats (N×8), corr (N×N) → (x, edge_index, fragility)"""
        if corr.shape != (self.n, self.n):
            corr = np.zeros((self.n, self.n), dtype=np.float32)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

        # 엣지: 상관계수 > threshold
        edges, weights = [], []
        for i in range(self.n):
            for j in range(i+1, self.n):
                if corr[i, j] > self.thresh:
                    edges += [[i, j], [j, i]]
                    weights += [corr[i, j]] * 2
        if edges:
            ei = torch.tensor(edges, dtype=torch.long).t().contiguous()
        else:
            ei = torch.zeros((2, 0), dtype=torch.long)

        x = torch.tensor(
            self.scaler.fit_transform(node_feats), dtype=torch.float)
        upper = corr[np.triu_indices(self.n, k=1)]
        frag  = float(np.mean(np.abs(upper))) if upper.size else 0.0
        return x, ei, frag


# ─────────────────────────────────────────────────────────────────
# 4. 통합 실시간 파이프라인
# ─────────────────────────────────────────────────────────────────

class RealtimeEWS:
    """
    SRR + PMC 통합 실시간 조기경보 파이프라인

    매 tick마다:
      1. DataFetcher → 가격 + 거시 데이터 수집
      2. SRR GNN    → 그래프 취약성 + 위기 확률
      3. PMC 모델   → 14개 변수 기반 위기 확률
      4. 결합        → 가중 평균 → 4단계 경보
      5. 로그 + 시각화
    """

    def __init__(self,
                 srr_model: SRRModel,
                 pmc_model,
                 fetcher: DataFetcher,
                 srr_weight: float = 0.5,
                 pmc_weight: float = 0.5,
                 alert_threshold: float = 0.60):
        self.srr    = srr_model
        self.pmc    = pmc_model
        self.fetch  = fetcher
        self.gb     = GraphBuilder()
        self.w_srr  = srr_weight
        self.w_pmc  = pmc_weight
        self.thresh = alert_threshold
        self.device = torch.device("cpu")
        self.srr.eval()

        # 이력 로그
        self.log: list[dict] = []

    def _console_text(self, text: str) -> str:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        return text.encode(encoding, errors="replace").decode(encoding, errors="replace")

    # ── 단일 틱 실행 ─────────────────────────────────────────────
    def tick(self, tick_id: int = 0) -> dict:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        warnings = []
        self.fetch.clear_warnings()

        # ── 1. 데이터 수집 ────────────────────────────────────────
        prices, returns = self.fetch.get_prices(lookback_days=90)
        macro           = self.fetch.get_macro()
        warnings.extend(self.fetch.consume_warnings())

        # 상관행렬
        corr = returns.corr().fillna(0).values.astype(np.float32)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        if corr.shape != (N_NODES, N_NODES):
            corr = np.zeros((N_NODES, N_NODES), dtype=np.float32)

        # ── 2. SRR 실행 ───────────────────────────────────────────
        node_feats = self.fetch.compute_node_features(returns, macro)
        node_feats = np.nan_to_num(node_feats, nan=0.0, posinf=0.0, neginf=0.0)
        if node_feats.shape != (N_NODES, 8):
            raise ValueError("insufficient live data after sanitization: invalid node feature shape")
        x, ei, frag = self.gb.build(node_feats, corr)
        x  = x.to(self.device)
        ei = ei.to(self.device)

        with torch.no_grad():
            logits   = self.srr(x, ei)
            srr_prob = logits.softmax(-1)[0, 1].item()

        node_scores = self.srr.node_risk(x, ei)
        top3_nodes  = np.argsort(-node_scores)[:3]

        # ── 3. PMC 실행 ───────────────────────────────────────────
        pmc_feat = self.fetch.compute_pmc_features(returns, macro, corr)
        pmc_feat = pmc_feat.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        if pmc_feat.shape != (1, len(PMC_FEATURES)):
            raise ValueError("insufficient live data after sanitization: invalid PMC feature shape")
        pmc_prob = self.pmc.predict_proba(pmc_feat)[0, 1]
        pmc_expl = self.pmc.explain(pmc_feat)

        # ── 4. 통합 결합 ──────────────────────────────────────────
        combined = self.w_srr * srr_prob + self.w_pmc * pmc_prob

        level = ("🟢 NORMAL"   if combined < 0.25 else
                 "🟡 CAUTION"  if combined < 0.50 else
                 "🟠 WARNING"  if combined < 0.75 else
                 "🔴 CRISIS")

        result = {
            "tick":        tick_id,
            "timestamp":   ts,
            "combined":    round(combined, 4),
            "srr_prob":    round(srr_prob, 4),
            "pmc_prob":    float(pmc_prob),
            "fragility":   round(frag, 4),
            "level":       level,
            "top3_nodes":  [(TICKER_LIST[i], round(float(node_scores[i]), 3))
                            for i in top3_nodes],
            "top3_signals":[(row["feature"], round(float(row["avg_shap"]), 4))
                            for _, row in pmc_expl.head(3).iterrows()],
            "macro": {
                "vix":          round(macro.get("vix", 0), 2),
                "yield_curve":  round(macro.get("yield_10y", 0) -
                                      macro.get("yield_2y", 0), 3),
                "hy_spread":    round(macro.get("credit_hy", 0), 1),
                "stress_idx":   round(macro.get("stress", 0), 4),
            },
            "warnings": warnings,
        }
        self.log.append(result)
        self._print_tick(result)
        return result

    # ── 출력 포맷 ────────────────────────────────────────────────
    def _print_tick(self, r: dict):
        border = "=" * 64
        level_colors = {
            "🟢 NORMAL":  "\033[92m",
            "🟡 CAUTION": "\033[93m",
            "🟠 WARNING": "\033[33m",
            "🔴 CRISIS":  "\033[91m",
        }
        lc = level_colors.get(r["level"], "")
        rs = "\033[0m"

        print(self._console_text(f"\n{border}"))
        print(self._console_text(
            f"  {lc}[SYSTEMIC RISK EWS]  Tick #{r['tick']:03d}  "
            f"|  {r['timestamp']}{rs}"
        ))
        print(self._console_text(f"  {'-'*62}"))
        print(self._console_text(f"  통합 리스크:  {lc}{r['combined']:.4f}  {r['level']}{rs}"))
        print(self._console_text(
            f"  SRR (GNN):   {r['srr_prob']:.4f}  취약성={r['fragility']:.4f}"
        ))
        print(self._console_text(f"  PMC (선형):  {r['pmc_prob']:.4f}"))
        print(self._console_text(f"  {'-'*62}"))
        print(self._console_text("  거시지표:"))
        m = r["macro"]
        print(self._console_text(
            f"    VIX={m['vix']:.1f}  "
            f"수익률곡선={m['yield_curve']:+.3f}  "
            f"HY스프레드={m['hy_spread']:.0f}bps  "
            f"스트레스={m['stress_idx']:.3f}"
        ))
        print(self._console_text(f"  {'-'*62}"))
        print(self._console_text("  고위험 노드 Top-3:"))
        for tk, sc in r["top3_nodes"]:
            sector = TICKERS.get(tk, "?")
            print(self._console_text(
                f"    [{tk:5s} | {sector:8s}]  리스크 기여도: {sc:.3f}"
            ))
        print(self._console_text("  PMC 핵심 신호:"))
        for feat, shap in r["top3_signals"]:
            print(self._console_text(f"    * {feat[:38]:38s}  SHAP={shap:.4f}"))
        print(self._console_text(border))

    # ── 연속 실행 루프 ────────────────────────────────────────────
    def run(self, n_ticks: int = 10, interval_sec: float = 3.0):
        """
        n_ticks 횟수 동안 interval_sec 간격으로 반복 실행
        실제 운영: interval_sec = 60 (1분) 또는 3600 (1시간)
        """
        print("═"*64)
        print("  🚀 실시간 EWS 파이프라인 시작")
        print(f"  모드: {'LIVE (실제 API)' if self.fetch.live else '시뮬레이션'}")
        print(f"  실행 횟수: {n_ticks}  |  간격: {interval_sec}초")
        print("═"*64)

        for i in range(n_ticks):
            self.tick(tick_id=i + 1)
            if i < n_ticks - 1:
                time.sleep(interval_sec)

        # 최종 요약
        self._summary()

    # ── 실행 요약 ────────────────────────────────────────────────
    def _summary(self):
        if not self.log:
            return
        combined_hist = [r["combined"] for r in self.log]
        frag_hist     = [r["fragility"] for r in self.log]
        levels        = [r["level"] for r in self.log]

        print("\n" + "═"*64)
        print("  📋 실행 요약")
        print("═"*64)
        print(f"  총 틱수:         {len(self.log)}")
        print(f"  평균 통합 리스크: {np.mean(combined_hist):.4f}")
        print(f"  최고 통합 리스크: {np.max(combined_hist):.4f}  "
              f"(Tick #{np.argmax(combined_hist)+1})")
        print(f"  평균 취약성 지수: {np.mean(frag_hist):.4f}")
        print(f"\n  경보 레벨 분포:")
        for lv in ["🟢 NORMAL","🟡 CAUTION","🟠 WARNING","🔴 CRISIS"]:
            cnt = levels.count(lv)
            bar = "█" * cnt
            print(f"    {lv:14s}  {bar:<20s} {cnt:3d}회")
        print("═"*64)

        # 시각화 저장
        self._plot_history()

    # ── 이력 시각화 ──────────────────────────────────────────────
    def _plot_history(self):
        if len(self.log) < 2:
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 8),
                                  facecolor="#050c12")

        def ax_style(ax, title):
            ax.set_facecolor("#0a1520")
            ax.set_title(title, color="#00e5ff", fontsize=9,
                         fontfamily="monospace", pad=7)
            for sp in ax.spines.values():
                sp.set_edgecolor("#122030")
            ax.tick_params(colors="#5a7a8a", labelsize=8)
            ax.grid(True, color="#122030", alpha=0.5, lw=0.5)

        ticks = [r["tick"] for r in self.log]

        # ── 통합 리스크 시계열 ────────────────────────────────────
        ax = axes[0, 0]
        combined = [r["combined"] for r in self.log]
        srr_p    = [r["srr_prob"] for r in self.log]
        pmc_p    = [r["pmc_prob"] for r in self.log]
        ax.fill_between(ticks, combined, alpha=0.15, color="#00e5ff")
        ax.plot(ticks, combined, color="#00e5ff", lw=2,  label="통합 리스크")
        ax.plot(ticks, srr_p,    color="#ff3d5a", lw=1.5,label="SRR")
        ax.plot(ticks, pmc_p,    color="#b388ff", lw=1.5,label="PMC")
        ax.axhline(0.75, color="#ff3d5a", ls="--", lw=1, alpha=0.6)
        ax.axhline(0.50, color="#ffb300", ls="--", lw=1, alpha=0.6)
        ax.axhline(0.25, color="#00e676", ls="--", lw=1, alpha=0.6)
        ax.set_ylim(0, 1)
        ax.legend(facecolor="#0a1520", edgecolor="#122030",
                  labelcolor="white", fontsize=8)
        ax_style(ax, "통합 리스크 시계열")

        # ── 취약성 지수 ───────────────────────────────────────────
        ax = axes[0, 1]
        frag = [r["fragility"] for r in self.log]
        ax.fill_between(ticks, frag, alpha=0.15, color="#ffb300")
        ax.plot(ticks, frag, color="#ffb300", lw=2)
        ax.axhline(0.55, color="white", ls="--", lw=1, alpha=0.5,
                   label="임계값 0.55")
        ax.set_ylim(0, 1)
        ax.legend(facecolor="#0a1520", edgecolor="#122030",
                  labelcolor="white", fontsize=8)
        ax_style(ax, "SRR 취약성 지수 (Fragility)")

        # ── 거시 지표 ─────────────────────────────────────────────
        ax = axes[1, 0]
        vix_h  = [r["macro"]["vix"] for r in self.log]
        yc_h   = [r["macro"]["yield_curve"] for r in self.log]
        ax2    = ax.twinx()
        ax.plot(ticks, vix_h, color="#ff3d5a", lw=1.5, label="VIX (좌)")
        ax2.plot(ticks, yc_h, color="#00e676", lw=1.5,
                 label="수익률 곡선 (우)", ls="--")
        ax2.axhline(0, color="white", lw=0.5, alpha=0.3)
        ax.set_ylabel("VIX", color="#5a7a8a", fontsize=8)
        ax2.set_ylabel("2s10s 금리차", color="#5a7a8a", fontsize=8)
        ax2.tick_params(colors="#5a7a8a", labelsize=8)
        for sp in ax2.spines.values():
            sp.set_edgecolor("#122030")
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1+lines2, labels1+labels2,
                  facecolor="#0a1520", edgecolor="#122030",
                  labelcolor="white", fontsize=8)
        ax_style(ax, "VIX & 수익률 곡선")

        # ── 경보 레벨 히스토그램 ──────────────────────────────────
        ax = axes[1, 1]
        lv_order  = ["🟢 NORMAL","🟡 CAUTION","🟠 WARNING","🔴 CRISIS"]
        lv_colors = ["#00e676",  "#ffb300",   "#ff8c00",   "#ff3d5a"]
        levels    = [r["level"] for r in self.log]
        counts    = [levels.count(lv) for lv in lv_order]
        bars = ax.bar([lv.split(" ")[1] for lv in lv_order],
                      counts, color=lv_colors, alpha=0.85, width=0.6)
        for bar, cnt in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width()/2, cnt + 0.05,
                    str(cnt), ha="center", fontsize=10,
                    color="white", fontfamily="monospace")
        ax_style(ax, "경보 레벨 분포")

        plt.suptitle(f"SRR + PMC 실시간 EWS  |  총 {len(self.log)}회 실행",
                     color="#00e5ff", fontsize=12,
                     fontfamily="monospace", y=1.01)
        plt.tight_layout()
        out = PLOTS_DIR / "realtime_history.png"
        plt.savefig(out, dpi=150, bbox_inches="tight",
                    facecolor="#050c12")
        plt.close()
        print(f"\n[Plot] 이력 시각화 저장 → {out}")


# ─────────────────────────────────────────────────────────────────
# 5. 모델 로더 (학습된 체크포인트 or 신규 초기화)
# ─────────────────────────────────────────────────────────────────

def load_srr(path: str = None) -> SRRModel:
    model = SRRModel(in_ch=8, hidden=64, out_ch=2, dropout=0.35)
    if path and Path(path).exists():
        ckpt = torch.load(path, map_location="cpu")
        state = ckpt.get("model_state", ckpt)
        model.load_state_dict(state)
        print(f"[SRR] 체크포인트 로드 → {path}")
    else:
        print("[SRR] 저장된 모델 없음 → 랜덤 초기화 (시연용)")
    model.eval()
    return model


def load_pmc(path: str = None):
    if path and Path(path).exists():
        try:
            # PMCCrisisModel 클래스를 학습 모듈에서 임포트
            sys.path.insert(0, str(Path(__file__).parent))
            import pmc_crisis_training as _pmc_mod
            # joblib 언피클 시 클래스 참조 가능하도록 모듈 등록
            import importlib
            sys.modules["__main__"].PMCCrisisModel = _pmc_mod.PMCCrisisModel
            pmc = joblib.load(path)
            print(f"[PMC] 체크포인트 로드 → {path}")
            return pmc
        except Exception as e:
            print(f"[PMC] 로드 실패 ({e}) → 더미 모델 사용")
    else:
        print("[PMC] 저장된 모델 없음 → 더미 모델 사용 (시연용)")
    return _DummyPMC()


class _DummyPMC:
    """PMC 미학습 시 사용할 더미 (랜덤 확률 반환)"""
    rng = np.random.default_rng(42)

    def predict_proba(self, X):
        p = float(self.rng.uniform(0.3, 0.8))
        return np.array([[1 - p, p]])

    def explain(self, X):
        feats = PMC_FEATURES[:5]
        shaps = self.rng.uniform(0.05, 0.35, 5)
        return pd.DataFrame({"feature": feats, "avg_shap": shaps})


# ─────────────────────────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="SRR + PMC 실시간 조기경보 파이프라인")
    parser.add_argument("--live",     action="store_true",
                        help="실제 yfinance + FRED API 사용")
    parser.add_argument("--fred_key", type=str,
                        default=FRED_API_KEY,
                        help="FRED API 키")
    parser.add_argument("--ticks",    type=int, default=8,
                        help="실행 횟수 (기본: 8)")
    parser.add_argument("--interval", type=float, default=1.5,
                        help="틱 간격 초 (기본: 1.5)")
    parser.add_argument("--srr_ckpt", type=str,
                        default=str(MODELS_DIR / "srr_model_final.pt"))
    parser.add_argument("--pmc_ckpt", type=str,
                        default=str(MODELS_DIR / "pmc_model.joblib"))
    args = parser.parse_args()

    # 모델 로드
    srr_model = load_srr(args.srr_ckpt)
    pmc_model = load_pmc(args.pmc_ckpt)

    # 데이터 수집기
    fetcher = DataFetcher(
        live     = args.live,
        fred_key = args.fred_key,
    )

    # 파이프라인 실행
    ews = RealtimeEWS(
        srr_model = srr_model,
        pmc_model = pmc_model,
        fetcher   = fetcher,
        srr_weight= 0.5,
        pmc_weight= 0.5,
    )
    ews.run(n_ticks=args.ticks, interval_sec=args.interval)

    # 최종 로그 저장
    log_df = pd.DataFrame([
        {"tick": r["tick"], "ts": r["timestamp"],
         "combined": r["combined"], "srr": r["srr_prob"],
         "pmc": r["pmc_prob"], "frag": r["fragility"],
         "level": r["level"], "vix": r["macro"]["vix"]}
        for r in ews.log
    ])
    log_path = LOGS_DIR / "ews_log.csv"
    log_df.to_csv(log_path, index=False)
    print(f"[Log] CSV 저장 → {log_path}")


if __name__ == "__main__":
    main()
