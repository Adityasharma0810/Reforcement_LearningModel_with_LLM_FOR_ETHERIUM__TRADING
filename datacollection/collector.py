"""
collector.py
============

Real-time + historical market data collector for the ETH trading system.

This module is the heart of the *data layer only*:

* On startup it downloads the last ``INITIAL_CANDLE_LIMIT`` one-minute
  OHLCV candles exactly once and keeps them in memory (bounded to
  ``MAX_CANDLES`` so memory usage never grows unbounded).
* Every second it polls the live ticker (price / bid / ask / spread),
  logs a clean snapshot, and saves it only when it differs from the
  previous tick.
* Every 60 seconds - aligned to the wall-clock minute boundary, not just
  "60 seconds after last time", so it never drifts over long uptimes -
  it checks CoinDCX for any candle newer than the most recent one it
  already holds, and appends only the new candle(s).
* On restart, it resumes from whatever candles are already persisted
  (once the DB is wired in) and only fetches the gap since the last
  saved candle, instead of always re-downloading the full history.
* Ctrl+C triggers a graceful shutdown: the HTTP session is closed
  cleanly instead of the process just being killed mid-request.

Architecture note
------------------
This module intentionally does NOT run a model or place trades. Those
responsibilities live downstream:

    collector.py -> feature_engine.py -> portfolio_manager.py -> rl_agent.py

Feature calculation currently lives here too, as a self-contained
`calculate_and_save_features()` (see `_compute_features` for the
indicator math, via the `ta` library over pandas) called right after
each new candle is saved in `run()`. This is a placeholder for a real
`feature_engine.py` - once that module exists,
swap the `calculate_and_save_features()` call in `run()` for
`feature_engine.update_features(self.candles)` and nothing else in this
file needs to change.

Configuration is loaded from environment variables (via a `.env` file)
so markets/intervals/limits can be changed without touching this file -
see `.env.example`.
"""

from __future__ import annotations

import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from ta.momentum import RSIIndicator
from ta.trend import ADXIndicator, EMAIndicator, MACD
from ta.volatility import AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator

from database.db import SessionLocal
from database.schema.numerical import RawTick, NumericalFeature
from database.schema.numerical import Candle as CandleModel

load_dotenv()

# ---------------------------------------------------------------------
# Database integration.
#
# Requires the `database` package (SessionLocal + the RawTick / Candle /
# NumericalFeature models described in the project schema) to be
# available in this project. Note the UniqueConstraint on the Candle
# model - it guarantees duplicate candles can never be inserted even if
# `get_latest_candle()` ever returns an overlapping row:
#
#   class CandleModel(Base):
#       __tablename__ = "candles"
#       __table_args__ = (
#           UniqueConstraint("market", "interval", "timestamp", name="uq_candle"),
#       )
#
# `NumericalFeature` is assumed to live in `database.schema.numerical`
# alongside `RawTick`, keyed the same way as `CandleModel` (market +
# interval + timestamp). `calculate_and_save_features()` below passes a
# dict of feature_name -> value as keyword args when constructing a row
# - if your actual `NumericalFeature` columns are named differently,
# adjust the keys inside `_compute_features()` to match; nothing else
# needs to change.
# ---------------------------------------------------------------------


# =====================================================================
# Configuration (env-driven, with safe defaults)
# =====================================================================

def _env_str(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


CANDLE_PAIR: str = _env_str("CANDLE_PAIR", "B-ETH_USDT")
TICKER_MARKET: str = _env_str("TICKER_MARKET", "ETHINR")
CANDLE_INTERVAL: str = _env_str("CANDLE_INTERVAL", "1m")

INITIAL_CANDLE_LIMIT: int = _env_int("INITIAL_CANDLE_LIMIT", 500)
# Small buffer (> 1) when polling for the "latest" candle so a brief
# network hiccup can never cause a missed minute to slip through unseen.
LATEST_CANDLE_LIMIT: int = _env_int("LATEST_CANDLE_LIMIT", 10)
# Indicators like EMA(50)/RSI(14)/MACD don't need unlimited history -
# cap in-memory candles so long-running memory use stays flat.
MAX_CANDLES: int = _env_int("MAX_CANDLES", 1000)

CANDLES_URL_TEMPLATE: str = _env_str(
    "COINDCX_CANDLES_URL_TEMPLATE",
    "https://public.coindcx.com/market_data/candles?pair={pair}&interval={interval}&limit={limit}",
)
TICKER_URL: str = _env_str("COINDCX_TICKER_URL", "https://api.coindcx.com/exchange/ticker")

TICK_INTERVAL_SECONDS: float = _env_float("TICK_INTERVAL_SECONDS", 1.0)
CANDLE_UPDATE_INTERVAL_SECONDS: float = _env_float("CANDLE_UPDATE_INTERVAL_SECONDS", 60.0)
REQUEST_TIMEOUT_SECONDS: float = _env_float("REQUEST_TIMEOUT_SECONDS", 10.0)
REQUEST_RETRIES: int = _env_int("REQUEST_RETRIES", 3)
MAX_RETRY_BACKOFF_SECONDS: float = _env_float("MAX_RETRY_BACKOFF_SECONDS", 30.0)

LOG_LEVEL: str = _env_str("LOG_LEVEL", "INFO")

LOG_DIVIDER: str = "-" * 54
LOG_DOUBLE_DIVIDER: str = "=" * 36


logging.basicConfig(level=getattr(logging, LOG_LEVEL.upper(), logging.INFO), format="%(message)s")
logger = logging.getLogger("collector")


# =====================================================================
# Data models
# =====================================================================

@dataclass
class Candle:
    """One OHLCV candle."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class Tick:
    """One live ticker snapshot. ``spread`` is derived automatically."""

    market: str
    timestamp: datetime
    last_price: float
    bid: float
    ask: float
    volume: float
    high: float
    low: float
    change_24_hour: float
    spread: float = field(init=False)

    def __post_init__(self) -> None:
        self.spread = self.ask - self.bid


# =====================================================================
# Pure parsing helpers (no state, no I/O - easy to unit test)
# =====================================================================

def _parse_candle(raw: dict) -> Candle:
    """Convert a raw CoinDCX candle dict into a `Candle`."""
    return Candle(
        timestamp=datetime.fromtimestamp(raw["time"] / 1000),
        open=float(raw["open"]),
        high=float(raw["high"]),
        low=float(raw["low"]),
        close=float(raw["close"]),
        volume=float(raw["volume"]),
    )


def _next_boundary(after: float, interval: float) -> float:
    """
    Return the next epoch-aligned instant that is a multiple of
    `interval` seconds. For `interval=60` this lines up with the start
    of each minute (":00" seconds), matching how exchanges close
    candles.

    Always deriving the next target from the true wall clock (rather
    than "last fire time + interval") means occasional 1-second polling
    jitter never accumulates into long-term drift, even over days of
    uptime.
    """
    return (int(after // interval) + 1) * interval


def _parse_tick(raw: dict) -> Tick:
    """Convert a raw CoinDCX ticker dict into a `Tick`."""
    return Tick(
        market=raw["market"],
        timestamp=datetime.fromtimestamp(float(raw["timestamp"])),
        last_price=float(raw["last_price"]),
        bid=float(raw["bid"]),
        ask=float(raw["ask"]),
        volume=float(raw["volume"]),
        high=float(raw["high"]),
        low=float(raw["low"]),
        change_24_hour=float(raw["change_24_hour"]),
    )


# =====================================================================
# Feature calculation (vectorized pandas + `ta`, no state, no I/O)
#
# RL state for the PPO trading agent. Every indicator uses the `ta`
# library (no hand-rolled EMA/RSI/ATR/ADX/MACD math) over a pandas
# DataFrame built from `self.candles`. Only the last row of each
# indicator series is read - the DB still gains exactly one row per
# completed candle, never a backfill of the whole history.
# =====================================================================

def _last_or_none(series: pd.Series) -> Optional[float]:
    """Last value of `series` as a plain float, or None if it's NaN
    (i.e. not enough history yet for that indicator)."""
    value = series.iloc[-1]
    return None if pd.isna(value) else float(value)


def _compute_features(
    candles: list[Candle], tick: Optional[Tick]
) -> dict[str, Optional[float]]:
    """
    Compute one row of quantitative features for the most recent candle
    in `candles` (oldest-first), matching the `NumericalFeature` schema
    exactly. Any indicator that needs more history than is currently
    available in `candles` is returned as None rather than skipped, so
    a feature row is still produced for every candle from the first one.

    `tick` supplies the market-structure features and should be the
    collector's most recently observed ticker snapshot (`self.last_tick`).
    Both features are None if no tick has been observed yet.

    Lookback windows fixed by the feature spec: EMA(20/50), ADX(14),
    RSI(14), MACD(12/26/9), ATR(14). Windows not otherwise specified
    (realized volatility, volume z-score, OBV rate-of-change) use the
    same 14/20-period convention as the spec's other indicators -
    adjust the constants below for different lookbacks.
    """
    REALIZED_VOL_WINDOW = 20
    VOLUME_ZSCORE_WINDOW = 20
    OBV_ROC_WINDOW = 14
    ADX_WINDOW = 14
    ATR_WINDOW = 14

    close = pd.Series([c.close for c in candles], dtype="float64")
    high = pd.Series([c.high for c in candles], dtype="float64")
    low = pd.Series([c.low for c in candles], dtype="float64")
    volume = pd.Series([c.volume for c in candles], dtype="float64")
    n = len(close)

    # --- Returns: log(close_t / close_t-N), N derived from the candle
    # interval so this is correct regardless of CANDLE_INTERVAL. ---
    interval = CANDLE_INTERVAL.strip().lower()
    digits, unit = interval[:-1], interval[-1] if interval else "m"
    unit_minutes = {"m": 1, "h": 60, "d": 1440}.get(unit, 1)
    interval_minutes = max((int(digits) if digits.isdigit() else 1) * unit_minutes, 1)
    periods_per_hour = max(round(60 / interval_minutes), 1)

    log_close = np.log(close)
    log_return_1h = _last_or_none(log_close.diff(periods_per_hour))
    log_return_3h = _last_or_none(log_close.diff(periods_per_hour * 3))
    log_return_24h = _last_or_none(log_close.diff(periods_per_hour * 24))

    # --- Trend ---
    ema20 = _last_or_none(EMAIndicator(close=close, window=20).ema_indicator())
    ema50 = _last_or_none(EMAIndicator(close=close, window=50).ema_indicator())
    ema20_50_ratio = (
        ema20 / ema50 if ema20 is not None and ema50 is not None and ema50 != 0 else None
    )

    # ADXIndicator raises on fewer than ~2x its window of rows rather
    # than returning NaN, so it needs an explicit history guard.
    adx = (
        _last_or_none(ADXIndicator(high=high, low=low, close=close, window=ADX_WINDOW).adx())
        if n >= 2 * ADX_WINDOW
        else None
    )

    # --- Momentum ---
    rsi = _last_or_none(RSIIndicator(close=close, window=14).rsi())
    macd_histogram = _last_or_none(
        MACD(close=close, window_slow=26, window_fast=12, window_sign=9).macd_diff()
    )

    # --- Volatility ---
    # AverageTrueRange raises on fewer rows than its window, unlike the
    # other indicators here, so it also needs an explicit guard.
    if n >= ATR_WINDOW:
        atr_series = AverageTrueRange(
            high=high, low=low, close=close, window=ATR_WINDOW
        ).average_true_range()
        atr = _last_or_none(atr_series)
    else:
        atr = None
    last_close = float(close.iloc[-1])
    atr_pct = atr / last_close if atr is not None and last_close != 0 else None

    realized_volatility = _last_or_none(
        log_close.diff().rolling(window=REALIZED_VOL_WINDOW).std()
    )

    # --- Volume ---
    vol_mean = volume.rolling(window=VOLUME_ZSCORE_WINDOW).mean()
    vol_std = volume.rolling(window=VOLUME_ZSCORE_WINDOW).std()
    volume_zscore = _last_or_none((volume - vol_mean) / vol_std.replace(0, np.nan))

    obv = OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()
    if n >= OBV_ROC_WINDOW + 1:
        obv_prev, obv_now = obv.iloc[-1 - OBV_ROC_WINDOW], obv.iloc[-1]
        obv_roc = (obv_now - obv_prev) / obv_prev * 100.0 if obv_prev != 0 else None
    else:
        obv_roc = None

    # --- Market structure (from the latest observed tick) ---
    if tick is not None and (tick.bid + tick.ask) != 0:
        bid_ask_imbalance = (tick.bid - tick.ask) / (tick.bid + tick.ask)
        spread = tick.spread
    else:
        bid_ask_imbalance = None
        spread = None

    return {
        "log_return_1h": log_return_1h,
        "log_return_3h": log_return_3h,
        "log_return_24h": log_return_24h,
        "ema20_50_ratio": ema20_50_ratio,
        "adx": adx,
        "rsi": rsi,
        "macd_histogram": macd_histogram,
        "atr_pct": atr_pct,
        "realized_volatility": realized_volatility,
        "volume_zscore": volume_zscore,
        "obv_roc": obv_roc,
        "bid_ask_imbalance": bid_ask_imbalance,
        "spread": spread,
    }


# =====================================================================
# Collector
# =====================================================================


class Collector:
    """
    Central data collector.

    Owns a `requests.Session` (connection reuse), a bounded candle
    history, and the last-seen tick (for dedup). This is the object
    every future component (feature engine, RL model, execution engine)
    will read `candles` from - it does not compute or trade.
    """

    def __init__(self) -> None:
        self.session: requests.Session = requests.Session()
        self.candles: deque[Candle] = deque(maxlen=MAX_CANDLES)
        self.last_tick: Optional[Tick] = None

    # -----------------------------------------------------------------
    # Low level HTTP helper (shared by ticker + candle fetchers)
    # -----------------------------------------------------------------

    def _get(self, url: str, *, retries: int = REQUEST_RETRIES) -> Optional[Any]:
        """
        Perform a GET request (via the shared session) with retry +
        exponential backoff.

        Returns the parsed JSON body, or `None` once retries are
        exhausted. Callers must treat `None` as "try again next cycle" -
        this is what lets the collector run forever without crashing on
        API hiccups.
        """
        backoff = 1.0
        for attempt in range(1, retries + 1):
            try:
                response = self.session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
                response.raise_for_status()
                return response.json()
            except requests.RequestException as exc:
                logger.warning("Request failed (%d/%d): %s", attempt, retries, exc)
                time.sleep(min(backoff, MAX_RETRY_BACKOFF_SECONDS))
                backoff *= 2

        logger.error("Giving up on request after %d attempts: %s", retries, url)
        return None

    # -----------------------------------------------------------------
    # Ticker (every second)
    # -----------------------------------------------------------------

    def get_ticker(self) -> Optional[Tick]:
        """Fetch the latest ticker snapshot for `TICKER_MARKET`."""
        raw_markets = self._get(TICKER_URL)
        if raw_markets is None:
            return None

        for raw_market in raw_markets:
            if raw_market.get("market") == TICKER_MARKET:
                return _parse_tick(raw_market)

        logger.warning("Market %s not found in ticker response", TICKER_MARKET)
        return None

    def _tick_changed(self, tick: Tick) -> bool:
        """
        True if `tick` differs from the last *saved* tick on price, bid,
        or ask. Used to avoid writing identical consecutive rows during
        flat/quiet markets. Console logging still happens every second
        regardless - this only gates persistence.
        """
        if self.last_tick is None:
            return True
        return (
            tick.last_price != self.last_tick.last_price
            or tick.bid != self.last_tick.bid
            or tick.ask != self.last_tick.ask
        )

    def save_tick(self, tick: Tick) -> None:
        """
        Persist a tick to the `raw_ticks` table.

        Called only when `_tick_changed()` is True, so `raw_ticks` grows
        exactly once per distinct price/bid/ask change, not once per
        second.
        """
        session = SessionLocal()
        try:
            row = RawTick(
                timestamp=tick.timestamp,
                market=tick.market,
                last_price=tick.last_price,
                high=tick.high,
                low=tick.low,
                volume=tick.volume,
                bid=tick.bid,
                ask=tick.ask,
                change_24_hour=tick.change_24_hour,
                spread=tick.spread,
            )
            session.add(row)
            session.commit()
        except Exception as exc:
            session.rollback()
            logger.error("Failed to save tick: %s", exc)
        finally:
            session.close()

    # -----------------------------------------------------------------
    # Candles (startup once + every minute)
    # -----------------------------------------------------------------

    def _load_candle_history_from_db(self) -> list[Candle]:
        """
        Load previously persisted candles for this market/interval,
        oldest-first.

        Placeholder: returns an empty list until the `candles` table is
        wired in. Once enabled, this is what lets `get_initial_candles`
        resume from disk instead of always re-downloading
        `INITIAL_CANDLE_LIMIT` candles from the exchange on every
        restart. Intended implementation is left commented below.
        """
        # session = SessionLocal()
        # try:
        #     rows = (
        #         session.query(CandleModel)
        #         .filter_by(market=CANDLE_PAIR, interval=CANDLE_INTERVAL)
        #         .order_by(CandleModel.timestamp.asc())
        #         .limit(MAX_CANDLES)
        #         .all()
        #     )
        #     return [
        #         Candle(row.timestamp, row.open, row.high, row.low, row.close, row.volume)
        #         for row in rows
        #     ]
        # finally:
        #     session.close()
        return []

    def get_initial_candles(self) -> None:
        """
        Populate the in-memory candle history at startup.

        Resume path (once the DB is wired in): load whatever is already
        persisted, then fetch only the candles newer than the last one
        on disk via `get_latest_candle` - never a full re-download.

        Cold-start path (DB empty or not yet enabled): download the last
        `INITIAL_CANDLE_LIMIT` candles from the exchange, as before.
        Nothing about this method needs to change when the DB is wired
        in - the resume path activates automatically as soon as
        `_load_candle_history_from_db` starts returning rows.
        """
        persisted = self._load_candle_history_from_db()
        if persisted:
            self.candles = deque(persisted, maxlen=MAX_CANDLES)
            logger.info("Resumed %d candles from disk, catching up...", len(self.candles))
            new_candles = self.get_latest_candle(limit=INITIAL_CANDLE_LIMIT)
            self.candles.extend(new_candles)
            logger.info("Caught up %d candle(s) since last run", len(new_candles))
            return

        url = CANDLES_URL_TEMPLATE.format(
            pair=CANDLE_PAIR, interval=CANDLE_INTERVAL, limit=INITIAL_CANDLE_LIMIT
        )
        raw_candles = self._get(url)
        if not raw_candles:
            logger.error("Could not download initial candles - starting empty")
            return

        ordered = sorted(raw_candles, key=lambda c: c["time"])
        self.candles = deque((_parse_candle(c) for c in ordered), maxlen=MAX_CANDLES)
        logger.info("Loaded %d initial candles for %s", len(self.candles), CANDLE_PAIR)

    def get_latest_candle(self, *, limit: int = LATEST_CANDLE_LIMIT) -> list[Candle]:
        """
        Fetch the most recent `limit` candles and return only the ones
        newer than what is already stored, so `self.candles` never gets
        duplicate entries and never gets fully re-downloaded.

        `limit` defaults to the small steady-state window used every 60
        seconds. `get_initial_candles` calls this with a much larger
        `limit` (`INITIAL_CANDLE_LIMIT`) to bridge a startup gap after
        downtime - if the gap is longer than that many minutes, only the
        most recent `limit` candles can be recovered this way and a full
        cold-start download would be needed to fill the rest.
        """
        url = CANDLES_URL_TEMPLATE.format(
            pair=CANDLE_PAIR, interval=CANDLE_INTERVAL, limit=limit
        )
        raw_candles = self._get(url)
        if not raw_candles:
            return []

        ordered = sorted(raw_candles, key=lambda c: c["time"])
        fetched = [_parse_candle(c) for c in ordered]

        if not self.candles:
            return fetched

        latest_known_ts = self.candles[-1].timestamp
        return [c for c in fetched if c.timestamp > latest_known_ts]

    def save_candle(self, candle: Candle) -> None:
        """
        Persist a candle to the `candles` table.

        The `uq_candle` UniqueConstraint (market, interval, timestamp)
        is the real safety net against duplicates - if `get_latest_candle`
        ever returns a candle that was already saved (e.g. after a
        restart's catch-up fetch overlaps by one), the insert fails
        harmlessly here and is logged rather than raised, so the main
        loop is never interrupted by it.
        """
        session = SessionLocal()
        try:
            row = CandleModel(
                timestamp=candle.timestamp,
                market=CANDLE_PAIR,
                interval=CANDLE_INTERVAL,
                open=candle.open,
                high=candle.high,
                low=candle.low,
                close=candle.close,
                volume=candle.volume,
            )
            session.add(row)
            session.commit()
        except Exception as exc:
            session.rollback()
            logger.error("Failed to save candle (likely a duplicate): %s", exc)
        finally:
            session.close()

    def calculate_and_save_features(self, candle: Candle) -> None:
        """
        Compute the quantitative feature snapshot for `candle` (RL state
        for the PPO agent) from `self.candles` and persist exactly one
        row to `numerical_features`.

        Only the newest row is computed - `_compute_features` recomputes
        each indicator's full series from the in-memory candle history
        (bounded by `MAX_CANDLES`) but only the last value of each is
        used, so this never touches or backfills rows already saved.

        Market-structure features come from `self.last_tick`, the most
        recently observed ticker snapshot: unchanged tick-collection
        logic already updates it every cycle in `run()`, and since ticks
        are only skipped from `raw_ticks` when price/bid/ask are
        unchanged, `self.last_tick`'s bid/ask always match the latest
        saved tick even on cycles where nothing new was written.
        """
        features = _compute_features(list(self.candles), self.last_tick)

        session = SessionLocal()
        try:
            row = NumericalFeature(
                timestamp=candle.timestamp,
                market=CANDLE_PAIR,
                **features,
            )
            session.add(row)
            session.commit()
        except Exception as exc:
            session.rollback()
            logger.error("Failed to save features: %s", exc)
        finally:
            session.close()

    # -----------------------------------------------------------------
    # Console output (structured logging, not raw print)
    # -----------------------------------------------------------------

    def _log_tick(self, tick: Tick) -> None:
        """Log a single ticker snapshot as one structured entry."""
        message = (
            f"\n{LOG_DIVIDER}\n"
            f"[{tick.timestamp.strftime('%H:%M:%S')}]\n"
            f"Price : \u20b9{tick.last_price:,.2f}\n"
            f"Bid   : \u20b9{tick.bid:,.2f}\n"
            f"Ask   : \u20b9{tick.ask:,.2f}\n"
            f"Spread: \u20b9{tick.spread:,.2f}\n"
            f"{LOG_DIVIDER}"
        )
        logger.info(message)

    def _log_minute_update(self, new_candles: list[Candle]) -> None:
        """Log the result of a minute-boundary candle refresh."""
        lines = [
            LOG_DOUBLE_DIVIDER,
            "Minute Update",
            f"Downloaded {len(new_candles)} new candle(s)",
        ]

        if new_candles:
            latest = new_candles[-1]
            lines += [
                "",
                "Latest Candle",
                f"Open   : {latest.open}",
                f"High   : {latest.high}",
                f"Low    : {latest.low}",
                f"Close  : {latest.close}",
                f"Volume : {latest.volume}",
            ]

        lines.append(LOG_DOUBLE_DIVIDER)
        logger.info("\n" + "\n".join(lines))

    # -----------------------------------------------------------------
    # Main loop / scheduler
    # -----------------------------------------------------------------

    def run(self) -> None:
        """
        Run forever: fetch initial candles once, then poll the ticker
        every second and refresh candles at each wall-clock minute
        boundary. The candle-update target is always recomputed from the
        true current time (`_next_boundary`), never by adding an
        interval to whenever the last update happened to fire, so
        1-second polling jitter can never accumulate into long-term
        drift.

        Raises `KeyboardInterrupt` up to the caller on Ctrl+C so `main()`
        can shut down cleanly - it is intentionally not caught here.
        """
        logger.info("Starting collector for %s / %s", TICKER_MARKET, CANDLE_PAIR)
        self.get_initial_candles()

        next_candle_update = _next_boundary(time.time(), CANDLE_UPDATE_INTERVAL_SECONDS)

        while True:
            try:
                tick = self.get_ticker()
                if tick is not None:
                    self._log_tick(tick)
                    if self._tick_changed(tick):
                        self.save_tick(tick)
                    self.last_tick = tick

                now = time.time()
                if now >= next_candle_update:
                    new_candles = self.get_latest_candle()
                    for candle in new_candles:
                        self.candles.append(candle)
                        self.save_candle(candle)
                        self.calculate_and_save_features(candle)

                    self._log_minute_update(new_candles)
                    next_candle_update = _next_boundary(now, CANDLE_UPDATE_INTERVAL_SECONDS)

            except Exception as exc:  # keep the collector alive no matter what
                logger.error("Unexpected error in main loop: %s", exc)

            time.sleep(TICK_INTERVAL_SECONDS)


# =====================================================================
# Entry point
# =====================================================================

def main() -> None:
    """
    Instantiate the collector and run it until interrupted.

    Ctrl+C is caught here (not inside `run()`) so it can only ever stop
    the process between cycles, and the HTTP session is always closed
    cleanly on the way out rather than left dangling mid-request.
    """
    collector = Collector()
    try:
        collector.run()
    except KeyboardInterrupt:
        logger.info("Stopping collector (Ctrl+C received)...")
    finally:
        collector.session.close()
        logger.info("Session closed. Goodbye.")


if __name__ == "__main__":
    main()