from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import Column, Integer, Float, String, DateTime


# =====================================================
# Base Class
# =====================================================

class Base(DeclarativeBase):
    pass


# =====================================================
# Raw Market Tick Data
# Live data received from CoinDCX ticker API
# =====================================================

class RawTick(Base):
    __tablename__ = "raw_ticks"

    id = Column(Integer, primary_key=True, autoincrement=True)

    # Time when the market data was generated
    timestamp = Column(DateTime, nullable=False, index=True)

    # Example: ETHINR
    market = Column(String(20), nullable=False)

    # Latest traded price
    last_price = Column(Float, nullable=False)

    # 24 hour high
    high = Column(Float)

    # 24 hour low
    low = Column(Float)

    # 24 hour traded volume
    volume = Column(Float)

    # Highest buy price
    bid = Column(Float)

    # Lowest sell price
    ask = Column(Float)

    # Percentage change in last 24 hours
    change_24_hour = Column(Float)

    # ask - bid
    spread = Column(Float)


# =====================================================
# OHLCV Candle Data
# Used to calculate technical indicators
# =====================================================

class Candle(Base):
    __tablename__ = "candles"

    id = Column(Integer, primary_key=True, autoincrement=True)

    timestamp = Column(DateTime, nullable=False, index=True)

    # ETHINR
    market = Column(String(20), nullable=False)

    # 1m,5m,15m,1h,4h,1d...
    interval = Column(String(10), nullable=False)

    open = Column(Float)

    high = Column(Float)

    low = Column(Float)

    close = Column(Float)

    volume = Column(Float)


# =====================================================
# Engineered Numerical Features
# These are the inputs to the RL Model
# =====================================================

class NumericalFeature(Base):
    __tablename__ = "numerical_features"

    id = Column(Integer, primary_key=True, autoincrement=True)

    timestamp = Column(DateTime, nullable=False, index=True)

    market = Column(String(20), nullable=False)

    # Returns
    log_return_1h = Column(Float)

    log_return_3h = Column(Float)

    log_return_24h = Column(Float)

    # Trend
    ema20_50_ratio = Column(Float)

    adx = Column(Float)

    # Momentum
    rsi = Column(Float)

    macd_histogram = Column(Float)

    # Volatility
    atr_pct = Column(Float)

    realized_volatility = Column(Float)

    # Volume
    volume_zscore = Column(Float)

    obv_roc = Column(Float)

    # Market Structure
    bid_ask_imbalance = Column(Float)

    spread = Column(Float)