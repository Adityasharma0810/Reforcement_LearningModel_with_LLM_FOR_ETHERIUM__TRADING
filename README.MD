# Reinforcement Learning Trading System for Ethereum

A professional Reinforcement Learning based cryptocurrency trading system for Ethereum built using Python, SQLAlchemy, SQLite, and live CoinDCX market data.

---

# Features

- Live ETH market ticker collection
- Historical OHLCV candle collection
- Automatic 1-minute candle updates
- Technical indicator generation
- Numerical feature engineering
- SQLAlchemy database layer
- Modular architecture
- Ready for Reinforcement Learning integration

---

# Project Structure

```
Reforcement_LearningModel_with_LLM_FOR_ETHERIUM__TRADING/

│
├── database/
│   ├── db/
│   │   ├── numerical.db
│   │   ├── portfolio.db
│   │   └── sentiment.db
│   │
│   ├── schema/
│   │   ├── __init__.py
│   │   └── numerical.py
│   │
│   ├── db.py
│   ├── create_tables.py
│   └── __init__.py
│
├── datacollection/
│   ├── __init__.py
│   └── collector.py
│
├── requirements.txt
├── .env
└── README.md
```

---

# Requirements

- Python 3.11+
- Git

---

# Clone Repository

```bash
git clone https://github.com/<YOUR_USERNAME>/Reforcement_LearningModel_with_LLM_FOR_ETHERIUM__TRADING.git

cd Reforcement_LearningModel_with_LLM_FOR_ETHERIUM__TRADING
```

---

# Create Virtual Environment

### Windows

```bash
python -m venv venv
```

Activate

```bash
venv\Scripts\activate
```

---

### Linux / macOS

```bash
python3 -m venv venv

source venv/bin/activate
```

---

# Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Create Environment File

Create a file named

```
.env
```

Example

```env
COINDCX_BASE_URL=https://api.coindcx.com
```

---

# Create Databases

```bash
python -m database.create_tables
```

This automatically creates

- numerical.db
- portfolio.db
- sentiment.db

inside

```
database/db/
```

---

# Run Collector

```bash
python -m datacollection.collector
```

The collector will

- Download historical candles
- Collect live ETH ticker
- Store raw market data
- Store OHLCV candles
- Calculate numerical features
- Save everything into SQLite

---

# Current Progress

## Phase 1 : Numerical Data Pipeline

- [x] SQLAlchemy Database
- [x] Raw Tick Collection
- [x] Historical Candle Download
- [x] Live Candle Updates
- [x] Technical Indicators
- [x] Numerical Feature Engineering
- [x] Continuous Data Collection

---

## Upcoming

- [ ] Sentiment Data Collection
- [ ] Portfolio State Tracking
- [ ] Reinforcement Learning Environment
- [ ] PPO Agent
- [ ] Backtesting Engine
- [ ] Paper Trading
- [ ] Live Trading

---

# Database Tables

### raw_ticks

Stores live market ticks.

### candles

Stores OHLCV candle data.

### numerical_features

Stores engineered technical indicators used by the RL agent.

---

# Install New Packages

Whenever a new package is installed, update requirements.

```bash
pip freeze > requirements.txt
```

---

# Useful Commands

Activate environment

```bash
venv\Scripts\activate
```

Deactivate

```bash
deactivate
```

Install package

```bash
pip install package_name
```

Update requirements

```bash
pip freeze > requirements.txt
```

Run collector

```bash
python -m datacollection.collector
```

Create database

```bash
python -m database.create_tables
```

---

# Tech Stack

- Python
- SQLAlchemy
- SQLite
- Pandas
- NumPy
- TA Library
- Requests
- CoinDCX API

---

# Author

Aditya Sharma

B.E. Computer Science and Engineering

BMS College of Engineering

Bengaluru, India