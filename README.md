# Statistical Arbitrage: Pairs Trading with ML Enhancement

A comprehensive pairs trading system that combines traditional cointegration analysis with machine learning to enhance trading signals.

## Features

- **Statistical Testing**: Engle-Granger and Johansen cointegration tests
- **ML Enhancement**: XGBoost and Random Forest models for signal enhancement
- **Comprehensive Backtesting**: Transaction costs, slippage, and realistic execution
- **Risk Management**: Position sizing, stop-losses, drawdown control
- **Walk-Forward Optimization**: Avoid overfitting with proper validation

## Project Structure

```
statistical-arbitrage-pairs-trading/
├── config/                  # Configuration files
├── data/                    # Data storage
├── src/                     # Source code
│   ├── data/               # Data loading and preprocessing
│   ├── statistical/        # Cointegration and pairs selection
│   ├── ml/                 # Machine learning models
│   ├── strategy/           # Trading strategies
│   ├── backtesting/        # Backtesting engine
│   ├── risk/               # Risk management
│   └── utils/              # Utilities
├── notebooks/              # Jupyter notebooks
├── scripts/                # Executable scripts
├── tests/                  # Unit tests
├── docs/                   # Documentation
└── results/                # Results and reports
```

## Installation

```bash
# Clone repository
git clone <repository-url>
cd statistical-arbitrage-pairs-trading

# Install dependencies
pip install -r requirements.txt

# Install package
pip install -e .
```

## Quick Start

### 1. Download Data

```bash
python scripts/download_data.py
```

### 2. Identify Pairs

```bash
python scripts/identify_pairs.py
```

### 3. Train ML Models

```bash
python scripts/train_models.py
```

### 4. Run Backtest

```bash
python scripts/run_backtest.py
```

## Configuration

Edit configuration files in `config/`:

- `config.yaml`: Main configuration
- `trading_params.yaml`: Trading parameters
- `data_sources.yaml`: Data source settings

## Key Parameters

### Pairs Selection
- `method`: 'johansen' or 'engle_granger'
- `confidence_level`: 0.95
- `min_correlation`: 0.7

### Trading Strategy
- `entry_threshold`: 2.0 (z-score)
- `exit_threshold`: 0.5 (z-score)
- `stop_loss_threshold`: 3.5 (z-score)

### Risk Management
- `max_position_size`: 0.1 (10% of capital)
- `max_drawdown`: 0.15 (15%)
- `stop_loss_pct`: 0.05 (5%)

## Usage Examples

### Basic Pairs Trading

```python
from src.statistical.pairs_selection import PairsSelector
from src.strategy.pairs_strategy import PairsStrategy
from src.backtesting.backtest_engine import BacktestEngine

# Find pairs
selector = PairsSelector(method='johansen')
pairs = selector.find_pairs(prices, max_pairs=50)

# Run backtest
strategy = PairsStrategy(config)
engine = BacktestEngine(config)
results = engine.run_backtest(strategy, prices1, prices2, signals, pair_info)
```

### ML-Enhanced Trading

```python
from src.ml.models import create_model
from src.ml.train import ModelTrainer
from src.strategy.ml_enhanced_strategy import MLEnhancedStrategy

# Train ML model
trainer = ModelTrainer(config)
results = trainer.train_model(df, pair_data, model_type='xgboost')

# Use in strategy
strategy = MLEnhancedStrategy(config, ml_predictor)
```

## Notebooks

Explore the analysis notebooks:

1. `01_data_exploration.ipynb` - Data exploration
2. `02_pairs_identification.ipynb` - Pairs identification
3. `03_cointegration_analysis.ipynb` - Cointegration testing
4. `04_ml_model_development.ipynb` - ML model development
5. `05_strategy_backtesting.ipynb` - Strategy backtesting
6. `06_walk_forward_optimization.ipynb` - Walk-forward optimization
7. `07_results_analysis.ipynb` - Results analysis

## Testing

Run tests:

```bash
python -m pytest tests/
```

## Performance Metrics

The system calculates comprehensive performance metrics:

- Total Return
- Sharpe Ratio
- Sortino Ratio
- Maximum Drawdown
- Calmar Ratio
- Win Rate
- Profit Factor

## Documentation

See `docs/` for detailed documentation:

- `methodology.md` - Statistical methodology
- `ml_approach.md` - ML enhancement details
- `risk_management.md` - Risk management framework
- `limitations.md` - Known limitations
- `future_work.md` - Future improvements

## Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- xgboost
- statsmodels
- yfinance
- matplotlib
- seaborn

## License

MIT License - see LICENSE file

## Contributing

Contributions welcome! Please open an issue or submit a pull request.

## Disclaimer

This software is for educational and research purposes only. Do not use for live trading without thorough testing and understanding of the risks involved. Past performance does not guarantee future results.

## Contact

For questions or support, please open an issue on GitHub.
