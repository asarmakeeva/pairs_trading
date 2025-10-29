# Known Limitations

## Statistical Limitations

1. **Cointegration Instability**
   - Cointegration relationships can break down
   - Requires regular re-testing and monitoring
   - Market regime changes affect relationships

2. **Look-Ahead Bias**
   - Care needed to avoid using future information
   - Rolling window calculations must be properly implemented

3. **Sample Size**
   - Requires sufficient historical data
   - Minimum 252 days recommended
   - More data improves reliability

## Implementation Limitations

1. **Data Quality**
   - Depends on data source accuracy
   - Corporate actions (splits, dividends) need proper handling
   - Missing data can affect results

2. **Transaction Costs**
   - Model uses simplified commission/slippage
   - Real costs may vary by broker and market conditions
   - Large orders may have increased slippage

3. **Execution**
   - Assumes instant execution at prices
   - Real trading has delays and partial fills
   - Market impact not fully modeled

## Model Limitations

1. **ML Overfitting Risk**
   - ML models can overfit to training data
   - Walk-forward optimization helps but doesn't eliminate risk
   - Regular retraining needed

2. **Feature Engineering**
   - Current features may not capture all signals
   - Feature importance varies over time
   - Manual feature selection has limitations

3. **Regime Changes**
   - Models trained on one regime may fail in another
   - Volatility regimes affect performance
   - No explicit regime detection

## Operational Limitations

1. **Computational Resources**
   - Large universes require significant computation
   - ML training can be time-consuming
   - Real-time monitoring needs infrastructure

2. **Data Latency**
   - Free data sources have delays
   - Premium data services needed for live trading
   - API rate limits affect data freshness

3. **Scalability**
   - Current implementation for research/small-scale
   - Production deployment needs additional infrastructure
   - High-frequency trading not supported

## Market Limitations

1. **Market Conditions**
   - Performance varies by market regime
   - Trending markets challenging for mean reversion
   - High volatility increases risk

2. **Liquidity**
   - Strategy requires liquid securities
   - Low volume stocks have higher costs
   - Market impact increases with position size

3. **Competition**
   - Pairs trading is well-known strategy
   - Increased competition reduces opportunities
   - Edge may erode over time

## Risk Limitations

1. **Black Swan Events**
   - Extreme events can cause large losses
   - Stop losses may not prevent all losses
   - Correlation breakdowns in crises

2. **Tail Risk**
   - Normal distribution assumptions may fail
   - Fat tails in returns distribution
   - VaR underestimates extreme risk

## Recommendations

- Start with paper trading
- Use conservative position sizing
- Monitor performance continuously
- Regular strategy review and adaptation
- Understand all limitations before live trading
