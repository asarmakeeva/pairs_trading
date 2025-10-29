# Statistical Methodology

## Overview
This document describes the statistical methodology used in the pairs trading system.

## Cointegration Testing

### Engle-Granger Two-Step Method
1. **Step 1**: Regress one price series on another to find hedge ratio
2. **Step 2**: Test residuals for stationarity using ADF test

If residuals are stationary, the pair is cointegrated.

### Johansen Test
Tests for multiple cointegrating vectors simultaneously. Uses trace statistic and maximum eigenvalue statistic.

## Pairs Selection Criteria

1. **Correlation**: Minimum correlation threshold (default 0.7)
2. **Cointegration**: p-value < 0.05 (95% confidence)
3. **Half-life**: Mean reversion speed (1-252 days)
4. **Hurst Exponent**: < 0.5 indicates mean reversion

## Spread Calculation

Spread = Price₁ - β × Price₂

Where β is the hedge ratio from cointegration test.

## Z-Score Calculation

Z-Score = (Spread - μ) / σ

Where:
- μ = rolling mean of spread
- σ = rolling standard deviation of spread

## Entry/Exit Rules

### Entry
- **Long Spread**: Z-score < -2.0
- **Short Spread**: Z-score > 2.0

### Exit
- Mean reversion: |Z-score| < 0.5
- Stop loss: |Z-score| > 3.5

## Half-Life Calculation

Half-life measures how quickly spread reverts to mean:

HL = -ln(2) / λ

Where λ is the mean reversion speed parameter from AR(1) model.
