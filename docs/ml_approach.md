# ML Enhancement Approach

## Overview
Machine learning models enhance traditional pairs trading by predicting optimal entry/exit times and filtering false signals.

## Features

### Statistical Features
- Z-score and its changes
- Spread and spread volatility
- Half-life
- Correlation metrics

### Technical Features
- RSI (14, 28 periods)
- MACD and histogram
- Bollinger Bands position
- ATR (volatility)
- Volume ratios
- Price momentum

### Market Features
- Volatility regime
- Market returns
- Sector momentum

## Models

### XGBoost (Primary)
- Gradient boosting framework
- Handles non-linear relationships
- Feature importance analysis
- Hyperparameters:
  - n_estimators: 100
  - max_depth: 6
  - learning_rate: 0.1

### Random Forest (Alternative)
- Ensemble of decision trees
- Robust to overfitting
- Feature importance

## Training Strategy

### Labels
Binary classification:
- 1: Trade will be profitable
- 0: Trade will not be profitable

### Train/Val/Test Split
- Training: 60%
- Validation: 20%
- Testing: 20%

### Walk-Forward Optimization
- Train period: 252 days
- Test period: 63 days
- Step size: 21 days

## Signal Combination

Final Signal = (1-α) × Statistical Signal + α × ML Signal

Where α = ml_signal_weight (default 0.5)

## Performance Metrics
- Accuracy
- Precision/Recall
- ROC AUC
- Feature importance
