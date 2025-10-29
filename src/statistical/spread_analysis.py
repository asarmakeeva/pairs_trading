"""
Spread calculation and analysis module for pairs trading.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from scipy import stats

logger = logging.getLogger(__name__)


class SpreadAnalyzer:
    """
    Analyzes and tracks spreads for pairs trading.
    """

    def __init__(self):
        """Initialize SpreadAnalyzer."""
        pass

    def calculate_spread(
        self,
        price1: pd.Series,
        price2: pd.Series,
        hedge_ratio: float,
        method: str = 'simple'
    ) -> pd.Series:
        """
        Calculate spread between two securities.

        Args:
            price1: First security prices
            price2: Second security prices
            hedge_ratio: Hedge ratio from cointegration
            method: 'simple' or 'log'

        Returns:
            Spread series
        """
        if method == 'simple':
            spread = price1 - hedge_ratio * price2
        elif method == 'log':
            spread = np.log(price1) - hedge_ratio * np.log(price2)
        else:
            raise ValueError(f"Unknown method: {method}")

        return spread

    def calculate_zscore(
        self,
        spread: pd.Series,
        window: int = 20,
        method: str = 'rolling'
    ) -> pd.Series:
        """
        Calculate z-score of spread.

        Args:
            spread: Spread series
            window: Rolling window size
            method: 'rolling' or 'expanding'

        Returns:
            Z-score series
        """
        if method == 'rolling':
            mean = spread.rolling(window=window).mean()
            std = spread.rolling(window=window).std()
        elif method == 'expanding':
            mean = spread.expanding().mean()
            std = spread.expanding().std()
        else:
            raise ValueError(f"Unknown method: {method}")

        zscore = (spread - mean) / std
        return zscore

    def calculate_spread_metrics(
        self,
        spread: pd.Series,
        zscore: pd.Series
    ) -> Dict:
        """
        Calculate various spread metrics.

        Args:
            spread: Spread series
            zscore: Z-score series

        Returns:
            Dictionary of metrics
        """
        return {
            'mean': spread.mean(),
            'std': spread.std(),
            'median': spread.median(),
            'min': spread.min(),
            'max': spread.max(),
            'current': spread.iloc[-1],
            'zscore_current': zscore.iloc[-1],
            'zscore_mean': zscore.mean(),
            'zscore_std': zscore.std(),
            'skewness': spread.skew(),
            'kurtosis': spread.kurtosis(),
            'autocorr_lag1': spread.autocorr(lag=1)
        }

    def detect_regime_changes(
        self,
        spread: pd.Series,
        window: int = 60,
        threshold: float = 2.0
    ) -> pd.Series:
        """
        Detect regime changes in spread behavior.

        Args:
            spread: Spread series
            window: Rolling window for statistics
            threshold: Z-score threshold for regime change

        Returns:
            Series indicating regime changes (0=normal, 1=regime change)
        """
        # Calculate rolling statistics
        rolling_mean = spread.rolling(window=window).mean()
        rolling_std = spread.rolling(window=window).std()

        # Detect when spread deviates significantly from expected range
        zscore = (spread - rolling_mean) / rolling_std
        regime_change = (abs(zscore) > threshold).astype(int)

        return regime_change

    def calculate_spread_volatility(
        self,
        spread: pd.Series,
        window: int = 20
    ) -> pd.Series:
        """
        Calculate rolling volatility of spread.

        Args:
            spread: Spread series
            window: Rolling window size

        Returns:
            Volatility series
        """
        returns = spread.pct_change()
        volatility = returns.rolling(window=window).std() * np.sqrt(252)
        return volatility

    def get_spread_percentiles(
        self,
        spread: pd.Series,
        percentiles: list = [5, 25, 50, 75, 95]
    ) -> Dict:
        """
        Calculate spread percentiles.

        Args:
            spread: Spread series
            percentiles: List of percentiles to calculate

        Returns:
            Dictionary of percentile values
        """
        result = {}
        for p in percentiles:
            result[f'p{p}'] = np.percentile(spread.dropna(), p)
        return result

    def analyze_mean_reversion(
        self,
        spread: pd.Series,
        zscore: pd.Series,
        entry_threshold: float = 2.0,
        exit_threshold: float = 0.5
    ) -> Dict:
        """
        Analyze mean reversion characteristics.

        Args:
            spread: Spread series
            zscore: Z-score series
            entry_threshold: Z-score threshold for entry
            exit_threshold: Z-score threshold for exit

        Returns:
            Dictionary with mean reversion metrics
        """
        # Identify entry and exit points
        entry_long = zscore < -entry_threshold
        entry_short = zscore > entry_threshold
        exit_signal = abs(zscore) < exit_threshold

        # Count opportunities
        num_long_entries = entry_long.sum()
        num_short_entries = entry_short.sum()

        # Calculate time between entries
        entry_dates = zscore[entry_long | entry_short].index
        if len(entry_dates) > 1:
            time_between_entries = np.diff(entry_dates).mean()
        else:
            time_between_entries = pd.NaT

        # Calculate reversion time (entry to exit)
        reversion_times = []
        in_position = False
        entry_idx = None

        for idx in range(len(zscore)):
            if not in_position:
                if entry_long.iloc[idx] or entry_short.iloc[idx]:
                    in_position = True
                    entry_idx = idx
            else:
                if exit_signal.iloc[idx]:
                    reversion_time = idx - entry_idx
                    reversion_times.append(reversion_time)
                    in_position = False
                    entry_idx = None

        avg_reversion_time = np.mean(reversion_times) if reversion_times else np.nan

        return {
            'num_long_entries': num_long_entries,
            'num_short_entries': num_short_entries,
            'total_opportunities': num_long_entries + num_short_entries,
            'avg_time_between_entries': time_between_entries,
            'avg_reversion_time': avg_reversion_time,
            'reversion_times': reversion_times
        }

    def create_spread_report(
        self,
        price1: pd.Series,
        price2: pd.Series,
        hedge_ratio: float,
        symbol1: str,
        symbol2: str,
        window: int = 20
    ) -> Dict:
        """
        Create comprehensive spread analysis report.

        Args:
            price1: First security prices
            price2: Second security prices
            hedge_ratio: Hedge ratio
            symbol1: First symbol
            symbol2: Second symbol
            window: Z-score window

        Returns:
            Comprehensive report dictionary
        """
        # Calculate spread and z-score
        spread = self.calculate_spread(price1, price2, hedge_ratio)
        zscore = self.calculate_zscore(spread, window=window)

        # Basic metrics
        metrics = self.calculate_spread_metrics(spread, zscore)

        # Percentiles
        percentiles = self.get_spread_percentiles(spread)

        # Volatility
        volatility = self.calculate_spread_volatility(spread, window=window)

        # Mean reversion analysis
        mean_reversion = self.analyze_mean_reversion(spread, zscore)

        # Compile report
        report = {
            'pair': f"{symbol1}-{symbol2}",
            'hedge_ratio': hedge_ratio,
            'metrics': metrics,
            'percentiles': percentiles,
            'current_volatility': volatility.iloc[-1] if not volatility.empty else np.nan,
            'avg_volatility': volatility.mean() if not volatility.empty else np.nan,
            'mean_reversion': mean_reversion,
            'spread': spread,
            'zscore': zscore,
            'volatility': volatility
        }

        return report

    def check_trading_conditions(
        self,
        zscore: float,
        spread: float,
        volatility: float,
        entry_threshold: float = 2.0,
        exit_threshold: float = 0.5,
        stop_loss_threshold: float = 3.5,
        max_volatility: float = 0.3
    ) -> Dict:
        """
        Check if current conditions meet trading criteria.

        Args:
            zscore: Current z-score
            spread: Current spread value
            volatility: Current volatility
            entry_threshold: Z-score for entry
            exit_threshold: Z-score for exit
            stop_loss_threshold: Z-score for stop loss
            max_volatility: Maximum acceptable volatility

        Returns:
            Dictionary with trading signals and reasons
        """
        signals = {
            'can_entry_long': False,
            'can_entry_short': False,
            'should_exit': False,
            'should_stop_loss': False,
            'reasons': []
        }

        # Check volatility
        if volatility > max_volatility:
            signals['reasons'].append(f"High volatility: {volatility:.3f}")
            return signals

        # Entry signals
        if zscore < -entry_threshold:
            signals['can_entry_long'] = True
            signals['reasons'].append(f"Long entry: zscore {zscore:.2f}")
        elif zscore > entry_threshold:
            signals['can_entry_short'] = True
            signals['reasons'].append(f"Short entry: zscore {zscore:.2f}")

        # Exit signal
        if abs(zscore) < exit_threshold:
            signals['should_exit'] = True
            signals['reasons'].append(f"Exit: zscore {zscore:.2f}")

        # Stop loss
        if abs(zscore) > stop_loss_threshold:
            signals['should_stop_loss'] = True
            signals['reasons'].append(f"Stop loss: zscore {zscore:.2f}")

        return signals

    def calculate_optimal_positions(
        self,
        price1: float,
        price2: float,
        hedge_ratio: float,
        capital: float,
        max_position_size: float = 0.1
    ) -> Dict:
        """
        Calculate optimal position sizes for a pair.

        Args:
            price1: Current price of first security
            price2: Current price of second security
            hedge_ratio: Hedge ratio
            capital: Available capital
            max_position_size: Maximum position size as fraction of capital

        Returns:
            Dictionary with position sizes
        """
        # Calculate max capital per position
        max_capital_per_position = capital * max_position_size

        # For mean reversion strategy:
        # Long spread = Long stock1, Short stock2
        # Short spread = Short stock1, Long stock2

        # Position sizes based on dollar neutrality
        stock1_dollars = max_capital_per_position / (1 + hedge_ratio)
        stock2_dollars = hedge_ratio * stock1_dollars

        shares1 = int(stock1_dollars / price1)
        shares2 = int(stock2_dollars / price2)

        return {
            'shares1': shares1,
            'shares2': shares2,
            'dollars1': shares1 * price1,
            'dollars2': shares2 * price2,
            'total_capital_used': shares1 * price1 + shares2 * price2,
            'hedge_ratio': hedge_ratio
        }

    def track_spread_performance(
        self,
        spread: pd.Series,
        zscore: pd.Series,
        trades: list
    ) -> Dict:
        """
        Track performance of spread trading.

        Args:
            spread: Spread series
            zscore: Z-score series
            trades: List of trade dictionaries

        Returns:
            Performance metrics
        """
        if not trades:
            return {
                'total_trades': 0,
                'winning_trades': 0,
                'losing_trades': 0,
                'win_rate': 0,
                'avg_profit': 0,
                'avg_loss': 0
            }

        # Analyze trades
        total_trades = len(trades)
        winning_trades = [t for t in trades if t.get('pnl', 0) > 0]
        losing_trades = [t for t in trades if t.get('pnl', 0) < 0]

        win_rate = len(winning_trades) / total_trades if total_trades > 0 else 0
        avg_profit = np.mean([t['pnl'] for t in winning_trades]) if winning_trades else 0
        avg_loss = np.mean([t['pnl'] for t in losing_trades]) if losing_trades else 0

        return {
            'total_trades': total_trades,
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': win_rate,
            'avg_profit': avg_profit,
            'avg_loss': avg_loss,
            'profit_factor': abs(avg_profit / avg_loss) if avg_loss != 0 else np.inf
        }
