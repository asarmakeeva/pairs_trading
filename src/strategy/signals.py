"""
Signal generation logic for pairs trading.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class SignalGenerator:
    """
    Generates trading signals based on various indicators.
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize SignalGenerator.

        Args:
            config: Configuration dictionary
        """
        self.config = config or {}

    def generate_zscore_signals(
        self,
        zscore: pd.Series,
        entry_threshold: float = 2.0,
        exit_threshold: float = 0.5,
        stop_loss_threshold: float = 3.5
    ) -> pd.DataFrame:
        """
        Generate signals based on z-score.

        Args:
            zscore: Z-score series
            entry_threshold: Z-score threshold for entry
            exit_threshold: Z-score threshold for exit
            stop_loss_threshold: Z-score threshold for stop loss

        Returns:
            DataFrame with signals
        """
        signals = pd.DataFrame(index=zscore.index)
        signals['zscore'] = zscore

        # Entry signals
        # Long spread when zscore < -entry_threshold (spread too low)
        # Short spread when zscore > entry_threshold (spread too high)
        signals['entry_long'] = (zscore < -entry_threshold).astype(int)
        signals['entry_short'] = (zscore > entry_threshold).astype(int)

        # Exit signals
        signals['exit'] = (abs(zscore) < exit_threshold).astype(int)

        # Stop loss signals
        signals['stop_loss'] = (abs(zscore) > stop_loss_threshold).astype(int)

        # Combined signal: 1 = long, -1 = short, 0 = neutral
        signals['signal'] = 0
        signals.loc[signals['entry_long'] == 1, 'signal'] = 1
        signals.loc[signals['entry_short'] == 1, 'signal'] = -1

        return signals

    def generate_technical_signals(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Generate signals based on technical indicators.

        Args:
            df: DataFrame with technical indicators

        Returns:
            DataFrame with technical signals
        """
        signals = pd.DataFrame(index=df.index)

        # RSI signals
        if 'rsi_14' in df.columns:
            signals['rsi_oversold'] = (df['rsi_14'] < 30).astype(int)
            signals['rsi_overbought'] = (df['rsi_14'] > 70).astype(int)

        # MACD signals
        if 'macd_histogram' in df.columns:
            signals['macd_bullish'] = (df['macd_histogram'] > 0).astype(int)
            signals['macd_bearish'] = (df['macd_histogram'] < 0).astype(int)

        # Bollinger Bands signals
        if 'bb_position' in df.columns:
            signals['bb_lower'] = (df['bb_position'] < 0.2).astype(int)
            signals['bb_upper'] = (df['bb_position'] > 0.8).astype(int)

        return signals

    def combine_signals(
        self,
        statistical_signals: pd.DataFrame,
        technical_signals: Optional[pd.DataFrame] = None,
        ml_signals: Optional[pd.DataFrame] = None,
        weights: Optional[Dict] = None
    ) -> pd.DataFrame:
        """
        Combine multiple signal sources.

        Args:
            statistical_signals: Statistical signals (z-score based)
            technical_signals: Technical indicator signals
            ml_signals: ML model signals
            weights: Dictionary of weights for each signal type

        Returns:
            Combined signals DataFrame
        """
        if weights is None:
            weights = {
                'statistical': 0.5,
                'technical': 0.3,
                'ml': 0.2
            }

        combined = pd.DataFrame(index=statistical_signals.index)

        # Start with statistical signals
        combined['statistical_signal'] = statistical_signals.get('signal', 0)

        # Add technical signals if available
        if technical_signals is not None:
            tech_score = 0
            count = 0

            if 'rsi_oversold' in technical_signals.columns:
                tech_score += technical_signals['rsi_oversold']
                count += 1
            if 'rsi_overbought' in technical_signals.columns:
                tech_score -= technical_signals['rsi_overbought']
                count += 1
            if 'macd_bullish' in technical_signals.columns:
                tech_score += technical_signals['macd_bullish']
                count += 1
            if 'macd_bearish' in technical_signals.columns:
                tech_score -= technical_signals['macd_bearish']
                count += 1

            if count > 0:
                combined['technical_signal'] = tech_score / count
            else:
                combined['technical_signal'] = 0
        else:
            combined['technical_signal'] = 0

        # Add ML signals if available
        if ml_signals is not None and 'ml_signal' in ml_signals.columns:
            combined['ml_signal'] = ml_signals['ml_signal']
        else:
            combined['ml_signal'] = 0

        # Calculate weighted combined signal
        combined['combined_signal'] = (
            weights.get('statistical', 0.5) * combined['statistical_signal'] +
            weights.get('technical', 0.3) * combined['technical_signal'] +
            weights.get('ml', 0.2) * combined['ml_signal']
        )

        # Convert to discrete signal
        combined['final_signal'] = 0
        combined.loc[combined['combined_signal'] > 0.3, 'final_signal'] = 1
        combined.loc[combined['combined_signal'] < -0.3, 'final_signal'] = -1

        # Copy exit and stop loss signals
        if 'exit' in statistical_signals.columns:
            combined['exit'] = statistical_signals['exit']
        if 'stop_loss' in statistical_signals.columns:
            combined['stop_loss'] = statistical_signals['stop_loss']

        # Add zscore for reference
        if 'zscore' in statistical_signals.columns:
            combined['zscore'] = statistical_signals['zscore']

        return combined

    def filter_signals(
        self,
        signals: pd.DataFrame,
        min_holding_period: int = 1,
        cooldown_period: int = 0
    ) -> pd.DataFrame:
        """
        Filter signals to prevent overtrading.

        Args:
            signals: DataFrame with signals
            min_holding_period: Minimum days to hold position
            cooldown_period: Days to wait after closing before reopening

        Returns:
            Filtered signals DataFrame
        """
        filtered = signals.copy()

        # Track when we're in a position
        in_position = False
        entry_date = None
        last_exit_date = None

        for idx in range(len(filtered)):
            current_date = filtered.index[idx]

            # Check if in cooldown period
            if last_exit_date is not None:
                days_since_exit = (current_date - last_exit_date).days
                if days_since_exit < cooldown_period:
                    # In cooldown, no new entries
                    if 'final_signal' in filtered.columns:
                        filtered.iloc[idx, filtered.columns.get_loc('final_signal')] = 0
                    continue

            # If not in position and signal is non-zero, enter
            if not in_position:
                if filtered['final_signal'].iloc[idx] != 0:
                    in_position = True
                    entry_date = current_date

            # If in position, check if we should exit
            elif in_position:
                days_held = (current_date - entry_date).days

                # Check minimum holding period
                if days_held < min_holding_period:
                    # Override exit signals during minimum holding period
                    if 'exit' in filtered.columns:
                        filtered.iloc[idx, filtered.columns.get_loc('exit')] = 0
                else:
                    # Check for exit signal
                    if filtered['exit'].iloc[idx] == 1 or filtered['stop_loss'].iloc[idx] == 1:
                        in_position = False
                        last_exit_date = current_date

        return filtered

    def add_confidence_scores(
        self,
        signals: pd.DataFrame,
        zscore: Optional[pd.Series] = None,
        ml_confidence: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        Add confidence scores to signals.

        Args:
            signals: Signals DataFrame
            zscore: Z-score series
            ml_confidence: ML confidence scores

        Returns:
            Signals with confidence scores
        """
        signals = signals.copy()

        # Z-score based confidence (higher absolute value = higher confidence)
        if zscore is not None:
            signals['zscore_confidence'] = np.minimum(abs(zscore) / 3.0, 1.0)

        # ML confidence
        if ml_confidence is not None:
            signals['ml_confidence'] = ml_confidence

        # Combined confidence
        if 'zscore_confidence' in signals.columns and 'ml_confidence' in signals.columns:
            signals['combined_confidence'] = (
                0.6 * signals['zscore_confidence'] +
                0.4 * signals['ml_confidence']
            )
        elif 'zscore_confidence' in signals.columns:
            signals['combined_confidence'] = signals['zscore_confidence']
        elif 'ml_confidence' in signals.columns:
            signals['combined_confidence'] = signals['ml_confidence']

        return signals
