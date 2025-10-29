"""ML-enhanced pairs trading strategy."""
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
from .base_strategy import BaseStrategy, Position
from .signals import SignalGenerator


class MLEnhancedStrategy(BaseStrategy):
    """Pairs trading strategy enhanced with ML predictions."""

    def __init__(self, config: Dict, ml_predictor=None):
        super().__init__(config)
        self.signal_generator = SignalGenerator(config)
        self.ml_predictor = ml_predictor
        self.ml_weight = config.get('ml_signal_weight', 0.5)
        self.entry_threshold = config.get('entry_threshold', 2.0)
        self.exit_threshold = config.get('exit_threshold', 0.5)
        self.stop_loss_threshold = config.get('stop_loss_threshold', 3.5)
        self.ml_confidence_threshold = config.get('ml_confidence_threshold', 0.6)

    def generate_signals(self, data: pd.DataFrame, pair_info: Dict) -> pd.DataFrame:
        """Generate combined statistical and ML signals."""
        zscore = data.get('zscore', pd.Series())

        # Generate statistical signals
        stat_signals = self.signal_generator.generate_zscore_signals(
            zscore, self.entry_threshold, self.exit_threshold, self.stop_loss_threshold
        )

        # Generate ML signals if predictor available
        ml_signals = None
        if self.ml_predictor:
            ml_signals = self.ml_predictor.predict_signal(data, pair_info, self.ml_confidence_threshold)

        # Combine signals
        combined = self.signal_generator.combine_signals(
            stat_signals, None, ml_signals,
            {'statistical': 1 - self.ml_weight, 'ml': self.ml_weight}
        )

        return combined

    def check_entry_conditions(self, row: pd.Series, pair_info: Dict) -> Tuple[bool, str]:
        """Check if should enter position with ML enhancement."""
        signal = row.get('final_signal', 0)
        confidence = row.get('combined_confidence', 0)

        if signal > 0 and confidence > self.ml_confidence_threshold:
            return True, 'long_spread'
        elif signal < 0 and confidence > self.ml_confidence_threshold:
            return True, 'short_spread'
        return False, ''

    def check_exit_conditions(self, row: pd.Series, position: Position) -> Tuple[bool, str]:
        """Check if should exit position."""
        exit_signal = row.get('exit', 0)
        stop_loss = row.get('stop_loss', 0)

        if exit_signal:
            return True, 'mean_reversion'
        elif stop_loss:
            return True, 'stop_loss'
        return False, ''
