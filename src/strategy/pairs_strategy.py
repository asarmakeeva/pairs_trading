"""Traditional pairs trading strategy."""
import pandas as pd
from typing import Dict, Tuple
from .base_strategy import BaseStrategy, Position
from .signals import SignalGenerator


class PairsStrategy(BaseStrategy):
    """Traditional pairs trading strategy based on z-score."""

    def __init__(self, config: Dict):
        super().__init__(config)
        self.signal_generator = SignalGenerator(config)
        self.entry_threshold = config.get('entry_threshold', 2.0)
        self.exit_threshold = config.get('exit_threshold', 0.5)
        self.stop_loss_threshold = config.get('stop_loss_threshold', 3.5)

    def generate_signals(self, data: pd.DataFrame, pair_info: Dict) -> pd.DataFrame:
        """Generate z-score based signals."""
        zscore = data.get('zscore', pd.Series())
        return self.signal_generator.generate_zscore_signals(
            zscore, self.entry_threshold, self.exit_threshold, self.stop_loss_threshold
        )

    def check_entry_conditions(self, row: pd.Series, pair_info: Dict) -> Tuple[bool, str]:
        """Check if should enter position."""
        zscore = row.get('zscore', 0)
        if zscore < -self.entry_threshold:
            return True, 'long_spread'
        elif zscore > self.entry_threshold:
            return True, 'short_spread'
        return False, ''

    def check_exit_conditions(self, row: pd.Series, position: Position) -> Tuple[bool, str]:
        """Check if should exit position."""
        zscore = row.get('zscore', 0)
        if abs(zscore) < self.exit_threshold:
            return True, 'mean_reversion'
        elif abs(zscore) > self.stop_loss_threshold:
            return True, 'stop_loss'
        return False, ''
