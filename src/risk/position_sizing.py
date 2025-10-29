"""Position sizing logic."""
import numpy as np
from typing import Dict


class PositionSizer:
    """Calculates position sizes based on risk parameters."""

    def __init__(self, config: Dict):
        self.config = config
        self.method = config.get('position_sizing_method', 'fixed')
        self.max_position_size = config.get('max_position_size', 0.1)

    def calculate_position_size(
        self,
        capital: float,
        price1: float,
        price2: float,
        hedge_ratio: float,
        volatility: float = None,
        win_rate: float = None
    ) -> Dict:
        """Calculate position sizes."""
        if self.method == 'fixed':
            return self._fixed_position_size(capital, price1, price2, hedge_ratio)
        elif self.method == 'kelly':
            return self._kelly_position_size(capital, price1, price2, hedge_ratio, win_rate)
        elif self.method == 'volatility_target':
            return self._volatility_target_size(capital, price1, price2, hedge_ratio, volatility)
        else:
            return self._fixed_position_size(capital, price1, price2, hedge_ratio)

    def _fixed_position_size(self, capital: float, price1: float, price2: float, hedge_ratio: float) -> Dict:
        """Fixed position sizing."""
        position_capital = capital * self.max_position_size
        shares1 = int(position_capital / (price1 * (1 + hedge_ratio)))
        shares2 = int(shares1 * hedge_ratio)
        return {'shares1': shares1, 'shares2': shares2}

    def _kelly_position_size(
        self, capital: float, price1: float, price2: float, hedge_ratio: float, win_rate: float
    ) -> Dict:
        """Kelly criterion position sizing."""
        if win_rate is None:
            win_rate = 0.5

        kelly_fraction = (2 * win_rate - 1)
        kelly_fraction = np.clip(kelly_fraction, 0, self.max_position_size)

        position_capital = capital * kelly_fraction
        shares1 = int(position_capital / (price1 * (1 + hedge_ratio)))
        shares2 = int(shares1 * hedge_ratio)
        return {'shares1': shares1, 'shares2': shares2}

    def _volatility_target_size(
        self, capital: float, price1: float, price2: float, hedge_ratio: float, volatility: float
    ) -> Dict:
        """Volatility-targeted position sizing."""
        if volatility is None or volatility == 0:
            return self._fixed_position_size(capital, price1, price2, hedge_ratio)

        target_vol = 0.15
        size_multiplier = target_vol / volatility
        size_multiplier = np.clip(size_multiplier, 0, self.max_position_size / 0.1)

        position_capital = capital * self.max_position_size * size_multiplier
        shares1 = int(position_capital / (price1 * (1 + hedge_ratio)))
        shares2 = int(shares1 * hedge_ratio)
        return {'shares1': shares1, 'shares2': shares2}
