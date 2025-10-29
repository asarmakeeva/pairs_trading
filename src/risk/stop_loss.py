"""Stop-loss management."""
from typing import Dict, Optional


class StopLossManager:
    """Manages stop-loss logic."""

    def __init__(self, config: Dict):
        self.config = config
        self.stop_loss_pct = config.get('stop_loss_pct', 0.05)
        self.trailing_stop = config.get('trailing_stop', False)

    def check_stop_loss(
        self,
        entry_price: float,
        current_price: float,
        position_type: str,
        highest_profit: Optional[float] = None
    ) -> bool:
        """Check if stop loss triggered."""
        if position_type == 'long':
            loss_pct = (entry_price - current_price) / entry_price
        else:
            loss_pct = (current_price - entry_price) / entry_price

        if loss_pct > self.stop_loss_pct:
            return True

        if self.trailing_stop and highest_profit is not None:
            if highest_profit - loss_pct > self.stop_loss_pct * 2:
                return True

        return False
