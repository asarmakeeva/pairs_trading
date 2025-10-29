"""Drawdown control and monitoring."""
import pandas as pd
import numpy as np
from typing import Dict


class DrawdownController:
    """Controls drawdown and portfolio risk."""

    def __init__(self, config: Dict):
        self.config = config
        self.max_drawdown = config.get('max_drawdown', 0.15)
        self.max_daily_loss = config.get('max_daily_loss', 0.02)

    def calculate_drawdown(self, equity_curve: pd.Series) -> pd.Series:
        """Calculate drawdown series."""
        cummax = equity_curve.cummax()
        drawdown = (equity_curve - cummax) / cummax
        return drawdown

    def check_max_drawdown(self, equity_curve: pd.Series) -> bool:
        """Check if max drawdown exceeded."""
        drawdown = self.calculate_drawdown(equity_curve)
        return abs(drawdown.iloc[-1]) > self.max_drawdown

    def check_daily_loss(self, portfolio_value: float, previous_value: float) -> bool:
        """Check if daily loss limit exceeded."""
        daily_return = (portfolio_value - previous_value) / previous_value
        return daily_return < -self.max_daily_loss
