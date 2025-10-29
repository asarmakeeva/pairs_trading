"""Portfolio management for backtesting."""
import pandas as pd
import numpy as np
from typing import Dict, List


class Portfolio:
    """Manages portfolio state during backtesting."""

    def __init__(self, initial_capital: float):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions = {}
        self.history = []

    def get_portfolio_value(self, prices: Dict) -> float:
        """Calculate total portfolio value."""
        value = self.cash
        for symbol, shares in self.positions.items():
            if symbol in prices:
                value += shares * prices[symbol]
        return value

    def update(self, date, prices: Dict):
        """Update portfolio history."""
        self.history.append({
            'date': date,
            'cash': self.cash,
            'value': self.get_portfolio_value(prices)
        })

    def get_equity_curve(self) -> pd.DataFrame:
        """Get equity curve as DataFrame."""
        return pd.DataFrame(self.history).set_index('date')
