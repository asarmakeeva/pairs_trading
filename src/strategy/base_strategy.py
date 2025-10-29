"""
Base strategy class for pairs trading.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class Position:
    """Represents a trading position."""

    def __init__(
        self,
        symbol1: str,
        symbol2: str,
        shares1: int,
        shares2: int,
        entry_price1: float,
        entry_price2: float,
        entry_date: pd.Timestamp,
        position_type: str,  # 'long_spread' or 'short_spread'
        hedge_ratio: float
    ):
        self.symbol1 = symbol1
        self.symbol2 = symbol2
        self.shares1 = shares1
        self.shares2 = shares2
        self.entry_price1 = entry_price1
        self.entry_price2 = entry_price2
        self.entry_date = entry_date
        self.position_type = position_type
        self.hedge_ratio = hedge_ratio
        self.exit_price1 = None
        self.exit_price2 = None
        self.exit_date = None

    def calculate_pnl(self, current_price1: float, current_price2: float) -> float:
        """Calculate current P&L."""
        if self.position_type == 'long_spread':
            # Long stock1, short stock2
            pnl1 = self.shares1 * (current_price1 - self.entry_price1)
            pnl2 = -self.shares2 * (current_price2 - self.entry_price2)
        else:  # short_spread
            # Short stock1, long stock2
            pnl1 = -self.shares1 * (current_price1 - self.entry_price1)
            pnl2 = self.shares2 * (current_price2 - self.entry_price2)

        return pnl1 + pnl2

    def close(self, exit_price1: float, exit_price2: float, exit_date: pd.Timestamp) -> float:
        """Close position and return final P&L."""
        self.exit_price1 = exit_price1
        self.exit_price2 = exit_price2
        self.exit_date = exit_date
        return self.calculate_pnl(exit_price1, exit_price2)

    def get_capital_used(self) -> float:
        """Calculate capital used for this position."""
        return abs(self.shares1 * self.entry_price1) + abs(self.shares2 * self.entry_price2)


class BaseStrategy(ABC):
    """
    Abstract base class for trading strategies.
    """

    def __init__(self, config: Dict):
        """
        Initialize BaseStrategy.

        Args:
            config: Strategy configuration dictionary
        """
        self.config = config
        self.positions = []
        self.closed_positions = []
        self.trades = []

    @abstractmethod
    def generate_signals(
        self,
        data: pd.DataFrame,
        pair_info: Dict
    ) -> pd.DataFrame:
        """
        Generate trading signals.

        Args:
            data: DataFrame with price and indicator data
            pair_info: Dictionary with pair information

        Returns:
            DataFrame with signals
        """
        pass

    @abstractmethod
    def check_entry_conditions(
        self,
        row: pd.Series,
        pair_info: Dict
    ) -> Tuple[bool, str]:
        """
        Check if entry conditions are met.

        Args:
            row: Current data row
            pair_info: Pair information

        Returns:
            Tuple of (should_enter, position_type)
        """
        pass

    @abstractmethod
    def check_exit_conditions(
        self,
        row: pd.Series,
        position: Position
    ) -> Tuple[bool, str]:
        """
        Check if exit conditions are met.

        Args:
            row: Current data row
            position: Current position

        Returns:
            Tuple of (should_exit, reason)
        """
        pass

    def get_open_positions(self) -> List[Position]:
        """Get all open positions."""
        return self.positions

    def get_closed_positions(self) -> List[Position]:
        """Get all closed positions."""
        return self.closed_positions

    def has_open_position(self, symbol1: str, symbol2: str) -> bool:
        """Check if there's an open position for a pair."""
        for pos in self.positions:
            if pos.symbol1 == symbol1 and pos.symbol2 == symbol2:
                return True
        return False

    def get_position(self, symbol1: str, symbol2: str) -> Optional[Position]:
        """Get open position for a pair."""
        for pos in self.positions:
            if pos.symbol1 == symbol1 and pos.symbol2 == symbol2:
                return pos
        return None

    def open_position(self, position: Position) -> None:
        """Open a new position."""
        self.positions.append(position)
        logger.info(f"Opened {position.position_type} position: {position.symbol1}-{position.symbol2}")

    def close_position(
        self,
        position: Position,
        exit_price1: float,
        exit_price2: float,
        exit_date: pd.Timestamp,
        reason: str = ""
    ) -> None:
        """Close a position."""
        pnl = position.close(exit_price1, exit_price2, exit_date)

        # Record trade
        trade = {
            'symbol1': position.symbol1,
            'symbol2': position.symbol2,
            'position_type': position.position_type,
            'entry_date': position.entry_date,
            'exit_date': exit_date,
            'entry_price1': position.entry_price1,
            'entry_price2': position.entry_price2,
            'exit_price1': exit_price1,
            'exit_price2': exit_price2,
            'shares1': position.shares1,
            'shares2': position.shares2,
            'pnl': pnl,
            'holding_period': (exit_date - position.entry_date).days,
            'exit_reason': reason
        }
        self.trades.append(trade)

        # Move to closed positions
        self.positions.remove(position)
        self.closed_positions.append(position)

        logger.info(f"Closed position: {position.symbol1}-{position.symbol2}, P&L: ${pnl:.2f}, Reason: {reason}")

    def get_trade_history(self) -> pd.DataFrame:
        """Get DataFrame of all trades."""
        if not self.trades:
            return pd.DataFrame()
        return pd.DataFrame(self.trades)

    def calculate_statistics(self) -> Dict:
        """Calculate strategy statistics."""
        if not self.trades:
            return {}

        df_trades = self.get_trade_history()

        winning_trades = df_trades[df_trades['pnl'] > 0]
        losing_trades = df_trades[df_trades['pnl'] < 0]

        stats = {
            'total_trades': len(df_trades),
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': len(winning_trades) / len(df_trades) if len(df_trades) > 0 else 0,
            'total_pnl': df_trades['pnl'].sum(),
            'avg_pnl': df_trades['pnl'].mean(),
            'avg_win': winning_trades['pnl'].mean() if len(winning_trades) > 0 else 0,
            'avg_loss': losing_trades['pnl'].mean() if len(losing_trades) > 0 else 0,
            'largest_win': winning_trades['pnl'].max() if len(winning_trades) > 0 else 0,
            'largest_loss': losing_trades['pnl'].min() if len(losing_trades) > 0 else 0,
            'avg_holding_period': df_trades['holding_period'].mean()
        }

        # Profit factor
        gross_profit = winning_trades['pnl'].sum() if len(winning_trades) > 0 else 0
        gross_loss = abs(losing_trades['pnl'].sum()) if len(losing_trades) > 0 else 0
        stats['profit_factor'] = gross_profit / gross_loss if gross_loss > 0 else np.inf

        return stats
