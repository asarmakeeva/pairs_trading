"""Main backtesting engine for pairs trading strategies."""
import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from ..strategy.base_strategy import BaseStrategy, Position

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Runs backtests for pairs trading strategies."""

    def __init__(self, config: Dict):
        self.config = config
        self.initial_capital = config.get('initial_capital', 100000)
        self.commission = config.get('commission', 0.001)
        self.slippage = config.get('slippage', 0.0005)
        self.capital = self.initial_capital
        self.portfolio_value = []
        self.equity_curve = []

    def run_backtest(
        self,
        strategy: BaseStrategy,
        prices1: pd.Series,
        prices2: pd.Series,
        signals: pd.DataFrame,
        pair_info: Dict
    ) -> Dict:
        """Run backtest for a pair."""
        logger.info(f"Running backtest for {pair_info.get('symbol1')}-{pair_info.get('symbol2')}")

        self.capital = self.initial_capital
        hedge_ratio = pair_info.get('hedge_ratio', 1.0)

        # Iterate through time
        for idx, date in enumerate(signals.index):
            if date not in prices1.index or date not in prices2.index:
                continue

            row = signals.loc[date]
            price1 = prices1.loc[date]
            price2 = prices2.loc[date]

            # Check existing positions for exit
            position = strategy.get_position(pair_info['symbol1'], pair_info['symbol2'])
            if position:
                should_exit, reason = strategy.check_exit_conditions(row, position)
                if should_exit:
                    # Apply transaction costs
                    exit_price1 = self._apply_slippage(price1, 'sell' if position.position_type == 'long_spread' else 'buy')
                    exit_price2 = self._apply_slippage(price2, 'buy' if position.position_type == 'long_spread' else 'sell')

                    strategy.close_position(position, exit_price1, exit_price2, date, reason)

                    # Return capital
                    pnl = position.calculate_pnl(exit_price1, exit_price2)
                    commission_cost = self._calculate_commission(position)
                    self.capital += pnl - commission_cost

            # Check for new entries
            else:
                should_enter, position_type = strategy.check_entry_conditions(row, pair_info)
                if should_enter and self.capital > 0:
                    # Calculate position sizes
                    max_position_size = self.config.get('max_position_size', 0.1)
                    position_capital = self.capital * max_position_size

                    # Apply slippage
                    if position_type == 'long_spread':
                        entry_price1 = self._apply_slippage(price1, 'buy')
                        entry_price2 = self._apply_slippage(price2, 'sell')
                        shares1 = int(position_capital / (entry_price1 * (1 + hedge_ratio)))
                        shares2 = int(shares1 * hedge_ratio)
                    else:
                        entry_price1 = self._apply_slippage(price1, 'sell')
                        entry_price2 = self._apply_slippage(price2, 'buy')
                        shares1 = int(position_capital / (entry_price1 * (1 + hedge_ratio)))
                        shares2 = int(shares1 * hedge_ratio)

                    if shares1 > 0 and shares2 > 0:
                        position = Position(
                            pair_info['symbol1'], pair_info['symbol2'],
                            shares1, shares2, entry_price1, entry_price2,
                            date, position_type, hedge_ratio
                        )

                        strategy.open_position(position)
                        commission_cost = self._calculate_commission(position)
                        self.capital -= commission_cost

            # Calculate portfolio value
            portfolio_val = self.capital
            for pos in strategy.get_open_positions():
                current_pnl = pos.calculate_pnl(prices1.loc[date], prices2.loc[date])
                portfolio_val += pos.get_capital_used() + current_pnl

            self.portfolio_value.append(portfolio_val)
            self.equity_curve.append({'date': date, 'value': portfolio_val})

        # Close any remaining positions
        for pos in strategy.get_open_positions().copy():
            final_price1 = prices1.iloc[-1]
            final_price2 = prices2.iloc[-1]
            strategy.close_position(pos, final_price1, final_price2, prices1.index[-1], 'end_of_backtest')

        # Calculate metrics
        results = self._calculate_metrics(strategy)
        return results

    def _apply_slippage(self, price: float, direction: str) -> float:
        """Apply slippage to price."""
        if direction == 'buy':
            return price * (1 + self.slippage)
        else:
            return price * (1 - self.slippage)

    def _calculate_commission(self, position: Position) -> float:
        """Calculate commission for a position."""
        cost1 = abs(position.shares1 * position.entry_price1) * self.commission
        cost2 = abs(position.shares2 * position.entry_price2) * self.commission
        return cost1 + cost2

    def _calculate_metrics(self, strategy: BaseStrategy) -> Dict:
        """Calculate backtest performance metrics."""
        trades_df = strategy.get_trade_history()

        if len(trades_df) == 0:
            return {'error': 'No trades executed'}

        # Calculate returns
        equity_df = pd.DataFrame(self.equity_curve).set_index('date')
        returns = equity_df['value'].pct_change().dropna()

        # Performance metrics
        total_return = (self.capital / self.initial_capital - 1) * 100
        sharpe_ratio = (returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0
        max_drawdown = self._calculate_max_drawdown(equity_df['value'])

        stats = strategy.calculate_statistics()

        return {
            'total_return': total_return,
            'final_capital': self.capital,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'total_trades': len(trades_df),
            'win_rate': stats.get('win_rate', 0),
            'profit_factor': stats.get('profit_factor', 0),
            'equity_curve': equity_df,
            'trades': trades_df
        }

    def _calculate_max_drawdown(self, equity: pd.Series) -> float:
        """Calculate maximum drawdown."""
        cummax = equity.cummax()
        drawdown = (equity - cummax) / cummax
        return abs(drawdown.min()) * 100
