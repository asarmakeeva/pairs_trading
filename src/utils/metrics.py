"""Performance metrics calculation."""
import pandas as pd
import numpy as np
from typing import Dict


def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
    """Calculate annualized Sharpe ratio."""
    excess_returns = returns - risk_free_rate / 252
    if returns.std() == 0:
        return 0
    return np.sqrt(252) * excess_returns.mean() / returns.std()


def calculate_sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
    """Calculate Sortino ratio."""
    excess_returns = returns - risk_free_rate / 252
    downside_returns = returns[returns < 0]
    if len(downside_returns) == 0 or downside_returns.std() == 0:
        return 0
    return np.sqrt(252) * excess_returns.mean() / downside_returns.std()


def calculate_max_drawdown(equity: pd.Series) -> float:
    """Calculate maximum drawdown."""
    cummax = equity.cummax()
    drawdown = (equity - cummax) / cummax
    return abs(drawdown.min())


def calculate_calmar_ratio(returns: pd.Series, equity: pd.Series) -> float:
    """Calculate Calmar ratio."""
    annual_return = returns.mean() * 252
    max_dd = calculate_max_drawdown(equity)
    return annual_return / max_dd if max_dd > 0 else 0


def calculate_win_rate(trades_df: pd.DataFrame) -> float:
    """Calculate win rate from trades."""
    if len(trades_df) == 0:
        return 0
    winning = trades_df[trades_df['pnl'] > 0]
    return len(winning) / len(trades_df)


def calculate_profit_factor(trades_df: pd.DataFrame) -> float:
    """Calculate profit factor."""
    if len(trades_df) == 0:
        return 0
    gross_profit = trades_df[trades_df['pnl'] > 0]['pnl'].sum()
    gross_loss = abs(trades_df[trades_df['pnl'] < 0]['pnl'].sum())
    return gross_profit / gross_loss if gross_loss > 0 else np.inf


def calculate_all_metrics(returns: pd.Series, equity: pd.Series, trades_df: pd.DataFrame) -> Dict:
    """Calculate all performance metrics."""
    return {
        'total_return': (equity.iloc[-1] / equity.iloc[0] - 1) * 100,
        'annualized_return': returns.mean() * 252 * 100,
        'sharpe_ratio': calculate_sharpe_ratio(returns),
        'sortino_ratio': calculate_sortino_ratio(returns),
        'max_drawdown': calculate_max_drawdown(equity) * 100,
        'calmar_ratio': calculate_calmar_ratio(returns, equity),
        'win_rate': calculate_win_rate(trades_df) * 100,
        'profit_factor': calculate_profit_factor(trades_df),
        'total_trades': len(trades_df)
    }
