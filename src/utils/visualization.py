"""Plotting and visualization utilities."""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import Optional

sns.set_style('darkgrid')


def plot_equity_curve(equity: pd.Series, title: str = "Equity Curve"):
    """Plot equity curve."""
    fig, ax = plt.subplots(figsize=(12, 6))
    equity.plot(ax=ax)
    ax.set_title(title)
    ax.set_xlabel('Date')
    ax.set_ylabel('Portfolio Value')
    ax.grid(True)
    return fig


def plot_spread_and_zscore(spread: pd.Series, zscore: pd.Series, entry_threshold: float = 2.0):
    """Plot spread and z-score."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # Spread
    spread.plot(ax=ax1)
    ax1.set_title('Spread')
    ax1.set_ylabel('Spread')
    ax1.grid(True)

    # Z-score
    zscore.plot(ax=ax2)
    ax2.axhline(y=entry_threshold, color='r', linestyle='--', label='Entry Threshold')
    ax2.axhline(y=-entry_threshold, color='r', linestyle='--')
    ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax2.set_title('Z-Score')
    ax2.set_ylabel('Z-Score')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    return fig


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 20):
    """Plot feature importance."""
    fig, ax = plt.subplots(figsize=(10, 8))
    top_features = importance_df.head(top_n)
    top_features.plot(x='feature', y='importance', kind='barh', ax=ax)
    ax.set_title(f'Top {top_n} Feature Importances')
    ax.set_xlabel('Importance')
    return fig


def plot_returns_distribution(returns: pd.Series):
    """Plot returns distribution."""
    fig, ax = plt.subplots(figsize=(10, 6))
    returns.hist(bins=50, ax=ax)
    ax.set_title('Returns Distribution')
    ax.set_xlabel('Returns')
    ax.set_ylabel('Frequency')
    ax.axvline(x=0, color='r', linestyle='--')
    return fig
