"""Walk-forward optimization to avoid overfitting."""
import logging
import pandas as pd
import numpy as np
from typing import Dict, List
from .backtest_engine import BacktestEngine

logger = logging.getLogger(__name__)


class WalkForwardOptimizer:
    """Performs walk-forward optimization."""

    def __init__(self, config: Dict):
        self.config = config
        self.train_period = config.get('train_period', 252)
        self.test_period = config.get('test_period', 63)
        self.step_size = config.get('step_size', 21)

    def run_walk_forward(
        self,
        strategy_class,
        prices1: pd.Series,
        prices2: pd.Series,
        pair_info: Dict,
        param_grid: Dict
    ) -> Dict:
        """Run walk-forward optimization."""
        logger.info("Starting walk-forward optimization")

        results = []
        current_idx = 0
        total_len = len(prices1)

        while current_idx + self.train_period + self.test_period <= total_len:
            # Define train and test windows
            train_start = current_idx
            train_end = current_idx + self.train_period
            test_start = train_end
            test_end = test_start + self.test_period

            train_prices1 = prices1.iloc[train_start:train_end]
            train_prices2 = prices2.iloc[train_start:train_end]
            test_prices1 = prices1.iloc[test_start:test_end]
            test_prices2 = prices2.iloc[test_start:test_end]

            logger.info(f"Train: {train_prices1.index[0]} to {train_prices1.index[-1]}")
            logger.info(f"Test: {test_prices1.index[0]} to {test_prices1.index[-1]}")

            # Optimize on training data
            best_params = self._optimize_params(
                strategy_class, train_prices1, train_prices2, pair_info, param_grid
            )

            # Test on out-of-sample data
            strategy = strategy_class(best_params)
            backtest_engine = BacktestEngine(self.config)

            # Generate signals for test period
            # This is simplified - in practice you'd use full data pipeline
            test_results = backtest_engine.run_backtest(
                strategy, test_prices1, test_prices2, pd.DataFrame(), pair_info
            )

            results.append({
                'train_start': train_prices1.index[0],
                'train_end': train_prices1.index[-1],
                'test_start': test_prices1.index[0],
                'test_end': test_prices1.index[-1],
                'best_params': best_params,
                'test_results': test_results
            })

            current_idx += self.step_size

        # Aggregate results
        return self._aggregate_results(results)

    def _optimize_params(
        self,
        strategy_class,
        prices1: pd.Series,
        prices2: pd.Series,
        pair_info: Dict,
        param_grid: Dict
    ) -> Dict:
        """Optimize parameters on training data."""
        # Simplified - just return default params
        # In practice, would grid search over param_grid
        return self.config

    def _aggregate_results(self, results: List[Dict]) -> Dict:
        """Aggregate walk-forward results."""
        test_returns = [r['test_results'].get('total_return', 0) for r in results if 'test_results' in r]

        return {
            'n_windows': len(results),
            'avg_test_return': np.mean(test_returns) if test_returns else 0,
            'std_test_return': np.std(test_returns) if test_returns else 0,
            'all_results': results
        }
