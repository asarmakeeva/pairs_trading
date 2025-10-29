"""Run backtest script."""
import sys
sys.path.append('..')

import logging
from src.statistical.pairs_selection import PairsSelector
from src.strategy.pairs_strategy import PairsStrategy
from src.backtesting.backtest_engine import BacktestEngine
from src.utils.helpers import setup_logging, load_yaml_config, save_json

setup_logging('INFO')
logger = logging.getLogger(__name__)


def main():
    """Run backtest on identified pairs."""
    logger.info("Starting backtest...")

    # Load configurations
    config = load_yaml_config('config/config.yaml')
    trading_params = load_yaml_config('config/trading_params.yaml')

    # Load pairs
    selector = PairsSelector()
    pairs = selector.load_pairs('data/pairs/identified_pairs.json')
    logger.info(f"Loaded {len(pairs)} pairs")

    # Run backtest for each pair
    all_results = []

    for i, pair in enumerate(pairs[:10]):  # Backtest first 10 pairs
        logger.info(f"Backtesting pair {i+1}/{min(10, len(pairs))}: {pair['symbol1']}-{pair['symbol2']}")

        # Initialize strategy and engine
        strategy = PairsStrategy(trading_params['strategy'])
        engine = BacktestEngine(config['backtesting'])

        # Note: In full implementation, you would load price data and signals here
        # results = engine.run_backtest(strategy, prices1, prices2, signals, pair)
        # all_results.append(results)

    logger.info("Backtest complete!")
    # save_json(all_results, 'results/backtests/backtest_results.json')


if __name__ == '__main__':
    main()
