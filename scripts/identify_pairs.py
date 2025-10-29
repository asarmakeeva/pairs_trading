"""Identify cointegrated pairs script."""
import sys
sys.path.append('..')

import logging
from src.data.data_loader import DataLoader
from src.data.preprocessor import DataPreprocessor
from src.statistical.pairs_selection import PairsSelector
from src.utils.helpers import setup_logging, load_yaml_config

setup_logging('INFO')
logger = logging.getLogger(__name__)


def main():
    """Identify trading pairs."""
    logger.info("Starting pairs identification...")

    # Load configs
    config = load_yaml_config('config/config.yaml')
    trading_params = load_yaml_config('config/trading_params.yaml')

    # Load data
    loader = DataLoader('config/data_sources.yaml')
    symbols = loader.get_universe_symbols(config['data']['symbols_universe'])[:100]
    data = loader.download_data(symbols, config['data']['start_date'], config['data']['end_date'])

    # Preprocess
    preprocessor = DataPreprocessor()
    clean_data = preprocessor.preprocess_data(data)
    prices = preprocessor.create_price_matrix(clean_data)

    # Find pairs
    selector = PairsSelector(
        method=config['pairs_selection']['method'],
        confidence_level=config['pairs_selection']['confidence_level'],
        min_correlation=config['pairs_selection']['min_correlation']
    )

    pairs = selector.find_pairs(prices, max_pairs=config['pairs_selection']['max_pairs'])

    # Save pairs
    selector.save_pairs(pairs, 'data/pairs/identified_pairs.json')
    logger.info(f"Identified and saved {len(pairs)} pairs")


if __name__ == '__main__':
    main()
