"""Download market data script."""
import sys
sys.path.append('..')

import logging
from src.data.data_loader import DataLoader
from src.utils.helpers import setup_logging, load_yaml_config

setup_logging('INFO')
logger = logging.getLogger(__name__)


def main():
    """Download market data."""
    logger.info("Starting data download...")

    # Load config
    config = load_yaml_config('config/config.yaml')

    # Initialize loader
    loader = DataLoader('config/data_sources.yaml')

    # Get symbols
    universe = config['data']['symbols_universe']
    symbols = loader.get_universe_symbols(universe)
    logger.info(f"Found {len(symbols)} symbols in {universe}")

    # Download data
    data = loader.download_data(
        symbols,
        config['data']['start_date'],
        config['data']['end_date']
    )

    logger.info(f"Downloaded data for {len(data)} symbols")
    logger.info("Data download complete!")


if __name__ == '__main__':
    main()
