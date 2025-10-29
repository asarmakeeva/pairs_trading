"""
Data loading module for fetching market data from various sources.
"""

import logging
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Union
import yaml
import os
from pathlib import Path

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Handles data fetching from various sources (yfinance, Alpaca, Polygon, etc.)
    """

    def __init__(self, config_path: str = "config/data_sources.yaml"):
        """
        Initialize DataLoader with configuration.

        Args:
            config_path: Path to data sources configuration file
        """
        self.config = self._load_config(config_path)
        self.provider = self.config.get('primary_source', {}).get('provider', 'yfinance')
        self.cache_dir = Path(self.config.get('cache', {}).get('cache_dir', 'data/cache'))
        self.cache_enabled = self.config.get('cache', {}).get('enabled', True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            logger.warning(f"Config file not found: {config_path}. Using defaults.")
            return {}

    def download_data(
        self,
        symbols: List[str],
        start_date: str,
        end_date: str,
        interval: str = '1d'
    ) -> Dict[str, pd.DataFrame]:
        """
        Download OHLCV data for multiple symbols.

        Args:
            symbols: List of stock symbols
            start_date: Start date (YYYY-MM-DD)
            end_date: End date (YYYY-MM-DD)
            interval: Data interval (1d, 1h, etc.)

        Returns:
            Dictionary mapping symbols to DataFrames with OHLCV data
        """
        logger.info(f"Downloading data for {len(symbols)} symbols from {start_date} to {end_date}")

        data = {}
        failed_symbols = []

        for symbol in symbols:
            try:
                # Check cache first
                if self.cache_enabled:
                    cached_data = self._load_from_cache(symbol, start_date, end_date, interval)
                    if cached_data is not None:
                        data[symbol] = cached_data
                        continue

                # Download from source
                df = self._download_symbol(symbol, start_date, end_date, interval)

                if df is not None and not df.empty:
                    data[symbol] = df
                    # Cache the data
                    if self.cache_enabled:
                        self._save_to_cache(symbol, df, start_date, end_date, interval)
                else:
                    failed_symbols.append(symbol)

            except Exception as e:
                logger.error(f"Error downloading {symbol}: {str(e)}")
                failed_symbols.append(symbol)

        if failed_symbols:
            logger.warning(f"Failed to download data for: {failed_symbols}")

        logger.info(f"Successfully downloaded data for {len(data)} symbols")
        return data

    def _download_symbol(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: str = '1d'
    ) -> Optional[pd.DataFrame]:
        """Download data for a single symbol using the configured provider."""
        if self.provider == 'yfinance':
            return self._download_yfinance(symbol, start_date, end_date, interval)
        else:
            logger.error(f"Provider {self.provider} not implemented yet")
            return None

    def _download_yfinance(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: str = '1d'
    ) -> Optional[pd.DataFrame]:
        """Download data using yfinance."""
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(start=start_date, end=end_date, interval=interval)

            if df.empty:
                logger.warning(f"No data returned for {symbol}")
                return None

            # Standardize column names
            df.columns = [col.lower() for col in df.columns]

            # Add symbol column
            df['symbol'] = symbol

            return df

        except Exception as e:
            logger.error(f"Error downloading {symbol} from yfinance: {str(e)}")
            return None

    def _load_from_cache(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: str
    ) -> Optional[pd.DataFrame]:
        """Load data from cache if available and not expired."""
        cache_file = self.cache_dir / f"{symbol}_{start_date}_{end_date}_{interval}.parquet"

        if not cache_file.exists():
            return None

        try:
            # Check if cache is expired
            cache_expiry = self.config.get('cache', {}).get('cache_expiry', 86400)
            file_age = datetime.now().timestamp() - cache_file.stat().st_mtime

            if file_age > cache_expiry:
                logger.debug(f"Cache expired for {symbol}")
                return None

            df = pd.read_parquet(cache_file)
            logger.debug(f"Loaded {symbol} from cache")
            return df

        except Exception as e:
            logger.error(f"Error loading cache for {symbol}: {str(e)}")
            return None

    def _save_to_cache(
        self,
        symbol: str,
        df: pd.DataFrame,
        start_date: str,
        end_date: str,
        interval: str
    ) -> None:
        """Save data to cache."""
        cache_file = self.cache_dir / f"{symbol}_{start_date}_{end_date}_{interval}.parquet"

        try:
            df.to_parquet(cache_file)
            logger.debug(f"Saved {symbol} to cache")
        except Exception as e:
            logger.error(f"Error saving cache for {symbol}: {str(e)}")

    def get_universe_symbols(self, universe: str = "sp500") -> List[str]:
        """
        Get list of symbols for a given universe.

        Args:
            universe: Universe name (sp500, nasdaq100, custom)

        Returns:
            List of stock symbols
        """
        if universe.lower() == "sp500":
            return self._get_sp500_symbols()
        elif universe.lower() == "nasdaq100":
            return self._get_nasdaq100_symbols()
        else:
            # Return custom universe from config
            custom = self.config.get('universe', {}).get('custom', {})
            return custom.get(universe, [])

    def _get_sp500_symbols(self) -> List[str]:
        """Get S&P 500 symbols from Wikipedia."""
        try:
            url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
            tables = pd.read_html(url)
            df = tables[0]
            symbols = df['Symbol'].tolist()
            # Clean symbols (remove dots, etc.)
            symbols = [s.replace('.', '-') for s in symbols]
            logger.info(f"Fetched {len(symbols)} S&P 500 symbols")
            return symbols
        except Exception as e:
            logger.error(f"Error fetching S&P 500 symbols: {str(e)}")
            return []

    def _get_nasdaq100_symbols(self) -> List[str]:
        """Get NASDAQ 100 symbols from Wikipedia."""
        try:
            url = "https://en.wikipedia.org/wiki/Nasdaq-100"
            tables = pd.read_html(url)
            df = tables[4]  # The constituent table
            symbols = df['Ticker'].tolist()
            logger.info(f"Fetched {len(symbols)} NASDAQ 100 symbols")
            return symbols
        except Exception as e:
            logger.error(f"Error fetching NASDAQ 100 symbols: {str(e)}")
            return []

    def get_index_data(
        self,
        index_symbol: str,
        start_date: str,
        end_date: str
    ) -> Optional[pd.DataFrame]:
        """
        Get index data (e.g., S&P 500, VIX).

        Args:
            index_symbol: Index symbol (^GSPC, ^VIX, etc.)
            start_date: Start date
            end_date: End date

        Returns:
            DataFrame with index data
        """
        return self._download_symbol(index_symbol, start_date, end_date)

    def filter_universe(
        self,
        data: Dict[str, pd.DataFrame],
        min_price: float = 5.0,
        max_price: float = 1000.0,
        min_volume: int = 1000000,
        min_data_points: int = 252
    ) -> Dict[str, pd.DataFrame]:
        """
        Filter universe based on price, volume, and data quality criteria.

        Args:
            data: Dictionary of symbol -> DataFrame
            min_price: Minimum average price
            max_price: Maximum average price
            min_volume: Minimum average volume
            min_data_points: Minimum required data points

        Returns:
            Filtered dictionary of data
        """
        filtered_data = {}

        for symbol, df in data.items():
            # Check data points
            if len(df) < min_data_points:
                logger.debug(f"Skipping {symbol}: insufficient data points ({len(df)})")
                continue

            # Check price range
            avg_price = df['close'].mean()
            if avg_price < min_price or avg_price > max_price:
                logger.debug(f"Skipping {symbol}: price out of range ({avg_price:.2f})")
                continue

            # Check volume
            avg_volume = df['volume'].mean()
            if avg_volume < min_volume:
                logger.debug(f"Skipping {symbol}: low volume ({avg_volume:.0f})")
                continue

            filtered_data[symbol] = df

        logger.info(f"Filtered universe: {len(filtered_data)}/{len(data)} symbols passed")
        return filtered_data
