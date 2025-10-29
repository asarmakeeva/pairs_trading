"""
Data preprocessing module for cleaning and preparing market data.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from scipy import stats

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Handles data cleaning, normalization, and preprocessing.
    """

    def __init__(self, max_missing_pct: float = 0.05, outlier_threshold: float = 5.0):
        """
        Initialize DataPreprocessor.

        Args:
            max_missing_pct: Maximum allowed percentage of missing data
            outlier_threshold: Standard deviations for outlier detection
        """
        self.max_missing_pct = max_missing_pct
        self.outlier_threshold = outlier_threshold

    def preprocess_data(
        self,
        data: Dict[str, pd.DataFrame],
        handle_missing: str = 'forward_fill',
        remove_outliers: bool = True,
        align_dates: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """
        Preprocess all data in the dictionary.

        Args:
            data: Dictionary of symbol -> DataFrame
            handle_missing: Method to handle missing data ('forward_fill', 'drop', 'interpolate')
            remove_outliers: Whether to remove or cap outliers
            align_dates: Whether to align all series to common dates

        Returns:
            Preprocessed data dictionary
        """
        logger.info(f"Preprocessing {len(data)} symbols")

        # Step 1: Clean individual series
        cleaned_data = {}
        for symbol, df in data.items():
            try:
                df_clean = self._clean_series(df, symbol, handle_missing, remove_outliers)
                if df_clean is not None:
                    cleaned_data[symbol] = df_clean
            except Exception as e:
                logger.error(f"Error preprocessing {symbol}: {str(e)}")

        # Step 2: Align dates if requested
        if align_dates and cleaned_data:
            cleaned_data = self._align_dates(cleaned_data)

        logger.info(f"Preprocessing complete: {len(cleaned_data)} symbols retained")
        return cleaned_data

    def _clean_series(
        self,
        df: pd.DataFrame,
        symbol: str,
        handle_missing: str,
        remove_outliers: bool
    ) -> Optional[pd.DataFrame]:
        """Clean a single time series."""
        df = df.copy()

        # Check missing data
        missing_pct = df.isnull().sum().sum() / (len(df) * len(df.columns))
        if missing_pct > self.max_missing_pct:
            logger.warning(f"Skipping {symbol}: too much missing data ({missing_pct:.2%})")
            return None

        # Handle missing data
        if handle_missing == 'forward_fill':
            df = df.fillna(method='ffill').fillna(method='bfill')
        elif handle_missing == 'interpolate':
            df = df.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
        elif handle_missing == 'drop':
            df = df.dropna()

        # Remove or cap outliers
        if remove_outliers:
            df = self._handle_outliers(df)

        # Validate data integrity
        if not self._validate_data(df, symbol):
            return None

        return df

    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect and handle outliers using z-score method.
        """
        df = df.copy()
        numeric_columns = ['open', 'high', 'low', 'close', 'volume']

        for col in numeric_columns:
            if col not in df.columns:
                continue

            # Calculate returns for price columns
            if col in ['open', 'high', 'low', 'close']:
                returns = df[col].pct_change()
                z_scores = np.abs(stats.zscore(returns.dropna()))

                # Cap extreme returns
                outlier_mask = z_scores > self.outlier_threshold
                if outlier_mask.any():
                    # Replace outliers with median of recent values
                    median_return = returns.rolling(window=20, center=True).median()
                    returns[outlier_mask] = median_return[outlier_mask]

                    # Reconstruct prices
                    df[col] = df[col].iloc[0] * (1 + returns).cumprod()

            elif col == 'volume':
                # Handle volume outliers differently
                z_scores = np.abs(stats.zscore(df[col].dropna()))
                outlier_mask = z_scores > self.outlier_threshold
                if outlier_mask.any():
                    # Replace with rolling median
                    median_volume = df[col].rolling(window=20, center=True).median()
                    df.loc[outlier_mask, col] = median_volume[outlier_mask]

        return df

    def _validate_data(self, df: pd.DataFrame, symbol: str) -> bool:
        """
        Validate data integrity.
        """
        # Check for negative prices
        price_cols = ['open', 'high', 'low', 'close']
        for col in price_cols:
            if col in df.columns and (df[col] <= 0).any():
                logger.warning(f"Skipping {symbol}: negative or zero prices")
                return False

        # Check high >= low
        if 'high' in df.columns and 'low' in df.columns:
            if (df['high'] < df['low']).any():
                logger.warning(f"Skipping {symbol}: high < low")
                return False

        # Check for infinite values
        if np.isinf(df.select_dtypes(include=[np.number])).any().any():
            logger.warning(f"Skipping {symbol}: infinite values detected")
            return False

        return True

    def _align_dates(self, data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """
        Align all series to common dates.
        """
        # Find common date range
        all_dates = [df.index for df in data.values()]
        common_dates = all_dates[0]

        for dates in all_dates[1:]:
            common_dates = common_dates.intersection(dates)

        if len(common_dates) == 0:
            logger.error("No common dates found across all series")
            return data

        logger.info(f"Aligning to {len(common_dates)} common dates")

        # Reindex all series
        aligned_data = {}
        for symbol, df in data.items():
            aligned_data[symbol] = df.loc[common_dates]

        return aligned_data

    def create_price_matrix(
        self,
        data: Dict[str, pd.DataFrame],
        price_col: str = 'close'
    ) -> pd.DataFrame:
        """
        Create a matrix of prices with symbols as columns.

        Args:
            data: Dictionary of symbol -> DataFrame
            price_col: Price column to use

        Returns:
            DataFrame with dates as index and symbols as columns
        """
        price_data = {}
        for symbol, df in data.items():
            if price_col in df.columns:
                price_data[symbol] = df[price_col]

        return pd.DataFrame(price_data)

    def calculate_returns(
        self,
        prices: pd.DataFrame,
        method: str = 'simple'
    ) -> pd.DataFrame:
        """
        Calculate returns from prices.

        Args:
            prices: DataFrame of prices
            method: 'simple' or 'log'

        Returns:
            DataFrame of returns
        """
        if method == 'simple':
            returns = prices.pct_change()
        elif method == 'log':
            returns = np.log(prices / prices.shift(1))
        else:
            raise ValueError(f"Unknown method: {method}")

        return returns.dropna()

    def normalize_prices(
        self,
        prices: pd.DataFrame,
        method: str = 'first'
    ) -> pd.DataFrame:
        """
        Normalize prices to a common starting point.

        Args:
            prices: DataFrame of prices
            method: 'first' (divide by first value) or 'zscore'

        Returns:
            Normalized prices
        """
        if method == 'first':
            return prices / prices.iloc[0]
        elif method == 'zscore':
            return (prices - prices.mean()) / prices.std()
        else:
            raise ValueError(f"Unknown method: {method}")

    def split_train_test(
        self,
        data: pd.DataFrame,
        train_pct: float = 0.8
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into training and testing sets.

        Args:
            data: Input DataFrame
            train_pct: Percentage of data for training

        Returns:
            Tuple of (train_data, test_data)
        """
        split_idx = int(len(data) * train_pct)
        train = data.iloc[:split_idx]
        test = data.iloc[split_idx:]

        logger.info(f"Split data: {len(train)} train, {len(test)} test")
        return train, test

    def get_sector_mapping(self, symbols: List[str]) -> Dict[str, str]:
        """
        Get sector mapping for symbols (placeholder - would need real implementation).

        Args:
            symbols: List of symbols

        Returns:
            Dictionary mapping symbol to sector
        """
        # This would need to fetch real sector data from yfinance or another source
        # For now, return empty dict
        logger.warning("Sector mapping not implemented - returning empty dict")
        return {}

    def filter_by_liquidity(
        self,
        data: Dict[str, pd.DataFrame],
        min_avg_volume: int = 1000000,
        min_avg_dollar_volume: float = 10000000
    ) -> Dict[str, pd.DataFrame]:
        """
        Filter symbols by liquidity criteria.

        Args:
            data: Dictionary of symbol -> DataFrame
            min_avg_volume: Minimum average daily volume
            min_avg_dollar_volume: Minimum average dollar volume

        Returns:
            Filtered data dictionary
        """
        filtered = {}

        for symbol, df in data.items():
            avg_volume = df['volume'].mean()
            avg_dollar_volume = (df['close'] * df['volume']).mean()

            if avg_volume >= min_avg_volume and avg_dollar_volume >= min_avg_dollar_volume:
                filtered[symbol] = df
            else:
                logger.debug(f"Filtered out {symbol}: low liquidity")

        logger.info(f"Liquidity filter: {len(filtered)}/{len(data)} symbols retained")
        return filtered
