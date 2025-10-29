"""
Feature engineering module for creating technical indicators and features.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from scipy import stats

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Creates technical indicators and features for ML models.
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize FeatureEngineer.

        Args:
            config: Configuration dictionary with feature parameters
        """
        self.config = config or {}

    def create_all_features(
        self,
        df: pd.DataFrame,
        pair_data: Optional[Dict] = None
    ) -> pd.DataFrame:
        """
        Create all features for a given DataFrame.

        Args:
            df: Input DataFrame with OHLCV data
            pair_data: Optional dictionary with pair-specific data (spread, zscore, etc.)

        Returns:
            DataFrame with all features
        """
        features = df.copy()

        # Technical indicators
        features = self.add_technical_indicators(features)

        # Price-based features
        features = self.add_price_features(features)

        # Volume features
        features = self.add_volume_features(features)

        # Volatility features
        features = self.add_volatility_features(features)

        # Pair-specific features
        if pair_data is not None:
            features = self.add_pair_features(features, pair_data)

        return features

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add standard technical indicators."""
        df = df.copy()

        # RSI
        df = self._add_rsi(df, period=14)
        df = self._add_rsi(df, period=28)

        # MACD
        df = self._add_macd(df)

        # Bollinger Bands
        df = self._add_bollinger_bands(df, period=20)

        # ATR
        df = self._add_atr(df, period=14)

        # Moving Averages
        for period in [5, 10, 20, 50, 200]:
            df[f'sma_{period}'] = df['close'].rolling(window=period).mean()
            df[f'ema_{period}'] = df['close'].ewm(span=period, adjust=False).mean()

        # Moving Average Crossovers
        df['sma_cross_20_50'] = (df['sma_20'] > df['sma_50']).astype(int)
        df['sma_cross_50_200'] = (df['sma_50'] > df['sma_200']).astype(int)

        return df

    def _add_rsi(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Calculate Relative Strength Index."""
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        df[f'rsi_{period}'] = rsi

        return df

    def _add_macd(
        self,
        df: pd.DataFrame,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9
    ) -> pd.DataFrame:
        """Calculate MACD."""
        exp1 = df['close'].ewm(span=fast, adjust=False).mean()
        exp2 = df['close'].ewm(span=slow, adjust=False).mean()

        macd = exp1 - exp2
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        histogram = macd - signal_line

        df['macd'] = macd
        df['macd_signal'] = signal_line
        df['macd_histogram'] = histogram

        return df

    def _add_bollinger_bands(
        self,
        df: pd.DataFrame,
        period: int = 20,
        num_std: float = 2.0
    ) -> pd.DataFrame:
        """Calculate Bollinger Bands."""
        sma = df['close'].rolling(window=period).mean()
        std = df['close'].rolling(window=period).std()

        df['bb_middle'] = sma
        df['bb_upper'] = sma + (std * num_std)
        df['bb_lower'] = sma - (std * num_std)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])

        return df

    def _add_atr(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Calculate Average True Range."""
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())

        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        atr = true_range.rolling(window=period).mean()

        df[f'atr_{period}'] = atr
        df[f'atr_pct'] = atr / df['close']

        return df

    def add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add price-based features."""
        df = df.copy()

        # Returns
        df['returns_1d'] = df['close'].pct_change()
        df['returns_5d'] = df['close'].pct_change(5)
        df['returns_10d'] = df['close'].pct_change(10)
        df['returns_20d'] = df['close'].pct_change(20)

        # Log returns
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))

        # Price momentum
        for period in [5, 10, 20]:
            df[f'momentum_{period}'] = df['close'] / df['close'].shift(period) - 1

        # Price acceleration
        df['acceleration_5'] = df['returns_5d'] - df['returns_5d'].shift(5)

        # High-Low spread
        df['hl_spread'] = (df['high'] - df['low']) / df['close']
        df['hl_spread_ma'] = df['hl_spread'].rolling(window=20).mean()

        # Price relative to moving averages
        for period in [20, 50, 200]:
            df[f'price_to_sma_{period}'] = df['close'] / df[f'sma_{period}'] - 1

        return df

    def add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based features."""
        df = df.copy()

        # Volume moving averages
        df['volume_ma_20'] = df['volume'].rolling(window=20).mean()
        df['volume_ma_50'] = df['volume'].rolling(window=50).mean()

        # Volume ratio
        df['volume_ratio'] = df['volume'] / df['volume_ma_20']

        # On-Balance Volume (OBV)
        df['obv'] = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()

        # Volume-Price Trend (VPT)
        df['vpt'] = (df['volume'] * df['close'].pct_change()).fillna(0).cumsum()

        # Money Flow Index (MFI)
        df = self._add_mfi(df)

        # Dollar volume
        df['dollar_volume'] = df['close'] * df['volume']
        df['dollar_volume_ma'] = df['dollar_volume'].rolling(window=20).mean()

        return df

    def _add_mfi(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Calculate Money Flow Index."""
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        money_flow = typical_price * df['volume']

        positive_flow = money_flow.where(typical_price > typical_price.shift(1), 0)
        negative_flow = money_flow.where(typical_price < typical_price.shift(1), 0)

        positive_mf = positive_flow.rolling(window=period).sum()
        negative_mf = negative_flow.rolling(window=period).sum()

        mfi = 100 - (100 / (1 + positive_mf / negative_mf))
        df['mfi'] = mfi

        return df

    def add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility features."""
        df = df.copy()

        # Historical volatility
        for period in [10, 20, 60]:
            df[f'volatility_{period}'] = df['returns_1d'].rolling(window=period).std() * np.sqrt(252)

        # Parkinson volatility (using high-low)
        df['parkinson_vol'] = np.sqrt(
            (np.log(df['high'] / df['low']) ** 2).rolling(window=20).mean() / (4 * np.log(2))
        ) * np.sqrt(252)

        # Volatility ratio
        df['vol_ratio'] = df['volatility_10'] / df['volatility_60']

        return df

    def add_pair_features(self, df: pd.DataFrame, pair_data: Dict) -> pd.DataFrame:
        """
        Add pair-specific features.

        Args:
            df: DataFrame with price data
            pair_data: Dictionary containing pair-specific data (spread, zscore, etc.)
        """
        df = df.copy()

        # Add spread and z-score if available
        if 'spread' in pair_data:
            df['spread'] = pair_data['spread']
            df['spread_ma'] = df['spread'].rolling(window=20).mean()
            df['spread_std'] = df['spread'].rolling(window=20).std()

        if 'zscore' in pair_data:
            df['zscore'] = pair_data['zscore']
            df['zscore_abs'] = np.abs(df['zscore'])

            # Z-score momentum
            df['zscore_change'] = df['zscore'].diff()
            df['zscore_momentum'] = df['zscore'].diff(5)

        # Half-life
        if 'half_life' in pair_data:
            df['half_life'] = pair_data['half_life']

        # Cointegration p-value
        if 'coint_pvalue' in pair_data:
            df['coint_pvalue'] = pair_data['coint_pvalue']

        # Correlation
        if 'correlation' in pair_data:
            df['correlation'] = pair_data['correlation']
            df['correlation_ma'] = df['correlation'].rolling(window=20).mean()

        return df

    def create_lagged_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        lags: List[int]
    ) -> pd.DataFrame:
        """
        Create lagged versions of specified features.

        Args:
            df: Input DataFrame
            columns: Columns to lag
            lags: List of lag periods

        Returns:
            DataFrame with lagged features
        """
        df = df.copy()

        for col in columns:
            if col in df.columns:
                for lag in lags:
                    df[f'{col}_lag_{lag}'] = df[col].shift(lag)

        return df

    def create_rolling_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        windows: List[int],
        operations: List[str] = ['mean', 'std', 'min', 'max']
    ) -> pd.DataFrame:
        """
        Create rolling statistics for specified features.

        Args:
            df: Input DataFrame
            columns: Columns to calculate rolling stats for
            windows: Rolling window sizes
            operations: Statistics to calculate

        Returns:
            DataFrame with rolling features
        """
        df = df.copy()

        for col in columns:
            if col not in df.columns:
                continue

            for window in windows:
                for op in operations:
                    if op == 'mean':
                        df[f'{col}_rolling_{window}_mean'] = df[col].rolling(window).mean()
                    elif op == 'std':
                        df[f'{col}_rolling_{window}_std'] = df[col].rolling(window).std()
                    elif op == 'min':
                        df[f'{col}_rolling_{window}_min'] = df[col].rolling(window).min()
                    elif op == 'max':
                        df[f'{col}_rolling_{window}_max'] = df[col].rolling(window).max()
                    elif op == 'skew':
                        df[f'{col}_rolling_{window}_skew'] = df[col].rolling(window).skew()
                    elif op == 'kurt':
                        df[f'{col}_rolling_{window}_kurt'] = df[col].rolling(window).kurt()

        return df

    def select_features(
        self,
        df: pd.DataFrame,
        feature_list: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Select specific features from DataFrame.

        Args:
            df: Input DataFrame
            feature_list: List of features to select (if None, return all non-OHLCV columns)

        Returns:
            DataFrame with selected features
        """
        if feature_list is None:
            # Return all columns except basic OHLCV
            exclude_cols = ['open', 'high', 'low', 'close', 'volume', 'symbol']
            feature_list = [col for col in df.columns if col not in exclude_cols]

        return df[feature_list]

    def handle_missing_features(
        self,
        df: pd.DataFrame,
        method: str = 'drop_rows'
    ) -> pd.DataFrame:
        """
        Handle missing values in feature matrix.

        Args:
            df: Feature DataFrame
            method: 'drop_rows', 'forward_fill', or 'zero'

        Returns:
            DataFrame with missing values handled
        """
        df = df.copy()

        if method == 'drop_rows':
            df = df.dropna()
        elif method == 'forward_fill':
            df = df.fillna(method='ffill').fillna(method='bfill')
        elif method == 'zero':
            df = df.fillna(0)
        else:
            raise ValueError(f"Unknown method: {method}")

        return df
