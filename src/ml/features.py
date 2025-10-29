"""
ML feature definitions and preparation for pairs trading.
"""

import logging
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


class MLFeatureBuilder:
    """
    Builds and manages features for ML models.
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize MLFeatureBuilder.

        Args:
            config: Configuration dictionary with feature parameters
        """
        self.config = config or {}
        self.feature_names = []

    def build_features(
        self,
        df: pd.DataFrame,
        pair_data: Dict,
        include_features: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Build complete feature set for ML model.

        Args:
            df: DataFrame with OHLCV and technical indicators
            pair_data: Dictionary with pair-specific data (spread, zscore, etc.)
            include_features: List of feature categories to include

        Returns:
            DataFrame with ML features
        """
        if include_features is None:
            include_features = ['technical', 'statistical', 'market']

        features = pd.DataFrame(index=df.index)

        # Statistical features (spread, zscore, etc.)
        if 'statistical' in include_features:
            features = self._add_statistical_features(features, pair_data)

        # Technical indicators
        if 'technical' in include_features:
            features = self._add_technical_features(features, df)

        # Market features
        if 'market' in include_features:
            features = self._add_market_features(features, df)

        # Interaction features
        features = self._add_interaction_features(features)

        # Store feature names
        self.feature_names = features.columns.tolist()

        return features

    def _add_statistical_features(
        self,
        features: pd.DataFrame,
        pair_data: Dict
    ) -> pd.DataFrame:
        """Add spread and cointegration-related features."""
        if 'zscore' in pair_data:
            zscore = pair_data['zscore']
            features['zscore'] = zscore
            features['zscore_abs'] = np.abs(zscore)
            features['zscore_squared'] = zscore ** 2

            # Z-score changes
            features['zscore_change_1d'] = zscore.diff(1)
            features['zscore_change_5d'] = zscore.diff(5)

            # Z-score momentum
            features['zscore_momentum'] = zscore.diff(5)

            # Z-score mean reversion signal
            features['zscore_mean_reversion'] = -zscore  # Negative z-score suggests long

        if 'spread' in pair_data:
            spread = pair_data['spread']
            features['spread'] = spread

            # Spread changes
            features['spread_change_1d'] = spread.pct_change(1)
            features['spread_change_5d'] = spread.pct_change(5)

            # Spread volatility
            features['spread_volatility'] = spread.rolling(20).std()

        if 'half_life' in pair_data:
            features['half_life'] = pair_data['half_life']

        if 'correlation' in pair_data:
            features['correlation'] = pair_data['correlation']

        return features

    def _add_technical_features(
        self,
        features: pd.DataFrame,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """Add technical indicator features."""
        # RSI features
        if 'rsi_14' in df.columns:
            features['rsi_14'] = df['rsi_14']
            features['rsi_overbought'] = (df['rsi_14'] > 70).astype(int)
            features['rsi_oversold'] = (df['rsi_14'] < 30).astype(int)

        # MACD features
        if 'macd_histogram' in df.columns:
            features['macd_histogram'] = df['macd_histogram']
            features['macd_signal'] = (df['macd_histogram'] > 0).astype(int)

        # Bollinger Bands
        if 'bb_position' in df.columns:
            features['bb_position'] = df['bb_position']
            features['bb_width'] = df['bb_width']

        # ATR (volatility)
        if 'atr_pct' in df.columns:
            features['atr_pct'] = df['atr_pct']

        # Volume features
        if 'volume_ratio' in df.columns:
            features['volume_ratio'] = df['volume_ratio']

        # Price momentum
        if 'momentum_10' in df.columns:
            features['momentum_10'] = df['momentum_10']

        # Moving average crossovers
        if 'sma_cross_20_50' in df.columns:
            features['sma_cross_20_50'] = df['sma_cross_20_50']

        return features

    def _add_market_features(
        self,
        features: pd.DataFrame,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """Add market-related features."""
        # Volatility regime
        if 'volatility_20' in df.columns:
            features['volatility_20'] = df['volatility_20']
            vol_ma = df['volatility_20'].rolling(60).mean()
            features['volatility_regime'] = (df['volatility_20'] > vol_ma).astype(int)

        # Returns
        if 'returns_1d' in df.columns:
            features['returns_1d'] = df['returns_1d']

        return features

    def _add_interaction_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Add interaction features between different signals."""
        if 'zscore' in features.columns and 'rsi_14' in features.columns:
            features['zscore_rsi_interaction'] = features['zscore'] * (features['rsi_14'] - 50)

        if 'zscore' in features.columns and 'volatility_20' in features.columns:
            features['zscore_vol_interaction'] = features['zscore'] * features['volatility_20']

        return features

    def create_labels(
        self,
        df: pd.DataFrame,
        pair_data: Dict,
        horizon: int = 5,
        method: str = 'binary'
    ) -> pd.Series:
        """
        Create target labels for supervised learning.

        Args:
            df: DataFrame with price data
            pair_data: Dictionary with pair data including spread
            horizon: Forward-looking horizon in periods
            method: 'binary' (profit/loss) or 'regression' (actual return)

        Returns:
            Series with labels
        """
        if 'spread' not in pair_data:
            raise ValueError("Spread data required for label creation")

        spread = pair_data['spread']

        if method == 'binary':
            # Binary classification: will spread mean-revert profitably?
            # Calculate future spread change
            future_spread_change = spread.shift(-horizon) - spread

            # Current position: if zscore > 0, we're short spread
            # if zscore < 0, we're long spread
            zscore = pair_data.get('zscore', pd.Series(0, index=spread.index))

            # Profit if spread mean-reverts toward zero
            # Long spread (zscore < 0): profit if spread increases
            # Short spread (zscore > 0): profit if spread decreases
            expected_direction = -np.sign(zscore)
            actual_direction = np.sign(future_spread_change)

            labels = (expected_direction == actual_direction).astype(int)

        elif method == 'regression':
            # Regression: predict actual spread change
            labels = spread.shift(-horizon) - spread

        else:
            raise ValueError(f"Unknown method: {method}")

        return labels

    def prepare_train_test_split(
        self,
        features: pd.DataFrame,
        labels: pd.Series,
        train_pct: float = 0.8,
        handle_missing: str = 'drop'
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Prepare training and testing sets.

        Args:
            features: Feature DataFrame
            labels: Labels Series
            train_pct: Percentage for training
            handle_missing: How to handle missing values ('drop' or 'fill')

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        # Combine features and labels
        data = features.copy()
        data['label'] = labels

        # Handle missing values
        if handle_missing == 'drop':
            data = data.dropna()
        elif handle_missing == 'fill':
            data = data.fillna(method='ffill').fillna(0)

        # Split chronologically
        split_idx = int(len(data) * train_pct)

        train = data.iloc[:split_idx]
        test = data.iloc[split_idx:]

        X_train = train.drop('label', axis=1)
        y_train = train['label']
        X_test = test.drop('label', axis=1)
        y_test = test['label']

        logger.info(f"Train set: {len(X_train)} samples, Test set: {len(X_test)} samples")

        return X_train, X_test, y_train, y_test

    def get_feature_importance(
        self,
        model,
        feature_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Get feature importance from trained model.

        Args:
            model: Trained model with feature_importances_ attribute
            feature_names: List of feature names

        Returns:
            DataFrame with feature importances
        """
        if feature_names is None:
            feature_names = self.feature_names

        if not hasattr(model, 'feature_importances_'):
            logger.warning("Model does not have feature_importances_ attribute")
            return pd.DataFrame()

        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)

        return importance_df

    def select_top_features(
        self,
        features: pd.DataFrame,
        importance_df: pd.DataFrame,
        top_n: int = 20
    ) -> pd.DataFrame:
        """
        Select top N most important features.

        Args:
            features: Feature DataFrame
            importance_df: DataFrame with feature importances
            top_n: Number of top features to select

        Returns:
            DataFrame with selected features
        """
        top_features = importance_df.head(top_n)['feature'].tolist()
        return features[top_features]
