"""
Prediction logic for ML models.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, Optional

from .features import MLFeatureBuilder

logger = logging.getLogger(__name__)


class MLPredictor:
    """
    Makes predictions using trained ML models.
    """

    def __init__(self, model, feature_builder: Optional[MLFeatureBuilder] = None):
        """
        Initialize MLPredictor.

        Args:
            model: Trained ML model
            feature_builder: Feature builder instance
        """
        self.model = model
        self.feature_builder = feature_builder or MLFeatureBuilder()

    def predict(
        self,
        df: pd.DataFrame,
        pair_data: Dict,
        return_proba: bool = False
    ) -> pd.Series:
        """
        Make predictions for new data.

        Args:
            df: DataFrame with OHLCV and indicators
            pair_data: Dictionary with pair-specific data
            return_proba: Return probabilities instead of predictions

        Returns:
            Series with predictions or probabilities
        """
        # Build features
        features = self.feature_builder.build_features(df, pair_data)

        # Remove any NaN values
        features = features.dropna()

        if len(features) == 0:
            logger.warning("No valid features for prediction")
            return pd.Series()

        # Make predictions
        if return_proba and self.model.model_type == 'classification':
            predictions = self.model.predict_proba(features)[:, 1]
        else:
            predictions = self.model.predict(features)

        # Return as Series with original index
        return pd.Series(predictions, index=features.index)

    def predict_signal(
        self,
        df: pd.DataFrame,
        pair_data: Dict,
        confidence_threshold: float = 0.6
    ) -> pd.DataFrame:
        """
        Generate trading signals based on ML predictions.

        Args:
            df: DataFrame with OHLCV and indicators
            pair_data: Dictionary with pair-specific data
            confidence_threshold: Minimum confidence for signal

        Returns:
            DataFrame with signals and confidence
        """
        # Get probabilities
        probabilities = self.predict(df, pair_data, return_proba=True)

        if len(probabilities) == 0:
            return pd.DataFrame()

        # Generate signals
        signals = pd.DataFrame(index=probabilities.index)
        signals['ml_probability'] = probabilities
        signals['ml_confidence'] = np.abs(probabilities - 0.5) * 2  # Convert to 0-1 confidence

        # Signal: 1 = long, -1 = short, 0 = no position
        signals['ml_signal'] = 0
        signals.loc[probabilities > confidence_threshold, 'ml_signal'] = 1
        signals.loc[probabilities < (1 - confidence_threshold), 'ml_signal'] = -1

        return signals

    def combine_with_statistical_signals(
        self,
        ml_signals: pd.DataFrame,
        statistical_signals: pd.DataFrame,
        ml_weight: float = 0.5
    ) -> pd.DataFrame:
        """
        Combine ML signals with traditional statistical signals.

        Args:
            ml_signals: DataFrame with ML signals
            statistical_signals: DataFrame with statistical signals
            ml_weight: Weight for ML signals (0 to 1)

        Returns:
            DataFrame with combined signals
        """
        combined = pd.DataFrame(index=ml_signals.index)

        # Weighted combination
        stat_weight = 1 - ml_weight

        if 'ml_signal' in ml_signals.columns and 'stat_signal' in statistical_signals.columns:
            # Align indices
            common_idx = ml_signals.index.intersection(statistical_signals.index)

            combined_signal = (
                ml_weight * ml_signals.loc[common_idx, 'ml_signal'] +
                stat_weight * statistical_signals.loc[common_idx, 'stat_signal']
            )

            # Convert to discrete signal
            combined.loc[common_idx, 'signal'] = 0
            combined.loc[combined_signal > 0.3, 'signal'] = 1
            combined.loc[combined_signal < -0.3, 'signal'] = -1

        # Add confidence metrics
        if 'ml_confidence' in ml_signals.columns:
            combined['ml_confidence'] = ml_signals['ml_confidence']

        if 'zscore' in statistical_signals.columns:
            combined['zscore'] = statistical_signals['zscore']

        return combined

    def evaluate_predictions(
        self,
        predictions: pd.Series,
        actual: pd.Series,
        pair_data: Dict
    ) -> Dict:
        """
        Evaluate prediction performance.

        Args:
            predictions: Predicted values
            actual: Actual values
            pair_data: Pair data for context

        Returns:
            Dictionary with evaluation metrics
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

        # Align indices
        common_idx = predictions.index.intersection(actual.index)
        pred = predictions.loc[common_idx]
        act = actual.loc[common_idx]

        if len(pred) == 0:
            return {}

        # Convert to binary if probabilities
        if pred.max() <= 1.0 and pred.min() >= 0:
            pred_binary = (pred > 0.5).astype(int)
        else:
            pred_binary = pred

        metrics = {
            'accuracy': accuracy_score(act, pred_binary),
            'precision': precision_score(act, pred_binary, zero_division=0),
            'recall': recall_score(act, pred_binary, zero_division=0)
        }

        # Confusion matrix
        cm = confusion_matrix(act, pred_binary)
        metrics['confusion_matrix'] = cm.tolist()

        return metrics
