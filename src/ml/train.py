"""
Training pipeline for ML models.
"""

import logging
import pandas as pd
import numpy as np
from typing import Dict, Optional
from pathlib import Path

from .models import create_model
from .features import MLFeatureBuilder

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Manages the ML model training pipeline.
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize ModelTrainer.

        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.model = None
        self.feature_builder = MLFeatureBuilder(config)

    def train_model(
        self,
        df: pd.DataFrame,
        pair_data: Dict,
        model_type: str = 'xgboost',
        task_type: str = 'classification',
        val_split: float = 0.2,
        **model_params
    ) -> Dict:
        """
        Train ML model for pair trading.

        Args:
            df: DataFrame with OHLCV and indicators
            pair_data: Dictionary with pair-specific data
            model_type: 'xgboost' or 'random_forest'
            task_type: 'classification' or 'regression'
            val_split: Validation split ratio
            **model_params: Model-specific parameters

        Returns:
            Dictionary with training results
        """
        logger.info(f"Starting model training: {model_type} ({task_type})")

        # Build features
        features = self.feature_builder.build_features(df, pair_data)

        # Create labels
        labels = self.feature_builder.create_labels(df, pair_data, method='binary' if task_type == 'classification' else 'regression')

        # Prepare train/validation/test split
        X_train, X_test, y_train, y_test = self.feature_builder.prepare_train_test_split(
            features, labels, train_pct=0.8 - val_split
        )

        # Further split train into train and validation
        if val_split > 0:
            val_size = int(len(X_train) * val_split)
            X_val = X_train.iloc[-val_size:]
            y_val = y_train.iloc[-val_size:]
            X_train = X_train.iloc[:-val_size]
            y_train = y_train.iloc[:-val_size]
        else:
            X_val, y_val = None, None

        # Create and train model
        self.model = create_model(model_type, task_type, **model_params)

        if model_type == 'xgboost' and X_val is not None:
            self.model.train(X_train, y_train, X_val, y_val)
        else:
            self.model.train(X_train, y_train)

        # Evaluate on all sets
        train_metrics = self.model.evaluate(X_train, y_train)
        test_metrics = self.model.evaluate(X_test, y_test)

        results = {
            'model_type': model_type,
            'task_type': task_type,
            'train_metrics': train_metrics,
            'test_metrics': test_metrics,
            'n_features': len(features.columns),
            'n_train_samples': len(X_train),
            'n_test_samples': len(X_test)
        }

        if X_val is not None:
            val_metrics = self.model.evaluate(X_val, y_val)
            results['val_metrics'] = val_metrics
            results['n_val_samples'] = len(X_val)

        # Feature importance
        importance_df = self.feature_builder.get_feature_importance(self.model.model)
        results['feature_importance'] = importance_df

        logger.info("Training complete")
        logger.info(f"Test metrics: {test_metrics}")

        return results

    def save_model(self, filepath: str) -> None:
        """Save trained model."""
        if self.model is None:
            raise ValueError("No model to save")

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(filepath)

    def load_model(self, filepath: str, model_type: str = 'xgboost', task_type: str = 'classification') -> None:
        """Load trained model."""
        self.model = create_model(model_type, task_type)
        self.model.load(filepath)
