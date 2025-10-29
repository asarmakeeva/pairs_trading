"""
ML models for enhancing pairs trading signals.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Optional, Any
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import joblib

logger = logging.getLogger(__name__)


class MLModel:
    """
    Base class for ML models.
    """

    def __init__(self, model_type: str = 'classification'):
        """
        Initialize MLModel.

        Args:
            model_type: 'classification' or 'regression'
        """
        self.model_type = model_type
        self.model = None
        self.is_trained = False
        self.feature_names = None

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Train the model."""
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        raise NotImplementedError

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities (classification only)."""
        raise NotImplementedError

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Evaluate model performance."""
        raise NotImplementedError

    def save(self, filepath: str) -> None:
        """Save model to disk."""
        joblib.dump(self.model, filepath)
        logger.info(f"Model saved to {filepath}")

    def load(self, filepath: str) -> None:
        """Load model from disk."""
        self.model = joblib.load(filepath)
        self.is_trained = True
        logger.info(f"Model loaded from {filepath}")


class RandomForestModel(MLModel):
    """
    Random Forest model for pairs trading.
    """

    def __init__(
        self,
        model_type: str = 'classification',
        n_estimators: int = 100,
        max_depth: Optional[int] = 10,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        random_state: int = 42,
        **kwargs
    ):
        """
        Initialize Random Forest model.

        Args:
            model_type: 'classification' or 'regression'
            n_estimators: Number of trees
            max_depth: Maximum tree depth
            min_samples_split: Minimum samples to split
            min_samples_leaf: Minimum samples in leaf
            random_state: Random seed
        """
        super().__init__(model_type)

        if model_type == 'classification':
            self.model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
                n_jobs=-1,
                **kwargs
            )
        else:
            self.model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
                n_jobs=-1,
                **kwargs
            )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        """Train the Random Forest model."""
        logger.info(f"Training Random Forest {self.model_type} model...")
        self.feature_names = X_train.columns.tolist()
        self.model.fit(X_train, y_train)
        self.is_trained = True
        logger.info("Training complete")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities."""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        if self.model_type != 'classification':
            raise ValueError("predict_proba only available for classification")
        return self.model.predict_proba(X)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Evaluate model performance."""
        predictions = self.predict(X)

        if self.model_type == 'classification':
            metrics = {
                'accuracy': accuracy_score(y, predictions),
                'precision': precision_score(y, predictions, zero_division=0),
                'recall': recall_score(y, predictions, zero_division=0),
                'f1': f1_score(y, predictions, zero_division=0)
            }

            # Add ROC AUC if we have probabilities
            try:
                proba = self.predict_proba(X)[:, 1]
                metrics['roc_auc'] = roc_auc_score(y, proba)
            except:
                pass

        else:
            metrics = {
                'mse': mean_squared_error(y, predictions),
                'rmse': np.sqrt(mean_squared_error(y, predictions)),
                'mae': mean_absolute_error(y, predictions),
                'r2': r2_score(y, predictions)
            }

        return metrics


class XGBoostModel(MLModel):
    """
    XGBoost model for pairs trading.
    """

    def __init__(
        self,
        model_type: str = 'classification',
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        **kwargs
    ):
        """
        Initialize XGBoost model.

        Args:
            model_type: 'classification' or 'regression'
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            subsample: Subsample ratio
            colsample_bytree: Feature sampling ratio
            random_state: Random seed
        """
        super().__init__(model_type)

        if model_type == 'classification':
            self.model = xgb.XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                random_state=random_state,
                n_jobs=-1,
                **kwargs
            )
        else:
            self.model = xgb.XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                random_state=random_state,
                n_jobs=-1,
                **kwargs
            )

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        early_stopping_rounds: int = 10
    ) -> None:
        """Train the XGBoost model."""
        logger.info(f"Training XGBoost {self.model_type} model...")
        self.feature_names = X_train.columns.tolist()

        if X_val is not None and y_val is not None:
            eval_set = [(X_train, y_train), (X_val, y_val)]
            self.model.fit(
                X_train,
                y_train,
                eval_set=eval_set,
                early_stopping_rounds=early_stopping_rounds,
                verbose=False
            )
        else:
            self.model.fit(X_train, y_train)

        self.is_trained = True
        logger.info("Training complete")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities."""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        if self.model_type != 'classification':
            raise ValueError("predict_proba only available for classification")
        return self.model.predict_proba(X)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Evaluate model performance."""
        predictions = self.predict(X)

        if self.model_type == 'classification':
            metrics = {
                'accuracy': accuracy_score(y, predictions),
                'precision': precision_score(y, predictions, zero_division=0),
                'recall': recall_score(y, predictions, zero_division=0),
                'f1': f1_score(y, predictions, zero_division=0)
            }

            # Add ROC AUC if we have probabilities
            try:
                proba = self.predict_proba(X)[:, 1]
                metrics['roc_auc'] = roc_auc_score(y, proba)
            except:
                pass

        else:
            metrics = {
                'mse': mean_squared_error(y, predictions),
                'rmse': np.sqrt(mean_squared_error(y, predictions)),
                'mae': mean_absolute_error(y, predictions),
                'r2': r2_score(y, predictions)
            }

        return metrics


def create_model(
    model_type: str = 'xgboost',
    task_type: str = 'classification',
    **kwargs
) -> MLModel:
    """
    Factory function to create ML models.

    Args:
        model_type: 'xgboost' or 'random_forest'
        task_type: 'classification' or 'regression'
        **kwargs: Model-specific parameters

    Returns:
        MLModel instance
    """
    if model_type.lower() == 'xgboost':
        return XGBoostModel(model_type=task_type, **kwargs)
    elif model_type.lower() == 'random_forest':
        return RandomForestModel(model_type=task_type, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
