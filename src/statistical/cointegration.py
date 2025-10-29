"""
Cointegration testing module using Engle-Granger and Johansen tests.
"""

import logging
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from scipy import stats
import warnings

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


class CointegrationAnalyzer:
    """
    Performs cointegration tests using Engle-Granger and Johansen methods.
    """

    def __init__(self, confidence_level: float = 0.95):
        """
        Initialize CointegrationAnalyzer.

        Args:
            confidence_level: Confidence level for tests (default 0.95)
        """
        self.confidence_level = confidence_level
        self.alpha = 1 - confidence_level

    def engle_granger_test(
        self,
        y: pd.Series,
        x: pd.Series,
        trend: str = 'c'
    ) -> Dict:
        """
        Perform Engle-Granger two-step cointegration test.

        Args:
            y: First time series
            x: Second time series
            trend: Trend type ('c' for constant, 'ct' for constant+trend, 'nc' for none)

        Returns:
            Dictionary with test results
        """
        # Ensure series are aligned
        data = pd.DataFrame({'y': y, 'x': x}).dropna()

        if len(data) < 30:
            logger.warning("Insufficient data for Engle-Granger test")
            return {'cointegrated': False, 'reason': 'insufficient_data'}

        try:
            # Perform cointegration test
            score, pvalue, _ = coint(data['y'], data['x'], trend=trend)

            # Test residuals for stationarity
            from sklearn.linear_model import LinearRegression
            model = LinearRegression()
            X = data['x'].values.reshape(-1, 1)
            model.fit(X, data['y'])
            residuals = data['y'] - model.predict(X)

            # ADF test on residuals
            adf_stat, adf_pvalue, _, _, critical_values, _ = adfuller(residuals, regression=trend)

            # Calculate hedge ratio
            hedge_ratio = model.coef_[0]
            intercept = model.intercept_

            is_cointegrated = pvalue < self.alpha

            return {
                'cointegrated': is_cointegrated,
                'pvalue': pvalue,
                'test_statistic': score,
                'hedge_ratio': hedge_ratio,
                'intercept': intercept,
                'adf_statistic': adf_stat,
                'adf_pvalue': adf_pvalue,
                'critical_values': critical_values,
                'residuals': residuals,
                'confidence_level': self.confidence_level
            }

        except Exception as e:
            logger.error(f"Error in Engle-Granger test: {str(e)}")
            return {'cointegrated': False, 'error': str(e)}

    def johansen_test(
        self,
        data: pd.DataFrame,
        det_order: int = 0,
        k_ar_diff: int = 1
    ) -> Dict:
        """
        Perform Johansen cointegration test.

        Args:
            data: DataFrame with multiple time series as columns
            det_order: Deterministic term order (0=no deterministic term, 1=constant, etc.)
            k_ar_diff: Number of lagged differences

        Returns:
            Dictionary with test results
        """
        if len(data.columns) < 2:
            raise ValueError("Johansen test requires at least 2 time series")

        if len(data) < 30:
            logger.warning("Insufficient data for Johansen test")
            return {'cointegrated': False, 'reason': 'insufficient_data'}

        try:
            # Remove any NaN values
            data_clean = data.dropna()

            # Perform Johansen test
            result = coint_johansen(data_clean, det_order=det_order, k_ar_diff=k_ar_diff)

            # Check trace statistic
            trace_stat = result.lr1
            trace_crit = result.cvt

            # Determine confidence level index (90%, 95%, 99%)
            conf_idx = 1  # 95% confidence
            if self.confidence_level >= 0.99:
                conf_idx = 2
            elif self.confidence_level <= 0.90:
                conf_idx = 0

            # Count number of cointegrating vectors
            num_coint_vectors = 0
            for i in range(len(trace_stat)):
                if trace_stat[i] > trace_crit[i, conf_idx]:
                    num_coint_vectors += 1
                else:
                    break

            is_cointegrated = num_coint_vectors > 0

            # Extract eigenvectors (hedge ratios)
            eigenvectors = result.evec

            return {
                'cointegrated': is_cointegrated,
                'num_coint_vectors': num_coint_vectors,
                'trace_statistic': trace_stat,
                'trace_critical_values': trace_crit[:, conf_idx],
                'max_eigen_statistic': result.lr2,
                'max_eigen_critical_values': result.cvm[:, conf_idx],
                'eigenvectors': eigenvectors,
                'eigenvalues': result.eig,
                'confidence_level': self.confidence_level
            }

        except Exception as e:
            logger.error(f"Error in Johansen test: {str(e)}")
            return {'cointegrated': False, 'error': str(e)}

    def test_stationarity(self, series: pd.Series, alpha: float = 0.05) -> Dict:
        """
        Test if a time series is stationary using Augmented Dickey-Fuller test.

        Args:
            series: Time series to test
            alpha: Significance level

        Returns:
            Dictionary with test results
        """
        try:
            result = adfuller(series.dropna(), autolag='AIC')

            return {
                'stationary': result[1] < alpha,
                'adf_statistic': result[0],
                'pvalue': result[1],
                'used_lags': result[2],
                'nobs': result[3],
                'critical_values': result[4],
                'icbest': result[5]
            }

        except Exception as e:
            logger.error(f"Error in stationarity test: {str(e)}")
            return {'stationary': False, 'error': str(e)}

    def calculate_half_life(self, spread: pd.Series) -> float:
        """
        Calculate the half-life of mean reversion for a spread.

        Args:
            spread: Spread time series

        Returns:
            Half-life in periods (days if daily data)
        """
        try:
            # Lag the spread
            spread_lag = spread.shift(1)
            spread_diff = spread - spread_lag

            # Remove NaN values
            data = pd.DataFrame({
                'spread_lag': spread_lag,
                'spread_diff': spread_diff
            }).dropna()

            # Regress spread differences on lagged spread
            from sklearn.linear_model import LinearRegression
            model = LinearRegression()
            X = data['spread_lag'].values.reshape(-1, 1)
            y = data['spread_diff'].values

            model.fit(X, y)
            theta = model.coef_[0]

            # Calculate half-life
            if theta < 0:
                half_life = -np.log(2) / theta
            else:
                half_life = np.inf

            return half_life

        except Exception as e:
            logger.error(f"Error calculating half-life: {str(e)}")
            return np.inf

    def calculate_hurst_exponent(self, series: pd.Series, max_lag: int = 20) -> float:
        """
        Calculate Hurst exponent to measure mean reversion tendency.
        H < 0.5: mean reverting
        H = 0.5: random walk
        H > 0.5: trending

        Args:
            series: Time series
            max_lag: Maximum lag to consider

        Returns:
            Hurst exponent
        """
        try:
            lags = range(2, max_lag)
            tau = []
            lagvec = []

            for lag in lags:
                # Calculate standard deviation of differenced series
                std = np.std(np.subtract(series[lag:].values, series[:-lag].values))
                tau.append(std)
                lagvec.append(lag)

            # Linear fit to log-log plot
            log_lags = np.log10(lagvec)
            log_tau = np.log10(tau)

            model = np.polyfit(log_lags, log_tau, 1)
            hurst = model[0]

            return hurst

        except Exception as e:
            logger.error(f"Error calculating Hurst exponent: {str(e)}")
            return 0.5

    def rolling_cointegration(
        self,
        y: pd.Series,
        x: pd.Series,
        window: int = 60,
        method: str = 'engle_granger'
    ) -> pd.DataFrame:
        """
        Perform rolling cointegration test.

        Args:
            y: First time series
            x: Second time series
            window: Rolling window size
            method: 'engle_granger' or 'johansen'

        Returns:
            DataFrame with rolling test statistics
        """
        results = []

        for i in range(window, len(y)):
            y_window = y.iloc[i-window:i]
            x_window = x.iloc[i-window:i]

            if method == 'engle_granger':
                result = self.engle_granger_test(y_window, x_window)
            else:
                data = pd.DataFrame({'y': y_window, 'x': x_window})
                result = self.johansen_test(data)

            results.append({
                'date': y.index[i],
                'cointegrated': result.get('cointegrated', False),
                'pvalue': result.get('pvalue', np.nan),
                'hedge_ratio': result.get('hedge_ratio', np.nan)
            })

        return pd.DataFrame(results).set_index('date')

    def correlation_analysis(
        self,
        y: pd.Series,
        x: pd.Series,
        window: Optional[int] = None
    ) -> Dict:
        """
        Analyze correlation between two series.

        Args:
            y: First time series
            x: Second time series
            window: Window for rolling correlation (if None, compute overall)

        Returns:
            Dictionary with correlation metrics
        """
        # Align series
        data = pd.DataFrame({'y': y, 'x': x}).dropna()

        # Pearson correlation
        pearson_corr, pearson_pval = stats.pearsonr(data['y'], data['x'])

        # Spearman correlation (rank-based)
        spearman_corr, spearman_pval = stats.spearmanr(data['y'], data['x'])

        result = {
            'pearson_correlation': pearson_corr,
            'pearson_pvalue': pearson_pval,
            'spearman_correlation': spearman_corr,
            'spearman_pvalue': spearman_pval
        }

        # Rolling correlation if window specified
        if window is not None:
            rolling_corr = data['y'].rolling(window).corr(data['x'])
            result['rolling_correlation'] = rolling_corr
            result['avg_rolling_correlation'] = rolling_corr.mean()
            result['std_rolling_correlation'] = rolling_corr.std()

        return result

    def test_pair(
        self,
        y: pd.Series,
        x: pd.Series,
        method: str = 'engle_granger',
        include_diagnostics: bool = True
    ) -> Dict:
        """
        Comprehensive pair testing.

        Args:
            y: First time series
            x: Second time series
            method: 'engle_granger' or 'johansen'
            include_diagnostics: Include additional diagnostic tests

        Returns:
            Dictionary with all test results
        """
        results = {}

        # Cointegration test
        if method == 'engle_granger':
            results['cointegration'] = self.engle_granger_test(y, x)
        else:
            data = pd.DataFrame({'y': y, 'x': x})
            results['cointegration'] = self.johansen_test(data)

        if include_diagnostics and results['cointegration'].get('cointegrated', False):
            # Correlation analysis
            results['correlation'] = self.correlation_analysis(y, x)

            # Calculate spread
            hedge_ratio = results['cointegration'].get('hedge_ratio', 1.0)
            spread = y - hedge_ratio * x

            # Half-life
            results['half_life'] = self.calculate_half_life(spread)

            # Hurst exponent
            results['hurst_exponent'] = self.calculate_hurst_exponent(spread)

            # Spread statistics
            results['spread_stats'] = {
                'mean': spread.mean(),
                'std': spread.std(),
                'min': spread.min(),
                'max': spread.max(),
                'skew': spread.skew(),
                'kurtosis': spread.kurtosis()
            }

        return results
