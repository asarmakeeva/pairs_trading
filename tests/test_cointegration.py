"""Tests for cointegration module."""
import unittest
import pandas as pd
import numpy as np
import sys
sys.path.append('..')

from src.statistical.cointegration import CointegrationAnalyzer


class TestCointegrationAnalyzer(unittest.TestCase):
    """Test cases for CointegrationAnalyzer."""

    def setUp(self):
        """Set up test data."""
        self.analyzer = CointegrationAnalyzer(confidence_level=0.95)

        # Create synthetic cointegrated series
        np.random.seed(42)
        dates = pd.date_range('2020-01-01', periods=252)
        x = np.cumsum(np.random.randn(252))
        y = 2 * x + np.random.randn(252) * 0.5

        self.series_x = pd.Series(x, index=dates)
        self.series_y = pd.Series(y, index=dates)

    def test_engle_granger_test(self):
        """Test Engle-Granger cointegration test."""
        result = self.analyzer.engle_granger_test(self.series_y, self.series_x)

        self.assertIn('cointegrated', result)
        self.assertIn('pvalue', result)
        self.assertIn('hedge_ratio', result)

    def test_stationarity_test(self):
        """Test stationarity test."""
        # Differences should be stationary
        diff_series = self.series_x.diff().dropna()
        result = self.analyzer.test_stationarity(diff_series)

        self.assertIn('stationary', result)
        self.assertIn('adf_statistic', result)

    def test_half_life(self):
        """Test half-life calculation."""
        spread = self.series_y - 2 * self.series_x
        half_life = self.analyzer.calculate_half_life(spread)

        self.assertIsInstance(half_life, float)
        self.assertGreater(half_life, 0)


if __name__ == '__main__':
    unittest.main()
