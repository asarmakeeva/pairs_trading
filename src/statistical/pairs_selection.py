"""
Pairs selection module for identifying tradeable pairs.
"""

import logging
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

from .cointegration import CointegrationAnalyzer

logger = logging.getLogger(__name__)


class PairsSelector:
    """
    Identifies and selects cointegrated pairs for trading.
    """

    def __init__(
        self,
        method: str = 'johansen',
        confidence_level: float = 0.95,
        min_correlation: float = 0.7,
        max_correlation: float = 0.98,
        min_half_life: int = 1,
        max_half_life: int = 252,
        sector_neutral: bool = True
    ):
        """
        Initialize PairsSelector.

        Args:
            method: Cointegration method ('engle_granger' or 'johansen')
            confidence_level: Confidence level for cointegration tests
            min_correlation: Minimum correlation threshold
            max_correlation: Maximum correlation threshold (avoid perfect correlation)
            min_half_life: Minimum half-life in days
            max_half_life: Maximum half-life in days
            sector_neutral: Only pair stocks from same sector
        """
        self.method = method
        self.confidence_level = confidence_level
        self.min_correlation = min_correlation
        self.max_correlation = max_correlation
        self.min_half_life = min_half_life
        self.max_half_life = max_half_life
        self.sector_neutral = sector_neutral
        self.coint_analyzer = CointegrationAnalyzer(confidence_level)

    def find_pairs(
        self,
        prices: pd.DataFrame,
        max_pairs: Optional[int] = None,
        sector_map: Optional[Dict[str, str]] = None,
        n_workers: int = 4
    ) -> List[Dict]:
        """
        Find cointegrated pairs in a universe of stocks.

        Args:
            prices: DataFrame with prices (columns = symbols, index = dates)
            max_pairs: Maximum number of pairs to return
            sector_map: Optional mapping of symbol -> sector
            n_workers: Number of parallel workers

        Returns:
            List of dictionaries containing pair information
        """
        logger.info(f"Searching for pairs in universe of {len(prices.columns)} stocks")

        # Step 1: Filter by correlation
        candidates = self._filter_by_correlation(prices)
        logger.info(f"Found {len(candidates)} candidate pairs based on correlation")

        if not candidates:
            logger.warning("No pairs found meeting correlation criteria")
            return []

        # Step 2: Apply sector filtering if requested
        if self.sector_neutral and sector_map:
            candidates = self._filter_by_sector(candidates, sector_map)
            logger.info(f"After sector filtering: {len(candidates)} candidates")

        # Step 3: Test for cointegration
        pairs = self._test_cointegration_parallel(prices, candidates, n_workers)
        logger.info(f"Found {len(pairs)} cointegrated pairs")

        # Step 4: Rank pairs by quality
        pairs = self._rank_pairs(pairs)

        # Step 5: Select top pairs
        if max_pairs and len(pairs) > max_pairs:
            pairs = pairs[:max_pairs]
            logger.info(f"Selected top {max_pairs} pairs")

        return pairs

    def _filter_by_correlation(self, prices: pd.DataFrame) -> List[Tuple[str, str]]:
        """Filter potential pairs by correlation threshold."""
        # Calculate correlation matrix
        corr_matrix = prices.corr()

        # Find pairs meeting correlation criteria
        candidates = []
        symbols = prices.columns.tolist()

        for i, sym1 in enumerate(symbols):
            for sym2 in symbols[i+1:]:
                corr = corr_matrix.loc[sym1, sym2]

                if self.min_correlation <= abs(corr) <= self.max_correlation:
                    candidates.append((sym1, sym2))

        return candidates

    def _filter_by_sector(
        self,
        candidates: List[Tuple[str, str]],
        sector_map: Dict[str, str]
    ) -> List[Tuple[str, str]]:
        """Filter pairs to only include stocks from same sector."""
        filtered = []

        for sym1, sym2 in candidates:
            sector1 = sector_map.get(sym1)
            sector2 = sector_map.get(sym2)

            # Only include if both symbols have sector info and are in same sector
            if sector1 and sector2 and sector1 == sector2:
                filtered.append((sym1, sym2))

        return filtered

    def _test_cointegration_parallel(
        self,
        prices: pd.DataFrame,
        candidates: List[Tuple[str, str]],
        n_workers: int
    ) -> List[Dict]:
        """Test candidate pairs for cointegration in parallel."""
        pairs = []

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            # Submit all tasks
            future_to_pair = {
                executor.submit(
                    self._test_single_pair,
                    prices[sym1],
                    prices[sym2],
                    sym1,
                    sym2
                ): (sym1, sym2)
                for sym1, sym2 in candidates
            }

            # Collect results
            for future in as_completed(future_to_pair):
                result = future.result()
                if result and result.get('cointegrated', False):
                    pairs.append(result)

        return pairs

    def _test_single_pair(
        self,
        series1: pd.Series,
        series2: pd.Series,
        symbol1: str,
        symbol2: str
    ) -> Optional[Dict]:
        """Test a single pair for cointegration."""
        try:
            # Perform comprehensive pair test
            result = self.coint_analyzer.test_pair(
                series1,
                series2,
                method=self.method,
                include_diagnostics=True
            )

            # Check if pair passed cointegration test
            if not result['cointegration'].get('cointegrated', False):
                return None

            # Check half-life constraint
            half_life = result.get('half_life', np.inf)
            if not (self.min_half_life <= half_life <= self.max_half_life):
                logger.debug(f"Pair {symbol1}-{symbol2} rejected: half-life {half_life:.2f}")
                return None

            # Build pair information dictionary
            pair_info = {
                'symbol1': symbol1,
                'symbol2': symbol2,
                'cointegrated': True,
                'method': self.method,
                'confidence_level': self.confidence_level,
                'pvalue': result['cointegration'].get('pvalue'),
                'hedge_ratio': result['cointegration'].get('hedge_ratio'),
                'half_life': half_life,
                'hurst_exponent': result.get('hurst_exponent'),
                'correlation': result.get('correlation', {}).get('pearson_correlation'),
                'spread_stats': result.get('spread_stats', {}),
                'adf_statistic': result['cointegration'].get('adf_statistic'),
                'test_date': series1.index[-1]
            }

            return pair_info

        except Exception as e:
            logger.error(f"Error testing pair {symbol1}-{symbol2}: {str(e)}")
            return None

    def _rank_pairs(self, pairs: List[Dict]) -> List[Dict]:
        """
        Rank pairs by quality score.

        Quality factors:
        - Lower p-value (stronger cointegration)
        - Lower half-life (faster mean reversion)
        - Hurst exponent closer to 0 (stronger mean reversion)
        - Higher correlation
        """
        for pair in pairs:
            # Calculate composite score
            pvalue_score = 1 - pair.get('pvalue', 1.0)  # Lower p-value is better

            # Half-life score (normalize between 0 and 1, prefer shorter)
            half_life = pair.get('half_life', self.max_half_life)
            half_life_score = 1 - (half_life - self.min_half_life) / (self.max_half_life - self.min_half_life)
            half_life_score = max(0, min(1, half_life_score))

            # Hurst score (closer to 0 is better for mean reversion)
            hurst = pair.get('hurst_exponent', 0.5)
            hurst_score = 1 - abs(hurst - 0.3)  # Ideal hurst around 0.3
            hurst_score = max(0, min(1, hurst_score))

            # Correlation score
            corr = abs(pair.get('correlation', 0))
            corr_score = (corr - self.min_correlation) / (self.max_correlation - self.min_correlation)

            # Weighted composite score
            pair['quality_score'] = (
                0.3 * pvalue_score +
                0.3 * half_life_score +
                0.2 * hurst_score +
                0.2 * corr_score
            )

        # Sort by quality score
        pairs.sort(key=lambda x: x['quality_score'], reverse=True)

        return pairs

    def save_pairs(self, pairs: List[Dict], filepath: str) -> None:
        """
        Save pairs to JSON file.

        Args:
            pairs: List of pair dictionaries
            filepath: Output file path
        """
        # Convert to serializable format
        pairs_serializable = []
        for pair in pairs:
            pair_copy = pair.copy()

            # Convert numpy types to Python types
            for key, value in pair_copy.items():
                if isinstance(value, (np.integer, np.floating)):
                    pair_copy[key] = float(value)
                elif isinstance(value, np.ndarray):
                    pair_copy[key] = value.tolist()
                elif pd.isna(value):
                    pair_copy[key] = None
                elif isinstance(value, dict):
                    # Handle nested dictionaries
                    for k, v in value.items():
                        if isinstance(v, (np.integer, np.floating)):
                            value[k] = float(v)
                        elif pd.isna(v):
                            value[k] = None

            # Convert timestamp if present
            if 'test_date' in pair_copy:
                pair_copy['test_date'] = str(pair_copy['test_date'])

            pairs_serializable.append(pair_copy)

        # Save to file
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(pairs_serializable, f, indent=2)

        logger.info(f"Saved {len(pairs)} pairs to {filepath}")

    def load_pairs(self, filepath: str) -> List[Dict]:
        """
        Load pairs from JSON file.

        Args:
            filepath: Input file path

        Returns:
            List of pair dictionaries
        """
        with open(filepath, 'r') as f:
            pairs = json.load(f)

        logger.info(f"Loaded {len(pairs)} pairs from {filepath}")
        return pairs

    def update_pairs(
        self,
        pairs: List[Dict],
        prices: pd.DataFrame,
        lookback: Optional[int] = None
    ) -> List[Dict]:
        """
        Update pair statistics with recent data.

        Args:
            pairs: List of existing pairs
            prices: Updated price data
            lookback: Number of periods to use (if None, use all available)

        Returns:
            Updated pairs list
        """
        updated_pairs = []

        for pair in pairs:
            sym1 = pair['symbol1']
            sym2 = pair['symbol2']

            if sym1 not in prices.columns or sym2 not in prices.columns:
                logger.warning(f"Skipping pair {sym1}-{sym2}: data not available")
                continue

            # Get recent data
            series1 = prices[sym1]
            series2 = prices[sym2]

            if lookback:
                series1 = series1.tail(lookback)
                series2 = series2.tail(lookback)

            # Re-test the pair
            updated_pair = self._test_single_pair(series1, series2, sym1, sym2)

            if updated_pair:
                updated_pairs.append(updated_pair)
            else:
                logger.info(f"Pair {sym1}-{sym2} no longer cointegrated")

        logger.info(f"Updated {len(updated_pairs)}/{len(pairs)} pairs")
        return updated_pairs

    def get_pair_summary(self, pairs: List[Dict]) -> pd.DataFrame:
        """
        Create a summary DataFrame of pairs.

        Args:
            pairs: List of pair dictionaries

        Returns:
            DataFrame with pair summaries
        """
        summary_data = []

        for pair in pairs:
            summary_data.append({
                'symbol1': pair['symbol1'],
                'symbol2': pair['symbol2'],
                'pvalue': pair.get('pvalue'),
                'hedge_ratio': pair.get('hedge_ratio'),
                'half_life': pair.get('half_life'),
                'hurst_exponent': pair.get('hurst_exponent'),
                'correlation': pair.get('correlation'),
                'quality_score': pair.get('quality_score')
            })

        return pd.DataFrame(summary_data)
