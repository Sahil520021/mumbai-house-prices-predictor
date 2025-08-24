#!/usr/bin/env python3
"""
Tests for the preprocessing module.
"""

import sys
from pathlib import Path
import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preprocess import (
    LogTransformer, FeatureEngineer, create_price_bins, 
    split_data, create_preprocessing_pipeline, prepare_features
)


class TestLogTransformer:
    """Test the LogTransformer class."""
    
    def test_fit(self):
        """Test fitting the transformer."""
        transformer = LogTransformer()
        X = pd.DataFrame({'col1': [1, 2, 3], 'col2': [4, 5, 6]})
        
        result = transformer.fit(X)
        
        assert result is transformer
        assert transformer.feature_names_in_ is not None
        assert transformer.n_features_in_ == 2
    
    def test_transform(self):
        """Test transforming data."""
        transformer = LogTransformer()
        X = pd.DataFrame({'col1': [1, 2, 3], 'col2': [4, 5, 6]})
        transformer.fit(X)
        
        result = transformer.transform(X)
        
        assert result.shape == X.shape
        assert np.allclose(result, np.log1p(X.values))
    
    def test_get_feature_names_out(self):
        """Test getting output feature names."""
        transformer = LogTransformer()
        X = pd.DataFrame({'col1': [1, 2, 3], 'col2': [4, 5, 6]})
        transformer.fit(X)
        
        feature_names = transformer.get_feature_names_out()
        
        assert len(feature_names) == 2
        assert 'log_col1' in feature_names
        assert 'log_col2' in feature_names


class TestFeatureEngineer:
    """Test the FeatureEngineer class."""
    
    def test_fit(self):
        """Test fitting the transformer."""
        transformer = FeatureEngineer()
        X = pd.DataFrame({'bhk': [1, 2, 3], 'area': [500, 1000, 1500]})
        
        result = transformer.fit(X)
        
        assert result is transformer
        assert transformer.feature_names_in_ is not None
        assert transformer.n_features_in_ == 2
    
    def test_transform(self):
        """Test transforming data."""
        transformer = FeatureEngineer()
        X = pd.DataFrame({'bhk': [1, 2, 3], 'area': [500, 1000, 1500]})
        transformer.fit(X)
        
        result = transformer.transform(X)
        
        assert result.shape[1] > X.shape[1]  # Should add new features
        assert 'bhk_per_1000sqft' in result.columns
        assert 'log_area' in result.columns
        assert 'area_squared' in result.columns
    
    def test_get_feature_names_out(self):
        """Test getting output feature names."""
        transformer = FeatureEngineer()
        X = pd.DataFrame({'bhk': [1, 2, 3], 'area': [500, 1000, 1500]})
        transformer.fit(X)
        
        feature_names = transformer.get_feature_names_out()
        
        assert len(feature_names) > 2  # Should include engineered features
        assert 'bhk_per_1000sqft' in feature_names
        assert 'log_area' in feature_names
        assert 'area_squared' in feature_names


class TestUtilityFunctions:
    """Test utility functions."""
    
    def test_create_price_bins(self):
        """Test price bin creation."""
        prices = pd.Series([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
        bins = create_price_bins(prices, n_bins=5)
        
        assert len(bins) == len(prices)
        assert bins.dtype == 'int64'
        assert bins.min() >= 0
        assert bins.max() < 5
    
    def test_split_data(self):
        """Test data splitting."""
        # Create sample data
        np.random.seed(42)
        n_samples = 1000
        
        df = pd.DataFrame({
            'bhk': np.random.randint(1, 6, n_samples),
            'area': np.random.uniform(500, 2000, n_samples),
            'price_in_lakh': np.random.uniform(20, 200, n_samples)
        })
        
        train, val, test = split_data(df, test_size=0.2, val_size=0.2)
        
        # Check split sizes
        expected_train = int(n_samples * 0.6)
        expected_val = int(n_samples * 0.2)
        expected_test = int(n_samples * 0.2)
        
        assert len(train) == expected_train
        assert len(val) == expected_val
        assert len(test) == expected_test
        
        # Check that all data is used
        assert len(train) + len(val) + len(test) == n_samples
    
    def test_create_preprocessing_pipeline(self):
        """Test preprocessing pipeline creation."""
        pipeline = create_preprocessing_pipeline()
        
        assert pipeline is not None
        assert hasattr(pipeline, 'transformers')
        assert len(pipeline.transformers) > 0
    
    def test_prepare_features(self):
        """Test feature preparation."""
        # Create sample data
        df = pd.DataFrame({
            'bhk': [1, 2, 3],
            'type': ['apartment', 'villa', 'apartment'],
            'locality': ['loc1', 'loc2', 'loc3'],
            'area': [500, 1000, 1500],
            'region': ['region1', 'region2', 'region1'],
            'status': ['Ready to move', 'Under Construction', 'Ready to move'],
            'age': ['New', 'Resale', 'New'],
            'price_in_lakh': [50, 100, 150]
        })
        
        X, y = prepare_features(df)
        
        assert X.shape[0] == df.shape[0]
        assert X.shape[1] == 7  # 7 feature columns
        assert len(y) == len(df)
        assert 'price_in_lakh' not in X.columns  # Target should be separate


if __name__ == "__main__":
    pytest.main([__file__])
