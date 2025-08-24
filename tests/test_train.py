#!/usr/bin/env python3
"""
Tests for the training module.
"""

import sys
from pathlib import Path
import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from train import create_models, evaluate_model, train_and_evaluate_models, save_model, save_training_results


class TestTraining:
    """Test cases for the training module."""
    
    def setup_method(self):
        """Set up test data."""
        # Create sample data for testing
        np.random.seed(42)
        n_samples = 100
        
        self.test_data = pd.DataFrame({
            'bhk': np.random.randint(1, 6, n_samples),
            'type': np.random.choice(['apartment', 'villa', 'independent house', 'studio apartment'], n_samples),
            'locality': [f'locality_{i}' for i in range(n_samples)],
            'area': np.random.uniform(500, 2000, n_samples),
            'region': np.random.choice(['region_1', 'region_2', 'region_3'], n_samples),
            'status': np.random.choice(['Ready to move', 'Under Construction'], n_samples),
            'age': np.random.choice(['New', 'Resale'], n_samples),
            'price_in_lakh': np.random.uniform(20, 200, n_samples)
        })
        
        self.X_train = self.test_data[['bhk', 'type', 'locality', 'area', 'region', 'status', 'age']]
        self.y_train = self.test_data['price_in_lakh']
        self.X_val = self.X_train.head(20)
        self.y_val = self.y_train.head(20)
    
    def test_create_models(self):
        """Test model creation."""
        models = create_models()
        
        assert 'linear_regression' in models
        assert 'ridge' in models
        assert 'random_forest' in models
        assert 'xgboost' in models
        assert 'lightgbm' in models
        
        # Check that all models are properly initialized
        for name, model in models.items():
            assert model is not None
            assert hasattr(model, 'fit')
            assert hasattr(model, 'predict')
    
    def test_evaluate_model(self):
        """Test model evaluation."""
        from sklearn.linear_model import LinearRegression
        
        model = LinearRegression()
        model.fit(self.X_train[['bhk', 'area']], self.y_train)
        
        results = evaluate_model(model, self.X_val[['bhk', 'area']], self.y_val, cv_folds=3)
        
        assert 'mae_mean' in results
        assert 'rmse_mean' in results
        assert 'r2_mean' in results
        assert 'mae_std' in results
        assert 'rmse_std' in results
        assert 'r2_std' in results
        
        # Check that metrics are reasonable
        assert results['mae_mean'] >= 0
        assert results['rmse_mean'] >= 0
        assert results['r2_mean'] <= 1.0  # R² should be <= 1
    
    @patch('train.create_preprocessing_pipeline')
    @patch('train.save_model')
    @patch('train.save_training_results')
    def test_train_and_evaluate_models(self, mock_save_results, mock_save_model, mock_create_pipeline):
        """Test training and evaluation pipeline."""
        # Mock the preprocessing pipeline
        mock_pipeline = MagicMock()
        mock_pipeline.fit.return_value = mock_pipeline
        mock_pipeline.predict.return_value = np.array([100.0] * len(self.y_val))
        mock_create_pipeline.return_value = mock_pipeline
        
        # Mock save functions
        mock_save_model.return_value = None
        mock_save_results.return_value = None
        
        results, best_model = train_and_evaluate_models(self.X_train, self.y_train, self.X_val, self.y_val)
        
        # Check that results contain expected models
        expected_models = ['linear_regression', 'ridge', 'random_forest', 'xgboost', 'lightgbm']
        for model_name in expected_models:
            assert model_name in results
            assert 'mae' in results[model_name]
            assert 'rmse' in results[model_name]
            assert 'r2' in results[model_name]
            assert 'pipeline' in results[model_name]
        
        # Check that best model is selected
        assert best_model is not None
        
        # Verify save functions were called
        mock_save_model.assert_called_once()
        mock_save_results.assert_called_once()
    
    @patch('train.joblib.dump')
    @patch('train.save_preprocessing_artifacts')
    def test_save_model(self, mock_save_artifacts, mock_joblib_dump):
        """Test model saving."""
        from sklearn.linear_model import LinearRegression
        from sklearn.pipeline import Pipeline
        
        # Create a simple pipeline
        model = Pipeline([
            ('regressor', LinearRegression())
        ])
        
        # Mock the save functions
        mock_joblib_dump.return_value = None
        mock_save_artifacts.return_value = None
        
        # Test saving
        with patch('train.Path') as mock_path:
            mock_output_dir = MagicMock()
            mock_path.return_value = mock_output_dir
            
            save_model(model, mock_output_dir)
            
            # Verify joblib.dump was called
            mock_joblib_dump.assert_called_once()
    
    @patch('train.pd.DataFrame.to_csv')
    @patch('builtins.open')
    @patch('json.dump')
    def test_save_training_results(self, mock_json_dump, mock_open, mock_to_csv):
        """Test training results saving."""
        # Mock the save functions
        mock_to_csv.return_value = None
        mock_open.return_value.__enter__.return_value = MagicMock()
        mock_json_dump.return_value = None
        
        # Create sample results
        results = {
            'linear_regression': {
                'mae': 50.0,
                'rmse': 100.0,
                'r2': 0.7
            },
            'random_forest': {
                'mae': 30.0,
                'rmse': 80.0,
                'r2': 0.8
            }
        }
        
        # Test saving
        with patch('train.Path') as mock_path:
            mock_reports_dir = MagicMock()
            mock_path.return_value = mock_reports_dir
            
            save_training_results(results, mock_reports_dir)
            
            # Verify save functions were called
            mock_to_csv.assert_called_once()
            mock_json_dump.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__])
