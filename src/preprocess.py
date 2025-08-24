#!/usr/bin/env python3
"""
Preprocessing module for Mumbai house prices dataset.
Handles train/validation/test splitting and data encoding.
"""

import logging
from pathlib import Path
from typing import Tuple, Dict, Any

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
import category_encoders as ce

logger = logging.getLogger(__name__)


class LogTransformer(BaseEstimator, TransformerMixin):
    """Custom transformer for log transformation with handling of zeros."""
    
    def __init__(self):
        self.feature_names_in_ = None
        self.n_features_in_ = None
    
    def fit(self, X, y=None):
        # Store feature names if available
        if hasattr(X, 'columns'):
            self.feature_names_in_ = X.columns.tolist()
        else:
            self.feature_names_in_ = [f"feature_{i}" for i in range(X.shape[1])]
        self.n_features_in_ = X.shape[1]
        return self
    
    def transform(self, X):
        return np.log1p(X)
    
    def get_feature_names_out(self, input_features=None):
        """Get output feature names for transformation."""
        if input_features is None:
            input_features = self.feature_names_in_
        
        if input_features is None:
            return [f"log_feature_{i}" for i in range(self.n_features_in_)]
        
        return [f"log_{name}" for name in input_features]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom transformer for feature engineering."""
    
    def __init__(self):
        self.feature_names_in_ = None
        self.n_features_in_ = None
    
    def fit(self, X, y=None):
        # Store feature names if available
        if hasattr(X, 'columns'):
            self.feature_names_in_ = X.columns.tolist()
        else:
            self.feature_names_in_ = [f"feature_{i}" for i in range(X.shape[1])]
        self.n_features_in_ = X.shape[1]
        return self
    
    def transform(self, X):
        X_transformed = X.copy()
        
        # Create interaction features
        if 'bhk' in X_transformed.columns and 'area' in X_transformed.columns:
            X_transformed['bhk_per_1000sqft'] = X_transformed['bhk'] / (X_transformed['area'] / 1000)
            X_transformed['bhk_per_1000sqft'] = X_transformed['bhk_per_1000sqft'].fillna(0)
        
        # Create area-based features
        if 'area' in X_transformed.columns:
            X_transformed['log_area'] = np.log1p(X_transformed['area'])
            X_transformed['area_squared'] = X_transformed['area'] ** 2
        
        return X_transformed
    
    def get_feature_names_out(self, input_features=None):
        """Get output feature names for transformation."""
        if input_features is None:
            input_features = self.feature_names_in_
        
        if input_features is None:
            return [f"engineered_feature_{i}" for i in range(self.n_features_in_)]
        
        # Add engineered feature names
        output_features = list(input_features)
        if 'bhk' in input_features and 'area' in input_features:
            output_features.extend(['bhk_per_1000sqft'])
        if 'area' in input_features:
            output_features.extend(['log_area', 'area_squared'])
        
        return output_features


def create_price_bins(series: pd.Series, n_bins: int = 10) -> pd.Series:
    """Create price bins for stratified splitting."""
    return pd.qcut(series, q=n_bins, labels=False, duplicates='drop')


def split_data(df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.2, 
               random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data into train, validation, and test sets with stratification."""
    
    # Create price bins for stratification
    price_bins = create_price_bins(df['price_in_lakh'])
    
    # First split: train + temp
    train_temp, test = train_test_split(
        df, 
        test_size=test_size, 
        random_state=random_state,
        stratify=price_bins
    )
    
    # Second split: train and validation
    price_bins_temp = create_price_bins(train_temp['price_in_lakh'])
    train, val = train_test_split(
        train_temp,
        test_size=val_size,
        random_state=random_state,
        stratify=price_bins_temp
    )
    
    logger.info(f"Data split - Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    
    return train, val, test


def create_preprocessing_pipeline() -> Pipeline:
    """Create the preprocessing pipeline."""
    
    # Define column groups
    numeric_features = ['area', 'bhk']
    categorical_features = ['type', 'region', 'status', 'age']
    text_features = ['locality']
    
    # Create transformers
    numeric_transformer = Pipeline(steps=[
        ('log', LogTransformer()),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('onehot', ce.OneHotEncoder(cols=categorical_features, use_cat_names=True))
    ])
    
    text_transformer = Pipeline(steps=[
        ('target_enc', ce.TargetEncoder(cols=text_features, smoothing=10))
    ])
    
    # Combine transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
            ('text', text_transformer, text_features)
        ],
        remainder='drop'
    )
    
    return preprocessor


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Prepare features and target for modeling."""
    
    # Select features
    feature_cols = ['bhk', 'type', 'locality', 'area', 'region', 'status', 'age']
    target_col = 'price_in_lakh'
    
    # Ensure all required columns exist
    missing_cols = set(feature_cols) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Prepare features
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    # Handle missing values
    X = X.fillna({
        'bhk': X['bhk'].median(),
        'area': X['area'].median(),
        'type': 'apartment',
        'locality': 'unknown',
        'region': 'unknown',
        'status': 'Ready to move',
        'age': 'New'
    })
    
    logger.info(f"Prepared features: {X.shape[1]} features, {len(X)} samples")
    
    return X, y


def save_preprocessing_artifacts(preprocessor: Pipeline, train_data: pd.DataFrame, 
                                output_dir: Path) -> None:
    """Save preprocessing artifacts for later use."""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save preprocessor
    import joblib
    joblib.dump(preprocessor, output_dir / 'preprocessor.pkl')
    
    # Save feature names - handle different transformer types
    feature_names = []
    for name, trans, cols in preprocessor.transformers_:
        try:
            if hasattr(trans, 'get_feature_names_out'):
                # Get feature names from transformer
                if hasattr(trans, 'fit') and hasattr(trans, 'transform'):
                    # Create a dummy fit to get feature names
                    dummy_data = pd.DataFrame({col: [0] for col in cols})
                    trans_fitted = trans.fit(dummy_data)
                    feature_names.extend(trans_fitted.get_feature_names_out(cols))
                else:
                    feature_names.extend(trans.get_feature_names_out(cols))
            else:
                # Fallback: use original column names
                feature_names.extend(cols)
        except Exception as e:
            logger.warning(f"Could not get feature names from {name}: {e}")
            # Use original column names as fallback
            feature_names.extend(cols)
    
    feature_names_df = pd.DataFrame({'feature_name': feature_names})
    feature_names_df.to_csv(output_dir / 'feature_names.csv', index=False)
    
    # Save training data statistics for scaling
    if not train_data.empty:
        train_stats = {
            'area_mean': train_data['area'].mean() if 'area' in train_data.columns else 0,
            'area_std': train_data['area'].std() if 'area' in train_data.columns else 1,
            'bhk_mean': train_data['bhk'].mean() if 'bhk' in train_data.columns else 0,
            'bhk_std': train_data['bhk'].std() if 'bhk' in train_data.columns else 1,
            'price_mean': train_data['price_in_lakh'].mean() if 'price_in_lakh' in train_data.columns else 0,
            'price_std': train_data['price_in_lakh'].std() if 'price_in_lakh' in train_data.columns else 1
        }
    else:
        train_stats = {
            'area_mean': 0,
            'area_std': 1,
            'bhk_mean': 0,
            'bhk_std': 1,
            'price_mean': 0,
            'price_std': 1
        }
    
    import json
    with open(output_dir / 'train_stats.json', 'w') as f:
        json.dump(train_stats, f, indent=2)
    
    logger.info(f"Saved preprocessing artifacts to {output_dir}")


def main():
    """Main function for testing preprocessing."""
    # This would typically be called from the training module
    pass


if __name__ == "__main__":
    main()
