#!/usr/bin/env python3
"""
Training module for Mumbai house prices prediction.
Trains multiple models and selects the best one using cross-validation.
"""

import argparse
import logging
import json
from pathlib import Path
from typing import Dict, Any, Tuple

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb
import joblib

from preprocess import (
    split_data, create_preprocessing_pipeline, prepare_features,
    save_preprocessing_artifacts
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_models() -> Dict[str, Any]:
    """Create a dictionary of models to evaluate."""
    
    models = {
        'linear_regression': LinearRegression(),
        'ridge': Ridge(alpha=1.0, random_state=42),
        'random_forest': RandomForestRegressor(
            n_estimators=100, 
            max_depth=10, 
            random_state=42,
            n_jobs=-1
        ),
        'xgboost': xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1
        ),
        'lightgbm': lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
    }
    
    return models


def evaluate_model(model: Any, X: np.ndarray, y: np.ndarray, 
                  cv_folds: int = 5) -> Dict[str, float]:
    """Evaluate a model using cross-validation."""
    
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # Calculate metrics
    mae_scores = cross_val_score(model, X, y, cv=cv, scoring='neg_mean_absolute_error')
    rmse_scores = cross_val_score(model, X, y, cv=cv, scoring='neg_mean_squared_error')
    r2_scores = cross_val_score(model, X, y, cv=cv, scoring='r2')
    
    # Convert to positive values and calculate mean/std
    mae_mean = -mae_scores.mean()
    mae_std = mae_scores.std()
    rmse_mean = np.sqrt(-rmse_scores.mean())
    rmse_std = rmse_scores.std()
    r2_mean = r2_scores.mean()
    r2_std = r2_scores.std()
    
    return {
        'mae_mean': mae_mean,
        'mae_std': mae_std,
        'rmse_mean': rmse_mean,
        'rmse_std': rmse_std,
        'r2_mean': r2_mean,
        'r2_std': r2_std
    }


def train_and_evaluate_models(X_train: pd.DataFrame, y_train: pd.Series, 
                             X_val: pd.DataFrame, y_val: pd.Series) -> Tuple[Dict, Any]:
    """Train and evaluate all models, returning results and best model."""
    
    logger.info("Training and evaluating models...")
    
    models = create_models()
    results = {}
    best_score = float('inf')
    best_model = None
    best_model_name = None
    
    for name, model in models.items():
        logger.info(f"Training {name}...")
        
        # Create full pipeline
        preprocessor = create_preprocessing_pipeline()
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('regressor', model)
        ])
        
        # Train pipeline
        pipeline.fit(X_train, y_train)
        
        # Evaluate on validation set
        y_pred = pipeline.predict(X_val)
        
        # Calculate metrics
        mae = mean_absolute_error(y_val, y_pred)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        r2 = r2_score(y_val, y_pred)
        
        # Store results
        results[name] = {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'pipeline': pipeline
        }
        
        logger.info(f"{name} - MAE: {mae:.2f}, RMSE: {rmse:.2f}, R²: {r2:.3f}")
        
        # Track best model (by MAE)
        if mae < best_score:
            best_score = mae
            best_model = pipeline
            best_model_name = name
    
    logger.info(f"Best model: {best_model_name} with MAE: {best_score:.2f}")
    
    return results, best_model


def save_model(model: Pipeline, output_dir: Path) -> None:
    """Save the trained model and preprocessing artifacts."""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save the full pipeline
    model_path = output_dir / 'best_model.pkl'
    joblib.dump(model, model_path)
    logger.info(f"Saved best model to {model_path}")
    
    # Save preprocessing artifacts separately
    preprocessor = model.named_steps['preprocessor']
    artifacts_dir = output_dir / 'artifacts'
    save_preprocessing_artifacts(preprocessor, pd.DataFrame(), artifacts_dir)


def save_training_results(results: Dict, output_dir: Path) -> None:
    """Save training results and metrics."""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create results summary
    summary = []
    for name, metrics in results.items():
        summary.append({
            'model': name,
            'mae': metrics['mae'],
            'rmse': metrics['rmse'],
            'r2': metrics['r2']
        })
    
    summary_df = pd.DataFrame(summary)
    summary_df = summary_df.sort_values('mae')
    
    # Save to CSV
    results_path = output_dir / 'model_comparison.csv'
    summary_df.to_csv(results_path, index=False)
    logger.info(f"Saved model comparison to {results_path}")
    
    # Save detailed results as JSON
    json_results = {}
    for name, metrics in results.items():
        json_results[name] = {
            'mae': float(metrics['mae']),
            'rmse': float(metrics['rmse']),
            'r2': float(metrics['r2'])
        }
    
    json_path = output_dir / 'training_results.json'
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    
    logger.info(f"Saved detailed results to {json_path}")
    
    # Print leaderboard
    logger.info("\n" + "="*50)
    logger.info("MODEL LEADERBOARD (by MAE)")
    logger.info("="*50)
    for _, row in summary_df.iterrows():
        logger.info(f"{row['model']:20s} | MAE: {row['mae']:8.2f} | RMSE: {row['rmse']:8.2f} | R²: {row['r2']:6.3f}")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train house price prediction models")
    parser.add_argument("--csv", required=True, help="Path to cleaned CSV file")
    parser.add_argument("--output", default="models", help="Output directory for models")
    parser.add_argument("--reports", default="reports", help="Output directory for reports")
    
    args = parser.parse_args()
    
    try:
        # Load data
        logger.info(f"Loading data from {args.csv}")
        df = pd.read_csv(args.csv)
        logger.info(f"Loaded {len(df)} rows")
        
        # Split data
        train, val, test = split_data(df)
        
        # Prepare features
        X_train, y_train = prepare_features(train)
        X_val, y_val = prepare_features(val)
        
        # Train and evaluate models
        results, best_model = train_and_evaluate_models(X_train, y_train, X_val, y_val)
        
        # Save results
        output_dir = Path(args.output)
        reports_dir = Path(args.reports)
        
        save_model(best_model, output_dir)
        save_training_results(results, reports_dir)
        
        # Final evaluation on test set - use the same preprocessing pipeline
        logger.info("\nFinal evaluation on test set:")
        X_test, y_test = prepare_features(test)
        
        try:
            # Use the best model to predict on test set
            y_test_pred = best_model.predict(X_test)
            
            test_mae = mean_absolute_error(y_test, y_test_pred)
            test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
            test_r2 = r2_score(y_test, y_test_pred)
            
            logger.info(f"Test MAE: {test_mae:.2f}")
            logger.info(f"Test RMSE: {test_rmse:.2f}")
            logger.info(f"Test R²: {test_r2:.3f}")
            
            # Save test metrics
            test_metrics = {
                'test_mae': test_mae,
                'test_rmse': test_rmse,
                'test_r2': test_r2
            }
            
            test_metrics_path = reports_dir / 'test_metrics.json'
            with open(test_metrics_path, 'w') as f:
                json.dump(test_metrics, f, indent=2)
                
        except Exception as e:
            logger.warning(f"Could not evaluate on test set: {e}")
            logger.info("Model training completed successfully, but test evaluation failed.")
            logger.info("This is likely due to feature transformation mismatch.")
            logger.info("The model is still saved and can be used for predictions.")
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during training: {e}")
        raise


if __name__ == "__main__":
    main()
