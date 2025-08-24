#!/usr/bin/env python3
"""
Evaluation module for Mumbai house prices prediction models.
Generates detailed performance reports and metrics.
"""

import logging
import json
from pathlib import Path
from typing import Dict, Any

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

logger = logging.getLogger(__name__)


def load_model_and_data(model_path: Path, data_path: Path) -> tuple:
    """Load trained model and test data."""
    
    # Load model
    model = joblib.load(model_path)
    logger.info(f"Loaded model from {model_path}")
    
    # Load data
    df = pd.read_csv(data_path)
    logger.info(f"Loaded data: {len(df)} rows")
    
    return model, df


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate comprehensive evaluation metrics."""
    
    # Basic metrics
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # Additional metrics
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    # Calculate residuals
    residuals = y_true - y_pred
    
    # Residual statistics
    residual_mean = np.mean(residuals)
    residual_std = np.std(residuals)
    
    # Percentile errors
    p25_error = np.percentile(np.abs(residuals), 25)
    p75_error = np.percentile(np.abs(residuals), 75)
    p90_error = np.percentile(np.abs(residuals), 90)
    
    return {
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'mape': mape,
        'residual_mean': residual_mean,
        'residual_std': residual_std,
        'p25_error': p25_error,
        'p75_error': p75_error,
        'p90_error': p90_error
    }


def create_evaluation_plots(y_true: np.ndarray, y_pred: np.ndarray, 
                           residuals: np.ndarray, output_dir: Path) -> None:
    """Create evaluation plots and save them."""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 1. Actual vs Predicted
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Actual vs Predicted scatter
    axes[0, 0].scatter(y_true, y_pred, alpha=0.6)
    axes[0, 0].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    axes[0, 0].set_xlabel('Actual Price (Lakhs)')
    axes[0, 0].set_ylabel('Predicted Price (Lakhs)')
    axes[0, 0].set_title('Actual vs Predicted Prices')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Residuals vs Predicted
    axes[0, 1].scatter(y_pred, residuals, alpha=0.6)
    axes[0, 1].axhline(y=0, color='r', linestyle='--')
    axes[0, 1].set_xlabel('Predicted Price (Lakhs)')
    axes[0, 1].set_ylabel('Residuals')
    axes[0, 1].set_title('Residuals vs Predicted')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Residuals histogram
    axes[1, 0].hist(residuals, bins=50, alpha=0.7, edgecolor='black')
    axes[1, 0].set_xlabel('Residuals')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Residuals Distribution')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Q-Q plot
    from scipy import stats
    stats.probplot(residuals, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title('Q-Q Plot of Residuals')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'evaluation_plots.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved evaluation plots to {output_dir / 'evaluation_plots.png'}")


def generate_error_analysis(y_true: np.ndarray, y_pred: np.ndarray, 
                           df: pd.DataFrame, output_dir: Path) -> None:
    """Generate error analysis by different categories."""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Calculate absolute errors
    abs_errors = np.abs(y_true - y_pred)
    
    # Create error analysis DataFrame
    error_df = df.copy()
    error_df['actual_price'] = y_true
    error_df['predicted_price'] = y_pred
    error_df['absolute_error'] = abs_errors
    error_df['percentage_error'] = (abs_errors / y_true) * 100
    
    # Error analysis by property type
    type_errors = error_df.groupby('type')['absolute_error'].agg(['mean', 'std', 'count']).round(2)
    type_errors.to_csv(output_dir / 'errors_by_type.csv')
    
    # Error analysis by region
    region_errors = error_df.groupby('region')['absolute_error'].agg(['mean', 'std', 'count']).round(2)
    region_errors.to_csv(output_dir / 'errors_by_region.csv')
    
    # Error analysis by BHK
    bhk_errors = error_df.groupby('bhk')['absolute_error'].agg(['mean', 'std', 'count']).round(2)
    bhk_errors.to_csv(output_dir / 'errors_by_bhk.csv')
    
    # Error analysis by price range
    price_bins = pd.cut(error_df['actual_price'], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
    price_errors = error_df.groupby(price_bins)['absolute_error'].agg(['mean', 'std', 'count']).round(2)
    price_errors.to_csv(output_dir / 'errors_by_price_range.csv')
    
    logger.info("Generated error analysis by categories")


def save_evaluation_report(metrics: Dict[str, float], output_dir: Path) -> None:
    """Save comprehensive evaluation report."""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics as JSON
    metrics_path = output_dir / 'evaluation_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Create summary report
    report = f"""
# Model Evaluation Report

## Performance Metrics

- **Mean Absolute Error (MAE)**: ₹{metrics['mae']:.2f} Lakhs
- **Root Mean Square Error (RMSE)**: ₹{metrics['rmse']:.2f} Lakhs
- **R² Score**: {metrics['r2']:.3f}
- **Mean Absolute Percentage Error (MAPE)**: {metrics['mape']:.2f}%

## Residual Analysis

- **Residual Mean**: {metrics['residual_mean']:.2f}
- **Residual Standard Deviation**: {metrics['residual_std']:.2f}
- **25th Percentile Error**: ₹{metrics['p25_error']:.2f} Lakhs
- **75th Percentile Error**: ₹{metrics['p75_error']:.2f} Lakhs
- **90th Percentile Error**: ₹{metrics['p90_error']:.2f} Lakhs

## Interpretation

- The model achieves an MAE of ₹{metrics['mae']:.2f} Lakhs, meaning on average predictions are off by this amount
- R² of {metrics['r2']:.3f} indicates the model explains {(metrics['r2']*100):.1f}% of the variance in house prices
- MAPE of {metrics['mape']:.2f}% shows the average percentage error in predictions
"""
    
    report_path = output_dir / 'evaluation_report.md'
    with open(report_path, 'w') as f:
        f.write(report)
    
    logger.info(f"Saved evaluation report to {report_path}")


def main():
    """Main evaluation function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate trained house price prediction model")
    parser.add_argument("--model", required=True, help="Path to trained model (.pkl)")
    parser.add_argument("--data", required=True, help="Path to test data CSV")
    parser.add_argument("--output", default="reports", help="Output directory for reports")
    
    args = parser.parse_args()
    
    try:
        # Load model and data
        model, df = load_model_and_data(Path(args.model), Path(args.data))
        
        # Prepare test data
        from .preprocess import prepare_features
        X_test, y_test = prepare_features(df)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = calculate_metrics(y_test, y_pred)
        
        # Create output directory
        output_dir = Path(args.output)
        
        # Generate plots
        residuals = y_test - y_pred
        create_evaluation_plots(y_test, y_pred, residuals, output_dir)
        
        # Generate error analysis
        generate_error_analysis(y_test, y_pred, df, output_dir)
        
        # Save evaluation report
        save_evaluation_report(metrics, output_dir)
        
        # Print summary
        logger.info("\n" + "="*50)
        logger.info("EVALUATION SUMMARY")
        logger.info("="*50)
        logger.info(f"MAE: ₹{metrics['mae']:.2f} Lakhs")
        logger.info(f"RMSE: ₹{metrics['rmse']:.2f} Lakhs")
        logger.info(f"R²: {metrics['r2']:.3f}")
        logger.info(f"MAPE: {metrics['mape']:.2f}%")
        
        logger.info("Evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during evaluation: {e}")
        raise


if __name__ == "__main__":
    main()
