#!/usr/bin/env python3
"""
Explainability module for Mumbai house prices prediction models.
Generates SHAP plots and feature importance analysis.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def load_model_and_data(model_path: Path, data_path: Path) -> tuple:
    """Load trained model and data for explanation."""
    
    # Load model
    model = joblib.load(model_path)
    logger.info(f"Loaded model from {model_path}")
    
    # Load data
    df = pd.read_csv(data_path)
    logger.info(f"Loaded data: {len(df)} rows")
    
    return model, df


def extract_feature_names(model: Pipeline) -> list:
    """Extract feature names from the trained pipeline."""
    
    try:
        preprocessor = model.named_steps['preprocessor']
        feature_names = preprocessor.get_feature_names_out()
        return list(feature_names)
    except Exception as e:
        logger.warning(f"Could not extract feature names: {e}")
        # Return generic feature names
        return [f"feature_{i}" for i in range(100)]  # Assume max 100 features


def create_shap_explanations(model: Pipeline, X_sample: pd.DataFrame, 
                           output_dir: Path, max_samples: int = 1000) -> None:
    """Create SHAP explanations and plots."""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Limit sample size for SHAP computation
    if len(X_sample) > max_samples:
        X_sample = X_sample.sample(n=max_samples, random_state=42)
        logger.info(f"Using {max_samples} samples for SHAP computation")
    
    try:
        # Get preprocessor from pipeline
        preprocessor = model.named_steps['preprocessor']
        
        # Transform features
        X_transformed = preprocessor.transform(X_sample)
        
        # Get feature names
        feature_names = extract_feature_names(model)
        
        # Get the regressor
        regressor = model.named_steps['regressor']
        
        # Create SHAP explainer
        if hasattr(regressor, 'feature_importances_'):
            # Tree-based models
            explainer = shap.TreeExplainer(regressor)
            shap_values = explainer.shap_values(X_transformed)
        else:
            # Linear models
            explainer = shap.LinearExplainer(regressor, X_transformed)
            shap_values = explainer.shap_values(X_transformed)
        
        # Create SHAP plots
        create_shap_plots(shap_values, X_transformed, feature_names, output_dir)
        
        # Save SHAP values
        np.save(output_dir / 'shap_values.npy', shap_values)
        logger.info(f"Saved SHAP values to {output_dir / 'shap_values.npy'}")
        
    except Exception as e:
        logger.error(f"Error creating SHAP explanations: {e}")
        # Create fallback feature importance
        create_fallback_importance(model, output_dir)


def create_shap_plots(shap_values: np.ndarray, X_transformed: np.ndarray, 
                     feature_names: list, output_dir: Path) -> None:
    """Create various SHAP plots."""
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 1. Summary plot
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_transformed, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(output_dir / 'shap_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Bar plot of mean absolute SHAP values
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_transformed, feature_names=feature_names, 
                      plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(output_dir / 'shap_bar.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Waterfall plot for a sample prediction
    if len(shap_values) > 0:
        plt.figure(figsize=(12, 8))
        shap.waterfall_plot(shap.Explanation(values=shap_values[0], 
                                           base_values=np.mean(shap_values),
                                           feature_names=feature_names), show=False)
        plt.tight_layout()
        plt.savefig(output_dir / 'shap_waterfall.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 4. Dependence plots for top features
    mean_shap = np.mean(np.abs(shap_values), axis=0)
    top_features_idx = np.argsort(mean_shap)[-5:]  # Top 5 features
    
    for i, idx in enumerate(top_features_idx):
        if idx < len(feature_names):
            plt.figure(figsize=(10, 6))
            shap.dependence_plot(idx, shap_values, X_transformed, 
                               feature_names=feature_names, show=False)
            plt.tight_layout()
            plt.savefig(output_dir / f'shap_dependence_{feature_names[idx]}.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
    
    logger.info(f"Created SHAP plots in {output_dir}")


def create_fallback_importance(model: Pipeline, output_dir: Path) -> None:
    """Create fallback feature importance when SHAP fails."""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        regressor = model.named_steps['regressor']
        
        if hasattr(regressor, 'feature_importances_'):
            # Tree-based models
            importances = regressor.feature_importances_
            feature_names = extract_feature_names(model)
            
            # Create importance DataFrame
            importance_df = pd.DataFrame({
                'feature': feature_names[:len(importances)],
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            # Save importance
            importance_df.to_csv(output_dir / 'feature_importance.csv', index=False)
            
            # Create bar plot
            plt.figure(figsize=(12, 8))
            top_features = importance_df.head(20)
            plt.barh(range(len(top_features)), top_features['importance'])
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('Feature Importance')
            plt.title('Feature Importance (Fallback)')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(output_dir / 'feature_importance_fallback.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            logger.info("Created fallback feature importance")
            
    except Exception as e:
        logger.error(f"Error creating fallback importance: {e}")


def create_feature_importance_report(output_dir: Path) -> None:
    """Create a comprehensive feature importance report."""
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Try to load SHAP values
    shap_file = output_dir / 'shap_values.npy'
    if shap_file.exists():
        try:
            shap_values = np.load(shap_file)
            mean_shap = np.mean(np.abs(shap_values), axis=0)
            
            # Create importance DataFrame
            feature_names = [f"feature_{i}" for i in range(len(mean_shap))]
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': mean_shap
            }).sort_values('importance', ascending=False)
            
            # Save importance
            importance_df.to_csv(output_dir / 'feature_importance.csv', index=False)
            
            # Create report
            report = f"""
# Feature Importance Report

## Top 10 Most Important Features

"""
            
            for i, (_, row) in enumerate(importance_df.head(10).iterrows()):
                report += f"{i+1}. **{row['feature']}**: {row['importance']:.4f}\n"
            
            report += f"""

## Summary

- Total features analyzed: {len(importance_df)}
- Mean importance: {importance_df['importance'].mean():.4f}
- Standard deviation: {importance_df['importance'].std():.4f}

## Interpretation

The feature importance values indicate how much each feature contributes to the model's predictions. 
Higher values indicate more important features that have a stronger influence on house prices.
"""
            
            report_path = output_dir / 'feature_importance_report.md'
            with open(report_path, 'w') as f:
                f.write(report)
            
            logger.info(f"Created feature importance report: {report_path}")
            
        except Exception as e:
            logger.error(f"Error creating feature importance report: {e}")


def main():
    """Main explainability function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate model explanations using SHAP")
    parser.add_argument("--model", required=True, help="Path to trained model (.pkl)")
    parser.add_argument("--data", required=True, help="Path to data CSV")
    parser.add_argument("--output", default="reports/shap", help="Output directory for SHAP plots")
    
    args = parser.parse_args()
    
    try:
        # Load model and data
        model, df = load_model_and_data(Path(args.model), Path(args.data))
        
        # Prepare sample data
        from .preprocess import prepare_features
        X_sample, _ = prepare_features(df)
        
        # Create output directory
        output_dir = Path(args.output)
        
        # Create SHAP explanations
        create_shap_explanations(model, X_sample, output_dir)
        
        # Create feature importance report
        create_feature_importance_report(output_dir)
        
        logger.info("Explainability analysis completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during explainability analysis: {e}")
        raise


if __name__ == "__main__":
    main()
