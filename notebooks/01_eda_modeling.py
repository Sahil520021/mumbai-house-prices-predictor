#!/usr/bin/env python3
"""
Mumbai House Prices - EDA & Modeling Script

This script provides comprehensive exploratory data analysis and initial modeling
for the Mumbai house prices dataset. It can be run as a standalone script or
imported into Jupyter notebooks.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)

def load_data():
    """Load the Mumbai house prices dataset."""
    csv_path = Path("../Mumbai House Prices.csv")
    
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        print("Dataset loaded successfully!")
        print(f"Shape: {df.shape}")
        return df
    else:
        print("Dataset not found. Creating synthetic data for demonstration.")
        return create_synthetic_data()

def create_synthetic_data():
    """Create synthetic data for demonstration."""
    np.random.seed(42)
    n_samples = 1000
    
    df = pd.DataFrame({
        'bhk': np.random.randint(1, 6, n_samples),
        'type': np.random.choice(['apartment', 'villa', 'independent house', 'studio apartment'], n_samples),
        'locality': [f'Locality_{i}' for i in range(1, 21)] * (n_samples // 20),
        'area': np.random.uniform(500, 2000, n_samples),
        'price': np.random.uniform(20, 200, n_samples),
        'price_unit': np.random.choice(['L', 'Cr'], n_samples),
        'region': np.random.choice(['Andheri West', 'Bandra West', 'Worli', 'Powai'], n_samples),
        'status': np.random.choice(['Ready to move', 'Under Construction'], n_samples),
        'age': np.random.choice(['New', 'Resale'], n_samples)
    })
    
    return df

def clean_data(df):
    """Clean and preprocess the data."""
    print("Cleaning data...")
    
    # Remove duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    print(f"Removed {initial_rows - len(df)} duplicate rows")
    
    # Clean string columns
    string_cols = ['type', 'locality', 'region', 'status', 'age']
    for col in string_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    
    # Standardize type column
    if 'type' in df.columns:
        df['type'] = df['type'].str.lower()
    
    # Convert prices
    if 'price' in df.columns and 'price_unit' in df.columns:
        df['price_in_inr'] = np.where(
            df['price_unit'] == 'L',
            df['price'] * 100_000,
            df['price'] * 10_000_000
        )
        df['price_in_lakh'] = df['price_in_inr'] / 100_000
        df['price_per_sqft'] = df['price_in_inr'] / df['area']
    
    # Remove outliers using IQR method
    numeric_cols = ['area', 'price_per_sqft']
    for col in numeric_cols:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
    
    print("Data cleaning completed!")
    return df

def explore_data(df):
    """Perform exploratory data analysis."""
    print("\nPerforming EDA...")
    
    # Basic statistics
    print(f"\nDataset contains {len(df):,} properties")
    print(f"Average price: ₹{df['price_in_lakh'].mean():.1f}L")
    print(f"Average area: {df['area'].mean():.0f} sq ft")
    print(f"Average price per sq ft: ₹{df['price_per_sqft'].mean():,.0f}")
    
    # Create visualizations
    create_visualizations(df)
    
    return df

def create_visualizations(df):
    """Create various data visualizations."""
    print("Creating visualizations...")
    
    # Price distribution
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.hist(df['price_in_lakh'], bins=50, alpha=0.7, edgecolor='black')
    plt.title('Distribution of House Prices (Lakhs)')
    plt.xlabel('Price (Lakhs)')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 3, 2)
    plt.hist(df['area'], bins=50, alpha=0.7, edgecolor='black')
    plt.title('Distribution of Areas (sq ft)')
    plt.xlabel('Area (sq ft)')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 3, 3)
    bhk_counts = df['bhk'].value_counts().sort_index()
    plt.bar(bhk_counts.index, bhk_counts.values, alpha=0.7)
    plt.title('Distribution of Properties by BHK')
    plt.xlabel('Number of Bedrooms (BHK)')
    plt.ylabel('Count')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 3, 4)
    plt.scatter(df['area'], df['price_in_lakh'], alpha=0.6)
    plt.title('Price vs Area')
    plt.xlabel('Area (sq ft)')
    plt.ylabel('Price (Lakhs)')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 3, 5)
    type_price = df.groupby('type')['price_in_lakh'].mean().sort_values(ascending=False)
    plt.bar(range(len(type_price)), type_price.values, alpha=0.7)
    plt.title('Average Price by Property Type')
    plt.xlabel('Property Type')
    plt.ylabel('Average Price (Lakhs)')
    plt.xticks(range(len(type_price)), type_price.index, rotation=45)
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 3, 6)
    status_price = df.groupby('status')['price_in_lakh'].mean()
    plt.bar(status_price.index, status_price.values, alpha=0.7)
    plt.title('Average Price by Construction Status')
    plt.xlabel('Status')
    plt.ylabel('Average Price (Lakhs)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../reports/eda_plots.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Visualizations saved to reports/eda_plots.png")

def feature_engineering(df):
    """Create engineered features."""
    print("\nCreating engineered features...")
    
    # Create new features
    df['log_area'] = np.log1p(df['area'])
    df['area_squared'] = df['area'] ** 2
    df['bhk_per_1000sqft'] = df['bhk'] / (df['area'] / 1000)
    df['price_area_ratio'] = df['price_in_lakh'] / df['area']
    
    # Handle infinite values
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    
    print("Feature engineering completed!")
    return df

def train_models(df):
    """Train and evaluate multiple models."""
    print("\nTraining models...")
    
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    # Select features
    feature_cols = ['bhk', 'area', 'log_area', 'area_squared', 'bhk_per_1000sqft']
    target_col = 'price_in_lakh'
    
    # Prepare data
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0, random_state=42),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"Training {name}...")
        
        # Train model
        model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'predictions': y_pred
        }
        
        print(f"  MAE: {mae:.2f}")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  R²: {r2:.3f}")
    
    return results, X_test, y_test

def evaluate_models(results, X_test, y_test):
    """Evaluate and visualize model performance."""
    print("\nEvaluating models...")
    
    # Create results comparison
    results_df = pd.DataFrame({
        'Model': list(results.keys()),
        'MAE': [results[name]['mae'] for name in results.keys()],
        'RMSE': [results[name]['rmse'] for name in results.keys()],
        'R²': [results[name]['r2'] for name in results.keys()]
    })
    
    results_df = results_df.sort_values('MAE')
    print("\nModel Performance Comparison (sorted by MAE):")
    print(results_df)
    
    # Visualize predictions
    plt.figure(figsize=(15, 5))
    
    for i, (name, result) in enumerate(results.items()):
        plt.subplot(1, 3, i+1)
        plt.scatter(y_test, result['predictions'], alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.title(f'{name}\nMAE: {result["mae"]:.2f}, R²: {result["r2"]:.3f}')
        plt.xlabel('Actual Price (Lakhs)')
        plt.ylabel('Predicted Price (Lakhs)')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../reports/model_predictions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return results_df

def save_results(df, results_df):
    """Save results and cleaned data."""
    print("\nSaving results...")
    
    # Create reports directory
    reports_dir = Path("../reports")
    reports_dir.mkdir(exist_ok=True)
    
    # Save cleaned data
    data_dir = Path("../data/clean")
    data_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(data_dir / "mumbai_clean.csv", index=False)
    
    # Save model results
    results_df.to_csv(reports_dir / "initial_model_results.csv", index=False)
    
    print("Results saved successfully!")
    print(f"  - Cleaned data: {data_dir / 'mumbai_clean.csv'}")
    print(f"  - Model results: {reports_dir / 'initial_model_results.csv'}")

def main():
    """Main function to run the complete analysis."""
    print("🏠 Mumbai House Prices - EDA & Modeling")
    print("=" * 50)
    
    # Load data
    df = load_data()
    
    # Clean data
    df = clean_data(df)
    
    # Explore data
    df = explore_data(df)
    
    # Feature engineering
    df = feature_engineering(df)
    
    # Train models
    results, X_test, y_test = train_models(df)
    
    # Evaluate models
    results_df = evaluate_models(results, X_test, y_test)
    
    # Save results
    save_results(df, results_df)
    
    print("\n🎯 Analysis completed successfully!")
    print("Next steps:")
    print("  1. Run: python -m src.train --csv data/clean/mumbai_clean.csv")
    print("  2. Start API: make serve")
    print("  3. Launch UI: make app")

if __name__ == "__main__":
    main()
