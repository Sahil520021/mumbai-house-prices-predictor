#!/usr/bin/env python3
"""
Data ingestion module for Mumbai house prices dataset.
Handles validation, cleaning, and price standardization.
"""

import argparse
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Required columns for validation
REQUIRED_COLUMNS = [
    "bhk", "type", "locality", "area", "price", 
    "price_unit", "region", "status", "age"
]

# Valid price units
VALID_PRICE_UNITS = ["L", "Cr"]

# Valid property types
VALID_TYPES = [
    "apartment", "villa", "independent house", "studio apartment"
]

# Valid status values
VALID_STATUS = ["Ready to move", "Under Construction"]

# Valid age values
VALID_AGE = ["New", "Resale"]


def validate_columns(df: pd.DataFrame) -> bool:
    """Validate that all required columns are present."""
    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        logger.error(f"Missing required columns: {missing_cols}")
        return False
    return True


def clean_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize string columns."""
    df_clean = df.copy()
    
    # Clean string columns
    string_cols = ["type", "locality", "region", "status", "age"]
    for col in string_cols:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].astype(str).str.strip()
    
    # Standardize type column
    df_clean["type"] = df_clean["type"].str.lower()
    
    return df_clean


def convert_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Convert prices to INR and create standardized price columns."""
    df_conv = df.copy()
    
    # Validate price units
    invalid_units = df_conv[~df_conv["price_unit"].isin(VALID_PRICE_UNITS)]
    if not invalid_units.empty:
        logger.warning(f"Found {len(invalid_units)} rows with invalid price units")
        df_conv = df_conv[df_conv["price_unit"].isin(VALID_PRICE_UNITS)]
    
    # Convert to INR
    df_conv["price_in_inr"] = np.where(
        df_conv["price_unit"] == "L",
        df_conv["price"] * 100_000,
        df_conv["price"] * 10_000_000
    )
    
    # Create price in lakhs for readability
    df_conv["price_in_lakh"] = df_conv["price_in_inr"] / 100_000
    
    # Create price per sqft
    df_conv["price_per_sqft"] = df_conv["price_in_inr"] / df_conv["area"]
    
    return df_conv


def remove_outliers(df: pd.DataFrame, columns: list, method: str = "iqr") -> pd.DataFrame:
    """Remove outliers using IQR method."""
    df_clean = df.copy()
    
    for col in columns:
        if col in df_clean.columns:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Cap outliers instead of removing
            df_clean[col] = df_clean[col].clip(lower=lower_bound, upper=upper_bound)
            
            logger.info(f"Capped outliers in {col}: {lower_bound:.2f} to {upper_bound:.2f}")
    
    return df_clean


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Main data cleaning pipeline."""
    logger.info("Starting data cleaning...")
    
    # Initial validation
    if not validate_columns(df):
        raise ValueError("Missing required columns")
    
    # Remove duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    logger.info(f"Removed {initial_rows - len(df)} duplicate rows")
    
    # Clean string columns
    df = clean_string_columns(df)
    
    # Filter valid categorical values
    df = df[df["type"].isin(VALID_TYPES)]
    df = df[df["status"].isin(VALID_STATUS)]
    df = df[df["age"].isin(VALID_AGE)]
    
    # Remove rows with invalid numeric data
    df = df[df["area"] > 0]
    df = df[df["price"] > 0]
    df = df.dropna(subset=["price", "price_unit", "area"])
    
    # Convert prices
    df = convert_prices(df)
    
    # Remove outliers from numeric columns
    numeric_cols = ["area", "price_per_sqft"]
    df = remove_outliers(df, numeric_cols)
    
    logger.info(f"Final dataset: {len(df)} rows, {len(df.columns)} columns")
    return df


def main():
    """Main function for CLI usage."""
    parser = argparse.ArgumentParser(description="Ingest and clean Mumbai house prices data")
    parser.add_argument("--csv", required=True, help="Path to input CSV file")
    parser.add_argument("--output", default="data/clean/mumbai_clean.csv", 
                       help="Path to output cleaned CSV file")
    
    args = parser.parse_args()
    
    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        # Read data
        logger.info(f"Reading data from {args.csv}")
        df = pd.read_csv(args.csv)
        logger.info(f"Loaded {len(df)} rows")
        
        # Clean data
        df_clean = clean_data(df)
        
        # Save cleaned data
        df_clean.to_csv(output_path, index=False)
        logger.info(f"Saved cleaned data to {output_path}")
        
        # Print summary statistics
        logger.info("\nDataset Summary:")
        logger.info(f"Total properties: {len(df_clean):,}")
        logger.info(f"Price range: ₹{df_clean['price_in_lakh'].min():.2f}L - ₹{df_clean['price_in_lakh'].max():.2f}L")
        logger.info(f"Area range: {df_clean['area'].min():.0f} - {df_clean['area'].max():.0f} sqft")
        logger.info(f"Average price per sqft: ₹{df_clean['price_per_sqft'].mean():,.0f}")
        
    except Exception as e:
        logger.error(f"Error processing data: {e}")
        raise


if __name__ == "__main__":
    main()
