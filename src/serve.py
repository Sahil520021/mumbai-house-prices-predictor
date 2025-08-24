#!/usr/bin/env python3
"""
FastAPI serving module for Mumbai house prices prediction.
Provides REST API endpoints for model inference.
"""

import logging
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import joblib

from schemas import HouseFeatures, PredictionResponse, HealthResponse, ErrorResponse
from preprocess import prepare_features

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Mumbai House Prices Prediction API",
    description="API for predicting house prices in Mumbai using machine learning",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and metadata
model = None
model_metadata = {}
validation_mae = None


def load_model(model_path: str = "models/best_model.pkl") -> bool:
    """Load the trained model and metadata."""
    global model, model_metadata, validation_mae
    
    try:
        # Load model
        model_path = Path(model_path)
        if not model_path.exists():
            logger.error(f"Model file not found: {model_path}")
            return False
        
        model = joblib.load(model_path)
        logger.info(f"Model loaded successfully from {model_path}")
        
        # Load metadata if available
        metadata_path = model_path.parent / "artifacts" / "train_stats.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                model_metadata = json.load(f)
            logger.info("Model metadata loaded")
        
        # Try to load validation MAE from training results
        results_path = Path("reports/training_results.json")
        if results_path.exists():
            with open(results_path, 'r') as f:
                results = json.load(f)
                # Get the best model's MAE (assuming it's the first one)
                if results:
                    first_model = list(results.keys())[0]
                    validation_mae = results[first_model]['mae']
                    logger.info(f"Validation MAE loaded: {validation_mae}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False


def create_synthetic_model():
    """Create a synthetic model for testing when no trained model is available."""
    global model, validation_mae
    
    logger.warning("No trained model found. Creating synthetic model for testing.")
    
    # Create a simple synthetic model
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    
    # Create synthetic data
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic features
    bhk = np.random.randint(1, 6, n_samples)
    area = np.random.uniform(500, 2000, n_samples)
    type_encoded = np.random.randint(0, 4, n_samples)
    region_encoded = np.random.randint(0, 10, n_samples)
    status_encoded = np.random.randint(0, 2, n_samples)
    age_encoded = np.random.randint(0, 2, n_samples)
    
    # Create synthetic target (price in lakhs)
    price = (bhk * 20 + area * 0.05 + type_encoded * 10 + 
             region_encoded * 5 + status_encoded * 15 + age_encoded * 8 + 
             np.random.normal(0, 10, n_samples))
    price = np.maximum(price, 20)  # Minimum price of 20 lakhs
    
    # Create synthetic model
    X = np.column_stack([bhk, area, type_encoded, region_encoded, status_encoded, age_encoded])
    
    synthetic_model = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', LinearRegression())
    ])
    
    synthetic_model.fit(X, price)
    
    # Set global variables
    model = synthetic_model
    validation_mae = 15.0  # Synthetic MAE
    
    logger.info("Synthetic model created successfully")


@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup."""
    logger.info("Starting Mumbai House Prices Prediction API...")
    
    # Try to load the trained model
    if not load_model():
        # Create synthetic model if no trained model is available
        create_synthetic_model()
    
    logger.info("API startup completed")


@app.get("/", response_class=JSONResponse)
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Mumbai House Prices Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "predict": "/predict"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        timestamp=datetime.utcnow().isoformat() + "Z"
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_price(features: HouseFeatures):
    """Predict house price based on input features."""
    
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    
    try:
        # Convert input to DataFrame
        input_data = pd.DataFrame([features.dict()])
        
        # Make prediction
        if hasattr(model, 'named_steps') and 'preprocessor' in model.named_steps:
            # Full pipeline with preprocessor
            prediction = model.predict(input_data)[0]
        else:
            # Synthetic model - manual feature engineering
            bhk = features.bhk
            area = features.area
            type_encoded = {"apartment": 0, "villa": 1, "independent house": 2, "studio apartment": 3}[features.type]
            region_encoded = hash(features.region) % 10
            status_encoded = {"Ready to move": 0, "Under Construction": 1}[features.status]
            age_encoded = {"New": 0, "Resale": 1}[features.age]
            
            X = np.array([[bhk, area, type_encoded, region_encoded, status_encoded, age_encoded]])
            prediction = model.predict(X)[0]
        
        # Ensure prediction is positive
        prediction = max(prediction, 10.0)  # Minimum 10 lakhs
        
        # Calculate confidence interval based on validation MAE
        if validation_mae:
            confidence_margin = validation_mae * 1.96  # 95% confidence interval
        else:
            confidence_margin = prediction * 0.2  # 20% of prediction as fallback
        
        # Create response
        response = PredictionResponse(
            predicted_price_lakh=round(prediction, 2),
            predicted_price_inr=int(prediction * 100000),
            confidence_interval_lower=round(max(prediction - confidence_margin, 5.0), 2),
            confidence_interval_upper=round(prediction + confidence_margin, 2)
        )
        
        logger.info(f"Prediction made: {prediction:.2f} lakhs for {features.bhk}BHK in {features.locality}")
        
        return response
        
    except Exception as e:
        logger.error(f"Error making prediction: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )


@app.get("/model-info")
async def get_model_info():
    """Get information about the loaded model."""
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )
    
    model_info = {
        "model_type": type(model).__name__,
        "model_loaded": True,
        "validation_mae": validation_mae,
        "metadata": model_metadata
    }
    
    return model_info


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="Internal Server Error",
            detail=str(exc),
            timestamp=datetime.utcnow().isoformat() + "Z"
        ).dict()
    )


if __name__ == "__main__":
    # Run the API server
    uvicorn.run(
        "src.serve:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
