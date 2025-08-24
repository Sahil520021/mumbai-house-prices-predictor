#!/usr/bin/env python3
"""
Pydantic schemas for Mumbai house prices prediction API.
"""

from typing import Literal
from pydantic import BaseModel, Field, PositiveFloat


class HouseFeatures(BaseModel):
    """Input schema for house price prediction."""
    
    bhk: int = Field(..., ge=1, le=10, description="Number of bedrooms (1-10)")
    type: Literal["apartment", "villa", "independent house", "studio apartment"] = Field(
        ..., description="Type of property"
    )
    locality: str = Field(..., min_length=1, max_length=200, description="Locality name")
    area: PositiveFloat = Field(..., gt=0, le=10000, description="Area in square feet (1-10000)")
    region: str = Field(..., min_length=1, max_length=100, description="Region within Mumbai")
    status: Literal["Ready to move", "Under Construction"] = Field(
        ..., description="Construction status"
    )
    age: Literal["New", "Resale"] = Field(..., description="Property age category")
    
    class Config:
        schema_extra = {
            "example": {
                "bhk": 2,
                "type": "apartment",
                "locality": "Andheri West",
                "area": 750.0,
                "region": "Andheri West",
                "status": "Ready to move",
                "age": "New"
            }
        }


class PredictionResponse(BaseModel):
    """Output schema for house price prediction."""
    
    predicted_price_lakh: float = Field(..., description="Predicted price in lakhs")
    predicted_price_inr: int = Field(..., description="Predicted price in INR")
    confidence_interval_lower: float = Field(..., description="Lower bound of confidence interval")
    confidence_interval_upper: float = Field(..., description="Upper bound of confidence interval")
    
    class Config:
        schema_extra = {
            "example": {
                "predicted_price_lakh": 85.5,
                "predicted_price_inr": 8550000,
                "confidence_interval_lower": 75.2,
                "confidence_interval_upper": 95.8
            }
        }


class HealthResponse(BaseModel):
    """Health check response schema."""
    
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether the model is loaded")
    timestamp: str = Field(..., description="Current timestamp")
    
    class Config:
        schema_extra = {
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "timestamp": "2024-01-01T12:00:00Z"
            }
        }


class ErrorResponse(BaseModel):
    """Error response schema."""
    
    error: str = Field(..., description="Error message")
    detail: str = Field(..., description="Detailed error information")
    timestamp: str = Field(..., description="Error timestamp")
    
    class Config:
        schema_extra = {
            "example": {
                "error": "Validation Error",
                "detail": "Invalid input parameters",
                "timestamp": "2024-01-01T12:00:00Z"
            }
        }
