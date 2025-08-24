#!/usr/bin/env python3
"""
Tests for the FastAPI serving module.
"""

import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
import json

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from serve import app


class TestAPI:
    """Test cases for the FastAPI endpoints."""
    
    def setup_method(self):
        """Set up test client."""
        self.client = TestClient(app)
    
    def test_root_endpoint(self):
        """Test the root endpoint."""
        response = self.client.get("/")
        assert response.status_code == 200
        
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "docs" in data
        assert "health" in data
        assert "predict" in data
    
    def test_health_endpoint(self):
        """Test the health check endpoint."""
        response = self.client.get("/health")
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "timestamp" in data
    
    def test_model_info_endpoint(self):
        """Test the model info endpoint."""
        response = self.client.get("/model-info")
        # This might fail if no model is loaded, which is expected in test environment
        if response.status_code == 503:
            # Model not loaded is expected in test environment
            assert "Model not loaded" in response.json()["detail"]
        else:
            assert response.status_code == 200
            data = response.json()
            assert "model_type" in data
            assert "model_loaded" in data
    
    def test_predict_endpoint_valid_input(self):
        """Test prediction endpoint with valid input."""
        valid_input = {
            "bhk": 2,
            "type": "apartment",
            "locality": "Andheri West",
            "area": 750.0,
            "region": "Andheri West",
            "status": "Ready to move",
            "age": "New"
        }
        
        response = self.client.post("/predict", json=valid_input)
        
        if response.status_code == 503:
            # Model not loaded is expected in test environment
            assert "Model not loaded" in response.json()["detail"]
        else:
            assert response.status_code == 200
            data = response.json()
            assert "predicted_price_lakh" in data
            assert "predicted_price_inr" in data
            assert "confidence_interval_lower" in data
            assert "confidence_interval_upper" in data
    
    def test_predict_endpoint_invalid_input(self):
        """Test prediction endpoint with invalid input."""
        invalid_input = {
            "bhk": -1,  # Invalid negative BHK
            "type": "invalid_type",
            "locality": "",
            "area": 0,  # Invalid area
            "region": "",
            "status": "invalid_status",
            "age": "invalid_age"
        }
        
        response = self.client.post("/predict", json=invalid_input)
        # Should fail validation
        assert response.status_code == 422
    
    def test_predict_endpoint_missing_fields(self):
        """Test prediction endpoint with missing required fields."""
        incomplete_input = {
            "bhk": 2,
            "type": "apartment"
            # Missing other required fields
        }
        
        response = self.client.post("/predict", json=incomplete_input)
        # Should fail validation
        assert response.status_code == 422
    
    def test_global_exception_handler(self):
        """Test global exception handling."""
        # This test would require mocking to trigger an exception
        # For now, just verify the endpoint exists
        response = self.client.get("/health")
        assert response.status_code == 200


if __name__ == "__main__":
    pytest.main([__file__])
