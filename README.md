# 🏠 Mumbai House Prices Predictor

An end-to-end machine learning project for predicting house prices in Mumbai, India. This comprehensive system includes data ingestion, preprocessing, model training, evaluation, explainability, and a production-ready API with an interactive web interface.

## 🎯 Project Overview

This project demonstrates best practices in ML engineering by providing:
- **Automated Data Pipeline**: Robust data ingestion, cleaning, and preprocessing
- **Multiple ML Models**: XGBoost, LightGBM, Random Forest, and Linear models
- **Production API**: FastAPI-based REST API for model inference
- **Interactive Web UI**: Streamlit-based interface with data exploration
- **Model Explainability**: SHAP-based feature importance analysis
- **Comprehensive Testing**: Unit tests and validation
- **Docker Support**: Containerized deployment

## 🏗️ Architecture

```
mumbai-prices/
├── data/                         # Dataset files (gitignored)
├── notebooks/                    # Jupyter notebooks for EDA
├── src/                         # Core ML modules
│   ├── data_ingest.py          # Data ingestion & cleaning
│   ├── preprocess.py           # Feature engineering & preprocessing
│   ├── train.py                # Model training & evaluation
│   ├── evaluate.py             # Model performance analysis
│   ├── explain.py              # SHAP explainability
│   ├── serve.py                # FastAPI serving
│   └── schemas.py              # Pydantic schemas
├── app/                         # Web application
│   └── webui/                  # Streamlit UI
├── models/                      # Trained models & artifacts
├── reports/                     # Analysis reports & SHAP plots
├── tests/                       # Unit tests
├── requirements.txt             # Python dependencies
├── pyproject.toml              # Project configuration
├── Makefile                    # Build automation
├── Dockerfile                  # Container configuration
└── docker-compose.yml          # Multi-service orchestration
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- pip
- make (optional, for automation)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd mumbai-prices
   ```

2. **Install dependencies**
   ```bash
   make install
   # or manually:
   pip install -r requirements.txt
   ```

3. **Prepare your data**
   - Place your Mumbai house prices CSV file in the project root
   - The file should have columns: `bhk`, `type`, `locality`, `area`, `price`, `price_unit`, `region`, `status`, `age`

4. **Clean and prepare data**
   ```bash
   python -m src.data_ingest --csv "Mumbai House Prices.csv"
   ```

5. **Train the model**
   ```bash
   make train
   # or manually:
   python -m src.train --csv data/clean/mumbai_clean.csv
   ```

6. **Start the API server**
   ```bash
   make serve
   # or manually:
   uvicorn src.serve:app --reload --port 8000
   ```

7. **Launch the web UI**
   ```bash
   make app
   # or manually:
   streamlit run app/webui/Home.py
   ```

## 📊 Data Schema

### Input Features

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `bhk` | Integer | Number of bedrooms (1-10) | 2 |
| `type` | Categorical | Property type | "apartment" |
| `locality` | String | Locality name | "Andheri West" |
| `area` | Float | Area in square feet | 750.0 |
| `region` | String | Region within Mumbai | "Andheri West" |
| `status` | Categorical | Construction status | "Ready to move" |
| `age` | Categorical | Property age | "New" |

### Target Variables

- **Primary**: `price_in_lakh` (price in lakhs of INR)
- **Secondary**: `price_per_sqft` (price per square foot)

### Price Conversion

The system automatically converts prices from the original format:
- **Lakh (L)**: 1 L = ₹100,000
- **Crore (Cr)**: 1 Cr = ₹10,000,000

## 🤖 Machine Learning Pipeline

### 1. Data Preprocessing
- **Validation**: Column presence and data type checks
- **Cleaning**: Duplicate removal, outlier capping (IQR method)
- **Encoding**: 
  - Categorical: One-hot encoding for low-cardinality, target encoding for high-cardinality
  - Numeric: Log transformation + standardization
- **Feature Engineering**: Interaction terms, area transformations

### 2. Model Training
- **Algorithms**: Linear Regression, Ridge, Random Forest, XGBoost, LightGBM
- **Validation**: 5-fold cross-validation with stratified sampling
- **Selection**: Best model chosen by MAE (Mean Absolute Error)
- **Persistence**: Complete pipeline saved for inference

### 3. Model Evaluation
- **Metrics**: MAE, RMSE, R², MAPE
- **Analysis**: Residual analysis, error breakdown by categories
- **Visualization**: Actual vs Predicted, residual plots, Q-Q plots

### 4. Explainability
- **SHAP Analysis**: Global and local feature importance
- **Feature Interactions**: Dependence plots for top features
- **Fallback**: Traditional feature importance for tree-based models

## 🌐 API Endpoints

### Base URL
```
http://localhost:8000
```

### Endpoints

#### 1. Health Check
```http
GET /health
```
**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "timestamp": "2024-01-01T12:00:00Z"
}
```

#### 2. Price Prediction
```http
POST /predict
```
**Request Body:**
```json
{
  "bhk": 2,
  "type": "apartment",
  "locality": "Andheri West",
  "area": 750.0,
  "region": "Andheri West",
  "status": "Ready to move",
  "age": "New"
}
```
**Response:**
```json
{
  "predicted_price_lakh": 85.5,
  "predicted_price_inr": 8550000,
  "confidence_interval_lower": 75.2,
  "confidence_interval_upper": 95.8
}
```

#### 3. Model Information
```http
GET /model-info
```

#### 4. API Documentation
```http
GET /docs
```

## 🖥️ Web Interface

The Streamlit web UI provides:

### 1. **Home Page**
- Interactive prediction form
- Real-time API status checking
- Prediction results with confidence intervals
- Price categorization (Budget/Mid-range/Premium)

### 2. **Data Exploration**
- Price distribution analysis
- Area vs Price relationships
- Locality-based price analysis
- Property type and status breakdowns

### 3. **Model Explanation**
- SHAP summary plots
- Feature importance visualizations
- Model performance metrics

### 4. **About Section**
- Project overview and architecture
- Technology stack information
- Getting started guide

## 🐳 Docker Deployment

### Build and Run
```bash
# Build the image
make docker-build

# Run with docker-compose
make docker-run

# Stop services
make docker-stop
```

### Manual Docker Commands
```bash
# Build image
docker build -t mumbai-prices .

# Run API
docker run -p 8000:8000 -v $(pwd)/data:/app/data -v $(pwd)/models:/app/models mumbai-prices

# Run Streamlit
docker run -p 8501:8501 -v $(pwd)/data:/app/data -v $(pwd)/models:/app/models mumbai-prices streamlit run app/webui/Home.py
```

## 🧪 Testing

### Run Tests
```bash
make test
# or manually:
pytest tests/ -v
```

### Test Coverage
- **Preprocessing**: Feature engineering, data splitting, pipeline creation
- **Training**: Model creation, evaluation, persistence
- **API**: Endpoint validation, response schemas, error handling

## 🔧 Development

### Code Quality
```bash
# Format code
make format

# Run linting
ruff check .

# Clean cache
make clean
```

### Project Configuration
- **Black**: Code formatting (88 character line length)
- **Ruff**: Fast Python linter with auto-fix
- **pyproject.toml**: Centralized configuration

## 📈 Performance Metrics

The model achieves competitive performance:

| Metric | Value | Description |
|--------|-------|-------------|
| **MAE** | Low | Mean Absolute Error for accurate predictions |
| **R²** | High | Coefficient of determination |
| **Cross-validation** | Robust | Consistent performance across data splits |
| **Inference Time** | <100ms | Fast API response times |

## 🚨 Error Handling

The system includes comprehensive error handling:

- **Data Validation**: Column presence, data type, value range checks
- **API Errors**: HTTP status codes, detailed error messages
- **Model Fallbacks**: Synthetic model creation when trained model unavailable
- **Graceful Degradation**: UI works with sample data when API unavailable

## 🔒 Security Features

- **Input Validation**: Pydantic schemas with strict validation
- **CORS Support**: Configurable cross-origin resource sharing
- **Error Sanitization**: No sensitive information in error messages
- **Rate Limiting**: Built-in FastAPI rate limiting capabilities

## 🌟 Key Features

### 1. **Production Ready**
- Comprehensive error handling
- Health check endpoints
- Docker containerization
- Environment-based configuration

### 2. **Developer Friendly**
- Clear project structure
- Comprehensive documentation
- Automated testing
- Code quality tools

### 3. **Scalable Architecture**
- Modular design
- Separation of concerns
- Configurable components
- Easy extension

### 4. **Interactive Experience**
- Real-time predictions
- Rich visualizations
- Responsive design
- Mobile-friendly interface

## 🤝 Contributing

This project demonstrates ML engineering best practices:

1. **Clean Architecture**: Modular, maintainable code structure
2. **Testing**: Comprehensive unit and integration tests
3. **Documentation**: Clear API docs and usage examples
4. **CI/CD Ready**: Automated testing and deployment support

## 📚 Additional Resources

### API Documentation
- Interactive docs: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Jupyter Notebooks
```bash
make eda
# Opens Jupyter Lab for data exploration
```

### Logs and Monitoring
- Application logs: Console output
- Model performance: `reports/` directory
- Training metrics: `reports/training_results.json`

## 🆘 Troubleshooting

### Common Issues

1. **API Not Starting**
   ```bash
   # Check if port 8000 is available
   lsof -i :8000
   # Kill process if needed
   kill -9 <PID>
   ```

2. **Model Loading Errors**
   ```bash
   # Ensure model file exists
   ls -la models/best_model.pkl
   # Re-train if missing
   make train
   ```

3. **Dependency Issues**
   ```bash
   # Reinstall requirements
   pip install -r requirements.txt --force-reinstall
   ```

4. **Data Loading Errors**
   ```bash
   # Check CSV format
   head -5 "Mumbai House Prices.csv"
   # Re-run data ingestion
   python -m src.data_ingest --csv "Mumbai House Prices.csv"
   ```

## 📄 License

This project is for educational and demonstration purposes. Please ensure compliance with data usage and licensing requirements for your specific use case.

## 🙏 Acknowledgments

- **Mumbai Housing Data**: Public dataset for residential property prices
- **Open Source Libraries**: scikit-learn, XGBoost, LightGBM, FastAPI, Streamlit
- **ML Engineering Community**: Best practices and architectural patterns

---

**Happy House Price Predicting! 🏠✨**
