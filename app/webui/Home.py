#!/usr/bin/env python3
"""
Streamlit web UI for Mumbai house prices prediction.
Provides interactive form and EDA visualizations.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import json
from pathlib import Path
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Mumbai House Prices Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# API configuration
API_BASE_URL = "http://localhost:8000"

# Load data function
@st.cache_data(ttl=300)  # Cache for 5 minutes
def load_data():
    """Load the cleaned Mumbai house prices data."""
    try:
        # Try to load cleaned data
        data_path = Path("data/clean/mumbai_clean.csv")
        if data_path.exists():
            df = pd.read_csv(data_path)
            st.success(f"✅ Loaded {len(df):,} properties from cleaned dataset")
            return df
        else:
            # Load original data and clean it
            original_path = Path("Mumbai House Prices.csv")
            if original_path.exists():
                df = pd.read_csv(original_path)
                st.info(f"📝 Loaded {len(df):,} properties from original dataset (cleaning...)")
                # Basic cleaning
                df = df.dropna(subset=['price', 'price_unit', 'area'])
                df = df[df['area'] > 0]
                df = df[df['price'] > 0]
                
                # Convert prices
                df['price_in_inr'] = np.where(
                    df['price_unit'] == 'L',
                    df['price'] * 100000,
                    df['price'] * 10000000
                )
                df['price_in_lakh'] = df['price_in_inr'] / 100000
                df['price_per_sqft'] = df['price_in_inr'] / df['area']
                
                st.success(f"✅ Cleaned dataset: {len(df):,} properties")
                return df
            else:
                # Create synthetic data if no CSV is available
                st.warning("⚠️ No data files found. Using synthetic data.")
                return create_synthetic_data()
    except Exception as e:
        st.error(f"❌ Error loading data: {e}")
        st.warning("⚠️ Using synthetic data due to error.")
        return create_synthetic_data()

def create_synthetic_data():
    """Create synthetic data for demonstration."""
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic data
    bhk = np.random.randint(1, 6, n_samples)
    area = np.random.uniform(500, 2000, n_samples)
    types = np.random.choice(['apartment', 'villa', 'independent house', 'studio apartment'], n_samples)
    localities = [f"Locality_{i}" for i in range(1, 21)]
    locality = np.random.choice(localities, n_samples)
    regions = ['Andheri West', 'Bandra West', 'Worli', 'Powai', 'Thane West']
    region = np.random.choice(regions, n_samples)
    status = np.random.choice(['Ready to move', 'Under Construction'], n_samples)
    age = np.random.choice(['New', 'Resale'], n_samples)
    
    # Generate realistic prices
    base_price = bhk * 20 + area * 0.05
    price_in_lakh = base_price + np.random.normal(0, 10, n_samples)
    price_in_lakh = np.maximum(price_in_lakh, 20)
    
    df = pd.DataFrame({
        'bhk': bhk,
        'type': types,
        'locality': locality,
        'area': area,
        'region': region,
        'status': status,
        'age': age,
        'price_in_lakh': price_in_lakh,
        'price_per_sqft': price_in_lakh * 100000 / area
    })
    
    return df

# API functions
def check_api_health():
    """Check if the API is running."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def get_prediction(features):
    """Get prediction from the API."""
    try:
        response = requests.post(
            f"{API_BASE_URL}/predict",
            json=features,
            timeout=10
        )
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
    except Exception as e:
        st.error(f"Error calling API: {e}")
        return None

# Main app
def main():
    # Header
    st.markdown('<h1 class="main-header">🏠 Mumbai House Prices Predictor</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["Home", "Data Exploration", "Model Explanation", "About"]
    )
    
    if page == "Home":
        show_home_page()
    elif page == "Data Exploration":
        show_data_exploration()
    elif page == "Model Explanation":
        show_model_explanation()
    elif page == "About":
        show_about_page()

def show_home_page():
    """Display the main prediction form."""
    st.header("🏠 House Price Prediction")
    
    # Load data to get valid options for dropdowns
    df = load_data()
    
    if df is None or df.empty:
        st.error("❌ No data available. Please check your dataset.")
        return
    
    # Get unique values for dropdowns
    localities = sorted(df['locality'].unique())
    regions = sorted(df['region'].unique())
    
    # Check API health
    api_healthy = check_api_health()
    
    if api_healthy:
        st.success("✅ API is running and ready for predictions!")
    else:
        st.warning("⚠️ API is not running. Showing sample predictions instead.")
    
    # Prediction form
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            bhk = st.number_input("Number of Bedrooms (BHK)", min_value=1, max_value=10, value=2)
            property_type = st.selectbox("Property Type", ["apartment", "villa", "independent house", "studio apartment"])
            area = st.number_input("Area (sq ft)", min_value=100.0, max_value=10000.0, value=750.0, step=50.0)
            region = st.selectbox("Region", regions, index=regions.index("Andheri West") if "Andheri West" in regions else 0)
        
        with col2:
            # Add search functionality for locality if there are many options
            if len(localities) > 50:
                locality_search = st.text_input("🔍 Search Locality", placeholder="Type to search localities...")
                if locality_search:
                    filtered_localities = [loc for loc in localities if locality_search.lower() in loc.lower()]
                else:
                    filtered_localities = localities
                locality = st.selectbox("Locality", filtered_localities, index=filtered_localities.index("Andheri West") if "Andheri West" in filtered_localities else 0)
            else:
                locality = st.selectbox("Locality", localities, index=localities.index("Andheri West") if "Andheri West" in localities else 0)
            
            status = st.selectbox("Status", ["Ready to move", "Under Construction"])
            age = st.selectbox("Age", ["New", "Resale"])
        
        # Show available options info
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"📍 **Available Regions**: {len(regions)} options")
            if len(regions) <= 10:
                st.write("Regions:", ", ".join(regions[:5]) + ("..." if len(regions) > 5 else ""))
        
        with col2:
            st.info(f"🏘️ **Available Localities**: {len(localities)} options")
            if len(localities) <= 10:
                st.write("Localities:", ", ".join(localities[:5]) + ("..." if len(localities) > 5 else ""))
        
        submitted = st.form_submit_button("🚀 Predict Price")
        
        # Show selection validation
        if locality and region:
            # Check if locality exists in the selected region
            locality_in_region = df[(df['locality'] == locality) & (df['region'] == region)]
            if len(locality_in_region) > 0:
                st.success(f"✅ **{locality}** is a valid locality in **{region}** ({len(locality_in_region)} properties available)")
            else:
                st.warning(f"⚠️ **{locality}** may not be in **{region}**. Consider selecting a different combination.")
        
        # Show sample data for selected locality if available
        if locality and len(df[df['locality'] == locality]) > 0:
            locality_data = df[df['locality'] == locality]
            st.info(f"📊 **{locality}** has {len(locality_data)} properties with average price: ₹{locality_data['price_in_lakh'].mean():.1f}L")
    
    if submitted:
        # Prepare features
        features = {
            "bhk": bhk,
            "type": property_type,
            "locality": locality,
            "area": area,
            "region": region,
            "status": status,
            "age": age
        }
        
        if api_healthy:
            # Get prediction from API
            prediction = get_prediction(features)
            
            if prediction:
                display_prediction_results(prediction, features)
        else:
            # Show sample prediction
            show_sample_prediction(features)

def display_prediction_results(prediction, features):
    """Display the prediction results."""
    st.success("✅ Prediction completed successfully!")
    
    # Create metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Predicted Price (Lakhs)",
            f"₹{prediction['predicted_price_lakh']:.2f}L",
            delta=f"±{prediction['predicted_price_lakh'] * 0.1:.1f}L"
        )
    
    with col2:
        st.metric(
            "Predicted Price (INR)",
            f"₹{prediction['predicted_price_inr']:,}",
            delta=""
        )
    
    with col3:
        confidence_range = prediction['confidence_interval_upper'] - prediction['confidence_interval_lower']
        st.metric(
            "Confidence Range",
            f"₹{confidence_range:.1f}L",
            delta="95% confidence"
        )
    
    # Detailed results
    st.markdown("### 📊 Prediction Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Input Features:**")
        for key, value in features.items():
            st.write(f"• **{key.title()}**: {value}")
    
    with col2:
        st.markdown("**Prediction Results:**")
        st.write(f"• **Price Range**: ₹{prediction['confidence_interval_lower']:.1f}L - ₹{prediction['confidence_interval_upper']:.1f}L")
        st.write(f"• **Price per sq ft**: ₹{prediction['predicted_price_inr'] / features['area']:,.0f}")
        
        # Price category
        price = prediction['predicted_price_lakh']
        if price < 50:
            category = "Budget"
            color = "green"
        elif price < 100:
            category = "Mid-range"
            color = "orange"
        else:
            category = "Premium"
            color = "red"
        
        st.write(f"• **Category**: :{color}[{category}]")

def show_sample_prediction(features):
    """Show a sample prediction when API is not available."""
    st.info("📝 Sample Prediction (API not running)")
    
    # Simple rule-based prediction
    base_price = features['bhk'] * 25 + features['area'] * 0.08
    
    # Adjustments based on features
    type_multiplier = {"apartment": 1.0, "villa": 1.5, "independent house": 1.3, "studio apartment": 0.9}
    status_multiplier = {"Ready to move": 1.1, "Under Construction": 1.0}
    age_multiplier = {"New": 1.2, "Resale": 1.0}
    
    predicted_price = base_price * type_multiplier[features['type']] * status_multiplier[features['status']] * age_multiplier[features['age']]
    predicted_price = max(predicted_price, 20)  # Minimum 20 lakhs
    
    # Display results
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Sample Price (Lakhs)", f"₹{predicted_price:.1f}L")
    
    with col2:
        st.metric("Sample Price (INR)", f"₹{predicted_price * 100000:,.0f}")
    
    with col3:
        st.metric("Price per sq ft", f"₹{predicted_price * 100000 / features['area']:,.0f}")
    
    st.warning("This is a sample prediction. For accurate results, please start the API server.")

def show_data_exploration():
    """Display data exploration and visualization."""
    st.header("📊 Data Exploration")
    
    # Load data with better error handling
    try:
        df = load_data()
        
        if df is None or df.empty:
            st.error("❌ No data available for exploration.")
            return
        
        # Debug information
        st.info(f"📋 **Dataset Info**: {len(df):,} properties, {len(df.columns)} columns")
        
        # Verify required columns exist
        required_columns = ['bhk', 'type', 'locality', 'area', 'price_in_lakh', 'price_per_sqft', 'region', 'status', 'age']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            st.error(f"❌ Missing required columns: {missing_columns}")
            st.write("Available columns:", df.columns.tolist())
            return
        
        # Data quality check section
        st.subheader("🔍 Data Quality Check")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Properties", f"{len(df):,}")
            st.metric("Missing Values", f"{df.isnull().sum().sum():,}")
        
        with col2:
            st.metric("Unique Localities", f"{df['locality'].nunique():,}")
            st.metric("Unique Regions", f"{df['region'].nunique():,}")
        
        with col3:
            st.metric("Price Range (Lakhs)", f"{df['price_in_lakh'].min():.1f} - {df['price_in_lakh'].max():.1f}")
            st.metric("Area Range (sq ft)", f"{df['area'].min():.0f} - {df['area'].max():.0f}")
        
        # Check for potential data issues
        st.markdown("**⚠️ Data Quality Issues (if any):**")
        
        issues = []
        if df['price_per_sqft'].max() > 50000:
            issues.append(f"• **Extreme prices**: Some properties have prices > ₹50k/sq ft (max: ₹{df['price_per_sqft'].max():,.0f}/sq ft)")
        
        if df['area'].max() > 10000:
            issues.append(f"• **Large areas**: Some properties have areas > 10,000 sq ft (max: {df['area'].max():,.0f} sq ft)")
        
        if df['bhk'].max() > 10:
            issues.append(f"• **High BHK**: Some properties have > 10 BHK (max: {df['bhk'].max()})")
        
        if len(issues) == 0:
            st.success("✅ No major data quality issues detected!")
        else:
            for issue in issues:
                st.warning(issue)
        
        # Data quality insights
        st.markdown("**🔍 Data Quality Insights:**")
        
        # Check for suspicious patterns
        price_95th = df['price_per_sqft'].quantile(0.95)
        extreme_prices = df[df['price_per_sqft'] > price_95th]
        
        if len(extreme_prices) > 0:
            st.info(f"📊 **Extreme Price Analysis**: {len(extreme_prices):,} properties ({len(extreme_prices)/len(df)*100:.1f}%) have prices above ₹{price_95th:,.0f}/sq ft")
            
            # Check if extreme prices are concentrated in certain areas
            extreme_by_region = extreme_prices['region'].value_counts().head(5)
            if len(extreme_by_region) > 0:
                st.write("**Top regions with extreme prices:**")
                for region, count in extreme_by_region.items():
                    st.write(f"• **{region}**: {count} properties")
            
            # Check for suspicious exact price matches
            exact_matches = extreme_prices['price_per_sqft'].value_counts()
            if len(exact_matches) < len(extreme_prices) * 0.5:  # If more than 50% have unique prices
                st.success("✅ Extreme prices show natural variation (good data quality)")
            else:
                st.warning("⚠️ Many extreme prices are identical (potential data quality issue)")
        
        st.markdown("---")
        
        # Price distribution
        st.subheader("💰 Price Distribution")
        try:
            # Create price distribution with outlier handling
            price_95th = df['price_in_lakh'].quantile(0.95)
            price_99th = df['price_in_lakh'].quantile(0.99)
            
            # Create two charts: one with outliers, one without
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**📊 Full Price Range (with outliers):**")
                fig1 = px.histogram(
                    df, x='price_in_lakh', nbins=50,
                    title="All Prices (including outliers)",
                    labels={'price_in_lakh': 'Price (Lakhs)', 'count': 'Number of Properties'}
                )
                fig1.update_layout(xaxis_title="Price (Lakhs)", yaxis_title="Count", height=300)
                st.plotly_chart(fig1, use_container_width=True)
            
            with col2:
                st.markdown("**📊 Normal Price Range (95th percentile):**")
                # Filter to 95th percentile for better visualization
                df_normal = df[df['price_in_lakh'] <= price_95th]
                fig2 = px.histogram(
                    df_normal, x='price_in_lakh', nbins=30,
                    title=f"Prices up to ₹{price_95th:.0f}L (95th percentile)",
                    labels={'price_in_lakh': 'Price (Lakhs)', 'count': 'Number of Properties'}
                )
                fig2.update_layout(xaxis_title="Price (Lakhs)", yaxis_title="Count", height=300)
                st.plotly_chart(fig2, use_container_width=True)
            
            # Show price statistics
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**📊 Price Statistics:**")
                st.write(f"• **Mean**: ₹{df['price_in_lakh'].mean():.1f}L")
                st.write(f"• **Median**: ₹{df['price_in_lakh'].median():.1f}L")
                st.write(f"• **Std Dev**: ₹{df['price_in_lakh'].std():.1f}L")
                st.write(f"• **95th Percentile**: ₹{price_95th:.1f}L")
            
            with col2:
                st.markdown("**📈 Price Percentiles:**")
                st.write(f"• **25th**: ₹{df['price_in_lakh'].quantile(0.25):.1f}L")
                st.write(f"• **75th**: ₹{df['price_in_lakh'].quantile(0.75):.1f}L")
                st.write(f"• **90th**: ₹{df['price_in_lakh'].quantile(0.90):.1f}L")
                st.write(f"• **99th**: ₹{price_99th:.1f}L")
            
            # Outlier summary
            outliers_count = len(df[df['price_in_lakh'] > price_95th])
            st.info(f"📊 **Outlier Analysis**: {outliers_count:,} properties ({outliers_count/len(df)*100:.1f}%) have prices above ₹{price_95th:.0f}L (95th percentile)")
                
        except Exception as e:
            st.error(f"❌ Error creating price distribution chart: {e}")
        
        # Price vs Area scatter
        st.subheader("📐 Price vs Area Relationship")
        try:
            fig = px.scatter(
                df, x='area', y='price_in_lakh', color='type',
                title="House Prices vs Area by Property Type",
                labels={'area': 'Area (sq ft)', 'price_in_lakh': 'Price (Lakhs)', 'type': 'Property Type'}
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Show correlation
            correlation = df['area'].corr(df['price_in_lakh'])
            st.info(f"📊 **Correlation between Area and Price**: {correlation:.3f}")
            
        except Exception as e:
            st.error(f"❌ Error creating scatter plot: {e}")
        
        # Price per sq ft by locality (top 20)
        st.subheader("🏘️ Price per sq ft by Locality (Top 20)")
        
        try:
            # Calculate price per sq ft by locality with better handling
            locality_stats = df.groupby('locality').agg({
                'price_per_sqft': ['mean', 'count', 'std']
            }).round(2)
            locality_stats.columns = ['avg_price_per_sqft', 'property_count', 'std_dev']
            locality_stats = locality_stats.reset_index()
            
            # Filter to localities with at least 2 properties
            locality_stats = locality_stats[locality_stats['property_count'] >= 2]
            
            # Handle extreme outliers - cap prices at 95th percentile for better visualization
            price_95th = df['price_per_sqft'].quantile(0.95)
            st.info(f"📊 **Note**: Prices are capped at 95th percentile (₹{price_95th:,.0f}/sq ft) for better visualization")
            
            # Create a more meaningful ranking by considering both price and property count
            locality_stats['price_score'] = locality_stats['avg_price_per_sqft'] * np.log(locality_stats['property_count'] + 1)
            locality_stats = locality_stats.sort_values('price_score', ascending=False).head(20)
            
            # Create a more informative chart with better price range
            fig = px.bar(
                locality_stats,
                x='avg_price_per_sqft',
                y='locality',
                orientation='h',
                title="Average Price per sq ft by Locality (Top 20) - Outliers Handled",
                labels={'avg_price_per_sqft': 'Price per sq ft (INR)', 'locality': 'Locality'},
                hover_data=['property_count', 'std_dev']
            )
            
            # Improve chart appearance with better x-axis range
            max_price = min(locality_stats['avg_price_per_sqft'].max(), price_95th)
            fig.update_layout(
                xaxis_title="Price per sq ft (INR)",
                yaxis_title="Locality",
                height=600,
                showlegend=False,
                xaxis=dict(range=[0, max_price * 1.1])  # Set reasonable x-axis range
            )
            
            # Add hover template
            fig.update_traces(
                hovertemplate="<b>%{y}</b><br>" +
                             "Avg Price: ₹%{x:,.0f}/sq ft<br>" +
                             "Properties: %{customdata[0]}<br>" +
                             "Std Dev: ₹%{customdata[1]:,.0f}<extra></extra>"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Show additional statistics
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**📊 Price per sq ft Statistics:**")
                st.write(f"• **Overall Average**: ₹{df['price_per_sqft'].mean():,.0f}/sq ft")
                st.write(f"• **Median**: ₹{df['price_per_sqft'].median():,.0f}/sq ft")
                st.write(f"• **95th Percentile**: ₹{price_95th:,.0f}/sq ft")
                st.write(f"• **Max (Raw)**: ₹{df['price_per_sqft'].max():,.0f}/sq ft")
            
            with col2:
                st.markdown("**🏘️ Top 5 Most Expensive Localities:**")
                top_5 = locality_stats.head(5)
                for i, (_, row) in enumerate(top_5.iterrows(), 1):
                    price = row['avg_price_per_sqft']
                    if price > price_95th:
                        price_display = f"₹{price_95th:,.0f}+/sq ft (capped)"
                    else:
                        price_display = f"₹{price:,.0f}/sq ft"
                    st.write(f"{i}. **{row['locality']}**: {price_display} ({row['property_count']} properties)")
            
            # Show outlier analysis
            st.markdown("**⚠️ Outlier Analysis:**")
            extreme_localities = df[df['price_per_sqft'] > price_95th]['locality'].value_counts().head(10)
            if len(extreme_localities) > 0:
                st.warning(f"Found {len(extreme_localities)} localities with extreme prices (>95th percentile)")
                st.write("These may represent premium properties or data quality issues:")
                for locality, count in extreme_localities.items():
                    st.write(f"• **{locality}**: {count} properties")
            else:
                st.success("✅ No extreme price outliers detected")
                
        except Exception as e:
            st.error(f"❌ Error creating locality chart: {e}")
            st.write("Debug info:", str(e))
        
        # Price by status and age
        st.subheader("🏗️ Price by Status and Age")
        try:
            status_age_avg = df.groupby(['status', 'age'])['price_in_lakh'].mean().unstack()
            
            # Handle missing values and create better chart
            status_age_avg = status_age_avg.fillna(0)
            
            fig = px.bar(
                status_age_avg,
                title="Average Price by Status and Age",
                labels={'value': 'Price (Lakhs)', 'index': 'Status', 'variable': 'Age'},
                barmode='group'
            )
            
            fig.update_layout(
                xaxis_title="Status",
                yaxis_title="Average Price (Lakhs)",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Show the actual values
            st.markdown("**📊 Average Prices by Status and Age:**")
            st.dataframe(status_age_avg.round(2))
            
        except Exception as e:
            st.error(f"❌ Error creating status/age chart: {e}")
        
        # BHK distribution
        st.subheader("🛏️ BHK Distribution")
        try:
            bhk_counts = df['bhk'].value_counts().sort_index()
            
            # Create a better BHK chart
            fig = px.bar(
                x=bhk_counts.index,
                y=bhk_counts.values,
                title="Distribution of Properties by BHK",
                labels={'x': 'Number of Bedrooms (BHK)', 'y': 'Number of Properties'}
            )
            
            fig.update_layout(
                xaxis_title="Number of Bedrooms (BHK)",
                yaxis_title="Number of Properties",
                height=400
            )
            
            # Add value labels on bars
            fig.update_traces(
                texttemplate='%{y:,}',
                textposition='outside'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Show BHK statistics
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**📊 BHK Statistics:**")
                st.write(f"• **Total Properties**: {len(df):,}")
                st.write(f"• **Most Common**: {bhk_counts.idxmax()} BHK ({bhk_counts.max():,} properties)")
                st.write(f"• **Average BHK**: {df['bhk'].mean():.1f}")
            
            with col2:
                st.markdown("**🏠 BHK Breakdown:**")
                for bhk in sorted(bhk_counts.index):
                    count = bhk_counts[bhk]
                    percentage = (count / len(df)) * 100
                    st.write(f"• **{bhk} BHK**: {count:,} ({percentage:.1f}%)")
                    
        except Exception as e:
            st.error(f"❌ Error creating BHK chart: {e}")
        
        # Property type distribution
        st.subheader("🏢 Property Type Distribution")
        try:
            type_counts = df['type'].value_counts()
            
            fig = px.pie(
                values=type_counts.values,
                names=type_counts.index,
                title="Distribution of Properties by Type"
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Show type statistics
            st.markdown("**📊 Property Type Statistics:**")
            for prop_type, count in type_counts.items():
                percentage = (count / len(df)) * 100
                avg_price = df[df['type'] == prop_type]['price_in_lakh'].mean()
                st.write(f"• **{prop_type}**: {count:,} properties ({percentage:.1f}%) - Avg: ₹{avg_price:.1f}L")
                
        except Exception as e:
            st.error(f"❌ Error creating property type chart: {e}")
            
    except Exception as e:
        st.error(f"❌ Error in data exploration: {e}")
        st.write("Please check your data file and try again.")
        import traceback
        st.code(traceback.format_exc())

def show_model_explanation():
    """Display model explanation and SHAP plots."""
    st.header("🤖 Model Explanation")
    
    # Check if SHAP plots exist
    shap_dir = Path("reports/shap")
    
    if shap_dir.exists():
        st.success("✅ Model explanation plots found!")
        
        # Display SHAP summary plot
        shap_summary = shap_dir / "shap_summary.png"
        if shap_summary.exists():
            st.subheader("📊 SHAP Summary Plot")
            st.image(str(shap_summary), use_column_width=True)
        
        # Display SHAP bar plot
        shap_bar = shap_dir / "shap_bar.png"
        if shap_bar.exists():
            st.subheader("📈 Feature Importance (SHAP)")
            st.image(str(shap_bar), use_column_width=True)
        
        # Display feature importance CSV if available
        importance_csv = shap_dir / "feature_importance.csv"
        if importance_csv.exists():
            st.subheader("📋 Feature Importance Table")
            importance_df = pd.read_csv(importance_csv)
            st.dataframe(importance_df.head(20))
    
    else:
        st.info("📝 Model explanation plots not found yet.")
        st.write("To generate model explanations:")
        st.code("python -m src.explain --model models/best_model.pkl --data data/clean/mumbai_clean.csv")
        
        # Show sample feature importance
        st.subheader("📊 Sample Feature Importance")
        st.write("Based on typical house price factors:")
        
        features = {
            "Area (sq ft)": 0.35,
            "Number of Bedrooms (BHK)": 0.25,
            "Locality": 0.20,
            "Property Type": 0.10,
            "Region": 0.05,
            "Status": 0.03,
            "Age": 0.02
        }
        
        fig = px.bar(
            x=list(features.values()),
            y=list(features.keys()),
            orientation='h',
            title="Typical Feature Importance for House Prices"
        )
        fig.update_layout(xaxis_title="Importance Score", yaxis_title="Feature")
        st.plotly_chart(fig, use_container_width=True)

def show_about_page():
    """Display information about the project."""
    st.header("ℹ️ About This Project")
    
    st.markdown("""
    ## 🎯 Project Overview
    
    This is an end-to-end machine learning project for predicting house prices in Mumbai, India.
    The system uses advanced ML algorithms to analyze various property features and provide accurate price predictions.
    
    ## 🏗️ Architecture
    
    - **Data Pipeline**: Automated data ingestion, cleaning, and preprocessing
    - **ML Models**: Multiple algorithms including XGBoost, LightGBM, and Random Forest
    - **API Service**: FastAPI-based REST API for model inference
    - **Web UI**: Streamlit-based interactive interface
    - **Explainability**: SHAP-based model interpretation
    
    ## 🚀 Features
    
    - **Price Prediction**: Predict house prices based on property features
    - **Data Exploration**: Interactive visualizations of the Mumbai housing market
    - **Model Explanation**: Understand how features influence predictions
    - **API Access**: RESTful API for integration with other systems
    
    ## 📊 Dataset
    
    The model is trained on comprehensive Mumbai residential property data including:
    - Property details (BHK, type, area)
    - Location information (locality, region)
    - Construction details (status, age)
    - Historical price data
    
    ## 🛠️ Technology Stack
    
    - **Python 3.11+**
    - **Machine Learning**: scikit-learn, XGBoost, LightGBM
    - **API Framework**: FastAPI
    - **Web UI**: Streamlit
    - **Explainability**: SHAP
    - **Data Processing**: pandas, numpy
    
    ## 📁 Project Structure
    
    ```
    mumbai-prices/
    ├── src/           # Core ML modules
    ├── app/           # Web UI
    ├── models/        # Trained models
    ├── reports/       # Analysis reports
    ├── data/          # Dataset files
    └── tests/         # Unit tests
    ```
    
    ## 🔧 Getting Started
    
    1. Install dependencies: `make install`
    2. Clean data: `python -m src.data_ingest --csv "Mumbai House Prices.csv"`
    3. Train model: `make train`
    4. Start API: `make serve`
    5. Launch UI: `make app`
    
    ## 📈 Model Performance
    
    The model achieves competitive performance metrics:
    - **MAE**: Low mean absolute error for accurate predictions
    - **R²**: High coefficient of determination
    - **Cross-validation**: Robust performance across different data splits
    
    ## 🤝 Contributing
    
    This project demonstrates best practices in ML engineering:
    - Clean, modular code structure
    - Comprehensive testing
    - Production-ready API design
    - Interactive data visualization
    """)

if __name__ == "__main__":
    main()
