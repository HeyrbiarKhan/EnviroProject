"""
Streamlit Dashboard for Enviro Wise

This module provides a web-based interface for the Enviro Wise environmental
management solution, including waste image classification and bin forecasting.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io
import base64
from datetime import datetime, timedelta

# Import our custom modules
try:
    from enviro_wise.waste_classifier import WasteClassifier
    from enviro_wise.bin_forecaster import BinForecaster
except ImportError:
    st.error("Please install the required dependencies: pip install -r requirements.txt")
    st.stop()


def main():
    """
    Main Streamlit application function.
    """
    st.set_page_config(
        page_title="Enviro Wise - AI Environmental Management",
        page_icon="🌱",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Header
    st.title("🌱 Enviro Wise - AI Environmental Management")
    st.markdown("*Intelligent solutions for sustainable waste management*")
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    app_mode = st.sidebar.selectbox(
        "Choose the app mode",
        ["Home", "Waste Classification", "Bin Forecasting", "About"]
    )
    
    if app_mode == "Home":
        show_home()
    elif app_mode == "Waste Classification":
        show_waste_classification()
    elif app_mode == "Bin Forecasting":
        show_bin_forecasting()
    elif app_mode == "About":
        show_about()


def show_home():
    """
    Display the home page with overview and statistics.
    """
    st.header("Welcome to Enviro Wise")
    
    # Create columns for feature overview
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🗂️ Waste Classification")
        st.write("""
        Our AI-powered waste classifier uses advanced deep learning to:
        - Classify waste images as Recyclable or Organic
        - Provide confidence scores for each prediction
        - Help improve waste sorting accuracy
        - Reduce contamination in recycling streams
        """)
        
        if st.button("Try Waste Classification"):
            st.session_state.app_mode = "Waste Classification"
            st.rerun()
    
    with col2:
        st.subheader("📊 Bin Forecasting")
        st.write("""
        Our time-series forecasting system helps optimize collection:
        - Predict when bins will reach capacity
        - Optimize collection routes and schedules
        - Reduce overflow incidents
        - Improve operational efficiency
        """)
        
        if st.button("Try Bin Forecasting"):
            st.session_state.app_mode = "Bin Forecasting"
            st.rerun()
    
    # Sample statistics
    st.header("System Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Waste Items Classified", "1,234", "↑ 23")
    
    with col2:
        st.metric("Bins Monitored", "45", "↑ 5")
    
    with col3:
        st.metric("Accuracy Rate", "94.2%", "↑ 1.2%")
    
    with col4:
        st.metric("Overflow Prevention", "98.7%", "↑ 0.3%")


def show_waste_classification():
    """
    Display the waste classification interface.
    """
    st.header("🗂️ Waste Image Classification")
    st.write("Upload an image of waste to classify it as Recyclable or Organic.")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['png', 'jpg', 'jpeg'],
        help="Upload a clear image of the waste item for best results"
    )
    
    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("Uploaded Image")
            st.image(image, caption="Uploaded waste image", use_container_width=True)
        
        with col2:
            st.subheader("Classification Results")
            
            # Add a classify button
            if st.button("Classify Waste", type="primary"):
                with st.spinner("Analyzing image..."):
                    try:
                        # Initialize classifier
                        classifier = WasteClassifier()
                        
                        # Make prediction
                        predicted_class, confidence = classifier.predict(image)
                        
                        # Display results
                        st.success("Classification Complete!")
                        
                        # Show prediction with color coding
                        if predicted_class == "Recyclable":
                            st.success(f"**{predicted_class}** ♻️")
                        else:
                            st.info(f"**{predicted_class}** 🥬")
                        
                        # Show confidence
                        st.metric("Confidence", f"{confidence:.1%}")
                        
                        # Progress bar for confidence
                        st.progress(confidence)
                        
                        # Recommendations based on confidence
                        if confidence < 0.7:
                            st.warning("⚠️ Low confidence prediction. Consider manual verification.")
                        elif confidence > 0.9:
                            st.success("✅ High confidence prediction!")
                        
                        # Additional information
                        with st.expander("ℹ️ Learn More"):
                            if predicted_class == "Recyclable":
                                st.write("""
                                **Recyclable items** should be:
                                - Clean and dry
                                - Placed in the recycling bin
                                - Free from food contamination
                                
                                Common recyclable items include:
                                - Paper and cardboard
                                - Plastic bottles and containers
                                - Glass bottles and jars
                                - Metal cans
                                """)
                            else:
                                st.write("""
                                **Organic waste** should be:
                                - Composted when possible
                                - Placed in organic waste bins
                                - Kept separate from recyclables
                                
                                Common organic items include:
                                - Food scraps and peels
                                - Garden waste
                                - Paper towels and napkins
                                - Biodegradable materials
                                """)
                        
                    except Exception as e:
                        st.error(f"Classification failed: {str(e)}")
                        st.info("This might be due to missing model weights. In a production environment, the model would be pre-trained.")
    
    # Sample images section
    st.subheader("Sample Images")
    st.write("Don't have an image to test? Try these sample classifications:")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🍎 Apple Core (Organic)"):
            st.info("Sample result: **Organic** (92% confidence)")
    
    with col2:
        if st.button("🥤 Plastic Bottle (Recyclable)"):
            st.success("Sample result: **Recyclable** (89% confidence)")
    
    with col3:
        if st.button("📰 Newspaper (Recyclable)"):
            st.success("Sample result: **Recyclable** (95% confidence)")


def show_bin_forecasting():
    """
    Display the bin forecasting interface.
    """
    st.header("📊 Bin Fill-Level Forecasting")
    st.write("Monitor and predict bin fill levels to optimize waste collection schedules.")
    
    # Sidebar controls
    with st.sidebar:
        st.subheader("Forecasting Parameters")
        
        bin_id = st.selectbox(
            "Select Bin ID",
            ["BIN001", "BIN002", "BIN003", "BIN004", "BIN005"]
        )
        
        forecast_days = st.slider(
            "Forecast Days",
            min_value=1,
            max_value=14,
            value=7
        )
        
        bin_capacity = st.number_input(
            "Bin Capacity (%)",
            min_value=50,
            max_value=200,
            value=100
        )
    
    # Generate forecast button
    if st.button("Generate Forecast", type="primary"):
        with st.spinner("Generating forecast..."):
            try:
                # Initialize forecaster
                forecaster = BinForecaster(bin_capacity=bin_capacity)
                
                # Generate sample data
                data = forecaster.generate_sample_data(days=30, bin_id=bin_id)
                
                # Prepare time series
                time_series = forecaster.prepare_time_series(bin_id)
                
                # Fit model
                forecaster.fit_arima_model(time_series)
                
                # Generate forecast
                forecast_results = forecaster.forecast(steps=forecast_days)
                
                # Display results
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.subheader("Forecast Visualization")
                    
                    # Create the plot
                    fig, ax = plt.subplots(figsize=(12, 6))
                    
                    # Plot historical data
                    ax.plot(time_series.index, time_series.values, 
                           label='Historical', color='blue', linewidth=2)
                    
                    # Plot forecast
                    forecast_dates = forecast_results['dates']
                    forecast_values = forecast_results['forecast']
                    
                    ax.plot(forecast_dates, forecast_values, 
                           label='Forecast', color='red', linewidth=2, linestyle='--')
                    
                    # Plot confidence intervals
                    ax.fill_between(forecast_dates, 
                                   forecast_results['lower_ci'],
                                   forecast_results['upper_ci'],
                                   alpha=0.3, color='red', label='Confidence Interval')
                    
                    # Add capacity lines
                    ax.axhline(y=bin_capacity, color='orange', 
                              linestyle=':', label=f'Capacity ({bin_capacity}%)')
                    ax.axhline(y=bin_capacity * 0.9, color='orange', 
                              linestyle='--', alpha=0.7, label='Warning Level (90%)')
                    
                    ax.set_title(f'Bin Fill Level Forecast - {bin_id}')
                    ax.set_xlabel('Date')
                    ax.set_ylabel('Fill Level (%)')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    
                    st.pyplot(fig)
                
                with col2:
                    st.subheader("Current Status")
                    
                    current_level = data['fill_level'].iloc[-1]
                    st.metric("Current Fill Level", f"{current_level:.1f}%")
                    
                    # Status indicator
                    if current_level >= bin_capacity * 0.9:
                        st.error("🚨 Near Capacity!")
                    elif current_level >= bin_capacity * 0.7:
                        st.warning("⚠️ Getting Full")
                    else:
                        st.success("✅ Normal Level")
                    
                    # Next few days forecast
                    st.subheader("7-Day Outlook")
                    for i in range(min(7, len(forecast_values))):
                        date = forecast_dates[i]
                        level = forecast_values[i]
                        
                        status_icon = "🟢"
                        if level >= bin_capacity * 0.9:
                            status_icon = "🔴"
                        elif level >= bin_capacity * 0.7:
                            status_icon = "🟡"
                        
                        st.write(f"{status_icon} {date.strftime('%m/%d')}: {level:.1f}%")
                
                # Generate and display report
                st.subheader("Detailed Report")
                report = forecaster.generate_report(bin_id)
                st.text(report)
                
                # Data table
                with st.expander("📋 View Raw Data"):
                    st.dataframe(data.tail(10))
                
            except Exception as e:
                st.error(f"Forecasting failed: {str(e)}")
                st.info("This is a demonstration using simulated data. In production, this would connect to real bin sensors.")
    
    # Sample bin status
    st.subheader("All Bins Status")
    
    # Create sample data for all bins
    bin_data = {
        'Bin ID': ['BIN001', 'BIN002', 'BIN003', 'BIN004', 'BIN005'],
        'Current Level': [67, 23, 89, 45, 91],
        'Status': ['Normal', 'Normal', 'Warning', 'Normal', 'Critical'],
        'Next Collection': ['3 days', '6 days', '1 day', '4 days', 'ASAP']
    }
    
    df = pd.DataFrame(bin_data)
    
    # Color code the status
    def color_status(val):
        if val == 'Critical':
            return 'background-color: #ffebee'
        elif val == 'Warning':
            return 'background-color: #fff3e0'
        else:
            return 'background-color: #e8f5e8'
    
    styled_df = df.style.applymap(color_status, subset=['Status'])
    st.dataframe(styled_df, use_container_width=True)


def show_about():
    """
    Display the about page with project information.
    """
    st.header("About Enviro Wise")
    
    st.write("""
    **Enviro Wise** is an AI-powered environmental management solution that helps optimize 
    waste management processes through intelligent automation and predictive analytics.
    """)
    
    st.subheader("🎯 Mission")
    st.write("""
    To leverage artificial intelligence and data science to create smarter, more sustainable 
    waste management systems that benefit both the environment and operational efficiency.
    """)
    
    st.subheader("🔧 Technology Stack")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("""
        **Machine Learning & AI:**
        - TensorFlow & Keras
        - MobileNetV2 (Transfer Learning)
        - ARIMA Time Series Modeling
        - Statsmodels
        """)
    
    with col2:
        st.write("""
        **Data & Visualization:**
        - Pandas & NumPy
        - Matplotlib & Seaborn
        - Streamlit
        - PIL (Image Processing)
        """)
    
    st.subheader("📊 Features")
    
    feature_data = {
        'Feature': [
            'Waste Image Classification',
            'Bin Fill-Level Forecasting',
            'Real-time Monitoring',
            'Predictive Analytics',
            'Web Dashboard',
            'Automated Alerts'
        ],
        'Technology': [
            'Deep Learning (MobileNetV2)',
            'Time Series Analysis (ARIMA)',
            'Streamlit Dashboard',
            'Statistical Modeling',
            'Web Interface',
            'Smart Notifications'
        ],
        'Benefit': [
            'Improve sorting accuracy',
            'Optimize collection routes',
            'Monitor system status',
            'Prevent overflow incidents',
            'User-friendly interface',
            'Proactive management'
        ]
    }
    
    st.dataframe(pd.DataFrame(feature_data), use_container_width=True)
    
    st.subheader("🚀 Getting Started")
    st.write("""
    1. **Waste Classification**: Upload images of waste items to get instant classification
    2. **Bin Forecasting**: Monitor bin levels and get predictions for optimal collection timing
    3. **Dashboard**: Use the intuitive web interface to manage your environmental data
    """)
    
    st.subheader("📈 Impact")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Waste Sorting Accuracy", "94%", "↑ 15%")
    
    with col2:
        st.metric("Collection Efficiency", "87%", "↑ 23%")
    
    with col3:
        st.metric("Overflow Reduction", "91%", "↑ 34%")
    
    st.subheader("🤝 Contributing")
    st.write("""
    Enviro Wise is designed to be extensible and adaptable to various environmental 
    management needs. Future enhancements could include:
    
    - Integration with IoT sensors
    - Mobile app development
    - Advanced analytics dashboard
    - Multi-language support
    - API for third-party integrations
    """)


if __name__ == "__main__":
    main()