# 🌱 Enviro Wise - AI Environmental Management Solution

A Python-based data science solution that leverages artificial intelligence to optimize environmental management through intelligent waste classification and predictive bin monitoring.

## 🎯 Project Overview

Enviro Wise provides two core AI-powered modules:

1. **🗂️ Waste Image Classification** - Uses a pre-trained MobileNetV2 deep learning model to classify waste images as either Recyclable or Organic with confidence scoring.

2. **📊 Bin Fill-Level Forecasting** - Employs ARIMA time-series modeling to predict when waste bins will reach capacity, enabling optimized collection schedules and preventing overflow incidents.

3. **💻 Streamlit Dashboard** - Optional web interface providing an intuitive platform for image upload, classification, and forecasting visualization.

## 🛠️ Technology Stack

### Machine Learning & AI

- **TensorFlow/Keras** - Deep learning framework for image classification
- **MobileNetV2** - Efficient CNN architecture for mobile and edge deployment
- **Statsmodels** - Statistical modeling and time series analysis
- **ARIMA** - Autoregressive Integrated Moving Average for forecasting

### Data Science & Visualization

- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Matplotlib/Seaborn** - Data visualization
- **Pillow (PIL)** - Image processing

### Web Interface

- **Streamlit** - Interactive web dashboard
- **Python 3.8+** - Core programming language

## 📁 Project Structure

```
EnviroProject/
├── enviro_wise/                 # Main package
│   ├── __init__.py             # Package initialization
│   ├── waste_classifier.py    # Image classification module
│   └── bin_forecaster.py      # Time series forecasting module
├── sample_data/                # Sample datasets
│   └── bin_data.csv           # Example bin fill data
├── .github/                    # GitHub configuration
│   └── copilot-instructions.md # Development guidelines
├── classify_waste.py           # Standalone classification script
├── forecast_bins.py            # Standalone forecasting script
├── dashboard.py                # Streamlit web dashboard
├── config.py                   # Configuration settings
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```
---

**🌱 Making environmental management smarter, one prediction at a time!**
