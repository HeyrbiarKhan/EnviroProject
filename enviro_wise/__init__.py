"""
Enviro Wise - AI Environmental Management Solution

This package provides AI-powered tools for environmental management including:
- Waste image classification using deep learning
- Bin fill-level forecasting using time series analysis
- Streamlit dashboard for user interaction
"""

__version__ = "1.0.0"
__author__ = "Enviro Wise Team"

from .waste_classifier import WasteClassifier
from .bin_forecaster import BinForecaster

__all__ = ['WasteClassifier', 'BinForecaster']