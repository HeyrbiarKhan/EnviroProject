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

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager
- 4GB+ RAM (recommended for TensorFlow)

### Installation

1. **Clone or download the project files**

   ```bash
   # If using git:
   git clone <repository-url>
   cd EnviroProject
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   This will install:

   - tensorflow>=2.10.0
   - keras>=2.10.0
   - numpy>=1.21.0
   - pandas>=1.3.0
   - statsmodels>=0.13.0
   - streamlit>=1.20.0
   - pillow>=8.3.0
   - matplotlib>=3.5.0
   - seaborn>=0.11.0
   - scikit-learn>=1.0.0

3. **Verify installation**
   ```bash
   python -c "import tensorflow, pandas, streamlit; print('All dependencies installed successfully!')"
   ```

## 💡 Usage

### 1. Waste Image Classification

#### Using the Standalone Script

```bash
# Classify a single image
python classify_waste.py path/to/your/image.jpg

# Example output:
# 🌱 Enviro Wise - Waste Image Classification
# ================================================
# 📸 Image: bottle.jpg
# 📏 Size: (400, 300)
# 🎨 Mode: RGB
#
# 🤖 Initializing classifier...
# ✅ Classifier ready!
#
# 🔍 Analyzing image...
# 📊 CLASSIFICATION RESULTS
# ------------------------------
# Predicted Class: Recyclable
# Confidence: 89.3%
# ♻️  This item should go in the RECYCLING bin
# ⚡ Moderate confidence
```

#### Using the Python API

```python
from enviro_wise.waste_classifier import WasteClassifier
from PIL import Image

# Initialize classifier
classifier = WasteClassifier()

# Load and classify image
image = Image.open("waste_item.jpg")
predicted_class, confidence = classifier.predict(image)

print(f"Class: {predicted_class}")
print(f"Confidence: {confidence:.1%}")
```

### 2. Bin Fill-Level Forecasting

#### Using the Standalone Script

```bash
# Basic forecasting with sample data
python forecast_bins.py --bin-id BIN001

# Advanced usage with custom parameters
python forecast_bins.py --bin-id BIN002 --days 14 --capacity 120

# Using your own data file
python forecast_bins.py --data sample_data/bin_data.csv --bin-id BIN001

# Skip plot generation
python forecast_bins.py --bin-id BIN001 --no-plot
```

#### Using the Python API

```python
from enviro_wise.bin_forecaster import BinForecaster

# Initialize forecaster
forecaster = BinForecaster(bin_capacity=100.0)

# Generate or load data
data = forecaster.generate_sample_data(days=30, bin_id="BIN001")

# Prepare time series and fit model
time_series = forecaster.prepare_time_series("BIN001")
forecaster.fit_arima_model(time_series)

# Generate forecast
forecast_results = forecaster.forecast(steps=7)

# Generate report
report = forecaster.generate_report("BIN001")
print(report)
```

### 3. Streamlit Dashboard

Launch the interactive web dashboard:

```bash
streamlit run dashboard.py
```

The dashboard will open in your web browser at `http://localhost:8501` and provides:

- **🏠 Home Page** - Overview and system statistics
- **🗂️ Waste Classification** - Upload images for instant classification
- **📊 Bin Forecasting** - Interactive forecasting with visualizations
- **ℹ️ About Page** - Project information and technology details

## 📊 Features

### Waste Classification

- ✅ **High Accuracy** - Leverages pre-trained MobileNetV2 for robust classification
- ✅ **Confidence Scoring** - Provides prediction confidence levels
- ✅ **Fast Processing** - Optimized for real-time classification
- ✅ **Easy Integration** - Simple API for custom applications

### Bin Forecasting

- ✅ **Time Series Analysis** - ARIMA modeling for accurate predictions
- ✅ **Overflow Prevention** - Early warning system for bin capacity
- ✅ **Route Optimization** - Helps plan efficient collection schedules
- ✅ **Visual Analytics** - Clear charts and forecasting plots

### Dashboard Features

- ✅ **User-Friendly Interface** - Intuitive web-based interaction
- ✅ **Real-Time Results** - Instant classification and forecasting
- ✅ **Visual Feedback** - Charts, graphs, and status indicators
- ✅ **Multi-Bin Monitoring** - Comprehensive system overview

## 🔧 Configuration

Customize the system behavior by modifying `config.py`:

```python
# Example configuration
MODEL_CONFIG = {
    'waste_classifier': {
        'input_shape': (224, 224, 3),
        'classes': ['Organic', 'Recyclable'],
        'confidence_threshold': 0.7
    },
    'bin_forecaster': {
        'default_capacity': 100.0,
        'warning_threshold': 0.9,
        'forecast_steps': 7
    }
}
```

## 📈 Sample Data

The project includes sample data for demonstration:

- `sample_data/bin_data.csv` - Example bin fill level data with timestamps
- Generated sample images - Synthetic data for testing classification

## 🚀 Advanced Usage

### Custom Model Training

For production deployments, you may want to train the classification model on your specific waste types:

```python
# Example training workflow (requires labeled dataset)
classifier = WasteClassifier()
# classifier.train(training_data, validation_data, epochs=50)
# classifier.save_model("custom_waste_model.h5")
```

### IoT Integration

The forecasting module can be integrated with IoT sensors:

```python
# Example IoT data integration
def collect_sensor_data(bin_id):
    # Your IoT data collection logic
    return sensor_reading

# Real-time forecasting
forecaster = BinForecaster()
real_time_data = collect_sensor_data("BIN001")
# Process and forecast...
```

## 🧪 Testing

Run the modules independently to verify functionality:

```bash
# Test waste classification
python -m enviro_wise.waste_classifier

# Test bin forecasting
python -m enviro_wise.bin_forecaster

# Test dashboard (requires streamlit)
streamlit run dashboard.py
```

## 🐛 Troubleshooting

### Common Issues

1. **TensorFlow Installation Issues**

   ```bash
   # Try installing CPU-only version
   pip install tensorflow-cpu
   ```

2. **Memory Issues**

   - Reduce batch size in configuration
   - Ensure sufficient RAM (4GB+ recommended)

3. **Import Errors**

   ```bash
   # Verify all dependencies are installed
   pip install -r requirements.txt --upgrade
   ```

4. **Streamlit Not Starting**

   ```bash
   # Check if streamlit is properly installed
   streamlit --version

   # Try running on different port
   streamlit run dashboard.py --server.port 8502
   ```

## 📚 API Reference

### WasteClassifier

```python
class WasteClassifier:
    def __init__(self, model_path=None)
    def predict(self, image) -> Tuple[str, float]
    def preprocess_image(self, image) -> np.ndarray
    def save_model(self, filepath)
```

### BinForecaster

```python
class BinForecaster:
    def __init__(self, bin_capacity=100.0)
    def generate_sample_data(self, days, bin_id) -> pd.DataFrame
    def load_data(self, filepath) -> pd.DataFrame
    def fit_arima_model(self, time_series, order=(2,1,2))
    def forecast(self, steps=7) -> Dict
    def plot_forecast(self, bin_id, save_path=None)
    def generate_report(self, bin_id) -> str
```

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- **Model Accuracy** - Enhance classification with more training data
- **IoT Integration** - Add support for real sensor data
- **Mobile App** - Develop companion mobile application
- **Advanced Analytics** - Add more sophisticated forecasting models
- **Multi-language Support** - Internationalization features

## 📄 License

This project is developed for educational and demonstration purposes. Please ensure compliance with relevant licenses for all dependencies.

## 🌍 Environmental Impact

By optimizing waste management through AI, Enviro Wise contributes to:

- **Reduced Contamination** - Better sorting accuracy improves recycling quality
- **Operational Efficiency** - Optimized collection routes reduce fuel consumption
- **Waste Reduction** - Predictive analytics minimize overflow and waste spillage
- **Data-Driven Decisions** - Evidence-based environmental management

## 📞 Support

For questions, issues, or contributions:

1. Check the troubleshooting section above
2. Review the code documentation and comments
3. Examine the sample data and configuration files
4. Test with the provided standalone scripts

---

**🌱 Making environmental management smarter, one prediction at a time!**
