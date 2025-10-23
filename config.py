# Model Configuration
MODEL_CONFIG = {
    # Waste Classification Model
    'waste_classifier': {
        'input_shape': (224, 224, 3),
        'classes': ['Organic', 'Recyclable'],
        'base_model': 'MobileNetV2',
        'weights': 'imagenet',
        'dropout_rate': 0.2,
        'dense_units': 128,
        'learning_rate': 0.001
    },
    
    # Bin Forecasting Model
    'bin_forecaster': {
        'default_capacity': 100.0,
        'arima_order': (2, 1, 2),
        'forecast_steps': 7,
        'warning_threshold': 0.9,
        'critical_threshold': 0.95
    }
}

# Data Configuration
DATA_CONFIG = {
    'sample_data': {
        'days': 30,
        'noise_level': 5,
        'seasonal_amplitude': 10,
        'weekly_cycle': 7,
        'empty_frequency': 7
    },
    
    'image_preprocessing': {
        'target_size': (224, 224),
        'normalize': True,
        'rgb_mode': True
    }
}

# Dashboard Configuration
DASHBOARD_CONFIG = {
    'title': 'Enviro Wise - AI Environmental Management',
    'theme': {
        'primary_color': '#2E8B57',  # Sea Green
        'background_color': '#F0F8FF',  # Alice Blue
        'secondary_color': '#4169E1'  # Royal Blue
    },
    'layout': 'wide'
}

# Logging Configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'handlers': ['console', 'file']
}