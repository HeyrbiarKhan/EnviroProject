"""
Bin Fill-Level Forecasting Module

This module uses ARIMA time-series modeling to predict when waste bins
will reach capacity and need to be emptied.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
import logging
from typing import Tuple, List, Optional, Dict
from datetime import datetime, timedelta

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress statsmodels warnings
warnings.filterwarnings('ignore')


class BinForecaster:
    """
    A forecasting system for predicting bin fill levels using ARIMA models.
    
    This class can analyze historical bin fill data and predict when bins
    will reach capacity, helping optimize waste collection schedules.
    """
    
    def __init__(self, bin_capacity: float = 100.0):
        """
        Initialize the bin forecaster.
        
        Args:
            bin_capacity: Maximum capacity of the bin (default: 100.0)
        """
        self.bin_capacity = bin_capacity
        self.model = None
        self.data = None
        self.forecast_results = None
        
    def generate_sample_data(self, days: int = 30, bin_id: str = "BIN001") -> pd.DataFrame:
        """
        Generate sample bin fill data for demonstration.
        
        Args:
            days: Number of days of data to generate
            bin_id: Identifier for the bin
            
        Returns:
            DataFrame with timestamp and fill_level columns
        """
        # Create date range
        dates = pd.date_range(
            start=datetime.now() - timedelta(days=days),
            end=datetime.now(),
            freq='D'
        )
        
        # Generate realistic fill level data with trend and noise
        np.random.seed(42)  # For reproducible results
        
        # Base trend (gradually increasing)
        trend = np.linspace(20, 80, len(dates))
        
        # Weekly seasonality (more waste on weekends)
        weekly_pattern = 10 * np.sin(2 * np.pi * np.arange(len(dates)) / 7)
        
        # Random noise
        noise = np.random.normal(0, 5, len(dates))
        
        # Combine components
        fill_levels = trend + weekly_pattern + noise
        
        # Ensure values are within realistic bounds
        fill_levels = np.clip(fill_levels, 0, self.bin_capacity)
        
        # Add some emptying events (sudden drops to near 0)
        for i in range(5, len(fill_levels), 7):  # Empty roughly weekly
            if fill_levels[i] > 70:  # Only if bin is getting full
                fill_levels[i:i+1] = np.random.uniform(5, 15, 1)
        
        # Create DataFrame
        data = pd.DataFrame({
            'timestamp': dates,
            'bin_id': bin_id,
            'fill_level': fill_levels
        })
        
        self.data = data
        logger.info(f"Generated {len(data)} days of sample data for {bin_id}")
        
        return data
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load bin fill data from CSV file.
        
        Expected columns: timestamp, bin_id, fill_level
        
        Args:
            filepath: Path to CSV file
            
        Returns:
            Loaded DataFrame
        """
        try:
            data = pd.read_csv(filepath)
            data['timestamp'] = pd.to_datetime(data['timestamp'])
            data = data.sort_values('timestamp')
            
            self.data = data
            logger.info(f"Loaded {len(data)} records from {filepath}")
            
            return data
            
        except Exception as e:
            logger.error(f"Failed to load data: {e}")
            raise
    
    def prepare_time_series(self, bin_id: str) -> pd.Series:
        """
        Prepare time series data for a specific bin.
        
        Args:
            bin_id: Identifier for the bin
            
        Returns:
            Time series with fill levels
        """
        if self.data is None:
            raise ValueError("No data loaded. Use load_data() or generate_sample_data() first.")
        
        # Filter data for specific bin
        bin_data = self.data[self.data['bin_id'] == bin_id].copy()
        
        if bin_data.empty:
            raise ValueError(f"No data found for bin {bin_id}")
        
        # Set timestamp as index and create time series
        bin_data.set_index('timestamp', inplace=True)
        time_series = bin_data['fill_level']
        
        logger.info(f"Prepared time series for {bin_id} with {len(time_series)} observations")
        
        return time_series
    
    def fit_arima_model(self, time_series: pd.Series, order: Tuple[int, int, int] = (2, 1, 2)) -> None:
        """
        Fit ARIMA model to time series data.
        
        Args:
            time_series: Time series data to fit
            order: ARIMA order (p, d, q)
        """
        try:
            self.model = ARIMA(time_series, order=order)
            fitted_model = self.model.fit()
            
            logger.info(f"ARIMA{order} model fitted successfully")
            logger.info(f"AIC: {fitted_model.aic:.2f}")
            
            self.fitted_model = fitted_model
            
        except Exception as e:
            logger.error(f"Failed to fit ARIMA model: {e}")
            raise
    
    def forecast(self, steps: int = 7) -> Dict:
        """
        Generate forecasts for the next n time steps.
        
        Args:
            steps: Number of future periods to forecast
            
        Returns:
            Dictionary with forecast results
        """
        if not hasattr(self, 'fitted_model'):
            raise ValueError("Model not fitted. Use fit_arima_model() first.")
        
        try:
            # Generate forecast
            forecast_result = self.fitted_model.forecast(steps=steps)
            confidence_intervals = self.fitted_model.get_forecast(steps=steps).conf_int()
            
            # Create forecast dates
            last_date = self.data['timestamp'].max()
            forecast_dates = pd.date_range(
                start=last_date + timedelta(days=1),
                periods=steps,
                freq='D'
            )
            
            # Compile results
            results = {
                'dates': forecast_dates,
                'forecast': forecast_result,
                'lower_ci': confidence_intervals.iloc[:, 0],
                'upper_ci': confidence_intervals.iloc[:, 1]
            }
            
            self.forecast_results = results
            
            # Find when bin might overflow
            overflow_days = self._predict_overflow(results)
            
            logger.info(f"Generated {steps}-day forecast")
            if overflow_days:
                logger.warning(f"Bin may overflow in {overflow_days} days")
            
            return results
            
        except Exception as e:
            logger.error(f"Forecasting failed: {e}")
            raise
    
    def _predict_overflow(self, forecast_results: Dict) -> Optional[int]:
        """
        Predict when bin might overflow based on forecast.
        
        Args:
            forecast_results: Results from forecast method
            
        Returns:
            Number of days until potential overflow, or None
        """
        forecasts = forecast_results['forecast']
        
        for i, level in enumerate(forecasts):
            if level >= self.bin_capacity * 0.9:  # 90% capacity threshold
                return i + 1
        
        return None
    
    def plot_forecast(self, bin_id: str, save_path: Optional[str] = None) -> None:
        """
        Plot historical data and forecast.
        
        Args:
            bin_id: Bin identifier for the plot title
            save_path: Optional path to save the plot
        """
        if self.forecast_results is None:
            raise ValueError("No forecast results. Run forecast() first.")
        
        plt.figure(figsize=(12, 6))
        
        # Plot historical data
        historical_data = self.prepare_time_series(bin_id)
        plt.plot(historical_data.index, historical_data.values, 
                label='Historical', color='blue', linewidth=2)
        
        # Plot forecast
        forecast_dates = self.forecast_results['dates']
        forecast_values = self.forecast_results['forecast']
        
        plt.plot(forecast_dates, forecast_values, 
                label='Forecast', color='red', linewidth=2, linestyle='--')
        
        # Plot confidence intervals
        plt.fill_between(forecast_dates, 
                        self.forecast_results['lower_ci'],
                        self.forecast_results['upper_ci'],
                        alpha=0.3, color='red', label='Confidence Interval')
        
        # Add capacity line
        plt.axhline(y=self.bin_capacity, color='orange', 
                   linestyle=':', label=f'Capacity ({self.bin_capacity}%)')
        
        # Add warning line at 90% capacity
        plt.axhline(y=self.bin_capacity * 0.9, color='orange', 
                   linestyle='--', alpha=0.7, label='Warning Level (90%)')
        
        plt.title(f'Bin Fill Level Forecast - {bin_id}')
        plt.xlabel('Date')
        plt.ylabel('Fill Level (%)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        plt.show()
    
    def generate_report(self, bin_id: str) -> str:
        """
        Generate a text report of the forecasting results.
        
        Args:
            bin_id: Bin identifier
            
        Returns:
            Formatted report string
        """
        if self.forecast_results is None:
            raise ValueError("No forecast results. Run forecast() first.")
        
        report = f"\n=== Bin Fill Level Forecast Report ===\n"
        report += f"Bin ID: {bin_id}\n"
        report += f"Capacity: {self.bin_capacity}%\n"
        report += f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        # Current status
        current_level = self.data[self.data['bin_id'] == bin_id]['fill_level'].iloc[-1]
        report += f"Current Fill Level: {current_level:.1f}%\n"
        
        # Forecast summary
        forecast_values = self.forecast_results['forecast']
        report += f"\n7-Day Forecast Summary:\n"
        
        for i, (date, level) in enumerate(zip(self.forecast_results['dates'], forecast_values)):
            status = ""
            if level >= self.bin_capacity * 0.9:
                status = " ⚠️ WARNING: Near capacity!"
            elif level >= self.bin_capacity:
                status = " 🚨 ALERT: Overflow risk!"
            
            report += f"Day {i+1} ({date.strftime('%Y-%m-%d')}): {level:.1f}%{status}\n"
        
        # Recommendations
        overflow_days = self._predict_overflow(self.forecast_results)
        report += f"\nRecommendations:\n"
        
        if overflow_days:
            report += f"• Schedule collection within {overflow_days} days\n"
            report += f"• Monitor bin closely for unexpected fill rate changes\n"
        else:
            report += f"• Bin is operating within normal parameters\n"
            report += f"• Next collection can follow regular schedule\n"
        
        return report


def main():
    """
    Main function for standalone script execution.
    """
    print("Enviro Wise - Bin Fill Level Forecasting")
    print("=" * 40)
    
    # Initialize forecaster
    forecaster = BinForecaster(bin_capacity=100.0)
    
    # Generate sample data
    print("Generating sample data...")
    bin_id = "BIN001"
    data = forecaster.generate_sample_data(days=30, bin_id=bin_id)
    
    print(f"Generated {len(data)} days of sample data")
    print(f"Current fill level: {data['fill_level'].iloc[-1]:.1f}%")
    
    # Prepare time series
    time_series = forecaster.prepare_time_series(bin_id)
    
    # Fit ARIMA model
    print("\nFitting ARIMA model...")
    forecaster.fit_arima_model(time_series)
    
    # Generate forecast
    print("Generating 7-day forecast...")
    forecast_results = forecaster.forecast(steps=7)
    
    # Generate report
    report = forecaster.generate_report(bin_id)
    print(report)
    
    # Create visualization
    print("Generating forecast plot...")
    forecaster.plot_forecast(bin_id, save_path="bin_forecast.png")
    
    print("\nForecasting complete!")


if __name__ == "__main__":
    main()