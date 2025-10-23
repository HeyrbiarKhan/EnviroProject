#!/usr/bin/env python3
"""
Standalone Bin Forecasting Script

This script demonstrates the bin fill-level forecasting functionality
and can be run independently from the command line.
"""

import sys
import os
from pathlib import Path
import argparse

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from enviro_wise.bin_forecaster import BinForecaster


def main():
    """
    Main function for the standalone bin forecasting script.
    """
    parser = argparse.ArgumentParser(
        description="Enviro Wise - Bin Fill-Level Forecasting",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python forecast_bins.py --bin-id BIN001
  python forecast_bins.py --bin-id BIN002 --days 14 --capacity 120
  python forecast_bins.py --data sample_data.csv --bin-id BIN003
        """
    )
    
    parser.add_argument(
        '--bin-id', 
        default='BIN001',
        help='Bin identifier to forecast (default: BIN001)'
    )
    
    parser.add_argument(
        '--days',
        type=int,
        default=7,
        help='Number of days to forecast (default: 7)'
    )
    
    parser.add_argument(
        '--capacity',
        type=float,
        default=100.0,
        help='Bin capacity percentage (default: 100.0)'
    )
    
    parser.add_argument(
        '--data',
        help='Path to CSV file with historical data'
    )
    
    parser.add_argument(
        '--no-plot',
        action='store_true',
        help='Skip generating the forecast plot'
    )
    
    args = parser.parse_args()
    
    print("🌱 Enviro Wise - Bin Fill-Level Forecasting")
    print("=" * 50)
    print(f"📦 Bin ID: {args.bin_id}")
    print(f"📅 Forecast Days: {args.days}")
    print(f"📊 Capacity: {args.capacity}%")
    print()
    
    try:
        # Initialize forecaster
        print("🤖 Initializing forecaster...")
        forecaster = BinForecaster(bin_capacity=args.capacity)
        print("✅ Forecaster ready!")
        print()
        
        # Load or generate data
        if args.data:
            print(f"📁 Loading data from {args.data}...")
            data = forecaster.load_data(args.data)
        else:
            print("📊 Generating sample data...")
            data = forecaster.generate_sample_data(days=30, bin_id=args.bin_id)
        
        print(f"✅ Loaded {len(data)} data points")
        print(f"📈 Current fill level: {data['fill_level'].iloc[-1]:.1f}%")
        print()
        
        # Prepare time series
        print("⚙️ Preparing time series...")
        time_series = forecaster.prepare_time_series(args.bin_id)
        
        # Fit ARIMA model
        print("🔧 Fitting ARIMA model...")
        forecaster.fit_arima_model(time_series)
        print("✅ Model fitted successfully!")
        print()
        
        # Generate forecast
        print(f"🔮 Generating {args.days}-day forecast...")
        forecast_results = forecaster.forecast(steps=args.days)
        print("✅ Forecast complete!")
        print()
        
        # Display forecast summary
        print("📊 FORECAST SUMMARY")
        print("-" * 30)
        
        forecast_dates = forecast_results['dates']
        forecast_values = forecast_results['forecast']
        
        for i, (date, level) in enumerate(zip(forecast_dates, forecast_values)):
            status_emoji = "🟢"
            status_text = "Normal"
            
            if level >= args.capacity:
                status_emoji = "🔴"
                status_text = "OVERFLOW RISK!"
            elif level >= args.capacity * 0.9:
                status_emoji = "🟡"
                status_text = "Near capacity"
            elif level >= args.capacity * 0.7:
                status_emoji = "🟠"
                status_text = "Getting full"
            
            print(f"Day {i+1:2d} ({date.strftime('%m/%d')}): {level:5.1f}% {status_emoji} {status_text}")
        
        print()
        
        # Generate and display report
        print("📋 DETAILED REPORT")
        print("-" * 30)
        report = forecaster.generate_report(args.bin_id)
        print(report)
        
        # Generate plot if requested
        if not args.no_plot:
            print("📈 Generating forecast plot...")
            plot_filename = f"forecast_{args.bin_id}_{args.days}days.png"
            forecaster.plot_forecast(args.bin_id, save_path=plot_filename)
            print(f"✅ Plot saved as {plot_filename}")
        
        print()
        print("🎉 Forecasting complete!")
        print("🌍 Thank you for optimizing waste management!")
        
        return 0
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        return 1
    except ValueError as e:
        print(f"❌ Error: {e}")
        return 1
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)