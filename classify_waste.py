#!/usr/bin/env python3
"""
Standalone Waste Classification Script

This script demonstrates the waste classification functionality
and can be run independently from the command line.
"""

import sys
import os
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from enviro_wise.waste_classifier import WasteClassifier
from PIL import Image


def main():
    """
    Main function for the standalone waste classification script.
    """
    print("🌱 Enviro Wise - Waste Image Classification")
    print("=" * 50)
    
    if len(sys.argv) != 2:
        print("Usage: python classify_waste.py <image_path>")
        print("\nExample:")
        print("  python classify_waste.py sample_images/bottle.jpg")
        return 1
    
    image_path = sys.argv[1]
    
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"Error: Image file '{image_path}' not found.")
        return 1
    
    try:
        # Load and display image info
        image = Image.open(image_path)
        print(f"📸 Image: {image_path}")
        print(f"📏 Size: {image.size}")
        print(f"🎨 Mode: {image.mode}")
        print()
        
        # Initialize classifier
        print("🤖 Initializing classifier...")
        classifier = WasteClassifier()
        print("✅ Classifier ready!")
        print()
        
        # Make prediction
        print("🔍 Analyzing image...")
        predicted_class, confidence = classifier.predict(image)
        
        # Display results
        print("📊 CLASSIFICATION RESULTS")
        print("-" * 30)
        print(f"Predicted Class: {predicted_class}")
        print(f"Confidence: {confidence:.1%}")
        
        # Add emoji and color coding
        if predicted_class == "Recyclable":
            print("♻️  This item should go in the RECYCLING bin")
        else:
            print("🥬 This item should go in the ORGANIC waste bin")
        
        # Confidence assessment
        if confidence < 0.6:
            print("⚠️  Low confidence - consider manual verification")
        elif confidence < 0.8:
            print("⚡ Moderate confidence")
        else:
            print("✅ High confidence prediction!")
        
        print()
        print("🌍 Thank you for helping the environment!")
        
        return 0
        
    except FileNotFoundError:
        print(f"❌ Error: Cannot open image file '{image_path}'")
        return 1
    except Exception as e:
        print(f"❌ Error processing image: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)