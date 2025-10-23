"""
Waste Image Classification Module

This module uses a pre-trained MobileNetV2 model to classify waste images
as either Recyclable or Organic.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import logging
from typing import Tuple, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WasteClassifier:
    """
    A waste image classifier using MobileNetV2 architecture.
    
    This classifier can distinguish between recyclable and organic waste
    using transfer learning from a pre-trained MobileNetV2 model.
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the waste classifier.
        
        Args:
            model_path: Path to saved model weights. If None, creates a new model.
        """
        self.input_shape = (224, 224, 3)
        self.classes = ['Organic', 'Recyclable']
        self.model = self._build_model()
        
        if model_path:
            try:
                self.model.load_weights(model_path)
                logger.info(f"Loaded model weights from {model_path}")
            except Exception as e:
                logger.warning(f"Could not load weights: {e}")
                logger.info("Using randomly initialized weights")
    
    def _build_model(self) -> keras.Model:
        """
        Build the MobileNetV2-based classification model.
        
        Returns:
            Compiled Keras model
        """
        # Load pre-trained MobileNetV2 without top layer
        base_model = MobileNetV2(
            input_shape=self.input_shape,
            include_top=False,
            weights='imagenet'
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom classification head
        model = keras.Sequential([
            base_model,
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(len(self.classes), activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info("Model built successfully")
        return model
    
    def preprocess_image(self, image: Image.Image) -> np.ndarray:
        """
        Preprocess image for classification.
        
        Args:
            image: PIL Image object
            
        Returns:
            Preprocessed image array
        """
        # Resize image to model input size
        image = image.resize((224, 224))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Convert to numpy array and normalize
        img_array = img_to_array(image)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        
        return img_array
    
    def predict(self, image: Image.Image) -> Tuple[str, float]:
        """
        Classify waste image.
        
        Args:
            image: PIL Image object to classify
            
        Returns:
            Tuple of (predicted_class, confidence_score)
        """
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image)
            
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            
            # Get predicted class and confidence
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            predicted_class = self.classes[predicted_class_idx]
            
            logger.info(f"Prediction: {predicted_class} (confidence: {confidence:.2f})")
            
            return predicted_class, confidence
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            return "Unknown", 0.0
    
    def save_model(self, filepath: str) -> None:
        """
        Save model weights to file.
        
        Args:
            filepath: Path to save model weights
        """
        try:
            self.model.save_weights(filepath)
            logger.info(f"Model saved to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save model: {e}")


def main():
    """
    Main function for standalone script execution.
    """
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python waste_classifier.py <image_path>")
        return
    
    image_path = sys.argv[1]
    
    try:
        # Load image
        image = Image.open(image_path)
        print(f"Loaded image: {image_path}")
        
        # Initialize classifier
        classifier = WasteClassifier()
        
        # Make prediction
        predicted_class, confidence = classifier.predict(image)
        
        # Display results
        print(f"\nPrediction Results:")
        print(f"Class: {predicted_class}")
        print(f"Confidence: {confidence:.2%}")
        
        if confidence < 0.7:
            print("Note: Low confidence prediction. Consider manual verification.")
            
    except FileNotFoundError:
        print(f"Error: Image file '{image_path}' not found.")
    except Exception as e:
        print(f"Error processing image: {e}")


if __name__ == "__main__":
    main()