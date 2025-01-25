"""
Image Classification Script
Classifies product images and returns predictions with confidence scores.
"""

import os
import argparse
import json
import numpy as np
from pathlib import Path
from tensorflow.keras.models import load_model
from preprocess import preprocess_single_image, load_image
import cv2


class ImageClassifier:
    """Class for classifying product images."""
    
    def __init__(self, model_path, metadata_path=None):
        """
        Initialize the classifier.
        
        Args:
            model_path: Path to the trained model file
            metadata_path: Optional path to model metadata JSON file
        """
        print(f"Loading model from: {model_path}")
        self.model = load_model(model_path)
        
        # Load metadata if available
        if metadata_path and os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            self.class_names = self.metadata.get('classes', ['Good Quality', 'Minor Defect', 'Major Defect'])
        else:
            # Default class names
            self.class_names = ['Good Quality', 'Minor Defect', 'Major Defect']
            self.metadata = None
        
        print(f"Model loaded successfully!")
        print(f"Classes: {self.class_names}")
    
    def classify_image(self, image_path, return_probabilities=False):
        """
        Classify a single image.
        
        Args:
            image_path: Path to the image file
            return_probabilities: If True, return all class probabilities
            
        Returns:
            Dictionary with classification results
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Preprocess image
        processed_image = preprocess_single_image(image_path)
        
        # Make prediction
        predictions = self.model.predict(processed_image, verbose=0)
        probabilities = predictions[0]
        predicted_class_idx = np.argmax(probabilities)
        confidence = float(probabilities[predicted_class_idx])
        
        # Build result dictionary
        result = {
            'image_path': image_path,
            'predicted_class': self.class_names[predicted_class_idx],
            'confidence': confidence,
            'predicted_class_index': int(predicted_class_idx)
        }
        
        if return_probabilities:
            result['probabilities'] = {
                class_name: float(prob) 
                for class_name, prob in zip(self.class_names, probabilities)
            }
        
        return result
    
    def classify_batch(self, image_paths, return_probabilities=False):
        """
        Classify multiple images.
        
        Args:
            image_paths: List of image file paths
            return_probabilities: If True, return all class probabilities
            
        Returns:
            List of classification result dictionaries
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.classify_image(image_path, return_probabilities)
                results.append(result)
            except Exception as e:
                print(f"Error classifying {image_path}: {str(e)}")
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        
        return results
    
    def classify_directory(self, directory_path, extensions=None, return_probabilities=False):
        """
        Classify all images in a directory.
        
        Args:
            directory_path: Path to directory containing images
            extensions: List of file extensions to include (default: ['.jpg', '.jpeg', '.png', '.bmp'])
            return_probabilities: If True, return all class probabilities
            
        Returns:
            List of classification result dictionaries
        """
        if extensions is None:
            extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']
        
        image_paths = []
        for ext in extensions:
            image_paths.extend(Path(directory_path).glob(f'*{ext}'))
        
        image_paths = [str(p) for p in image_paths]
        
        if not image_paths:
            print(f"No images found in {directory_path}")
            return []
        
        print(f"Found {len(image_paths)} images to classify")
        return self.classify_batch(image_paths, return_probabilities)


def main():
    parser = argparse.ArgumentParser(description='Classify product images')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model file')
    parser.add_argument('--metadata', type=str, default=None,
                        help='Path to model metadata JSON file')
    parser.add_argument('--image', type=str, default=None,
                        help='Path to single image file')
    parser.add_argument('--directory', type=str, default=None,
                        help='Path to directory containing images')
    parser.add_argument('--output', type=str, default=None,
                        help='Path to save classification results JSON file')
    parser.add_argument('--probabilities', action='store_true',
                        help='Include all class probabilities in output')
    
    args = parser.parse_args()
    
    # Initialize classifier
    classifier = ImageClassifier(args.model, args.metadata)
    
    # Classify images
    if args.image:
        # Single image
        print(f"\nClassifying image: {args.image}")
        result = classifier.classify_image(args.image, args.probabilities)
        print("\nClassification Result:")
        print(f"  Image: {result['image_path']}")
        print(f"  Predicted Class: {result['predicted_class']}")
        print(f"  Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
        
        if args.probabilities:
            print("\n  All Probabilities:")
            for class_name, prob in result['probabilities'].items():
                print(f"    {class_name}: {prob:.4f} ({prob*100:.2f}%)")
        
        results = [result]
        
    elif args.directory:
        # Directory of images
        print(f"\nClassifying images in directory: {args.directory}")
        results = classifier.classify_directory(args.directory, return_probabilities=args.probabilities)
        
        # Print summary
        print(f"\nClassification Summary:")
        print(f"  Total images: {len(results)}")
        
        # Count by class
        class_counts = {}
        for result in results:
            if 'error' not in result:
                class_name = result['predicted_class']
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        print("\n  Predictions by class:")
        for class_name, count in class_counts.items():
            percentage = (count / len(results)) * 100
            print(f"    {class_name}: {count} ({percentage:.1f}%)")
        
    else:
        print("Error: Please provide either --image or --directory")
        return
    
    # Save results if output path specified
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == '__main__':
    main()


