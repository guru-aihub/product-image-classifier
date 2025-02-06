"""
Example Usage Script
Demonstrates how to use the image classification system.
"""

import os
from pathlib import Path
from classify import ImageClassifier
from report_generator import InspectionReportGenerator


def example_classification():
    """Example of classifying images."""
    
    # Paths (adjust these to your actual paths)
    model_path = 'models/product_classifier_final.h5'
    metadata_path = 'models/product_classifier_metadata.json'
    image_path = 'data/test_image.jpg'
    directory_path = 'data/test_images/'
    
    # Initialize classifier
    print("Initializing classifier...")
    classifier = ImageClassifier(model_path, metadata_path)
    
    # Classify single image
    if os.path.exists(image_path):
        print(f"\nClassifying single image: {image_path}")
        result = classifier.classify_image(image_path, return_probabilities=True)
        print(f"Predicted: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"All probabilities: {result['probabilities']}")
    
    # Classify directory
    if os.path.exists(directory_path):
        print(f"\nClassifying images in directory: {directory_path}")
        results = classifier.classify_directory(directory_path, return_probabilities=True)
        
        # Generate report
        print("\nGenerating inspection report...")
        generator = InspectionReportGenerator()
        generator.generate_comprehensive_report(
            results,
            output_dir='reports',
            report_name='example_inspection_report'
        )


def example_training_workflow():
    """Example of the complete training workflow."""
    
    print("=" * 60)
    print("Example Training Workflow")
    print("=" * 60)
    
    print("\n1. Organize your data:")
    print("   data/")
    print("   ├── good_quality/")
    print("   ├── minor_defect/")
    print("   └── major_defect/")
    
    print("\n2. Train the model:")
    print("   python train.py --data_dir data --epochs 50")
    
    print("\n3. Classify images:")
    print("   python classify.py --model models/product_classifier_final.h5 --image test.jpg")
    
    print("\n4. Generate reports:")
    print("   python report_generator.py --results results.json")


if __name__ == '__main__':
    print("Product Image Classification System - Example Usage")
    print("=" * 60)
    
    # Show training workflow
    example_training_workflow()
    
    # Try classification if model exists
    model_path = 'models/product_classifier_final.h5'
    if os.path.exists(model_path):
        print("\n" + "=" * 60)
        print("Running classification example...")
        print("=" * 60)
        example_classification()
    else:
        print("\nNote: Model not found. Train a model first using:")
        print("   python train.py --data_dir data --epochs 50")


