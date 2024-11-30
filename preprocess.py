"""
Image Preprocessing Module
Handles image loading, augmentation, and preprocessing for the classification model.
"""

import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from pathlib import Path
import os


def load_image(image_path, target_size=(224, 224)):
    """
    Load and preprocess a single image.
    
    Args:
        image_path: Path to the image file
        target_size: Tuple of (height, width) for resizing
        
    Returns:
        Preprocessed image array
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize image
    img = cv2.resize(img, target_size)
    
    # Normalize pixel values to [0, 1]
    img = img.astype(np.float32) / 255.0
    
    return img


def create_data_generators(data_dir, batch_size=32, target_size=(224, 224), validation_split=0.2):
    """
    Create data generators for training and validation with augmentation.
    
    Args:
        data_dir: Root directory containing class subdirectories
        batch_size: Number of images per batch
        target_size: Tuple of (height, width) for resizing
        validation_split: Fraction of data to use for validation
        
    Returns:
        Tuple of (train_generator, validation_generator, class_names)
    """
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        brightness_range=[0.8, 1.2],
        validation_split=validation_split
    )
    
    # Only rescaling for validation (no augmentation)
    validation_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split
    )
    
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    # Validation generator
    validation_generator = validation_datagen.flow_from_directory(
        data_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    # Get class names
    class_names = list(train_generator.class_indices.keys())
    
    return train_generator, validation_generator, class_names


def preprocess_single_image(image_path, target_size=(224, 224)):
    """
    Preprocess a single image for prediction.
    
    Args:
        image_path: Path to the image file
        target_size: Tuple of (height, width) for resizing
        
    Returns:
        Preprocessed image array ready for model input
    """
    img = load_image(image_path, target_size)
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    return img


def enhance_image_quality(image_path, output_path=None):
    """
    Apply image enhancement techniques to improve quality.
    
    Args:
        image_path: Path to input image
        output_path: Optional path to save enhanced image
        
    Returns:
        Enhanced image array
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    # Convert to LAB color space for better enhancement
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    
    # Merge channels and convert back to BGR
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    
    if output_path:
        cv2.imwrite(output_path, enhanced)
    
    return enhanced



