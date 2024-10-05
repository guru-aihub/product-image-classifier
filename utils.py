"""
Utility Functions Module
Common utilities used across the project.
"""

import os
import json
from pathlib import Path
from typing import List, Optional, Dict, Any
import numpy as np
from collections import Counter


def get_image_files(directory: str, extensions: Optional[List[str]] = None) -> List[str]:
    """
    Get all image files from a directory.
    
    Args:
        directory: Directory to search
        extensions: List of file extensions (default: common image formats)
        
    Returns:
        List of image file paths
    """
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']
    
    image_files = []
    for ext in extensions:
        image_files.extend(Path(directory).glob(f'*{ext}'))
        image_files.extend(Path(directory).glob(f'**/*{ext}'))
    
    return sorted([str(p) for p in image_files])


def ensure_dir(directory: str):
    """Create directory if it doesn't exist."""
    os.makedirs(directory, exist_ok=True)


def load_json(file_path: str) -> Dict:
    """Load JSON file."""
    with open(file_path, 'r') as f:
        return json.load(f)


def save_json(data: Dict, file_path: str, indent: int = 2):
    """Save data to JSON file."""
    ensure_dir(os.path.dirname(file_path) if os.path.dirname(file_path) else '.')
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=indent)


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format float as percentage string."""
    return f"{value * 100:.{decimals}f}%"


def format_confidence(confidence: float, decimals: int = 4) -> str:
    """Format confidence score."""
    return f"{confidence:.{decimals}f} ({format_percentage(confidence, 2)})"


def get_class_distribution(results: List[Dict]) -> Dict[str, int]:
    """
    Get class distribution from classification results.
    
    Args:
        results: List of classification result dictionaries
        
    Returns:
        Dictionary mapping class names to counts
    """
    valid_results = [r for r in results if 'error' not in r and 'predicted_class' in r]
    return dict(Counter([r['predicted_class'] for r in valid_results]))


def calculate_statistics(results: List[Dict]) -> Dict[str, Any]:
    """
    Calculate statistics from classification results.
    
    Args:
        results: List of classification result dictionaries
        
    Returns:
        Dictionary with statistics
    """
    valid_results = [r for r in results if 'error' not in r and 'confidence' in r]
    
    if not valid_results:
        return {
            'total': len(results),
            'valid': 0,
            'errors': len(results),
            'average_confidence': 0.0,
            'min_confidence': 0.0,
            'max_confidence': 0.0
        }
    
    confidences = [r['confidence'] for r in valid_results]
    
    return {
        'total': len(results),
        'valid': len(valid_results),
        'errors': len(results) - len(valid_results),
        'average_confidence': float(np.mean(confidences)),
        'min_confidence': float(np.min(confidences)),
        'max_confidence': float(np.max(confidences)),
        'std_confidence': float(np.std(confidences)),
        'class_distribution': get_class_distribution(valid_results)
    }


def validate_image_file(image_path: str) -> bool:
    """
    Validate that file exists and is a valid image.
    
    Args:
        image_path: Path to image file
        
    Returns:
        True if valid, False otherwise
    """
    if not os.path.exists(image_path):
        return False
    
    valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']
    return any(image_path.lower().endswith(ext.lower()) for ext in valid_extensions)


def get_file_size_mb(file_path: str) -> float:
    """Get file size in megabytes."""
    return os.path.getsize(file_path) / (1024 * 1024)


def truncate_path(path: str, max_length: int = 50) -> str:
    """Truncate file path for display."""
    if len(path) <= max_length:
        return path
    return '...' + path[-(max_length - 3):]


def create_progress_callback(total: int, description: str = "Processing"):
    """
    Create a simple progress callback function.
    
    Args:
        total: Total number of items
        description: Description text
        
    Returns:
        Callback function
    """
    def callback(current: int):
        percentage = (current / total) * 100
        print(f"\r{description}: {current}/{total} ({percentage:.1f}%)", end='', flush=True)
        if current == total:
            print()  # New line when complete
    
    return callback

