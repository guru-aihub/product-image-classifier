"""
Visualization Module
Functions for visualizing images with predictions and generating charts.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import os


def draw_prediction_on_image(
    image_path: str,
    prediction: Dict,
    output_path: Optional[str] = None,
    font_scale: float = 0.7,
    thickness: int = 2
) -> np.ndarray:
    """
    Draw prediction label and confidence on image.
    
    Args:
        image_path: Path to input image
        prediction: Prediction dictionary with 'predicted_class' and 'confidence'
        output_path: Optional path to save annotated image
        font_scale: Font scale for text
        thickness: Text thickness
        
    Returns:
        Annotated image array
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Convert BGR to RGB for matplotlib compatibility
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Get prediction info
    class_name = prediction.get('predicted_class', 'Unknown')
    confidence = prediction.get('confidence', 0.0)
    
    # Choose color based on class
    color_map = {
        'Good Quality': (0, 255, 0),  # Green
        'Minor Defect': (255, 165, 0),  # Orange
        'Major Defect': (255, 0, 0)  # Red
    }
    color = color_map.get(class_name, (255, 255, 255))
    
    # Draw background rectangle for text
    text = f"{class_name}: {confidence:.2%}"
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    
    # Convert RGB back to BGR for OpenCV drawing
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    
    # Draw rectangle
    cv2.rectangle(
        img_bgr,
        (10, 10),
        (20 + text_width, 40 + text_height),
        (0, 0, 0),
        -1
    )
    
    # Draw text
    cv2.putText(
        img_bgr,
        text,
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness
    )
    
    # Convert back to RGB
    img_annotated = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    if output_path:
        cv2.imwrite(output_path, cv2.cvtColor(img_annotated, cv2.COLOR_RGB2BGR))
    
    return img_annotated


def plot_classification_results(
    results: List[Dict],
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 6)
):
    """
    Create visualization charts for classification results.
    
    Args:
        results: List of classification result dictionaries
        output_path: Optional path to save figure
        figsize: Figure size
    """
    valid_results = [r for r in results if 'error' not in r and 'predicted_class' in r]
    
    if not valid_results:
        print("No valid results to visualize")
        return
    
    from collections import Counter
    
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Class distribution pie chart
    class_counts = Counter([r['predicted_class'] for r in valid_results])
    labels = list(class_counts.keys())
    sizes = list(class_counts.values())
    colors = ['#2ecc71', '#f39c12', '#e74c3c']  # Green, Orange, Red
    
    axes[0].pie(sizes, labels=labels, autopct='%1.1f%%', 
                colors=colors[:len(labels)], startangle=90)
    axes[0].set_title('Classification Distribution', fontsize=12, fontweight='bold')
    
    # Confidence score histogram
    confidences = [r['confidence'] * 100 for r in valid_results]
    axes[1].hist(confidences, bins=20, edgecolor='black', alpha=0.7, color='#3498db')
    axes[1].axvline(np.mean(confidences), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(confidences):.2f}%')
    axes[1].set_xlabel('Confidence Score (%)', fontsize=10)
    axes[1].set_ylabel('Frequency', fontsize=10)
    axes[1].set_title('Confidence Distribution', fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Class vs Confidence box plot
    class_confidences = {}
    for result in valid_results:
        class_name = result['predicted_class']
        if class_name not in class_confidences:
            class_confidences[class_name] = []
        class_confidences[class_name].append(result['confidence'] * 100)
    
    if class_confidences:
        axes[2].boxplot([class_confidences[cls] for cls in labels], labels=labels)
        axes[2].set_ylabel('Confidence (%)', fontsize=10)
        axes[2].set_title('Confidence by Class', fontsize=12, fontweight='bold')
        axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to: {output_path}")
    else:
        plt.show()
    
    plt.close()


def create_prediction_grid(
    image_paths: List[str],
    predictions: List[Dict],
    output_path: Optional[str] = None,
    grid_size: Optional[Tuple[int, int]] = None,
    max_images: int = 16
):
    """
    Create a grid of images with their predictions.
    
    Args:
        image_paths: List of image file paths
        predictions: List of prediction dictionaries
        output_path: Optional path to save grid image
        grid_size: Tuple of (rows, cols) for grid
        max_images: Maximum number of images to display
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    
    # Limit number of images
    num_images = min(len(image_paths), max_images)
    image_paths = image_paths[:num_images]
    predictions = predictions[:num_images]
    
    # Calculate grid size
    if grid_size is None:
        cols = int(np.ceil(np.sqrt(num_images)))
        rows = int(np.ceil(num_images / cols))
    else:
        rows, cols = grid_size
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten() if num_images > 1 else [axes]
    
    for idx, (img_path, pred) in enumerate(zip(image_paths, predictions)):
        if idx >= len(axes):
            break
        
        try:
            img = cv2.imread(img_path)
            if img is None:
                continue
            
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[idx].imshow(img_rgb)
            
            # Add prediction text
            class_name = pred.get('predicted_class', 'Unknown')
            confidence = pred.get('confidence', 0.0)
            title = f"{Path(img_path).name}\n{class_name}: {confidence:.2%}"
            axes[idx].set_title(title, fontsize=8)
            axes[idx].axis('off')
        except Exception as e:
            axes[idx].text(0.5, 0.5, f"Error\n{str(e)}", 
                          ha='center', va='center', transform=axes[idx].transAxes)
            axes[idx].axis('off')
    
    # Hide unused subplots
    for idx in range(num_images, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Grid visualization saved to: {output_path}")
    else:
        plt.show()
    
    plt.close()

