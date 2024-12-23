"""
Training Script
Main script to train the image classification model.
"""

import os
import argparse
from pathlib import Path
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import json
from datetime import datetime

from model import create_custom_cnn, create_transfer_learning_model
from preprocess import create_data_generators


def train_model(
    data_dir,
    model_type='custom',
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    save_dir='models',
    model_name='product_classifier'
):
    """
    Train the image classification model.
    
    Args:
        data_dir: Directory containing class subdirectories
        model_type: Type of model ('custom' or 'transfer')
        epochs: Number of training epochs
        batch_size: Batch size for training
        validation_split: Fraction of data for validation
        save_dir: Directory to save the trained model
        model_name: Name for the saved model
    """
    print("=" * 60)
    print("Product Image Classification - Training")
    print("=" * 60)
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Create data generators
    print("\n[1/5] Loading and preprocessing data...")
    train_gen, val_gen, class_names = create_data_generators(
        data_dir,
        batch_size=batch_size,
        validation_split=validation_split
    )
    
    print(f"Classes found: {class_names}")
    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    
    # Create model
    print(f"\n[2/5] Creating {model_type} model...")
    if model_type == 'custom':
        model = create_custom_cnn(
            input_shape=(224, 224, 3),
            num_classes=len(class_names)
        )
    else:
        model = create_transfer_learning_model(
            base_model_name='mobilenet',
            input_shape=(224, 224, 3),
            num_classes=len(class_names)
        )
    
    model.summary()
    
    # Define callbacks
    print("\n[3/5] Setting up training callbacks...")
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(save_dir, f'{model_name}_best.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        tf.keras.callbacks.CSVLogger(
            filename=os.path.join(save_dir, f'{model_name}_training_log.csv'),
            append=False
        )
    ]
    
    # Train model
    print("\n[4/5] Training model...")
    print(f"Training for {epochs} epochs...")
    
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate model
    print("\n[5/5] Evaluating model...")
    val_loss, val_accuracy = model.evaluate(val_gen, verbose=1)
    print(f"\nValidation Accuracy: {val_accuracy:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")
    
    # Generate predictions for detailed evaluation
    print("\nGenerating detailed classification report...")
    val_gen.reset()
    predictions = model.predict(val_gen)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = val_gen.classes
    
    # Classification report
    report = classification_report(
        true_classes,
        predicted_classes,
        target_names=class_names,
        output_dict=True
    )
    
    print("\nClassification Report:")
    print(classification_report(
        true_classes,
        predicted_classes,
        target_names=class_names
    ))
    
    # Confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Save final model
    final_model_path = os.path.join(save_dir, f'{model_name}_final.h5')
    model.save(final_model_path)
    print(f"\nModel saved to: {final_model_path}")
    
    # Save model metadata
    metadata = {
        'model_type': model_type,
        'classes': class_names,
        'num_classes': len(class_names),
        'input_shape': (224, 224, 3),
        'validation_accuracy': float(val_accuracy),
        'validation_loss': float(val_loss),
        'training_samples': int(train_gen.samples),
        'validation_samples': int(val_gen.samples),
        'epochs_trained': len(history.history['loss']),
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
        'training_date': datetime.now().isoformat()
    }
    
    metadata_path = os.path.join(save_dir, f'{model_name}_metadata.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to: {metadata_path}")
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
    
    return model, history, metadata


def main():
    parser = argparse.ArgumentParser(description='Train product image classification model')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directory containing class subdirectories')
    parser.add_argument('--model_type', type=str, default='custom',
                        choices=['custom', 'transfer'],
                        help='Type of model to train')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--validation_split', type=float, default=0.2,
                        help='Fraction of data for validation')
    parser.add_argument('--save_dir', type=str, default='models',
                        help='Directory to save trained model')
    parser.add_argument('--model_name', type=str, default='product_classifier',
                        help='Name for the saved model')
    
    args = parser.parse_args()
    
    # Validate data directory
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory not found: {args.data_dir}")
        return
    
    train_model(
        data_dir=args.data_dir,
        model_type=args.model_type,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        save_dir=args.save_dir,
        model_name=args.model_name
    )


if __name__ == '__main__':
    main()



