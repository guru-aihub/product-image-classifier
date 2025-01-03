"""
Setup Verification Script
Verifies that all dependencies are installed correctly.
"""

import sys


def check_imports():
    """Check if all required packages are installed."""
    required_packages = {
        'tensorflow': 'TensorFlow',
        'keras': 'Keras',
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'sklearn': 'scikit-learn',
        'matplotlib': 'Matplotlib',
        'PIL': 'Pillow'
    }
    
    missing_packages = []
    
    print("Checking required packages...")
    print("-" * 50)
    
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✓ {name} is installed")
        except ImportError:
            print(f"✗ {name} is NOT installed")
            missing_packages.append(name)
    
    print("-" * 50)
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Install them using: pip install -r requirements.txt")
        return False
    else:
        print("\n✓ All required packages are installed!")
        return True


def check_tensorflow_version():
    """Check TensorFlow version."""
    try:
        import tensorflow as tf
        version = tf.__version__
        print(f"\nTensorFlow version: {version}")
        
        # Check if GPU is available
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"✓ GPU available: {len(gpus)} device(s)")
        else:
            print("ℹ No GPU detected (CPU mode)")
        
        return True
    except ImportError:
        print("\n✗ TensorFlow is not installed")
        return False


def check_project_structure():
    """Check if project structure is correct."""
    import os
    from pathlib import Path
    
    required_files = [
        'preprocess.py',
        'model.py',
        'train.py',
        'classify.py',
        'report_generator.py',
        'requirements.txt',
        'README.md'
    ]
    
    required_dirs = [
        'data',
        'models',
        'reports'
    ]
    
    print("\nChecking project structure...")
    print("-" * 50)
    
    all_good = True
    
    for file in required_files:
        if os.path.exists(file):
            print(f"✓ {file}")
        else:
            print(f"✗ {file} is missing")
            all_good = False
    
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"✓ {dir_name}/ directory exists")
        else:
            print(f"✗ {dir_name}/ directory is missing")
            all_good = False
    
    return all_good


def main():
    """Run all verification checks."""
    print("=" * 50)
    print("Product Image Classifier - Setup Verification")
    print("=" * 50)
    
    checks_passed = True
    
    # Check imports
    if not check_imports():
        checks_passed = False
    
    # Check TensorFlow
    if not check_tensorflow_version():
        checks_passed = False
    
    # Check project structure
    if not check_project_structure():
        checks_passed = False
    
    print("\n" + "=" * 50)
    if checks_passed:
        print("✓ Setup verification complete! You're ready to go.")
        print("\nNext steps:")
        print("1. Organize your images in data/ subdirectories")
        print("2. Train model: python train.py --data_dir data")
        print("3. Classify images: python classify.py --model models/... --image ...")
    else:
        print("✗ Some checks failed. Please fix the issues above.")
    print("=" * 50)


if __name__ == '__main__':
    main()


