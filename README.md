# Product Image Classifier

A simple tool to classify product images into three categories: Good Quality, Minor Defect, and Major Defect. Uses TensorFlow/Keras with a CNN model.

## What it does

- Trains a model on your product images
- Classifies images with confidence scores
- Generates inspection reports (text, JSON, and charts)

## Setup

Install the dependencies:

```bash
pip install -r requirements.txt
```

That's it. You'll need Python 3.8+.

## Project structure

```
product-image-classifier/
├── preprocess.py          # Image loading and preprocessing
├── model.py               # Model definitions
├── train.py               # Training script
├── classify.py            # Classification script
├── report_generator.py    # Report generation
├── requirements.txt
│
├── data/                  # Put your training images here
│   ├── good_quality/
│   ├── minor_defect/
│   └── major_defect/
│
├── models/                # Trained models saved here
└── reports/               # Generated reports saved here
```

## How to use

### 1. Organize your data

Put your images in folders like this:

```
data/
├── good_quality/     # Images of good products
├── minor_defect/     # Images with minor defects
└── major_defect/     # Images with major defects
```

Try to have at least 50-100 images per class, and keep them balanced. Supports JPG, PNG, BMP.

### 2. Train the model

```bash
python train.py --data_dir data --epochs 50
```

This will:
- Load and preprocess your images
- Train a CNN model
- Save the best model to `models/product_classifier_best.h5`
- Generate evaluation metrics

You can also use transfer learning (faster, works better with less data):

```bash
python train.py --data_dir data --model_type transfer --epochs 30
```

Other options:
- `--batch_size`: Default is 32, increase if you have more RAM
- `--validation_split`: Default is 0.2 (20% for validation)
- `--model_name`: Change the model filename

### 3. Classify images

Single image:

```bash
python classify.py --model models/product_classifier_final.h5 --image test.jpg
```

Or a whole directory:

```bash
python classify.py \
    --model models/product_classifier_final.h5 \
    --directory path/to/images/ \
    --output results.json \
    --probabilities
```

The `--probabilities` flag shows confidence for all classes, not just the top one.

### 4. Generate reports

After classifying, generate a report:

```bash
python report_generator.py --results results.json
```

This creates three files in the `reports/` folder:
- A text report with all the details
- A JSON file with the data
- A PNG chart showing the distribution

## Model types

**Custom CNN**: Default option. Good for when you have enough data and want full control.

**Transfer Learning**: Uses MobileNetV2 pre-trained on ImageNet. Better when you have limited data or want faster training. Just add `--model_type transfer` when training.

## Output format

When you classify an image, you get something like:

```json
{
  "image_path": "test.jpg",
  "predicted_class": "Good Quality",
  "confidence": 0.95,
  "probabilities": {
    "Good Quality": 0.95,
    "Minor Defect": 0.03,
    "Major Defect": 0.02
  }
}
```

## Common issues

**"No images found"**: Check that your folder structure matches what's shown above, and that images are in the right format.

**Out of memory**: Reduce `--batch_size` when training (try 16 or 8).

**Low accuracy**: Make sure your dataset is balanced, try more epochs, or use transfer learning. Also check that your images are actually clear and properly labeled.

**Model not found**: Make sure training finished successfully. Check the `models/` folder.

## Notes

- Images are automatically resized to 224x224 during training and classification
- The model uses data augmentation (rotation, flipping, etc.) during training to improve accuracy
- Training logs are saved to CSV files in the models folder
- The best model (based on validation accuracy) is saved automatically

That's pretty much it. The code is straightforward - if you need to customize something, just edit the relevant Python files.


