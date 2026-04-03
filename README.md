# Image Classifier
PyTorch CNN for MNIST digit classification with Flask web UI and weight export for browser demos.

## Setup
```bash
pip install -r requirements.txt
```

## Usage
```bash
python train.py                    # Train the model
python predict.py image.png        # Predict a digit
python app.py                      # Start web interface
python export_weights.py           # Export weights to JSON
```

## Interactive Demo
Try the [Draw & Classify demo](https://movfast.github.io/personal_webpage/projects/image-classifier-demo.html).
