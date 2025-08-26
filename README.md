# Handwritten Digit Recognition

This project implements a handwritten digit recognition system using the MNIST dataset and machine learning. Users can draw digits on a web interface, and the model will predict which digit was drawn.

## Features

- Interactive web interface built with Streamlit
- Real-time digit recognition
- Drawing canvas for user input
- Confidence scores for predictions
- Trained on the full MNIST dataset

## Project Structure

```
project_digit/
├── data/
│   ├── train-images-idx3-ubyte    # MNIST training images
│   ├── train-labels-idx1-ubyte    # MNIST training labels
│   ├── t10k-images-idx3-ubyte     # MNIST test images
│   └── t10k-labels-idx1-ubyte     # MNIST test labels
├── src/
│   ├── train_model.py            # Model training script
│   └── app.py                    # Streamlit web application
└── README.md                     # This file
```

## Setup and Installation

1. Create a virtual environment:
   ```bash
   python -m venv digit_env
   source digit_env/bin/activate  # On Windows: digit_env\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install scikit-learn matplotlib opencv-python streamlit streamlit-drawable-canvas scipy
   ```

3. Train the model:
   ```bash
   python src/train_model.py
   ```

4. Run the web application:
   ```bash
   streamlit run src/app.py
   ```

## Current Implementation

- Uses Support Vector Machine (SVM) with RBF kernel
- Achieves ~88% accuracy on the MNIST test set
- Real-time prediction with confidence scores
- Image preprocessing to match MNIST format (28x28 pixels, normalized)

## Potential Improvements

### 1. Model Improvements
- Implement a Convolutional Neural Network (CNN) using TensorFlow or PyTorch
  - CNNs are specifically designed for image processing
  - Can achieve >99% accuracy on MNIST
- Try other classical ML models:
  - Random Forests
  - Gradient Boosting
  - K-Nearest Neighbors

### 2. Data Preprocessing Improvements
- Add data augmentation:
  - Random rotations
  - Small shifts
  - Elastic deformations
- Implement advanced preprocessing:
  - Thresholding
  - Edge detection
  - Noise reduction

### 3. Feature Enhancements
- Add batch prediction capability
- Implement image upload feature
- Add model comparison view
- Save and load different model versions
- Add a visualization of the neural network's decision process

### 4. Performance Optimization
- Model quantization for faster inference
- Batch processing for multiple predictions
- GPU acceleration support
- Model pruning to reduce size

### 5. UI/UX Improvements
- Add a clear button for the canvas
- Implement undo/redo functionality
- Add different pen sizes and colors
- Show probability distribution visualization
- Add a gallery of example digits

### 6. Additional Features
- Export predictions to CSV
- API endpoint for programmatic access
- Support for multi-digit recognition
- Real-time webcam input support
- Model retraining capability

## Usage

1. Start the application:
   ```bash
   streamlit run src/app.py
   ```

2. Draw a digit on the canvas using your mouse or touchpad

3. The model will automatically predict the digit and show confidence scores

## Model Performance

Current model performance metrics:
```
Accuracy: 88%
Macro avg F1-score: 0.88
Weighted avg F1-score: 0.88
```

## Contributing

To contribute to this project:
1. Fork the repository
2. Create a feature branch
3. Implement your improvements
4. Submit a pull request

Choose any of the improvement areas mentioned above or propose new enhancements.

## License

This project is open-source and available under the MIT License.

## Acknowledgments

- MNIST Dataset creators
- Scikit-learn team
- Streamlit team
