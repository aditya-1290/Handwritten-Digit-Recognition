import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report
import joblib
import struct
import os

def read_idx(filename):
    with open(filename, 'rb') as f:
        zero, data_type, dims = struct.unpack('>HBB', f.read(4))
        shape = tuple(struct.unpack('>I', f.read(4))[0] for d in range(dims))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)

def load_and_prepare_data():
    # Load the MNIST dataset
    train_images = read_idx('data/train-images-idx3-ubyte')
    train_labels = read_idx('data/train-labels-idx1-ubyte')
    test_images = read_idx('data/t10k-images-idx3-ubyte')
    test_labels = read_idx('data/t10k-labels-idx1-ubyte')
    
    # Reshape images to 2D array (n_samples, n_features)
    X_train = train_images.reshape(train_images.shape[0], -1)
    X_test = test_images.reshape(test_images.shape[0], -1)
    
    # Scale the features to [0,1] and convert to float32
    X_train = (X_train / 255.0).astype(np.float32)
    X_test = (X_test / 255.0).astype(np.float32)
    
    # Convert labels to int32
    y_train = train_labels.astype(np.int32)
    y_test = test_labels.astype(np.int32)
    
    return X_train, X_test, y_train, y_test

def train_model(X_train, y_train):
    # Initialize and train SVM classifier
    svm = SVC(kernel='rbf', random_state=42)
    svm.fit(X_train, y_train)
    return svm

def evaluate_model(model, X_test, y_test):
    # Make predictions and print classification report
    y_pred = model.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    return y_pred

def save_model(model, filepath='model.joblib'):
    # Save the trained model
    joblib.dump(model, filepath)
    print(f"\nModel saved to {filepath}")

def main():
    print("Loading and preparing data...")
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    
    print("\nTraining SVM model...")
    model = train_model(X_train, y_train)
    
    print("\nEvaluating model performance...")
    evaluate_model(model, X_test, y_test)
    
    save_model(model, 'src/digit_classifier.joblib')

if __name__ == "__main__":
    main()
