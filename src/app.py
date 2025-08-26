import streamlit as st
import numpy as np
import cv2
from streamlit_drawable_canvas import st_canvas
import joblib

# Load the trained model
try:
    model = joblib.load('src/digit_classifier.joblib')
except:
    st.error("Please train the model first by running train_model.py")
    st.stop()

st.title("Handwritten Digit Recognition")
st.write("Draw a digit (0-9) in the canvas below:")

# Create a canvas component
canvas_result = st_canvas(
    stroke_width=20,
    stroke_color="#fff",
    background_color="#000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if canvas_result.image_data is not None:
    # Get the drawn image data
    img = canvas_result.image_data
    
    # Convert the image to grayscale
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Resize to 28x28 (MNIST dataset size)
    img_resized = cv2.resize(img_gray, (28, 28), interpolation=cv2.INTER_AREA)
    
    # Normalize pixel values
    img_normalized = img_resized / 255.0
    
    # Flatten the image
    img_flattened = img_normalized.reshape(1, -1)
    
    # Make prediction
    prediction = model.predict(img_flattened)
    
    st.write(f"## Predicted Digit: {prediction[0]}")
    
    # Display confidence scores
    if hasattr(model, 'decision_function'):
        confidence_scores = model.decision_function(img_flattened)
        st.write("### Confidence Scores:")
        for digit, score in enumerate(confidence_scores[0]):
            st.write(f"Digit {digit}: {score:.2f}")
