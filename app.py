from flask import Flask,render_template, request, jsonify
from PIL import Image
import numpy as np
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)

MODEL_PATH = 'plant_disease_model_improved.h5'
try:
    model = load_model(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    
CLASS_NAMES = ['Anthracnose','Bacterial leaf spot','Chlorosis','Crown gall','Cucumber mosaic virus','Downy mildew','Healthy', 'Powdery', 'Rust','Sooty moid','Tobacco mosaic'] 
IMG_SIZE = 224 # Adjusting based on  model's input size

IMG_SIZE = 224
def preprocess_image(file):
    img = Image.open(file).convert('RGB')  # Convert to RGB, discarding alpha
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

@app.route('/')
def home():
    return "Plant Leaf Disease Detection App is Running"


@app.route('/predict', methods=['POST'])
def predict():
    print("Entering the predict function")
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400

    try:
        img = preprocess_image(file)
        predictions = model.predict(img)
        print(f"Prediction Probabilities: {predictions}")
        print(f"Shape of predictions: {predictions.shape}")
        predicted_class_index = np.argmax(predictions)
        predicted_class = CLASS_NAMES[predicted_class_index]
        confidence = predictions[0][predicted_class_index]

        return jsonify({'prediction': predicted_class, 'confidence': float(confidence)})

    except Exception as e:
        print("Error during prediction:")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

    return jsonify({'error': 'Invalid image'}), 400

if __name__ == '__main__':
    app.run(debug=False)
