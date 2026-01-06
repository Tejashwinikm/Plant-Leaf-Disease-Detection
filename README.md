# Plant Leaf Disease Detection
Plant Leaf Disease Detection System that predicts whether a plant leaf is healthy or diseased using a Convolutional Neural Network (CNN).
It uses a Flask REST API as backend and a Tkinter-based GUI for user interaction.

## Prerequisites
- Python 3.8+
- Git
- Virtual Environment 

## Tech Stack
- Python
- TensorFlow / Keras
- Flask (REST API)
- Tkinter (Desktop UI)
- NumPy
- Pillow
- Requests

## Setting up and Running
To avoid confusion, this project uses two components:
- Backend API (Flask)
- Frontend UI (Tkinter desktop app)

The backend must be running before starting the UI.

## 1. Clone the Project
```md
git clone https://github.com/<your-username>/plant-leaf-disease-detection.git
```
```md
cd plant-leaf-disease-detection
```

## 2. Create a Virtual Environment 
```md
python -m venv venv
```
Activate it:
### Windows
```md
venv\Scripts\activate
```
### Linux / Mac
```md
source venv/bin/activate
```

## 3. Install Dependencies
```md
pip install flask tensorflow pillow numpy requests
```
Run the Flask API before running the desktop application.

## 4. Run the Backend (Flask API)
```md
python app.py
```
If successful, you will see:
```md
Model loaded successfully!
Running on http://127.0.0.1:5000/
```
This means the REST API is live.

## 5. Run the Desktop Application (Tkinter UI)
Open a new terminal and run:
```md
python main.py
```
A window will open where you can:
- Upload a plant leaf image
- Get disease prediction
- View confidence score

## Dataset Used
- Custom plant leaf disease dataset
- Organized using train/ and validation/ folders
- Each folder represents a disease class

Dataset was used only during training 








