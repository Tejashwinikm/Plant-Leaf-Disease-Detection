import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import requests
import io

BACKEND_URL = "http://127.0.0.1:5000/predict"

class PlantDiseaseApp:
    def __init__(self, master):
        self.master = master
        master.title("Plant Leaf Disease Detection")
        master.geometry("800x600")  # Larger window size
        master.configure(bg="#386641")  # Dark green background

        # Title
        self.title_label = tk.Label(master, text="🌱 Plant Leaf Disease Detection", font=("Arial", 24, "bold"), fg="white", bg="#386641")
        self.title_label.pack(pady=30)

        # Instruction
        self.instruction_label = tk.Label(master, text="Welcome! Upload a plant leaf image to detect if it's healthy or diseased.", font=("Arial", 12), fg="lightgray", bg="#386641")
        self.instruction_label.pack(pady=(0, 20))

        # Choose File Button
        self.upload_button = tk.Button(master, text="Choose Leaf Image", command=self.upload_image, font=("Arial", 12), bg="#5cb85c", fg="white", padx=20, pady=10, relief=tk.FLAT)
        self.upload_button.pack(pady=20)

        # Image Display Area
        self.image_label = tk.Label(master, bg="#f0f0f0", width=300, height=200, relief=tk.SUNKEN)
        self.image_label.pack(pady=20)

        # Detect Disease Button
        self.detect_button = tk.Button(master, text="Detect Disease", command=self.predict_disease, font=("Arial", 12), bg="#007bff", fg="white", padx=20, pady=10, relief=tk.FLAT, state=tk.DISABLED)
        self.detect_button.pack(pady=20)

        # Conclusion Label
        self.conclusion_label = tk.Label(master, text="Prediction will appear here", font=("Arial", 14, "bold"), fg="white", bg="#386641")
        self.conclusion_label.pack(pady=30)

        self.uploaded_image_path = None

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Plant Leaf Image",
            filetypes=[("Image files", "*.png;*.jpg;*.jpeg")]
        )
        if file_path:
            self.uploaded_image_path = file_path
            img = Image.open(file_path)
            img.thumbnail((300, 200))
            self.img_tk = ImageTk.PhotoImage(img)
            self.image_label.config(image=self.img_tk)
            self.detect_button.config(state=tk.NORMAL)
            self.conclusion_label.config(text="Prediction will appear here")

    def predict_disease(self):
        if self.uploaded_image_path:
            try:
                with open(self.uploaded_image_path, 'rb') as f:
                    files = {'image': ('leaf_image.jpg', f, 'image/jpeg')}
                    response = requests.post(BACKEND_URL, files=files)
                    print(f"Raw Response: {response.text}")  # Print the raw response
                    response.raise_for_status()
                    result = response.json()
                    if 'prediction' in result:
                        self.conclusion_label.config(text=f"Conclusion: {result['prediction']}")
                    else:
                        self.conclusion_label.config(text="Error: Could not get prediction from backend.")
            except requests.exceptions.RequestException as e:
                self.conclusion_label.config(text=f"Error connecting to backend: {e}")
            except Exception as e:
                self.conclusion_label.config(text=f"An unexpected error occurred: {e}")
        else:
            self.conclusion_label.config(text="Please upload an image first.")
if __name__ == "__main__":
    root = tk.Tk()
    app = PlantDiseaseApp(root)
    root.mainloop()
