# File: app.py

import os
import uuid  # Used to generate unique filenames
import random
from flask import Flask, request, jsonify , render_template , url_for
from flask_cors import CORS  # Import the CORS library
from ultralytics import YOLO

# --- Initialize the Flask App and Enable CORS ---
app = Flask(__name__)
# This line is the crucial fix for the "Failed to fetch" error.
# It allows your browser-based HTML file to communicate with this server.
CORS(app)

# --- Configuration ---
# Define folders to store temporary user uploads and the final processed images
UPLOAD_FOLDER = 'static/uploads/'
RESULTS_FOLDER = 'static/results/'
# Ensure these directories exist when the app starts
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)


# --- AI Model Loading ---
try:
    # Attempt to load your custom-trained pest detection model.
    model = YOLO('weights/best.pt')
    print("✅ Custom model 'weights/best.pt' loaded successfully.")
except Exception as e:
    print(f"⚠️  Warning: Could not load 'weights/best.pt'. Error: {e}")
    print("     Falling back to the generic YOLOv8n model. Detections may not be for pests.")
    model = YOLO('yolov8n.pt')


# --- Hotspot Prediction Logic ---
# This is a simplified simulation for educational purposes.
def predict_hotspot(pest_count, lat, lon):
    hotspots = []
    # If a significant number of pests are found, simulate a potential spread.
    if pest_count > 5:
        for _ in range(random.randint(3, 5)):
            # Generate a new coordinate pair slightly offset from the original.
            new_lat = lat + random.uniform(-0.005, 0.005)
            new_lon = lon + random.uniform(-0.005, 0.005)
            hotspots.append({'lat': new_lat, 'lon': new_lon})
    return hotspots


# --- API Endpoint for Detection ---
# This function is triggered when the frontend sends an image to the /detect URL.
@app.route('/detect', methods=['POST'])
def detect():
    # 1. Check if an image was provided in the request
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400

    try:
        # 2. Save the uploaded image to the server
        filename = str(uuid.uuid4()) + os.path.splitext(file.filename)[1]
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # 3. Run the AI model on the saved image
        results = model(filepath)
        pest_count = len(results[0].boxes)

        # 4. Save the resulting image with bounding boxes drawn on it
        result_filename = 'result_' + filename
        result_filepath = os.path.join(RESULTS_FOLDER, result_filename)
        results[0].save(filename=result_filepath)

        # 5. Simulate the hotspot prediction
        original_location = {'lat': 12.9716, 'lon': 77.5946}  # Default location: Bengaluru
        predicted_hotspots = predict_hotspot(pest_count, original_location['lat'], original_location['lon'])

        # 6. Send all the results back to the frontend in JSON format
        return jsonify({
            'result_image_url': f'http://127.0.0.1:5000/{result_filepath}',
            'pest_count': pest_count,
            'detection_location': original_location,
            'predicted_hotspots': predicted_hotspots
        })
    except Exception as e:
        print(f"❌ An error occurred during detection: {e}")
        return jsonify({'error': 'An error occurred on the server while processing the image.'}), 500
# --- Serve the Frontend ---
@app.route('/')
def index():
    return app.send_static_file("index.html")
# --- Start the Server ---
if __name__ == '__main__':
    # This command starts the web server on your local machine on port 5000.
    app.run(debug=True, port=5000)