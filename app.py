from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import os
from werkzeug.utils import secure_filename
import librosa
import numpy as np
import pandas as pd
import datetime
import pickle

app = Flask(__name__)
UPLOAD_FOLDER = 'saved_clips'
CSV_FILE = 'clip_metadata.csv'
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'm4a'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load the trained model
with open("emotion_model.pkl", "rb") as f:
    model = pickle.load(f)

# Create metadata file if not exists
if not os.path.exists(CSV_FILE):
    pd.DataFrame(columns=["filename", "emotion", "timestamp"]).to_csv(CSV_FILE, index=False)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    if os.path.exists(CSV_FILE):
        df = pd.read_csv(CSV_FILE)
        files = df.to_dict(orient='records')
    else:
        files = []
    return render_template('index.html', files=files)

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return 'No file part', 400

    file = request.files['file']
    if file.filename == '':
        return 'No selected file', 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        path = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        # 🧹 Step 1: Delete all existing voice clips
        for old_file in os.listdir(app.config['UPLOAD_FOLDER']):
            os.remove(os.path.join(app.config['UPLOAD_FOLDER'], old_file))

        # 🧼 Step 2: Clear the metadata CSV
        df = pd.read_csv(CSV_FILE)
        df = df.iloc[0:0]  # Clear all rows

        # 💾 Step 3: Save the new voice clip
        file.save(path)

        # 🧠 Step 4: Emotion Detection
        try:
            y, sr = librosa.load(path, sr=22050)
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
            features = np.mean(mfcc.T, axis=0).reshape(1, -1)
            emotion = model.predict(features)[0]
        except Exception as e:
            emotion = "Unknown"
            print("Emotion detection error:", e)

        # 📝 Step 5: Save new entry to CSV
        new_entry = {
            "filename": filename,
            "emotion": emotion,
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        df = pd.concat([df, pd.DataFrame([new_entry])], ignore_index=True)
        df.to_csv(CSV_FILE, index=False)

        return redirect(url_for('index'))

    return 'Invalid file type', 400

@app.route('/saved_clips/<filename>')
def serve_clip(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

if __name__ == '__main__':
    app.run(debug=True)
