import librosa
import numpy as np
import pickle

# Load model
with open("emotion_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load your voice clip
file_path = "Recording.wav"  # change this to your file name
audio, sr = librosa.load(file_path, res_type='kaiser_fast')

# Extract features
mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
features = np.mean(mfccs.T, axis=0).reshape(1, -1)

# Predict
prediction = model.predict(features)
print("🎤 Detected Emotion:", prediction[0])
