import os
import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

emotion_labels = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    return np.mean(mfccs.T, axis=0)

def load_data(directory):
    features = []
    for root, _, files in os.walk(directory):  # This walks into subfolders
        for filename in files:
            if filename.endswith(".wav"):
                emotion_code = filename.split("-")[2]
                emotion = emotion_labels.get(emotion_code)
                file_path = os.path.join(root, filename)
                try:
                    data = extract_features(file_path)
                    features.append([data, emotion])
                except Exception as e:
                    print("Error processing", file_path, ":", e)
    return pd.DataFrame(features, columns=["feature", "label"])


data_path = "ravdess_data/"
df = load_data(data_path)
print(df)
df.to_pickle("ravdess_features.pkl")
print("✅ Features extracted and saved!")
