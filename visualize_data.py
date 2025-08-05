import pandas as pd
import matplotlib.pyplot as plt
import librosa.display
import numpy as np

# Load extracted features
df = pd.read_pickle("ravdess_features.pkl")

# Show how many samples per emotion
plt.figure(figsize=(10, 5))
df['label'].value_counts().plot(kind='bar', color='skyblue')
plt.title("Emotion Count in Dataset")
plt.xlabel("Emotion")
plt.ylabel("Number of Samples")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
