import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import pickle

# Load extracted features
df = pd.read_pickle("ravdess_features.pkl")
X = list(df["feature"])
y = list(df["label"])
print(df.head())
# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predict and show results
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# Save model
with open("emotion_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved!")
