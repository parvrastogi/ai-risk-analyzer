import numpy as np
import pandas as pd
import tensorflow as tf
import random
from sklearn.preprocessing import StandardScaler, LabelEncoder
from collections import Counter

# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model("ecg_model.h5")

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/mitbih_test.csv", header=None)

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# =========================
# LABEL MAPPING (UPDATED)
# =========================
def map_labels(label):
    if label == 0:
        return "Normal"
    elif label == 1:
        return "Supraventricular Beat"
    elif label == 2:
        return "Ventricular Beat"
    elif label == 3:
        return "Fusion Beat"
    else:
        return "Unknown Beat"

y = y.apply(map_labels)

# encode labels
le = LabelEncoder()
y = le.fit_transform(y)

# =========================
# NORMALIZATION
# =========================
scaler = StandardScaler()
X = scaler.fit_transform(X)

# reshape
X_dl = X.reshape(X.shape[0], X.shape[1], 1)
def predict_sample(index):
    sample = X_dl[index].reshape(1, X_dl.shape[1], 1)

    pred_probs = model.predict(sample, verbose=0)
    pred = np.argmax(pred_probs)
    confidence = np.max(pred_probs)

    if confidence < 0.6:
        return "Uncertain", confidence

    label = le.inverse_transform([pred])[0]
    return label, confidence
def classify_patient(predictions):
    clean_preds = [p for p in predictions if p != "Uncertain"]

    if len(clean_preds) == 0:
        return "Insufficient Data"

    count = Counter(clean_preds)

    print("\nPrediction Breakdown:", count)

    # priority: specific abnormal beats
    if count["Ventricular Beat"] > len(clean_preds) * 0.3:
        return "Ventricular Arrhythmia Detected"

    if count["Supraventricular Beat"] > len(clean_preds) * 0.3:
        return "Supraventricular Arrhythmia Detected"

    if count["Fusion Beat"] > len(clean_preds) * 0.3:
        return "Fusion Beat Pattern Detected"

    if count["Unknown Beat"] > len(clean_preds) * 0.3:
        return "Other Heart Issue"

    return "Normal"
def predict_patient(num_samples=80):
    indices = random.sample(range(len(X_dl)), num_samples)

    predictions = []

    for i in indices:
        label, conf = predict_sample(i)
        predictions.append(label)

    result = classify_patient(predictions)

    return result, predictions
def explain_condition(condition):
    explanations = {
        "Normal": "Heart rhythm appears normal.",
        "Ventricular Arrhythmia Detected": "Abnormal rhythm from ventricles. Needs medical attention.",
        "Supraventricular Arrhythmia Detected": "Irregular rhythm from upper chambers.",
        "Fusion Beat Pattern Detected": "Mixed electrical signals detected.",
        "Other Heart Issue": "Unclassified abnormal ECG pattern."
    }

    return explanations.get(condition, "")