import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import tensorflow as tf
from tensorflow.keras import layers

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/mitbih_test.csv", header=None)

print("Dataset shape:", df.shape)

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# =========================
# LABEL MAPPING (FIXED)
# =========================
def map_labels(label):
    if label == 0:
        return "Normal"
    elif label in [1, 2, 3]:
        return "Arrhythmia"
    else:
        return "Other"

y = y.apply(map_labels)

# Encode labels
le = LabelEncoder()
y = le.fit_transform(y)

# =========================
# NORMALIZATION
# =========================
scaler = StandardScaler()
X = scaler.fit_transform(X)

# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# MACHINE LEARNING MODELS
# =========================
models = {
    "Logistic": LogisticRegression(max_iter=1000),
    "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=10),
    "SVM": SVC()
}

print("\n--- Machine Learning Models ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(f"{name} Accuracy: {acc:.4f}")

# =========================
# DEEP LEARNING MODEL
# =========================
X_train_dl = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test_dl = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

dl_model = tf.keras.Sequential([
    layers.Conv1D(32, 5, activation='relu', input_shape=(X_train.shape[1], 1)),
    layers.MaxPooling1D(2),
    layers.Conv1D(64, 5, activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(len(set(y)), activation='softmax')
])

dl_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\n--- Training Deep Learning Model ---")
dl_model.fit(X_train_dl, y_train, epochs=15, batch_size=32, verbose=1)

loss, acc = dl_model.evaluate(X_test_dl, y_test, verbose=0)
print(f"Deep Learning Accuracy: {acc:.4f}")

# =========================
# HEART RATE FUNCTION (FIXED)
# =========================
# def calculate_heart_rate(num_beats, sampling_rate=360):
#     duration_sec = num_beats / sampling_rate
#     bpm = (num_beats / duration_sec) * 60
#     return bpm

# =========================
# FINAL CLASSIFICATION LOGIC (FIXED)
# =========================
# def classify_patient(predictions):
#     clean_preds = [p for p in predictions if p != "Uncertain"]
#     total = len(clean_preds)

#     if total == 0:
#         return "Insufficient Data"

#     arrhythmia_count = sum([1 for p in clean_preds if p == "Arrhythmia"])
#     other_count = sum([1 for p in clean_preds if p == "Other"])
#     normal_count = sum([1 for p in clean_preds if p == "Normal"])

#     # 🔥 STEP 1: ARRHYTHMIA FIRST (highest priority)
#     if arrhythmia_count > total * 0.3:
#         return "Arrhythmia"

#     if other_count > total * 0.3:
#         return "Other Heart Issue"

#     # 🔥 STEP 2: ONLY CHECK HEART RATE IF MOSTLY NORMAL
#     if normal_count > total * 0.9:

#         # simulate BPM more safely
#         estimated_bpm = total * 1.2   # tuned scaling

#         if 100 < estimated_bpm < 140:
#             return "Tachycardia"
#         elif 40 < estimated_bpm < 60:
#             return "Bradycardia"

#     # 🔥 DEFAULT
#     return "Normal"
def classify_patient(predictions):
    clean_preds = [p for p in predictions if p != "Uncertain"]
    total = len(clean_preds)

    if total == 0:
        return "Insufficient Data"

    from collections import Counter
    count = Counter(clean_preds)

    print("\nPrediction Breakdown:", count)

    # ✅ Match with your TRAINING labels
    if count["Arrhythmia"] > total * 0.3:
        return "Arrhythmia Detected"

    if count["Other"] > total * 0.3:
        return "Other Heart Issue"

    return "Normal" 
# =========================
# PREDICTION LOOP (IMPROVED)
# =========================
# predictions = []

# print("\n--- Sample Predictions ---")
# for i in range(80):
#     sample = X_test_dl[i].reshape(1, X_test_dl.shape[1], 1)

#     pred_probs = dl_model.predict(sample, verbose=0)
#     pred = np.argmax(pred_probs)
#     confidence = np.max(pred_probs)

#     if confidence < 0.6:
#         label = "Uncertain"
#     else:
#         label = le.inverse_transform([pred])[0]

#     predictions.append(label)
#     print(f"Sample {i+1}: {label} (Confidence: {confidence:.2f})")
import random

predictions = []

print("\n--- Random Sample Predictions ---")

# randomly pick 80 indices
indices = random.sample(range(len(X_test_dl)), 80)

for i in indices:
    sample = X_test_dl[i].reshape(1, X_test_dl.shape[1], 1)

    pred_probs = dl_model.predict(sample, verbose=0)
    pred = np.argmax(pred_probs)
    confidence = np.max(pred_probs)

    if confidence < 0.6:
        label = "Uncertain"
    else:
        label = le.inverse_transform([pred])[0]

    predictions.append(label)
    print(f"Sample {i}: {label} (Confidence: {confidence:.2f})")

# =========================
# FINAL DIAGNOSIS
# =========================
final_result = classify_patient(predictions)

print("\n=========================")
print("Final Diagnosis:", final_result)
print("=========================")
def explain_condition(condition):
    explanations = {
        "Normal": "Heart rhythm appears normal.",
        "Arrhythmia Detected": "Irregular heart rhythm detected. Further medical evaluation is recommended.",
        "Other Heart Issue": "Abnormal ECG pattern detected that does not fall under common arrhythmia categories.",
        "Insufficient Data": "Not enough confident predictions to determine condition."
    }

    return explanations.get(condition, "")
print("Explanation:", explain_condition(final_result))

# =========================
# SAVE MODEL (IMPORTANT FOR PROJECT)
# =========================
dl_model.save("ecg_model.h5")
print("\nModel saved as ecg_model.h5")

import joblib
joblib.dump(scaler, "scaler.pkl")
print("Scaler saved as scaler.pkl")