from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
from collections import Counter
from google import genai   # ✅ FIXED
import re
import smtplib
from email.mime.text import MIMEText
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# =========================
# LOAD MODEL + SCALER
# =========================
model = tf.keras.models.load_model("ecg_model.h5")
scaler = joblib.load("scaler.pkl")

# =========================
# GEMINI SETUP (FIXED)
# =========================
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# =========================
# LABEL MAP (MATCH TRAINING)
# =========================
label_map = {
    0: "Normal",
    1: "Arrhythmia",
    2: "Other"
}

# =========================
# CLASSIFICATION LOGIC
# =========================
def classify_patient(predictions):
    clean_preds = [p for p in predictions if p != "Uncertain"]
    total = len(clean_preds)

    if total == 0:
        return "Insufficient Data"

    count = Counter(clean_preds)
    print("\nPrediction Breakdown:", count)

    if count["Arrhythmia"] > total * 0.3:
        return "Arrhythmia Detected"

    if count["Other"] > total * 0.3:
        return "Other Heart Issue"

    return "Normal"

# =========================
# EXPLANATION FUNCTION
# =========================
def explain_condition(condition):
    explanations = {
        "Normal": "Heart rhythm appears normal.",
        "Arrhythmia Detected": "Irregular heart rhythm detected. Please consult a doctor for further evaluation.",
        "Other Heart Issue": "Abnormal ECG pattern detected that does not match common arrhythmia types.",
        "Insufficient Data": "Not enough reliable ECG data for diagnosis."
    }

    return explanations.get(condition, "Consult a healthcare professional.")

# =========================
# GEMINI RISK ANALYSIS (ENHANCED + FIXED)
# =========================
def get_risk_analysis(data):
    try:
        prompt = f"""
        You are a professional cardiology assistant.

        Patient Details:
        - Age: {data['age']}
        - Smoking: {data['smoking']}
        - Alcohol: {data['alcohol']}
        - Cholesterol: {data['cholesterol']}
        - Exercise Level: {data['exercise']}

        Generate a DETAILED medical-style report with:

        1. Risk Percentage (0–100)
        2. Risk Level (Low / Medium / High)
        3. Key Risk Factors (based on inputs)
        4. Possible Health Implications
        5. Lifestyle Recommendations (diet, exercise, habits)
        6. Preventive Measures
        7. When to Consult a Doctor

        Format clearly with headings and bullet points.
        Keep it structured and easy to read.
        """

        response = client.models.generate_content(
            model="gemini-2.5-flash",   # ✅ FIXED MODEL
            contents=prompt
        )

        return response.text

    except Exception as e:
        print("Gemini Error:", e)
        return """
        Risk Analysis (Fallback):

        Risk: 50%
        Risk Level: Medium

        Key Risk Factors:
        - Possible unhealthy lifestyle habits

        Health Implications:
        - Moderate risk of cardiovascular issues

        Recommendations:
        - Maintain healthy diet
        - Exercise regularly
        - Avoid smoking/alcohol
        - Regular health checkups

        Preventive Measures:
        - Monitor cholesterol levels
        - Routine medical screening

        Doctor Consultation:
        - Recommended if symptoms persist
        """

# =========================
# EXTRACT RISK %
# =========================
def extract_risk(text):
    match = re.search(r'(\d+)%', text)
    if match:
        return int(match.group(1))
    return 0

# =========================
# EMAIL ALERT FUNCTION
# =========================
def send_alert_email(report):
    sender = os.getenv("EMAIL_USER")
    password = os.getenv("EMAIL_PASS")
    receiver = "parvrastogi42004@gmail.com"

    msg = MIMEText(report)
    msg['Subject'] = "🚨 High Cardiac Risk Detected"
    msg['From'] = sender
    msg['To'] = receiver

    with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
        server.login(sender, password)
        server.send_message(msg)

# =========================
# HOME ROUTE
# =========================
@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    advice = None

    if request.method == "POST":

        file = request.files.get("ecg_file")

        if not file:
            return render_template("index.html", result="No file uploaded", advice=None)

        try:
            df = pd.read_csv(file, header=None)

            df = df.apply(pd.to_numeric, errors='coerce')
            df = df.dropna()

            if df.shape[0] == 0:
                return render_template("index.html",
                                       result="No valid data in file",
                                       advice=None)

            if df.shape[1] > 187:
                df = df.iloc[:, :-1]

            if df.shape[1] != 187:
                return render_template("index.html",
                                       result=f"Invalid format: {df.shape[1]} columns (need 187)",
                                       advice=None)

            X = df.values
            X = scaler.transform(X)
            X = X.reshape(X.shape[0], X.shape[1], 1)

            predictions = []

            for i in range(min(50, len(X))):
                sample = X[i].reshape(1, X.shape[1], 1)

                pred_probs = model.predict(sample, verbose=0)
                pred_class = np.argmax(pred_probs)
                confidence = np.max(pred_probs)

                if confidence < 0.6:
                    label = "Uncertain"
                else:
                    label = label_map.get(pred_class, "Other")

                predictions.append(label)

            result = classify_patient(predictions)
            advice = explain_condition(result)

        except Exception as e:
            result = f"Error: {str(e)}"
            advice = None

    return render_template("index.html", result=result, advice=advice)

# =========================
# ANALYSIS PAGE
# =========================
@app.route("/analysis")
def analysis():
    return render_template("analysis.html")

# =========================
# ANALYZE ROUTE
# =========================
@app.route("/analyze", methods=["POST"])
def analyze():
    data = {
        "age": request.form["age"],
        "smoking": request.form["smoking"],
        "alcohol": request.form["alcohol"],
        "cholesterol": request.form["cholesterol"],
        "exercise": request.form["exercise"]
    }

    report = get_risk_analysis(data)
    risk = extract_risk(report)

    if risk > 60:
        send_alert_email(report)

    return render_template("result.html", report=report, risk=risk)

# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    app.run(debug=True)