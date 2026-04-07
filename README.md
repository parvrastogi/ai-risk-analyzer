# AI Risk Analyzer (ECG + Lifestyle)

A Flask-based cardiovascular risk analysis app that combines:
- ECG file classification using a trained deep learning model
- Lifestyle and demographic risk assessment using Gemini
- A clean frontend workflow for upload, analysis, and report viewing

## Features

- Upload ECG CSV data for AI-based heart condition detection
- Detects outcomes like `Normal`, `Arrhythmia Detected`, `Other Heart Issue`
- Dedicated risk-analysis form for age, smoking, alcohol, cholesterol, and exercise
- Generates a detailed risk report with percentage extraction
- Sends an email alert when risk is high (`risk > 60`)
- Frontend report cleanup removes markdown/citation noise for clean output

## Tech Stack

- Python
- Flask
- TensorFlow / Keras
- Pandas, NumPy, scikit-learn, joblib
- Google Gemini API (`google-genai`)
- HTML + CSS (custom themed frontend)

## Project Structure

```text
ecgproject/
├─ app.py
├─ predict.py
├─ preprocess.py
├─ train_model.py
├─ test.py
├─ gemini_helper.py
├─ templates/
│  ├─ index.html
│  ├─ analysis.html
│  └─ result.html
├─ static/
│  └─ style.css
├─ data/
│  └─ arrhythmia_input.csv
└─ .gitignore
```

## Setup

1. Clone the repository:

```bash
git clone https://github.com/parvrastogi/ai-risk-analyzer.git
cd ai-risk-analyzer
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install flask pandas numpy tensorflow joblib scikit-learn google-genai python-dotenv
```

4. Add environment variables in a `.env` file:

```env
GEMINI_API_KEY=your_gemini_api_key
EMAIL_USER=your_email@gmail.com
EMAIL_PASS=your_app_password
```

5. Ensure model artifacts exist in project root:
- `ecg_model.h5`
- `scaler.pkl`

## Run

```bash
python app.py
```

Open: `http://127.0.0.1:5000`

## App Flow

- `/`  
  Upload ECG CSV and get ECG condition + short advice.

- `/analysis`  
  Fill health profile inputs for broader risk analysis.

- `/analyze` (POST)  
  Generates AI report, extracts risk percentage, and triggers email alert if high risk.

## Important Notes

- This project is for educational and prototype use.
- It is not a replacement for professional medical diagnosis.

## License

Add a license file if you want to make usage terms explicit (e.g., MIT).
