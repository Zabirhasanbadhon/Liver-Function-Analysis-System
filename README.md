<div align="center">

# 🩺 Liver Function Analysis System

**Liver Function Analysis System** is a Python-based desktop application that uses Machine Learning to estimate the likelihood of liver disease based on patient demographic information and liver function test measurements.

Built with **Python, Tkinter, Scikit-learn, Pandas, NumPy, and Pillow**, the application provides a user-friendly medical dashboard, an interactive prediction form, and model performance comparisons.

The system compares three machine learning algorithms — Random Forest, Logistic Regression, and Support Vector Machine (SVM) — and uses the selected trained model to generate predictions.

</div>

---

## ✨ Features

- 🖥️ **Modern Tkinter GUI** – Clean, user-friendly desktop interface.
- 🩺 **Patient Information** – Enter age, gender, and liver function test values.
- 🤖 **Machine Learning Prediction** – Uses a trained Random Forest model.
- 📊 **Model Comparison** – Compares Random Forest, Logistic Regression, and SVM.
- 📈 **Performance Dashboard** – Displays accuracy, precision, recall, F1-score, and ROC AUC.
- 🧹 **Input Validation** – Checks missing, invalid, and negative numeric values.
- 🖼️ **Pillow Integration** – Supports custom logos and image assets.
- 💾 **Saved Model** – Loads the trained model without retraining every time.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.14 | Main programming language |
| Tkinter | Desktop GUI |
| Pillow | Image processing |
| Pandas | Dataset handling |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Joblib | Model serialization |

## 🧠 Machine Learning Algorithms

The project compares three classification algorithms:

1. Random Forest Classifier
2. Logistic Regression
3. Support Vector Machine (SVM)

**Selected Model: Random Forest**

### Model Performance

Results from the current 80/20 train-test split:

| Metric | Random Forest |
|---|---:|
| Accuracy | 73.5% |
| Precision | 78.9% |
| Recall | 85.5% |
| F1 Score | 82.1% |
| ROC AUC | 0.780 |

These are preliminary results from a small, imbalanced dataset and are not evidence of clinical performance.

## 📂 Project Structure

```text
Liver Function Analysis System/
│
├── dataset/
│   └── liver_dataset.csv
│
├── models/
│   ├── livercare_model.pkl
│   └── model_metadata.json
│
├── reports/
│   └── model_comparison.csv
│
├── assets/
│   └── logo.png
│
├── train_model.py
├── app.py
├── requirements.txt
└── README.md
```

## 📋 Input Features

The prediction system uses these 10 features:

- Age
- Gender
- Total Bilirubin (TB)
- Direct Bilirubin (DB)
- Alkaline Phosphotase (Alkphos)
- SGPT / ALT
- SGOT / AST
- Total Proteins (TP)
- Albumin (ALB)
- Albumin / Globulin Ratio (A/G Ratio)

## 🖥️ Application Modules

1. **Dashboard:** Displays model information and project overview.
2. **Prediction:** Accepts patient information and generates a model classification.
3. **Model Performance:** Displays evaluation metrics for the trained models.
4. **About System:** Provides project details and limitations.

## ⚠️ Medical Disclaimer

LiverCare AI is an educational machine-learning project, not a clinically validated medical device.

Its predictions must not be interpreted as a medical diagnosis or used for screening, treatment, or healthcare decisions. The dataset is relatively small and geographically limited. Always consult a qualified healthcare professional for medical interpretation.

---

## 👨‍💻 Developer

<p align="center">
  <b>Zabir Hasan</b>
  <br />
  Python Developer | Machine Learning Enthusiast
  <br />
  🌐 <a href="https://www.zabirhasan.com">www.zabirhasan.com</a>
</p>

