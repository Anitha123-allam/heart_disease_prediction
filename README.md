# ❤️ HeartCare AI – Heart Disease Risk Prediction

## 📌 Project Overview

**HeartCare AI** is a Machine Learning-based web application that predicts the risk of heart disease using patient medical information.

The application collects details such as age, blood pressure, cholesterol, maximum heart rate, chest pain type, and ECG results. A trained Logistic Regression model analyzes these inputs and provides an estimated heart disease risk score.

The project is developed using Python, Scikit-learn, Pandas, and Streamlit.

## 🎯 Project Objectives

- Predict the likelihood of heart disease using machine learning.
- Analyze important medical features associated with heart disease.
- Improve prediction performance through data preprocessing and feature engineering.
- Provide an easy-to-use web interface for risk screening.
- Display model evaluation metrics and factors influencing predictions.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Algorithm | Logistic Regression |
| Feature Scaling | StandardScaler |
| Hyperparameter Tuning | GridSearchCV |
| Model Evaluation | Accuracy, Precision, Recall, F1-score, ROC-AUC |
| Web Application | Streamlit |
| Model Saving | Joblib |

## 📊 Dataset Information

- **Dataset:** Heart Disease UCI Dataset
- **Original Records:** 303
- **Records After Removing Duplicates:** 302
- **Original Medical Features:** 13
- **Final Model Features:** 23
- **Target Variable:** `target`

Target variable:
- `0` – No Heart Disease
- `1` – Heart Disease

### Important Dataset Features

| Feature | Description |
|---|---|
| age | Patient's age |
| sex | Patient's sex |
| cp | Chest pain type |
| trestbps | Resting blood pressure |
| chol | Serum cholesterol |
| fbs | Fasting blood sugar |
| restecg | Resting ECG results |
| thalach | Maximum heart rate achieved |
| exang | Exercise-induced angina |
| oldpeak | ST depression |
| slope | Slope of peak exercise ST segment |
| ca | Number of major vessels |
| thal | Thalassemia |

## ⚙️ Project Workflow

1. **Data Collection:** Loaded the Heart Disease dataset.
2. **Data Cleaning:** Removed duplicate records and corrected invalid categorical values.
3. **Outlier Handling:** Applied the IQR method to cap extreme values in selected numerical columns.
4. **Feature Engineering:** Created additional features to improve the model's ability to identify patterns.
5. **Feature Encoding:** Applied one-hot encoding to categorical variables.
6. **Feature Scaling:** Used StandardScaler to standardize numerical feature values.
7. **Model Training:** Trained a Logistic Regression model.
8. **Hyperparameter Tuning:** Used GridSearchCV to identify the best regularization parameter.
9. **Model Evaluation:** Evaluated performance using repeated cross-validation and test data.
10. **Deployment:** Integrated the trained model into a Streamlit web application.

## 🧠 Feature Engineering

Created five additional features during preprocessing:

1. **hr_reserve:** Calculates estimated heart rate reserve.
2. **chol_age_ratio:** Cholesterol divided by patient age.
3. **cp0:** Indicates the absence of the encoded chest pain categories.
4. **exang_oldpeak:** Combines exercise-induced angina and ST depression.
5. **ca_any:** Indicates whether any major vessel is affected.

Categorical features were also converted into numerical columns using one-hot encoding.

The final dataset contains 23 model features.

## 🤖 Machine Learning Algorithm

### Logistic Regression

Logistic Regression is a supervised classification algorithm used to predict the probability of a binary outcome.

In this project, it predicts whether a patient is likely to have heart disease or not.

**Why Logistic Regression?**

- Suitable for binary classification.
- Provides probability estimates.
- Supports feature interpretation through model coefficients.
- Works well with standardized numerical features.
- Regularization helps control overfitting.

### Hyperparameter Tuning

GridSearchCV was used to tune the `C` parameter of Logistic Regression.

**Best C value: 0.1**

### Cross-Validation

Used Repeated Stratified 5-Fold Cross-Validation with 10 repeats.

This performs 50 validation runs and provides a more stable estimate of model performance.

## 📈 Model Performance

The final model achieved the following results:

| Evaluation Metric | Score |
|---|---:|
| Repeated CV Accuracy | 85.87% |
| Test Accuracy | 85.25% |
| Precision | 81.58% |
| Recall | 93.94% |
| F1-Score | 87.32% |
| ROC-AUC | 0.9069 |

### Confusion Matrix

| | Predicted: No Disease | Predicted: Disease |
|---|---:|---:|
| Actual: No Disease | 21 | 7 |
| Actual: Disease | 2 | 31 |

**Key Observation:** The model achieved 93.94% recall on the test set, identifying 31 out of 33 patients in the heart disease class.

## 🌐 Streamlit Web Application

The project includes an interactive website called **HeartCare AI** with four sections:
### LINK :https://heartdiseaseprediction-gxygrtvtjg9ysecxwjsrfe.streamlit.app/

### 1. Home
- Project introduction.
- Model performance highlights.
- Explanation of the prediction workflow.

### 2. Risk Check
- Enter patient medical details.
- Generate an estimated heart disease risk score.
- Display Low, Moderate, or High risk categories.
- Show factors that increase or decrease the model's risk score.

### 3. Model Performance
- Display accuracy, precision, recall, F1-score, and ROC-AUC.
- Show confusion matrix.
- Compare earlier and improved model performance.
- Visualize feature importance using model coefficients.

### 4. About
- Dataset information.
- Model details.
- Project limitations.
- Medical disclaimer.

## 📂 Project Structure

```text
HeartCare-AI/
│
├── Heart_Disease_Prediction_Improved.ipynb
├── app.py
├── heart.csv
├── heart_model.pkl
├── feature_columns.pkl
├── metrics.json
│
└── README.md
```

**Note:** The `.pkl` and JSON files are generated by running the Jupyter Notebook.

## 🚀 How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/HeartCare-AI.git
```

### Step 2: Open the Project Folder

```bash
cd HeartCare-AI
```

### Step 3: Install Required Libraries

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit joblib
```

### Step 4: Run the Jupyter Notebook

Run all cells in:

```text
Heart_Disease_Prediction_Improved.ipynb
```

This generates:

- heart_model.pkl
- feature_columns.pkl
- metrics.json

### Step 5: Start the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

## ⚠️ Limitations

- The dataset contains only 302 patient records after cleaning.
- The dataset represents a limited patient population.
- Model performance may vary across different populations.
- Some medical inputs require hospital-based tests.
- The model provides an estimated risk score and not a confirmed diagnosis.

## 🔮 Future Improvements

- Integrate a larger and more diverse medical dataset.
- Explore additional machine learning algorithms.
- Improve model generalization using external validation.
- Deploy the application on a cloud platform.
- Improve user experience and accessibility.

## 👩‍💻 Author

**Anitha Allam**

B.Tech Graduate | Machine Learning & Data Analytics Enthusiast

## 📌 Disclaimer

This project is developed for educational and research purposes only. The predictions are not medical diagnoses and should not replace professional medical advice. Always consult a qualified healthcare professional for medical evaluation.

---

⭐ If you find this project useful, consider giving this repository a star!
