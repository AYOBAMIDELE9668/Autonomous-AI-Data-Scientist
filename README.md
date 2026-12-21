# Autonomous-AI-Data-Scientist
An end-to-end AI-powered data science system for automated data analysis, customer churn prediction, machine learning evaluation, model explainability, and AI-assisted analytical reporting.
## Project Overview

Autonomous AI Data Scientist is an intelligent data science application built around the IBM Telco Customer Churn dataset.

The project demonstrates how traditional data science workflows and generative AI work together in a single application.

The system performs data inspection, preprocessing, exploratory data analysis, feature engineering, model training, hyperparameter optimisation, model evaluation, and explainability. It also integrates Google's Gemini API to interpret computed results and communicate analytical findings in natural language.

Users interact with the system through a Gradio web interface. They can submit individual customer records, upload CSV files for batch predictions, and ask questions about the dataset and trained model.

The central design principle is that Python performs the actual statistical computations and machine learning operations. Gemini interprets the resulting evidence rather than inventing analytical findings.

## Project Objectives

- Automate major stages of a data science workflow.
- Perform structured exploratory data analysis.
- Clean and preprocess raw datasets.
- Engineer meaningful predictive features.
- Automatically compare multiple machine learning algorithms.
- Optimise model hyperparameters.
- Evaluate models using appropriate classification metrics.
- Explain model predictions using SHAP.
- Integrate a large language model for analytical interpretation.
- Generate professional PDF reports.
- Provide an interactive interface for individual and batch predictions.

## Key Features

### 1. Automated Data Inspection

The system examines uploaded or supplied datasets and produces information about:

- Dataset dimensions.
- Column names and data types.
- Missing values.
- Duplicate records.
- Numerical statistics.
- Categorical distributions.
- Constant columns.
- High-cardinality features.
- Target variable distribution.

### 2. Exploratory Data Analysis

The project includes visual and statistical exploration of the dataset.

Visualisations include:

- Numerical feature distributions.
- Categorical feature distributions.
- Correlation heatmaps.
- Missing-value visualisations.
- Outlier boxplots.
- Target variable distribution.

These visualisations help identify patterns, data quality issues, and potential relationships between customer characteristics and churn.

### 3. Data Cleaning and Preprocessing

The preprocessing workflow includes:

- Standardising column names.
- Removing duplicate records.
- Converting appropriate numeric columns.
- Handling missing values.
- Separating target and predictor variables.
- Identifying numerical and categorical features.
- Splitting data into training and testing sets.
- Encoding categorical variables.
- Scaling numerical features.

The preprocessing pipeline uses Scikit-learn transformers to maintain consistency between training and prediction.

### 4. Feature Engineering

The project creates additional features to support customer churn prediction.

Engineered features include:

| Feature | Description |
|---|---|
| `estimated_monthly_spend` | Derived from monthly customer charges. |
| `tenure_years` | Customer tenure expressed in years. |
| `average_historical_charge` | Total charges divided by customer tenure. |
| `tenure_group` | Customer tenure grouped into intervals. |

Feature engineering helps the model examine customer characteristics from additional perspectives.

### 5. Feature Selection and Importance Analysis

The project investigates feature relevance using:

- Mutual Information.
- Random Forest feature importance.
- Combined feature rankings.
- SHAP feature importance.

These methods provide different perspectives on how individual features relate to model predictions.

### 6. Automated Machine Learning

The system compares multiple classification algorithms.

Models include:

| Algorithm | Purpose |
|---|---|
| Dummy Classifier | Establishes a baseline. |
| Logistic Regression | Provides a linear classification model. |
| Random Forest | Captures nonlinear relationships using decision trees. |
| Extra Trees | Provides an ensemble of randomized decision trees. |
| XGBoost | Provides gradient-boosted decision trees. |

The models undergo stratified cross-validation.

Evaluation metrics include:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.

The system selects the strongest non-baseline model according to cross-validation F1-score.

### 7. Hyperparameter Optimisation

The project uses `RandomizedSearchCV` to search for improved model configurations.

The optimisation workflow includes:

1. Defining parameter search spaces.
2. Applying stratified cross-validation.
3. Evaluating candidate configurations.
4. Identifying the best parameter combination.
5. Comparing optimised and original cross-validation performance.
6. Selecting the final candidate based on cross-validation results.

The test dataset remains separate from the optimisation process.

### 8. Model Evaluation

The selected model undergoes evaluation on the held-out test dataset.

The evaluation process includes:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Classification report.
- Confusion matrix.
- ROC curve.
- Precision-recall curve.
- Prediction probability analysis.
- Training versus testing performance comparison.

These measurements provide insight into predictive performance and potential overfitting.

### 9. Model Explainability with SHAP

The project integrates SHAP (SHapley Additive exPlanations) to investigate model behaviour.

Explainability features include:

- Global feature importance.
- SHAP summary plots.
- Feature dependence plots.
- Individual customer explanations.
- Local feature contribution analysis.

SHAP helps explain which features influence model predictions and how they contribute to individual customer outcomes.

### 10. Customer Churn Prediction Engine

The project includes reusable prediction functions.

Single-customer prediction accepts customer information and returns:

- Predicted churn class.
- Churn probability.
- Risk classification.
- Decision threshold.

Batch prediction processes multiple customer records and returns a dataframe containing the original input features alongside prediction results.

The risk categories use the following probability thresholds:

| Risk level | Probability |
|---|---|
| Low | Below 0.40 |
| Medium | 0.40 to below 0.70 |
| High | 0.70 and above |

These thresholds are application-level classifications, not independently validated business risk categories.

### 11. Gemini AI Analytical Assistant

The project integrates Google's Gemini API.

Gemini receives verified analytical results generated by Python and explains them in natural language.

The assistant supports questions about:

- Dataset characteristics.
- Model performance.
- Feature importance.
- SHAP explanations.
- Model limitations.
- Potential business recommendations.

The integration follows an evidence-based approach. Gemini receives computed results as context and is instructed not to invent statistics or claim unsupported findings.

### 12. Automated PDF Reporting

The system generates a PDF report containing:

- Project overview.
- Dataset information.
- Model performance metrics.
- Classification results.
- SHAP feature importance.
- Gemini analytical findings.
- Available saved visualisations.

The PDF generator uses ReportLab.

### 13. Interactive Gradio Application

The project includes a Gradio application with three main sections.

**Single Customer Prediction**

Users submit customer information in JSON format and receive a churn prediction.

**Batch Prediction**

Users upload CSV files containing customer records. The application generates predictions and provides a downloadable results file.

**AI Data Science Assistant**

Users ask analytical questions and receive Gemini-generated explanations based on the project's computed results.

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core programming language |
| Google Colab | Development environment |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| SciPy | Statistical operations |
| Statsmodels | Statistical analysis support |
| Scikit-learn | Preprocessing, modelling and evaluation |
| XGBoost | Gradient boosting |
| SHAP | Model explainability |
| Google Gemini API | AI-assisted analytical interpretation |
| Gradio | Interactive web application |
| Joblib | Model persistence |
| ReportLab | PDF report generation |

## Dataset

**Dataset:** IBM Telco Customer Churn

**Source:** [IBM Telco Customer Churn Dataset](https://github.com/IBM/telco-customer-churn-on-icp4d)

The dataset contains approximately 7,043 customer records and 21 original columns.

It describes customer demographics, subscribed services, account information, billing details, tenure, and churn status.

**Target variable:** `Churn`

The target indicates whether a customer discontinued the telecommunications service.

### Important Dataset Features

| Feature | Description |
|---|---|
| Gender | Customer gender |
| SeniorCitizen | Indicates senior citizen status |
| Partner | Whether the customer has a partner |
| Dependents | Whether the customer has dependents |
| Tenure | Number of months the customer has subscribed |
| InternetService | Type of internet service |
| Contract | Customer contract type |
| MonthlyCharges | Monthly service charges |
| TotalCharges | Total accumulated charges |
| Churn | Customer churn status |

The original customer identifier is excluded from model training because it does not represent a meaningful customer behaviour feature.

## Project Architecture

The system follows a modular analytical workflow.

```text
                    RAW DATASET
                         |
                         v
                 DATA INSPECTION
                         |
                         v
               EXPLORATORY ANALYSIS
                         |
                         v
                 DATA CLEANING
                         |
                         v
               FEATURE ENGINEERING
                         |
                         v
                FEATURE ANALYSIS
                         |
                         v
                MODEL TRAINING
                         |
                         v
              CROSS-VALIDATION
                         |
                         v
              HYPERPARAMETER TUNING
                         |
                         v
                 MODEL EVALUATION
                         |
                         v
                SHAP EXPLAINABILITY
                         |
              +----------+----------+
              |          |          |
              v          v          v
          PREDICTION   GEMINI     PDF REPORT
           ENGINE    ASSISTANT    GENERATOR
              |          |          |
              +----------+----------+
                         |
                         v
                 GRADIO APPLICATION
```

## Repository Structure

The following structure describes the intended organisation of the project files.

```text
Autonomous-AI-Data-Scientist/
│
├── Autonomous_AI_Data_Scientist.ipynb
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── models/
│   ├── best_classification_model.joblib
│   └── final_churn_model.joblib
│
├── reports/
│   ├── model_evaluation.json
│   ├── final_evaluation.json
│   ├── tuning_results.csv
│   ├── shap_feature_importance.csv
│   ├── customer_explanation.csv
│   ├── gemini_analysis_results.json
│   ├── sample_customer_predictions.csv
│   └── Autonomous_AI_Data_Scientist_Report.pdf
│
├── figures/
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── shap_feature_importance.png
│
├── README.md
└── requirements.txt
```

This is a proposed repository structure. Include only files generated or maintained in the actual GitHub repository.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/AYOBAMIDELE9668/Autonomous-AI-Data-Scientist.git

cd Autonomous-AI-Data-Scientist
```

Replace the repository URL if your GitHub repository uses a different name.

### 2. Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scipy statsmodels scikit-learn xgboost shap gradio reportlab joblib google-genai requests
```

### 3. Open the Notebook

Open `Autonomous_AI_Data_Scientist.ipynb` in Google Colab.

### 4. Configure the Gemini API

Obtain an API key from [Google AI Studio](https://aistudio.google.com/).

The notebook requests the API key through a secure input prompt.

Do not hardcode your API key or upload it to GitHub.

### 5. Run the Notebook

Execute the notebook cells sequentially, beginning with package installation and ending with the Gradio application.

The project downloads the IBM Telco Customer Churn dataset during execution.

## Running the Application

After executing the notebook and preparing the model, launch the Gradio application.

```python
app.launch(
    share=True,
    debug=True
)
```

Gradio generates a temporary public URL for accessing the application.

The application runs within the active Google Colab session. The temporary link stops working when the runtime or application process ends.

## Example Prediction Output

A single-customer prediction returns a result similar to this structure:

```json
{
    "prediction": "Yes",
    "churn_probability": 0.8231,
    "risk_level": "High",
    "decision_threshold": 0.5
}
```

The values above illustrate the output format. They are not measured results from the trained model.

## Model Evaluation Strategy

The project separates training and testing data to support a more reliable evaluation process.

The training dataset supports:

- Preprocessing.
- Feature engineering.
- Feature analysis.
- Cross-validation.
- Model selection.
- Hyperparameter optimisation.

The held-out test dataset supports final performance evaluation.

The project uses F1-score as its primary model selection metric because churn prediction involves balancing precision and recall.

ROC-AUC provides an additional measure of the model's ability to distinguish between churn and non-churn customers across classification thresholds.

## Security and Responsible Use

- Gemini API credentials should remain private.
- Customer identifiers should not be included in model training.
- Sensitive customer information should not be sent to external AI services without appropriate authorisation and privacy controls.
- Prediction probabilities should not be interpreted as guaranteed outcomes.
- SHAP explanations describe model behaviour, not proof of causation.
- Business decisions should consider additional operational and customer context.
- The model should undergo further validation before production use.

## Current Project Status

The notebook workflow covers:

- Data inspection and exploratory analysis.
- Data cleaning and preprocessing.
- Feature engineering and feature analysis.
- Automated model comparison.
- Hyperparameter optimisation.
- Model evaluation.
- SHAP explainability.
- Single and batch prediction functions.
- Gemini analytical assistance.
- PDF report generation.
- Gradio application development.

The notebook is developed in Google Colab. The Gradio application uses a temporary share link rather than permanent production hosting.

## Limitations

1. The project uses one telecommunications churn dataset.
2. Model performance depends on the dataset and its underlying patterns.
3. The risk thresholds are configurable and require business validation.
4. Gemini's explanations depend on the analytical context supplied to it.
5. The application has not been established as a production deployment.
6. Predictions do not establish why an individual customer will leave.
7. Additional testing is required for datasets with different schemas and distributions.

## Future Improvements

Potential extensions include:

- Support for multiple dataset formats.
- Automated task detection for regression and classification.
- Automated model selection across a wider range of algorithms.
- More advanced statistical hypothesis testing.
- Automated data quality scoring.
- Natural-language dataset querying.
- More detailed model monitoring.
- Model drift detection.
- Explainability for additional model types.
- Persistent application hosting.
- User authentication and access control.
- Exportable analytical reports in additional formats.

## What This Project Demonstrates

This project brings together several areas of applied data science and artificial intelligence:

- Exploratory data analysis.
- Statistical computing.
- Data preprocessing.
- Feature engineering.
- Supervised machine learning.
- Ensemble learning.
- Hyperparameter optimisation.
- Model evaluation.
- Explainable AI.
- Generative AI integration.
- Automated reporting.
- Interactive application development.

It demonstrates an approach to building an AI-assisted data science workflow where analytical computations, machine learning predictions, model explanations, and natural-language interpretation work together.

## Author

Anyasi Ayobamidele Peace**

Data Scientist | Machine Learning Engineer | AI Engineer

GitHub: [AYOBAMIDELE9668](https://github.com/AYOBAMIDELE9668)

Substack: [@anyasibamidele](https://substack.com/@anyasibamidele)

---

If you find this project useful, feel free to explore the repository and share your feedback.
