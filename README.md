# Employee Performance Classification System

## Research title
Development and Evaluation of Machine Learning Models for Employee Performance Classification Using a Publicly Available Dataset

**Researcher:** Rabiu Shehu — A00025816  
**Programme:** MSc Data Science and Analytics  
**University:** American University of Nigeria  
**Supervisor:** Dr. Gabriel Terna Ayem  
**Year:** 2026

## Overview
This research prototype is intended to demonstrate the classification of recorded employee performance ratings using five employment-history variables. It is a supplementary academic demonstration requested following the thesis examination, not an operational employee appraisal system or an evaluated component of the original thesis.

## Dataset
The research uses the publicly available fictional IBM HR Analytics Employee Attrition & Performance dataset, containing 1,470 records and 35 original variables. Excellent accounts for 1,244 records (84.63%) and Outstanding for 226 (15.37%). The data do not represent a verified workforce.

## Input variables
| Variable | Description |
|---|---|
| TotalWorkingYears | Total years of working experience |
| YearsAtCompany | Years employed at the current company |
| YearsInCurrentRole | Years spent in the current job role |
| YearsSinceLastPromotion | Years since the last promotion |
| YearsWithCurrManager | Years working with the current manager |

Only these five numerical predictors are used. PercentSalaryHike is excluded because it perfectly separates the recorded rating categories in this dataset (target leakage). No other predictors are used.

## Classification output
- Excellent: original rating 3, encoded as 0.
- Outstanding: original rating 4, encoded as 1.

A classified category represents an experimental model output, not an assessment of actual employee performance.

## Methodology
- Stratified 80/20 training and test split (random_state=42): 1,176 training records and 294 test records.
- Median imputation within model pipelines.
- Standardisation for Logistic Regression and SVM only.
- Balanced class weights for all four classifiers; no SMOTE.
- GridSearchCV with stratified five-fold cross-validation on training data only, using Macro F1 for model selection.
- Held-out evaluation using accuracy, Macro F1, precision, recall, weighted F1, confusion matrices and average precision.
- Comparison with majority-class and simulated random-classification references.

## Research results
| Model | CV Macro F1 | Test Macro F1 | Test accuracy | Average precision |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.4881 | 0.4894 | 59.86% | 0.1890 |
| Decision Tree | 0.4730 | 0.4556 | 67.35% | 0.1407 |
| Random Forest | 0.5027 | 0.4615 | 74.15% | 0.1347 |
| Support Vector Machine | 0.5108 | 0.5093 | 65.65% | 0.1494 |
| Majority-class baseline | — | 0.4586 | 84.69% | — |
| Random-label reference (mean) | — | 0.4998 | — | — |

SVM was selected because it achieved the highest mean cross-validation Macro F1. It identified 16 of 45 Outstanding test records and incorrectly classified 72 Excellent records as Outstanding. Its average precision (0.1494) was below the test positive-class prevalence (0.1531). The results do not provide convincing evidence of classification beyond chance.

## Intended prototype workflow
1. Enter the five employment-history values in years using fictional examples.
2. Validate that entries are non-negative and logically consistent.
3. Submit the values to the fitted five-input SVM preprocessing and classification pipeline.
4. Display the classified category and a warning about the limitations of the result.

## Technology and repository
The existing repository uses a Streamlit application (`app.py`), a dependency file (`requirements.txt`) and a `models/` directory. The updated implementation should use Python, Streamlit, pandas, scikit-learn and the saved fitted pipeline (with compatible dependencies).

## Running locally
After updating the application and replacing its model with the verified five-input SVM pipeline, run from the repository directory:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations and responsible use
- The dataset is fictional and contains only two observed rating categories.
- The five predictors show limited classification ability under the research protocol.
- Results are limited to the dataset, selected predictors and evaluation procedure.
- The prototype must not be used for hiring, promotion, dismissal, salary decisions or actual employee appraisal.
- Fairness diagnostics and SHAP analysis are outside the scope of the final thesis.

## Implementation status
This README documents the revised research and intended prototype specification. The existing application and saved model must be updated and tested against the final thesis experiment before the revised prototype can be described as functional. The original thesis did not build or evaluate a software prototype; this supplementary demonstration is a post-examination addition.

## Reference
Shehu, R. (2026). *Development and evaluation of machine learning models for employee performance classification using a publicly available dataset* [Master's thesis, American University of Nigeria]. Chapters 3–6.

### Supplementary reproduction (December 2026)
The prototype model was retrained using scikit-learn 1.8.0, rather than the thesis environment (1.6.1). All reported SVM checks matched to four decimals when average precision was calculated using the Outstanding probability from SVC(probability=True, random_state=42). Decision-function scores instead give AP 0.1791. The original notebook is needed to confirm its scoring implementation. Classification uses the SVC class output, not a probability threshold. See svm_reproduction_report.json. The model is a supplementary reconstruction, not the original serialized thesis model.
