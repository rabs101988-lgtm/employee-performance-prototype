"""Supplementary academic demonstration of recorded rating classification."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

st.set_page_config(page_title='Employee Performance Classification System', page_icon='📊', layout='wide')
FEATURES = ['TotalWorkingYears', 'YearsAtCompany', 'YearsInCurrentRole', 'YearsSinceLastPromotion', 'YearsWithCurrManager']
MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'svm_pipeline.joblib'
RESULTS = pd.DataFrame([
    ['Logistic Regression', .4881, .4894, .5986, .1890],
    ['Decision Tree', .4730, .4556, .6735, .1407],
    ['Random Forest', .5027, .4615, .7415, .1347],
    ['Support Vector Machine', .5108, .5093, .6565, .1494],
], columns=['Model', 'CV Macro F1', 'Test Macro F1', 'Accuracy', 'Average precision'])

@st.cache_resource
def load_model(path, modified):
    # Only load trusted, locally supplied artifacts from the final experiment.
    model = joblib.load(path)
    if not isinstance(model, Pipeline) or not isinstance(model.steps[-1][1], SVC):
        raise ValueError('Expected a fitted SVM pipeline.')
    if list(getattr(model, 'feature_names_in_', [])) != FEATURES:
        raise ValueError('Model feature names or order do not match the final thesis.')
    if list(getattr(model, 'classes_', [])) != [0, 1]:
        raise ValueError('Expected encoded classes 0 and 1.')
    return model

st.title('Employee Performance Classification System')
st.caption('Development and Evaluation of Machine Learning Models for Employee Performance Classification Using a Publicly Available Dataset')
st.info('Supplementary academic prototype • Fictional IBM HR Analytics dataset • Not for actual employee appraisal or employment decisions.')
with st.sidebar:
    st.header('Research information')
    st.write('Rabiu Shehu — A00025816')
    st.write('MSc Data Science and Analytics | 2026')
    st.write('Selected model: Support Vector Machine (SVM)')
    st.caption('Five numerical employment-history predictors; no salary-hike input.')
    st.caption('The original thesis did not evaluate a software prototype.')

classify, results, methodology = st.tabs(['Classification demo', 'Research results', 'Methodology and limitations'])
with classify:
    st.subheader('Enter a fictional employment history')
    st.caption('All values are whole years. Do not enter personal or identifiable employee information.')
    with st.form('classification'):
        a,b = st.columns(2)
        with a:
            total = st.number_input('Total working years', min_value=0, max_value=40, value=10, step=1)
            company = st.number_input('Years at company', min_value=0, max_value=40, value=5, step=1)
            role = st.number_input('Years in current role', min_value=0, max_value=18, value=3, step=1)
        with b:
            promotion = st.number_input('Years since last promotion', min_value=0, max_value=15, value=2, step=1)
            manager = st.number_input('Years with current manager', min_value=0, max_value=17, value=3, step=1)
        submitted = st.form_submit_button('Classify recorded rating', type='primary')
    if not MODEL_PATH.is_file():
        st.warning('Classification is unavailable until the verified final five-input SVM pipeline is installed at models/svm_pipeline.joblib. Research results remain available.')
    if submitted:
        if company > total or max(role, promotion, manager) > company:
            st.error('Check the employment history: company tenure cannot exceed total experience, and role, promotion and manager tenure cannot exceed company tenure.')
        elif MODEL_PATH.is_file():
            try:
                model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
                row = pd.DataFrame([[total, company, role, promotion, manager]], columns=FEATURES)
                label = model.predict(row)[0]
                st.subheader('Experimental classified category: ' + {0:'Excellent', 1:'Outstanding'}[label])
                st.warning('This output is not a reliable assessment of actual performance. The research did not establish convincing discrimination beyond chance.')
            except Exception as exc:
                st.error(f'Classification unavailable: {exc}')
with results:
    st.subheader('Reported thesis results')
    st.caption('Fixed results from the final thesis, not live evaluation of the installed model.')
    cols = st.columns(4)
    for col, name, value in zip(cols, ['SVM CV Macro F1','SVM test Macro F1','SVM accuracy','Outstanding recall'], ['0.5108','0.5093','65.65%','35.56%']):
        col.metric(name,value)
    st.dataframe(RESULTS.style.format({c:'{:.4f}' for c in RESULTS.columns[1:]}), hide_index=True, use_container_width=True)
    comparison = RESULTS.set_index('Model')['Test Macro F1'].to_dict()
    comparison.update({'Majority-class baseline': .4586, 'Random-label mean': .4998})
    st.bar_chart(pd.DataFrame.from_dict(comparison, orient='index', columns=['Macro F1']))
    st.subheader('SVM confusion matrix — 294 held-out records')
    st.dataframe(pd.DataFrame([[177,72],[29,16]], index=['Actual Excellent','Actual Outstanding'], columns=['Classified Excellent','Classified Outstanding']), use_container_width=True)
    st.write('SVM correctly classified 16 of 45 Outstanding records and incorrectly classified 72 Excellent records as Outstanding.')
    st.bar_chart(pd.DataFrame({'Actual Excellent':[177,72], 'Actual Outstanding':[29,16]}, index=['Classified Excellent','Classified Outstanding']))
    st.write('Majority-class accuracy: 84.69%. Random-label mean Macro F1: 0.4998. SVM average precision: 0.1494, below test Outstanding prevalence of 0.1531.')
    st.warning('The findings do not provide convincing evidence of useful classification beyond chance.')
with methodology:
    st.subheader('Dataset and experimental design')
    st.write('Public fictional IBM HR Analytics Employee Attrition & Performance dataset: 1,470 records, 35 original variables. Excellent (0): 1,244; Outstanding (1): 226.')
    st.bar_chart(pd.DataFrame({'Records':[1244,226]}, index=['Excellent','Outstanding']))
    st.markdown('''- Five numerical employment-history predictors only.
- PercentSalaryHike excluded because it perfectly separates the recorded classes.
- Stratified 80/20 split: 1,176 training and 294 test records; random state 42.
- Median imputation; standardisation for LR and SVM only.
- Balanced class weights; no SMOTE.
- Five-fold stratified cross-validation and GridSearchCV on training data only; Macro F1 for selection.
- SVM selected by highest mean CV Macro F1.''')
    st.subheader('Limitations')
    st.write('Fictional data, two observed rating categories, class imbalance, restricted predictors and a single held-out split limit interpretation. No real-world validation, fairness diagnostics or causal conclusions are established. This prototype demonstrates the workflow only.')
    st.caption('Source: Shehu (2026), final MSc thesis, Chapters 3–6.')
