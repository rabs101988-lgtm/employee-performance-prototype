"""Reproduce the final thesis SVM experiment; export only if results match."""
import argparse, hashlib, json
from pathlib import Path
import joblib
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, average_precision_score
FEATURES = ['TotalWorkingYears','YearsAtCompany','YearsInCurrentRole','YearsSinceLastPromotion','YearsWithCurrManager']
def main():
    p=argparse.ArgumentParser(); p.add_argument('csv', type=Path); p.add_argument('--output',type=Path,default=Path('models/svm_pipeline.joblib')); args=p.parse_args()
    if sklearn.__version__ != '1.8.0': raise SystemExit('Install scikit-learn==1.8.0 before training.')
    df=pd.read_csv(args.csv)
    if df.shape != (1470,35) or df.PerformanceRating.value_counts().to_dict() != {3:1244,4:226}: raise ValueError('Dataset does not match thesis dimensions/class counts.')
    X=df[FEATURES].apply(pd.to_numeric,errors='raise'); y=df.PerformanceRating.map({3:0,4:1})
    if X.isna().any().any(): raise ValueError('Unexpected missing predictor values.')
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    assert ytr.value_counts().to_dict()=={0:995,1:181} and yte.value_counts().to_dict()=={0:249,1:45}
    pipeline=Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler()),('classifier',SVC(class_weight='balanced',random_state=42,probability=True))])
    search=GridSearchCV(pipeline,{'classifier__C':[.1,1,10,100],'classifier__gamma':['scale','auto'],'classifier__kernel':['rbf','linear']},scoring='f1_macro',cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42),refit=True,n_jobs=2)
    search.fit(Xtr,ytr); model=search.best_estimator_; pred=model.predict(Xte)
    report={'dataset_sha256':hashlib.sha256(args.csv.read_bytes()).hexdigest(),'sklearn':sklearn.__version__,'best_params':search.best_params_,'cv_macro_f1':round(search.best_score_,4),'test_macro_f1':round(f1_score(yte,pred,average='macro'),4),'accuracy':round(accuracy_score(yte,pred),4),'confusion_matrix':confusion_matrix(yte,pred,labels=[0,1]).tolist(),'average_precision':round(average_precision_score(yte,model.predict_proba(Xte)[:,1]),4)}
    print(json.dumps(report,indent=2)); Path('svm_reproduction_report.json').write_text(json.dumps(report,indent=2))
    expected={'cv_macro_f1':.5108,'test_macro_f1':.5093,'accuracy':.6565,'confusion_matrix':[[177,72],[29,16]],'average_precision':.1494}
    if any(report[k]!=v for k,v in expected.items()) or search.best_params_['classifier__C']!=10 or search.best_params_['classifier__kernel']!='linear': raise SystemExit('Results differ from thesis. No model exported. Compare original notebook, CSV fingerprint and split indices.')
    args.output.parent.mkdir(parents=True,exist_ok=True); joblib.dump(model,args.output); print('Saved',args.output)
if __name__=='__main__': main()
