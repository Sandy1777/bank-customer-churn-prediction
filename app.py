from pathlib import Path
import json, joblib, numpy as np, pandas as pd, streamlit as st
ROOT=Path(__file__).parent
st.set_page_config(page_title='Bank Churn Risk Dashboard',page_icon='📊',layout='wide')
@st.cache_resource
def load_model(): return joblib.load(ROOT/'artifacts'/'best_churn_model.joblib')
@st.cache_data
def load_data(): return pd.read_csv(ROOT/'dataset'/'European_Bank.csv')
@st.cache_data
def load_profile(): return json.loads((ROOT/'artifacts'/'dataset_profile.json').read_text())
model=load_model(); data=load_data(); profile=load_profile(); metrics=pd.read_csv(ROOT/'artifacts'/'model_comparison.csv'); imp=pd.read_csv(ROOT/'artifacts'/'permutation_importance.csv')
st.title('Bank Customer Churn — Risk Scoring Dashboard')
st.caption('Portfolio project | Scores are predictive estimates, not certainty or causal explanations.')
a,b,c,d=st.columns(4); a.metric('Customers',f"{profile['rows']:,}"); b.metric('Observed churn',f"{profile['churn_rate']:.1%}"); c.metric('Selected model',profile['best_model']); d.metric('Test records',f"{profile['test_rows']:,}")
t1,t2,t3=st.tabs(['Customer risk calculator','Model performance','Dataset overview'])
with t1:
 st.subheader('Estimate an individual customer’s churn risk')
 q1,q2,q3=st.columns(3)
 with q1:
  credit=st.number_input('Credit score',300,900,650); geography=st.selectbox('Geography',sorted(data.Geography.dropna().unique())); gender=st.selectbox('Gender',sorted(data.Gender.dropna().unique())); age=st.number_input('Age',18,100,40)
 with q2:
  tenure=st.number_input('Tenure',0,20,5); balance=st.number_input('Balance',min_value=0.0,value=75000.0,step=1000.0); products=st.number_input('Number of products',1,10,2); card=st.selectbox('Has credit card',[1,0],format_func=lambda v:'Yes' if v else 'No')
 with q3:
  active=st.selectbox('Active member',[1,0],format_func=lambda v:'Yes' if v else 'No'); salary=st.number_input('Estimated salary',min_value=0.0,value=80000.0,step=1000.0); threshold=st.slider('Review threshold',.05,.95,.50,.05)
 row={'CreditScore':credit,'Geography':geography,'Gender':gender,'Age':age,'Tenure':tenure,'Balance':balance,'NumOfProducts':products,'HasCrCard':card,'IsActiveMember':active,'EstimatedSalary':salary,'BalanceSalaryRatio':balance/(salary+1),'ProductDensity':products/(tenure+1),'EngagementProduct':active*products,'AgeTenureInteraction':age*tenure}
 inp=pd.DataFrame([{f:row.get(f,np.nan) for f in profile['features_used']}]); prob=float(model.predict_proba(inp)[0,1]); band='High' if prob>=.65 else ('Medium' if prob>=.35 else 'Low')
 x,y,z=st.columns(3); x.metric('Estimated churn probability',f'{prob:.1%}'); y.metric('Risk band',band); z.metric('At selected threshold','Review' if prob>=threshold else 'Below threshold'); st.progress(prob)
 st.info('Changing the threshold changes the review flag, not the underlying probability. Validate calibration and operational impact before use.')
with t2:
 st.subheader('Holdout model comparison'); st.dataframe(metrics.style.format({k:'{:.3f}' for k in ['Accuracy','Precision','Recall','F1','ROC_AUC']}),use_container_width=True); st.image(str(ROOT/'assets'/'model_comparison.png'),use_container_width=True); st.image(str(ROOT/'assets'/'roc_curve.png'),use_container_width=True); st.subheader('Permutation importance (not causal)'); st.dataframe(imp.head(15),use_container_width=True); st.image(str(ROOT/'assets'/'feature_importance.png'),use_container_width=True)
with t3:
 st.write({k:v for k,v in profile.items() if k!='features_used'}); st.image(str(ROOT/'assets'/'churn_distribution.png'),use_container_width=True); st.dataframe(data.isna().sum().rename('Missing values').to_frame(),use_container_width=True); st.download_button('Download test predictions',(ROOT/'artifacts'/'test_predictions.csv').read_bytes(),'test_predictions.csv','text/csv')
