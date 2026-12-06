import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

s = pd.read_csv("data/clean/subscribers.csv")
r = pd.read_csv("data/clean/recharges.csv")

r["recharge_date"] = pd.to_datetime(r["recharge_date"])
snapshot = pd.Timestamp("2026-03-31")

r = r[r["recharge_date"] <= snapshot]

success = r[r["status"] == "success"]
failed = r[r["status"] == "failed"]

s["n_success_6m"] = s["subscriber_id"].map(
    success.groupby("subscriber_id").size()
).fillna(0).astype(int)

s["n_failed_6m"] = s["subscriber_id"].map(
    failed.groupby("subscriber_id").size()
).fillna(0).astype(int)

last_success = s["subscriber_id"].map(
    success.groupby("subscriber_id")["recharge_date"].max()
)

s["recency_days"] = (snapshot - last_success).dt.days

numeric = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

X = s[numeric + categorical]
y = s["churned"]

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.25,
    stratify=y_temp,
    random_state=42
)

preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),

    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)
])

print("Training:", len(X_train), y_train.sum())
print("Validation:", len(X_val), y_val.sum())
print("Testing:", len(X_test), y_test.sum())
print("Missing recency:", s["recency_days"].isna().sum())
print("Churn rate:", round(y.mean() * 100, 2))

from pathlib import Path
import json, joblib
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
out = Path('outputs'); out.mkdir(exist_ok=True)
cv = StratifiedKFold(3, shuffle=True, random_state=42)
models = [('Logistic Regression', LogisticRegression(max_iter=2000, random_state=42), {'classifier__C':[0.1,1,10]}), ('Random Forest', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=2), {'classifier__max_depth':[5,10,None], 'classifier__min_samples_leaf':[2,5]})]
rows=[]; fitted={}; cv_results=[]
def metrics(y, p, threshold):
    pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),roc_auc=roc_auc_score(y,p),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),cost=int(1200*fn+300*fp))
for name, estimator, grid in models:
    search=GridSearchCV(Pipeline([('preprocessor',clone(preprocessor)),('classifier',estimator)]), grid, scoring='roc_auc',cv=cv,n_jobs=1)
    search.fit(X_train,y_train); fitted[name]=search.best_estimator_
    cv_results.append({'model':name,'params':search.best_params_,'cv_auc':search.best_score_})
    p=search.predict_proba(X_val)[:,1]
    for t in np.round(np.arange(.1,.91,.05),2): rows.append(dict(model=name,threshold=float(t),**metrics(y_val,p,t)))
table=pd.DataFrame(rows); table.to_csv(out/'threshold_sweep.csv',index=False)
valid=table[(table.recall>=.55)&(table.f1>=.50)]
best=(valid if len(valid) else table).sort_values(['cost','f1'],ascending=[True,False]).iloc[0]
name=best['model']; t=float(best.threshold); final=fitted[name]; p=final.predict_proba(X_test)[:,1]
test=metrics(y_test,p,t); report={'selected_model':name,'threshold':t,'cv':cv_results,'validation':best.to_dict(),'test':test,'test_gate_pass':bool(test['recall']>=.55 and test['f1']>=.50 and test['cost']<=74160),'split_sizes':[len(X_train),len(X_val),len(X_test)],'excluded_leakage':['closure_request_logged','next_cycle_recharge_inr']}
(out/'model_metrics.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2))
joblib.dump({'model':final,'threshold':t,'features':numeric+categorical},out/'churn_model.joblib')
def scores(indices, probs):
    return pd.DataFrame({'subscriber_id':s.loc[indices,'subscriber_id'].values,'churn_probability':probs,'risk_band':np.where(probs>=t,'High',np.where(probs>=t/2,'Medium','Low')),'predicted_churn':(probs>=t).astype(int),'actual_churn':y.loc[indices].values,'tenure_months':s.loc[indices,'tenure_months'].values,'failed_recharges_6m':s.loc[indices,'n_failed_6m'].values})
scores(X_test.index,p).to_csv(out/'test_scores.csv',index=False)
scores(X.index,final.predict_proba(X)[:,1]).drop(columns='actual_churn').to_csv(out/'subscriber_scores.csv',index=False)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
segcols=['tenure_months','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','add_on_count']
z=StandardScaler().fit_transform(s[segcols]); options=[]; clusters={}
for k in range(2,7):
    lab=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(z); clusters[k]=lab; options.append({'k':k,'silhouette':silhouette_score(z,lab)})
pd.DataFrame(options).to_csv(out/'segmentation_selection.csv',index=False)
k=max(options,key=lambda x:x['silhouette'])['k']; s['segment']=clusters[k]
s[['subscriber_id','segment']].to_csv(out/'subscriber_segments.csv',index=False)
s.groupby('segment').agg(size=('subscriber_id','size'),churn_rate=('churned','mean'),**{c:(c,'mean') for c in segcols}).to_csv(out/'segment_profiles.csv')
