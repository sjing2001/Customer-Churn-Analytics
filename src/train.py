"""Group-aware train / select / evaluate and browser-portable model export."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, confusion_matrix, brier_score_loss)
from sklearn.inspection import permutation_importance
import sklearn
from data import ROOT, FEATURES, LABELS, load_data, profile_groups
SEED=42
OUT=ROOT/"outputs"

def rounded(v): return round(float(v), 7)
def tree_export(tree):
    t=tree.tree_
    values=np.asarray(t.value)[:,0,:]
    probs=values[:,1]/np.maximum(1e-30,values.sum(axis=1))
    return {"left":t.children_left.tolist(),"right":t.children_right.tolist(),
            "feature":t.feature.tolist(),"threshold":t.threshold.tolist(),"prob":probs.tolist()}
def portable(model):
    if isinstance(model,RandomForestClassifier):
        return {"type":"forest","trees":[tree_export(t) for t in model.estimators_]}
    if isinstance(model,DecisionTreeClassifier):
        return {"type":"forest","trees":[tree_export(model)]}
    scaler, lr=model.steps[0][1],model.steps[1][1]
    return {"type":"logistic","mean":scaler.mean_.tolist(),"scale":scaler.scale_.tolist(),
            "coef":lr.coef_[0].tolist(),"intercept":float(lr.intercept_[0])}
def portable_predict(obj,x):
    if obj["type"]=="logistic":
        z=obj["intercept"]+np.dot((x-np.asarray(obj["mean"]))/obj["scale"],obj["coef"])
        return float(1/(1+np.exp(-np.clip(z,-700,700))))
    scores=[]
    for t in obj["trees"]:
        node=0
        while t["left"][node]!=-1:
            node=t["left"][node] if np.float32(x[t["feature"][node]])<=t["threshold"][node] else t["right"][node]
        scores.append(t["prob"][node])
    return float(np.mean(scores))

def train():
    df, quality=load_data()
    X=df[FEATURES]; y=df.churn; groups=profile_groups(df)
    outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    train_i,test_i=next(outer.split(X,y,groups))
    assert not set(groups[train_i]) & set(groups[test_i])
    Xtr,Xte=X.iloc[train_i],X.iloc[test_i]; ytr,yte=y.iloc[train_i],y.iloc[test_i]
    inner=StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=SEED)
    inner_splits=list(inner.split(Xtr,ytr,groups[train_i]))
    for a,b in inner_splits:
        assert not set(groups[train_i][a]) & set(groups[train_i][b])
    models={
      "Logistic regression":make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500,random_state=SEED)),
      "Decision tree":DecisionTreeClassifier(max_depth=6,min_samples_leaf=12,random_state=SEED),
      "Random forest":RandomForestClassifier(n_estimators=100,max_depth=9,min_samples_leaf=5,random_state=SEED,n_jobs=1)
    }
    cvs={}
    for name,model in models.items():
        cv=cross_validate(model,Xtr,ytr,cv=inner_splits,scoring={"ap":"average_precision","auc":"roc_auc"},n_jobs=1)
        cvs[name]={"cv_ap":rounded(cv["test_ap"].mean()),"cv_ap_sd":rounded(cv["test_ap"].std()),"cv_auc":rounded(cv["test_auc"].mean())}
    winner=max(cvs,key=lambda k:cvs[k]["cv_ap"])
    metrics=[]; predictions={}; curves={}
    all_models={"No-skill baseline":DummyClassifier(strategy="prior"),**models}
    for name,m in all_models.items():
        m.fit(Xtr,ytr); probs=m.predict_proba(Xte)[:,1]; pred=(probs>=.5).astype(int)
        fpr,tpr,_=roc_curve(yte,probs); p,r,_=precision_recall_curve(yte,probs)
        metrics.append({"model":name,**cvs.get(name,{"cv_ap":None,"cv_ap_sd":None,"cv_auc":None}),
              "accuracy":rounded(accuracy_score(yte,pred)), "precision":rounded(precision_score(yte,pred,zero_division=0)),
              "recall":rounded(recall_score(yte,pred,zero_division=0)),"f1":rounded(f1_score(yte,pred,zero_division=0)),
              "auc":rounded(roc_auc_score(yte,probs)),"ap":rounded(average_precision_score(yte,probs)),
              "brier":rounded(brier_score_loss(yte,probs)),"matrix":confusion_matrix(yte,pred,labels=[0,1]).tolist()})
        predictions[name]=[rounded(v) for v in probs]
        curves[name]={"roc":[[rounded(a),rounded(b)] for a,b in zip(fpr,tpr)],
                      "pr":[[rounded(a),rounded(b)] for a,b in zip(r,p)]}
    model=models[winner]
    perm=permutation_importance(model,Xte,yte,n_repeats=8,scoring="average_precision",random_state=SEED,n_jobs=1)
    importance=sorted([{"feature":LABELS[f],"mean":rounded(a),"sd":rounded(b)} for f,a,b in zip(FEATURES,perm.importances_mean,perm.importances_std)],key=lambda x:x["mean"],reverse=True)
    obj=portable(model)
    fixture=Xte.iloc[:20]
    assert np.allclose([portable_predict(obj,x) for x in fixture.to_numpy()],model.predict_proba(fixture)[:,1],rtol=1e-6,atol=1e-7)
    defaults={k:float(Xtr[k].median()) for k in FEATURES}
    for k in ["complaint","plan","status"]: defaults[k]=int(Xtr[k].mode().iloc[0])
    schema=[{"key":k,"label":LABELS[k],"min":float(X[k].min()),"max":float(X[k].max()),"default":defaults[k]} for k in FEATURES]
    summary={"winner":winner,"selection":"Mean training-only 4-fold grouped CV average precision",
             "seed":SEED,"train_n":len(train_i),"test_n":len(test_i),"train_positive":int(ytr.sum()),"test_positive":int(yte.sum()),
             "test_groups":len(set(groups[test_i])),"train_groups":len(set(groups[train_i])),
             "group_overlap":0,"metrics":metrics,"curves":curves,"labels":yte.tolist(),
             "predictions":predictions,"importance":importance,"schema":schema,
             "model":obj,"version":sklearn.__version__,"test_fixture":{"features":fixture.iloc[0].tolist(),"probability":float(model.predict_proba(fixture)[0,1])}}
    OUT.mkdir(exist_ok=True)
    (OUT/"model_results.json").write_text(json.dumps(summary,separators=(",",":")),encoding="utf8")
    pd.DataFrame(metrics).drop(columns="matrix").to_csv(OUT/"model_metrics.csv",index=False)
    pd.DataFrame({"record_number":test_i+1,"actual_churn":yte.to_numpy(),**{k:np.array(v) for k,v in predictions.items()}}).to_csv(OUT/"heldout_predictions.csv",index=False)
    pd.DataFrame(importance).to_csv(OUT/"permutation_importance.csv",index=False)
    print("Data quality:",quality)
    print("Train/test:",summary["train_n"],summary["test_n"],"Test positives:",summary["test_positive"])
    print(pd.DataFrame(metrics).drop(columns=["matrix"]).to_string(index=False))
    print("Selected:", winner)
    return summary
if __name__=="__main__":
    train()
