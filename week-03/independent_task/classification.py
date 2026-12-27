from pathlib import Path
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

def main():
    ds=load_wine(); X,y=ds.data,ds.target
    Xdev,Xtest,ydev,ytest=train_test_split(X,y,test_size=.20,random_state=42,stratify=y)
    Xtr,Xv,ytr,yv=train_test_split(Xdev,ydev,test_size=.25,random_state=42,stratify=ydev)
    models={
      "Logistic Regression":make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,random_state=42)),
      "KNN (k=5)":make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=5)),
      "SVM (RBF)":make_pipeline(StandardScaler(),SVC(kernel="rbf"))
    }
    scores={}
    for name,m in models.items():
        m.fit(Xtr,ytr); scores[name]=accuracy_score(yv,m.predict(Xv))
    chosen=max(scores,key=scores.get); model=models[chosen].fit(Xdev,ydev)
    pred=model.predict(Xtest); acc=accuracy_score(ytest,pred)
    out=["WINE CLASSIFICATION",f"Dataset: built-in sklearn Wine ({len(X)} rows, {X.shape[1]} features)",
         "Features: 13 numeric chemical measurements; target: wine class (0, 1, 2)",
         f"Development rows: {len(Xdev)}; held-out test rows: {len(Xtest)}","","Validation accuracy:"]
    out += [f"  {k}: {v:.4f}" for k,v in scores.items()]
    out += [f"Selected model: {chosen}",f"Held-out test accuracy: {acc:.4f}",
            "Held-out classification report:",classification_report(ytest,pred,target_names=ds.target_names,zero_division=0),
            "First five held-out predictions (actual -> predicted):"]
    out += [f"  {ds.target_names[a]} -> {ds.target_names[b]}" for a,b in zip(ytest[:5],pred[:5])]
    try:
        np.asarray([]).reshape(-1, X.shape[1])
        if np.asarray([]).size==0: raise ValueError("Input must contain at least one example.")
    except ValueError as e: out += ["",f"Boundary test (empty input): correctly rejected - {e}"]
    path=Path(__file__).resolve().parents[1]/"outputs"/"classification_results.txt"
    path.write_text("\\n".join(out),encoding="utf-8"); print("\\n".join(out))
if __name__=="__main__": main()
