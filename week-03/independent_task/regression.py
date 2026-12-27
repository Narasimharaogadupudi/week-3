from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

def main():
    X=np.array([1,1.5,2,2.5,3,3.5,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9,9.5]).reshape(-1,1)
    y=np.array([38,42,47,49,53,58,61,65,67,72,74,78,80,83,85,89,90,94],dtype=float)
    Xd,Xt,yd,yt=train_test_split(X,y,test_size=.22,random_state=42)
    models={"Dummy (mean baseline)":DummyRegressor(strategy="mean"),
            "Linear Regression":LinearRegression(),
            "Polynomial Regression (degree=2)":make_pipeline(PolynomialFeatures(2,include_bias=False),StandardScaler(),LinearRegression())}
    results=[]; fitted={}
    for name,m in models.items():
        m.fit(Xd,yd); fitted[name]=m; p=m.predict(Xt)
        results.append((name,mean_absolute_error(yt,p),mean_squared_error(yt,p),r2_score(yt,p)))
    best=min(results,key=lambda r:r[2])[0]
    lines=["SYNTHETIC NUMERIC REGRESSION","Data provenance: self-created fictional dataset (18 rows).",
           "Feature: hours studied; target: practice-test score (numeric).",
           f"Development rows: {len(Xd)}; held-out test rows: {len(Xt)}",
           "All three models use the same split.","","Held-out metrics: Model | MAE | MSE | R2"]
    lines += [f"{n} | {a:.4f} | {b:.4f} | {c:.4f}" for n,a,b,c in results]
    lines += [f"Lowest-MSE model on this split: {best}","Example predictions (hours -> score):"]
    lines += [f"  {v:.1f} -> {p:.2f}" for v,p in zip([2.,6.,9.],fitted[best].predict(np.array([[2.],[6.],[9.]])))]
    def check(v):
        a=np.asarray(v,dtype=float)
        if a.size==0: raise ValueError("Input cannot be empty.")
        if a.ndim==1:a=a.reshape(-1,1)
        if a.ndim!=2 or a.shape[1]!=1:raise ValueError("Expected one numeric feature.")
        if not np.isfinite(a).all():raise ValueError("Input must be finite.")
        return a
    for label,v in [("empty",[]),("single",[4]),("zero",[0]),("negative",[-1]),("duplicates",[3,3])]:
        try: lines.append(f"Boundary test ({label}): accepted; prediction(s)={np.round(fitted[best].predict(check(v)),2).tolist()}")
        except ValueError as e: lines.append(f"Boundary test ({label}): correctly rejected - {e}")
    path=Path(__file__).resolve().parents[1]/"outputs"/"regression_results.txt"
    path.write_text("\\n".join(lines),encoding="utf-8"); print("\\n".join(lines))
if __name__=="__main__":main()
