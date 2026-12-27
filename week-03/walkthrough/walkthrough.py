# Temporary example only: replace with exact Sheet 5 walkthrough inputs/code.
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
X=np.array([[1,2],[2,1],[3,4],[4,3],[5,6],[6,5],[7,8],[8,7],[9,10],[10,9],[11,12],[12,11]])
y=np.array([0,0,0,0,1,1,1,1,2,2,2,2])
a,b,c,d=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(a,c)
p=m.predict(b)
print("Temporary walkthrough demonstration (not Sheet 5 reproduction)")
print("Actual:",d.tolist(),"Predicted:",p.tolist(),"Accuracy:",round(accuracy_score(d,p),4))
