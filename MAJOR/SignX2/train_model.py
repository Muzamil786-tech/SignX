import pandas as pd
from sklearn.svm import SVC
import pickle

data = pd.read_csv("data/gestures.csv",header=None)

X = data.iloc[:,:-1]
y = data.iloc[:,-1]

model = SVC(kernel="linear")
model.fit(X,y)

with open("model/sign_model.pkl","wb") as f:
    pickle.dump(model,f)

print("Model trained and saved")
