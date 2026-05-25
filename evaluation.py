import pandas as pd
import pickle
import numpy as np

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import(
mean_absolute_error,
mean_squared_error,
r2_score
)

housing=fetch_california_housing()

df=pd.DataFrame(
housing.data,
columns=housing.feature_names
)

df["Price"]=housing.target

X=df.drop(
"Price",
axis=1
)

y=df["Price"]

X_train,X_test,y_train,y_test=(

train_test_split(
X,
y,
test_size=.2,
random_state=42
)

)

scaler=pickle.load(
open(
"scaler.pkl",
"rb"
)
)

model=pickle.load(
open(
"model.pkl",
"rb"
)
)

X_test=scaler.transform(
X_test
)

pred=model.predict(
X_test
)

print(
"MAE:",
mean_absolute_error(
y_test,
pred
)
)

print(
"MSE:",
mean_squared_error(
y_test,
pred
)
)

print(
"RMSE:",
np.sqrt(
mean_squared_error(
y_test,
pred
)
)
)

print(
"R2:",
r2_score(
y_test,
pred
)
)