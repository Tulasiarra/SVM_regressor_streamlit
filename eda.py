import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing

housing=fetch_california_housing()

df=pd.DataFrame(
housing.data,
columns=housing.feature_names
)

df["Price"]=housing.target

print(df.info())

print(df.describe())

df.hist(
figsize=(15,10)
)

plt.show()

corr=df.corr()

plt.figure(
figsize=(10,8)
)

plt.imshow(
corr
)

plt.colorbar()

plt.xticks(
range(len(corr.columns)),
corr.columns,
rotation=90
)

plt.yticks(
range(len(corr.columns)),
corr.columns
)

plt.show()