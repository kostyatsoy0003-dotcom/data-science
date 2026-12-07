import pandas as pd
import sklearn
from sklearn.datasets import fetch_california_housing 

california = fetch_california_housing()
df = pd.DataFrame(data=california.data, columns=california.feature_names)

print(df.info())
print(df.head())
print(df.describe())
print(df.isna().sum())
print(df.shape)
print(california.DESCR)