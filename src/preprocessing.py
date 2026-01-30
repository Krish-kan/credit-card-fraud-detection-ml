import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess(df):
    scaler = StandardScaler()
    df.iloc[:, :-1] = scaler.fit_transform(df.iloc[:, :-1])
    return df
