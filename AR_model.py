# -*- coding: utf-8 -*-
"""
Created on Fri Mar  6 10:05:53 2026

@author: sumed
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.ar_model import AutoRege
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings("ignore")

df=pd.read_csv("c:/15-timeseries/uspopulation.csv",index_col="DATE",parse_dates=True)

df.index.freq="MS"
print(df.head())

df["PopEst"].plot(figsize=(12,5),title="U.S.Monthly population EStimates")
plt.ylabel("Population Estimate")
plt.show()

len(df)
train=df.iloc[:84]
test=df.iloc[:84:]
print(len(train),len(test))

model=AutoReg(train["PopEst"],lags=1).fit()
pred1=model.predict(start=len(train),end=len(train)+len(test)-1,dynamic=False)


model2 =AutoReg(train["PopEst"],lags=2).fit()
pred2=model2.prredict(start=len(train),end=len(train)) 



plt.figure(figsize=(12,6))
plt.plot(train.index,train["PopEst"],label="train")   
plt.plot(test.index,test["PopEst"],label="Test",color="black")             






for label,pred in zip(["AR(1)","AR(2)","AR(11)"],[pred1,pred2,pred_auto]):
    error=mean_squared_error(test["PopEst"],pred)
    print(f"{Label}MSE:{error:.2f}")

final_model=AutoReg(df["PopEst"],lags=2).fit()
forecast=final_model.predict(start=len(df),end=len(df)+12,dynamic=False)
print(forecast.head())

plt.figure(figsize=(12,6))
plt.plot(df.index,df["PopEst"],label="Historical Data")
plt.plot(forecst.index,forecast,label="12-month Forecast",color="red")
plt.legend()
plt.title("US Population")
plt.show()