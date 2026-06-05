# -*- coding: utf-8 -*-
"""
Created on Mon Mar  9 10:03:21 2026

@author: sumed
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmoels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf,plot_pacffrom sklearn.metrics import mean_squarred_error
import warnings
warnings.filterwarnings()

df=pd.read_csv("c:/15-timeseries/uspopulation.csv",)




plt.figure(figsize=(8,4))
plot_acf(train["PopEst"],lags=20)
plt.title("ACF plot for MA order selection")
plt.show()

#fit MA models using (0,q,0)

ma1=ARIMA(train["PopEst"],order=(0,1,0)).fit()
pred_ma1=ma1.predict(start=len(train),end=len(train)+len(test)-1,dynamic=False)

ma2=ARIMA(train["PopEst"],order=(0,2,0)).fit()
pred_ma2=ma2.predict(start=len(train),end=len(train)+len(test)-1,dynamic=False)

ma3=ARIMA(train["PopEst"],order=(0,3,0)).fit()
pred_ma3=ma3.predict(start=len(train),end=len(train)+len(test)-1,dynamic=False)

#evaluation
for label,pred in zip 