# -*- coding: utf-8 -*-
"""
Created on Wed Mar 11 09:39:50 2026

@author: sumed
"""

import pandas as pd
import statsmodels.graphics.tsaplots as tsa_plots
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metricw import mean_squared_error
from math import sqrt
from matplotlib import puplot as plt

walmart=pd.read_csv("c:/15-timeseries/walmart Footfalls Raw.csv")

Train=walmart.head(147)
Test=walmart.tail(12)

print("=====Stationarity check (ADF Test)=====")
result=adfuller(Train.Footfalls)
print("ADF statistic:",result[0])
print("p-value:",result[1])

diff1=Train.Footfalls.diff().dropna()
print("\nADF p-value after 1st difference:",adfuller(diff1)[1])

tsa_plots.plot_acf(Train.Footfalls,lags=20)
plt.title("ACF Plot (Suggests MA order)")
plt.show()

tsa_plots.plot_pacf(Train.Footfalls,lags=20)
plt.title("PACF Plot(Suggests AR order)")
plt.show()

arma_model=ARIMA(Train.Footfalls,order=(1,0,4)).fit()
print("\n=====ARMA(1,4) Summary=====")
print(arma_model.summary())

arima_model=ARIMA(Train.Footfalls,order=(1,1,4)).fit()
print("\n=====ARIMA(1,1,4) Summary=====")
print(arima_model.summary())

tsa_plots.plot_pacf(Train.Footfalls,lags=36)
plt.axvline(x=12,color='red',linestyle='--')
plt.axvline(x=24,color='red',linestyle='--')
plt.title("seasonal PACF (check spikes at 12,24,...)")
plt.show()

tsa_plots.plot_acf(Train.Footfalls,lags=36)
plt.axvline(x=12,color='blue',linestyle='--')
plt.axvline(x=24,color='blue',linestyle='--')
plt.title("seasonal ACF (check spikes at 12,24,...)")
plt.show()

sarima_model=SARIMAX(Train.Footfalls,
                     order=(1,1,4),
                     seasonal_order=(1,1,1,12)).fit()

print("\n=====SARIMA(2,1,2)(1,1,1,12) Summary=====")
print(sarima_model.summary())


start=len(Train)
end=start+len(Test)-1

forecast_arma=arma_model.predict(start=start,end=end)
forecast_arima=arima_model.predicta(start=start,end=end)
forecast_sarima=sarima_model.predict(start=start,end=end)

print("\nForecast RMSEs:")
print("ARMA(1,4):%.3f"%sqrt(mean_squared))





plt.figure(figsize=(10,6))
plt.plot(Test.Footfalls.values,label="Actual",color="black")
plt.plot(forecast_arma.values,label="ARMA Forecast")




