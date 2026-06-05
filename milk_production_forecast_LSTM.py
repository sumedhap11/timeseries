# -*- coding: utf-8 -*-
"""
Created on Thu Mar 12 09:55:10 2026

@author: sumed
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MINMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import TimeseriesGenerator
from tensorflow.keras.models import Seqential
from tensorflow


df=pd.read_csv("C:/15-timeseries/monthly-milk-production.csv",index_col="Month",parse_dates=True)
df.index.freq="MS"

df.rename(columns={"Monthly milk production (pounds per cow)":"Production"},inplace=True)
print(df.head())

df.plot(figsize=(12,6),title="Monthly milk production")
plt.show()

train=df.iloc[:156]
test=df.iloc[156:]
scaler=MinMaxScaler()
scaler.fit(train)
scaled_train=scaler.transform(train)
scaled_test=scaler.transform(test)

n_input=12
n_features=1
generator=TimeseriesGenerator(scaled_train,scaled_train,length=n_input,batch_size=1)

model=Sequential()
model.add(LSTM(100,activation="relu",input_shape=(n_input,n_features)))
model.add(Dense(1))
model.compile(optimizer="adam",loss="mse")
model.fit(generartor,epochs=50,verbose=1)

test_prediction=[]
first_eval_batch=scaled_train[-n_input:]
current_batch=first_eval_batch.reshape((1,n_input,n_features)) 

for i in range(len(test)):
    current+pred=model.predict(current_batch,verbose=0)[0]
    test_predictions.append(current_pred)
    current_batch=np.append(current_batch[:,1:,:],[[current_pred]],axis=1)
    true_predictions=scaler.inverse_transform(test_predictions)
    test["Predictions"]=true_predictions
    rmse=sqrt(mean_squared_error(test["Production"],test["Predictions"]))
    print(f"Test RMSE")
                