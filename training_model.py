import numpy as np
import pandas as pd
df=pd.read_csv("C:\\Users\\nehac\\Desktop\\ml_model_api\\insurance.csv")
print(df.head(2))

from sklearn.preprocessing import LabelEncoder
lb=LabelEncoder()
df['sex'] = lb.fit_transform(df['sex'])
df['smoker']=lb.fit_transform(df['smoker'])
df['region'] = lb.fit_transform(df['region'])

x= df.drop(columns=['charges'])
y=df['charges']

from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test= train_test_split(x,y,test_size=0.2, random_state=42)

from sklearn.linear_model import LinearRegression
lr=LinearRegression()

lr.fit(x_train, y_train)

import joblib
joblib.dump(lr, 'lr_model.pkl')
print("Model saved as lr_model.pkl")