import streamlit as st
import pickle
from sklearn import linear_model
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
#%matplotlib inline

df=pd.read_csv("home_price.csv")

st.title("Home price Prediction")

le=LabelEncoder()

df["location"] = le.fit_transform(df["location"])

st.dataframe(df)

#
#dependent variable is price

#independent variable is area and location

x=df.drop('price',axis='columns')
y=df.price

st.subheader("Dependent Variables that's in 2 Dimention")
st.dataframe(x)

st.subheader("Independent Variables that's in Series")
st.dataframe(y)

st.sidebar.header("Dataset Information")
st.sidebar.subheader("No# area we have")
st.sidebar.info(df["area"].count())

model=linear_model.LinearRegression()
model.fit(x,y)

area=int(st.number_input("Enter area"))
loc=st.selectbox("Enter location",le.classes_)




if st.button("Predict"):
    if loc:
        are=le.transform([loc])[0]
        predicted_price=model.predict([[area,are]])
        final_price=int(predicted_price[0])
        st.success(final_price)
        
        existing_data=pd.read_csv("home_price.csv")
        new_data=pd.DataFrame({"area":[area],"location":[loc],"price":[final_price]})
        updated_data=pd.concat([existing_data,new_data])
        updated_data.to_csv("home_price.csv",index=False)    
    
    
    
    
    
    
    
    
