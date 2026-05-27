import streamlit as st
import pandas as pd
import numpy as np

from sklearn.datasets import fetch_california_housing

from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeRegressor

# ---------------------------------------------------

st.title("California House Price Prediction")

# ---------------------------------------------------

california = fetch_california_housing(as_frame=True)

df = california.frame

# ---------------------------------------------------

X = df.drop("MedHouseVal", axis=1)

y = df["MedHouseVal"]

# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------

model = DecisionTreeRegressor()

model.fit(X_train, y_train)

# ---------------------------------------------------

MedInc = st.number_input("Median Income")

HouseAge = st.number_input("House Age")

AveRooms = st.number_input("Average Rooms")

AveBedrms = st.number_input("Average Bedrooms")

Population = st.number_input("Population")

AveOccup = st.number_input("Average Occupancy")

Latitude = st.number_input("Latitude")

Longitude = st.number_input("Longitude")

# ---------------------------------------------------

input_data = np.array([[
    MedInc,
    HouseAge,
    AveRooms,
    AveBedrms,
    Population,
    AveOccup,
    Latitude,
    Longitude
]])

# ---------------------------------------------------

prediction = model.predict(input_data)

# ---------------------------------------------------

st.success(
    f"Predicted House Value : {prediction[0]:.2f}"
)