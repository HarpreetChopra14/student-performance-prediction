import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv("dataset.csv")

X = df[["Study_Hours"]]
y = df["Marks"]

model = LinearRegression()
model.fit(X, y)


hours = float(input("Enter Study Hours (1-12): "))

if hours < 0:
    print("Study hours cannot be negative.")
else:
    new_data = pd.DataFrame({
        "Study_Hours": [hours]
    })

    prediction = model.predict(new_data)

    print("\n----- Prediction Result -----")
    print("Study Hours:", hours)
    print("Predicted Marks:", round(prediction[0], 2))
