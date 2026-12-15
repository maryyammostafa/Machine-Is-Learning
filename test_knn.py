
import joblib
import pandas as pd

from part_a_numerical.preprocessing.preprocessing import (
    load_data,
    clean_data
)

# Load saved model and preprocessor
model = joblib.load("models/knn/knn_model.pkl")
preprocessor = joblib.load("models/knn/knn_preprocessor.pkl")

# Load one real car from the dataset
df = load_data()
df = clean_data(df)

# Take one row
sample = df.drop(columns=["Price"]).iloc[[0]]
actual_price = df["Price"].iloc[0]

# Apply the saved preprocessing
sample_processed = preprocessor.transform(sample)

# Predict
prediction = model.predict(sample_processed)

print("Actual Price:", actual_price)
print("Predicted Price:", round(prediction[0], 2))
