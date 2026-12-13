from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
RANDOM_STATE = 42
TARGET = "Price"

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "car_price_prediction.csv"

DOORS_MAP = {"04-May": "4-5", "02-Mar": "2-3", ">5": "5+"}

def load_data(path=None):
    return pd.read_csv(path or DATA_PATH)

def clean_data(df):
    df = df.copy()
    df = df.drop("ID", axis=1, errors="ignore")
    df = df.drop_duplicates()
    df["Mileage"] = df["Mileage"].str.replace(" km", "", regex=False)
    df["Mileage"] = df["Mileage"].astype(float)
    df["Levy"] = df["Levy"].replace("-", np.nan)
    df["Levy"] = pd.to_numeric(df["Levy"], errors="coerce")
    df["Turbo"] = df["Engine volume"].str.contains("Turbo", na=False).astype(int)
    df["Engine volume"] = df["Engine volume"].str.replace(" Turbo", "", regex=False)
    df["Engine volume"] = pd.to_numeric(df["Engine volume"], errors="coerce")
    df["Doors"] = df["Doors"].replace(DOORS_MAP)
    df["Car Age"] = 2020 - df["Prod. year"]
    df["Car Age Squared"] = df["Car Age"] ** 2
    df["Engine Volume Squared"] = df["Engine volume"] ** 2
    df["Mileage per Year"] = df["Mileage"] / (df["Car Age"] + 1)
    return df.reset_index(drop=True)

def remove_invalid_rows(df, min_price=500, max_price=100_000, max_mileage=1_000_000):
    df = df.copy()
    invalid_price = (df["Price"] < min_price) | (df["Price"] > max_price)
    invalid_mileage = (df["Mileage"] < 0) | (df["Mileage"] > max_mileage)
    df = df[~(invalid_price | invalid_mileage)]
    return df.reset_index(drop=True)

def split_data(df):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

def build_preprocessor(X_train):
    numerical_features = X_train.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["str", "object"]
    ).columns.tolist()
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features),
    ])
    return preprocessor