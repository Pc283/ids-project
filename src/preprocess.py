
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CAT_COLS = ["proto", "service", "state"]

def load_data(data_dir="data"):
    train = pd.read_parquet(f"{data_dir}/UNSW_NB15_training-set.parquet")
    test = pd.read_parquet(f"{data_dir}/UNSW_NB15_testing-set.parquet")
    return train, test

def get_xy(df, target="label"):
    # attack_cat is the multiclass label, so it must never be a feature
    X = df.drop(columns=["label", "attack_cat"]).copy()
    X[CAT_COLS] = X[CAT_COLS].astype(str)
    y = df[target]
    if target == "attack_cat":
        y = y.astype(str)
    return X, y

def build_preprocessor(X):
    num_cols = [c for c in X.columns if c not in CAT_COLS]
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])
