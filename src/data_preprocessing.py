"""Load the data, create features and split into train and test sets."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def load_split():
    df = pd.read_csv(ROOT / "data" / "house_price_dataset.csv", parse_dates=["sale_date"])
    df["sale_year"] = df.sale_date.dt.year
    df["sale_month"] = df.sale_date.dt.month
    X = df.drop(columns=["property_id", "sale_date", "house_price_inr"])
    return train_test_split(X, df["house_price_inr"], test_size=0.2, random_state=SEED)
