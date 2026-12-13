import pandas as pd
import numpy as np


RAW_FEATURES = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "campaign",
    "pdays",
    "previous",
    "poutcome"
]

FEATURE_COLUMNS = RAW_FEATURES + ["was_contacted_before"]


def preprocess_input(data):
    """
    Transform raw customer data into the format
    expected by the trained model.
    """

    # Convert input to DataFrame
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    else:
        df = data.copy()

    # Select required raw features
    df = df[RAW_FEATURES].copy()

    # 1. Handle previous campaign outcome
    df.loc[df["pdays"] == -1, "poutcome"] = "no_previous"

    # 2. Create a new binary feature
    df["was_contacted_before"] = (
        df["pdays"] != -1
    ).astype(int)

    # 3. Replace -1 with 999
    df["pdays"] = df["pdays"].replace(-1, 999)

    # 4. Apply logarithmic transformation
    df["campaign"] = np.log1p(df["campaign"])
    df["previous"] = np.log1p(df["previous"])

    # 5. Encode binary features
    binary_columns = ["default", "housing", "loan"]

    for col in binary_columns:
        df[col] = (df[col] == "yes").astype(int)

    # 6. Return features in the correct order
    return df[FEATURE_COLUMNS]