import pandas as pd
from configs import csv_cfg
import numpy as np
from sklearn.model_selection import train_test_split
import os

def load_data():
    return pd.read_csv(csv_cfg.path_data_raw_csv)


def clear_raw_data(df,is_train=True):
    df = df.copy()

    # create bed_sin , bed_cos from "sleep_bedtime"
    time = df["sleep_bedtime"].astype(str).str.extract(r"(\d{1,2}):(\d{2})")
    gio = time[0].astype(float)
    phut = time[1].astype(float)
    hour = gio + phut / 60
    df["bed_sin"] = np.sin(2 * np.pi * hour / 24)
    df["bed_cos"] = np.cos(2 * np.pi * hour / 24)

    # fill in Nan value as unknown for alcohol
    # df["alcohol_frequency"] = df["alcohol_frequency"].fillna("Unknown")

    # convert 0.0 / 0.5 / 1.0  to string for use one-hot
    df["diabetes"] = df["diabetes"].astype(str)


    # drop columns unnecessary
    df = df.drop(columns=csv_cfg.drop_cols, errors="ignore")

    # keep th necessary columns
    required_cols = (
            csv_cfg.numeric_features +
            csv_cfg.categorical_features +
            csv_cfg.binary_features
    )
    if is_train:
        required_cols = required_cols + csv_cfg.target_col
    df = df[required_cols]

    return df

def preprocess_and_split(test_size=None,random_state=None):
    dir_processed = csv_cfg.dir_data_processed_csv

    if test_size is None:
        test_size = csv_cfg.test_size
    if random_state is None:
        random_state = csv_cfg.random_state

    # load data
    df = load_data()

    # clear data
    df = clear_raw_data(df,True)

    x = df.drop(csv_cfg.target_col,axis=1)
    y = df[csv_cfg.target_col[0]]

    # train , test split
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=test_size, random_state=random_state,
                                                        stratify=y)

    os.makedirs(dir_processed, exist_ok=True)
    x_train.to_csv(os.path.join(dir_processed, "x_train.csv"), index=False)
    x_test.to_csv(os.path.join(dir_processed, "x_test.csv"), index=False)
    y_train.to_csv(os.path.join(dir_processed, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(dir_processed, "y_test.csv"), index=False)

    return x_train, x_test, y_train, y_test


if __name__ == '__main__':
    x_train, x_test, y_train, y_test = preprocess_and_split()
    print(x_train.head(2))
    print(x_test.head(2))
    print(y_train.head(2))
    print(y_test.head(2))
